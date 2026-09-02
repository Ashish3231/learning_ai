import fs from 'fs';
import fsp from 'fs/promises';
import express from 'express';
import OpenAI from 'openai';
import { PDFParse } from 'pdf-parse';
import { addChunks, countChunks, hasSource, queryChunks, TABLE_NAME } from './store/pgvector.js';
import {
  appendTurn,
  createSessionId,
  getHistory,
  isSessionId,
  listSessions,
  resetSession,
} from './memory/conversations.js';

// Load .env into process.env when present (built into Node >= 20.12).
// In production the platform usually injects env vars, so a missing file is fine.
if (fs.existsSync('.env')) {
  process.loadEnvFile('.env');
}

if (!process.env.OPENAI_API_KEY) {
  console.error('Missing OPENAI_API_KEY. Add it to .env (see .env.example).');
  process.exit(1);
}

// ---------------------------------------------------------------------------
// Embedding provider
// ---------------------------------------------------------------------------
// Every module in embeddings/ exports the same generateEmbedding(text) that
// takes a string or an array of strings, so swapping providers is one env var.
// The import is dynamic so the unused providers are never loaded (the Hugging
// Face one in particular pulls in the whole ONNX runtime).

const PROVIDERS = {
  huggingface: './embeddings/huggingface.js',
  openai: './embeddings/openai.js',
  gemini: './embeddings/gemini.js',
  ollama: './embeddings/ollama.js',
};

const PROVIDER = process.env.EMBEDDING_PROVIDER || 'huggingface';

if (!PROVIDERS[PROVIDER]) {
  console.error(
    `Unknown EMBEDDING_PROVIDER "${PROVIDER}". Use one of: ${Object.keys(PROVIDERS).join(', ')}.`
  );
  process.exit(1);
}

const { generateEmbedding, EMBEDDING_MODEL } = await import(PROVIDERS[PROVIDER]);

console.log(`Embeddings: ${PROVIDER} (${EMBEDDING_MODEL})`);

// Stored alongside the vectors so a later run can check it is
// reading vectors the current model can actually be compared against.
const EMBEDDER = { provider: PROVIDER, model: EMBEDDING_MODEL };

// ---------------------------------------------------------------------------
// Document loading
// ---------------------------------------------------------------------------

const PDF_PATH = process.env.PDF_PATH || './WPS 365.pdf';

async function loadPdfDocument(filePath) {
  const buffer = await fsp.readFile(filePath);

  const parser = new PDFParse({ data: buffer });

  try {
    const data = await parser.getText();

    return {
      content: data.text,
      metadata: {
        source: filePath,
        type: 'pdf',
        pages: data.total,
      },
    };
  } finally {
    await parser.destroy();
  }
}

// ---------------------------------------------------------------------------
// Chunking
// ---------------------------------------------------------------------------

// ~500 characters keeps each chunk small enough to embed well, but big enough
// to carry meaning.
const CHUNK_SIZE = 500;

function recursiveSplit(text, chunkSize = CHUNK_SIZE, separators = ['\n\n', '\n', ' ', '']) {
  if (text.length <= chunkSize) {
    return [text];
  }

  const separator = separators[0];

  const parts = text.split(separator);

  const chunks = [];
  let currentChunk = '';

  for (const part of parts) {
    const candidate = currentChunk ? currentChunk + separator + part : part;

    if (candidate.length <= chunkSize) {
      currentChunk = candidate;
    } else {
      if (currentChunk) {
        chunks.push(currentChunk);
      }

      // A single part can still be too big: split it again with a finer separator.
      if (part.length > chunkSize && separators.length > 1) {
        chunks.push(...recursiveSplit(part, chunkSize, separators.slice(1)));
        currentChunk = '';
      } else {
        currentChunk = part;
      }
    }
  }

  if (currentChunk) {
    chunks.push(currentChunk);
  }

  return chunks;
}

// ---------------------------------------------------------------------------
// Indexing: chunk -> embed -> store in Postgres
// ---------------------------------------------------------------------------

// The shared pipeline: chunk any text, embed the chunks, write them to Postgres.
async function indexText(text, metadata) {
  const source = metadata.source;

  // Embedding is the slow, and for hosted providers the paid, part of the run.
  // Postgres keeps the vectors, so once a source is in there a restart can
  // skip straight to answering questions.
  if (await hasSource(EMBEDDER, source)) {
    console.log(`Already indexed: ${source} (drop the table to rebuild)`);
    return;
  }

  const chunks = recursiveSplit(text, CHUNK_SIZE).filter((chunk) => chunk.trim());

  if (chunks.length === 0) {
    return;
  }

  // One batched call is much faster than embedding chunks one at a time.
  const embeddings = await generateEmbedding(chunks);

  await addChunks(EMBEDDER, { source, chunks, embeddings, metadata });

  console.log(
    `Indexed ${chunks.length} chunks from ${source} ` + `(${embeddings[0].length} dimensions each)`
  );
}

// Source 1: a PDF file on disk.
async function buildVectorStore(filePath) {
  const document = await loadPdfDocument(filePath);

  await indexText(document.content, document.metadata);
}

// Source 2: a plain paragraph of text, no file involved.
async function buildVectorStoreFromText(text, source = 'inline-text') {
  await indexText(text, { source, type: 'text' });
}

// ---------------------------------------------------------------------------
// Retrieval
// ---------------------------------------------------------------------------

// Three chunks is enough context for a focused question without burying the
// answer in near-misses.
const TOP_K = Number(process.env.TOP_K || 3);

async function retrieveContext(question, topK = TOP_K) {
  if (!question) {
    return { context: '', sources: [] };
  }

  // Embed the question with the same model used for the chunks.
  const questionEmbedding = await generateEmbedding(question);

  const matches = await queryChunks(EMBEDDER, questionEmbedding, topK);

  console.log(
    `Retrieved ${matches.length} chunks: ` +
      matches
        .map(
          (match) =>
            `${match.metadata.source}#${match.metadata.chunkIndex} ` + `(${match.score.toFixed(3)})`
        )
        .join(', ')
  );

  return {
    context: matches.map((match) => match.text).join('\n\n---\n\n'),
    // Which chunks the answer was built from. Cheap to carry, and the fastest
    // way to tell a grounded answer from an invented one.
    sources: matches.map((match) => ({
      source: match.metadata.source,
      chunk: match.metadata.chunkIndex,
      score: Number(match.score.toFixed(3)),
    })),
  };
}

// ---------------------------------------------------------------------------
// Making it conversational
// ---------------------------------------------------------------------------

const openai = new OpenAI({ apiKey: process.env.OPENAI_API_KEY });

// Answering and rewriting both run on this model. Rewriting is a short call on
// a short prompt, so a second, cheaper model would not buy much.
const CHAT_MODEL = process.env.CHAT_MODEL || 'gpt-3.5-turbo';

// A follow-up question is rarely searchable on its own: "and who teaches her
// English?" shares almost no words with the chunk that answers it, and "how
// many are there?" shares none at all. So retrieval runs against a rewritten,
// standalone version of the question. This one step is most of what separates
// a conversation from a series of unrelated questions.
const CONDENSE_PROMPT = `
  You rewrite a follow-up question so that it can be understood on its own.

  Most questions need no rewriting. Change the question ONLY where it cannot be
  understood without the conversation: a pronoun with no antecedent ("who is
  she?"), an ellipsis ("and English?"), or a back-reference ("that class", "the
  same teacher"). Resolve exactly those and change nothing else.

  If the question already makes sense on its own, repeat it back word for word.
  Never work in a name, fact or detail from the conversation that the question
  did not itself refer to.

  Do not answer the question. Reply with the question and nothing else.

  Examples, for a conversation about class 9-B and its Physics teacher Meera Iyer:
    "And Chemistry?"            -> "Who teaches Chemistry in class 9-B?"
    "Where did she study?"      -> "Where did Meera Iyer study?"
    "How many students?"        -> "How many students are in class 9-B?"
    "What does a bus cost?"     -> "What does a bus cost?"
`;

// Only the most recent exchanges are worth showing the rewriter. A reference
// points at something just said, and the further back the history runs the more
// unrelated names there are for it to drag into the question.
const CONDENSE_TURNS = Number(process.env.CONDENSE_TURNS || 2);

async function condenseQuestion(history, question) {
  // The first question of a conversation has nothing to resolve against.
  if (history.length === 0) {
    return question;
  }

  const response = await openai.chat.completions.create({
    model: CHAT_MODEL,
    // The rewrite should be predictable, not creative.
    temperature: 0,
    messages: [
      { role: 'system', content: CONDENSE_PROMPT },
      ...history.slice(-CONDENSE_TURNS * 2),
      { role: 'user', content: `Follow-up question: ${question}` },
    ],
  });

  const standalone = response.choices[0]?.message?.content?.trim();

  // A model that ignored the instruction and answered instead would search for
  // its own guess, so anything implausible falls back to the original.
  if (!standalone || standalone.length > question.length + 300) {
    return question;
  }

  if (standalone !== question) {
    console.log(`Condensed: "${question}" -> "${standalone}"`);
  }

  return standalone;
}

// ---------------------------------------------------------------------------
// Server
// ---------------------------------------------------------------------------

const app = express();

app.use(express.json());

app.get('/', (req, res) => {
  res.send('Hello, World!');
});

const SYSTEM_PROMPT = `
  You are a helpful school assistant.

  You are given two different things, and they answer different questions:

  - The conversation: what the user has told you, and what you have already
    said. This is the authority on the user and on the chat itself.
  - The context below: passages retrieved from the school's documents for this
    question alone. It is the authority on the school. It is fetched fresh
    every turn and may be irrelevant to what was asked.

  Answer a question about the school from the context. If the context does not
  cover it, say "I don't have enough information." — do not guess.

  Answer a question about the user or about this conversation from the
  conversation. Never take a detail from the context to fill in, extend or
  correct something the user told you: if they gave their name as "Abhinay",
  that is their name, whatever a document says about somebody similar.

  When the context has nothing to do with the question, ignore it rather than
  working it into the answer.
`;

/**
 * Two request shapes are accepted:
 *
 *   { message, sessionId? }  the server remembers the conversation, and names
 *                            it in the X-Session-Id response header
 *   { messages: [...] }      the client keeps its own history; nothing is stored
 *
 * @returns the question plus exactly one source of history, or null if the
 *   body carried no question.
 */
function parseChatRequest(body) {
  const { sessionId, message, messages } = body ?? {};

  if (typeof message === 'string' && message.trim()) {
    // An id we did not issue starts a new conversation rather than being trusted.
    const id = isSessionId(sessionId) ? sessionId : createSessionId();

    return { sessionId: id, question: message.trim() };
  }

  if (Array.isArray(messages) && messages.length > 0) {
    const question = messages.at(-1)?.content;

    if (typeof question === 'string' && question.trim()) {
      return { history: toHistory(messages.slice(0, -1)), question: question.trim() };
    }
  }

  return null;
}

/** Only the two roles a conversation is made of, and only role and content. */
function toHistory(messages) {
  return messages
    .filter(
      (entry) =>
        (entry?.role === 'user' || entry?.role === 'assistant') && typeof entry.content === 'string'
    )
    .map(({ role, content }) => ({ role, content }));
}

/** The prompt: the instructions, the retrieved context, then the conversation. */
function buildMessages({ history, question, context }) {
  return [
    { role: 'system', content: SYSTEM_PROMPT },
    { role: 'system', content: `Context:\n${context}` },
    ...history,
    { role: 'user', content: question },
  ];
}

/** Ask for the whole answer at once. */
async function completeAnswer(messages) {
  const response = await openai.chat.completions.create({
    model: CHAT_MODEL,
    messages,
  });

  return response.choices[0]?.message?.content?.trim() ?? '';
}

/**
 * Stream the answer back as plain text, and return the whole of it — the
 * caller needs it to record the turn.
 */
async function streamAnswer(res, messages) {
  const response = await openai.chat.completions.create({
    model: CHAT_MODEL,
    messages,
    stream: true,
  });

  res.setHeader('Content-Type', 'text/plain; charset=utf-8');
  res.setHeader('Transfer-Encoding', 'chunked');

  let answer = '';

  for await (const chunk of response) {
    const content = chunk.choices[0]?.delta?.content || '';

    if (content) {
      answer += content;
      res.write(content);
    }
  }

  res.end();

  return answer;
}

/**
 * One question, one answer, one recorded turn. The endpoints differ only in
 * where the context comes from, so that is the one thing they pass in.
 *
 * @param {(history, question) => Promise<string>} getContext
 */
async function answerQuestion(req, res, getContext) {
  const request = parseChatRequest(req.body);

  if (!request) {
    return res.status(400).json({ error: 'message (or messages) is required' });
  }

  const { sessionId, question } = request;

  // Server-side session, or the history the client sent — never both.
  const history = sessionId ? getHistory(sessionId) : request.history;

  // The default reply is one JSON object, so the session id comes back where a
  // REST client can read it. Streaming is what a chat UI wants, and stays one
  // flag away — but a stream has nowhere to put anything except the answer.
  const stream = req.body?.stream === true;

  try {
    const { context, sources, standaloneQuestion } = await getContext(history, question);

    const messages = buildMessages({ history, question, context });

    if (sessionId) {
      // Set before the first write: once the body starts, headers are gone.
      res.setHeader('X-Session-Id', sessionId);
    }

    const answer = stream ? await streamAnswer(res, messages) : await completeAnswer(messages);

    // Only a completed answer is remembered. A stream that died half way would
    // otherwise leave a truncated reply behind to confuse every later turn.
    if (sessionId && answer) {
      appendTurn(sessionId, question, answer);
    }

    if (!stream) {
      // The conversation as it now stands, this exchange included, so a client
      // can render the transcript without keeping a second copy of it. The
      // stateless shape stores nothing, so its history is what it sent plus
      // this turn.
      const transcript = sessionId
        ? getHistory(sessionId)
        : [
            ...history,
            { role: 'user', content: question },
            { role: 'assistant', content: answer },
          ];

      res.json({
        // First, because it is the field the next request has to send back.
        ...(sessionId ? { sessionId } : {}),
        answer,
        // Only when the rewriter actually changed something: this is the
        // question retrieval ran on, and the reason the chunks are what they are.
        ...(standaloneQuestion && standaloneQuestion !== question
          ? { standaloneQuestion }
          : {}),
        sources,
        history: transcript,
      });
    }
  } catch (error) {
    console.error('Error occurred:', error);

    // Past the first chunk the status line is already on the wire, and all
    // that is left is to cut the response short.
    if (res.headersSent) {
      return res.end();
    }

    res.status(500).json({ error: 'Internal Server Error' });
  }
}

// Retrieval-augmented chat: rewrite the question against the conversation, then
// pull the closest chunks out of the vector store.
app.post('/chat', (req, res) =>
  answerQuestion(req, res, async (history, question) => {
    const standaloneQuestion = await condenseQuestion(history, question);

    return { ...(await retrieveContext(standaloneQuestion)), standaloneQuestion };
  })
);

// Every conversation the server is still holding. Sessions drop off this list
// on their own once SESSION_TTL_MINUTES passes without a message.
//
// An id is enough to continue someone's conversation, so handing out the whole
// list is a thing to do on localhost and not in front of anyone else.
app.get('/sessions', (req, res) => {
  const sessions = listSessions();

  res.json({ count: sessions.length, sessions });
});

// Forget a conversation: the next message with this id starts a fresh one.
app.delete('/chat/:sessionId', (req, res) => {
  res.json({ cleared: resetSession(req.params.sessionId) });
});

// No retrieval: stuff the whole PDF into the prompt. Fine for small documents.
// Nothing to rewrite either — the context does not depend on the question.
app.post('/pdf-loader', (req, res) =>
  answerQuestion(req, res, async () => ({
    context: (await loadPdfDocument(PDF_PATH)).content,
    sources: [{ source: PDF_PATH }],
  }))
);

// ---------------------------------------------------------------------------
// Startup: fill the vector store before taking requests
// ---------------------------------------------------------------------------

const paragraph = `
  School: ABC International School

  Class: 10-A
  Mathematics Teacher: Rahul Sharma
  English Teacher: Priya Singh
  Total Students: 35
`;

try {
  await buildVectorStore(PDF_PATH);
  await buildVectorStoreFromText(paragraph, 'school-info');

  console.log(`Table "${TABLE_NAME}" holds ${await countChunks(EMBEDDER)} chunks`);
} catch (error) {
  // Without the vector store /chat has nothing to retrieve, so stop here
  // rather than serving answers with an empty context.
  console.error(error.message);
  process.exit(1);
}

const PORT = process.env.PORT || 4000;

app.listen(PORT, () => {
  console.log(`Server is running on port ${PORT}`);
});
