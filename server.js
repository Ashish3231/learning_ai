// Loaded first: every module below reads its settings from process.env at
// import time, so .env has to be in there before any of them are evaluated.
import './env.js';
import fsp from 'fs/promises';
import express from 'express';
import { PDFParse } from 'pdf-parse';
import { generateEmbedding, EMBEDDER } from './embeddings/index.js';
import { openai, CHAT_MODEL } from './llm.js';
import { addChunks, countChunks, hasSource, TABLE_NAME } from './store/pgvector.js';
import { adaptiveRetrieve } from './rag/adaptive.js';
import { fixedRetrieve } from './rag/retrieve.js';
import {
  appendTurn,
  createSessionId,
  getHistory,
  isSessionId,
  listSessions,
  resetSession,
} from './memory/conversations.js';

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

// Two pipelines, same shape in and out, so /chat can await either one:
//
//   adaptiveRetrieve  classifies the question, then decides whether to search
//                     at all, how many chunks to ask for and which search to
//                     run (rag/adaptive.js)
//   fixedRetrieve     always rewrites, always searches, always TOP_K chunks
//                     (rag/retrieve.js)
//
// Set ADAPTIVE_RAG=false to fall back to the fixed one — useful for seeing what
// the routing is actually buying you.
const ADAPTIVE_RAG = process.env.ADAPTIVE_RAG !== 'false';

console.log(`Retrieval: ${ADAPTIVE_RAG ? 'adaptive' : 'fixed'}`);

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
 * Everything an endpoint needs out of the body. Two request shapes are accepted:
 *
 *   { message, sessionId? }  the server remembers the conversation, and names
 *                            it in the X-Session-Id response header
 *   { messages: [...] }      the client keeps its own history; nothing is stored
 *
 * @returns { sessionId?, question, history }, or null if the body carried no
 *   question. History comes from the server's session or from the request —
 *   never both.
 */
function parseChatRequest(body) {
  const { sessionId, message, messages } = body ?? {};

  if (typeof message === 'string' && message.trim()) {
    // An id we did not issue starts a new conversation rather than being trusted.
    const id = isSessionId(sessionId) ? sessionId : createSessionId();

    return { sessionId: id, question: message.trim(), history: getHistory(id) };
  }

  if (Array.isArray(messages) && messages.length > 0) {
    const question = messages.at(-1)?.content;

    if (typeof question === 'string' && question.trim()) {
      return { question: question.trim(), history: toHistory(messages.slice(0, -1)) };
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
    // Adaptive routing answers some questions without retrieving anything. An
    // empty "Context:" block would only be tokens spent telling the model to
    // ignore it, so it is left out instead.
    ...(context ? [{ role: 'system', content: `Context:\n${context}` }] : []),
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
 * The half of a request that is the same everywhere: build the prompt, get the
 * answer, remember the turn, reply.
 *
 * It takes the retrieved context as *data*, not as a callback — so each
 * endpoint below reads straight down the page instead of nesting.
 */
async function sendAnswer(res, { sessionId, history, question, stream, retrieval }) {
  const { context, sources, standaloneQuestion, routing } = retrieval;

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

  // A stream has nowhere to put anything except the answer, and it has already
  // been written.
  if (stream) {
    return;
  }

  // The conversation as it now stands, this exchange included, so a client can
  // render the transcript without keeping a second copy of it. The stateless
  // shape stores nothing, so its history is what it sent plus this turn.
  const transcript = sessionId
    ? getHistory(sessionId)
    : [...history, { role: 'user', content: question }, { role: 'assistant', content: answer }];

  res.json({
    // First, because it is the field the next request has to send back.
    ...(sessionId ? { sessionId } : {}),
    answer,
    // Only when the rewriter actually changed something: this is the question
    // retrieval ran on, and the reason the chunks are what they are.
    ...(standaloneQuestion && standaloneQuestion !== question ? { standaloneQuestion } : {}),
    sources,
    // How the question was routed, and what that cost. Absent on the endpoints
    // that do not route.
    ...(routing ? { routing } : {}),
    history: transcript,
  });
}

/** The one thing every endpoint does with a failure. */
function handleError(res, error) {
  console.error('Error occurred:', error);

  // Past the first chunk the status line is already on the wire, and all that
  // is left is to cut the response short.
  if (res.headersSent) {
    return res.end();
  }

  res.status(500).json({ error: 'Internal Server Error' });
}

// Retrieval-augmented chat: find the context, then answer with it.
app.post('/chat', async (req, res) => {
  const request = parseChatRequest(req.body);

  if (!request) {
    return res.status(400).json({ error: 'message (or messages) is required' });
  }

  const { sessionId, question, history } = request;

  try {
    // The adaptive step. Both pipelines return the same thing — context,
    // sources, and what they did to get them — so this is the only line that
    // has to know which one is running.
    const retrieval = ADAPTIVE_RAG
      ? await adaptiveRetrieve(history, question)
      : await fixedRetrieve(history, question);

    await sendAnswer(res, {
      sessionId,
      history,
      question,
      // The default reply is one JSON object, so the session id comes back
      // where a REST client can read it. Streaming is what a chat UI wants,
      // and stays one flag away.
      stream: req.body?.stream === true,
      retrieval,
    });
  } catch (error) {
    handleError(res, error);
  }
});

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
// Nothing to route or rewrite either — the context does not depend on the
// question, so there is no `routing` on the reply.
app.post('/pdf-loader', async (req, res) => {
  const request = parseChatRequest(req.body);

  if (!request) {
    return res.status(400).json({ error: 'message (or messages) is required' });
  }

  const { sessionId, question, history } = request;

  try {
    const document = await loadPdfDocument(PDF_PATH);

    await sendAnswer(res, {
      sessionId,
      history,
      question,
      stream: req.body?.stream === true,
      retrieval: { context: document.content, sources: [{ source: PDF_PATH }] },
    });
  } catch (error) {
    handleError(res, error);
  }
});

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
