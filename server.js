import fs from 'fs';
import fsp from 'fs/promises';
import express from 'express';
import OpenAI from 'openai';
import { PDFParse } from 'pdf-parse';
import { addChunks, countChunks, hasSource, queryChunks, TABLE_NAME } from './store/pgvector.js';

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
    return '';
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

  return matches.map((match) => match.text).join('\n\n---\n\n');
}

// ---------------------------------------------------------------------------
// Server
// ---------------------------------------------------------------------------

const openai = new OpenAI({ apiKey: process.env.OPENAI_API_KEY });

const app = express();

app.use(express.json());

app.get('/', (req, res) => {
  res.send('Hello, World!');
});

const SYSTEM_PROMPT = `
  You are a helpful school assistant.

  Answer the question using the provided context.

  If the answer cannot be found in the context,
  say "I don't have enough information."
`;

// Stream a chat completion back to the client as plain text.
async function streamAnswer(res, messages, context) {
  const response = await openai.chat.completions.create({
    model: 'gpt-3.5-turbo',
    messages: [
      { role: 'system', content: SYSTEM_PROMPT },
      { role: 'system', content: `Context:\n${context}` },
      ...messages,
    ],
    stream: true,
  });

  res.setHeader('Content-Type', 'text/plain; charset=utf-8');
  res.setHeader('Transfer-Encoding', 'chunked');

  for await (const chunk of response) {
    const content = chunk.choices[0]?.delta?.content || '';

    if (content) {
      res.write(content);
    }
  }

  res.end();
}

// Retrieval-augmented chat: pull the closest chunks out of the vector store.
app.post('/chat', async (req, res) => {
  const messages = req.body.messages;

  if (!messages) {
    return res.status(400).json({ error: 'question is required' });
  }

  try {
    const context = await retrieveContext(messages.at(-1)?.content ?? '');

    await streamAnswer(res, messages, context);
  } catch (error) {
    console.error('Error occurred:', error);
    return res.status(500).json({ error: 'Internal Server Error' });
  }
});

// No retrieval: stuff the whole PDF into the prompt. Fine for small documents.
app.post('/pdf-loader', async (req, res) => {
  const messages = req.body.messages;

  if (!messages) {
    return res.status(400).json({ error: 'question is required' });
  }

  try {
    const document = await loadPdfDocument(PDF_PATH);

    await streamAnswer(res, messages, document.content);
  } catch (error) {
    console.error('Error occurred:', error);
    return res.status(500).json({ error: 'Internal Server Error' });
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
