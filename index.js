import fs from 'fs';
import express from 'express';
import OpenAI from 'openai';
import { loadPdfDocument, generateHuggingFaceEmbedding, cosineSimilarity } from './utiity.js';

// Load .env into process.env when present (built into Node >= 20.12).
// In production the platform usually injects env vars, so a missing file is fine.
if (fs.existsSync('.env')) {
  process.loadEnvFile('.env');
}

if (!process.env.OPENAI_API_KEY) {
  console.error('Missing OPENAI_API_KEY. Add it to .env (see .env.example).');
  process.exit(1);
}

const openai = new OpenAI({ apiKey: process.env.OPENAI_API_KEY });

const app = express();

// const systemPromt = {
//   role: 'system',
//   content:
//     'You are a helpful assistant. answer all questions and limit of character you can use is 200.',
// };

// const systemPromt = {
//   role: 'system',
//   content: `
//         You are a student information extractor.

//         Always return valid JSON with:
//         name
//         age
//         course
//       `,
// };

app.use(express.json());

app.get('/', (req, res) => {
  res.send('Hello, World!');
});

const PORT = process.env.PORT || 4000;
app.listen(PORT, () => {
  console.log(`Server is running on port ${PORT}`);
});

app.post('/chat', async (req, res) => {
  const question = req.body.messages;
  if (!question) {
    return res.status(400).json({ error: 'question is required' });
  }
  // Here you would typically process the userMessage and generate a response

  const context = await retrieveContext(question.at(-1)?.content ?? '');

  try {
    const response = await openai.chat.completions.create({
      model: 'gpt-3.5-turbo',
      // temperature: 0.5,
      // max_completion_tokens: 200,

      messages: [
        {
          role: 'system',
          content: `
            You are a helpful school assistant.

            Answer the question only using the provided context.

            If the answer cannot be found in the context,
            say "I don't have enough information."
          `,
        },
        {
          role: 'system',
          content: `Context:\n${context}`,
        },
        ...question,
      ],
      stream: true,
    });

    res.setHeader('Content-Type', 'text/plain; charset=utf-8');
    res.setHeader('Transfer-Encoding', 'chunked');

    for await (const chunk of response) {
      const content = chunk.choices[0]?.delta?.content || '';

      if (content) {
        res.write(content);
        console.log('Streaming content:', content);
      }
    }

    res.end();
  } catch (error) {
    console.error('Error occurred:', error);
    return res.status(500).json({ error: 'Internal Server Error' });
  }
});

// context

// Our 'vector database' for now: chunks + their embeddings, held in memory.
const vectorStore = [];

async function retrieveContext(question, topK = 4) {
  if (!question || vectorStore.length === 0) {
    return '';
  }

  // Embed the question with the same model used for the chunks.
  const questionEmbedding = await generateHuggingFaceEmbedding(question);

  return vectorStore
    .map((entry) => ({
      text: entry.text,
      score: cosineSimilarity(questionEmbedding, entry.embedding),
    }))
    .sort((a, b) => b.score - a.score)
    .slice(0, topK)
    .map((entry) => entry.text)
    .join('\n\n---\n\n');
}

// ------------------------RAG----------------------------------
// ● PDF loaders

// ● Directory loader
// ● CSV / JSON loader

//                   RAG PIPELINE

// PDF ────────┐
// DOCX ───────┤
// TXT ────────┤
// CSV ────────┤
// Website ────┤
// Database ───┘
//       │
//       ▼
// ┌──────────────────┐
// │ Document Loader  │  ← YOU ARE HERE
// └────────┬─────────┘
//          │
//          ▼
// ┌──────────────────┐
// │ Document         │
// │ + Metadata       │
// └────────┬─────────┘
//          │
//          ▼
// ┌──────────────────┐
// │ Text Chunking    │
// └────────┬─────────┘
//          │
//          ▼
// ┌──────────────────┐
// │ Embeddings       │
// └────────┬─────────┘
//          │
//          ▼
// ┌──────────────────┐
// │ Vector Database  │
// └────────┬─────────┘
//          │
//          ▼
//      Retrieval
//          │
//          ▼
//    Context Injection
//          │
//          ▼
//         LLM

app.post('/pdf-loader', async (req, res) => {
  const question = req.body.messages;
  if (!question) {
    return res.status(400).json({ error: 'question is required' });
  }
  // Here you would typically process the userMessage and generate a response

  const document = await loadPdfDocument('./WPS 365.pdf');

  console.log(document.content);

  try {
    const response = await openai.chat.completions.create({
      model: 'gpt-3.5-turbo',
      messages: [
        {
          role: 'system',
          content: `
            You are a helpful school assistant.

            Answer the question only using the provided context.

            If the answer cannot be found in the context,
            say "I don't have enough information."
          `,
        },
        {
          role: 'system',
          content: `Context:\n${document.content}`,
        },
        ...question,
      ],
      stream: true,
    });

    res.setHeader('Content-Type', 'text/plain; charset=utf-8');
    res.setHeader('Transfer-Encoding', 'chunked');

    for await (const chunk of response) {
      const content = chunk.choices[0]?.delta?.content || '';

      if (content) {
        res.write(content);
        console.log('Streaming content:', content);
      }
    }

    res.end();
  } catch (error) {
    console.error('Error occurred:', error);
    return res.status(500).json({ error: 'Internal Server Error' });
  }
});

// ~500 characters keeps each chunk small enough to embed well, but big enough to carry meaning.
const CHUNK_SIZE = 10;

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

// The shared pipeline: chunk any text, embed the chunks, keep them in the store.
async function indexText(text, metadata) {
  const chunks = recursiveSplit(text, CHUNK_SIZE).filter((chunk) => chunk.trim());

  // One batched call is much faster than embedding chunks one at a time.
  const embeddings = await generateHuggingFaceEmbedding(chunks);

  chunks.forEach((chunk, i) => {
    vectorStore.push({
      text: chunk,
      embedding: embeddings[i],
      metadata,
    });
  });

  console.log(
    `Indexed ${chunks.length} chunks from ${metadata.source} ` +
      `(${embeddings[0].length} dimensions each)`
  );
  // console.log('vectorStore---------', JSON.stringify(vectorStore));

  // console.log('Dimension:', embeddings.length);
  // console.log(embeddings.slice(0, 10));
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

// await buildVectorStore('./WPS 365.pdf');

const paragraph = `
  School: ABC International School

  Class: 10-A
  Mathematics Teacher: Rahul Sharma
  English Teacher: Priya Singh
  Total Students: 35
`;

await buildVectorStoreFromText(paragraph, 'school-info');
