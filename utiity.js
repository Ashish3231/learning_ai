import fs from 'fs/promises';
import { PDFParse } from 'pdf-parse';
import { pipeline } from '@huggingface/transformers';

export async function loadPdfDocument(filePath) {
  const buffer = await fs.readFile(filePath);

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

// Small, fast sentence-transformer. Runs locally, no API key, 384 dimensions.
const EMBEDDING_MODEL = 'Xenova/all-MiniLM-L6-v2';

let extractor = null;

async function getExtractor() {
  if (!extractor) {
    console.log('Loading Hugging Face embedding model...');

    // First call downloads the model into node_modules/.cache, later calls reuse it.
    extractor = await pipeline('feature-extraction', EMBEDDING_MODEL);
  }

  return extractor;
}

/**
 * Embed one string, or a batch of strings.
 * Returns number[] for a string, number[][] for an array.
 */
export async function generateHuggingFaceEmbedding(text) {
  const extract = await getExtractor();

  const texts = Array.isArray(text) ? text : [text];

  const output = await extract(texts, {
    pooling: 'mean',
    normalize: true,
  });

  // output.data is one flat Float32Array of rows x dimensions.
  const [rows, dimensions] = output.dims;

  const embeddings = [];
  for (let i = 0; i < rows; i++) {
    embeddings.push(Array.from(output.data.slice(i * dimensions, (i + 1) * dimensions)));
  }

  return Array.isArray(text) ? embeddings : embeddings[0];
}

// The model already returns normalised vectors, so cosine similarity is just a dot product.
export function cosineSimilarity(a, b) {
  let dot = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
  }
  return dot;
}
