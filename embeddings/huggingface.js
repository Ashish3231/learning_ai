// Local embeddings via @huggingface/transformers. No API key, no network after
// the first run: the model is downloaded once into node_modules/.cache.
import { pipeline } from '@huggingface/transformers';

// Small, fast sentence-transformer. 384 dimensions.
export const EMBEDDING_MODEL = process.env.HF_EMBEDDING_MODEL || 'Xenova/all-MiniLM-L6-v2';

let extractorPromise = null;

function getExtractor() {
  // Cache the promise, not the result, so concurrent callers share one load.
  if (!extractorPromise) {
    console.log(`Loading Hugging Face embedding model (${EMBEDDING_MODEL})...`);
    extractorPromise = pipeline('feature-extraction', EMBEDDING_MODEL);
  }

  return extractorPromise;
}

/**
 * Embed one string, or a batch of strings.
 * Returns number[] for a string, number[][] for an array.
 */
export async function generateEmbedding(text) {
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
