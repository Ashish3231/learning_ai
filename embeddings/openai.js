// Embeddings via the OpenAI API. Needs OPENAI_API_KEY.
import OpenAI from 'openai';

// text-embedding-3-small: 1536 dimensions, cheapest of the current models.
export const EMBEDDING_MODEL = process.env.OPENAI_EMBEDDING_MODEL || 'text-embedding-3-small';

let client = null;

function getClient() {
  if (!client) {
    if (!process.env.OPENAI_API_KEY) {
      throw new Error('Missing OPENAI_API_KEY. Add it to .env (see .env.example).');
    }

    client = new OpenAI({ apiKey: process.env.OPENAI_API_KEY });
  }

  return client;
}

/**
 * Embed one string, or a batch of strings.
 * Returns number[] for a string, number[][] for an array.
 */
export async function generateEmbedding(text) {
  const texts = Array.isArray(text) ? text : [text];

  // The API accepts an array, so a batch costs one round trip.
  const response = await getClient().embeddings.create({
    model: EMBEDDING_MODEL,
    input: texts,
  });

  // Results come back unordered in theory; index tells us where each belongs.
  const embeddings = [];
  for (const item of response.data) {
    embeddings[item.index] = item.embedding;
  }

  return Array.isArray(text) ? embeddings : embeddings[0];
}
