// Embeddings from a locally running Ollama server.
// Pull the model once:  ollama pull nomic-embed-text
export const EMBEDDING_MODEL = process.env.OLLAMA_EMBEDDING_MODEL || 'nomic-embed-text';

const BASE_URL = process.env.OLLAMA_BASE_URL || 'http://127.0.0.1:11434';

/**
 * Embed one string, or a batch of strings.
 * Returns number[] for a string, number[][] for an array.
 */
export async function generateEmbedding(text) {
  const texts = Array.isArray(text) ? text : [text];

  // /api/embed (not the older /api/embeddings) takes a batch and returns
  // { embeddings: number[][] } in the same order as the input.
  const response = await fetch(`${BASE_URL}/api/embed`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      model: EMBEDDING_MODEL,
      input: texts,
    }),
  });

  if (!response.ok) {
    throw new Error(
      `Ollama embedding failed (${response.status}): ${await response.text()}. ` +
        `Is Ollama running at ${BASE_URL}?`
    );
  }

  const data = await response.json();

  return Array.isArray(text) ? data.embeddings : data.embeddings[0];
}
