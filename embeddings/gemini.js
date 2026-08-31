// Embeddings via the Gemini API, called over REST so there is no extra
// dependency to install. Needs GEMINI_API_KEY.
export const EMBEDDING_MODEL = process.env.GEMINI_EMBEDDING_MODEL || 'gemini-embedding-001';

const API_BASE = 'https://generativelanguage.googleapis.com/v1beta';

function getApiKey() {
  const key = process.env.GEMINI_API_KEY;

  if (!key) {
    throw new Error('Missing GEMINI_API_KEY. Add it to .env (see .env.example).');
  }

  return key;
}

/**
 * Embed one string, or a batch of strings.
 * Returns number[] for a string, number[][] for an array.
 */
export async function generateEmbedding(text) {
  const texts = Array.isArray(text) ? text : [text];

  const response = await fetch(`${API_BASE}/models/${EMBEDDING_MODEL}:batchEmbedContents`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'x-goog-api-key': getApiKey(),
    },
    body: JSON.stringify({
      requests: texts.map((content) => ({
        model: `models/${EMBEDDING_MODEL}`,
        content: { parts: [{ text: content }] },
        taskType: 'RETRIEVAL_DOCUMENT',
      })),
    }),
  });

  if (!response.ok) {
    throw new Error(`Gemini embedding failed (${response.status}): ${await response.text()}`);
  }

  const data = await response.json();

  const embeddings = data.embeddings.map((entry) => entry.values);

  return Array.isArray(text) ? embeddings : embeddings[0];
}
