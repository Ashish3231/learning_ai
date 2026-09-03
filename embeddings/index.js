// Picks the embedding provider, once, for everything that needs one.
//
// Every module in this folder exports the same generateEmbedding(text) that
// takes a string or an array of strings, so swapping providers is one env var.
// The import is dynamic so the unused providers are never loaded (the Hugging
// Face one in particular pulls in the whole ONNX runtime).
import '../env.js';

const PROVIDERS = {
  huggingface: './huggingface.js',
  openai: './openai.js',
  gemini: './gemini.js',
  ollama: './ollama.js',
};

const PROVIDER = process.env.EMBEDDING_PROVIDER || 'huggingface';

if (!PROVIDERS[PROVIDER]) {
  console.error(
    `Unknown EMBEDDING_PROVIDER "${PROVIDER}". Use one of: ${Object.keys(PROVIDERS).join(', ')}.`
  );
  process.exit(1);
}

export const { generateEmbedding, EMBEDDING_MODEL } = await import(PROVIDERS[PROVIDER]);

// Stored alongside the vectors so a later run can check it is reading vectors
// the current model can actually be compared against.
export const EMBEDDER = { provider: PROVIDER, model: EMBEDDING_MODEL };

console.log(`Embeddings: ${PROVIDER} (${EMBEDDING_MODEL})`);
