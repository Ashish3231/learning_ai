/**
 * Cosine similarity between two vectors: 1 = identical direction, 0 = unrelated,
 * -1 = opposite. Written for the general case because not every provider returns
 * normalised vectors (Hugging Face and OpenAI do, Ollama does not).
 */
export function cosineSimilarity(a, b) {
  if (a.length !== b.length) {
    throw new Error(`Vector length mismatch: ${a.length} vs ${b.length}`);
  }

  let dot = 0;
  let magnitudeA = 0;
  let magnitudeB = 0;

  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    magnitudeA += a[i] * a[i];
    magnitudeB += b[i] * b[i];
  }

  const denominator = Math.sqrt(magnitudeA) * Math.sqrt(magnitudeB);

  return denominator === 0 ? 0 : dot / denominator;
}

export default cosineSimilarity;
