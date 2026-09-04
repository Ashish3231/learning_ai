// The fixed pipeline, kept for comparison: always rewrite, always search,
// always the same number of chunks. ADAPTIVE_RAG=false serves /chat from here
// instead, which is the way to see what the routing is buying you.
import { condenseQuestion } from './condense.js';
import { searchByVector, toContext, toSources } from './search.js';

// Three chunks is enough context for a focused question without burying the
// answer in near-misses.
const TOP_K = Number(process.env.TOP_K || 3);

/** Same return shape as adaptiveRetrieve(), minus the routing decisions. */
export async function fixedRetrieve(history, question) {
  const standaloneQuestion = await condenseQuestion(history, question);

  const matches = await searchByVector(standaloneQuestion, TOP_K);

  console.log(`Retrieved ${matches.length} chunks for: "${standaloneQuestion}"`);

  return {
    context: toContext(matches),
    sources: toSources(matches),
    matches,
    standaloneQuestion,
  };
}
