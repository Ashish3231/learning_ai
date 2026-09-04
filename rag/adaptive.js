// Adaptive RAG: classify the question first, then decide how much work to do.
//
// A fixed pipeline does the same thing for every message — rewrite it, embed
// it, search, put three chunks in the prompt. But "hi" needs no documents at
// all, and "compare the two teachers and list everything" needs more than three
// chunks from more than one place.
//
// Four decisions come out of the question's type, and each is a place the fixed
// pipeline was overspending or underserving:
//
//   retrieval routing   whether to search at all. Chit-chat and questions about
//                       the conversation skip the embedding call, the database
//                       round trip and the context tokens entirely.
//   dynamic topK        how many chunks to pull, and how many of those are
//                       worth keeping once their scores are in.
//   search strategy     which search to run: meaning, exact words, or several
//                       rephrasings. See search.js.
//   condensing          whether to spend an LLM call rewriting the follow-up.
//                       Pointless if nothing is going to be searched.
import { classifyQuery } from './classify.js';
import { condenseQuestion } from './condense.js';
import { hybridSearch, multiQuerySearch, toContext, toSources, vectorSearch } from './search.js';

// ---------------------------------------------------------------------------
// The routing table
// ---------------------------------------------------------------------------
// One row per query type, and the whole of the policy. This is the first place
// to look when an answer came back with too little or too much context.

const PLANS = {
  chitchat: { retrieve: false, topK: 0, strategy: 'none', condense: false },
  conversational: { retrieve: false, topK: 0, strategy: 'none', condense: false },
  factual: { retrieve: true, topK: 3, strategy: 'vector', condense: true },
  keyword: { retrieve: true, topK: 5, strategy: 'hybrid', condense: true },
  complex: { retrieve: true, topK: 8, strategy: 'multi_query', condense: true },
};

const SEARCHES = {
  vector: vectorSearch,
  hybrid: hybridSearch,
  multi_query: multiQuerySearch,
};

// Whatever the plan and the adjustment below work out to, the result stays
// inside these bounds — a runaway topK is paid for on every following turn too,
// because the answer goes into the history.
const MIN_TOP_K = Number(process.env.ADAPTIVE_MIN_TOP_K || 2);
const MAX_TOP_K = Number(process.env.ADAPTIVE_MAX_TOP_K || 10);

/**
 * The plan's topK, nudged by how much the question is actually asking for.
 * The type sets the ballpark; the length distinguishes "who teaches maths?"
 * from a question with three clauses in it.
 */
function dynamicTopK(base, question) {
  const words = question.trim().split(/\s+/).length;

  let topK = base;

  if (words > 25) {
    topK += 2; // several clauses, likely several answers to find
  } else if (words < 6) {
    topK -= 1; // a short, pointed question: one good chunk usually does it
  }

  return Math.min(MAX_TOP_K, Math.max(MIN_TOP_K, topK));
}

/**
 * Classify, route, search.
 *
 * @returns the context and its sources, plus a `routing` object saying what was
 *   decided and what it cost — the same shape fixedRetrieve() returns, so the
 *   endpoint can await either one.
 */
export async function adaptiveRetrieve(history, question) {
  const startedAt = Date.now();

  const { type, by } = await classifyQuery(question);

  const plan = PLANS[type] ?? PLANS.factual;

  // Route 1: no documents needed. This is the whole saving — no rewrite call,
  // no embedding call, no database query, and no context in the prompt.
  if (!plan.retrieve) {
    console.log(`Route: ${type} (${by}) — no retrieval`);

    return {
      context: '',
      sources: [],
      matches: [],
      routing: {
        type,
        retrieved: false,
        topK: plan.topK, // 0 — nothing was asked of the store
        strategy: plan.strategy, // 'none'
        classifiedBy: by,
        ms: Date.now() - startedAt,
      },
    };
  }

  // Route 2: retrieve. Only now is it worth rewriting a follow-up into a
  // standalone question, because only a search cares about the wording.
  const standaloneQuestion = plan.condense ? await condenseQuestion(history, question) : question;

  const topK = dynamicTopK(plan.topK, standaloneQuestion);

  const search = SEARCHES[plan.strategy];

  const matches = await search(standaloneQuestion, topK);

  const routing = {
    type,
    retrieved: true,
    topK,
    strategy: plan.strategy,
    classifiedBy: by,
    // What was asked for against what survived the relevance filter: a steady
    // gap means topK is set higher than this corpus can use.
    kept: matches.length,
    ms: Date.now() - startedAt,
  };

  console.log(
    `Route: ${type} (${by}) — ${plan.strategy}, topK ${topK}, ` +
      `kept ${matches.length}, ${routing.ms}ms`
  );

  return {
    context: toContext(matches),
    sources: toSources(matches),
    // The rows behind that context. /chat never looks at them; the corrective
    // layer grades them, and re-derives its own context from what survives.
    matches,
    standaloneQuestion,
    routing,
  };
}
