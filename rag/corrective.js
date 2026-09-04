// Corrective RAG: check the retrieval before trusting it, and retry when it is
// not good enough.
//
// Adaptive RAG decides how hard to search *before* searching. It has no idea
// whether the search worked, because nothing looks at what came back — a topK
// of 8 returns 8 rows against a corpus that holds nothing on the subject, and
// those 8 rows go into the prompt exactly as if they answered the question.
//
// This layer closes that loop:
//
//   1. retrieve            whatever the pipeline underneath does (adaptive or fixed)
//   2. evaluate + grade    is each chunk relevant, partial or irrelevant?  (grade.js)
//   3. verdict             correct / ambiguous / incorrect
//   4. correct             rewrite the query (rewrite.js) and search again, with a
//                          different strategy: hybrid first, then multi-query
//   5. merge               keep what earned its place, from either round
//
// A `correct` verdict short-circuits at step 3, which is the usual case, so the
// cost of the loop on a working retrieval is one small grading call. The
// expensive path only runs when the alternative was a wrong answer.
//
// What it will not do is invent context. If both rounds come back irrelevant,
// the prompt gets no context at all and the model says it does not know —
// having *checked* that it does not, rather than having failed to notice.
import { gradeMatches } from './grade.js';
import { rewriteQuery } from './rewrite.js';
import { hybridSearch, keyOf, multiQuerySearch, toContext, toSources } from './search.js';

// How many correction rounds a question may cost, at one rewrite call plus one
// search each. One is nearly always enough: the second round is for a query
// whose vocabulary was doubly wrong.
const MAX_CORRECTIONS = Number(process.env.CRAG_MAX_CORRECTIONS || 1);

// The searches a correction round falls back to, in order. Hybrid first,
// because a vector search that found nothing has already shown that meaning
// alone is not landing, and the keyword half is what catches a term the
// rewriter has just supplied. Multi-query second: broader, and a whole extra
// LLM call, so it is the last thing tried and not the first.
const FALLBACK_STRATEGIES = (process.env.CRAG_FALLBACK_STRATEGIES || 'hybrid,multi_query')
  .split(',')
  .map((name) => name.trim())
  .filter(Boolean);

const SEARCHES = {
  hybrid: hybridSearch,
  multi_query: multiQuerySearch,
};

// A fallback search asks for a few more rows than the first one did: it is
// running because the first pass came back thin, and the grader drops whatever
// does not deserve to be in the prompt anyway.
const FALLBACK_TOP_K = Number(process.env.CRAG_FALLBACK_TOP_K || 6);

// Two rounds of retrieval can produce more chunks than any answer needs. The
// cap is on what reaches the prompt, after grading and ordering, so what is
// dropped is always the least useful of what we have.
const MAX_CHUNKS = Number(process.env.CRAG_MAX_CHUNKS || 8);

/** Relevant chunks come before partial ones, whatever search turned them up. */
const GRADE_ORDER = { relevant: 0, partial: 1, irrelevant: 2 };

/**
 * Retrieve, grade, and correct.
 *
 * @param {Array} history — the conversation, for the pipeline underneath.
 * @param {string} question — as the user typed it.
 * @param {Function} baseRetrieve — adaptiveRetrieve or fixedRetrieve; whichever
 *   one runs, this wraps it. It supplies the first round of matches.
 * @returns the same shape either of them returns — context, sources,
 *   standaloneQuestion, routing — plus:
 *
 *   quality.retrieval   how good the context is, before the answer exists
 *   correction          what this layer did about it, and what that cost
 */
export async function correctiveRetrieve(history, question, baseRetrieve) {
  const startedAt = Date.now();

  const base = await baseRetrieve(history, question);

  // Nothing was retrieved, by design — chit-chat, or a question the
  // conversation already answers. There is no retrieval to evaluate, and
  // grading an empty list would only bill a call to say so.
  if (base.routing && base.routing.retrieved === false) {
    return { ...base, correction: { applied: false, reason: 'no-retrieval' } };
  }

  // Retrieval ran against the condensed question, so that is the question the
  // chunks have to be relevant *to*.
  const query = base.standaloneQuestion || question;

  const initial = await gradeMatches(query, base.matches ?? []);

  const attempts = [
    {
      query,
      strategy: base.routing?.strategy ?? 'vector',
      verdict: initial.verdict,
      found: (base.matches ?? []).length,
      kept: initial.kept.length,
      gradedBy: initial.by,
    },
  ];

  let kept = initial.kept;
  let verdict = initial.verdict;

  // Rated the same way in both paths — over the chunks actually being sent, so
  // the number means the same thing whether or not a correction round ran.
  let quality = rate(kept, [initial]);

  const tried = [query];

  // The correction rounds. A `correct` verdict never enters this loop.
  for (let round = 0; verdict !== 'correct' && round < MAX_CORRECTIONS; round += 1) {
    const strategy = FALLBACK_STRATEGIES[round] ?? FALLBACK_STRATEGIES.at(-1);

    const search = SEARCHES[strategy];

    if (!search) {
      break;
    }

    const rewritten = await rewriteQuery(query, tried);

    // No new query means no new chunks — the same words return the same rows,
    // and a second search would be a round trip spent confirming that.
    if (!rewritten) {
      break;
    }

    tried.push(rewritten);

    const found = await search(rewritten, FALLBACK_TOP_K);

    // Graded against the rewritten query, because that is what was searched —
    // and the rewrite is only a good one if what it found answers the question
    // the user actually asked, so the original is what the grader is shown.
    const retry = await gradeMatches(query, found);

    attempts.push({
      query: rewritten,
      strategy,
      verdict: retry.verdict,
      found: found.length,
      kept: retry.kept.length,
      gradedBy: retry.by,
    });

    // Both rounds' keepers, deduplicated. The first round's chunks were graded
    // too, and a partial from it is worth more than nothing from this one.
    kept = merge(kept, retry.kept);

    verdict = better(verdict, retry.verdict);

    // Quality is reported for the context that is actually being sent, so it
    // is recomputed over the merged set rather than carried over from a round.
    quality = rate(kept, [initial, retry]);
  }

  const context = kept.slice(0, MAX_CHUNKS);

  const correction = {
    applied: attempts.length > 1,
    verdict,
    initialVerdict: initial.verdict,
    attempts,
    ms: Date.now() - startedAt,
  };

  console.log(
    `Corrective: ${initial.verdict}` +
      (correction.applied ? ` -> ${verdict} after ${attempts.length - 1} correction(s)` : '') +
      `, ${context.length} chunk(s) kept, score ${quality.score}, ${correction.ms}ms`
  );

  return {
    ...base,
    // Rebuilt from what survived grading, not from what the search returned.
    // This is the whole point of the layer: an irrelevant chunk never reaches
    // the prompt, and never appears in `sources` as though it had.
    context: toContext(context),
    sources: toSources(context),
    matches: context,
    quality: {
      retrieval: {
        // 0 when nothing survived grading — which is a result, not a failure.
        score: quality.score,
        verdict,
        // How much of the searching was worth paying for. A low precision with
        // a high score is a precise context bought with a lot of rows.
        precision: quality.precision,
        chunks: context.length,
        retrieved: quality.retrieved,
        ...quality.counts,
      },
    },
    correction,
  };
}

/**
 * Two rounds of keepers, as one list.
 *
 * Ordered by grade and then by the order they arrived, deliberately *not* by
 * score: the first round's scores are cosine similarities and a hybrid round's
 * are fused text ranks, so sorting the two together would be comparing numbers
 * that mean different things. Position within a round is the comparable signal.
 */
function merge(first, second) {
  const byKey = new Map();

  [...first, ...second].forEach((match, arrival) => {
    const key = keyOf(match);

    const existing = byKey.get(key);

    // The same chunk found twice keeps its better grade — two searches agreeing
    // it is relevant is not a reason to demote it.
    if (!existing || GRADE_ORDER[match.grade] < GRADE_ORDER[existing.match.grade]) {
      byKey.set(key, { match, arrival: existing?.arrival ?? arrival });
    }
  });

  return [...byKey.values()]
    .sort(
      (a, b) => GRADE_ORDER[a.match.grade] - GRADE_ORDER[b.match.grade] || a.arrival - b.arrival
    )
    .map((entry) => entry.match);
}

/** `correct` beats `ambiguous` beats `incorrect`. */
function better(a, b) {
  const rank = { correct: 0, ambiguous: 1, incorrect: 2 };

  return rank[a] <= rank[b] ? a : b;
}

/**
 * Retrieval quality: two numbers, because they answer two different questions.
 *
 *   score      how good the context being sent is — the weighted mean of its
 *              grades. 1.0 is a prompt whose every passage answers the
 *              question, 0 is a prompt with no context at all.
 *   precision  how much of the searching was worth paying for: the share of
 *              retrieved rows that survived grading. A high score with a low
 *              precision is a clean context bought with a lot of rows, which is
 *              a working pipeline with topK set too wide.
 */
function rate(kept, rounds) {
  const counts = { relevant: 0, partial: 0, irrelevant: 0 };

  for (const match of kept) {
    counts[match.grade] += 1;
  }

  const retrieved = rounds.reduce((total, round) => total + round.graded.length, 0);

  const weighted = counts.relevant + counts.partial * 0.5;

  return {
    score: kept.length === 0 ? 0 : Number((weighted / kept.length).toFixed(3)),
    precision: retrieved === 0 ? 0 : Number((kept.length / retrieved).toFixed(3)),
    retrieved,
    counts,
  };
}
