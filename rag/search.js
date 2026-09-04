// The three ways this app can search the documents, and the shaping of what
// comes back. Which one runs is decided in adaptive.js; this file only knows
// how to run them.
import { generateEmbedding, EMBEDDER } from '../embeddings/index.js';
import { keywordChunks, queryChunks } from '../store/pgvector.js';
import { openai, ROUTER_MODEL } from '../llm.js';

// A chunk this far below the best match is noise, not context. Relative, so it
// works whatever similarity scores the embedding model happens to produce.
const SCORE_RATIO = Number(process.env.ADAPTIVE_SCORE_RATIO || 0.6);

// ...and an absolute floor, for when nothing matched well and the best match is
// itself irrelevant. Set it to 0 to keep whatever the search returns.
const MIN_SCORE = Number(process.env.ADAPTIVE_MIN_SCORE || 0.2);

// How many rephrasings a complex question is searched with, the original
// included.
const QUERY_VARIANTS = Number(process.env.ADAPTIVE_QUERY_VARIANTS || 3);

// ---------------------------------------------------------------------------
// The searches
// ---------------------------------------------------------------------------

/** The plain search: embed the question, ask the store for the nearest chunks. */
export async function searchByVector(question, topK) {
  const embedding = await generateEmbedding(question);

  return queryChunks(EMBEDDER, embedding, topK);
}

/**
 * Strategy 1 — meaning only, with the weak tail trimmed off. What most
 * questions want.
 */
export async function vectorSearch(question, topK) {
  return trimByScore(await searchByVector(question, topK));
}

/**
 * Strategy 2 — meaning and exact words together.
 *
 * Embeddings are good at meaning and bad at exact strings: "WPS 365" and
 * "WPS 366" sit almost on top of each other in vector space. When the user
 * wants those characters found, the keyword half is what finds them.
 *
 * The two halves run at the same time, so this costs about what the slower of
 * them costs rather than the sum.
 */
export async function hybridSearch(question, topK) {
  const embedding = await generateEmbedding(question);

  const [byVector, byKeyword] = await Promise.all([
    queryChunks(EMBEDDER, embedding, topK),
    keywordChunks(EMBEDDER, question, topK),
  ]);

  // No score trimming here: the two lists are scored on scales that do not
  // compare, and fusion has already put the agreed-on chunks at the top.
  return fuse([byVector, byKeyword], topK, ['vector', 'keyword']);
}

/**
 * Strategy 3 — ask the same thing several ways.
 *
 * A broad question rarely shares wording with every passage that answers it.
 * Rephrasing costs one small LLM call; the rephrasings are then embedded in a
 * single batched call, so the extra searches are nearly free.
 */
export async function multiQuerySearch(question, topK) {
  const queries = await expandQuery(question);

  const embeddings = await generateEmbedding(queries);

  const lists = await Promise.all(
    embeddings.map((embedding) => queryChunks(EMBEDDER, embedding, topK))
  );

  // Every list came from the same embedding model, so these scores do compare
  // and the weak tail can go.
  return trimByScore(fuse(lists, topK));
}

const EXPAND_PROMPT = `
  You write alternative search queries for a document search.

  Given a question, write different ways of asking the same thing, using the
  words a document might use instead of the words the user chose. Keep each on
  its own line, with no numbering and no other text.
`;

/** The original question plus a couple of rephrasings of it. */
async function expandQuery(question) {
  try {
    const response = await openai.chat.completions.create({
      model: ROUTER_MODEL,
      temperature: 0,
      messages: [
        { role: 'system', content: EXPAND_PROMPT },
        { role: 'user', content: `Question: ${question}\nWrite ${QUERY_VARIANTS - 1} of them.` },
      ],
    });

    const variants = (response.choices[0]?.message?.content ?? '')
      .split('\n')
      .map((line) => line.replace(/^[-*\d.\s]+/, '').trim())
      .filter(Boolean)
      .slice(0, QUERY_VARIANTS - 1);

    return [question, ...variants];
  } catch (error) {
    // A failed expansion is not a failed search: fall back to searching with
    // the question the user actually asked.
    console.error('Query expansion failed, searching the original only:', error.message);

    return [question];
  }
}

// ---------------------------------------------------------------------------
// Ranking and shaping
// ---------------------------------------------------------------------------

/**
 * Drop matches that are much worse than the best one.
 *
 * A search always returns topK rows, whether or not the document has topK
 * relevant passages — the tail is padding that costs tokens and gives the model
 * something irrelevant to be distracted by.
 */
function trimByScore(matches) {
  if (matches.length === 0) {
    return matches;
  }

  const best = matches[0].score;

  // Nothing in the store is close to the question. Returning no context is the
  // honest outcome: the system prompt then has the model say so, rather than
  // dressing up the nearest unrelated passage.
  if (best < MIN_SCORE) {
    return [];
  }

  return matches.filter((match) => match.score >= best * SCORE_RATIO);
}

/** The id a chunk is deduplicated by when two searches both return it. */
export function keyOf(match) {
  return `${match.metadata.source}#${match.metadata.chunkIndex}`;
}

/**
 * Merge several ranked lists into one, by reciprocal rank fusion.
 *
 * Vector similarity and text rank are different numbers on different scales, so
 * they cannot be compared or added. Their *positions* can be: a chunk near the
 * top of both lists is a better answer than one that only tops either. Each
 * list contributes 1/(K + rank), so a high rank helps and a long tail barely
 * moves anything.
 */
function fuse(lists, topK, labels = []) {
  const K = 60; // the usual constant: enough to flatten the tail of a list
  const scores = new Map();
  const best = new Map();

  lists.forEach((list, listIndex) => {
    list.forEach((match, rank) => {
      const key = keyOf(match);

      scores.set(key, (scores.get(key) ?? 0) + 1 / (K + rank + 1));

      // Which searches turned this chunk up. Only worth recording when the
      // lists are different kinds of search: a chunk both of them agree on
      // means something different from one only the keyword half found. The
      // rephrasings of a multi-query search are all the same kind, so it
      // passes no labels and its sources carry no `via`.
      const via = labels[listIndex]
        ? new Set(best.get(key)?.via ?? []).add(labels[listIndex])
        : undefined;

      // Keep the copy with the best score, so what is reported back as `score`
      // stays the most flattering true similarity we saw.
      if (!best.has(key) || match.score > best.get(key).score) {
        best.set(key, { ...match, ...(via ? { via } : {}) });
      } else if (via) {
        best.get(key).via = via;
      }
    });
  });

  return [...scores.entries()]
    .sort((a, b) => b[1] - a[1])
    .slice(0, topK)
    .map(([key]) => best.get(key));
}

/** The retrieved passages, as one block of text for the prompt. */
export function toContext(matches) {
  return matches.map((match) => match.text).join('\n\n---\n\n');
}

/**
 * Which chunks the answer was built from. Cheap to carry, and the fastest way
 * to tell a grounded answer from an invented one.
 */
export function toSources(matches) {
  return matches.map((match) => ({
    source: match.metadata.source,
    chunk: match.metadata.chunkIndex,
    score: Number(match.score.toFixed(3)),
    // Only a fused search has two kinds of score to tell apart.
    ...(match.via ? { via: [...match.via].join('+') } : {}),
  }));
}
