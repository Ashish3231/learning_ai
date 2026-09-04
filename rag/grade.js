// Step 2 of corrective RAG: is what we just retrieved actually any good?
//
// A vector search always returns its topK rows. It has no way of saying "none
// of these answer the question" — the nearest chunk to "what does a bus cost?"
// in a document about leave policy is still *a* chunk, and it is handed to the
// model as though it were context. That is where a confident wrong answer comes
// from: not a bad model, but a prompt whose context was never checked.
//
// So the chunks are graded before they are used, and each one comes back as:
//
//   relevant     answers the question, or a part of it
//   partial      about the right subject, does not contain the answer
//   irrelevant   nothing to do with what was asked
//
// The grades then decide the verdict for the whole retrieval, which is what
// corrective.js routes on. Grading is one small LLM call for the whole batch —
// per-chunk calls would cost more than the answer does.
import { openai, ROUTER_MODEL } from '../llm.js';

// Grading is a short call on short text: the smallest model available is the
// right one, whatever answers the question.
const GRADE_MODEL = process.env.GRADE_MODEL || ROUTER_MODEL;

// How much of each chunk the grader is shown. Relevance is nearly always
// visible in the opening lines, and the whole point of this step is that it
// stays cheaper than the mistake it prevents.
const SNIPPET = Number(process.env.GRADE_SNIPPET || 400);

// Whether `partial` chunks are worth putting in the prompt. They are context
// without the answer in them — useful for a broad question, noise for a
// pointed one.
const KEEP_PARTIAL = process.env.GRADE_KEEP_PARTIAL !== 'false';

// Grades are keyed by the question and the exact chunks graded, so a repeated
// question costs nothing the second time. Bounded, oldest out first.
const MAX_CACHE = Number(process.env.GRADE_CACHE || 300);

/** What each grade is worth when the retrieval is scored as a whole. */
const WEIGHTS = { relevant: 1, partial: 0.5, irrelevant: 0 };

const GRADE_PROMPT = `
  You grade passages retrieved for a question, one line each.

  For every numbered passage reply with its number and one word:

    yes      the passage contains the answer, or part of it
    partly   the passage is about the right subject but does not answer it
    no       the passage has nothing to do with the question

  Judge each passage on its own, against the question as asked. A passage that
  is merely on a related topic is "partly", not "yes". Grade what the passage
  says, never what you happen to know.

  Reply with one line per passage, formatted "1: yes", and nothing else.
`;

const cache = new Map();

function remember(key, value) {
  cache.set(key, value);

  if (cache.size > MAX_CACHE) {
    cache.delete(cache.keys().next().value);
  }
}

/** The chunks graded, in order, so the same set is only ever paid for once. */
function cacheKey(question, matches) {
  const ids = matches.map((match) => `${match.metadata.source}#${match.metadata.chunkIndex}`);

  return `${question.trim().toLowerCase()}::${ids.join(',')}`;
}

/**
 * Grade every retrieved chunk, then the retrieval as a whole.
 *
 * @param {string} question — what retrieval was run for.
 * @param {Array} matches — what it returned, best first.
 * @returns {Promise<{
 *   verdict: 'correct'|'ambiguous'|'incorrect',
 *   graded: Array, kept: Array, score: number, counts: object, by: string
 * }>} `kept` is the subset worth putting in the prompt. `score` is the share of
 *   the retrieved chunks that earned their place — retrieval quality, on its
 *   own, before a word of the answer has been generated.
 */
export async function gradeMatches(question, matches) {
  // Nothing came back. No call to make, and the verdict is not in doubt.
  if (matches.length === 0) {
    return {
      verdict: 'incorrect',
      graded: [],
      kept: [],
      score: 0,
      counts: { relevant: 0, partial: 0, irrelevant: 0 },
      by: 'empty',
    };
  }

  const key = cacheKey(question, matches);

  const cached = cache.get(key);

  if (cached) {
    return { ...summarise(matches, cached), by: 'cache' };
  }

  let labels;

  try {
    labels = await gradeByLlm(question, matches);
  } catch (error) {
    // Grading is a guard on the context, never a reason to fail the request.
    // The safe mistake here is to behave like an ungraded pipeline — keep what
    // was retrieved — rather than to spend a correction round on a verdict we
    // do not actually have.
    console.error('Grading failed, using the retrieval as it stands:', error.message);

    return { ...summarise(matches, matches.map(() => 'relevant')), by: 'skipped' };
  }

  remember(key, labels);

  return { ...summarise(matches, labels), by: 'llm' };
}

/** One call, every chunk, one line of answer each. */
async function gradeByLlm(question, matches) {
  const passages = matches
    .map((match, index) => `[${index + 1}] ${match.text.slice(0, SNIPPET)}`)
    .join('\n\n');

  const response = await openai.chat.completions.create({
    model: GRADE_MODEL,
    // A verdict, not an opinion.
    temperature: 0,
    messages: [
      { role: 'system', content: GRADE_PROMPT },
      { role: 'user', content: `Question: ${question}\n\nPassages:\n\n${passages}` },
    ],
  });

  return parseGrades(response.choices[0]?.message?.content ?? '', matches.length);
}

const WORDS = { yes: 'relevant', partly: 'partial', partial: 'partial', no: 'irrelevant' };

/**
 * "1: yes" -> position 0 is relevant. Anything the model did not grade, or
 * graded in a way we cannot read, counts as `partial`: unread is not the same
 * as unusable, and a wrong `irrelevant` throws away the answer.
 */
function parseGrades(text, count) {
  const labels = new Array(count).fill('partial');

  for (const line of text.split('\n')) {
    const match = /^\s*\[?(\d+)\]?\s*[:.)\-]?\s*(yes|partly|partial|no)\b/i.exec(line.trim());

    if (!match) {
      continue;
    }

    const index = Number(match[1]) - 1;

    if (index >= 0 && index < count) {
      labels[index] = WORDS[match[2].toLowerCase()];
    }
  }

  return labels;
}

/**
 * The grades, turned into the decision corrective.js routes on.
 *
 * The verdict is about whether the answer is *in there*, so it is driven by the
 * best grade and not by the average: one chunk that answers the question is a
 * good retrieval even alongside nine that do not. The average is reported
 * separately as `score`, which is the other question — how much of what we are
 * about to pay tokens for is worth sending.
 */
function summarise(matches, labels) {
  const graded = matches.map((match, index) => ({ ...match, grade: labels[index] }));

  const counts = { relevant: 0, partial: 0, irrelevant: 0 };

  for (const label of labels) {
    counts[label] += 1;
  }

  const kept = graded.filter(
    (match) => match.grade === 'relevant' || (KEEP_PARTIAL && match.grade === 'partial')
  );

  const verdict =
    counts.relevant > 0 ? 'correct' : counts.partial > 0 ? 'ambiguous' : 'incorrect';

  const score = labels.reduce((total, label) => total + WEIGHTS[label], 0) / labels.length;

  return { verdict, graded, kept, score: Number(score.toFixed(3)), counts };
}
