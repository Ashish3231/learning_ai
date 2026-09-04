// Retrieval quality is not answer quality, and confusing the two is how a RAG
// system gets debugged in the wrong place for a week.
//
// They are separate measurements of separate steps, and every combination of
// them happens:
//
//                    | answer is grounded   | answer is not
//   -----------------+----------------------+---------------------------------
//   context is good  | grounded             | missed — the passage was right
//                    |                      | there and the model did not use
//                    |                      | it. A generation problem: prompt,
//                    |                      | model, or context ordering.
//   -----------------+----------------------+---------------------------------
//   context is bad   | unsupported — it     | honest-miss — nothing was found
//                    | answered anyway,     | and it said so. The pipeline
//                    | from what the model  | working exactly as intended, and
//                    | already knew. The    | not a bug to chase.
//                    | dangerous quadrant.  |
//
// Only the top-left is a good answer, and only the bottom-right is a good
// failure. The other two look identical from the outside — a user sees "an
// answer" or "I don't know" either way — which is why the diagnosis is worth
// computing and reporting rather than inferring later from a transcript.
//
// The cheap signals below cost nothing and always run. The LLM judge is one
// extra call and is opt-in, because grading your own homework on every request
// doubles the bill of the endpoint it is measuring.
import { openai, ROUTER_MODEL } from '../llm.js';

const JUDGE_MODEL = process.env.JUDGE_MODEL || ROUTER_MODEL;

// Below this share of its content words appearing in the context, an answer is
// saying things the context did not. Not proof — a correct answer can be
// phrased entirely in its own words — which is why it is a signal reported
// alongside the judge and not a verdict on its own.
const SUPPORT_MIN = Number(process.env.ANSWER_SUPPORT_MIN || 0.35);

// Whether the LLM judge runs by default. Per-request `"evaluate": true` turns
// it on for one call whatever this says.
export const JUDGE_BY_DEFAULT = process.env.ANSWER_QUALITY === 'true';

// The model was told to say exactly this when the context does not cover the
// question. Recognising the refusal is what separates "could not" from "would
// not" — an abstention over good context is a bug, over bad context it is the
// system working.
const ABSTENTIONS = [
  /i don'?t have enough information/i,
  /i do not have enough information/i,
  /\b(the )?context (does not|doesn'?t) (contain|cover|mention|include|provide)/i,
  /\bno (relevant )?information (is )?(available|provided|found)\b/i,
  /\bi (don'?t|do not) know\b/i,
];

// Words too common to say anything about whether a sentence came from the
// context. Short tokens are dropped by length, so this only needs the frequent
// long ones.
const STOPWORDS = new Set([
  'that', 'this', 'with', 'from', 'have', 'has', 'had', 'been', 'were', 'was',
  'will', 'would', 'could', 'should', 'there', 'their', 'they', 'them', 'then',
  'than', 'when', 'what', 'which', 'while', 'about', 'into', 'your', 'you',
  'and', 'the', 'for', 'are', 'not', 'but', 'its', 'it', 'is', 'of', 'in', 'to',
  'according', 'provided', 'information', 'context', 'document', 'documents',
]);

function contentWords(text) {
  return (text.toLowerCase().match(/[a-z0-9][a-z0-9'-]*/g) ?? []).filter(
    (word) => word.length > 3 && !STOPWORDS.has(word)
  );
}

/**
 * The free signals: did it refuse, and how much of what it said appears in the
 * context it was given.
 *
 * @returns {{ abstained: boolean, support: number|null, grounded: boolean|null }}
 *   `support` is 0..1, the share of the answer's content words found in the
 *   context — or null where overlap cannot measure it: an abstention has no
 *   claim in it to support, and "35" has nothing quotable in it either. Both
 *   report `grounded: null`, which means unknown and not ungrounded. Those are
 *   the answers the LLM judge is actually worth its call on.
 */
export function groundingSignals(answer, context) {
  const abstained = ABSTENTIONS.some((pattern) => pattern.test(answer));

  const words = contentWords(answer);

  // Nothing quotable in the answer ("Yes.", "35"): overlap cannot measure it,
  // and reporting a confident 0 would be worse than reporting nothing.
  if (abstained || words.length === 0 || !context) {
    return { abstained, support: null, grounded: null };
  }

  const inContext = new Set(contentWords(context));

  const found = words.filter((word) => inContext.has(word)).length;

  const support = Number((found / words.length).toFixed(3));

  return { abstained: false, support, grounded: support >= SUPPORT_MIN };
}

const JUDGE_PROMPT = `
  You check an answer against the passages it was supposed to be built from.

  Reply with exactly two lines and nothing else:

    supported: yes | partly | no
    reason: <one short sentence>

  "supported" is about the passages alone, never about whether the answer is
  true in general. An answer whose every claim appears in the passages is yes.
  One that adds a claim the passages do not make is partly. One built on
  something other than the passages is no.

  An answer that says it does not have enough information is "yes" when the
  passages indeed do not cover the question, and "no" when they do.
`;

/**
 * The paid signal: ask a model whether the answer is actually supported by the
 * context. Slower and more accurate than word overlap, and one extra call.
 *
 * @returns {Promise<{ supported: string, reason: string }|null>} null when the
 *   call fails — a judge is an observation of the request, never a part of it,
 *   and must not be able to fail one.
 */
export async function judgeAnswer(question, context, answer) {
  try {
    const response = await openai.chat.completions.create({
      model: JUDGE_MODEL,
      temperature: 0,
      messages: [
        { role: 'system', content: JUDGE_PROMPT },
        {
          role: 'user',
          content:
            `Question: ${question}\n\n` +
            `Passages:\n${context || '(none were retrieved)'}\n\n` +
            `Answer: ${answer}`,
        },
      ],
    });

    const text = response.choices[0]?.message?.content ?? '';

    const supported = /supported:\s*(yes|partly|no)/i.exec(text)?.[1]?.toLowerCase();

    const reason = /reason:\s*(.+)/i.exec(text)?.[1]?.trim();

    if (!supported) {
      return null;
    }

    return { supported, ...(reason ? { reason } : {}) };
  } catch (error) {
    console.error('Answer judging failed, reporting the free signals only:', error.message);

    return null;
  }
}

/**
 * The two measurements, read together: which quadrant of the table at the top
 * of this file the request landed in.
 *
 * @param {object|undefined} retrieval — quality.retrieval from the corrective layer.
 * @param {object} answer — what groundingSignals and judgeAnswer produced.
 * @returns {string} one of `grounded`, `missed`, `unsupported`, `honest-miss`,
 *   `unmeasured`, `no-retrieval`.
 */
export function diagnose(retrieval, answer) {
  // Retrieval was deliberately skipped, so there is no context to be grounded
  // in and nothing to diagnose. Answering from the conversation is the whole
  // intent of that route.
  if (!retrieval) {
    return 'no-retrieval';
  }

  // The judge, when it ran, outranks the overlap heuristic: it read the answer,
  // the heuristic counted words.
  const grounded = answer.judge ? answer.judge.supported !== 'no' : answer.grounded;

  // Only a `correct` verdict means a passage that actually answers the question
  // reached the prompt. `ambiguous` is the on-topic near miss — passages about
  // the right subject with the answer not in them — and an abstention over
  // those is the system working, not the generator failing.
  const contextHasAnswer = retrieval.verdict === 'correct' && retrieval.chunks > 0;

  if (answer.abstained) {
    return contextHasAnswer ? 'missed' : 'honest-miss';
  }

  if (!contextHasAnswer) {
    // It answered without a passage that answers the question. Where the judge
    // read the answer against the passages and disagreed, believe the judge:
    // it saw the answer, the chunk grader only ever saw the passages.
    return answer.judge?.supported === 'yes' ? 'grounded' : 'unsupported';
  }

  // A one-word answer over good context: nothing to count, so nothing is
  // claimed either way. Reporting this as ungrounded would make "35" look like
  // a hallucination, which is the opposite of useful.
  if (grounded === null) {
    return 'unmeasured';
  }

  return grounded ? 'grounded' : 'unsupported';
}

/**
 * Both halves of the answer-side measurement, and the diagnosis they add up to.
 * The one thing server.js has to call.
 *
 * @param {boolean} judge — whether to spend the extra call on the LLM judge.
 * @returns {Promise<{ answer: object, diagnosis: string }>}
 */
export async function evaluateAnswer({ question, context, answer, retrieval, judge }) {
  const signals = groundingSignals(answer, context);

  // The judge is skipped where there is no claim for it to check: an empty
  // answer (a stream that died half way is a transport failure, not a quality
  // one), and an abstention, whose diagnosis `abstained` already settles.
  const verdict =
    judge && answer && !signals.abstained ? await judgeAnswer(question, context, answer) : null;

  const measured = { ...signals, ...(verdict ? { judge: verdict } : {}) };

  return { answer: measured, diagnosis: diagnose(retrieval, measured) };
}
