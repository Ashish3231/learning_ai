// Step 3 of corrective RAG: the search failed, so ask a different question.
//
// This is not condense.js. That one resolves a follow-up against the
// conversation ("and English?" -> "who teaches English in class 10-A?") and
// runs before anything is searched. This one runs *after* a search came back
// with nothing worth using, and its problem is different: the question is
// already standalone, it simply does not share vocabulary with the document
// that answers it.
//
// Users ask in the words they think in; documents are written in the words an
// institution files things under. "Can I take time off for a funeral?" and
// "bereavement leave entitlement" are the same question, and an embedding of
// the first lands nowhere near a chunk written as the second. Rewriting is the
// step that crosses that gap.
import { openai, ROUTER_MODEL } from '../llm.js';

const REWRITE_MODEL = process.env.REWRITE_MODEL || ROUTER_MODEL;

const REWRITE_PROMPT = `
  You rewrite a search query that failed to find anything useful.

  The question is fine as a question; it just does not match how the document
  is written. Rewrite it the way the document would put it: the formal or
  institutional term instead of the everyday one, the noun phrase instead of
  the sentence, and the specific words a heading or a clause would use.

  Rules:
  - Keep the same subject. Do not answer, narrow, broaden or invent details.
  - Drop the conversational scaffolding ("can you tell me", "I was wondering").
  - Keep any code, id or quoted phrase exactly as it was given.

  Reply with the rewritten query on one line and nothing else.

  Examples:
    "can I take time off for a funeral?"  ->  "bereavement leave entitlement"
    "who do I tell if I am sick?"         ->  "sick leave notification procedure"
    "what does WPS 365 say about pay?"    ->  "WPS 365 salary payment requirements"
`;

/**
 * Rewrite a query that retrieval could not serve.
 *
 * @param {string} question — the query the failed search ran on.
 * @param {string[]} [tried] — queries already searched, so a second correction
 *   round does not spend a call arriving back at one of them.
 * @returns {Promise<string|null>} the rewritten query, or null when there is no
 *   usable new one — the caller then stops correcting rather than searching the
 *   same thing twice.
 */
export async function rewriteQuery(question, tried = []) {
  try {
    const response = await openai.chat.completions.create({
      model: REWRITE_MODEL,
      temperature: 0,
      messages: [
        { role: 'system', content: REWRITE_PROMPT },
        {
          role: 'user',
          content:
            `Query: ${question}` +
            (tried.length > 1
              ? `\nAlready tried, do not repeat: ${tried.map((q) => `"${q}"`).join(', ')}`
              : ''),
        },
      ],
    });

    const rewritten = response.choices[0]?.message?.content?.trim().replace(/^["']|["']$/g, '');

    // A model that ignored the instruction and answered the question instead
    // would send a paragraph to the search. Length is the cheap tell.
    if (!rewritten || rewritten.length > question.length + 120) {
      return null;
    }

    // No new query, no second search: the same words return the same chunks.
    const seen = new Set(tried.map((query) => query.trim().toLowerCase()));

    if (seen.has(rewritten.toLowerCase())) {
      return null;
    }

    console.log(`Rewrote: "${question}" -> "${rewritten}"`);

    return rewritten;
  } catch (error) {
    // The correction round is best-effort. Without a rewrite there is simply
    // nothing better to search for, and the caller answers on what it has.
    console.error('Query rewrite failed, keeping the original:', error.message);

    return null;
  }
}
