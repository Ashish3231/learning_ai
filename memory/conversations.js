// Conversation memory: the part that lets /chat remember what was already said.
//
// Kept in this process, keyed by session id. History is cheap to rebuild — the
// client still has it — which is why it lives in a Map and not in Postgres the
// way the embeddings do. Swap this module for a table or Redis when history
// has to survive a restart or be shared by a second instance; the four
// functions below are the whole surface.
import { randomUUID } from 'crypto';

// How many question/answer pairs are carried into the next prompt. Older turns
// are dropped: they cost tokens on every request and rarely change the answer.
const HISTORY_TURNS = Number(process.env.HISTORY_TURNS || 5);

// A session is forgotten after this long without a message...
const TTL_MS = Number(process.env.SESSION_TTL_MINUTES || 60) * 60_000;

// ...and the least recently used are evicted past this many, so a busy day
// cannot grow the process without bound.
const MAX_SESSIONS = Number(process.env.MAX_SESSIONS || 1000);

/** id -> { messages: [{ role, content }], updatedAt } */
const sessions = new Map();

export function createSessionId() {
  return randomUUID();
}

/**
 * Whether a client-supplied id is one this server could have issued. An id is
 * echoed back in a response header, and an unchecked string from a request body
 * is a bad thing to put there.
 */
export function isSessionId(value) {
  return typeof value === 'string' && /^[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$/.test(value);
}

/**
 * The recent turns of a conversation, oldest first, ready to splice into a
 * prompt or to hand back to a client. Unknown or expired ids simply start a
 * new conversation.
 *
 * A copy, not the stored array: appendTurn pushes onto that one and swaps it
 * out when trimming, so a caller holding the original would see both.
 */
export function getHistory(sessionId) {
  expire();

  console.log(`getHistory(${sessionId}) => ${sessions.get(sessionId)?.messages.length ?? 0} turns`);

  return (sessions.get(sessionId)?.messages ?? []).map((turn) => ({ ...turn }));
}

/** Record one exchange, and start the session if this was its first message. */
export function appendTurn(sessionId, question, answer) {
  const session = sessions.get(sessionId) ?? { messages: [], updatedAt: 0 };

  session.messages.push({ role: 'user', content: question });
  session.messages.push({ role: 'assistant', content: answer });

  // Trim on write, so a long-running conversation holds a bounded array.
  if (session.messages.length > HISTORY_TURNS * 2) {
    session.messages = session.messages.slice(-HISTORY_TURNS * 2);
  }

  session.updatedAt = Date.now();

  // Delete before setting: a Map iterates in insertion order, so re-inserting
  // on every write keeps the oldest entry first — which is what lets expire()
  // and the eviction below stop at the first entry they want to keep.
  sessions.delete(sessionId);
  sessions.set(sessionId, session);

  while (sessions.size > MAX_SESSIONS) {
    sessions.delete(sessions.keys().next().value);
  }
}

/**
 * Every conversation currently in memory, most recently used first. Metadata
 * only — what was said stays in the session.
 *
 * Note what an id is: the whole of a conversation's security. Anyone holding
 * one can continue that conversation and read its history back. Listing them
 * is a debugging convenience, fine on localhost; put it behind auth, or take
 * it out, before this serves anyone but you.
 */
export function listSessions() {
  expire();

  const now = Date.now();

  // Insertion order runs least-recently-used first, so reverse it.
  return [...sessions].reverse().map(([sessionId, session]) => ({
    sessionId,
    // appendTurn writes a question and an answer together, so this is exact.
    turns: session.messages.length / 2,
    lastMessageAt: new Date(session.updatedAt).toISOString(),
    idleSeconds: Math.round((now - session.updatedAt) / 1000),
  }));
}

/** Forget one conversation. Returns whether there was anything to forget. */
export function resetSession(sessionId) {
  return sessions.delete(sessionId);
}

/** Drop idle sessions. Cheap: it stops at the first one still alive. */
function expire() {
  const cutoff = Date.now() - TTL_MS;

  for (const [id, session] of sessions) {
    if (session.updatedAt >= cutoff) {
      break;
    }

    sessions.delete(id);
  }
}
