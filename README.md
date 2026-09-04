# chatbot

A retrieval-augmented chatbot over a PDF, that holds a conversation.

```
Load a PDF  →  Split into chunks  →  Generate embeddings  →  Store in pgvector
                                                                     ↓
                                     Classify the question: route, topK, search
                                                                     ↓
                                          Retrieve, or don't  ←──────┐
                                                 ↓                   │ rewrite the query,
                                        Grade what came back  ───────┘ search again
                                                 ↓  good enough
   Generate the answer  ←  Send context + history to the LLM
            ↓
      Grade the answer against the context  →  retrieval quality vs. answer quality
            ↓
      Remember the turn  ──────────────  Conversation history  ─────────┘
```

## Running it

The vector store is Postgres with the [pgvector](https://github.com/pgvector/pgvector)
extension. `compose.yaml` runs an image that has it preinstalled; any Postgres
with the extension available works, point `DATABASE_URL` at it.

```sh
npm install
cp .env.example .env       # then fill in OPENAI_API_KEY

npm run db                 # Postgres on :5432 (docker compose up -d)
npm run dev                # the app on :4000
```

The first start downloads the embedding model (~90 MB, once) and indexes
`WPS 365.pdf`. The chunks stay in Postgres, so later starts skip straight to
serving. `npm run db:stop` stops the database; the volume outlives it, so
re-indexing only happens if you drop the table.

## Asking a question

```sh
curl localhost:4000/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"Who teaches Mathematics in class 10-A?"}'
```

```json
{
  "sessionId": "29a2b0fc-e830-4b09-90cc-6a7672c6c6b5",
  "answer": "In class 10-A, Mathematics is taught by Rahul Sharma.",
  "sources": [{ "source": "school-info", "chunk": 0, "score": 0.645 }],
  "history": [
    { "role": "user", "content": "Who teaches Mathematics in class 10-A?" },
    { "role": "assistant", "content": "In class 10-A, Mathematics is taught by Rahul Sharma." }
  ]
}
```

**Send `sessionId` back on the next request, or there is no conversation.** A
request without a valid one starts a fresh conversation, so two calls in a row
are two strangers talking:

```sh
curl localhost:4000/chat \
  -H 'Content-Type: application/json' \
  -d '{"sessionId":"29a2b0fc-...","message":"And English?"}'
```

An id the server did not issue is ignored rather than trusted and a new one is
minted — so a typo'd id looks exactly like forgetting to send one.

`sources` names the chunks the answer was built from, which is the quickest way
to tell a grounded answer from an invented one. `standaloneQuestion` appears
when the follow-up was rewritten before retrieval — see below.

`history` is the conversation as it now stands, this exchange included, so a UI
can render the transcript from the reply without keeping a second copy of it. It
is the same window the model was given: the last `HISTORY_TURNS` exchanges, so
it stops growing once a conversation passes that length.

`DELETE /chat/<sessionId>` forgets a conversation.

### Which conversations are alive

```sh
curl localhost:4000/sessions
```

```json
{
  "count": 2,
  "sessions": [
    {
      "sessionId": "bb117d5a-0163-4e2d-bfe8-77219cfbdff6",
      "turns": 2,
      "lastMessageAt": "2026-09-02T11:21:59.633Z",
      "idleSeconds": 0
    },
    {
      "sessionId": "f8403b4b-97f2-4965-846b-f3d005980dde",
      "turns": 1,
      "lastMessageAt": "2026-09-02T11:21:57.428Z",
      "idleSeconds": 2
    }
  ]
}
```

Most recently used first — the order they are evicted in, backwards. Metadata
only; what was said stays in the session. A conversation leaves this list when
it is deleted, when `SESSION_TTL_MINUTES` passes without a message, or when it
is the oldest and `MAX_SESSIONS` is reached. A restart empties it.

A session id is the whole of a conversation's security — anyone holding one can
continue it and read its history back — so listing every id is a thing to do on
localhost. Put it behind auth, or take it out, before this serves anyone but you.

### Streaming

Pass `"stream": true` and the answer streams back token by token as plain text,
which is what a chat UI wants. A stream has nowhere to put anything but the
answer, so the id comes back in the `X-Session-Id` response header instead, and
there is no `sources` or `history`:

```sh
curl -N localhost:4000/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"Who teaches Mathematics?","stream":true}'
```

`POST /pdf-loader` takes the same body but skips retrieval and puts the whole
PDF in the prompt — a useful comparison, and fine while a document is small.

## What makes it conversational

"And English?" is not a searchable question. It shares almost no words with the
chunk that answers it, and "how many students are in her class?" shares none at
all — embed either one as it stands and retrieval comes back with near-misses.

So before anything is retrieved, the follow-up is rewritten into a question that
stands on its own, using the conversation so far:

```
Condensed: "And English?" -> "Who teaches English in class 10-A at ABC International School?"
Condensed: "How many students are in her class?" -> "How many students are in Priya Singh's class?"
```

That rewrite is one extra LLM call, skipped on the first question of a
conversation, and it is most of what separates a conversation from a series of
unrelated questions. The rewritten question is used **only** for retrieval — the
model still sees what was actually typed, along with the recent history, so the
answer reads as a reply rather than an unprompted lecture.

The last `HISTORY_TURNS` exchanges are carried forward. Older ones are dropped:
they cost tokens on every request and rarely change the answer.

## Adaptive retrieval

The fixed pipeline does the same work for every message: rewrite it, embed it,
search, put three chunks in the prompt. But "hi" needs no documents at all, and
"compare the two teachers and list everything you have" needs more than three
chunks from more than one place.

So each question is classified first, and four things follow from the answer:

| Type | Retrieve? | topK | Search |
| --- | --- | --- | --- |
| `chitchat` — "hi", "thanks" | no | – | – |
| `conversational` — "what's my name?" | no | – | – |
| `factual` — one fact to look up | yes | 3 | vector |
| `keyword` — an exact code or quoted phrase | yes | 5 | hybrid |
| `complex` — a comparison, a summary, a list | yes | 8 | multi-query |

Every reply carries that row of the table back, whichever way it was routed:

```json
"routing": {
  "type": "complex",
  "retrieved": true,
  "topK": 8,
  "strategy": "multi_query",
  "classifiedBy": "rules",
  "kept": 6,
  "ms": 412
}
```

A question that skipped retrieval reports the same four fields — `"retrieved":
false`, `"topK": 0`, `"strategy": "none"` — so a client never has to special-case
that branch. `kept` is only there when something was actually searched.

**Query classification.** Plain rules catch the obvious cases for free —
greetings, `"quoted phrases"`, code-shaped tokens like `WPS 365`, words like
*compare* and *summarize*. Only what the rules cannot place costs an LLM call,
and that answer is cached, so the same question is never classified twice.
`classifiedBy` says who decided: `rules`, `llm` or `cache`.

**Retrieval routing.** `chitchat` and `conversational` skip retrieval entirely —
no rewrite call, no embedding call, no database query, and no context in the
prompt. The conversation already holds the answer.

**Dynamic topK.** The type sets the ballpark and the question's length nudges
it: a question with three clauses gets more, a short pointed one gets fewer,
always inside `ADAPTIVE_MIN_TOP_K`..`ADAPTIVE_MAX_TOP_K`. Then the tail is
trimmed — search returns `topK` rows whether or not the document holds `topK`
relevant passages, and a chunk far below the best match is noise the model has
to work around. `kept` against `topK` is the gap; a steady one means `topK` is
set higher than the corpus can use. If even the best match is below
`ADAPTIVE_MIN_SCORE`, nothing is passed on and the model says it does not know,
rather than dressing up the nearest unrelated passage.

**Search strategy.** Three of them:

- `vector` — one embedding, one search. Meaning, which is what most questions want.
- `hybrid` — vector search and Postgres full-text search at the same time, merged
  by [reciprocal rank fusion](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf).
  Embeddings are good at meaning and bad at exact strings: `WPS 365` and `WPS 366`
  sit almost on top of each other in vector space. Each source says which search
  found it — `"via": "vector+keyword"` is a chunk both agreed on.
- `multi_query` — the question is rephrased a couple of ways, all of them embedded
  in one batched call, each searched, and the lists fused. A broad question rarely
  shares wording with every passage that answers it.

**Cost and latency.** Chit-chat now costs one LLM call instead of three (classify
by rule, no rewrite, no embedding, no search), and answers in about a millisecond
of routing. The two halves of a hybrid search run concurrently, so it costs the
slower of them rather than the sum. Rephrasings are embedded in a single batched
call. Classifications are cached. And retrieving 3 chunks instead of 8 for a
simple question is prompt tokens saved on that turn *and* every later turn it
stays in the history for.

Routing is an optimisation and never a reason to fail: a classifier or expansion
call that errors falls back to the plain vector path. `ADAPTIVE_RAG=false` turns
the whole thing off and restores the fixed pipeline, which is the way to see what
the routing is buying you.

## Corrective retrieval

Adaptive routing decides how hard to search *before* searching, and then nothing
looks at what came back. That is the gap: a vector search always returns its
`topK` rows, and it has no way of saying "none of these answer the question".
Ask a document about school timetables what a bus pass costs and you still get
three chunks, handed to the model as though they were context. A confident wrong
answer usually starts there — not with a bad model, but with a prompt whose
context nobody checked.

So the retrieval is checked before it is used:

```
retrieve  →  grade each chunk  →  verdict  →  correct  →  merge  →  answer
                                     │           ↑
                                     └───────────┘  only when it was not good enough
```

**Retrieval evaluation and relevance grading.** Every retrieved chunk is graded
against the question in one batched LLM call — per-chunk calls would cost more
than the answer does:

| Grade | Meaning |
| --- | --- |
| `relevant` | contains the answer, or part of it |
| `partial` | about the right subject, does not contain the answer |
| `irrelevant` | nothing to do with what was asked |

The grades give the retrieval a verdict: `correct` if anything was graded
relevant, `ambiguous` if only partials came back, `incorrect` if nothing did.
The verdict is driven by the *best* grade rather than the average, because one
chunk that answers the question is a good retrieval even alongside nine that do
not. Gradings are cached by question and chunk set, so a repeated question is
free the second time — 6ms instead of 3s.

**Query rewriting.** An `ambiguous` or `incorrect` verdict means the search
missed, and searching the same words again would return the same rows. So the
query is rewritten first — not the way `condense.js` rewrites a follow-up, which
happens before any search and resolves pronouns against the conversation, but
the other problem: a standalone question in the wrong vocabulary. Users ask in
the words they think in, documents are written in the words an institution files
things under.

```
Rewrote: "What does a monthly school bus pass cost for students?"
      -> "monthly student school bus pass cost"
```

**Fallback retrieval.** The rewritten query is searched with a *different*
strategy, because repeating the one that just failed is not a fallback. Hybrid
search goes first: a vector search that found nothing has already shown that
meaning alone is not landing, and the keyword half is what catches the term the
rewriter just supplied. Multi-query is second — broader, and a whole extra LLM
call, so it is the last thing tried and not the first. Both rounds' keepers are
merged, deduplicated, relevant before partial.

They are merged **by grade and arrival order, not by score**, deliberately: the
first round's scores are cosine similarities and a hybrid round's are fused text
ranks, and sorting those together compares numbers that mean different things.

**It will not invent context.** If both rounds come back irrelevant, the prompt
gets no context at all and the model says it does not know — having *checked*
that it does not, rather than having failed to notice. The same question, with
grading off and on:

```
CORRECTIVE_RAG=false   sources: [{ "source": "school-info", "score": 0.26 }]
CORRECTIVE_RAG=true    sources: []
```

Both abstained here, because the system prompt is already strict — but ungraded,
an irrelevant chunk was still paid for in tokens *and* reported in `sources` as
though the answer had been built from it. `sources` is only trustworthy if
something checked it.

**What it costs.** A `correct` verdict — the usual case — short-circuits before
any of the correction machinery, so a working retrieval costs one small grading
call on a cheap model. The expensive path only runs where the alternative was a
wrong answer. `CORRECTIVE_RAG=false` removes the layer, which is how to see what
the checking is buying you.

Every reply carries what happened:

```json
"correction": {
  "applied": true,
  "verdict": "ambiguous",
  "initialVerdict": "incorrect",
  "attempts": [
    { "query": "What does a monthly school bus pass cost for students?",
      "strategy": "vector", "verdict": "incorrect", "found": 1, "kept": 0, "gradedBy": "llm" },
    { "query": "monthly student school bus pass cost",
      "strategy": "hybrid", "verdict": "ambiguous", "found": 6, "kept": 1, "gradedBy": "llm" }
  ],
  "ms": 6661
}
```

A question that skipped retrieval reports `{ "applied": false, "reason":
"no-retrieval" }` — there is nothing to evaluate, and grading an empty list
would only bill a call to say so.

## Retrieval quality vs. answer quality

These are two different measurements of two different steps, and confusing them
is how a RAG system gets debugged in the wrong place for a week. Every
combination of them happens:

|  | **answer is grounded** | **answer is not** |
| --- | --- | --- |
| **context is good** | `grounded` | `missed` — the passage was right there and the model did not use it. A generation problem: the prompt, the model, or the context ordering. Not the retriever. |
| **context is bad** | `unsupported` — it answered anyway, from what the model already knew. The dangerous quadrant. | `honest-miss` — nothing was found and it said so. The pipeline working exactly as intended, and not a bug to chase. |

Only the top-left is a good answer and only the bottom-right is a good failure.
The other two look identical from outside — a user sees "an answer" or "I don't
know" either way — which is why the diagnosis is worth computing rather than
inferring from a transcript later.

**Retrieval quality** falls out of the grading, so it costs nothing extra and is
on every reply:

```json
"quality": {
  "retrieval": {
    "score": 1, "verdict": "correct", "precision": 1,
    "chunks": 1, "retrieved": 1, "relevant": 1, "partial": 0, "irrelevant": 0
  },
  "answer": { "abstained": false, "support": 0.875, "grounded": true },
  "diagnosis": "grounded"
}
```

`score` is how good the context being sent is — the weighted mean of its grades,
`1.0` for a prompt whose every passage answers the question. `precision` is a
different question: the share of retrieved rows that survived grading. A high
score with a low precision is a clean context bought with a lot of rows, which
is a working pipeline with `topK` set too wide.

**Answer quality** has a free half and a paid half. The free half always runs:
whether the answer was an abstention, and what share of its content words appear
in the context. The paid half is an LLM judge that reads the answer against the
passages, one extra call, off unless a request asks for it:

```sh
curl localhost:4000/chat -H 'Content-Type: application/json'   -d '{"message":"Who teaches Mathematics?","evaluate":true}'
```

```json
"judge": { "supported": "yes", "reason": "The answer directly states..." }
```

`ANSWER_QUALITY=true` turns it on for every request. The judge is skipped where
there is no claim to check — an abstention, or an empty answer — and where it
disagrees with the word-overlap heuristic it wins, because it read the answer
and the heuristic counted words.

Word overlap cannot measure everything, and says so rather than guessing: `"35"`
is a perfectly grounded answer with no content words to count, so it reports
`support: null`, `grounded: null` and a diagnosis of `unmeasured`. Those are
exactly the answers the judge earns its call on.

A streaming reply has nowhere to put any of this, so retrieval quality — which
is known before a token is generated — comes back in an `X-Retrieval-Quality`
header, and answer quality is logged.

## Two request shapes

| Body | History comes from | Stored |
| --- | --- | --- |
| `{ message, sessionId? }` | the server's session | in memory, until it expires |
| `{ messages: [...] }` | the array you send | nothing |

Either can carry `"stream": true`. The stateless shape has no session to name,
so its reply has no `sessionId`.

The second is the stateless shape — the client keeps the transcript and replays
it, and the server holds nothing between requests.

## The pieces

| Path | Step |
| --- | --- |
| [server.js](server.js) | loading, chunking, indexing, the endpoints |
| [env.js](env.js) | loads `.env`, imported first so it lands before anything reads it |
| [llm.js](llm.js) | the OpenAI client, and the two models that use it |
| [embeddings/index.js](embeddings/index.js) | picks the provider; the rest of the folder is one module each |
| [rag/classify.js](rag/classify.js) | query classification: rules, LLM fallback, cache |
| [rag/adaptive.js](rag/adaptive.js) | the routing table: retrieve or not, topK, which search |
| [rag/search.js](rag/search.js) | the three searches, score trimming, rank fusion |
| [rag/condense.js](rag/condense.js) | rewriting a follow-up into a standalone question |
| [rag/corrective.js](rag/corrective.js) | grade the retrieval, and correct it when it was poor |
| [rag/grade.js](rag/grade.js) | relevance grading, and the verdict on a retrieval |
| [rag/rewrite.js](rag/rewrite.js) | rewriting a query that found nothing worth using |
| [rag/answer-quality.js](rag/answer-quality.js) | grounding signals, the LLM judge, the diagnosis |
| [rag/retrieve.js](rag/retrieve.js) | the fixed pipeline, kept for comparison |
| [store/pgvector.js](store/pgvector.js) | the chunks table: schema, write, vector and keyword search |
| [memory/conversations.js](memory/conversations.js) | sessions: history, trimming, expiry |

`POST /chat` reads straight down: parse the body, `await` the retriever, `await`
the reply. Every pipeline returns the same shape and the corrective layer wraps
whichever one is configured, so which combination is running is settled once at
startup and the endpoint has no callbacks at all.

One table holds the chunk text, its metadata and the embedding. Search is
`ORDER BY embedding <=> $1` — pgvector's cosine distance — backed by an HNSW
index. The table is created on the first index run, once the width of the
vectors is known.

Conversations, unlike embeddings, are cheap to rebuild and are not worth a
round trip to Postgres, so they live in a `Map` in the process — which means
they do not survive a restart and are not shared by a second instance. Swapping
that module for a table or Redis is four functions' worth of work.

## Configuration

All optional except the API key; see [.env.example](.env.example) for the full
list. The ones worth knowing:

- `EMBEDDING_PROVIDER` — `huggingface` (local, default), `openai`, `gemini`, `ollama`.
  Vectors from different models are not comparable, and a `vector(n)` column is
  fixed at one width, so switching providers needs a fresh `PG_TABLE` (the app
  records which model wrote a table, checks, and says so).
- `TOP_K` — chunks retrieved per question when adaptive routing is off, default 3.
- `ADAPTIVE_RAG` — `false` for the fixed pipeline, default on.
- `ROUTER_MODEL` — model used to classify and rephrase; the smallest one you have
  is enough. Defaults to `CHAT_MODEL`.
- `ADAPTIVE_MAX_TOP_K` / `ADAPTIVE_MIN_TOP_K` — bounds on the per-question topK.
- `ADAPTIVE_SCORE_RATIO` / `ADAPTIVE_MIN_SCORE` — how much worse than the best
  match a chunk may be before it is dropped, relatively and absolutely.
- `CORRECTIVE_RAG` — `false` to use the retrieval ungraded, default on.
- `GRADE_KEEP_PARTIAL` — `false` to send only passages that answer the question,
  rather than on-topic ones too.
- `CRAG_MAX_CORRECTIONS` — correction rounds allowed, default 1. Each is one
  rewrite call plus one search.
- `CRAG_FALLBACK_STRATEGIES` — the searches a correction falls back to, in order,
  default `hybrid,multi_query`.
- `ANSWER_QUALITY` — `true` to run the LLM judge on every answer; otherwise it is
  per-request with `"evaluate": true`.
- `HISTORY_TURNS` — question/answer pairs kept per session, default 5.
- `CONDENSE_TURNS` — pairs shown to the question rewriter, default 2.
- `SESSION_TTL_MINUTES` — idle time before a conversation is forgotten, default 60.
- `PDF_PATH` — the document indexed at startup.
