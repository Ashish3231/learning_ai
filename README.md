# chatbot

A retrieval-augmented chatbot over a PDF.

```
Load a PDF  →  Split into chunks  →  Generate embeddings  →  Store in pgvector
                                                                     ↓
      Generate the answer  ←  Send context to the LLM  ←  Retrieve top 3 chunks  ←  Ask a question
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
curl -N localhost:4000/chat \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Who teaches Mathematics?"}]}'
```

The answer streams back as plain text. `POST /pdf-loader` takes the same body
but skips retrieval and puts the whole PDF in the prompt — a useful comparison,
and fine while a document is small.

## The pieces

| Path | Step |
| --- | --- |
| [server.js](server.js) | loading, chunking, the two endpoints |
| [embeddings/](embeddings/) | one module per provider, same `generateEmbedding()` |
| [store/pgvector.js](store/pgvector.js) | the chunks table: schema, write, search |

One table holds the chunk text, its metadata and the embedding. Search is
`ORDER BY embedding <=> $1` — pgvector's cosine distance — backed by an HNSW
index. The table is created on the first index run, once the width of the
vectors is known.

## Configuration

All optional except the API key; see [.env.example](.env.example) for the full
list. The ones worth knowing:

- `EMBEDDING_PROVIDER` — `huggingface` (local, default), `openai`, `gemini`, `ollama`.
  Vectors from different models are not comparable, and a `vector(n)` column is
  fixed at one width, so switching providers needs a fresh `PG_TABLE` (the app
  records which model wrote a table, checks, and says so).
- `TOP_K` — chunks retrieved per question, default 3.
- `PDF_PATH` — the document indexed at startup.
