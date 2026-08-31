# chatbot

A retrieval-augmented chatbot over a PDF.

```
Load a PDF  →  Split into chunks  →  Generate embeddings  →  Store in ChromaDB
                                                                     ↓
      Generate the answer  ←  Send context to the LLM  ←  Retrieve top 3 chunks  ←  Ask a question
```

## Running it

Chroma's JS client talks to a Chroma server over HTTP — unlike the Python
package there is no embedded mode — so it runs as its own process.

```sh
npm install
cp .env.example .env       # then fill in OPENAI_API_KEY

npm run chroma             # terminal 1: vector database on :8000
npm run dev                # terminal 2: the app on :4000
```

The first start downloads the embedding model (~90 MB, once) and indexes
`WPS 365.pdf`. Chroma persists to `./chroma-data`, so later starts skip
straight to serving. Delete that directory to force a re-index.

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
| [store/chroma.js](store/chroma.js) | the ChromaDB collection: write, query |

## Configuration

All optional except the API key; see [.env.example](.env.example) for the full
list. The ones worth knowing:

- `EMBEDDING_PROVIDER` — `huggingface` (local, default), `openai`, `gemini`, `ollama`.
  Vectors from different models are not comparable, so switching providers
  needs a fresh `CHROMA_COLLECTION` (the app checks, and says so).
- `TOP_K` — chunks retrieved per question, default 3.
- `PDF_PATH` — the document indexed at startup.
