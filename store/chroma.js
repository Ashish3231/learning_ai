// The vector database step of the pipeline.
//
// Chroma's JS client talks to a Chroma server over HTTP — there is no embedded
// mode like the Python package has — so a server must be running:
//
//   npm run chroma        (= npx chroma run --path ./chroma-data)
//
// The data lives in ./chroma-data, so chunks survive a restart of either
// process and a document is only ever embedded once.
import { ChromaClient } from 'chromadb';

const HOST = process.env.CHROMA_HOST || 'localhost';
const PORT = Number(process.env.CHROMA_PORT || 8000);
const SSL = process.env.CHROMA_SSL === 'true';

export const COLLECTION_NAME = process.env.CHROMA_COLLECTION || 'documents';

const client = new ChromaClient({ host: HOST, port: PORT, ssl: SSL });

export const CHROMA_URL = `${SSL ? 'https' : 'http'}://${HOST}:${PORT}`;

let collectionPromise = null;

/**
 * Open (or create) the collection. Cache the promise, not the result, so
 * concurrent callers share one round trip.
 *
 * @param {{ provider: string, model: string }} embedder — recorded on the
 *   collection so a later run can tell it is reading vectors it can compare.
 */
export function getCollection(embedder) {
  if (!collectionPromise) {
    collectionPromise = openCollection(embedder).catch((error) => {
      // Don't cache a failure: the next request should retry (the server may
      // simply have been slow to start).
      collectionPromise = null;
      throw error;
    });
  }

  return collectionPromise;
}

async function openCollection({ provider, model }) {
  let collection;

  try {
    collection = await client.getOrCreateCollection({
      name: COLLECTION_NAME,
      // We embed with our own provider (see embeddings/) and hand Chroma the
      // vectors, so it never needs an embedding function of its own.
      embeddingFunction: null,
      // Our providers return vectors meant to be compared by angle, not by
      // distance. Only used when the collection is first created.
      configuration: { hnsw: { space: 'cosine' } },
      metadata: { provider, model },
    });
  } catch (error) {
    throw new Error(
      `Could not reach Chroma at ${CHROMA_URL}: ${error.message}\n` +
        `Start it in another terminal with:  npm run chroma`,
      { cause: error }
    );
  }

  // Vectors are only comparable to others from the same model — different
  // models give different dimensions and a different geometry. Mixing them
  // silently returns nonsense, so fail loudly instead.
  const indexedModel = collection.metadata?.model;

  if (indexedModel && indexedModel !== model) {
    throw new Error(
      `Collection "${COLLECTION_NAME}" holds ${indexedModel} vectors but this run embeds with ${model}. ` +
        `Set CHROMA_COLLECTION to a different name, or delete ./chroma-data to start over.`
    );
  }

  return collection;
}

/** How many chunks the collection holds in total. */
export async function countChunks(embedder) {
  const collection = await getCollection(embedder);

  return collection.count();
}

/** Whether anything from this source has been indexed already. */
export async function hasSource(embedder, source) {
  const collection = await getCollection(embedder);

  const existing = await collection.get({
    where: { source: { $eq: source } },
    limit: 1,
    include: [],
  });

  return existing.ids.length > 0;
}

/**
 * Write one document's chunks into the collection, replacing whatever was
 * stored for that source before. Ids are derived from the source and the chunk
 * position, so re-indexing updates rows in place rather than duplicating them.
 */
export async function addChunks(embedder, { source, chunks, embeddings, metadata }) {
  const collection = await getCollection(embedder);

  // Drop stale rows first: a re-indexed document may split into fewer chunks
  // than last time, and those extra ids would otherwise linger.
  await collection.delete({ where: { source: { $eq: source } } });

  await collection.upsert({
    ids: chunks.map((_, i) => `${source}#${i}`),
    documents: chunks,
    embeddings,
    // Chroma metadata values have to be scalars, which is all we store.
    metadatas: chunks.map((_, i) => ({ ...metadata, source, chunkIndex: i })),
  });
}

/**
 * The retrieval step: nearest chunks to a question embedding.
 * Returns [{ text, score, metadata }], best match first.
 */
export async function queryChunks(embedder, embedding, topK) {
  const collection = await getCollection(embedder);

  const results = await collection.query({
    queryEmbeddings: [embedding],
    nResults: topK,
    include: ['documents', 'metadatas', 'distances'],
  });

  // query() answers one row per query embedding; we only ever send one.
  return results.documents[0].map((text, i) => ({
    text: text ?? '',
    // Cosine distance is 1 - cosine similarity; flip it back so bigger is closer.
    score: 1 - (results.distances[0][i] ?? 1),
    metadata: results.metadatas[0][i] ?? {},
  }));
}
