// The vector database step of the pipeline, on Postgres + pgvector.
//
// Needs a Postgres with the vector extension available:
//
//   npm run db            (= docker compose up -d, see compose.yaml)
//
// Everything lives in one table: the chunk text, its metadata, and the
// embedding in a `vector` column that pgvector can search by cosine distance.
import pg from 'pg';

const DATABASE_URL =
  process.env.DATABASE_URL || 'postgres://postgres:postgres@localhost:5432/chatbot';

// One table per embedding model (see the model check below), so the table name
// is configurable. It goes into DDL as an identifier and cannot be a bind
// parameter, so it is whitelisted rather than escaped.
export const TABLE_NAME = process.env.PG_TABLE || 'chunks';

if (!/^[a-z_][a-z0-9_]*$/.test(TABLE_NAME)) {
  throw new Error(
    `Invalid PG_TABLE "${TABLE_NAME}": use lower-case letters, digits and underscores.`
  );
}

// Where we remember which model wrote a table. Shared by every table.
const REGISTRY = 'rag_embedding_models';

const pool = new pg.Pool({ connectionString: DATABASE_URL });

// A pool that throws on an idle client's error would take the process down.
pool.on('error', (error) => console.error('Postgres pool error:', error.message));

/** pgvector's text format is '[1,2,3]' — a JS array would serialise as '{1,2,3}'. */
function toVector(embedding) {
  return JSON.stringify(embedding);
}

// The table is only created once we know the embedding width, which we learn
// from the first batch of vectors. Until then queries have nothing to read.
let ready = false;

/**
 * Make sure the extension, registry and chunk table exist.
 *
 * @param {{ provider: string, model: string }} embedder
 * @param {number} [dimensions] — required the first time, when the table is created.
 * @returns {Promise<boolean>} whether the chunk table now exists.
 */
async function ensureSchema({ provider, model }, dimensions) {
  if (ready) {
    return true;
  }

  let registered;

  try {
    await pool.query('CREATE EXTENSION IF NOT EXISTS vector');

    await pool.query(`
      CREATE TABLE IF NOT EXISTS ${REGISTRY} (
        table_name text PRIMARY KEY,
        provider   text NOT NULL,
        model      text NOT NULL,
        dimensions integer NOT NULL
      )
    `);

    const { rows } = await pool.query(`SELECT * FROM ${REGISTRY} WHERE table_name = $1`, [
      TABLE_NAME,
    ]);

    registered = rows[0];
  } catch (error) {
    throw new Error(
      `Could not set up Postgres at ${redactUrl(DATABASE_URL)}: ${describe(error)}\n` +
        `Start it in another terminal with:  npm run db`,
      { cause: error }
    );
  }

  if (registered) {
    // Vectors are only comparable to others from the same model — different
    // models give different dimensions and a different geometry. Mixing them
    // silently returns nonsense, so fail loudly instead.
    if (registered.model !== model) {
      throw new Error(
        `Table "${TABLE_NAME}" holds ${registered.model} vectors but this run embeds with ${model}. ` +
          `Set PG_TABLE to a different name, or drop the table to start over.`
      );
    }

    // A table created before keywordChunks existed has no full-text index yet.
    await ensureFtsIndex();

    ready = true;
    return true;
  }

  if (!dimensions) {
    // Nothing indexed yet, and no vectors in hand to size the column with.
    return false;
  }

  await pool.query(`
    CREATE TABLE IF NOT EXISTS ${TABLE_NAME} (
      id          text PRIMARY KEY,
      source      text NOT NULL,
      chunk_index integer NOT NULL,
      content     text NOT NULL,
      metadata    jsonb NOT NULL DEFAULT '{}',
      embedding   vector(${dimensions}) NOT NULL
    )
  `);

  // Approximate nearest-neighbour index. Without it pgvector still answers,
  // by scanning every row — fine for a handful of chunks, not for a corpus.
  await pool.query(`
    CREATE INDEX IF NOT EXISTS ${TABLE_NAME}_embedding_idx
      ON ${TABLE_NAME} USING hnsw (embedding vector_cosine_ops)
  `);

  // Re-indexing a document deletes its rows by source first.
  await pool.query(`
    CREATE INDEX IF NOT EXISTS ${TABLE_NAME}_source_idx ON ${TABLE_NAME} (source)
  `);

  await ensureFtsIndex();

  await pool.query(
    `INSERT INTO ${REGISTRY} (table_name, provider, model, dimensions)
     VALUES ($1, $2, $3, $4) ON CONFLICT (table_name) DO NOTHING`,
    [TABLE_NAME, provider, model, dimensions]
  );

  ready = true;
  return true;
}

/**
 * The index behind keywordChunks. Separate from the table creation because
 * tables created before that search existed need it too, and CREATE INDEX IF
 * NOT EXISTS costs nothing on the runs where it is already there.
 */
async function ensureFtsIndex() {
  await pool.query(`
    CREATE INDEX IF NOT EXISTS ${TABLE_NAME}_content_fts_idx
      ON ${TABLE_NAME} USING gin (to_tsvector('english', content))
  `);
}

/**
 * A refused connection arrives as an AggregateError — one entry per address the
 * host resolved to — whose own message is empty. Dig out something readable.
 */
function describe(error) {
  if (error.message) {
    return error.message;
  }

  if (error.errors?.length) {
    return [...new Set(error.errors.map((inner) => inner.message || inner.code))].join('; ');
  }

  return error.code || error.name || String(error);
}

/** Keep the password out of error messages and logs. */
function redactUrl(url) {
  try {
    const parsed = new URL(url);

    if (parsed.password) {
      parsed.password = '***';
    }

    return parsed.toString();
  } catch {
    return url;
  }
}

/** How many chunks the table holds in total. */
export async function countChunks(embedder) {
  if (!(await ensureSchema(embedder))) {
    return 0;
  }

  const { rows } = await pool.query(`SELECT count(*)::int AS count FROM ${TABLE_NAME}`);

  return rows[0].count;
}

/** Whether anything from this source has been indexed already. */
export async function hasSource(embedder, source) {
  if (!(await ensureSchema(embedder))) {
    return false;
  }

  const { rowCount } = await pool.query(`SELECT 1 FROM ${TABLE_NAME} WHERE source = $1 LIMIT 1`, [
    source,
  ]);

  return rowCount > 0;
}

// Six bind parameters per row, against a wire-protocol limit of 65535.
const INSERT_BATCH = 500;

/**
 * Write one document's chunks into the table, replacing whatever was stored
 * for that source before. Ids are derived from the source and the chunk
 * position, so re-indexing updates rows in place rather than duplicating them.
 */
export async function addChunks(embedder, { source, chunks, embeddings, metadata }) {
  await ensureSchema(embedder, embeddings[0].length);

  const client = await pool.connect();

  try {
    // One transaction, so a failure part-way cannot leave the source half
    // deleted and half rewritten.
    await client.query('BEGIN');

    // Drop stale rows first: a re-indexed document may split into fewer chunks
    // than last time, and those extra ids would otherwise linger.
    await client.query(`DELETE FROM ${TABLE_NAME} WHERE source = $1`, [source]);

    for (let start = 0; start < chunks.length; start += INSERT_BATCH) {
      const batch = chunks.slice(start, start + INSERT_BATCH);

      const values = [];
      const rows = batch.map((chunk, i) => {
        const index = start + i;

        values.push(
          `${source}#${index}`,
          source,
          index,
          chunk,
          JSON.stringify(metadata),
          toVector(embeddings[index])
        );

        const p = i * 6;
        return `($${p + 1}, $${p + 2}, $${p + 3}, $${p + 4}, $${p + 5}, $${p + 6}::vector)`;
      });

      await client.query(
        `INSERT INTO ${TABLE_NAME} (id, source, chunk_index, content, metadata, embedding)
         VALUES ${rows.join(', ')}
         ON CONFLICT (id) DO UPDATE
           SET content = EXCLUDED.content,
               metadata = EXCLUDED.metadata,
               embedding = EXCLUDED.embedding`,
        values
      );
    }

    await client.query('COMMIT');
  } catch (error) {
    await client.query('ROLLBACK');
    throw error;
  } finally {
    client.release();
  }
}

/**
 * The retrieval step: nearest chunks to a question embedding.
 * Returns [{ text, score, metadata }], best match first.
 */
export async function queryChunks(embedder, embedding, topK) {
  if (!(await ensureSchema(embedder))) {
    return [];
  }

  // <=> is pgvector's cosine distance. Ordering by the same expression we
  // select is what lets the HNSW index answer the query.
  const { rows } = await pool.query(
    `SELECT content, source, chunk_index, metadata,
            1 - (embedding <=> $1::vector) AS score
       FROM ${TABLE_NAME}
      ORDER BY embedding <=> $1::vector
      LIMIT $2`,
    [toVector(embedding), topK]
  );

  return rows.map((row) => ({
    text: row.content,
    score: Number(row.score),
    metadata: { ...row.metadata, source: row.source, chunkIndex: row.chunk_index },
  }));
}

/**
 * The other half of a hybrid search: literal word matching, ranked by
 * Postgres' own text search.
 *
 * Embeddings are good at meaning and bad at exact strings — "WPS 365" and
 * "WPS 366" sit almost on top of each other in vector space. When the user
 * wants those characters found, this is the search that finds them.
 *
 * Returns the same [{ text, score, metadata }] shape as queryChunks, though
 * the score is a text rank and not a cosine similarity, so the two are worth
 * merging by rank and not by value.
 */
export async function keywordChunks(embedder, question, topK) {
  if (!(await ensureSchema(embedder))) {
    return [];
  }

  // Keep letters and digits only, then OR the words together. Stripping the
  // punctuation is what makes it safe to hand to to_tsquery, and OR rather
  // than AND is what keeps a long question from matching nothing at all.
  const terms = question
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, ' ')
    .split(/\s+/)
    .filter((word) => word.length > 2);

  if (terms.length === 0) {
    return [];
  }

  const { rows } = await pool.query(
    `SELECT content, source, chunk_index, metadata,
            ts_rank(to_tsvector('english', content), query) AS score
       FROM ${TABLE_NAME}, to_tsquery('english', $1) AS query
      WHERE to_tsvector('english', content) @@ query
      ORDER BY score DESC
      LIMIT $2`,
    [terms.join(' | '), topK]
  );

  return rows.map((row) => ({
    text: row.content,
    score: Number(row.score),
    metadata: { ...row.metadata, source: row.source, chunkIndex: row.chunk_index },
  }));
}

/** Close the pool so the process can exit cleanly. */
export function closeStore() {
  return pool.end();
}
