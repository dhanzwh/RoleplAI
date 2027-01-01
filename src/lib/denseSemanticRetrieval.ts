/** Dense retrieval contracts for server-side cloud embeddings and cosine ranking. */
export interface DenseEmbeddingProvider {
  embedQuery(text: string): Promise<number[]>;
  embedDocument(text: string): Promise<number[]>;
  embedDocuments?(texts: string[]): Promise<number[][]>;
}

export interface DenseMemoryDocument {
  id: string;
  title?: string;
  text: string;
  sourceRevision?: string;
}

export interface DenseSearchHit {
  id: string;
  cosineScore: number;
  rank: number;
}

function normalized(vector: number[], dimension: number, label: string): Float32Array {
  if (vector.length !== dimension) throw new Error(`${label} has ${vector.length} dimensions; expected ${dimension}.`);
  let norm = 0;
  for (const value of vector) {
    if (!Number.isFinite(value)) throw new Error(`${label} contains a non-finite value.`);
    norm += value * value;
  }
  if (norm <= 0) throw new Error(`${label} has zero magnitude.`);
  const scale = 1 / Math.sqrt(norm);
  return Float32Array.from(vector, value => value * scale);
}

function cosine(left: Float32Array, right: Float32Array): number {
  let score = 0;
  for (let index = 0; index < left.length; index++) score += left[index] * right[index];
  return score;
}

/** Separate, disposable vector sidecar. It never mutates lorebook source records. */
export interface DenseSemanticSnapshot { version: 2; modelId: string; dimension: number; documents: Array<{ id: string; vector: number[]; sourceRevision?: string }>; }

export class DenseSemanticIndex {
  private readonly vectors = new Map<string, { vector: Float32Array; sourceRevision?: string }>();

  constructor(readonly dimension = 768, readonly modelId = "gemini-embedding-2") {
    if (!Number.isInteger(dimension) || dimension < 1) throw new Error('Embedding dimension must be a positive integer.');
  }

  upsert(id: string, vector: number[], sourceRevision?: string): void {
    if (!id.trim()) throw new Error('Dense semantic document ID is required.');
    this.vectors.set(id, { vector: normalized(vector, this.dimension, `Document ${id}`), sourceRevision });
  }

  has(id: string): boolean { return this.vectors.has(id); }

  toJSON(): DenseSemanticSnapshot {
    return { version: 2, modelId: this.modelId, dimension: this.dimension, documents: [...this.vectors.entries()].sort(([a], [b]) => a.localeCompare(b)).map(([id, entry]) => ({ id, vector: Array.from(entry.vector), sourceRevision: entry.sourceRevision })) };
  }

  static fromJSON(snapshot: DenseSemanticSnapshot): DenseSemanticIndex {
    if (snapshot.version !== 2 || snapshot.modelId !== "gemini-embedding-2" || !Array.isArray(snapshot.documents)) throw new Error('Unsupported or incompatible dense semantic snapshot.');
    const index = new DenseSemanticIndex(snapshot.dimension, snapshot.modelId);
    for (const document of snapshot.documents) index.upsert(document.id, document.vector, document.sourceRevision);
    return index;
  }

  remove(id: string): boolean {
    return this.vectors.delete(id);
  }

  removeMany(ids: Iterable<string>): string[] {
    const removed: string[] = [];
    for (const id of ids) if (this.vectors.delete(id)) removed.push(id);
    return removed;
  }

  search(queryVector: number[], allowedDocumentIds: ReadonlySet<string>, limit = 64): Array<{ id: string; score: number }> {
    if (!(allowedDocumentIds instanceof Set) || allowedDocumentIds.size === 0) return [];
    const query = normalized(queryVector, this.dimension, 'Query embedding');
    const boundedLimit = Math.max(1, Math.min(512, Math.floor(limit) || 64));
    return [...this.vectors.entries()]
      .filter(([id]) => allowedDocumentIds.has(id))
      .map(([id, entry]) => ({ id, score: cosine(query, entry.vector) }))
      .sort((left, right) => right.score - left.score || left.id.localeCompare(right.id))
      .slice(0, boundedLimit);
  }

  get size(): number {
    return this.vectors.size;
  }

  getSourceRevision(id: string): string | undefined {
    return this.vectors.get(id)?.sourceRevision;
  }
}

/** Gemini Embedding 2 uses asymmetric task prefixes; keep them centralized and identical on index/query paths. */
export function geminiEmbeddingDocumentInput(title: string | undefined, text: string): string {
  const cleanText = text.trim();
  const cleanTitle = title?.trim();
  return cleanTitle
    ? `title: ${cleanTitle} | text: ${cleanText}`
    : `title: none | text: ${cleanText}`;
}

export function geminiEmbeddingQueryInput(query: string): string {
  return `task: search result | query: ${query.trim()}`;
}

export interface DenseRetrievalOptions {
  allowedDocumentIds: ReadonlySet<string>;
  candidateLimit?: number;
  resultLimit?: number;
}

export class DenseSemanticRetrieval {
  constructor(
    readonly index: DenseSemanticIndex,
    private readonly embeddings: DenseEmbeddingProvider,
  ) {}

  async indexDocument(document: DenseMemoryDocument): Promise<void> {
    const vector = await this.embeddings.embedDocument(geminiEmbeddingDocumentInput(document.title, document.text));
    this.index.upsert(document.id, vector, document.sourceRevision);
  }

  async indexDocuments(documents: DenseMemoryDocument[]): Promise<{ indexed: string[]; failed: Array<{ id: string; message: string }> }> {
    const indexed: string[] = [];
    const failed: Array<{ id: string; message: string }> = [];
    if (documents.length === 0) return { indexed, failed };
    if (this.embeddings.embedDocuments) {
      try {
        const inputs = documents.map(document => geminiEmbeddingDocumentInput(document.title, document.text));
        const vectors = await this.embeddings.embedDocuments(inputs);
        if (vectors.length !== documents.length) throw new Error("Gemini Embedding 2 returned a mismatched document batch.");
        for (let index = 0; index < documents.length; index++) {
          this.index.upsert(documents[index].id, vectors[index], documents[index].sourceRevision);
          indexed.push(documents[index].id);
        }
        return { indexed, failed };
      } catch (error) {
        const message = error instanceof Error ? error.message : String(error);
        return { indexed, failed: documents.map(document => ({ id: document.id, message })) };
      }
    }
    for (const document of documents) {
      try {
        await this.indexDocument(document);
        indexed.push(document.id);
      } catch (error) {
        failed.push({ id: document.id, message: error instanceof Error ? error.message : String(error) });
      }
    }
    return { indexed, failed };
  }

  async search(
    query: string,
    documentsById: ReadonlyMap<string, DenseMemoryDocument>,
    options: DenseRetrievalOptions,
  ): Promise<DenseSearchHit[]> {
    const queryVector = await this.embeddings.embedQuery(geminiEmbeddingQueryInput(query));
    const candidates = this.index.search(queryVector, options.allowedDocumentIds, options.candidateLimit ?? 64);
    const present = candidates.flatMap(candidate => {
      const document = documentsById.get(candidate.id);
      return document ? [{ ...candidate, document }] : [];
    });
    return present.slice(0, options.resultLimit ?? 20).map((item, index) => ({
      id: item.id,
      cosineScore: item.score,
      rank: index + 1,
    }));
  }
}
