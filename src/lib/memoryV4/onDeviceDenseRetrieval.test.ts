import test from 'node:test';
import assert from 'node:assert/strict';
import {
  DenseSemanticIndex,
  DenseSemanticRetrieval,
  geminiEmbeddingDocumentInput,
  geminiEmbeddingQueryInput,
} from './onDeviceDenseRetrieval';

test('Gemini Embedding 2 inputs use the model-specific asymmetric task prefixes', () => {
  assert.equal(geminiEmbeddingQueryInput('  siapa ibu Arkan?  '), 'task: search result | query: siapa ibu Arkan?');
  assert.equal(geminiEmbeddingDocumentInput(' Nadia ', ' lorebook text '), 'title: Nadia | text: lorebook text');
  assert.equal(geminiEmbeddingDocumentInput(undefined, ' event '), 'title: none | text: event');
});

test('dense index validates vectors and fails closed without an allow-list', () => {
  const index = new DenseSemanticIndex(3);
  index.upsert('a', [1, 0, 0]);
  assert.deepEqual(index.search([1, 0, 0], new Set()), []);
  assert.throws(() => index.upsert('bad', [1, 2]), /expected 3/);
  assert.throws(() => index.upsert('bad', [0, 0, 0]), /zero magnitude/);
  assert.throws(() => index.upsert('bad', [1, Number.NaN, 0]), /non-finite/);
});

test('dense retrieval filters unauthorized memories before cosine ranking', async () => {
  const index = new DenseSemanticIndex(3);
  const embedding = {
    embedQuery: async () => [1, 0, 0],
    embedDocument: async (text: string) =>
      text.includes('first') ? [1, 0, 0] : [0.8, 0.2, 0],
  };
  const retrieval = new DenseSemanticRetrieval(index, embedding);
  const docs = [
    { id: 'first', text: 'first memory' },
    { id: 'second', text: 'second memory' },
    { id: 'private', text: 'second private memory' },
  ];
  await retrieval.indexDocuments(docs);
  const results = await retrieval.search('query', new Map(docs.map(doc => [doc.id, doc])), {
    allowedDocumentIds: new Set(['first', 'second']),
    candidateLimit: 10,
    resultLimit: 10,
  });
  assert.deepEqual(results.map(result => result.id), ['first', 'second']);
  assert.ok(results[0].cosineScore > results[1].cosineScore);
  assert.ok(results.every(result => result.id !== 'private'));
});

test('dense index removal and source revision bookkeeping remain deterministic', () => {
  const index = new DenseSemanticIndex(2);
  index.upsert('a', [1, 0], 'rev-1');
  index.upsert('b', [0, 1], 'rev-2');
  assert.equal(index.getSourceRevision('a'), 'rev-1');
  assert.deepEqual(index.removeMany(['b', 'missing', 'a']), ['b', 'a']);
  assert.equal(index.size, 0);
});


test('dense sidecars identify Gemini Embedding 2 and reject legacy local-model vectors', () => {
  const index = new DenseSemanticIndex(3);
  index.upsert('memory-1', [1, 0, 0], 'revision-1');
  const snapshot = index.toJSON();
  assert.equal(snapshot.version, 2);
  assert.equal(snapshot.modelId, 'gemini-embedding-2');
  assert.equal(DenseSemanticIndex.fromJSON(snapshot).size, 1);
  assert.throws(() => DenseSemanticIndex.fromJSON({ ...snapshot, version: 1 } as never), /incompatible/);
 });
