import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';

import { MemoryV4HostManager, splitImmutableLorebookIntoChunks } from './memoryV4Integration';
import { SemanticRetrievalIndex } from './memoryV4/semanticRetrieval';
import type { MemoryIngestInput } from './memoryV4/memoryIntelligence';

const SESSION_ID = 'semantic-source-lifecycle-test';

function basis(axis: number): number[] {
  return Array.from({ length: 128 }, (_, index) => index === axis ? 1 : 0);
}

function makeInput(id: string, text: string): MemoryIngestInput {
  return {
    id,
    sourceType: 'user-turn',
    sourceRevision: 'unchanged-host-revision',
    text,
    kind: 'event',
    segmentRecords: false,
    reviewStatus: 'accepted',
    createdAt: 1_800_000_000_000,
  };
}

function createManagerWithSeededSemanticSidecar(inputs: MemoryIngestInput[]): {
  directory: string;
  manager: MemoryV4HostManager;
} {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'roleplai-memory-v4-'));
  const writer = new MemoryV4HostManager(directory);

  for (const input of inputs) writer.ingestSourceMessage(SESSION_ID, input);

  const state = writer.getOrLoadSession(SESSION_ID);
  const index = new SemanticRetrievalIndex();
  for (const record of state.engine.list()) {
    const payload = state.engine.createSemanticDocumentPayload(record.id, [basis(0)]);
    index.upsert(payload.document);
  }

  fs.writeFileSync(
    path.join(directory, `${SESSION_ID}.semantic.rpmi`),
    index.toBinary(),
  );

  return {
    directory,
    manager: new MemoryV4HostManager(directory),
  };
}

function assertSidecarReloadsEmpty(directory: string): void {
  const restarted = new MemoryV4HostManager(directory);
  assert.equal(
    restarted.getStatus(SESSION_ID).semanticDocumentsCount,
    0,
    'removed or stale semantic vectors stay removed after the host manager restarts',
  );
}

test('single-source edits invalidate vectors even when sourceRevision and stable record IDs do not change', () => {
  const original = makeInput('turn:user:quiet-cafe', 'The user visits a quiet cafe.');
  const updated = makeInput('turn:user:quiet-cafe', 'The user visits a noisy cafe.');
  assert.equal(original.text.length, updated.text.length, 'fixture keeps stable segment offsets');

  const fixture = createManagerWithSeededSemanticSidecar([original]);
  try {
    assert.equal(fixture.manager.getStatus(SESSION_ID).semanticDocumentsCount, 1);
    const before = fixture.manager.listMemoryRecords(SESSION_ID)[0];

    fixture.manager.ingestSourceMessage(SESSION_ID, updated);

    const after = fixture.manager.listMemoryRecords(SESSION_ID)[0];
    assert.equal(after.id, before.id, 'fixture exercises an in-place record update');
    assert.equal(after.sourceRevision, before.sourceRevision, 'host revision token intentionally remains unchanged');
    assert.equal(fixture.manager.getStatus(SESSION_ID).semanticDocumentsCount, 0);
    assertSidecarReloadsEmpty(fixture.directory);
  } finally {
    fs.rmSync(fixture.directory, { recursive: true, force: true });
  }
});

test('batch source edits invalidate only changed vectors and persist the sidecar', () => {
  const first = makeInput('turn:user:quiet-cafe', 'The user visits a quiet cafe.');
  const second = makeInput('turn:user:clean-room', 'The user checks a clean room.');
  const fixture = createManagerWithSeededSemanticSidecar([first, second]);
  try {
    assert.equal(fixture.manager.getStatus(SESSION_ID).semanticDocumentsCount, 2);

    fixture.manager.ingestSourceMessages(SESSION_ID, [
      makeInput('turn:user:quiet-cafe', 'The user visits a noisy cafe.'),
      second,
    ]);

    assert.equal(fixture.manager.getStatus(SESSION_ID).semanticDocumentsCount, 1);
    const restarted = new MemoryV4HostManager(fixture.directory);
    assert.equal(restarted.getStatus(SESSION_ID).semanticDocumentsCount, 1);
  } finally {
    fs.rmSync(fixture.directory, { recursive: true, force: true });
  }
});

test('source deletion removes and persists matching semantic vectors without touching other sources', () => {
  const first = makeInput('turn:user:quiet-cafe', 'The user visits a quiet cafe.');
  const second = makeInput('turn:user:clean-room', 'The user checks a clean room.');
  const fixture = createManagerWithSeededSemanticSidecar([first, second]);
  try {
    assert.equal(fixture.manager.getStatus(SESSION_ID).semanticDocumentsCount, 2);

    const result = fixture.manager.removeSourceMessage(SESSION_ID, first.id);

    assert.equal(result.removedCount, 1);
    assert.equal(fixture.manager.getStatus(SESSION_ID).semanticDocumentsCount, 1);
    assert.equal(fixture.manager.listMemoryRecords(SESSION_ID, { sourceId: second.id }).length, 1);

    const restarted = new MemoryV4HostManager(fixture.directory);
    assert.equal(restarted.getStatus(SESSION_ID).semanticDocumentsCount, 1);
  } finally {
    fs.rmSync(fixture.directory, { recursive: true, force: true });
  }
});

test('dated lorebook event summaries become independent chunks for automatic structuring', () => {
  const raw = `DATABASE & KATALOG LOREBOOK
- [Event 05/05/2026 19:02:00]: **Waktu & Lokasi:** Selasa, 5 Mei 2026; Sayap Timur Tenda Balai Desa Ponjong.
- **Karakter Terlibat:** Nadia Sutanto, Retno Kusumaningrum.
Kronologi event pertama.

- [Event 05/05/2026 19:08:00]: **Waktu & Lokasi:** Selasa, 5 Mei 2026; Pendopo Balai Desa Ponjong.
- **Karakter Terlibat:** Dhanu Narendra, Nadia Sutanto.
Kronologi event kedua.`;
  const chunks = splitImmutableLorebookIntoChunks(raw);
  const eventChunks = chunks.filter(chunk => /\\[Event\\s+05\\/05\\/2026/.test(chunk.text));
  assert.equal(eventChunks.length, 2, 'each dated event marker creates its own independently searchable chunk');
  assert.match(eventChunks[0].text, /Retno Kusumaningrum/);
  assert.doesNotMatch(eventChunks[0].text, /Dhanu Narendra/);
  assert.match(eventChunks[1].text, /Dhanu Narendra/);
  assert.doesNotMatch(eventChunks[1].text, /Retno Kusumaningrum/);
});
