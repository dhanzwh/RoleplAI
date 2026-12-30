# Memory V4 upstream synchronization

## Source of truth

- Canonical engine: https://github.com/dhanzwh/roleplay-memory-engine
- Canonical branch: `main`
- Synced upstream checkpoint: `9e450a8ac93a52e385e39ffec57b490987cc326d`
- Sync date: 2026-12-29
- App vendor directory: `src/lib/memoryV4/`
- Host adapter: `src/lib/memoryV4Integration.ts`

RoleplAI vendors TypeScript source because its server and host adapter import the engine modules by relative path. The app remains a consumer of the canonical engine, not a second independent engine implementation. The package-level `index.ts` export barrel is intentionally excluded because RoleplAI imports implementation modules directly.

## Changes included in this synchronization

The 52 TypeScript files under `src/lib/memoryV4/` are byte-identical to their canonical root-level counterparts in `roleplay-memory-engine/main`.

The most recent implementation changes include:

- `incrementalMemoryIndex.ts`: maintains a derived `sourceId → memory IDs` reverse lookup so source-scoped list/replacement/removal visits only the owning bucket. Source ownership moves and snapshot restoration rebuild the lookup correctly.
- `roleplayMemoryEngine.ts`: uses the reverse source lookup for source-scoped listing and removal.
- `episodicMemory.ts`: maintains a derived `memory ID → episode IDs` reverse lookup so detaching replaced/deleted memory records visits only affected episodes. Event replacement, shared links, and snapshot restoration are covered.
- `contextPlanner.ts`: canonical personal names are explicitly the default for ordinary reference and familiar direct address; role/title labels are descriptors, not repetitive stock vocatives. Role/title phrases also act as weaker profile-activation cues, so scenes mentioning only a title can still inject the canonical identity guidance.
- `contextAssemblyRegression.test.ts`: adds canonical-name prompt guidance and episode reverse-link restoration regressions.

- `roleplayMemoryEngine.ts`: revision-scoped exact-duplicate consolidation data now caches the duplicate-member and cluster-provenance lookup maps used by context assembly. Public `consolidate()` still returns detached copies.
- `episodicMemory.ts`: episode search prepares normalized query text/tokens once per scan, uses a shared token Set for field-overlap membership, and clones only the bounded sorted result set. A WeakMap keyed by private immutable-by-replacement episode records caches normalized field phrases/tokens; same-ID event replacement receives a fresh cache entry. The raw query remains available for the explicit participant-ID check, and returned episodes remain detached.
- `lorebookSearch.demo.ts`: configurable multi-scale benchmark for ordinary and strict-permission context, isolated memory and episode retrieval, BM25F catalog search, and hybrid reranking.
- `contextAssemblyRegression.test.ts`: shared regression for consolidation-cache invalidation, source/provenance retention, snapshot restoration, episode result limits, review/knowledge gates, detached values, exact score/matched-field stability, and same-ID episode replacement invalidation.

The app-only host adapter, Express routes, native Android integration, legacy fallback, and persisted snapshot schema v6 were not overwritten. No campaign corpus, chat history, semantic model weights, or private data was added.

## Semantic sidecar lifecycle safety

Source replacement/removal is authoritative in `RoleplayMemoryEngine`. The host adapter uses exact `added`, `updated`, and `removed` record IDs to invalidate semantic vectors rather than relying only on a caller-provided `sourceRevision`. It atomically rewrites the session's `.semantic.rpmi` sidecar, or deletes the file when no vectors remain.

This applies to single-source ingestion, batch ingestion, immutable lorebook refresh, and source deletion. Unchanged records keep their existing vectors; unrelated records remain untouched.

Host regression coverage in `src/lib/memoryV4Integration.test.ts` checks same-revision source edits, stable record IDs, batch updates, source deletion, persisted sidecar cleanup, and restart restoration.

## Verification commands

```bash
npm run check:memory-v4-sync
npm run lint
npm run test:memory-v4
npm run build
```

App CI runs the parity check against a fresh checkout of canonical engine `main`, then type-checks, runs the deterministic Memory V4 regression suite, and builds the app. It also runs weekly and supports manual dispatch. The parity checker excludes only the root package barrel `index.ts`; implementation modules and test modules must match byte-for-byte.

The app exposes the expanded benchmark through:

```bash
npm run benchmark:memory-v4
```

The engine's performance workflow records Node 22 hosted-runner timings and uploads a report artifact. Measurements are diagnostic only, and runner variance has been observed. They do not establish Android latency, battery, or thermal improvements.

## Final verified synchronization checkpoint

- Canonical engine implementation checkpoint synchronized: `772fec2b361ad579168b7b2b451bd1fc766326dc`; current canonical engine `main` after documentation-only commits: `9477b82a86c0412856542d253f38e04e79493389`.
- Current RoleplAI `main`: `6faa08a623e8ac6f2e021a88f8ed136d0e3d5cc4`; implementation sync checkpoint: `82122231e073ead6dbe0869184e5a94013892cee`.
- Parity check: 52 of 52 vendored TypeScript implementation/test files match canonical root-level engine files. Only the package-level `index.ts` barrel is intentionally excluded.
- Latest app CI [52758474991](https://github.com/dhanzwh/RoleplAI/actions/runs/52758474991) passed live upstream parity, type-check, deterministic Memory V4 regression tests, and the production web build.
- Latest Android APK [52455325273](https://github.com/dhanzwh/RoleplAI/actions/runs/52455325273) completed successfully and uploaded `RoleplAI-Android-arm64` artifact ID `18117236598` (49,047,465 bytes) on current app `main`.
- No user data or model weights were included. Snapshot schema remains v6.

## Benchmark evidence and limitations

- Engine CI [52454212894](https://github.com/dhanzwh/roleplay-memory-engine/actions/runs/52454212894) passed the per-record episode-cache implementation and same-ID replacement regression.
- Engine performance run [52454179359](https://github.com/dhanzwh/roleplay-memory-engine/actions/runs/52454179359) completed all synthetic workload checks and uploaded a report artifact.
- At 2,500 memories/250 episodes, strict episode retrieval medians across separate hosted runs were 1.898 ms baseline, 1.327 ms after query preparation reuse, and 0.152 ms after caching normalized event fields per immutable internal record. Strict context medians in those runs were 4.401, 3.393, and 3.084 ms.
- The final run also slowed unrelated catalog/hybrid paths, suggesting hosted-runner load. Treat the episode-stage reduction as promising rather than a stable percentage guarantee; no Android device latency, battery, or thermal improvement is claimed.

## Future synchronization procedure

1. Refresh canonical engine `main` and its latest CI/performance run.
2. Compare every file under `src/lib/memoryV4/` against the canonical source; do not assume app-side differences are obsolete.
3. Copy only canonical implementation/test modules. Preserve and document host-owned adapter and platform files.
4. Run parity, type-check, deterministic Memory V4 tests, web build, and Android packaging CI when relevant.
5. Update this file and the app changelog with the exact canonical engine commit.
6. Keep private lorebooks, session snapshots, chat histories, credentials, and semantic-model weights out of Git.
