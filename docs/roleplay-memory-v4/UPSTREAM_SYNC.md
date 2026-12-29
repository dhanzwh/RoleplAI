# Memory V4 upstream synchronization

## Source of truth

- Canonical engine: https://github.com/dhanzwh/roleplay-memory-engine
- Canonical branch: `main`
- Synced upstream checkpoint: `589fb7acbaade0973a00502268e1deb8506a2360`
- Sync date: 2026-12-29
- App vendor directory: `src/lib/memoryV4/`
- Host adapter: `src/lib/memoryV4Integration.ts`

RoleplAI vendors TypeScript source because its server and host adapter import the engine modules by relative path. The app remains a consumer of the canonical engine, not a second independent engine implementation. The package-level `index.ts` export barrel is intentionally excluded because RoleplAI imports implementation modules directly.

## Changes included in this synchronization

The 52 TypeScript files under `src/lib/memoryV4/` are byte-identical to their canonical root-level counterparts in `roleplay-memory-engine/main`.

The most recent implementation changes include:

- `roleplayMemoryEngine.ts`: revision-scoped exact-duplicate consolidation data now caches the duplicate-member and cluster-provenance lookup maps used by context assembly. Public `consolidate()` still returns detached copies.
- `episodicMemory.ts`: episode search prepares normalized query text/tokens once per scan, uses a shared token Set for field-overlap membership, and clones only the bounded sorted result set. The raw query remains available for the explicit participant-ID check. Returned episodes remain detached.
- `lorebookSearch.demo.ts`: configurable multi-scale benchmark for ordinary and strict-permission context, isolated memory and episode retrieval, BM25F catalog search, and hybrid reranking.
- `contextAssemblyRegression.test.ts`: shared regression for consolidation-cache invalidation, source/provenance retention, snapshot restoration, episode result limits, review/knowledge gates, detached values, and exact score/matched-field stability.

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

- Canonical engine `main`: `589fb7acbaade0973a00502268e1deb8506a2360`.
- RoleplAI `main`: `33f96aa514818689973316cded101bc39cab7b42`.
- Parity check: 52 of 52 vendored TypeScript implementation/test files match the canonical root-level files. Only the package-level `index.ts` barrel is intentionally excluded.
- App CI [52453633045](https://github.com/dhanzwh/RoleplAI/actions/runs/52453633045) passed parity, type-check, all 17 app test cases, and the production web build.
- Android APK [52453632931](https://github.com/dhanzwh/RoleplAI/actions/runs/52453632931) passed and uploaded artifact `RoleplAI-Android-arm64` (artifact ID `18117165594`, 49,047,378 bytes).
- No user data or model weights were included. Snapshot schema remains v6.

## Benchmark evidence and limitations

- Engine CI run [52453176640](https://github.com/dhanzwh/roleplay-memory-engine/actions/runs/52453176640) passed type-check, build, and the current regression suites on the synchronized implementation.
- Engine performance run [52453176621](https://github.com/dhanzwh/roleplay-memory-engine/actions/runs/52453176621) completed all synthetic workload checks and uploaded a report artifact.
- A same-workload before/after pair observed strict episode retrieval moving from 1.898 ms to 1.327 ms median and strict context assembly from 4.401 ms to 3.393 ms at 2,500 memories/250 episodes after reusing query preparation.
- A later hosted runner was slower across unrelated workloads too, so this is not a stable speedup claim. Repeat measurements under comparable conditions before attributing any percentage change.

## Future synchronization procedure

1. Refresh canonical engine `main` and its latest CI/performance run.
2. Compare every file under `src/lib/memoryV4/` against the canonical source; do not assume app-side differences are obsolete.
3. Copy only canonical implementation/test modules. Preserve and document host-owned adapter and platform files.
4. Run parity, type-check, deterministic Memory V4 tests, web build, and Android packaging CI when relevant.
5. Update this file and the app changelog with the exact canonical engine commit.
6. Keep private lorebooks, session snapshots, chat histories, credentials, and semantic-model weights out of Git.
