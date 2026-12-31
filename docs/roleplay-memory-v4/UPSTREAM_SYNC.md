# Memory V4 upstream synchronization

## Source of truth

- Canonical engine: https://github.com/dhanzwh/roleplay-memory-engine
- Canonical branch: `main`
- Synced upstream TypeScript implementation checkpoint: `28460a30e564e810ef9b1058d50ab1babb298a9d`.
- Sync date: 2026-12-31
- App vendor directory: `src/lib/memoryV4/`
- Host adapter: `src/lib/memoryV4Integration.ts`

RoleplAI vendors TypeScript source because its server and host adapter import the engine modules by relative path. The app remains a consumer of the canonical engine, not a second independent engine implementation. The package-level `index.ts` export barrel is intentionally excluded because RoleplAI imports implementation modules directly.

## Changes included in this synchronization

The all canonical TypeScript implementation and regression-test files under `src/lib/memoryV4/` are byte-identical to their canonical root-level counterparts in `roleplay-memory-engine/main`.

The most recent implementation changes include:

- `incrementalMemoryIndex.ts`: maintains a derived `sourceId → memory IDs` reverse lookup and `listRecordsBySourcePrefix()` so source-scoped operations and lorebook namespace refresh visit matching source buckets rather than scanning every memory. Source ownership moves and snapshot restoration rebuild the lookup correctly.
- `roleplayMemoryEngine.ts`: uses the reverse source lookup for source-scoped listing and removal.
- `episodicMemory.ts`: maintains a derived `memory ID → episode IDs` reverse lookup so detaching replaced/deleted memory records visits only affected episodes. Event replacement, shared links, and snapshot restoration are covered.
- `entityCatalog.ts`: character records support typed, identity-linked `relationshipFacts` that distinguish biological parentage from co-resident household roles and can carry `knownByCharacterIds` knowledge boundaries. The lorebook parser links explicit Indonesian/English biological mother/father and child statements bidirectionally, retains explicit told/understands cues for the child and named biological parent, and separately extracts positive co-residence links while excluding names in negated clauses. It derives a non-biological step-parent only from explicit biological parentage plus explicit spouse evidence; co-residence alone never implies parentage. Step-parent derivation also propagates the family relationship knowledge boundary to the spouse and other explicitly identified biological parents.
- `contextPlanner.ts`: canonical personal names are explicitly the default for ordinary reference and familiar direct address; role/title labels are descriptors, not repetitive stock vocatives. Indonesian `Mas` and `Abang` are kinship/honorific terms rather than given names. Typed family relationships are rendered distinctly, biological parents are not replaced by aunt/courtesy titles, children receive direct maternal/paternal address guidance, step-parent bonds remain meaningful without being mislabeled as biological, and relationship facts are filtered by NPC knowledge when strict perspective mode is active.
- `contextAssemblyRegression.test.ts`: adds canonical-name prompt guidance, Indonesian kinship-address, adoption/guardianship extraction and prompt-boundary checks, shared-parent parsing, and episode reverse-link restoration regressions. Engine CJS regressions also cover parentage parsing, child awareness, non-biological co-resident caregivers, and relationship-knowledge isolation.

- `roleplayMemoryEngine.ts`: revision-scoped exact-duplicate consolidation data now caches the duplicate-member and cluster-provenance lookup maps used by context assembly. Public `consolidate()` still returns detached copies.
- `episodicMemory.ts`: episode search prepares normalized query text/tokens once per scan, uses a shared token Set for field-overlap membership, and clones only the bounded sorted result set. A WeakMap keyed by private immutable-by-replacement episode records caches normalized field phrases/tokens; same-ID event replacement receives a fresh cache entry. The raw query remains available for the explicit participant-ID check, and returned episodes remain detached.
- `lorebookSearch.demo.ts`: configurable multi-scale benchmark for ordinary and strict-permission context, isolated memory and episode retrieval, BM25F catalog search, and hybrid reranking.
- `contextAssemblyRegression.test.ts`: shared regression for consolidation-cache invalidation, source/provenance retention, snapshot restoration, episode result limits, review/knowledge gates, detached values, exact score/matched-field stability, and same-ID episode replacement invalidation.

The app-only host adapter, Express routes, native Android integration, legacy fallback, and persisted snapshot schema v6 were not overwritten. No campaign corpus, chat history, semantic model weights, or private data was added.

- `lorebookStructure.ts`: every imported lorebook chunk is deterministically classified and enriched with explicit date, time, location, labelled participants, field names, and typed retrieval tags. `MemoryRecord.lorebookStructure` persists this typed object and survives snapshot round-trip; source prose is preserved unchanged and missing values remain missing.
- `lorebookStructure.test.ts`: covers Indonesian event headers, normalized dates, labelled location/participants, missing metadata, deterministic search text, and source preservation.
- App host adapter: dated `[Event dd/mm/yyyy hh:mm:ss]` headers are split into independent chunks so adjacent scenes do not share participant/location metadata. A read-only preview endpoint and Settings UI inspector expose entry/category/date/location/participant coverage before synchronization.
- Structured tags feed the existing BM25F lexical index; no retrieval ranking weights or snapshot schema were changed. No private campaign corpus was committed.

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

## Latest synchronization checkpoint

- Canonical engine source checkpoint: `28460a30e564e810ef9b1058d50ab1babb298a9d`.
- RoleplAI CI [52993282832](https://github.com/dhanzwh/RoleplAI/actions/runs/52993282832) passed byte-for-byte upstream parity for all 54 TypeScript files, type-check, deterministic Memory V4 tests (including event chunk boundaries and structured metadata), and application build.
- Android APK workflow [52993282734](https://github.com/dhanzwh/RoleplAI/actions/runs/52993282734) was still preparing the Android SDK at the last check.
- Settings now includes a structured-entry browser with category/search filters; the server exposes paginated structured lorebook records from persisted metadata. Preview and browsing are read-only, and the original lorebook remains immutable.
- RoleplAI code sync checkpoint: `2de4375ab6f77fe7caa83da8843c6bfbd47c8b02`.
- Synced files: `entityCatalog.ts`, `contextPlanner.ts`, and `contextAssemblyRegression.test.ts`; the app parity workflow verifies the complete vendored TypeScript set against engine `main`.
- Engine CI [52946649394](https://github.com/dhanzwh/roleplay-memory-engine/actions/runs/52946649394) passed type-check, build, and full regression tests.
- RoleplAI CI [52946534506](https://github.com/dhanzwh/RoleplAI/actions/runs/52946534506) passed live 52/52 parity, type-check, deterministic Memory V4 regressions, and production app build.
- Android arm64 APK [52946534535](https://github.com/dhanzwh/RoleplAI/actions/runs/52946534535) completed successfully and uploaded `RoleplAI-Android-arm64` artifact ID `18322446450` (49,054,556 bytes).

## Previous verified synchronization checkpoint (2026-12-31)

- Canonical engine implementation checkpoint synchronized: `b87ba72e60afdf2937930826569e17cd62e87604`.
- Current RoleplAI code sync checkpoint: `a4bcf2975f31a20672656a998b34a7b7cfddecaf`.
- Parity check: 52 of 52 vendored TypeScript implementation/test files match canonical root-level engine files. Only the package-level `index.ts` barrel is intentionally excluded.
- Latest app CI [52944397383](https://github.com/dhanzwh/RoleplAI/actions/runs/52944397383) passed live upstream parity, type-check, deterministic Memory V4 regressions, and the production web build.
- Android APK [52944397437](https://github.com/dhanzwh/RoleplAI/actions/runs/52944397437) completed successfully and uploaded `RoleplAI-Android-arm64` artifact ID `18320354219` (49,052,331 bytes).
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


## Alpha channel: on-device dense retrieval and lorebook review

- Package identity is `0.1.0-alpha.1`; Android pre-release tags use `android-alpha-*`. User-facing engine labels say Alpha. The `memory-v4` route and storage names remain compatibility namespaces.
- Canonical engine now exports `DenseSemanticIndex`, `OnDeviceDenseRetrieval`, and `createAndroidNativeModelBridge`. Dense sidecars serialize separately and use EmbeddingGemma's query/document task prefixes. External dense candidates are fused by the core engine only after its own knowledge visibility and geography gates.
- The app's `memoryV4Integration.ts` connects the Node/TypeScript engine to an Android loopback inference service. It incrementally embeds 12 missing/changed immutable lorebook records per turn, persists a separate dense vector sidecar, and reranks a shortlist with Qwen when that model is installed. BM25F/ColBERT remain fallback paths.
- Android native runtime: LiteRT-LM 0.21.0 for EmbeddingGemma 2 Text 270M; LiteRT 2.5.0 CompiledModel for Qwen3-Reranker-0.6B. Models are user-triggered downloads into app-private storage, SHA-256 verified, and not part of the default APK or Git repository. The local payload script is `scripts/fetch-ondevice-models.sh`; downloaded weights live in a git-ignored directory.
- Android toolchain was upgraded to AGP 9.5.3, Gradle 9.8.1, Kotlin 2.4.0 built-in support, Java 21, and compile/target SDK 36 to support the current LiteRT-LM bytecode. The standard APK build completed and its artifact was downloaded and inspected; no model weights are bundled.
- Lorebook browser now supports editing derived title/category/date/time/location/participants/fields/tags. Every edit creates a rollback backup, sets reviewer metadata, updates lexical tags, invalidates dense/ColBERT sidecars, and preserves original source text.
- Verification: engine CI run `52998503788` passed; app CI run `52999238828` passed. Android APK run `52999238842` completed successfully at source commit `74a759653091819a53519bb08c5135e20f715c0d`. Artifact `18342809963` contains `RoleplAI-0.1.0-alpha.1-arm64-debug.apk` (119,528,653 bytes; SHA-256 `3198abfedb51dfa6dd56fa77c16794b503e25ece8eb1dc409fef3e8c29b514dc`). The APK was extracted and inspected; it contains no bundled model weights.
- Next engine tasks remain canonical entity/alias resolution, relationship and episode extraction, legacy lorebook reprocessing, and labelled retrieval evaluation before ranking-weight changes.
