# Memory V4 upstream synchronization

## Source of truth

- Canonical engine: https://github.com/dhanzwh/roleplay-memory-engine
- Canonical branch: `main`
- Synced upstream commit: `20b103c47161bab5bf1a3c07e8adb3921cd3e6cb`
- Sync date: 2026-12-29
- Host adapter: `src/lib/memoryV4Integration.ts`
- Vendored engine: `src/lib/memoryV4/`

RoleplAI vendors TypeScript source because its server and host adapter import engine modules by relative path. Do not replace this arrangement with a second runtime copy or an unpinned package install without a separate migration plan.

## Files synchronized in this update

The following files were copied from the canonical engine without app-specific edits:

- `geographicIdentity.ts`
- `hybridRetrieval.ts`
- `roleplayMemoryEngine.ts`
- `temporalWorldState.ts`
- `lorebookSearch.demo.ts`
- `socialRelations.ts` (follow-up canonical fix for Indonesian whitespace tokenization)
- `episodicGeography.test.ts` and `narrativeVoice.test.ts` (updated schema-v6 regression assertions)

The final parity check against upstream commit `20b103c47161bab5bf1a3c07e8adb3921cd3e6cb` confirms all 51 vendored engine files are byte-identical to their matching canonical upstream files. The implementation changes reduce repeated token scans, rank-object enumeration, geography snapshots, entity collection creation, world-fact rescans, and fix multiword Indonesian address-term parsing. Ranking formulas, permission gates, source provenance, ordering, and context policy remain unchanged.

## App-specific code intentionally kept separate

Do not overwrite these host-owned integration layers during a source sync:

- `src/lib/memoryV4Integration.ts`: filesystem persistence, snapshot validation/migration, backups, read-only lorebook import, Android semantic bridge, and host adapter.
- `server.ts`: Express session, memory, knowledge, world-state, and roleplay-mode API routes.
- `src/lib/lorebookMemoryEngine.ts`: legacy memory path retained for reversible fallback.
- `android/` and `android-app/`: native runtime and optional on-device semantic bridge.

This update does not change snapshot schema v6, v1-v5 restore support, app session formats, or prompt-source selection.

## Verification

Run:

```bash
npm run lint
npm run test:memory-v4
npm run build
```

The CI suite executes the same deterministic Memory V4 tests. It intentionally excludes `roleplaySearch.realCorpus.test.ts`, which requires a private, user-supplied lorebook and must never be run against a fabricated or committed personal corpus.

Run the informational benchmark with:

```bash
npm run benchmark:memory-v4
```

The manual [Memory V4 Performance workflow](https://github.com/dhanzwh/RoleplAI/actions/workflows/memory-v4-performance.yml) runs the same harness on Node.js 22. Timings are diagnostic only; there are no wall-clock CI pass/fail thresholds. No Android device latency, battery, or thermal claim follows from a desktop benchmark.

## Future synchronization procedure

1. Refresh the canonical engine's latest `main` commit and CI result.
2. Compare the files under `src/lib/memoryV4/` with the upstream source tree; do not assume all app-side differences are obsolete.
3. Copy only canonical engine modules. Preserve and document host-only adapters and any intentional app patches.
4. Run type-check, deterministic Memory V4 tests, app build, and Android packaging CI when relevant.
5. Update this file and the Memory V4 changelog with the exact upstream commit SHA and test result.
6. Keep private lorebooks, session snapshots, chat histories, credentials, and semantic-model weights out of Git.


## Host semantic-sidecar lifecycle audit

Source replacement/removal is authoritative in `RoleplayMemoryEngine`. The host adapter now uses each ingestion result's exact `added`, `updated`, and `removed` record IDs to invalidate any matching semantic vectors. It does not rely only on `sourceRevision`, because a message can change while a caller accidentally reuses the same revision token and the stable parser segment ID.

After invalidation, the adapter atomically rewrites the session's `.semantic.rpmi` sidecar, or deletes it when no vectors remain. This is applied to single-message ingestion, batch ingestion, immutable lorebook refresh, and source deletion. An unchanged record retains its existing vector; unrelated records in the same sidecar remain untouched. BM25F remains the fallback whenever there is no usable semantic index/bridge.

App CI now checks the vendored source against the canonical engine's live `main` on every push and pull request, plus a weekly scheduled run and manual dispatch, using `scripts/check-memory-v4-upstream-sync.mjs`. The engine package's root `index.ts` export barrel is intentionally excluded because RoleplAI imports the implementation modules directly rather than consuming the package barrel. Run `npm run check:memory-v4-sync` locally when the engine repository is checked out beside RoleplAI, or pass an explicit upstream directory to the script. This turns an overlooked engine release into an explicit CI failure even when no one has pushed to the app repository that week.

The host integration test `src/lib/memoryV4Integration.test.ts` covers:
- Same-length text edits that retain both the record ID and the host revision token.
- Batch edits where one record changes and another remains unchanged.
- Source deletion, persisted sidecar cleanup, and restart restoration.


## Verified app integration checkpoint

- Host adapter lifecycle fix commit: `cfcfee6fbe0f87401eb55ed0da2eb03a57671c09`.
- Host test addition: `603403ac8c6b14c3c5de2089e2f05220b8f4501c`.
- Test command inclusion: `78d926d61e08e68141aaa8f55b54d836b7b05f64`.
- CI run [52448713983](https://github.com/dhanzwh/RoleplAI/actions/runs/52448713983) completed successfully on the code/test commit: type-check, all 16 test cases, and app build passed.
- The 16 cases consist of the 13 deterministic vendored test programs plus three host-side semantic-sidecar lifecycle tests.
- A later documentation-only app commit `4d50c23f9e0e0751981e0fb2b7cbac28a961eecb` started a fresh CI run `52448793097`; at this checkpoint it had passed type-check and was still executing tests.
- Android packaging for the adapter code change was running under [52448713956](https://github.com/dhanzwh/RoleplAI/actions/runs/52448713956). Do not call an APK build successful until this run reports success.

## Latest verified CI and Android checkpoint

- The source parity checker passed against the live canonical engine checkout on commit `e1985af3bdbe1d8be3dce86a98181d85e2eb534f`.
- App CI run [52449105892](https://github.com/dhanzwh/RoleplAI/actions/runs/52449105892) completed successfully: upstream parity, TypeScript type-check, all 16 regression cases, and app build passed.
- Android APK run [52448713956](https://github.com/dhanzwh/RoleplAI/actions/runs/52448713956) completed successfully for the semantic-sidecar adapter code. Gradle built and uploaded the `RoleplAI-Android-arm64` artifact (49,047,216 bytes).
- Current app `main` head: `ca5f5c92259061b1f1818b43bd817e35e49e7b45`. CI run [52449355902](https://github.com/dhanzwh/RoleplAI/actions/runs/52449355902) passed upstream parity, type-check, all 16 regression cases, and the app build. A fresh Android run [52449355858](https://github.com/dhanzwh/RoleplAI/actions/runs/52449355858) was still running at the last check; an earlier APK run for the adapter code change is already successful.
