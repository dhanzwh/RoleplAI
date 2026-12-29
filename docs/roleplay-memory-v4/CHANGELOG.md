# Performance sync — canonical Memory V4 implementation `772fec2b361ad579168b7b2b451bd1fc766326dc`

- Synced the per-record normalized-field WeakMap cache for episode search and its same-ID replacement regression from the canonical engine.
- The WeakMap keys only private immutable-by-replacement episode ledger records. Updating an event under the same ID creates a fresh object and a fresh normalized-field cache entry; host-visible records remain detached.
- Expanded the shared context/episode regression to verify same-ID replacement removes stale title/purpose/tag matches while preserving the newest event.
- RoleplAI's full 52-file vendored TypeScript mirror matches the canonical engine; latest app CI [52455325308](https://github.com/dhanzwh/RoleplAI/actions/runs/52455325308) passed parity, type-check, all 17 Memory V4 test cases, and app build.
- Latest app arm64 APK run [52455325273](https://github.com/dhanzwh/RoleplAI/actions/runs/52455325273) passed and uploaded artifact ID `18117236598` (49,047,465 bytes).
- Benchmark run [52454179359](https://github.com/dhanzwh/roleplay-memory-engine/actions/runs/52454179359) observed 0.152 ms median for strict episode retrieval at 2,500 memories/250 episodes after normalized-record caching. Hosted-runner variance remains visible; no stable percentage or device-level benefit is claimed.
