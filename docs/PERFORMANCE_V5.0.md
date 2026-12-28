# RoleplAI v5.0: Performance Pass

This is a performance-only release. It does not add roleplay, memory, lorebook, provider, or Android features, and it does not remove existing behavior.

## Changes

- Token estimation iterates a reusable Unicode segment matcher instead of allocating a full match array and running multiple classification expressions for every segment. The segmentation and per-segment estimate formula are unchanged.
- Audio cache variant lookups use lazily-built prefix indexes in memory and IndexedDB. The persistent key list is indexed once per cache lifecycle instead of being rescanned for each message lookup. Exact-key lookup, legacy underscore prefixes, export/import, and deletion remain supported.
- Memory context assembly builds a duplicate-cluster lookup map once per turn. Resolving a selected record's source cluster is constant-time rather than scanning every duplicate cluster for every selected item. The canonical engine and the app's vendored copy are updated identically.

## Compatibility and safety

- No memory records, lorebook text, campaign snapshots, vector data, or user settings are rewritten by these changes.
- Existing v1-v6 campaign snapshot compatibility and memory privacy / knowledge gates are unchanged.
- Retrieval ranking, token estimates, prompt budgets, and roleplay output are intended to remain behaviorally equivalent.
- No APK build or native Android changes are part of this release.

## Validation

CI type-check and production build are required before considering the performance pass complete. Runtime CPU and thermal improvements still need measurement on a physical Android tablet; source-level optimization alone cannot establish a temperature reduction.
