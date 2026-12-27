# Roleplay Memory Engine v4.0 — Android ONNX Integration

This directory contains the verbatim Kotlin ONNX Runtime runner and tokenizer contract copied from `https://github.com/dhanzwh/roleplay-memory-engine/tree/main/android`.

## Files

- `TokenizerContract.kt` — Strict tokenizer port (`JinaTokenizerPort`), query/document marker policy, 32-token fixed `[MASK]` query expansion contract, 256-token mobile document ceiling, and reference scoring masks.
- `JinaColbertOnnxRunner.kt` — Local ONNX Runtime Android runner executing `model_int8.onnx` on CPU by default (`com.microsoft.onnxruntime:onnxruntime-android:1.32.0`), returning 128-dimensional unit-normalized token vectors + scoring masks matching `src/lib/memoryV4/androidSemanticBridge.ts`.

## Required Model Download (Not Bundled)

Run the SHA-256-verified downloader script from the repository root when preparing an Android device build:

```bash
python3 scripts/download_jina_colbert_int8.py --out ./android-models/jina-colbert-v2-int8
```

Pinned artifact metadata (from `docs/roleplay-memory-v4/MODEL_LICENSE_AND_ATTRIBUTION_V4.0.md`):

- Base model: `jinaai/jina-colbert-v2` (rev `4552c4dc1ffd7d7a635b6a41a1077fe9c9cdd974`)
- Quantized ONNX derivative: `dwnmf/jina-colbert-v2-int8-onnx` (`model_int8.onnx`, 564,161,690 bytes)
- Expected SHA-256: `b4c0b1e2db67bdd70a8bffd6c2e5ac0435e48cb127644b20a78567ce92dc505a`
- Tokenizer config commit: `6392a2804e167294b5c977b3fddce4d0da0ac0c1`
- License: **CC BY-NC 4.0** (personal, non-commercial use only; retain attribution).

## Android Host App Setup Checklist

1. Add Gradle dependency in your Android app module:
   ```kotlin
   implementation("com.microsoft.onnxruntime:onnxruntime-android:1.32.0")
   ```
2. Implement `JinaTokenizerPort` (JNI wrapper over Hugging Face `tokenizers` or equivalent exact XLM-RoBERTa / Jina-ColBERT-v2 tokenizer) — `TokenizerContract.kt` is an interface contract, **not** a complete tokenizer implementation.
3. Verify exact parity against the pinned tokenizer recipe:
   - `[QueryMarker]` prefix + fixed 32-position `[MASK]` query expansion with `attend_to_mask_tokens = true`
   - `[DocumentMarker]` prefix + 256-token mobile document cap + `mask_punctuation = true`
   - 128-dimensional unit-normalized outputs per retained token
4. Store the derived `.rpmi` binary semantic sidecar separately from campaign snapshots and never inside the original immutable lorebook.
5. Bridge `encodeQuery(text)` and `encodeDocument(text)` into TypeScript's `AndroidColbertSemanticAdapter` (`src/lib/memoryV4/androidSemanticBridge.ts`). When the native bridge or model is unavailable, the engine automatically falls back to BM25F/RRF with an explicit diagnostic warning.

## Validation Status in This Workspace

- **NOT executed here**: Kotlin compilation, Gradle build, ONNX Runtime Android loading, and on-device inference/benchmarks (no Android SDK, Gradle, `kotlinc`, or target device is installed in this web applet workspace).
- Only the TypeScript contracts, `AndroidColbertSemanticAdapter`, `.rpmi` binary serialization, and BM25F fallback paths are tested locally in Node.js.
