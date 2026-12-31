# On-device model assets

This folder documents the model payloads used by the Android alpha. The actual weights are intentionally not committed to Git.

## Models

- **EmbeddingGemma 2 Text 270M**: LiteRT-LM embedding model, approximately 165 MB.
- **Qwen3-Reranker-0.6B-LiteRT**: LiteRT cross-encoder. Its payload includes an approximately 882 MB graph, 311 MB fp16 token embedding table, and tokenizer files.

Both model repositories are Apache-2.0. Exact immutable Hugging Face revisions, download URLs and SHA-256 checksums for the large binary files are recorded in `android-app/models/manifest.json`.

## Default delivery

The Android app downloads each model only after the user presses its download button. Files are stored in app-private storage, verified before installation, and are not required for the app to function. BM25F remains the baseline when no model is installed.

This keeps the default APK reasonably small and avoids a 1.36 GB mandatory download. Model checksums are cached after verification so the app does not hash hundreds of megabytes on every health check.

## Optional offline model-pack APK

To fetch the pinned model files into a local, git-ignored payload cache for inspection or future AI-pack packaging:

```bash
bash scripts/fetch-ondevice-models.sh
# Model files are intentionally not embedded in the APK.
# Use Play for On-device AI fast-follow/on-demand packs for production distribution.
```

The generated `android-app/model-payload/` folder is git-ignored so binary weights are not accidentally committed. The standard APK never embeds model weights. The app downloads files directly into private storage after the user requests them. For a future Play distribution, use Play for On-device AI fast-follow/on-demand packs rather than placing `.litertlm` files in APK assets.

The combined payload is roughly 1.36 GB. It is a separate model payload, not an APK component. Do not ship `.litertlm` weights in APK assets.

## Device note

EmbeddingGemma is the first semantic stage. Qwen reranks a small candidate shortlist and is optional because loading a 0.6B cross-encoder plus its embedding table has a substantial RAM and thermal cost. The Android implementation tries the GPU delegate first and falls back to CPU if GPU compilation is unavailable. No performance claim is made until measured on physical hardware.
