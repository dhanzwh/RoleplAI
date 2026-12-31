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

To prepare an APK with model files embedded as assets:

```bash
bash scripts/fetch-ondevice-models.sh
gradle -p android-app --no-daemon -ProleplaiVersion=0.1.0-alpha.1 assembleDebug
```

The app installs bundled assets into its private model directory on the first model-install action. The generated `assets/models/` folder is git-ignored so binary weights are not accidentally committed. The standard CI APK does not run the download script.

The combined payload is roughly 1.36 GB before APK packaging. Treat the offline-pack APK as a sideload-only experiment until storage, installation, RAM and inference performance have been tested on actual devices. It is not a sensible default Play distribution.

## Device note

EmbeddingGemma is the first semantic stage. Qwen reranks a small candidate shortlist and is optional because loading a 0.6B cross-encoder plus its embedding table has a substantial RAM and thermal cost. The Android implementation tries the GPU delegate first and falls back to CPU if GPU compilation is unavailable. No performance claim is made until measured on physical hardware.
