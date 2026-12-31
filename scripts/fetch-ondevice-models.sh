#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/android-app/app/src/main/assets/models"
GEMMA_REV="9be6e8b90982095dc05c2bd162e4b954ee4dbac7"
QWEN_REV="cf03b1fe9a326b368c833c3d032489d7d3574b3f"
GEMMA_BASE="https://huggingface.co/litert-community/embeddinggemma-2-text-270m-litert-lm/resolve/$GEMMA_REV"
QWEN_BASE="https://huggingface.co/litert-community/Qwen3-Reranker-0.6B-LiteRT/resolve/$QWEN_REV"

mkdir -p "$DEST"
download() {
  local name="$1" url="$2" sha="$3" minimum="$4"
  local target="$DEST/$name"
  if [[ -f "$target" ]] && [[ "$(stat -c%s "$target")" -ge "$minimum" ]] && [[ "$(sha256sum "$target" | cut -d' ' -f1)" == "$sha" ]]; then
    echo "Verified existing $name"
    return
  fi
  rm -f "$target.part"
  echo "Downloading $name"
  curl --fail --location --retry 5 --retry-all-errors --output "$target.part" "$url"
  [[ "$(stat -c%s "$target.part")" -ge "$minimum" ]]
  [[ "$(sha256sum "$target.part" | cut -d' ' -f1)" == "$sha" ]]
  mv "$target.part" "$target"
}

download "embeddinggemma-2-text-270m.litertlm" "$GEMMA_BASE/embeddinggemma-2-text-270m.litertlm" "2d079ee2f6f066b1f368e8d7c819f55214eaef1d0513b312321901f30ab286fb" 150000000
download "qwen3rerank_gpu_fp16.tflite" "$QWEN_BASE/qwen3rerank_gpu_fp16.tflite" "d030d236b4f41c96bb62e3eca94a6252a74bf742a66b141124bab943a64b7c93" 800000000
download "embeddings_fp16.bin" "$QWEN_BASE/embeddings_fp16.bin" "4db07e67017a280cfc1db7788d5ad70b1553011cf51ba4ae57ba9af1b39ca341" 280000000

for name in vocab.json merges.txt; do
  if [[ ! -s "$DEST/$name" ]]; then
    curl --fail --location --retry 5 --retry-all-errors --output "$DEST/$name.part" "$QWEN_BASE/$name"
    [[ -s "$DEST/$name.part" ]]
    mv "$DEST/$name.part" "$DEST/$name"
  fi
done

echo "Offline model pack staged in $DEST"
du -sh "$DEST"
