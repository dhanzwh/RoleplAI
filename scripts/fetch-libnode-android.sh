#!/usr/bin/env bash
set -euo pipefail

NODEJS_MOBILE_VERSION="24.20.0-0"
ZIP_NAME="nodejs-mobile-android-${NODEJS_MOBILE_VERSION}.zip"
ZIP_URL="https://github.com/digidem/nodejs-mobile/releases/download/v${NODEJS_MOBILE_VERSION}/${ZIP_NAME}"
ZIP_SHA256="f5ffbaf4f2679fa9180b0758c637c2f8fc8828300f95129badf213a028fb37bb"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NODE_DIR="${ROOT}/android-app/node-mobile"
JNI_DIR="${ROOT}/android-app/app/src/main/jniLibs/arm64-v8a"

if [[ -f "${NODE_DIR}/VERSION" ]] && [[ "$(cat "${NODE_DIR}/VERSION")" == "${NODEJS_MOBILE_VERSION}" ]] && [[ -f "${JNI_DIR}/libnode.so" ]]; then
  echo "Pinned libnode ${NODEJS_MOBILE_VERSION} already present."
  exit 0
fi

WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT

curl --fail --location --silent --show-error --output "${WORK}/${ZIP_NAME}" "${ZIP_URL}"
echo "${ZIP_SHA256}  ${WORK}/${ZIP_NAME}" | sha256sum --check -
mkdir -p "${WORK}/extract"
unzip -q "${WORK}/${ZIP_NAME}" "bin/arm64-v8a/libnode.so" "include/node/*" -d "${WORK}/extract"

rm -rf "${NODE_DIR}"
mkdir -p "${NODE_DIR}/lib/arm64-v8a" "${NODE_DIR}/include" "${JNI_DIR}"
cp "${WORK}/extract/bin/arm64-v8a/libnode.so" "${NODE_DIR}/lib/arm64-v8a/libnode.so"
cp -R "${WORK}/extract/include/node" "${NODE_DIR}/include/node"
cp "${WORK}/extract/bin/arm64-v8a/libnode.so" "${JNI_DIR}/libnode.so"
printf '%s\n' "${NODEJS_MOBILE_VERSION}" > "${NODE_DIR}/VERSION"
echo "Extracted libnode ${NODEJS_MOBILE_VERSION} for arm64-v8a."
