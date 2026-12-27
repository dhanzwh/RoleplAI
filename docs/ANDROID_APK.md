# RoleplAI Android (native Compose + embedded backend)

The Android application lives in `android-app/`. It is a native Jetpack Compose client and runs the existing RoleplAI Express backend inside the APK with the pinned Node.js Mobile arm64 runtime. It does not require a separate backend host.

## Architecture

- **Native UI:** Jetpack Compose screens for sessions, streamed chat, API/model settings, character-card import, and Memory v4 inspection.
- **Local backend:** `server.ts` is built with the same `npm run build` used by the web app. The Android runtime starts `dist/server.cjs` on a random loopback port.
- **Request security:** The local server binds only to `127.0.0.1` and requires a fresh per-process token on every API request. The token stays in app-private storage / process memory.
- **Persistent data:** RoleplAI's vector cache and Memory v4 snapshots are redirected into app-private storage. Updating the APK replaces only its runtime bundle, not the user data folder.
- **No embedded secret:** Gemini/OpenRouter keys are entered by the user in the app and encrypted with the Android Keystore. No API key is included in the APK or CI.

## Build locally

Requirements: Node.js 22+, JDK 17, Android SDK platform 35, NDK 26.3.11579264, CMake 3.22.1, and Gradle 8.9.

```bash
npm ci
npm run build
npm run build:android-runtime
bash scripts/fetch-libnode-android.sh
gradle -p android-app --no-daemon assembleDebug
```

APK output:

```
android-app/app/build/outputs/apk/debug/app-debug.apk
```

The first supported ABI is **arm64-v8a**. The APK is debug-signed for sideload testing; it is not a Play Store release-signed package.

## GitHub Actions release

The **Android APK** workflow builds on relevant pull requests and pushes to `main`. To publish a preview release, run the workflow manually and enter a version, or push a tag such as `android-v0.1.0`. The workflow attaches the installable arm64 debug APK to a prerelease.

The build does not need a Gemini API key. API keys are configured inside the installed app.

## Runtime behaviour

The app keeps its local Node server alive with a foreground service (Android labels this service as a special-use foreground service). Android displays an ongoing notification while the local engine is active. Force-stopping the app stops the runtime. Battery-management policies from individual ROMs can still terminate the process.

Memory v4 snapshots and vector cache files live in the app-private data area and are not removed when the app is updated. Clearing application data or uninstalling removes them.

## Feature parity

The Android client uses the original RoleplAI chat streaming, Gemini/OpenRouter generation, server-side lorebook retrieval, embeddings, Memory v4, summary, and TTS endpoints. Its native screens are intentionally separate from the original React UI. Browser-only integrations (such as Google Drive OAuth and the full web background editor) require native adapters before they can be called feature-complete; they are not silently represented as working.
