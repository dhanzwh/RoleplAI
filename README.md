# RoleplAI

A TypeScript-powered AI roleplay workspace for character-driven conversations, persistent chat sessions, lorebooks, and narrative memory. RoleplAI is built with React, Vite, and the Google GenAI SDK, with a browser-first interface designed to work on desktop and mobile.

> **Project status:** Alpha pre-release (`0.1.0-alpha.1`). Features, model compatibility, and internal APIs may change as reliability and device testing continue.

## Highlights

- **Character-driven roleplay** with Tavern character card (PNG) import.
- **Multiple persistent sessions** with one active conversation at a time.
- **Lorebook and narrative memory** tools, including structured entry review and optional vector-backed retrieval.
- **Android on-device semantic memory** using optional EmbeddingGemma 2 and Qwen3 reranking; model files download on demand and are not included in the default APK.
- **Streaming AI responses** through supported model providers.
- **Text-to-speech** generation and local audio caching.
- **Session and settings backup** with import/export support.
- **Optional Google Drive sync** for cross-device backups.
- **Mobile-friendly interface** with windowed message rendering for long conversations.

## Tech stack

- TypeScript
- React 19
- Vite 6
- Tailwind CSS 4
- Google GenAI SDK
- localForage / IndexedDB for browser persistence

## Getting started

### Requirements

- Node.js 20 or newer (recommended)
- npm
- API credentials for the model provider you intend to use

### Install

```bash
git clone https://github.com/dhanzwh/RoleplAI.git
cd RoleplAI
npm install
```

### Configure

Create a local `.env` file if you use the server-side features. Never commit API keys or OAuth secrets. The application also exposes provider configuration in its Settings UI; use the option appropriate to your deployment and review the provider's key-handling guidance before exposing a public instance.

### Run locally

```bash
npm run dev
```

### Validate and build

```bash
npm run lint
npm run build
```

The Vite app is built into `dist/`. The build script also bundles the Express server entry point.

## Mobile performance notes

RoleplAI can process large prompts, long chat histories, lorebook indexes, images, and cached audio. These workloads can be demanding in mobile browsers.

Current safeguards include:
- Only the selected chat's vector lorebook is hydrated into the in-memory memory engine at startup.
- Switching chats invalidates the previous response stream so only the selected session remains active.
- Message history is rendered in a window rather than mounting the entire conversation at once.
- OAuth callback handling uses browser messaging and storage events instead of a continuous high-frequency polling loop.

For the smoothest mobile experience, keep only the features you need enabled, especially automatic scene backgrounds, automatic summarization, TTS, and vector memory indexing. Large character images and very long conversations can still increase memory use.

The vendored memory engine alpha is synchronized from the canonical [roleplay-memory-engine](https://github.com/dhanzwh/roleplay-memory-engine) repository. Its app test command includes the shared context-consolidation and episodic retrieval regression. See [upstream sync notes](docs/roleplay-memory-v4/UPSTREAM_SYNC.md) for the canonical source revision, expanded context/episode regressions, and benchmark workflow. App CI checks this source parity against upstream on every push and pull request, plus a weekly scheduled check.

## Project structure

```text
src/
  components/   UI components and settings
  constants/    Shared presets and constants
  lib/          AI, storage, audio, and narrative-memory modules
  App.tsx       Main application and session orchestration
  main.tsx      React entry point
```

## Development

- Keep changes focused and preserve existing chat data formats unless a migration is included.
- Prefer mobile-safe, bounded work for background tasks and caches.
- Add or update tests when changing memory, parsing, storage, or session lifecycle behavior.
- Run `npm run lint` and `npm run build` before submitting a change.

See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidance and [SECURITY.md](SECURITY.md) for responsible vulnerability reporting.

## Privacy and data

Chat sessions, settings, and audio cache are stored in the browser using local storage / IndexedDB. Optional Google Drive sync sends selected application data to the user's configured Drive account. Model prompts and responses are sent to the selected AI provider. Do not store secrets in character cards, lorebooks, or exported chat files.

## License

No license has been declared yet. Until a license is added, the source is published for viewing but standard copyright restrictions apply. Do not assume permission to redistribute or create derivative works.
