import { fastLorebookHash, estimateTokenCount } from "./tokenUtils";
import { safeLocalStorage } from "./storage";
import { parseApiKeys, mergeApiKeyStrings } from "./identityCloak";

export interface WarningNotice {
  type: "spike" | "quota" | "max_tokens" | "safety" | "auth" | "timeout" | "generic";
  code?: string;
  title: string;
  message: string;
  canRetry?: boolean;
  canContinue?: boolean;
  details?: string;
  finishReason?: string;
}

export interface ChatMessage {
  id?: string;
  role: "user" | "model";
  text: string;
  thinkingThought?: string;
  modelNameUsed?: string;
  timeTakenSec?: number;
  tokensGenerated?: number;
  tokensPerSec?: number;
  variants?: Omit<ChatMessage, "variants">[];
  activeVariantIndex?: number;
  isSummarized?: boolean;
  summary?: string;
  warningNotice?: WarningNotice;
}

export interface GeminiSettings {
  apiProvider?: "gemini" | "openrouter";
  openRouterApiKey?: string;
  apiKey: string;
  model: string;
  topP: number;
  topK: number;
  temperature: number;
  maxOutputTokens: number;
  summaryMaxTokens?: number;
  systemPrompt: string;
  maxContextTokens: number;
  safetyFilter: boolean;
  nsfwVulgarity: boolean;
  ttsVoice?: string;
  ttsPrompt?: string;
  volume?: number;
  ttsPitch?: "child" | "kid" | "teen" | "adult" | "mature";
  studioPolish?: boolean;
  ttsModel?: string;
  thinkingEnabled?: boolean;
  thinkingLevel?: "MINIMAL" | "LOW" | "MEDIUM" | "HIGH" | "XHIGH";
  chatBgImage?: string;
  chatBgOpacity?: number;
  chatBgBlur?: number;
  autoSceneBg?: boolean;
  huggingfaceApiKey?: string;
  huggingfaceModel?: string;
  // Hybrid Search & Embedding Settings:
  embeddingProvider?: "gemini" | "huggingface";
  geminiEmbeddingModel?: string;
  geminiEmbeddingApiKey?: string;
  embeddingModel?: string;
  embeddingEndpoint?: string;
  embeddingApiKey?: string;
  embeddingQueryInstruction?: string;
  embeddingQueryTemplate?: string;
  memoryBm25Weight?: number;
  memoryVectorWeight?: number;
  memoryRrfK?: number;
  memoryCandidateTopN?: number;
  memoryReturnTopM?: number;
  recentChatShare?: number; // Share of remaining token budget for recent chat (default 40%)
  autoSummarize?: boolean; // Automatically summarize & vector each new AI response into Lorebook
  // OpenRouter & Nemotron Advanced Sampling Options:
  frequencyPenalty?: number;
  presencePenalty?: number;
  repetitionPenalty?: number;
  minP?: number;
  openRouterWebSearch?: boolean;
  openRouterMiddleOut?: boolean;
  // Non-Google Free Search & Free Maps Roleplay Context Grounding:
  enableWebSearchGrounding?: boolean;
  enableMapsGrounding?: boolean;
  sceneContextLabel?: string;
  // Roleplay Memory Engine v4.0 (optional layer with BM25F/RRF fallback):
  enableMemoryV4?: boolean;
  memoryV4StrictKnowledge?: boolean;
  memoryV4PerspectiveIds?: string;
  memoryV4ActiveSpeakerIds?: string;
  memoryV4IncludeCausalRecall?: boolean;
}

export interface PlayingAudio {
  source: AudioBufferSourceNode;
  gainNode: GainNode;
  audioCtx: AudioContext;
}

/**
 * Calculates how many recent messages fit into the active AI context window
 * taking into account fresh slider context tokens, max AI output tokens,
 * recent chat share percent, and calibrated token estimation.
 * Synchronized 100% with the backend context engine in server.ts.
 */
export function computeContextMessageCount(
  messages: ChatMessage[],
  settings?: GeminiSettings,
  _lorebook?: string
): number {
  if (!messages || messages.length === 0) return 0;

  // 1. Read slider value fresh (Never hardcode a context size)
  const requestedMaxTokens = settings?.maxContextTokens !== undefined ? Number(settings.maxContextTokens) : 0;
  const sliderValue = requestedMaxTokens > 0 ? requestedMaxTokens : 1000000;
  const outputTokensReserved = Math.max(128, Number(settings?.maxOutputTokens) || 4096);

  // Usable input budget = slider value minus max AI output tokens
  const usableInputBudget = Math.max(100, sliderValue - outputTokensReserved);

  // System prompt token cost
  const systemPromptTokens = settings?.systemPrompt ? estimateTokenCount(settings.systemPrompt) : 0;
  const remainingBudget = Math.max(0, usableInputBudget - systemPromptTokens);

  // Recent chat history share (default 40%)
  const recentChatShareFrac = Math.max(0.05, Math.min(0.95, (Number(settings?.recentChatShare) || 40) / 100));
  const chatBudgetTokens = Math.floor(remainingBudget * recentChatShareFrac);

  let currentTokens = 0;
  let count = 0;

  // Newest messages first, going backwards
  for (let i = messages.length - 1; i >= 0; i--) {
    const text = messages[i]?.text?.trim() || "";
    if (!text) continue;
    const msgTokens = estimateTokenCount(text);
    if (currentTokens + msgTokens > chatBudgetTokens && count > 0) {
      break;
    }
    currentTokens += msgTokens;
    count++;
  }

  return Math.max(1, Math.min(count, messages.length));
}

// In-Memory cache of synced lorebook hashes to avoid re-uploading massive strings each turn
const syncedLorebookHashes = new Map<string, string>();

export function invalidateLorebookCache(sessionId?: string) {
  if (sessionId) {
    syncedLorebookHashes.delete(sessionId);
  } else {
    syncedLorebookHashes.clear();
  }
}

export async function* generateChatResponseStream(
  messages: ChatMessage[],
  settings: GeminiSettings,
  lorebook?: string,
  sessionId?: string,
  signal?: AbortSignal
) {
  // Ultra-lightweight message pruning: strip heavy variant trees, audio references, and thought metadata
  const cleanMessages = (messages || []).map(m => ({
    role: m.role,
    text: m.text || "",
  }));

  const sid = sessionId || "default";
  const trimmedLorebook = (lorebook || "").trim();
  const loreHash = trimmedLorebook ? fastLorebookHash(trimmedLorebook) : "0";
  const isLorebookSynced = trimmedLorebook !== "" && syncedLorebookHashes.get(sid) === loreHash;

  const { chatBgImage: _ignoredBg, ...cleanSettings } = (settings || {}) as any;

  // Storage fallback: if apiKey or openRouterApiKey is missing / empty / placeholder, check safeLocalStorage
  if (parseApiKeys(cleanSettings.apiKey).length === 0 || parseApiKeys(cleanSettings.openRouterApiKey).length === 0) {
    try {
      const stored = safeLocalStorage.getItem("app_settings");
      if (stored) {
        const parsed = JSON.parse(stored);
        if (parseApiKeys(cleanSettings.apiKey).length === 0 && parseApiKeys(parsed?.apiKey).length > 0) {
          cleanSettings.apiKey = parsed.apiKey;
        }
        if (parseApiKeys(cleanSettings.openRouterApiKey).length === 0 && parseApiKeys(parsed?.openRouterApiKey).length > 0) {
          cleanSettings.openRouterApiKey = parsed.openRouterApiKey;
        }
      }
    } catch (_) {}
  }

  const requestPayload: any = {
    messages: cleanMessages,
    settings: cleanSettings,
    sessionId: sid,
    lorebookHash: loreHash,
  };

  // Only upload the full multi-kilobyte/megabyte lorebook string once when changed or on first turn
  if (!isLorebookSynced && trimmedLorebook !== "") {
    requestPayload.lorebook = trimmedLorebook;
  }

  let response = await fetch("/api/chat", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(requestPayload),
    signal,
  });

  // Seamless fallback: if server memory cache expired (e.g. server restarted), automatically re-sync with full lorebook
  if (response.status === 409 && !requestPayload.lorebook && trimmedLorebook !== "") {
    syncedLorebookHashes.delete(sid);
    requestPayload.lorebook = trimmedLorebook;
    response = await fetch("/api/chat", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify(requestPayload),
      signal,
    });
  }

  if (response.ok && trimmedLorebook !== "") {
    syncedLorebookHashes.set(sid, loreHash);
  }

  if (!response.ok) {
    const errorText = await response.text();
    let displayMessage = errorText;
    try {
      const parsed = JSON.parse(errorText);
      if (parsed.error) {
        displayMessage = parsed.error;
      }
    } catch (e) {
      if (errorText.includes("<!doctype html") || errorText.includes("<html") || errorText.includes("Starting Server") || response.status === 502 || response.status === 504) {
        displayMessage = "Koneksi gateway server mengalami jeda (Gateway Timeout). Mohon coba kirim ulang pesan Anda.";
      }
    }
    throw new Error(displayMessage || `Request failed with status ${response.status}`);
  }

  const reader = response.body?.getReader();
  if (!reader) {
    throw new Error("Gagal membaca respon stream dari server.");
  }

  const decoder = new TextDecoder("utf-8");
  let streamFinished = false;
  try {
    let buffer = "";
    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        streamFinished = true;
        break;
      }
      const chunk = decoder.decode(value, { stream: true });
      if (chunk) {
        buffer += chunk;
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";
        for (const line of lines) {
          if (line.trim()) {
            try {
              const parsed = JSON.parse(line);
              // Transparent keep-alive heartbeat from server, skip without rendering
              if (parsed.type === "heartbeat") {
                continue;
              }
              yield parsed;
            } catch (e) {
              if (line.includes("Incomplete JSON segment at the end")) {
                console.warn("[CLIENT STREAM] Ignored trailing delimiter notice:", line);
                continue;
              }
              if (line.includes("<!doctype html") || line.includes("<html") || line.includes("Starting Server")) {
                console.warn("[CLIENT STREAM] Ignored gateway warmup HTML in stream line:", line.slice(0, 80));
                continue;
              }
              // fallback if it receives raw text instead of JSON
              yield { type: "text", text: line };
            }
          }
        }
      }
    }
    if (buffer.trim()) {
      try {
        const parsed = JSON.parse(buffer);
        if (parsed.type !== "heartbeat") {
          yield parsed;
        }
      } catch (e) {
        if (!buffer.includes("Incomplete JSON segment at the end") && !buffer.includes("<!doctype html") && !buffer.includes("<html")) {
          yield { type: "text", text: buffer };
        }
      }
    }
  } finally {
    // When a user switches sessions, stop consuming the old response instead of
    // leaving its network stream alive in the background.
    if (!streamFinished || signal?.aborted) {
      try { await reader.cancel(); } catch (_) {}
    }
    reader.releaseLock();
  }
}

export async function generateTTS(text: string, settings: GeminiSettings): Promise<string | undefined> {
  const effectiveSettings = { ...(settings || {}) } as GeminiSettings;
  if (parseApiKeys(effectiveSettings.apiKey).length === 0) {
    try {
      const stored = safeLocalStorage.getItem("app_settings");
      if (stored) {
        const parsed = JSON.parse(stored);
        if (parseApiKeys(parsed?.apiKey).length > 0) {
          effectiveSettings.apiKey = parsed.apiKey;
        }
      }
    } catch (_) {}
  }

  const response = await fetch("/api/tts", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ text, settings: effectiveSettings }),
  });

  const contentType = response.headers.get("Content-Type") || "";
  const isJson = contentType.includes("application/json");

  if (!response.ok) {
    let errorMessage = `Permintaan TTS gagal dengan status ${response.status}`;
    if (isJson) {
      const errorData = await response.json().catch(() => ({}));
      errorMessage = errorData.error || errorMessage;
    } else {
      const textError = await response.text().catch(() => "");
      if (textError && textError.trim().length > 0 && textError.trim().length < 200) {
        errorMessage = textError.trim();
      } else {
        errorMessage = `Koneksi atau server Error (Status ${response.status}). Silakan coba kembali.`;
      }
    }
    throw new Error(errorMessage);
  }

  if (!isJson) {
    throw new Error("Server tidak mengembalikan respon JSON yang valid. Silakan periksa apakah server backend berjalan dengan benar.");
  }

  let data: any;
  try {
    data = await response.json();
  } catch (jsonErr) {
    throw new Error("Gagal membaca data JSON dari server. Respon server tidak valid.");
  }

  if (!data || !data.base64) {
    throw new Error("Server tidak mengembalikan data suara (Base64) yang valid.");
  }

  return data.base64;
}

export async function playPCMBase64(
  base64Data: string,
  volume: number = 1.0,
  ttsPitch: "child" | "kid" | "teen" | "adult" | "mature" = "adult",
  studioPolish: boolean = true,
  sampleRate: number = 24000
): Promise<PlayingAudio> {
  const cleanBase64 = base64Data.replace(/^data:audio\/\w+;base64,/, "").trim().replace(/\s+/g, "");
  const binaryString = atob(cleanBase64);
  const len = binaryString.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) {
    bytes[i] = binaryString.charCodeAt(i);
  }

  const audioCtx = new (window.AudioContext || (window as any).webkitAudioContext)();
  let audioBuffer: AudioBuffer;

  // Detect RIFF/WAVE header (e.g. returned by Gemini 3.8 TTS unary calls)
  const isWav =
    len >= 44 &&
    bytes[0] === 0x52 &&
    bytes[1] === 0x49 &&
    bytes[2] === 0x46 &&
    bytes[3] === 0x46;

  if (isWav) {
    try {
      audioBuffer = await audioCtx.decodeAudioData(bytes.buffer.slice(0));
    } catch {
      const pcmSlice = bytes.subarray(44);
      const evenLen = pcmSlice.byteLength - (pcmSlice.byteLength % 2);
      const buffer = new Int16Array(pcmSlice.buffer, pcmSlice.byteOffset, evenLen / 2);
      audioBuffer = audioCtx.createBuffer(1, buffer.length, sampleRate);
      const channelData = audioBuffer.getChannelData(0);
      for (let i = 0; i < buffer.length; i++) {
        channelData[i] = buffer[i] / 32768.0;
      }
    }
  } else {
    const evenLen = bytes.byteLength - (bytes.byteLength % 2);
    const buffer = new Int16Array(bytes.buffer, bytes.byteOffset, evenLen / 2);
    audioBuffer = audioCtx.createBuffer(1, buffer.length, sampleRate);
    const channelData = audioBuffer.getChannelData(0);
    for (let i = 0; i < buffer.length; i++) {
      channelData[i] = buffer[i] / 32768.0;
    }
  }

  const source = audioCtx.createBufferSource();
  source.buffer = audioBuffer;

  // Pitch shift mapping through playbackRate
  let rate = 1.0;
  if (ttsPitch === "child") rate = 1.4;
  else if (ttsPitch === "kid") rate = 1.25;
  else if (ttsPitch === "teen") rate = 1.1;
  else if (ttsPitch === "adult") rate = 1.0;
  else if (ttsPitch === "mature") rate = 0.85;

  source.playbackRate.value = rate;

  const gainNode = audioCtx.createGain();
  gainNode.gain.setValueAtTime(volume, audioCtx.currentTime);

  let lastNode: AudioNode = source;

  if (studioPolish) {
    // 1. Equalizer Section (Studio Vocal Master)
    // Warm low-end shelf to add that rich, deep chest resonance of expensive microphones
    const lowShelf = audioCtx.createBiquadFilter();
    lowShelf.type = "lowshelf";
    lowShelf.frequency.value = 130; // Hz
    lowShelf.gain.value = 6.5; // dB boost for deep rich voice
    
    // Low-mids control to keep the voice clean and reduce boxy room resonances
    const lowMidCut = audioCtx.createBiquadFilter();
    lowMidCut.type = "peaking";
    lowMidCut.frequency.value = 450; // Hz
    lowMidCut.Q.value = 1.1;
    lowMidCut.gain.value = -2.0;

    // Intimate presence peak to make high-register elements crisp and articulate
    const presencePeak = audioCtx.createBiquadFilter();
    presencePeak.type = "peaking";
    presencePeak.frequency.value = 3200; // Hz
    presencePeak.Q.value = 1.3;
    presencePeak.gain.value = 3.5;

    // High shelf for that expensive "Air" silky frequencies
    const highShelf = audioCtx.createBiquadFilter();
    highShelf.type = "highshelf";
    highShelf.frequency.value = 10500; // Hz
    highShelf.gain.value = 5.0;

    // 2. Dynamic Range Compression (Glues the vocals together and brings up low quieter details)
    const compressor = audioCtx.createDynamicsCompressor();
    compressor.threshold.setValueAtTime(-18, audioCtx.currentTime);
    compressor.knee.setValueAtTime(10, audioCtx.currentTime);
    compressor.ratio.setValueAtTime(3.5, audioCtx.currentTime);
    compressor.attack.setValueAtTime(0.015, audioCtx.currentTime);
    compressor.release.setValueAtTime(0.12, audioCtx.currentTime);

    // Connect sequential nodes
    lastNode.connect(lowShelf);
    lowShelf.connect(lowMidCut);
    lowMidCut.connect(presencePeak);
    presencePeak.connect(highShelf);
    highShelf.connect(compressor);
    
    lastNode = compressor;

    // Connect compiler directly to the gainNode for pure, focused direct signal (no room phase issues)
    lastNode.connect(gainNode);
  } else {
    // Standard dry mono output
    lastNode.connect(gainNode);
  }

  gainNode.connect(audioCtx.destination);
  source.start();

  return { source, gainNode, audioCtx };
}

export async function notifyIncrementalSummary(
  sessionId: string,
  newSummaryEntry: string,
  fullUpdatedLorebook?: string,
  metadata?: {
    sourceBubbleId?: string;
    summaryText?: string;
    timestamp?: string;
    characterName?: string;
    settings?: GeminiSettings;
  }
): Promise<{ success: boolean; totalBatches: number; vectorGenerated?: boolean; vectorDimension?: number; modelUsed?: string }> {
  try {
    if (fullUpdatedLorebook && fullUpdatedLorebook.trim()) {
      syncedLorebookHashes.set(sessionId, fastLorebookHash(fullUpdatedLorebook.trim()));
    }
    const effectiveSettings = metadata?.settings ? { ...metadata.settings } : undefined;
    if (effectiveSettings && parseApiKeys(effectiveSettings.apiKey).length === 0) {
      try {
        const stored = safeLocalStorage.getItem("app_settings");
        if (stored) {
          const parsed = JSON.parse(stored);
          if (parseApiKeys(parsed?.apiKey).length > 0) {
            effectiveSettings.apiKey = parsed.apiKey;
          }
        }
      } catch (_) {}
    }

    const res = await fetch("/api/lorebook/incremental-summary", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        sessionId,
        newSummaryEntry,
        fullUpdatedLorebook,
        sourceBubbleId: metadata?.sourceBubbleId,
        summaryText: metadata?.summaryText,
        timestamp: metadata?.timestamp,
        characterName: metadata?.characterName,
        settings: effectiveSettings
      }),
    });
    if (!res.ok) return { success: false, totalBatches: 0, vectorGenerated: false };
    return await res.json();
  } catch (err) {
    console.warn("Failed to notify incremental summary to server cache:", err);
    return { success: false, totalBatches: 0, vectorGenerated: false };
  }
}

export async function removeSummaryChunkApi(
  sessionId: string,
  sourceBubbleId: string
): Promise<{ success: boolean; removed?: boolean }> {
  try {
    const res = await fetch("/api/lorebook/summary-chunk", {
      method: "DELETE",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sessionId, sourceBubbleId }),
    });
    if (!res.ok) return { success: false, removed: false };
    return await res.json();
  } catch (err) {
    console.warn("Failed to remove summary chunk from server cache:", err);
    return { success: false, removed: false };
  }
}

export interface SceneBackgroundResult {
  success: boolean;
  sceneChanged: boolean;
  sceneLabel?: string;
  sceneKey?: string;
  imageUrl?: string;
  proxyImageUrl?: string;
  sourceUrl?: string;
  sourceTitle?: string;
  note?: string;
  error?: string;
}

export async function detectAndFetchSceneBackground(params: {
  latestResponse: string;
  previousUserMessage?: string;
  previousScene?: string;
  settings?: GeminiSettings;
  forceRefresh?: boolean;
}): Promise<SceneBackgroundResult> {
  try {
    let rawApiKey = mergeApiKeyStrings(
      params.settings?.apiKey,
      params.settings?.geminiEmbeddingApiKey
    );
    if (parseApiKeys(rawApiKey).length === 0) {
      try {
        const stored = safeLocalStorage.getItem("app_settings");
        if (stored) {
          const parsed = JSON.parse(stored);
          rawApiKey = mergeApiKeyStrings(parsed?.apiKey, parsed?.geminiEmbeddingApiKey);
        }
      } catch (_) {}
    }

    const res = await fetch("/api/scene/update", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        latestResponse: params.latestResponse,
        previousUserMessage: params.previousUserMessage || "",
        previousScene: params.previousScene || "",
        apiKey: rawApiKey,
        forceRefresh: Boolean(params.forceRefresh),
      }),
    });

    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      return {
        success: false,
        sceneChanged: false,
        error: errData.error || `Request failed (${res.status})`,
      };
    }
    return await res.json();
  } catch (err: any) {
    return {
      success: false,
      sceneChanged: false,
      error: err?.message || String(err),
    };
  }
}
