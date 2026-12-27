import localforage from "localforage";

// Create a separate localforage instance for audio cache with multi-driver fallback
const audioCacheStore = localforage.createInstance({
  driver: [localforage.INDEXEDDB, localforage.WEBSQL, localforage.LOCALSTORAGE],
  name: "TavernGemini",
  storeName: "audio_cache"
});

// Memory cache as a fast dual-layer cache
const memoryAudioCache = new Map<string, string>();

/**
 * Get cached audio base64 data for a message ID or cache key.
 * Checks memory cache, IndexedDB, and scans for composite keys with message ID prefix.
 */
export async function getCachedAudio(messageIdOrKey: string): Promise<string | null> {
  if (!messageIdOrKey) return null;
  
  // 1. Exact match in memory cache
  if (memoryAudioCache.has(messageIdOrKey)) {
    return memoryAudioCache.get(messageIdOrKey) || null;
  }
  
  // 2. Prefix match in memory cache (e.g. if key was stored as `${messageId}__...`)
  for (const [k, v] of memoryAudioCache.entries()) {
    if (k.startsWith(`${messageIdOrKey}__`) || k.startsWith(`${messageIdOrKey}_`)) {
      return v || null;
    }
  }

  // 3. Exact match in IndexedDB
  try {
    const cachedData = await audioCacheStore.getItem<string>(messageIdOrKey);
    if (cachedData) {
      memoryAudioCache.set(messageIdOrKey, cachedData);
      return cachedData;
    }

    // 4. Prefix match in IndexedDB
    const keys = await audioCacheStore.keys();
    for (const k of keys) {
      if (k.startsWith(`${messageIdOrKey}__`) || k.startsWith(`${messageIdOrKey}_`)) {
        const val = await audioCacheStore.getItem<string>(k);
        if (val) {
          memoryAudioCache.set(messageIdOrKey, val);
          memoryAudioCache.set(k, val);
          return val;
        }
      }
    }
  } catch (error) {
    console.warn("Failed to retrieve audio from IndexedDB cache", error);
  }
  
  return null;
}

/**
 * Cache audio base64 data for a message ID or specific key.
 * Saves to both memory and IndexedDB.
 */
export async function cacheAudio(key: string, base64Data: string): Promise<void> {
  if (!key || !base64Data) return;
  
  // Save to memory cache
  memoryAudioCache.set(key, base64Data);
  
  try {
    await audioCacheStore.setItem(key, base64Data);
  } catch (error) {
    console.warn("Failed to save audio to IndexedDB cache", error);
  }
}

/**
 * Clear cached audio for a specific message ID (including all composite variant keys).
 */
export async function clearCachedAudio(messageId: string): Promise<void> {
  if (!messageId) return;
  memoryAudioCache.delete(messageId);
  for (const k of Array.from(memoryAudioCache.keys())) {
    if (k.startsWith(`${messageId}__`) || k.startsWith(`${messageId}_`)) {
      memoryAudioCache.delete(k);
    }
  }
  try {
    await audioCacheStore.removeItem(messageId);
    const keys = await audioCacheStore.keys();
    for (const k of keys) {
      if (k.startsWith(`${messageId}__`) || k.startsWith(`${messageId}_`)) {
        await audioCacheStore.removeItem(k);
      }
    }
  } catch (error) {
    console.warn("Failed to clear audio from IndexedDB cache", error);
  }
}

/**
 * Clear the entire audio cache.
 */
export async function clearAllAudioCache(): Promise<void> {
  memoryAudioCache.clear();
  try {
    await audioCacheStore.clear();
  } catch (error) {
    console.warn("Failed to clear all audio cache", error);
  }
}

/**
 * Export all cached audio entries as a Record<string, string>.
 * To save bandwidth, we only include valid base64 audio contents.
 */
export async function exportAllAudioCache(): Promise<Record<string, string>> {
  const result: Record<string, string> = {};
  try {
    const keys = await audioCacheStore.keys();
    for (const key of keys) {
      const val = await audioCacheStore.getItem<string>(key);
      if (val && typeof val === "string" && val.length > 50) {
        result[key] = val;
      }
    }
  } catch (err) {
    console.error("Failed to export audio cache for cloud sync", err);
  }
  return result;
}

/**
 * Export only the cached audio entries that belong to a specific list of message IDs.
 * Matches both exact message IDs and composite keys starting with `${id}__`.
 */
export async function exportAudioCacheForSession(messageIds: string[], maxTotalChars: number = 6000000): Promise<Record<string, string>> {
  const result: Record<string, string> = {};
  if (!messageIds || messageIds.length === 0) return result;
  
  try {
    const idSet = new Set(messageIds);
    const allKeys = await audioCacheStore.keys();
    let currentTotalChars = 0;

    for (const key of allKeys) {
      if (currentTotalChars >= maxTotalChars) {
        console.warn(`[AUDIO CACHE EXPORT] Reached safe memory limit (${(maxTotalChars / 1000000).toFixed(1)}MB). Bounding export to prevent OOM.`);
        break;
      }
      
      // O(1) fast lookup: check direct match or prefix split
      let matched = idSet.has(key);
      if (!matched) {
        const separatorIdx = key.indexOf("__");
        if (separatorIdx > 0) {
          matched = idSet.has(key.substring(0, separatorIdx));
        } else {
          const underscoreIdx = key.indexOf("_");
          if (underscoreIdx > 0) {
            matched = idSet.has(key.substring(0, underscoreIdx));
          }
        }
      }

      if (matched) {
        const val = await audioCacheStore.getItem<string>(key);
        if (val && typeof val === "string" && val.length > 50) {
          result[key] = val;
          currentTotalChars += val.length;
        }
      }
    }
  } catch (err) {
    console.warn("Scoped audio cache export note:", err);
  }
  return result;
}

/**
 * Import a Record<string, string> of audio cache entries.
 */
export async function importAudioCache(cache: Record<string, string>): Promise<void> {
  if (!cache) return;
  try {
    for (const [key, val] of Object.entries(cache)) {
      if (key && val && typeof val === "string") {
        memoryAudioCache.set(key, val);
        try {
          await audioCacheStore.setItem(key, val);
        } catch (e) {
          console.warn(`Failed to save cache for ${key} to IndexedDB`, e);
        }
      }
    }
  } catch (err) {
    console.error("Failed to import audio cache from cloud sync", err);
  }
}

/**
 * Convert raw PCM to WAV format with a 44-byte WAV header.
 */
export function pcmToWav(pcmData: ArrayBuffer, sampleRate: number = 24000): Blob {
  const buffer = new ArrayBuffer(44 + pcmData.byteLength);
  const view = new DataView(buffer);

  /* RIFF identifier */
  writeString(view, 0, 'RIFF');
  /* file length */
  view.setUint32(4, 36 + pcmData.byteLength, true);
  /* RIFF type */
  writeString(view, 8, 'WAVE');
  /* format chunk identifier */
  writeString(view, 12, 'fmt ');
  /* format chunk length */
  view.setUint32(16, 16, true);
  /* sample format (raw PCM) */
  view.setUint16(20, 1, true);
  /* channel count (mono) */
  view.setUint16(22, 1, true);
  /* sample rate */
  view.setUint32(24, sampleRate, true);
  /* byte rate = (sampleRate * blockAlign) */
  view.setUint32(28, sampleRate * 2, true);
  /* block align (channel count * bytes per sample) */
  view.setUint16(32, 2, true);
  /* bits per sample */
  view.setUint16(34, 16, true);
  /* data chunk identifier */
  writeString(view, 36, 'data');
  /* data chunk length */
  view.setUint32(40, pcmData.byteLength, true);

  // Copy raw PCM data
  const pcmView = new Uint8Array(pcmData);
  const wavView = new Uint8Array(buffer, 44);
  wavView.set(pcmView);

  return new Blob([buffer], { type: 'audio/wav' });
}

function writeString(view: DataView, offset: number, string: string) {
  for (let i = 0; i < string.length; i++) {
    view.setUint8(offset + i, string.charCodeAt(i));
  }
}

/**
 * Decode Base64 audio PCM content and compile into a downloadable standard WAV blob.
 */
export function base64ToWavBlob(base64Data: string, sampleRate: number = 24000): Blob {
  const cleanBase64 = base64Data.replace(/^data:audio\/\w+;base64,/, "").trim().replace(/\s+/g, "");
  const binaryString = atob(cleanBase64);
  const len = binaryString.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) {
    bytes[i] = binaryString.charCodeAt(i);
  }
  const isWav =
    len >= 44 &&
    bytes[0] === 0x52 &&
    bytes[1] === 0x49 &&
    bytes[2] === 0x46 &&
    bytes[3] === 0x46;
  if (isWav) {
    return new Blob([bytes], { type: 'audio/wav' });
  }
  return pcmToWav(bytes.buffer, sampleRate);
}
