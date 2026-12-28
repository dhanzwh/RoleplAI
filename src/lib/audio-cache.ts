import localforage from "localforage";

// Create a separate localforage instance for audio cache with multi-driver fallback
const audioCacheStore = localforage.createInstance({
  driver: [localforage.INDEXEDDB, localforage.WEBSQL, localforage.LOCALSTORAGE],
  name: "TavernGemini",
  storeName: "audio_cache"
});

// Bounded in-memory LRU-like cache. IndexedDB remains the durable store;
// retaining every base64 TTS payload in JS memory can exhaust mobile browser RAM.
const memoryAudioCache = new Map<string, string>();
const MAX_MEMORY_AUDIO_CHARS = 12_000_000;
const MAX_MEMORY_AUDIO_ENTRIES = 24;
let memoryAudioCacheChars = 0;
// Prefix indexes avoid rescanning every cached audio entry for message variants.
type AudioPrefixIndex = Map<string, Set<string>>;
const memoryAudioPrefixIndex: AudioPrefixIndex = new Map();
let persistedAudioPrefixIndex: AudioPrefixIndex | null = null;
let persistedAudioKeys: Set<string> | null = null;
let persistedAudioPrefixIndexPromise: Promise<AudioPrefixIndex> | null = null;

function addAudioKeyToIndex(index: AudioPrefixIndex, key: string): void {
  for (let separator = key.indexOf("_"); separator > 0; separator = key.indexOf("_", separator + 1)) {
    const prefix = key.slice(0, separator);
    let keys = index.get(prefix);
    if (!keys) index.set(prefix, keys = new Set());
    keys.add(key);
  }
}

function removeAudioKeyFromIndex(index: AudioPrefixIndex, key: string): void {
  for (let separator = key.indexOf("_"); separator > 0; separator = key.indexOf("_", separator + 1)) {
    const prefix = key.slice(0, separator);
    const keys = index.get(prefix);
    if (!keys) continue;
    keys.delete(key);
    if (keys.size === 0) index.delete(prefix);
  }
}

function getRememberedAudio(key: string): string | undefined {
  const value = memoryAudioCache.get(key);
  if (value !== undefined) {
    // Refresh recency so frequently played clips are not evicted as if idle.
    memoryAudioCache.delete(key);
    memoryAudioCache.set(key, value);
  }
  return value;
}

function rememberAudio(key: string, value: string): void {
  const previous = memoryAudioCache.get(key);
  if (previous) memoryAudioCacheChars -= previous.length;
  memoryAudioCache.delete(key);

  // Do not retain an individual recording that is larger than the whole memory budget.
  if (value.length > MAX_MEMORY_AUDIO_CHARS) {
    removeAudioKeyFromIndex(memoryAudioPrefixIndex, key);
    return;
  }

  memoryAudioCache.set(key, value);
  memoryAudioCacheChars += value.length;
  addAudioKeyToIndex(memoryAudioPrefixIndex, key);

  while (
    memoryAudioCacheChars > MAX_MEMORY_AUDIO_CHARS ||
    memoryAudioCache.size > MAX_MEMORY_AUDIO_ENTRIES
  ) {
    const oldestKey = memoryAudioCache.keys().next().value;
    if (!oldestKey) break;
    const oldestValue = memoryAudioCache.get(oldestKey);
    if (oldestValue) memoryAudioCacheChars -= oldestValue.length;
    memoryAudioCache.delete(oldestKey);
    removeAudioKeyFromIndex(memoryAudioPrefixIndex, oldestKey);
  }
}

async function getPersistedAudioPrefixIndex(): Promise<AudioPrefixIndex> {
  if (persistedAudioPrefixIndex) return persistedAudioPrefixIndex;
  if (!persistedAudioPrefixIndexPromise) {
    persistedAudioPrefixIndexPromise = audioCacheStore.keys().then(keys => {
      const index: AudioPrefixIndex = new Map();
      for (const key of keys) addAudioKeyToIndex(index, key);
      persistedAudioPrefixIndex = index;
      persistedAudioKeys = new Set(keys);
      return index;
    }).catch(error => {
      persistedAudioPrefixIndexPromise = null;
      throw error;
    });
  }
  return persistedAudioPrefixIndexPromise;
}

/**
 * Keep the lazily-built persisted index consistent with writes that race its
 * initial keys() snapshot. Only waits when an index build is already in flight.
 */
async function registerPersistedAudioKey(key: string): Promise<void> {
  if (persistedAudioPrefixIndex) {
    addAudioKeyToIndex(persistedAudioPrefixIndex, key);
    persistedAudioKeys?.add(key);
    return;
  }

  if (persistedAudioPrefixIndexPromise) {
    try {
      const index = await persistedAudioPrefixIndexPromise;
      addAudioKeyToIndex(index, key);
      persistedAudioKeys?.add(key);
    } catch {
      // A failed index build is retried by the next lookup.
    }
  }
}

/**
 * Check cache availability without loading large audio payloads from IndexedDB.
 * The key list is fetched once and reused for all message bubbles.
 */
export async function hasCachedAudio(messageId: string): Promise<boolean> {
  if (!messageId) return false;
  if (memoryAudioCache.has(messageId) || memoryAudioPrefixIndex.has(messageId)) return true;
  try {
    await getPersistedAudioPrefixIndex();
    if (persistedAudioKeys?.has(messageId)) return true;
    return !!persistedAudioPrefixIndex?.get(messageId)?.size;
  } catch (error) {
    console.warn("Failed to check audio cache status", error);
    return false;
  }
}

/**
 * Get cached audio base64 data for a message ID or cache key.
 * Checks memory cache, IndexedDB, and scans for composite keys with message ID prefix.
 */
export async function getCachedAudio(messageIdOrKey: string): Promise<string | null> {
  if (!messageIdOrKey) return null;
  
  // 1. Exact match in memory cache
  const exactMemoryAudio = getRememberedAudio(messageIdOrKey);
  if (exactMemoryAudio !== undefined) {
    return exactMemoryAudio || null;
  }
  
  // 2. Prefix match in memory cache using the derived index.
  const memoryMatches = memoryAudioPrefixIndex.get(messageIdOrKey);
  if (memoryMatches) {
    for (const key of memoryMatches) {
      const value = getRememberedAudio(key);
      if (value) return value;
    }
  }

  // 3. Exact IndexedDB match, then one lazily-built prefix index.
  try {
    const cachedData = await audioCacheStore.getItem<string>(messageIdOrKey);
    if (cachedData) {
      rememberAudio(messageIdOrKey, cachedData);
      return cachedData;
    }

    const prefixIndex = await getPersistedAudioPrefixIndex();
    const matchingKeys = prefixIndex.get(messageIdOrKey);
    if (matchingKeys) {
      for (const key of matchingKeys) {
        const value = await audioCacheStore.getItem<string>(key);
        if (value) {
          rememberAudio(messageIdOrKey, value);
          rememberAudio(key, value);
          return value;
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
  rememberAudio(key, base64Data);
  
  try {
    await audioCacheStore.setItem(key, base64Data);
    await registerPersistedAudioKey(key);
  } catch (error) {
    console.warn("Failed to save audio to IndexedDB cache", error);
  }
}

/**
 * Clear cached audio for a specific message ID (including all composite variant keys).
 */
export async function clearCachedAudio(messageId: string): Promise<void> {
  if (!messageId) return;
  const memoryMatches = [...(memoryAudioPrefixIndex.get(messageId) ?? [])];
  const exactMemoryValue = memoryAudioCache.get(messageId);
  if (exactMemoryValue) memoryAudioCacheChars -= exactMemoryValue.length;
  memoryAudioCache.delete(messageId);
  for (const key of memoryMatches) {
    const cachedValue = memoryAudioCache.get(key);
    if (cachedValue) memoryAudioCacheChars -= cachedValue.length;
    memoryAudioCache.delete(key);
    removeAudioKeyFromIndex(memoryAudioPrefixIndex, key);
  }
  removeAudioKeyFromIndex(memoryAudioPrefixIndex, messageId);
  try {
    await audioCacheStore.removeItem(messageId);
    const prefixIndex = await getPersistedAudioPrefixIndex();
    const matchingKeys = [...(prefixIndex.get(messageId) ?? [])];
    for (const key of matchingKeys) {
      await audioCacheStore.removeItem(key);
      removeAudioKeyFromIndex(prefixIndex, key);
      persistedAudioKeys?.delete(key);
    }
    removeAudioKeyFromIndex(prefixIndex, messageId);
    persistedAudioKeys?.delete(messageId);
    for (const key of memoryMatches) persistedAudioKeys?.delete(key);
  } catch (error) {
    console.warn("Failed to clear audio from IndexedDB cache", error);
  }
}

/**
 * Clear the entire audio cache.
 */
export async function clearAllAudioCache(): Promise<void> {
  memoryAudioCache.clear();
  memoryAudioCacheChars = 0;
  memoryAudioPrefixIndex.clear();
  persistedAudioPrefixIndex = new Map();
  persistedAudioKeys = new Set();
  persistedAudioPrefixIndexPromise = null;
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
        rememberAudio(key, val);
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
  // Keep the small header separate instead of allocating a second full-size
  // buffer and copying every PCM byte into it before Blob construction.
  const header = new ArrayBuffer(44);
  const view = new DataView(header);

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

  return new Blob([header, pcmData], { type: 'audio/wav' });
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
