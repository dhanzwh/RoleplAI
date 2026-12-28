/**
 * Ultra-Intelligent, Temporal-Aware & Semantic Lorebook Memory Engine
 * 
 * Specifically optimized for Deep Roleplay Continuity:
 * 1. BM25+ Probabilistic Ranking with Stopword Pruning & Inverse Document Frequency (IDF)
 * 2. Multi-Word Phrase (N-gram) & Entity Matching (Characters, Locations, Items, Relational Events)
 * 3. Temporal Chronological Reasoning:
 *    - Parses dates & timestamps ([Event 21/08 16:30:42], [21 Agustus], etc.)
 *    - Understands relative temporal queries: "kemarin" (yesterday), "tadi malam" (last night),
 *      "tadi siang/sore", "minggu lalu", "dulu", and explicit dates
 * 4. Conversational Callback Sensitivity:
 *    - Detects retrospective cues: "ingat waktu itu?", "seperti biasa", "janji", "rahasia", "kenapa dulu"
 *    - Multi-turn conversational context expansion (inspects user message + assistant prior reply)
 * 5. Roleplay Narrative Synthesis:
 *    - Enriches compiled prompts with explicit temporal deltas, recall rationale, and sensory guidance
 * 6. High-Performance In-Memory Architecture:
 *    - Zero regex on 1M text at generation time; non-blocking async indexing; strict 250k token safety.
 */

import { extractStoryTimestampFromText } from "./storyTimestamp";
import { 
  estimateTokenCount, 
  fastLorebookHash, 
  GEMINI_EMBEDDING_MAX_TOKENS_PER_REQUEST,
  GEMINI_EMBEDDING_SAFE_BATCH_TOKENS,
  clampTextToTokenLimit, 
  partitionTextsByTokenBudget 
} from "./tokenUtils";
import { safeLocalforage } from "./storage";
import { mergeApiKeyStrings, parseApiKeys as parseCleanApiKeys } from "./identityCloak";

export { 
  estimateTokenCount, 
  fastLorebookHash, 
  GEMINI_EMBEDDING_MAX_TOKENS_PER_REQUEST,
  GEMINI_EMBEDDING_SAFE_BATCH_TOKENS,
  clampTextToTokenLimit, 
  partitionTextsByTokenBudget 
};

// Global Vector Cache: maps `${modelName}:::${textHash}` -> Normalized vector embedding
export const globalVectorCache = new Map<string, { vector: number[]; modelName: string; textHash: string }>();

// Keep embedding caches small on mobile browsers. Float arrays are expensive once
// Map/object overhead and persisted structured-clone copies are included.
const MAX_GLOBAL_VECTOR_CACHE_ENTRIES = 2500;
const MAX_QUERY_VECTOR_CACHE_ENTRIES = 250;

function getCachedVector(key: string) {
  const value = globalVectorCache.get(key);
  if (value) {
    globalVectorCache.delete(key);
    globalVectorCache.set(key, value);
  }
  return value;
}

function setCachedVector(key: string, value: { vector: number[]; modelName: string; textHash: string }): void {
  globalVectorCache.delete(key);
  globalVectorCache.set(key, value);
  while (globalVectorCache.size > MAX_GLOBAL_VECTOR_CACHE_ENTRIES) {
    const oldestKey = globalVectorCache.keys().next().value;
    if (oldestKey === undefined) break;
    globalVectorCache.delete(oldestKey);
  }
}

function getCachedQueryVector(key: string): number[] | undefined {
  const value = queryVectorCache.get(key);
  if (value) {
    queryVectorCache.delete(key);
    queryVectorCache.set(key, value);
  }
  return value;
}

function setCachedQueryVector(key: string, value: number[]): void {
  queryVectorCache.delete(key);
  queryVectorCache.set(key, value);
  while (queryVectorCache.size > MAX_QUERY_VECTOR_CACHE_ENTRIES) {
    const oldestKey = queryVectorCache.keys().next().value;
    if (oldestKey === undefined) break;
    queryVectorCache.delete(oldestKey);
  }
}

// Persistent IndexedDB & LocalStorage storage management for vector embeddings
const VECTOR_CACHE_STORAGE_KEY = "tavern_lorebook_vector_cache_v2";
const QUERY_CACHE_STORAGE_KEY = "tavern_lorebook_query_cache_v2";

let isPersistentStoreLoaded = false;
let persistDebounceTimer: any = null;

export async function initPersistentVectorStore(): Promise<number> {
  if (typeof window === "undefined" || isPersistentStoreLoaded) return globalVectorCache.size;
  try {
    const [storedVectors, storedQueries] = await Promise.all([
      safeLocalforage.getItem<Record<string, { vector: number[]; modelName: string; textHash: string }>>(VECTOR_CACHE_STORAGE_KEY),
      safeLocalforage.getItem<Record<string, number[]>>(QUERY_CACHE_STORAGE_KEY)
    ]);

    let loadedCount = 0;
    if (storedVectors && typeof storedVectors === "object") {
      const vectorKeys = Object.keys(storedVectors);
      const vectorStart = Math.max(0, vectorKeys.length - MAX_GLOBAL_VECTOR_CACHE_ENTRIES);
      for (let i = vectorStart; i < vectorKeys.length; i++) {
        const k = vectorKeys[i];
        const v = storedVectors[k];
        if (v && Array.isArray(v.vector) && v.vector.length > 0) {
          setCachedVector(k, v);
          loadedCount++;
        }
      }
      console.log(`[LOREBOOK MEMORY] Loaded ${loadedCount} vector embeddings from persistent IndexedDB store.`);
    }

    if (storedQueries && typeof storedQueries === "object") {
      const queryKeys = Object.keys(storedQueries);
      const queryStart = Math.max(0, queryKeys.length - MAX_QUERY_VECTOR_CACHE_ENTRIES);
      for (let i = queryStart; i < queryKeys.length; i++) {
        const k = queryKeys[i];
        const v = storedQueries[k];
        if (Array.isArray(v) && v.length > 0) {
          setCachedQueryVector(k, v);
        }
      }
    }

    isPersistentStoreLoaded = true;
    return loadedCount;
  } catch (err) {
    console.warn("[LOREBOOK MEMORY] Notice loading persistent vector store:", err);
    return globalVectorCache.size;
  }
}

export function schedulePersistVectorCache(): void {
  if (typeof window === "undefined") return;
  if (persistDebounceTimer) return;
  persistDebounceTimer = setTimeout(async () => {
    persistDebounceTimer = null;
    try {
      const vectorObj: Record<string, { vector: number[]; modelName: string; textHash: string }> = {};
      let count = 0;
      for (const [k, v] of globalVectorCache.entries()) {
        vectorObj[k] = v;
        count++;
        if (count >= 20000) break;
      }
      await safeLocalforage.setItem(VECTOR_CACHE_STORAGE_KEY, vectorObj);

      const queryObj: Record<string, number[]> = {};
      let qCount = 0;
      for (const [k, v] of queryVectorCache.entries()) {
        queryObj[k] = v;
        qCount++;
        if (qCount >= 1000) break;
      }
      await safeLocalforage.setItem(QUERY_CACHE_STORAGE_KEY, queryObj);
    } catch (err) {
      console.warn("[LOREBOOK MEMORY] Notice persisting vector cache:", err);
    }
  }, 1200);
}

export async function clearPersistentVectorStore(): Promise<void> {
  globalVectorCache.clear();
  queryVectorCache.clear();
  if (typeof window !== "undefined") {
    try {
      await Promise.all([
        safeLocalforage.removeItem(VECTOR_CACHE_STORAGE_KEY),
        safeLocalforage.removeItem(QUERY_CACHE_STORAGE_KEY)
      ]);
      console.log("[LOREBOOK MEMORY] Persistent vector cache cleared successfully.");
    } catch (err) {
      console.warn("[LOREBOOK MEMORY] Notice clearing persistent vector store:", err);
    }
  }
}

// Automatically initialize persistent store on browser load
if (typeof window !== "undefined") {
  setTimeout(() => {
    initPersistentVectorStore().catch(() => {});
  }, 100);
}

/**
 * Universal Cloud & Remote Vector Embedding helper.
 * - Reads model name and endpoint dynamically from settings / custom column.
 * - No hardcoded model name.
 * - Normalizes all vectors to unit L2 norm so cosine similarity works as a simple dot product.
 */
const loggedModelWarnings = new Set<string>();

function getLocalApiBase(): string {
  if (typeof window !== "undefined") return "";
  const port = (typeof process !== "undefined" && process.env?.PORT) || "3000";
  return `http://127.0.0.1:${port}`;
}

function getStoredHfToken(): string {
  try {
    if (typeof window !== "undefined" && window.localStorage) {
      const saved = localStorage.getItem("app_settings");
      if (saved) {
        const parsed = JSON.parse(saved);
        return (parsed.huggingfaceApiKey || parsed.embeddingApiKey || "").trim();
      }
    }
  } catch {}
  if (typeof process !== "undefined" && process.env) {
    return (process.env.HF_TOKEN || process.env.HUGGINGFACE_API_KEY || process.env.EMBEDDING_API_KEY || "").trim();
  }
  return "";
}

export function parseApiKeys(rawKeyString: string | undefined): string[] {
  return parseCleanApiKeys(rawKeyString);
}

// In-memory query vector cache (LRU bounded to 500 entries)
export const queryVectorCache = new Map<string, number[]>();

function getStoredGeminiApiKey(): string {
  try {
    if (typeof window !== "undefined" && window.localStorage) {
      const saved = localStorage.getItem("app_settings");
      if (saved) {
        const parsed = JSON.parse(saved);
        const merged = mergeApiKeyStrings(parsed.apiKey, parsed.geminiEmbeddingApiKey);
        if (merged) {
          return merged;
        }
      }
    }
  } catch {}
  if (typeof process !== "undefined" && process.env) {
    return mergeApiKeyStrings(process.env.GEMINI_API_KEY || "");
  }
  return "";
}

// Key-pool-fingerprint-aware client cooldown tracker so adding/changing keys never stays blocked by old cooldowns
const geminiCooldownByFingerprint = new Map<string, number>();

function getKeyPoolFingerprint(rawKeyString?: string): string {
  const keys = parseCleanApiKeys(rawKeyString || getStoredGeminiApiKey());
  if (keys.length === 0) return "none";
  return [...keys].sort().join("|");
}

export function clearGeminiEmbeddingCooldown(rawKeyString?: string) {
  if (rawKeyString) {
    geminiCooldownByFingerprint.delete(getKeyPoolFingerprint(rawKeyString));
  } else {
    geminiCooldownByFingerprint.clear();
  }
}

export function isGeminiGlobalCooling(rawKeyString?: string): boolean {
  const fp = getKeyPoolFingerprint(rawKeyString);
  const until = geminiCooldownByFingerprint.get(fp) || 0;
  if (until <= 0) return false;
  if (Date.now() >= until) {
    geminiCooldownByFingerprint.delete(fp);
    return false;
  }
  return true;
}

function setGeminiCooldownForPool(rawKeyString: string | undefined, retrySec: number) {
  const fp = getKeyPoolFingerprint(rawKeyString);
  const boundedSec = Math.max(10, Math.min(90, Number(retrySec) || 45));
  geminiCooldownByFingerprint.set(fp, Date.now() + boundedSec * 1000);
}

export function l2NormalizeVector(vec: number[]): number[] {
  if (!vec || vec.length === 0) return vec;
  let sum = 0;
  for (let i = 0; i < vec.length; i++) sum += vec[i] * vec[i];
  const norm = Math.sqrt(sum);
  if (norm > 0) {
    // Avoid a per-element callback while preserving the non-mutating contract.
    const normalized = new Array<number>(vec.length);
    for (let i = 0; i < vec.length; i++) {
      normalized[i] = vec[i] / norm;
    }
    return normalized;
  }
  return vec;
}

export async function computeEmbedding(
  text: string,
  modelName: string = "gemini-embedding-2",
  endpointUrl?: string,
  apiKey?: string,
  provider?: "gemini" | "huggingface"
): Promise<number[] | null> {
  const cleanText = (text || "").replace(/\s+/g, " ").trim();
  if (!cleanText) return null;

  const targetModel = (modelName || "gemini-embedding-2").trim();
  const isGemini = provider === "gemini" || (!provider && (!targetModel.includes("/") || targetModel.toLowerCase().startsWith("gemini")));

  // Step 1: Check in-memory global vector cache (0ms instant return, 0 network requests)
  const cacheKey = `${targetModel}:::${fastLorebookHash(cleanText)}`;
  const cached = getCachedVector(cacheKey);
  if (cached && cached.vector && cached.vector.length > 0) {
    return cached.vector;
  }

  const base = getLocalApiBase();

  // Route 1: Google AI Studio gemini-embedding-2 (with multi-key Fisher-Yates shuffling per request)
  if (isGemini) {
    const geminiKey = mergeApiKeyStrings(apiKey, getStoredGeminiApiKey());
    if (isGeminiGlobalCooling(geminiKey)) {
      return null;
    }
    try {
      const res = await fetch(`${base}/api/embeddings/gemini`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text: cleanText,
          model: targetModel,
          apiKey: geminiKey
        }),
        signal: AbortSignal.timeout(30000),
      });

      if (res.ok) {
        const data = await res.json();
        if (data && (data.vector || data.vectors?.[0])) {
          const vec = l2NormalizeVector(data.vector || data.vectors[0]);
          setCachedVector(cacheKey, {
            vector: vec,
            modelName: targetModel,
            textHash: fastLorebookHash(cleanText)
          });
          schedulePersistVectorCache();
          return vec;
        }
      } else {
        const errData = await res.json().catch(() => ({}));
        if (res.status === 429) {
          setGeminiCooldownForPool(geminiKey, errData?.retryAfterSec || 45);
        }
        if (!loggedModelWarnings.has(targetModel)) {
          loggedModelWarnings.add(targetModel);
          console.log(`[GEMINI EMBEDDING] Google AI Studio notice for '${targetModel}':`, errData?.error || res.statusText);
        }
      }
    } catch (err: any) {
      if (!loggedModelWarnings.has(targetModel)) {
        loggedModelWarnings.add(targetModel);
        console.log(`[GEMINI EMBEDDING] Google AI Studio connection notice:`, err?.message || err);
      }
    }
    return null;
  }

  // Route 2: Hugging Face Cloud Inference (with HF Token & router endpoint)
  const token = (apiKey || getStoredHfToken()).trim();
  try {
    const res = await fetch(`${base}/api/embeddings/hf`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text: cleanText,
        model: targetModel,
        apiKey: token,
        endpoint: endpointUrl
      }),
      signal: AbortSignal.timeout(30000),
    });

    if (res.ok) {
      const data = await res.json();
      if (data && (data.vector || data.vectors?.[0])) {
        return l2NormalizeVector(data.vector || data.vectors[0]);
      }
    }
  } catch (err: any) {
    // Fall through to direct HF fetch
  }

  // Fallback: Direct Hugging Face Inference API call
  try {
    let resolvedUrl = "";
    if (endpointUrl && endpointUrl.trim() && !endpointUrl.includes("/api/embeddings")) {
      resolvedUrl = endpointUrl.replace(/{model}/g, targetModel).trim();
    } else {
      resolvedUrl = `https://router.huggingface.co/hf-inference/models/${targetModel}`;
    }

    const headers: Record<string, string> = { "Content-Type": "application/json" };
    if (token) {
      headers["Authorization"] = `Bearer ${token}`;
    }

    const res = await fetch(resolvedUrl, {
      method: "POST",
      headers,
      body: JSON.stringify({ inputs: cleanText }),
      signal: AbortSignal.timeout(30000)
    });

    if (res.ok) {
      const data = await res.json();
      if (Array.isArray(data) && typeof data[0] === "number") {
        return l2NormalizeVector(data);
      }
      if (Array.isArray(data) && Array.isArray(data[0]) && typeof data[0][0] === "number") {
        return l2NormalizeVector(data[0]);
      }
    }
  } catch (err: any) {
    if (!loggedModelWarnings.has(targetModel)) {
      loggedModelWarnings.add(targetModel);
      console.warn(`[EMBEDDING] HF Cloud inference error for '${targetModel}':`, err?.message || err);
    }
  }

  return null;
}

export async function computeBatchEmbeddings(
  texts: string[],
  modelName: string = "gemini-embedding-2",
  endpointUrl?: string,
  apiKey?: string,
  provider?: "gemini" | "huggingface"
): Promise<(number[] | null)[]> {
  if (!texts || texts.length === 0) return [];
  const targetModel = (modelName || "gemini-embedding-2").trim();
  const isGemini = provider === "gemini" || (!provider && (!targetModel.includes("/") || targetModel.toLowerCase().startsWith("gemini")));

  const results: (number[] | null)[] = new Array(texts.length).fill(null);
  const missingIndices: number[] = [];
  const missingTexts: string[] = [];

  for (let i = 0; i < texts.length; i++) {
    const cleanT = (texts[i] || "").replace(/\s+/g, " ").trim();
    const cacheKey = `${targetModel}:::${fastLorebookHash(cleanT)}`;
    const cached = getCachedVector(cacheKey);
    if (cached && cached.vector && cached.vector.length > 0) {
      results[i] = cached.vector;
    } else {
      missingIndices.push(i);
      missingTexts.push(cleanT);
    }
  }

  if (missingTexts.length === 0) {
    return results;
  }

  const base = getLocalApiBase();

  // Route 1: Google AI Studio gemini-embedding-2
  if (isGemini) {
    const geminiKey = mergeApiKeyStrings(apiKey, getStoredGeminiApiKey());
    if (isGeminiGlobalCooling(geminiKey)) {
      const coolErr: any = new Error("Gemini embedding 30k TPM cooldown active. Skipping duplicate burst.");
      coolErr.status = 429;
      throw coolErr;
    }
    try {
      const res = await fetch(`${base}/api/embeddings/gemini`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          texts: missingTexts,
          model: targetModel,
          apiKey: geminiKey
        }),
        signal: AbortSignal.timeout(60000),
      });

      if (res.ok) {
        const data = await res.json();
        if (data && Array.isArray(data.vectors)) {
          for (let m = 0; m < missingTexts.length; m++) {
            const rawVec = data.vectors[m];
            if (rawVec && rawVec.length > 0) {
              const normVec = l2NormalizeVector(rawVec);
              results[missingIndices[m]] = normVec;
              const cacheKey = `${targetModel}:::${fastLorebookHash(missingTexts[m])}`;
              setCachedVector(cacheKey, {
                vector: normVec,
                modelName: targetModel,
                textHash: fastLorebookHash(missingTexts[m])
              });
            }
          }
          schedulePersistVectorCache();
          return results;
        }
      } else {
        const errData = await res.json().catch(() => ({}));
        if (res.status === 429) {
          const retrySec = errData?.retryAfterSec || 45;
          setGeminiCooldownForPool(geminiKey, retrySec);
          const rateErr: any = new Error(errData?.error || "Batas 30.000 TPM Gemini Embedding tercapai.");
          rateErr.status = 429;
          rateErr.retryAfterSec = retrySec;
          throw rateErr;
        }
      }
    } catch (err: any) {
      if (err?.status === 429) throw err;
      console.log("[GEMINI EMBEDDING] Batch notice:", err?.message || err);
    }

    return results;
  }

  // Route 2: Hugging Face Cloud Inference
  const token = (apiKey || getStoredHfToken()).trim();
  try {
    const res = await fetch(`${base}/api/embeddings/hf`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        texts,
        model: targetModel,
        apiKey: token,
        endpoint: endpointUrl
      }),
      signal: AbortSignal.timeout(60000),
    });

    if (res.ok) {
      const data = await res.json();
      if (data && Array.isArray(data.vectors)) {
        return data.vectors.map((v: number[]) => l2NormalizeVector(v));
      }
    }
  } catch (err: any) {
    console.warn("[EMBEDDING] Batch HF proxy notice, trying direct/sequential fallback:", err?.message || err);
  }

  // Fallback: Direct Hugging Face Inference API call
  try {
    let resolvedUrl = "";
    if (endpointUrl && endpointUrl.trim() && !endpointUrl.includes("/api/embeddings")) {
      resolvedUrl = endpointUrl.replace(/{model}/g, targetModel).trim();
    } else {
      resolvedUrl = `https://router.huggingface.co/hf-inference/models/${targetModel}`;
    }

    const headers: Record<string, string> = { "Content-Type": "application/json" };
    if (token) {
      headers["Authorization"] = `Bearer ${token}`;
    }

    const res = await fetch(resolvedUrl, {
      method: "POST",
      headers,
      body: JSON.stringify({ inputs: texts }),
      signal: AbortSignal.timeout(60000)
    });

    if (res.ok) {
      const data = await res.json();
      if (Array.isArray(data) && Array.isArray(data[0]) && typeof data[0][0] === "number") {
        return data.map((v: number[]) => l2NormalizeVector(v));
      }
    }
  } catch (err: any) {
    console.warn(`[EMBEDDING] Batch HF direct notice:`, err?.message || err);
  }

  // Final fallback: single queries
  const fallbackResults: (number[] | null)[] = [];
  for (const t of texts) {
    const v = await computeEmbedding(t, targetModel, endpointUrl, token, "huggingface");
    fallbackResults.push(v);
  }
  return fallbackResults;
}

/**
 * Backward compatibility alias for computeCloudHuggingFaceEmbedding.
 */
export async function computeCloudHuggingFaceEmbedding(
  text: string,
  hfToken?: string,
  modelName: string = "google/embeddinggemma-300m"
): Promise<number[] | null> {
  return computeEmbedding(text, modelName, undefined, hfToken);
}

/**
 * Detects whether a model belongs to the Google EmbeddingGemma family.
 * Supports: google/embeddinggemma-300m, google/embeddinggemma-2, embeddinggemma, etc.
 */
export function isEmbeddingGemma2(modelName?: string): boolean {
  if (!modelName) return false;
  const lower = modelName.toLowerCase();
  return (
    lower.includes("embeddinggemma") ||
    lower.includes("embedding-gemma")
  );
}

/**
 * Formats a lorebook document/entry chunk for embedding in accordance with
 * Google EmbeddingGemma 2 Asymmetric Retrieval best practices:
 * "Documents with a real title should be formatted as title: {title} | text: {content}. Use title: none when no title is available."
 *
 * Applied strictly for processing lorebook corpus items. For other models, returns raw text.
 */
export function formatLorebookDocumentForEmbedding(
  content: string,
  title?: string,
  modelName?: string
): string {
  const cleanContent = (content || "").replace(/\s+/g, " ").trim();
  if (isEmbeddingGemma2(modelName)) {
    const rawTitle = (title || "").trim();
    const validTitle = rawTitle && rawTitle.toLowerCase() !== "none" ? rawTitle : "none";
    return `title: ${validTitle} | text: ${cleanContent}`;
  }
  return cleanContent;
}

/**
 * Formats a query with the query-side instruction template.
 * For Google EmbeddingGemma 2 (Asymmetric Retrieval / Web & Document search):
 *   Query Task Instruction: "task: search result | query: {query}"
 * For other models:
 *   Instruct template: "Instruct: {instruction}\nQuery: {query}"
 */
export function formatQueryWithInstruction(
  userQuery: string,
  instruction?: string,
  template?: string,
  modelName?: string
): string {
  const cleanQuery = (userQuery || "").trim();
  const isGemma2 = isEmbeddingGemma2(modelName);

  if (isGemma2) {
    // Official Google EmbeddingGemma 2 SearchQuery asymmetric instruction
    if (template && template.includes("{query}")) {
      return template.replace("{query}", cleanQuery);
    }
    return `task: search result | query: ${cleanQuery}`;
  }

  const cleanInstruction = (instruction || "Given a roleplay message, retrieve past events and lore entries that are relevant to it").trim();
  const cleanTemplate = template || "Instruct: {instruction}\nQuery: {query}";
  if (cleanTemplate && cleanTemplate.includes("{instruction}") && cleanTemplate.includes("{query}")) {
    return cleanTemplate.replace("{instruction}", cleanInstruction).replace("{query}", cleanQuery);
  }
  if (cleanTemplate && cleanTemplate.includes("{query}")) {
    return cleanTemplate.replace("{query}", cleanQuery);
  }
  return `Instruct: ${cleanInstruction}\nQuery: ${cleanQuery}`;
}

export function cosineSimilarity(vecA?: number[] | null, vecB?: number[] | null): number {
  if (!vecA || !vecB || vecA.length !== vecB.length || vecA.length === 0) return 0;
  let dot = 0;
  for (let i = 0; i < vecA.length; i++) {
    dot += vecA[i] * vecB[i];
  }
  return dot;
}

export const dotProduct = cosineSimilarity;

// Cloud Gemini Embedding 2 helper (routes cleanly through server-side /api/embeddings/gemini)
export async function computeCloudGeminiEmbedding(text: string, apiKey?: string): Promise<number[] | null> {
  const cleanText = clampTextToTokenLimit((text || "").trim(), GEMINI_EMBEDDING_MAX_TOKENS_PER_REQUEST);
  if (!cleanText) return null;
  return computeEmbedding(cleanText, "gemini-embedding-2", undefined, apiKey, "gemini");
}

export async function computeCloudGeminiEmbeddingsBatch(
  texts: string[],
  apiKey?: string
): Promise<Array<number[] | null>> {
  if (!texts || texts.length === 0) return [];
  const clamped = texts.map(t => clampTextToTokenLimit((t || "").trim(), GEMINI_EMBEDDING_MAX_TOKENS_PER_REQUEST));
  return computeBatchEmbeddings(clamped, "gemini-embedding-2", undefined, apiKey, "gemini");
}

export interface ParsedEventTimestamp {
  raw: string;
  day?: number;
  month?: number;
  year?: number;
  hours?: number;
  minutes?: number;
  seconds?: number;
  dayIndex?: number; // Normalized sequential day index in the lorebook timeline
  epochMs?: number;  // Estimated chronological epoch in milliseconds
}

export interface OwnedItemSpec {
  category: "phone" | "computer" | "vehicle" | "audio" | "accessory" | "clothing" | "general";
  raw: string;
  brand?: string;
  model?: string;
  color?: string;
  owner?: string;
}

export interface EventEntities {
  characters: string[];
  locations: string[];
  items: string[];
  ownedSpecs: OwnedItemSpec[];
  eventTypes: string[]; // e.g. "romance", "conflict", "promise", "travel", "secret", "revelation", "injury"
}

export interface MemoryBatch {
  id: number;
  title: string;
  content: string;
  isCore: boolean;
  synopsis: string;
  keywordFrequencies: Map<string, number>;
  keyPhrases: string[]; // 2-3 word distinctive n-grams
  entities: EventEntities;
  timestamp?: ParsedEventTimestamp;
  length: number;
  wordCount: number;
  vector?: number[]; // Normalized vector embedding (unit L2 norm)
  vectorModel?: string; // Model name used to generate this vector
  contentHash?: string; // Content hash for cache invalidation
  localVector?: number[]; // Backward compatibility alias
  cloudVector?: number[]; // Backward compatibility alias
  sourceBubbleId?: string; // Source chat bubble / message id
  subject?: string; // Formatted subject label (e.g. "Location: Silver Tavern")
}

export interface IndexedLorebookSession {
  sessionId: string;
  contentHash: string;
  rawLength: number;
  batches: MemoryBatch[];
  coreBatches: MemoryBatch[];
  otherBatches: MemoryBatch[];
  totalBatches: number;
  lastAccessed: number;
  activeEmbeddingModel?: string; // Currently active embedding model name for this session
  lastEmbeddingAttempt?: number; // Timestamp of last background embedding attempt (for cooldown)
  lastApiKeyFingerprint?: string; // Tracks active key pool so key changes trigger instant retry
  isEmbeddingCompleted?: boolean; // Whether all batches have valid vector embeddings
  // Pre-computed collection statistics for BM25+
  avgBatchLength: number;
  docFrequencies: Map<string, number>; // How many batches contain term
  allTimestamps: ParsedEventTimestamp[];
  latestEventDayIndex: number;
}

export interface CharacterSituation {
  characterName: string;
  currentLocation?: string;
  currentActivity?: string;
  statusNote: string;
  isOverridingDefaultWorkOrRoutine?: boolean;
}

export interface QueryExpansionResult {
  extractedEntities: string[];
  expandedQueries: string[];
  characterSituations?: CharacterSituation[];
  activeStorylineSummary?: string;
  outdatedLoreWarnings?: string[];
}

export interface LorebookMemoryOptions {
  ai?: any;
  apiKey?: string;
  geminiApiKey?: string;
  huggingfaceApiKey?: string;
  huggingfaceModel?: string;
  // Hybrid Search & Embedding options:
  embeddingProvider?: "gemini" | "huggingface" | string;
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
  candidatePoolSize?: number; // Custom candidate pool size override
  recentChatBudgetPercent?: number; // Share of remaining budget for recent chat (default 40%)
  queryExpansion?: QueryExpansionResult;
  pinnedEssentials?: string;
  returnAllMerged?: boolean;
}

export interface MemoryLookupDebugLog {
  timestamp: string;
  sessionId: string;
  rawUserQuery: string;
  instructionUsed: string;
  templateUsed: string;
  formattedQuery: string;
  embeddingModel: string;
  embeddingEndpoint: string;
  vectorSearchStatus: "success" | "fallback_bm25_only" | "no_api_key" | "failed";
  vectorSearchError?: string;

  // Exact per-turn budget tracking
  sliderValue?: number;
  outputTokensReserved?: number;
  usableBudget?: number;
  tokensUsed?: {
    system: number;
    pinned: number;
    recentChat: number;
    memories: number;
    newMessage: number;
    total: number;
  };
  chunksIncludedCount?: number;
  totalChunksInLorebook?: number;

  bm25TopResults: Array<{ rank: number; chunkId: number; title: string; score: number; preview: string }>;
  vectorTopResults: Array<{ rank: number; chunkId: number; title: string; similarity: number; preview: string }>;
  finalMergedResults: Array<{
    finalRank: number;
    chunkId: number;
    title: string;
    subject?: string;
    tokens?: number;
    isIncluded?: boolean;
    rrfScore: number;
    bm25Rank?: number;
    vectorRank?: number;
    bm25Score?: number;
    vectorSimilarity?: number;
    preview: string;
  }>;
}

export interface VehicleSpatialStatus {
  nearbyUsableVehicles: string[];
  distantInaccessibleVehicles: string[];
  isTransitIntent: boolean;
  rawSummary: string;
}

export interface MemoryLookupInspection {
  userQuery: string;
  detectedCallback: boolean;
  detectedTemporalCues: string[];
  detectedItemQuery?: boolean;
  detectedBioQuery?: boolean;
  detectedVehicleStatus?: VehicleSpatialStatus;
  detectedCharacterSituations?: CharacterSituation[];
  activeStorylineSummary?: string;
  outdatedLoreWarnings?: string[];
  queriedItemCategories?: string[];
  queriedAttributes?: string[];
  extractedSearchTerms: string[];
  extractedPhrases: string[];
  extractedEntities?: string[];
  expandedQueries?: string[];
  activeBatchesCount: number;
  totalBatchesCount: number;
  rankedBatches: Array<{
    id: number;
    title: string;
    score: number;
    scoreBreakdown: {
      bm25: number;
      phraseBonus: number;
      entityBonus: number;
      implicitReasoningBonus?: number;
      temporalBonus: number;
      callbackBonus: number;
      itemBonus?: number;
      bioBonus?: number;
      recencyBonus: number;
      localVectorSim?: number;
      geminiVectorSim?: number;
      rrfScore?: number;
      bm25Rank?: number;
      localVectorRank?: number;
      geminiVectorRank?: number;
    };
    matchedTerms: string[];
    matchedPhrases: string[];
    matchedEntities: string[];
    temporalRelation?: string;
    isActive: boolean;
    synopsis: string;
  }>;
}

/**
 * Labels a chunk with its subject, for example [Location: Silver Tavern], [Character: Elara], or [Item: Sacred Relic].
 */
export function determineChunkSubject(batch: MemoryBatch): string {
  if (batch.subject && batch.subject.trim()) {
    return batch.subject.trim();
  }
  const entities = batch.entities;
  if (entities?.locations && entities.locations.length > 0) {
    return `Location: ${entities.locations[0]}`;
  }
  if (entities?.items && entities.items.length > 0) {
    return `Item: ${entities.items[0]}`;
  }
  if (entities?.characters && entities.characters.length > 0) {
    return `Character: ${entities.characters[0]}`;
  }
  if (batch.title && batch.title.trim() && !batch.title.startsWith("Memory Batch #") && !batch.title.startsWith("Event #")) {
    return `Subject: ${batch.title.trim()}`;
  }
  return `Memory: Event #${batch.id}`;
}

/**
 * Common stopwords in Indonesian & English roleplay dialogue that should not dominate scoring
 */
const STOPWORDS = new Set<string>([
  // Indonesian
  "yang", "dan", "di", "ke", "dari", "ini", "itu", "untuk", "pada", "adalah",
  "dengan", "dia", "mereka", "kita", "kalian", "saya", "aku", "kamu", "kau",
  "kami", "akan", "telah", "sudah", "lagi", "bisa", "mau", "ada", "tidak",
  "bukan", "tapi", "tetapi", "atau", "lalu", "kemudian", "karena", "sebab",
  "jika", "kalau", "saat", "ketika", "bahwa", "oleh", "juga", "hanya", "sangat",
  "amat", "sekali", "sedang", "masih", "pun", "agak", "bahkan", "tentang",
  "secara", "begitu", "seperti", "bagai", "yakni", "yaitu", "hal", "para",
  "suatu", "sebuah", "seorang", "diri", "sendiri", "mana", "siapa", "apa",
  "kenapa", "mengapa", "bagaimana", "dimana", "kemana", "dong", "sih", "deh",
  "kan", "kok", "lah", "nah", "yah", "nih", "tuh", "ia", "nya",
  // English
  "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "with",
  "about", "against", "between", "into", "through", "during", "before", "after",
  "above", "below", "from", "up", "down", "is", "are", "was", "were", "be",
  "been", "being", "have", "has", "had", "do", "does", "did", "can", "could",
  "should", "would", "will", "shall", "may", "might", "must", "it", "its",
  "he", "him", "his", "she", "her", "hers", "they", "them", "their", "we",
  "us", "our", "you", "your", "my", "me", "i", "just", "so", "than", "too",
  "very", "now", "then", "there", "here", "all", "both", "each", "few", "more",
  "most", "other", "some", "such", "no", "nor", "not", "only", "own", "same"
]);

const INDO_MONTHS: Record<string, number> = {
  "januari": 1, "jan": 1, "january": 1,
  "februari": 2, "feb": 2, "february": 2,
  "maret": 3, "mar": 3, "march": 3,
  "april": 4, "apr": 4,
  "mei": 5, "may": 5,
  "juni": 6, "jun": 6, "june": 6,
  "juli": 7, "jul": 7, "july": 7,
  "agustus": 8, "agt": 8, "aug": 8, "august": 8,
  "september": 9, "sep": 9, "sept": 9,
  "oktober": 10, "okt": 10, "oct": 10, "october": 10,
  "november": 11, "nov": 11,
  "desember": 12, "des": 12, "dec": 12, "december": 12
};

/**
 * Parses timestamp from batch header or event tag
 * e.g. [Event 21/08 16:30:42], [21/08/2024 16:30], [21 Agustus 16:30], [Tanggal 15 Mei]
 */
export function parseEventTimestamp(text: string): ParsedEventTimestamp | undefined {
  if (!text) return undefined;

  // First try the rich story timestamp extractor (supports Day-of-week, full Month names, AM/PM, etc.)
  const story = extractStoryTimestampFromText(text);
  if (story) {
    const day = parseInt(story.day, 10);
    const month = parseInt(story.month, 10);
    const year = parseInt(story.year, 10);
    const hours = parseInt(story.hours, 10);
    const minutes = parseInt(story.minutes, 10);
    const seconds = parseInt(story.seconds, 10);
    const epochMs = new Date(year, month - 1, day, hours, minutes, seconds).getTime();
    return {
      raw: story.raw,
      day,
      month,
      year,
      hours,
      minutes,
      seconds,
      epochMs: isNaN(epochMs) ? undefined : epochMs,
    };
  }

  // Pattern 1: DD/MM or DD/MM/YYYY with optional HH:MM[:SS]
  const dmyMatch = text.match(/\b(\d{1,2})[\/\-\.](\d{1,2})(?:[\/\-\.](\d{2,4}))?(?:\s+(\d{1,2}):(\d{2})(?::(\d{2}))?)?\b/);
  if (dmyMatch) {
    const day = parseInt(dmyMatch[1], 10);
    const month = parseInt(dmyMatch[2], 10);
    let year = dmyMatch[3] ? parseInt(dmyMatch[3], 10) : 2026;
    if (year < 100) year += 2000;
    const hours = dmyMatch[4] ? parseInt(dmyMatch[4], 10) : 12;
    const minutes = dmyMatch[5] ? parseInt(dmyMatch[5], 10) : 0;
    const seconds = dmyMatch[6] ? parseInt(dmyMatch[6], 10) : 0;

    if (day >= 1 && day <= 31 && month >= 1 && month <= 12) {
      const epochMs = new Date(year, month - 1, day, hours, minutes, seconds).getTime();
      return {
        raw: dmyMatch[0],
        day,
        month,
        year,
        hours,
        minutes,
        seconds,
        epochMs: isNaN(epochMs) ? undefined : epochMs,
      };
    }
  }

  // Pattern 2: DD MonthName [YYYY] [HH:MM]
  const monthNameMatch = text.match(/\b(\d{1,2})\s+(januari|februari|maret|april|mei|juni|juli|agustus|september|oktober|november|desember|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\b(?:\s+(\d{2,4}))?(?:\s+(\d{1,2}):(\d{2}))?/i);
  if (monthNameMatch) {
    const day = parseInt(monthNameMatch[1], 10);
    const mStr = monthNameMatch[2].toLowerCase();
    const month = INDO_MONTHS[mStr] || 1;
    let year = monthNameMatch[3] ? parseInt(monthNameMatch[3], 10) : 2026;
    if (year < 100) year += 2000;
    const hours = monthNameMatch[4] ? parseInt(monthNameMatch[4], 10) : 12;
    const minutes = monthNameMatch[5] ? parseInt(monthNameMatch[5], 10) : 0;

    if (day >= 1 && day <= 31) {
      const epochMs = new Date(year, month - 1, day, hours, minutes, 0).getTime();
      return {
        raw: monthNameMatch[0],
        day,
        month,
        year,
        hours,
        minutes,
        epochMs: isNaN(epochMs) ? undefined : epochMs,
      };
    }
  }

  return undefined;
}

/**
 * Extracts structured inventory, gadget specifications, vehicle models, and colors
 */
export function extractOwnedItemSpecs(text: string): OwnedItemSpec[] {
  const specs: OwnedItemSpec[] = [];
  if (!text) return specs;

  const colorPattern = /\b(?:warna\s+)?(pink|merah\s+muda|rose\s+gold|merah|putih|hitam|biru(?:\s+tua|\s+muda|\s+navy)?|navy|hijau|abu-abu|silver|emas|gold|ungu|kuning|coklat|pastel|titanium)\b/i;

  const extractColor = (str: string): string | undefined => {
    const m = str.match(colorPattern);
    return m ? m[1].trim() : undefined;
  };

  const lines = text.split('\n');
  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) continue;

    // 1. Phone / Smartphone / Gadget lines
    const phoneLineMatch = line.match(/^(?:[-*•]\s*)?(?:\*{1,2})?(?:HP|Ponsel|Handphone|Smartphone|Phone|Telepon|Gadget|Gawai)(?:\*{1,2})?\s*[:=]\s*(.+)/i);
    if (phoneLineMatch) {
      const val = phoneLineMatch[1].replace(/^[*\s]+|[*\s]+$/g, '').trim();
      if (val) {
        specs.push({
          category: "phone",
          raw: val,
          brand: val.match(/\b(Pixel|Google\s+Pixel|iPhone|Apple|Samsung|Galaxy|Xiaomi|Redmi|POCO|OPPO|Vivo|Realme|Sony|Asus)\b/i)?.[0],
          model: val.match(/\b(10\s+Pro\s+Fold|Pro\s+Fold|Pro\s+Max|Ultra|Plus|Fold|Flip|\d+\s+[A-Za-z0-9\s]+)/i)?.[0],
          color: extractColor(val),
        });
      }
    }

    // 2. Vehicle lines
    const vehicleLineMatch = line.match(/^(?:[-*•]\s*)?(?:\*{1,2})?(?:Kendaraan|Mobil|Motor|Mobilnya|Motornya|Bus|Vehicle|Car|Motorcycle|Armada)(?:\*{1,2})?\s*[:=]\s*(.+)/i);
    if (vehicleLineMatch) {
      const val = vehicleLineMatch[1].replace(/^[*\s]+|[*\s]+$/g, '').trim();
      if (val) {
        specs.push({
          category: "vehicle",
          raw: val,
          brand: val.match(/\b(Lexus|Toyota|Honda|Yamaha|Kawasaki|Suzuki|BMW|Mercedes|Mazda|Hyundai|Daihatsu|Mitsubishi|Isuzu|Hino|Scania|Volvo|Vespa|Porsche|Audi|Tesla|Wuling)\b/i)?.[0],
          model: val.match(/\b(LM\s*\d+|RX\s*\d+|LX\s*\d+|ES\s*\d+|GX\s*\d+|IS\s*\d+|Alphard|Vellfire|Innova|Fortuner|Pajero|Civic|Brio|NMAX|PCX|Scoopy|Vario|Beat|Avanza|HiAce|Elf|Bus\s+Pribadi|Private\s+Bus|Bus|Minibus|Primavera|Sprint|[A-Za-z0-9\s]+)/i)?.[0],
          color: extractColor(val),
        });
      }
    }

    // 3. Laptop / Computer lines
    const compLineMatch = line.match(/^(?:[-*•]\s*)?(?:\*{1,2})?(?:Laptop|Komputer|PC|Tablet|iPad|MacBook)(?:\*{1,2})?\s*[:=]\s*(.+)/i);
    if (compLineMatch) {
      const val = compLineMatch[1].replace(/^[*\s]+|[*\s]+$/g, '').trim();
      if (val) {
        specs.push({
          category: "computer",
          raw: val,
          brand: val.match(/\b(MacBook|Apple|Asus|Lenovo|ThinkPad|Dell|HP|Acer|Microsoft)\b/i)?.[0],
          model: val.match(/\b(Air|Pro|Zephyrus|Legion|Yoga|Swift|Surface)\b/i)?.[0],
          color: extractColor(val),
        });
      }
    }

    // 4. General Inventory / Belongings / Accessories lines
    const itemLineMatch = line.match(/^(?:[-*•]\s*)?(?:\*{1,2})?(?:Barang|Barang\s+Bawaan|Kepemilikan|Inventory|Items?|Bawaan|Perlengkapan|Aksesoris)(?:\*{1,2})?\s*[:=]\s*(.+)/i);
    if (itemLineMatch) {
      const val = itemLineMatch[1].replace(/^[*\s]+|[*\s]+$/g, '').trim();
      if (val) {
        const splitItems = val.split(/[,;]/);
        for (const it of splitItems) {
          const trimmedIt = it.trim();
          if (trimmedIt && trimmedIt.length > 2) {
            let cat: OwnedItemSpec["category"] = "general";
            if (/\b(hp|ponsel|pixel|iphone|galaxy|fold|flip|smartphone|handphone)\b/i.test(trimmedIt)) cat = "phone";
            else if (/\b(vespa|motor|mobil|civic|nmax|lexus|bus|bus\s+pribadi|private\s+bus|hiace|alphard|kendaraan|mobilnya)\b/i.test(trimmedIt)) cat = "vehicle";
            else if (/\b(laptop|macbook|ipad|pc|tablet)\b/i.test(trimmedIt)) cat = "computer";
            else if (/\b(jam|kacamata|cincin|kalung|gelang)\b/i.test(trimmedIt)) cat = "accessory";
            else if (/\b(baju|jaket|hoodie|sepatu|tas|dompet)\b/i.test(trimmedIt)) cat = "clothing";

            specs.push({
              category: cat,
              raw: trimmedIt,
              brand: trimmedIt.match(/\b(Pixel|Google|iPhone|Apple|Samsung|Lexus|Toyota|Vespa|Honda|MacBook|Casio|Sony)\b/i)?.[0],
              color: extractColor(trimmedIt),
            });
          }
        }
      }
    }
  }

  // 5. Pattern Matching in free prose text (e.g. "memakai Pixel 10 Pro Fold warna Pink", "mengendarai Lexus LM 350", "menaiki bus pribadi")
  const prosePatterns = [
    {
      regex: /\b(?:Google\s+)?(Pixel\s+\d+(?:\s*(?:Pro|Fold|a|XL|Plus))*(?:\s*(?:warna\s*)?(?:pink|merah\s+muda|merah|putih|hitam|biru|silver|emas|gold|rose\s+gold|pastel|titanium))?)/gi,
      category: "phone" as const,
      brand: "Pixel",
    },
    {
      regex: /\b(iPhone\s+\d+(?:\s*(?:Pro|Max|Plus|Mini|SE))*(?:\s*(?:warna\s*)?[A-Za-z]+)?)/gi,
      category: "phone" as const,
      brand: "iPhone",
    },
    {
      regex: /\b(Samsung\s+(?:Galaxy\s+)?[A-Za-z0-9]+(?:\s*(?:Ultra|Plus|Fold|Flip|FE))*(?:\s*(?:warna\s*)?[A-Za-z]+)?)/gi,
      category: "phone" as const,
      brand: "Samsung",
    },
    {
      regex: /\b(Lexus\s+(?:[A-Za-z0-9\s]+)?(?:\s*(?:warna\s*)?[A-Za-z]+)?)/gi,
      category: "vehicle" as const,
      brand: "Lexus",
    },
    {
      regex: /\b((?:Bus\s+Pribadi|Private\s+Bus|Bus\s+Milik\s+(?:Kita|Saya|Kami)|Minibus|HiAce|Alphard|Vellfire)(?:\s*(?:warna\s*)?[A-Za-z]+)?)/gi,
      category: "vehicle" as const,
      brand: "Bus/Fleet",
    },
    {
      regex: /\b(Vespa\s+[A-Za-z0-9]+(?:\s*(?:warna\s*)?[A-Za-z]+)?)/gi,
      category: "vehicle" as const,
      brand: "Vespa",
    },
    {
      regex: /\b((?:Honda|Yamaha|Toyota|Kawasaki|Suzuki|BMW|Mercedes|Hyundai)\s+[A-Za-z0-9]+(?:\s*(?:warna\s*)?[A-Za-z]+)?)/gi,
      category: "vehicle" as const,
      brand: "Vehicle",
    },
    {
      regex: /\b((?:MacBook|ThinkPad|Legion|ZenBook|iPad)\s+[A-Za-z0-9\s]+(?:\s*(?:warna\s*)?[A-Za-z]+)?)/gi,
      category: "computer" as const,
      brand: "Computer",
    },
  ];

  for (const p of prosePatterns) {
    const matches = text.matchAll(p.regex);
    for (const m of matches) {
      const raw = m[1]?.trim();
      if (raw && !specs.some(s => s.raw.toLowerCase() === raw.toLowerCase())) {
        specs.push({
          category: p.category,
          raw,
          brand: p.brand,
          color: extractColor(raw),
        });
      }
    }
  }

  return specs;
}

/**
 * Extracts character names, locations, story props, inventory specs, and classifies event archetype
 */
export function extractEventEntities(text: string): EventEntities {
  const entities: EventEntities = {
    characters: [],
    locations: [],
    items: [],
    ownedSpecs: [],
    eventTypes: [],
  };

  if (!text) return entities;

  const charactersSet = new Set<string>();
  const locationsSet = new Set<string>();
  const itemsSet = new Set<string>();
  const eventTypesSet = new Set<string>();

  // 1. Character names with Indonesian/English titles or capitalized pairings
  const charMatches = text.matchAll(/\b(?:Mas|Mbak|Kak|Pak|Bu|Bang|Bung|Dokter|Prof|Kakek|Nenek|Tuan|Nona)\s+([A-Z][a-z0-9_]+)/g);
  for (const m of charMatches) {
    charactersSet.add(m[0].trim());
  }

  // Profile Header Character matches (e.g. "[Karakter: Sarah Wijaya]", "Nama: Sarah")
  const profileCharMatches = text.matchAll(/(?:\[(?:Karakter|Profil|Profile|Tokoh)\s*[:=]?\s*|Nama(?:\s+Lengkap)?\s*[:=]\s*)([A-Z][a-zA-Z0-9_\s]{2,25}?)(?:\]|\n|$)/g);
  for (const pm of profileCharMatches) {
    const rawName = pm[1]?.trim();
    if (rawName && !STOPWORDS.has(rawName.toLowerCase())) {
      charactersSet.add(rawName);
    }
  }

  // 2. Locations: Preceded by preposition "di/ke/dari/menuju" or location keywords
  const locMatches = text.matchAll(/\b(?:di|ke|dari|menuju|tempat|lokasi|kota|desa|pantai|kafe|cafe|hotel|stasiun|bandara|taman|kantor|kamar|jalan|sekolah|kampus|gunung|warung|pasar|vila)\s+([A-Z][a-z0-9_]+(?:\s+[A-Z][a-z0-9_]+)?)/g);
  for (const m of locMatches) {
    const loc = m[1]?.trim();
    if (loc && !STOPWORDS.has(loc.toLowerCase())) {
      locationsSet.add(loc);
    }
  }

  // 3. Structured Owned Items & Gadget Specifications
  const ownedSpecs = extractOwnedItemSpecs(text);
  entities.ownedSpecs = ownedSpecs;
  for (const s of ownedSpecs) {
    itemsSet.add(s.raw);
    if (s.brand) itemsSet.add(s.brand);
    if (s.color) itemsSet.add(s.color);
  }

  // Story Props & Tangible Artifact Keywords
  const itemKeywords = [
    "kalung", "cincin", "gelang", "surat", "kado", "hadiah", "kunci", "ponsel", "hp",
    "smartphone", "pixel", "iphone", "galaxy", "buku", "foto", "uang", "mobil", "motor",
    "vespa", "civic", "jaket", "dompet", "obat", "tiwul", "kopi", "makanan", "minuman",
    "tas", "baju", "payung", "stetoskop", "senjata", "kacamata", "laptop", "macbook"
  ];
  const lower = text.toLowerCase();
  for (const item of itemKeywords) {
    if (lower.includes(item)) {
      itemsSet.add(item);
    }
  }

  // 4. Roleplay Event Archetypes & Milestones
  if (/\b(cium|peluk|sayang|cinta|mesra|kencan|romantis|pelukan|ciuman|dekapan|bergandengan|bermanja|manja)\b/i.test(lower)) {
    eventTypesSet.add("romance");
  }
  if (/\b(marah|tengkar|tampar|teriak|debat|kecewa|tangis|menangis|air mata|benci|khianat|curiga|dingin|putus)\b/i.test(lower)) {
    eventTypesSet.add("conflict");
  }
  if (/\b(janji|berjanji|sumpah|sepakat|komitmen|kesepakatan|bertekad|bersumpah)\b/i.test(lower)) {
    eventTypesSet.add("promise");
  }
  if (/\b(rahasia|mengaku|jujur|membongkar|ketahuan|pengakuan|terungkap|kejujuran)\b/i.test(lower)) {
    eventTypesSet.add("secret_revelation");
  }
  if (/\b(sakit|luka|darah|pingsan|rumah sakit|dokter|obat|demam|lemas|kecelakaan|ambulan)\b/i.test(lower)) {
    eventTypesSet.add("crisis_injury");
  }
  if (/\b(berangkat|pergi|tiba|sampai|stasiun|bandara|perjalanan|liburan|mudik|jalan-jalan|tiket)\b/i.test(lower)) {
    eventTypesSet.add("travel");
  }

  entities.characters = Array.from(charactersSet).slice(0, 10);
  entities.locations = Array.from(locationsSet).slice(0, 10);
  entities.items = Array.from(itemsSet).slice(0, 15);
  entities.eventTypes = Array.from(eventTypesSet);

  return entities;
}

/**
 * Extracts 2-word and 3-word n-grams for exact phrase matching
 */
export function extractKeyPhrases(text: string): string[] {
  if (!text) return [];
  const cleanWords = text.toLowerCase().match(/[\p{L}\p{N}_]{3,}/gu) || [];
  // Compact in place to avoid allocating a second word array for stopword removal.
  let writeIndex = 0;
  for (let readIndex = 0; readIndex < cleanWords.length; readIndex++) {
    const word = cleanWords[readIndex];
    if (!STOPWORDS.has(word)) {
      cleanWords[writeIndex++] = word;
    }
  }
  cleanWords.length = writeIndex;
  const phrases = new Set<string>();

  // 2-grams
  for (let i = 0; i < cleanWords.length - 1; i++) {
    phrases.add(`${cleanWords[i]} ${cleanWords[i + 1]}`);
  }

  // 3-grams
  for (let i = 0; i < cleanWords.length - 2; i++) {
    phrases.add(`${cleanWords[i]} ${cleanWords[i + 1]} ${cleanWords[i + 2]}`);
  }

  // Add specific item & spec n-grams (e.g. "pixel 10", "pro fold", "warna pink")
  const specs = extractOwnedItemSpecs(text);
  for (const s of specs) {
    const rawClean = s.raw.toLowerCase().replace(/[^a-z0-9\s]/g, ' ').trim();
    const parts = rawClean.split(/\s+/).filter(p => p.length >= 2);
    for (let i = 0; i < parts.length - 1; i++) {
      phrases.add(`${parts[i]} ${parts[i + 1]}`);
    }
  }

  return Array.from(phrases).slice(0, 45);
}

/**
 * Tokenizes text into a frequency Map of lowercased alphanumeric words (min 3 chars)
 */
function extractKeywordFrequencies(text: string): Map<string, number> {
  const freqs = new Map<string, number>();
  if (!text) return freqs;
  
  const words = text.toLowerCase().match(/[\p{L}\p{N}_]{3,}/gu);
  if (!words) return freqs;
  
  for (const w of words) {
    freqs.set(w, (freqs.get(w) || 0) + 1);
  }
  return freqs;
}

/**
 * Generates a clean 1-2 line synopsis for timeline index without regex thrashing
 */
function generateSynopsis(content: string): string {
  const lines = content.split('\n');
  const cleanParts: string[] = [];
  
  for (let i = 0; i < lines.length && cleanParts.length < 3; i++) {
    const l = lines[i].trim();
    if (l.length > 0 && !l.startsWith('#') && !l.startsWith('=')) {
      cleanParts.push(l);
    }
  }
  
  const joined = cleanParts.join(' ').replace(/\s+/g, ' ').slice(0, 160);
  return joined || content.slice(0, 120).replace(/\s+/g, ' ');
}

/**
 * Analyzes conversational context and lorebook entries to track real-time spatial proximity,
 * accessibility, and whereabouts of vehicles (e.g. Lexus is left far away vs Private Bus is currently nearby and usable).
 */
export function extractVehicleSpatialContinuity(
  userQuery: string,
  recentMessages: { role: string; text: string }[] = [],
  lorebookText?: string
): VehicleSpatialStatus {
  const nearbyUsableVehicles: string[] = [];
  const distantInaccessibleVehicles: string[] = [];

  const allTexts = [
    ...recentMessages.map(m => m.text || ""),
    userQuery || "",
  ];
  const combinedRecent = allTexts.join("\n").toLowerCase();
  const lastUserLower = (userQuery || "").toLowerCase();

  // Detect Transit / Departure / Movement Intent
  const isTransitIntent = /\b(berangkat|pergi|cabut|jalan|menuju|otw|naik|mengendarai|sopir|supir|nyetir|kendaraan|tumpangan|jemput|antar|perjalanan|stasiun|bandara|leave|depart|drive|ride|travel|go\s+to|leaving)\b/i.test(lastUserLower) ||
    /\b(berangkat|pergi|otw|naik\s+mobil|naik\s+bus|naik\s+kendaraan|pakai\s+mobil|pakai\s+bus)\b/i.test(combinedRecent.slice(-600));

  // 1. Detect Distant / Inaccessible / Left-Behind Vehicles
  const distantVehiclePatterns = [
    {
      regex: /\b(Lexus(?:\s+[A-Za-z0-9]+)?)\b[^\.\n]*?\b(?:ditinggal|tertinggal|ketinggalan|jauh|masih\s+di|ada\s+di\s+(?:rumah|garasi|jakarta|solo|luar|sana)|tidak\s+(?:kita\s+)?bawa|nggak\s+(?:kita\s+)?bawa|bukan\s+di\s+sini|jauh\s+di)\b/i,
      name: "Mobil Lexus",
      reason: "sedang berada jauh / ditinggal di lokasi sebelumnya / tidak dibawa",
    },
    {
      regex: /\b(?:ditinggal|tertinggal|ketinggalan|jauh|masih\s+di|ada\s+di\s+(?:rumah|garasi|jakarta|solo|luar|sana)|tidak\s+(?:kita\s+)?bawa)\b[^\.\n]*?\b(Lexus(?:\s+[A-Za-z0-9]+)?)\b/i,
      name: "Mobil Lexus",
      reason: "sedang berada jauh / ditinggal di lokasi sebelumnya / tidak dibawa",
    },
    {
      regex: /\b(mobil(?:\s+pribadi)?)\b[^\.\n]*?\b(?:ditinggal|tertinggal|ketinggalan|jauh|masih\s+di|tidak\s+(?:kita\s+)?bawa)\b/i,
      name: "Mobil Pribadi",
      reason: "sedang berada jauh / ditinggal",
    },
    {
      regex: /\b(motor|vespa)\b[^\.\n]*?\b(?:ditinggal|tertinggal|ketinggalan|jauh|masih\s+di|tidak\s+(?:kita\s+)?bawa)\b/i,
      name: "Motor / Vespa",
      reason: "sedang berada jauh / ditinggal",
    }
  ];

  for (const p of distantVehiclePatterns) {
    if (p.regex.test(combinedRecent)) {
      const entry = `${p.name} (${p.reason})`;
      if (!distantInaccessibleVehicles.some(v => v.startsWith(p.name))) {
        distantInaccessibleVehicles.push(entry);
      }
    }
  }

  // 2. Detect Nearby, Accessible, On-Site Usable Vehicles
  const nearbyVehiclePatterns = [
    {
      regex: /\b(?:bus\s+pribadi|private\s+bus|bus\s+milik\s+kita|bus\s+kita|bus\s+rombongan)\b/i,
      name: "Bus Pribadi (Private Bus)",
      reason: "tersedia di lokasi saat ini, siap dinaiki & merupakan kendaraan utama rombongan",
    },
    {
      regex: /\b(?:naik|bawa|pakai|gunakan|menumpangi|ada)\s+(?:bus|bus\s+pribadi|private\s+bus)\b/i,
      name: "Bus Pribadi (Private Bus)",
      reason: "tersedia & berada di lokasi saat ini",
    },
    {
      regex: /\b(?:hiace|minibus|elf|alphard)\b[^\.\n]*?\b(?:ada\s+di\s+sini|siap|kita\s+bawa|parkir\s+di\s+depan|tersedia)\b/i,
      name: "Minibus / HiAce",
      reason: "tersedia di lokasi saat ini",
    }
  ];

  for (const p of nearbyVehiclePatterns) {
    if (p.regex.test(combinedRecent)) {
      const entry = `${p.name} (${p.reason})`;
      if (!nearbyUsableVehicles.some(v => v.startsWith(p.name))) {
        nearbyUsableVehicles.push(entry);
      }
    }
  }

  // Contextual fallback: If Lexus is far away, and bus / bus pribadi is in lorebook or recent chat, prioritize Bus Pribadi
  if (distantInaccessibleVehicles.length > 0) {
    const mentionsBus = /\b(bus|bus\s+pribadi|private\s+bus)\b/i.test(combinedRecent) || (lorebookText && /\b(bus|bus\s+pribadi|private\s+bus)\b/i.test(lorebookText));
    if (mentionsBus && !nearbyUsableVehicles.some(v => v.includes("Bus"))) {
      nearbyUsableVehicles.unshift("Bus Pribadi (Private Bus) (tersedia & siap digunakan di lokasi saat ini)");
    }
  }

  let rawSummary = "";
  if (nearbyUsableVehicles.length > 0 || distantInaccessibleVehicles.length > 0) {
    const parts = [];
    if (nearbyUsableVehicles.length > 0) {
      parts.push(`Kendaraan Tersedia di Lokasi: ${nearbyUsableVehicles.join(", ")}`);
    }
    if (distantInaccessibleVehicles.length > 0) {
      parts.push(`Kendaraan Jauh/Ditinggal: ${distantInaccessibleVehicles.join(", ")}`);
    }
    rawSummary = parts.join(" | ");
  }

  return {
    nearbyUsableVehicles,
    distantInaccessibleVehicles,
    isTransitIntent,
    rawSummary,
  };
}

export const getBatchWordSet = (content: string): Set<string> => {
  const words = content.toLowerCase().match(/[\p{L}\p{N}_]{4,}/gu) || [];
  const result = new Set<string>();
  for (const word of words) {
    if (!STOPWORDS.has(word)) result.add(word);
  }
  return result;
};

export const isRedundantBatch = (candidate: MemoryBatch, selectedBatches: MemoryBatch[]): boolean => {
  const candidateWords = getBatchWordSet(candidate.content);
  if (candidateWords.size === 0) return false;

  for (const selected of selectedBatches) {
    if (selected.isCore) continue;
    if (selected.title.toLowerCase() === candidate.title.toLowerCase()) return true;
    const selectedWords = getBatchWordSet(selected.content);
    let intersection = 0;
    for (const w of candidateWords) {
      if (selectedWords.has(w)) intersection++;
    }
    const union = candidateWords.size + selectedWords.size - intersection;
    const jaccard = union > 0 ? intersection / union : 0;
    if (jaccard > 0.78) {
      return true;
    }
  }
  return false;
};

export function getChunkSubjectLabel(batch: MemoryBatch): string {
  if (batch.subject && batch.subject.trim()) {
    const s = batch.subject.trim();
    return s.startsWith("[") && s.endsWith("]") ? s : `[${s}]`;
  }
  if (batch.entities?.locations && batch.entities.locations.length > 0) {
    return `[Location: ${batch.entities.locations[0]}]`;
  }
  if (batch.entities?.characters && batch.entities.characters.length > 0) {
    return `[Character: ${batch.entities.characters[0]}]`;
  }
  if (batch.entities?.items && batch.entities.items.length > 0) {
    return `[Item: ${batch.entities.items[0]}]`;
  }
  const match = batch.content.match(/^\[([A-Za-z0-9\s_-]+:\s*[^\]]+)\]/);
  if (match) {
    return `[${match[1]}]`;
  }
  const cleanTitle = batch.title.replace(/^\[Event[^\]]*\]/i, '').replace(/^[#\s\-*•]+/, '').trim();
  return `[Memory: ${cleanTitle.slice(0, 35) || `Batch #${batch.id}`}]`;
}

export function formatMemoryChunkForPrompt(batch: MemoryBatch): string {
  const subjectLabel = getChunkSubjectLabel(batch);
  const content = batch.content.trim();
  if (content.startsWith(subjectLabel) || /^\[[A-Za-z0-9\s_-]+:\s*[^\]]+\]/.test(content)) {
    return content;
  }
  return `${subjectLabel}\n${content}`;
}

export interface SmartMemoryContextResult {
  fullSystemPrompt: string;
  systemPromptOnly: string;
  pinnedEssentialsText: string;
  retrievedMemoriesText: string;
  activeChatMessages: Array<{ role: "user" | "model"; text: string }>;
  newUserMessage: string;
  debugLog: MemoryLookupDebugLog;
  totalBatches: number;
  activeBatches: number;
  usableInputBudget: number;
  tokensUsed: {
    system: number;
    pinned: number;
    recentChat: number;
    memories: number;
    newMessage: number;
    total: number;
  };
}

export class LorebookMemoryEngine {
  private static instance: LorebookMemoryEngine;
  private cache: Map<string, IndexedLorebookSession> = new Map();
  private maxCachedSessions: number = 6;
  private static sessionEmbeddingLocks: Map<string, Promise<void>> = new Map();

  public static getInstance(): LorebookMemoryEngine {
    if (!LorebookMemoryEngine.instance) {
      LorebookMemoryEngine.instance = new LorebookMemoryEngine();
    }
    return LorebookMemoryEngine.instance;
  }

  /**
   * Fast, synchronous, deterministic entity recognition & query expansion for BM25 term weighting.
   * Completely local, zero hallucinations, executes in < 1ms without calling secondary AI models.
   */
  public extractLocalEntitiesAndBridges(
    userQuery: string,
    recentMessages: { role: string; text: string }[] = []
  ): QueryExpansionResult {
    const extractedEntities: string[] = [];
    const expandedQueries: string[] = [];

    const query = (userQuery || "").trim();
    if (!query) {
      return { extractedEntities: [], expandedQueries: [], characterSituations: [], outdatedLoreWarnings: [] };
    }

    expandedQueries.push(query);

    // Collect recent context messages (~40,000 characters) to identify mentioned characters and items
    let contextChars = 0;
    const maxParserChars = 40000;
    const contextTexts: string[] = [];
    const rawContextMessages = Array.isArray(recentMessages) ? recentMessages : [];
    for (let i = rawContextMessages.length - 1; i >= 0; i--) {
      const text = rawContextMessages[i]?.text || "";
      if (!text) continue;
      if (contextChars + text.length > maxParserChars && contextTexts.length > 0) break;
      contextTexts.unshift(text);
      contextChars += text.length;
    }
    const contextSources = [query, ...contextTexts].join(" ");

    // Extract title + Proper noun combinations (e.g., Mas Aditya, Emma, Menara Giri Manik)
    const titleMatches = contextSources.matchAll(/\b(?:Mas|Mbak|Kak|Pak|Bu|Bang|Tuan|Nona|Proyek|Menara|Gedung|Tower|Apartemen|Pantai|Kafe|Stasiun|Bandara|Kota)\s+([A-Z][a-zA-Z0-9_\-]+(?:\s+[A-Z][a-zA-Z0-9_\-]+)*)/g);
    for (const m of titleMatches) {
      const full = m[0].trim();
      const entity = m[1].trim();
      if (!extractedEntities.includes(full)) extractedEntities.push(full);
      if (!extractedEntities.includes(entity)) extractedEntities.push(entity);
    }

    // Extract Capitalized words / names directly from user query and recent context
    const capMatches = contextSources.matchAll(/\b([A-Z][a-zA-Z0-9_\-]+(?:\s+[A-Z][a-zA-Z0-9_\-]+){0,2})\b/g);
    for (const m of capMatches) {
      const ent = m[1].trim();
      if (ent.length > 2 && !STOPWORDS.has(ent.toLowerCase()) && !extractedEntities.includes(ent)) {
        extractedEntities.push(ent);
      }
    }

    // Extract specific items/gadgets/vehicles if explicitly named
    const itemMatches = contextSources.matchAll(/\b(Pixel\s+\d+(?:\s+Pro)?(?:\s+Fold)?|iPhone\s+\d+(?:\s+Pro)?(?:\s+Max)?|Galaxy\s+(?:S\d+|Fold|Flip)|MacBook(?:\s+Pro|\s+Air)?|Vespa(?:\s+Sprint|\s+Primavera)?|Civic|NMax|Lexus|Bus|HiAce|Alphard)\b/gi);
    for (const m of itemMatches) {
      const itm = m[0].trim();
      if (!extractedEntities.includes(itm)) extractedEntities.push(itm);
    }

    // Build focused search query variations from actual entities
    for (const ent of extractedEntities.slice(0, 15)) {
      if (!expandedQueries.includes(ent)) expandedQueries.push(ent);
    }

    return {
      extractedEntities: Array.from(new Set(extractedEntities)).slice(0, 20),
      expandedQueries: Array.from(new Set(expandedQueries)).slice(0, 20),
      characterSituations: [],
      activeStorylineSummary: "",
      outdatedLoreWarnings: [],
    };
  }

  /**
   * Fast, local deterministic entity recognition & query expansion (zero secondary LLM calls).
   * Replaced Gemini Flash Lite to eliminate hallucinations, delay, and API key consumption.
   */
  public async expandQueryWithGeminiFlashLite(
    userQuery: string,
    recentMessages: { role: string; text: string }[] = [],
    _options?: { ai?: any; apiKey?: string }
  ): Promise<QueryExpansionResult> {
    return this.extractLocalEntitiesAndBridges(userQuery, recentMessages);
  }

  private pruneCache(): void {
    // Evict least-recently-used indexed sessions until the mobile memory budget is met.
    while (this.cache.size > this.maxCachedSessions) {
      let oldestKey: string | null = null;
      let oldestTime = Infinity;

      for (const [key, session] of this.cache.entries()) {
        if (session.lastAccessed < oldestTime) {
          oldestTime = session.lastAccessed;
          oldestKey = key;
        }
      }

      if (!oldestKey) break;
      this.cache.delete(oldestKey);
    }
  }

  /**
   * Builds collection statistics & temporal chronological ordering for BM25+ & Temporal Anchoring
   */
  private finalizeSessionMetadata(
    session: IndexedLorebookSession
  ): void {
    const docFrequencies = new Map<string, number>();
    let totalLength = 0;
    const allTimestamps: ParsedEventTimestamp[] = [];

    for (const b of session.batches) {
      totalLength += b.length;
      if (b.timestamp) {
        allTimestamps.push(b.timestamp);
      }
      for (const term of b.keywordFrequencies.keys()) {
        docFrequencies.set(term, (docFrequencies.get(term) || 0) + 1);
      }
    }

    session.avgBatchLength = session.batches.length > 0 ? totalLength / session.batches.length : 1000;
    session.docFrequencies = docFrequencies;
    session.allTimestamps = allTimestamps;

    // Calculate sequential day indexes across all timestamped batches
    let currentDayIdx = 1;
    let prevDateKey: string | null = null;

    for (const b of session.batches) {
      if (b.timestamp && b.timestamp.day !== undefined && b.timestamp.month !== undefined) {
        const dateKey = `${b.timestamp.day}-${b.timestamp.month}-${b.timestamp.year || 2026}`;
        if (prevDateKey !== null && prevDateKey !== dateKey) {
          currentDayIdx++;
        }
        b.timestamp.dayIndex = currentDayIdx;
        prevDateKey = dateKey;
      }
    }

    session.latestEventDayIndex = currentDayIdx;
  }

  /**
   * Parses and indexes raw lorebook string into structured memory batches.
   */
  public indexLorebookSync(
    rawLorebook: string,
    sessionId: string = "default"
  ): IndexedLorebookSession {
    const trimmed = (rawLorebook || "").trim();
    const hash = fastLorebookHash(trimmed);
    const rawLength = trimmed.length;

    if (!trimmed) {
      const emptySession: IndexedLorebookSession = {
        sessionId,
        contentHash: hash,
        rawLength: 0,
        batches: [],
        coreBatches: [],
        otherBatches: [],
        totalBatches: 0,
        lastAccessed: Date.now(),
        avgBatchLength: 1000,
        docFrequencies: new Map(),
        allTimestamps: [],
        latestEventDayIndex: 1,
      };
      this.cache.set(sessionId, emptySession);
      return emptySession;
    }

    const batches: MemoryBatch[] = [];
    let chunkCounter = 1;

    // Partition lorebook into logical segments by headers, scenario markers, or event entries
    let rawSections = trimmed.split(/(?=\n\s*(?:\#{1,6}\s+|={3,}|-{3,}|(?:[-*•]\s*)?(?:\*{1,2})?\[(?:Event|Entry|Kejadian|Peristiwa|Riwayat|Log|Tanggal|Date|Profil|Profile|Karakter|Character|Barang|Item|Inventory|Kepemilikan|Gadget|Ponsel|HP|Kendaraan|Catatan|Note|Fakta|Fact|Day|Hari|\d{1,2}[\/\-\.]\d{1,2})[^\]]*\]|Skenario:|Deskripsi:|Contoh Percakapan:|Karakter:|Aturan:|Lore:|Ringkasan:|Barang:|Barang Bawaan:|Kepemilikan:|Inventory:|Gadget:|Ponsel:|HP:|Kendaraan:|Biodata:|Profil:))/i);

    // Fallback: If section splitting didn't find headers, but text has multiple paragraphs separated by empty lines, split paragraphs
    if (rawSections.length <= 1 && trimmed.includes('\n\n')) {
      const paras = trimmed.split(/\n\s*\n/).map(p => p.trim()).filter(p => p.length > 0);
      if (paras.length > 1) {
        rawSections = paras;
      }
    }

    // If there is only 1 section and it is small (< 16KB / ~4k tokens), index as a single core batch
    if (rawSections.length <= 1 && rawLength <= 16000) {
      const firstLine = trimmed.split('\n')[0].replace(/^[#\s\-*]+/, '').slice(0, 60);
      const singleBatch: MemoryBatch = {
        id: 1,
        title: firstLine || "Core Scenario & Lore",
        content: trimmed,
        isCore: true,
        synopsis: generateSynopsis(trimmed),
        keywordFrequencies: extractKeywordFrequencies(trimmed),
        keyPhrases: extractKeyPhrases(trimmed),
        entities: extractEventEntities(trimmed),
        timestamp: parseEventTimestamp(trimmed),
        length: rawLength,
        wordCount: (trimmed.match(/\S+/g) || []).length,
      };
      
      const session: IndexedLorebookSession = {
        sessionId,
        contentHash: hash,
        rawLength,
        batches: [singleBatch],
        coreBatches: [singleBatch],
        otherBatches: [singleBatch], // Available for scoring and inspector evaluation
        totalBatches: 1,
        lastAccessed: Date.now(),
        avgBatchLength: rawLength,
        docFrequencies: new Map(),
        allTimestamps: singleBatch.timestamp ? [singleBatch.timestamp] : [],
        latestEventDayIndex: 1,
      };
      
      this.finalizeSessionMetadata(session);
      this.cache.set(sessionId, session);
      return session;
    }

    for (let sIdx = 0; sIdx < rawSections.length; sIdx++) {
      const sec = rawSections[sIdx].trim();
      if (!sec) continue;

      const eventMatch = sec.match(/\[(?:Event|Entry|Kejadian|Peristiwa|Log|Tanggal|Date)?\s*([^\]]+)\]/i);
      const eventTag = eventMatch ? eventMatch[0] : "";
      const parsedTime = parseEventTimestamp(sec);
      const entities = extractEventEntities(sec);
      const phrases = extractKeyPhrases(sec);

      // Subdivide extra-large sections (> 10,000 chars) by paragraphs
      if (sec.length > 10000) {
        const subParagraphs = sec.split(/\n\s*\n/);
        let currentSub = "";
        
        for (const p of subParagraphs) {
          if ((currentSub + "\n\n" + p).length > 8000 && currentSub) {
            const firstLine = currentSub.split('\n')[0].replace(/^[#\s\-*•]+/, '').slice(0, 70);
            const id = chunkCounter++;
            const isCore = sIdx === 0 && id <= 2;
            const content = currentSub.trim();
            const title = eventTag ? `${eventTag} ${firstLine.replace(eventTag, '').trim()}` : firstLine || `Memory Batch #${id}`;
            
            batches.push({
              id,
              title: title.slice(0, 80),
              content,
              isCore,
              synopsis: generateSynopsis(content),
              keywordFrequencies: extractKeywordFrequencies(content),
              keyPhrases: extractKeyPhrases(content),
              entities: extractEventEntities(content),
              timestamp: parseEventTimestamp(content) || parsedTime,
              length: content.length,
              wordCount: (content.match(/\S+/g) || []).length,
            });
            currentSub = p;
          } else {
            currentSub = currentSub ? currentSub + "\n\n" + p : p;
          }
        }
        
        if (currentSub.trim()) {
          const firstLine = currentSub.split('\n')[0].replace(/^[#\s\-*•]+/, '').slice(0, 70);
          const id = chunkCounter++;
          const isCore = sIdx === 0 && id <= 2;
          const content = currentSub.trim();
          const title = eventTag ? `${eventTag} ${firstLine.replace(eventTag, '').trim()}` : firstLine || `Memory Batch #${id}`;
          
          batches.push({
            id,
            title: title.slice(0, 80),
            content,
            isCore,
            synopsis: generateSynopsis(content),
            keywordFrequencies: extractKeywordFrequencies(content),
            keyPhrases: extractKeyPhrases(content),
            entities: extractEventEntities(content),
            timestamp: parseEventTimestamp(content) || parsedTime,
            length: content.length,
            wordCount: (content.match(/\S+/g) || []).length,
          });
        }
      } else {
        const firstLine = sec.split('\n')[0].replace(/^[#\s\-*•]+/, '').slice(0, 70);
        const id = chunkCounter++;
        const isCore = sIdx === 0;
        const title = eventTag ? `${eventTag} ${firstLine.replace(eventTag, '').trim()}` : firstLine || `Memory Batch #${id}`;
        
        batches.push({
          id,
          title: title.slice(0, 80),
          content: sec,
          isCore,
          synopsis: generateSynopsis(sec),
          keywordFrequencies: extractKeywordFrequencies(sec),
          keyPhrases: phrases,
          entities,
          timestamp: parsedTime,
          length: sec.length,
          wordCount: (sec.match(/\S+/g) || []).length,
        });
      }
    }

    const coreBatches = batches.filter(b => b.isCore);
    const otherBatches = batches.filter(b => !b.isCore);

    // Preserve existing vectors from previous session or globalVectorCache
    const oldSession = this.cache.get(sessionId);
    const oldVectorsByHash = new Map<string, { vector: number[]; vectorModel?: string }>();
    const oldVectorsByContent = new Map<string, { vector: number[]; vectorModel?: string }>();

    if (oldSession && oldSession.batches && oldSession.batches.length > 0) {
      for (const ob of oldSession.batches) {
        if (ob.vector && ob.vector.length > 0) {
          if (ob.contentHash) oldVectorsByHash.set(ob.contentHash, { vector: ob.vector, vectorModel: ob.vectorModel });
          oldVectorsByContent.set(ob.content.trim(), { vector: ob.vector, vectorModel: ob.vectorModel });
        }
      }
    }

    const currentModel = oldSession?.activeEmbeddingModel || "gemini-embedding-2";
    for (const b of batches) {
      const cTrim = b.content.trim();
      const ch = b.contentHash || fastLorebookHash(cTrim);
      b.contentHash = ch;

      // 1. Try old session batch vector
      const oldMatch = oldVectorsByHash.get(ch) || oldVectorsByContent.get(cTrim);
      if (oldMatch && oldMatch.vector && oldMatch.vector.length > 0) {
        b.vector = oldMatch.vector;
        b.vectorModel = oldMatch.vectorModel || currentModel;
        b.cloudVector = oldMatch.vector;
        b.localVector = oldMatch.vector;
      } else {
        // 2. Try global vector cache
        const cacheKey = `${currentModel}:::${ch}`;
        const cached = getCachedVector(cacheKey);
        if (cached && cached.vector && cached.vector.length > 0) {
          b.vector = cached.vector;
          b.vectorModel = cached.modelName || currentModel;
          b.cloudVector = cached.vector;
          b.localVector = cached.vector;
        }
      }
    }

    const indexedSession: IndexedLorebookSession = {
      sessionId,
      contentHash: hash,
      rawLength,
      batches,
      coreBatches,
      otherBatches,
      totalBatches: batches.length,
      lastAccessed: Date.now(),
      activeEmbeddingModel: oldSession?.activeEmbeddingModel || currentModel,
      avgBatchLength: 1000,
      docFrequencies: new Map(),
      allTimestamps: [],
      latestEventDayIndex: 1,
    };

    this.finalizeSessionMetadata(indexedSession);
    this.cache.set(sessionId, indexedSession);
    this.pruneCache();
    
    return indexedSession;
  }

  /**
   * Performs cloud vector embedding for session batches using Hugging Face Cloud Inference.
   */
  /**
   * Embeds all session document chunks as plain text using the specified embedding model and endpoint.
   * - Saves model name with every stored vector.
   * - If model name changes, marks all old vectors outdated and re-embeds everything.
   * - Never adds query instructions or prefixes to document chunks.
   * - Uses global vector cache to only embed new or changed chunks.
   */
  public async embedSessionBatches(
    session: IndexedLorebookSession,
    modelName: string = "gemini-embedding-2",
    endpointUrl?: string,
    apiKey?: string,
    provider?: "gemini" | "huggingface"
  ): Promise<void> {
    if (!session || !session.batches || session.batches.length === 0) return;
    const cleanModel = (modelName || "gemini-embedding-2").trim();
    const isGemini = provider === "gemini" || (!provider && (!cleanModel.includes("/") || cleanModel.toLowerCase().startsWith("gemini")));
    const activeProvider = isGemini ? "gemini" : "huggingface";

    // Deduplicate concurrent background embedding tasks on the same session & model
    const lockKey = `${session.sessionId}:::${cleanModel}`;
    const existingLock = LorebookMemoryEngine.sessionEmbeddingLocks.get(lockKey);
    if (existingLock) {
      return existingLock;
    }

    const task = (async () => {
      // Invalidate old vectors if model changed
      if (session.activeEmbeddingModel && session.activeEmbeddingModel !== cleanModel) {
        console.log(`[LOREBOOK MEMORY] (Session: ${session.sessionId}) Model changed from '${session.activeEmbeddingModel}' to '${cleanModel}'. Marking old vectors outdated.`);
        for (const b of session.batches) {
          if (b.vectorModel !== cleanModel) {
            b.vector = undefined;
            b.vectorModel = undefined;
          }
        }
      }
      session.activeEmbeddingModel = cleanModel;

      // Filter unEmbedded batches or batches with mismatched model
      const unEmbedded = session.batches.filter(b => {
        const formattedDoc = formatLorebookDocumentForEmbedding(b.content, b.title, cleanModel);
        const chunkHash = fastLorebookHash(formattedDoc.trim());
        b.contentHash = chunkHash;
        
        const cacheKey = `${cleanModel}:::${chunkHash}`;
        const cached = getCachedVector(cacheKey);
        if (cached && cached.vector && cached.vector.length > 0) {
          b.vector = cached.vector;
          b.vectorModel = cleanModel;
          b.cloudVector = cached.vector;
          return false;
        }

        if (b.vector && b.vector.length > 0 && b.vectorModel === cleanModel) {
          setCachedVector(cacheKey, {
            vector: b.vector,
            modelName: cleanModel,
            textHash: chunkHash
          });
          return false;
        }

        return !b.vector || b.vectorModel !== cleanModel;
      });

      if (unEmbedded.length === 0) {
        session.isEmbeddingCompleted = true;
        schedulePersistVectorCache();
        return;
      }

      // True Native Batching: Dynamic Token-Budget Batching (<= 12k est. tokens) for Gemini, 6 for HF
      if (isGemini) {
        if (isGeminiGlobalCooling(apiKey)) {
          return;
        }
        const batchItems = unEmbedded.map(b => ({
          batch: b,
          text: formatLorebookDocumentForEmbedding(b.content, b.title, cleanModel)
        }));
        const partitioned = partitionTextsByTokenBudget(batchItems, GEMINI_EMBEDDING_SAFE_BATCH_TOKENS, 8);
        // Incremental background indexing: embed 1 batch (<= 12k est. tokens) per pass so Free Tier 30k TPM isn't saturated alongside query embedding
        const maxBackgroundBatches = Math.min(partitioned.length, 1);
        for (let p = 0; p < maxBackgroundBatches; p++) {
          if (isGeminiGlobalCooling(apiKey)) {
            break;
          }
          const pBatch = partitioned[p];
          const slice = pBatch.items.map(it => it.batch);
          const docs = pBatch.items.map(it => it.text);
          try {
            const vectors = await computeBatchEmbeddings(docs, cleanModel, endpointUrl, apiKey, activeProvider);
            for (let j = 0; j < slice.length; j++) {
              const b = slice[j];
              const vec = vectors[j];
              if (vec && vec.length > 0) {
                b.vector = vec;
                b.vectorModel = cleanModel;
                b.cloudVector = vec;
                const cacheKey = `${cleanModel}:::${b.contentHash || fastLorebookHash(docs[j].trim())}`;
                setCachedVector(cacheKey, {
                  vector: vec,
                  modelName: cleanModel,
                  textHash: b.contentHash || fastLorebookHash(docs[j].trim())
                });
              }
            }
          } catch (err: any) {
            if (err?.status === 429) {
              console.log(`[LOREBOOK MEMORY] Gemini 30k TPM cooldown (${err?.retryAfterSec || 45}s). Background indexing paused cleanly.`);
              break;
            }
            console.log(`[LOREBOOK MEMORY] Non-fatal error embedding slice:`, err?.message || err);
          }

          if (p + 1 < maxBackgroundBatches) {
            await new Promise(r => setTimeout(r, 1000));
          }
        }
      } else {
        const batchSize = 6;
        for (let i = 0; i < unEmbedded.length; i += batchSize) {
          const slice = unEmbedded.slice(i, i + batchSize);
          const docs = slice.map(b => formatLorebookDocumentForEmbedding(b.content, b.title, cleanModel));
          try {
            const vectors = await computeBatchEmbeddings(docs, cleanModel, endpointUrl, apiKey, activeProvider);
            for (let j = 0; j < slice.length; j++) {
              const b = slice[j];
              const vec = vectors[j];
              if (vec && vec.length > 0) {
                b.vector = vec;
                b.vectorModel = cleanModel;
                b.cloudVector = vec;
                const cacheKey = `${cleanModel}:::${b.contentHash || fastLorebookHash(docs[j].trim())}`;
                setCachedVector(cacheKey, {
                  vector: vec,
                  modelName: cleanModel,
                  textHash: b.contentHash || fastLorebookHash(docs[j].trim())
                });
              }
            }
          } catch (err) {
            console.warn(`[LOREBOOK MEMORY] Non-fatal error embedding slice:`, err);
          }

          if (i + batchSize < unEmbedded.length) {
            await new Promise(r => setTimeout(r, 150));
          }
        }
      }
    })();

    LorebookMemoryEngine.sessionEmbeddingLocks.set(lockKey, task);
    try {
      await task;
    } finally {
      LorebookMemoryEngine.sessionEmbeddingLocks.delete(lockKey);
    }
  }

  /**
   * Forces a complete re-embedding of the whole lorebook session with the chosen model.
   * Completely resets previous vectors, formats each chunk using model-specific documentation best practices,
   * and embeds all chunks into vector space using Google AI Studio or Hugging Face.
   */
  public async reEmbedEntireLorebook(
    session: IndexedLorebookSession,
    modelName: string = "gemini-embedding-2",
    onProgress?: (completed: number, total: number) => void,
    apiKey?: string,
    endpointUrl?: string,
    provider?: "gemini" | "huggingface"
  ): Promise<number> {
    if (!session || !session.batches || session.batches.length === 0) return 0;
    const cleanModel = (modelName || "gemini-embedding-2").trim();
    const isGemini = provider === "gemini" || (!provider && (!cleanModel.includes("/") || cleanModel.toLowerCase().startsWith("gemini")));
    const activeProvider = isGemini ? "gemini" : "huggingface";
    session.activeEmbeddingModel = cleanModel;

    // Reset all vectors for this session
    for (const b of session.batches) {
      b.vector = undefined;
      b.vectorModel = undefined;
      b.localVector = undefined;
      b.cloudVector = undefined;
    }

    const total = session.batches.length;
    let completed = 0;

    if (isGemini) {
      // Dynamic Token-Budget Batching: <= 12k est. tokens per request to stay safely under 30k TPM Free Tier limit
      const batchItems = session.batches.map(b => ({
        batch: b,
        text: formatLorebookDocumentForEmbedding(b.content, b.title, cleanModel)
      }));
      const partitioned = partitionTextsByTokenBudget(batchItems, GEMINI_EMBEDDING_SAFE_BATCH_TOKENS, 8);
      for (let p = 0; p < partitioned.length; p++) {
        const pBatch = partitioned[p];
        const slice = pBatch.items.map(it => it.batch);
        const docs = pBatch.items.map(it => it.text);
        const vectors = await computeBatchEmbeddings(docs, cleanModel, endpointUrl, apiKey, activeProvider);

        for (let j = 0; j < slice.length; j++) {
          const b = slice[j];
          const vec = vectors[j];
          if (vec && vec.length > 0) {
            b.vector = vec;
            b.vectorModel = cleanModel;
            b.cloudVector = vec;
            b.contentHash = fastLorebookHash(docs[j].trim());
            const cacheKey = `${cleanModel}:::${b.contentHash}`;
            setCachedVector(cacheKey, {
              vector: vec,
              modelName: cleanModel,
              textHash: b.contentHash
            });
          }
        }

        completed += slice.length;
        if (onProgress) onProgress(completed, total);

        if (p + 1 < partitioned.length) {
          await new Promise(r => setTimeout(r, 1000));
        }
      }
    } else {
      const batchSize = 6;
      for (let i = 0; i < total; i += batchSize) {
        const slice = session.batches.slice(i, i + batchSize);
        const docs = slice.map(b => formatLorebookDocumentForEmbedding(b.content, b.title, cleanModel));
        const vectors = await computeBatchEmbeddings(docs, cleanModel, endpointUrl, apiKey, activeProvider);

        for (let j = 0; j < slice.length; j++) {
          const b = slice[j];
          const vec = vectors[j];
          if (vec && vec.length > 0) {
            b.vector = vec;
            b.vectorModel = cleanModel;
            b.cloudVector = vec;
            b.contentHash = fastLorebookHash(docs[j].trim());
            const cacheKey = `${cleanModel}:::${b.contentHash}`;
            setCachedVector(cacheKey, {
              vector: vec,
              modelName: cleanModel,
              textHash: b.contentHash
            });
          }
        }
        completed += slice.length;
        if (onProgress) onProgress(completed, total);

        if (i + batchSize < total) {
          await new Promise(r => setTimeout(r, 150));
        }
      }
    }
    return completed;
  }

  /**
   * Re-embeds all active indexed sessions currently cached in memory.
   */
  public async reEmbedAllSessions(
    modelName: string = "gemini-embedding-2",
    onProgress?: (completed: number, total: number) => void,
    apiKey?: string,
    endpointUrl?: string,
    provider?: "gemini" | "huggingface"
  ): Promise<number> {
    let totalUpdated = 0;
    for (const [_sessionId, session] of this.cache.entries()) {
      const count = await this.reEmbedEntireLorebook(session, modelName, onProgress, apiKey, endpointUrl, provider);
      totalUpdated += count;
    }
    return totalUpdated;
  }

  public async embedSessionBatchesCloud(
    session: IndexedLorebookSession,
    hfToken?: string,
    modelName: string = "google/embeddinggemma-300m"
  ): Promise<void> {
    return this.embedSessionBatches(session, modelName, undefined, hfToken);
  }

  /**
   * Asynchronously parses and indexes raw lorebook string into structured memory batches.
   */
  public async indexLorebookAsync(
    rawLorebook: string,
    sessionId: string = "default"
  ): Promise<IndexedLorebookSession> {
    const session = this.indexLorebookSync(rawLorebook, sessionId);
    return session;
  }

  public hasSession(sessionId: string, hash?: string): boolean {
    const session = this.cache.get(sessionId);
    if (!session) return false;
    if (hash && hash !== "0" && session.contentHash !== hash) return false;
    return true;
  }

  public getSession(sessionId: string): IndexedLorebookSession | undefined {
    const session = this.cache.get(sessionId);
    if (session) {
      session.lastAccessed = Date.now();
    }
    return session;
  }

  /**
   * Export the structured and vectored lorebook batches for a session.
   * Can be packaged into a standalone backup or bundle and re-imported later.
   */
  public exportVectoredSession(sessionId: string): {
    sessionId: string;
    model: string;
    contentHash: string;
    totalBatches: number;
    batches: Array<{
      id: number;
      title: string;
      content: string;
      isCore: boolean;
      synopsis?: string;
      keyPhrases?: string[];
      entities?: EventEntities;
      timestamp?: ParsedEventTimestamp;
      length?: number;
      wordCount?: number;
      subject?: string;
      sourceBubbleId?: string;
      contentHash?: string;
      vectorModel?: string;
      vector?: number[];
    }>;
  } | null {
    const session = this.cache.get(sessionId);
    if (!session || !session.batches || session.batches.length === 0) return null;
    return {
      sessionId: session.sessionId,
      model: session.activeEmbeddingModel || "gemini-embedding-2",
      contentHash: session.contentHash,
      totalBatches: session.batches.length,
      batches: session.batches.map(b => ({
        id: b.id,
        title: b.title,
        content: b.content,
        isCore: b.isCore,
        synopsis: b.synopsis,
        keyPhrases: b.keyPhrases,
        entities: b.entities,
        timestamp: b.timestamp,
        length: b.length,
        wordCount: b.wordCount,
        subject: b.subject,
        sourceBubbleId: b.sourceBubbleId,
        contentHash: b.contentHash,
        vectorModel: b.vectorModel,
        vector: b.vector
      }))
    };
  }

  /**
   * Hydrates an indexed lorebook session directly from an imported vectored bundle.
   * Reconstructs all BM25 stats, sets batch vectors, and loads globalVectorCache without calling API.
   */
  public hydrateVectoredSession(
    sessionId: string,
    vectoredData: {
      model?: string;
      contentHash?: string;
      batches?: Array<any>;
    }
  ): IndexedLorebookSession | null {
    if (!vectoredData || !Array.isArray(vectoredData.batches) || vectoredData.batches.length === 0) {
      return null;
    }
    const model = (vectoredData.model || "gemini-embedding-2").trim();
    const batches: MemoryBatch[] = vectoredData.batches.map((raw, idx) => {
      const content = raw.content || "";
      const contentHash = raw.contentHash || fastLorebookHash(content.trim());
      const vec = Array.isArray(raw.vector) && raw.vector.length > 0 ? l2NormalizeVector(raw.vector) : undefined;
      const b: MemoryBatch = {
        id: raw.id || (idx + 1),
        title: raw.title || `Memory Batch #${idx + 1}`,
        content,
        isCore: Boolean(raw.isCore),
        synopsis: raw.synopsis || generateSynopsis(content),
        keywordFrequencies: extractKeywordFrequencies(content),
        keyPhrases: raw.keyPhrases || extractKeyPhrases(content),
        entities: raw.entities || extractEventEntities(content),
        timestamp: raw.timestamp || parseEventTimestamp(content),
        length: content.length,
        wordCount: raw.wordCount || (content.match(/\S+/g) || []).length,
        subject: raw.subject || (raw.title?.slice(0, 45)),
        sourceBubbleId: raw.sourceBubbleId,
        contentHash,
        vector: vec,
        vectorModel: vec ? (raw.vectorModel || model) : undefined,
        cloudVector: vec,
        localVector: vec
      };

      // Populate in-memory global vector cache immediately
      if (vec && vec.length > 0) {
        const cacheKey = `${raw.vectorModel || model}:::${contentHash}`;
        setCachedVector(cacheKey, {
          vector: vec,
          modelName: raw.vectorModel || model,
          textHash: contentHash
        });
      }
      return b;
    });

    const coreBatches = batches.filter(b => b.isCore);
    const otherBatches = batches.filter(b => !b.isCore);
    const rawLength = batches.reduce((acc, b) => acc + b.length, 0);

    const indexedSession: IndexedLorebookSession = {
      sessionId,
      contentHash: vectoredData.contentHash || fastLorebookHash(batches.map(b => b.content).join("\n\n")),
      rawLength,
      batches,
      coreBatches,
      otherBatches,
      totalBatches: batches.length,
      lastAccessed: Date.now(),
      activeEmbeddingModel: model,
      avgBatchLength: batches.length > 0 ? Math.ceil(rawLength / batches.length) : 1000,
      docFrequencies: new Map(),
      allTimestamps: [],
      latestEventDayIndex: 1
    };

    this.finalizeSessionMetadata(indexedSession);
    this.cache.set(sessionId, indexedSession);
    console.log(`[LOREBOOK HYDRATE] Session '${sessionId}' hydrated with ${batches.length} batches (${batches.filter(b => b.vector).length} vectored via ${model}).`);
    return indexedSession;
  }

  public async getOrIndexSession(
    rawLorebook: string,
    sessionId: string = "default",
    options?: LorebookMemoryOptions
  ): Promise<IndexedLorebookSession> {
    const trimmed = (rawLorebook || "").trim();
    const hash = fastLorebookHash(trimmed);
    
    let existing = this.cache.get(sessionId);
    if (existing && (existing.contentHash === hash || existing.rawLength === trimmed.length)) {
      existing.lastAccessed = Date.now();
    } else {
      // Preserve any summary batches created for chat bubbles so they remain searchable across turns
      const existingSummaryBatches = existing ? existing.batches.filter(b => b.sourceBubbleId) : [];
      existing = this.indexLorebookSync(trimmed, sessionId);
      if (existingSummaryBatches.length > 0) {
        for (const sb of existingSummaryBatches) {
          if (!existing.batches.some(b => b.sourceBubbleId === sb.sourceBubbleId || b.content.trim() === sb.content.trim())) {
            sb.id = existing.totalBatches + 1;
            existing.batches.push(sb);
            existing.otherBatches.push(sb);
            existing.totalBatches = existing.batches.length;
          }
        }
        this.finalizeSessionMetadata(existing);
      }
    }

    const provider = options?.embeddingProvider || (options?.embeddingModel?.startsWith("gemini") ? "gemini" : (options?.embeddingModel?.includes("/") ? "huggingface" : "gemini"));
    const isGemini = provider === "gemini";
    const modelName = (
      isGemini
        ? (options?.geminiEmbeddingModel || options?.embeddingModel || "gemini-embedding-2")
        : (options?.embeddingModel || options?.huggingfaceModel || "google/embeddinggemma-300m")
    ).trim();
    const endpointUrl = options?.embeddingEndpoint || "";
    const apiKey = isGemini
      ? mergeApiKeyStrings(options?.apiKey, options?.geminiApiKey, options?.geminiEmbeddingApiKey, options?.embeddingApiKey)
      : (options?.embeddingApiKey || options?.huggingfaceApiKey || "");

    const currentKeyFp = isGemini ? getKeyPoolFingerprint(apiKey) : "hf";
    if (existing.lastApiKeyFingerprint && existing.lastApiKeyFingerprint !== currentKeyFp) {
      existing.lastEmbeddingAttempt = 0;
    }
    existing.lastApiKeyFingerprint = currentKeyFp;

    // Embed chunks in background / ensure vectors (cooldown guarded inside hybridSearch / here)
    const now = Date.now();
    const minCooldownMs = 180000;
    const canAttemptEmbed = !existing.lastEmbeddingAttempt || (now - existing.lastEmbeddingAttempt > minCooldownMs);
    const hasMissingVectors = existing.batches.some(b => !b.vector || b.vectorModel !== modelName);
    if (hasMissingVectors && canAttemptEmbed) {
      existing.lastEmbeddingAttempt = now;
      this.embedSessionBatches(existing, modelName, endpointUrl, apiKey, isGemini ? "gemini" : "huggingface").catch(() => {});
    }

    return existing;
  }

  /**
   * Incremental Summary Update
   */
  public appendSummaryIncrementally(
    sessionId: string,
    newSummaryEntry: string,
    fullUpdatedLorebook?: string
  ): IndexedLorebookSession {
    const trimmedEntry = (newSummaryEntry || "").trim();
    let session = this.cache.get(sessionId);

    if (!session) {
      if (fullUpdatedLorebook) {
        const trimmedFull = fullUpdatedLorebook.trim();
        const hash = fastLorebookHash(trimmedFull);
        const newBatch: MemoryBatch = {
          id: 1,
          title: "Lorebook Base",
          content: trimmedFull,
          isCore: true,
          synopsis: generateSynopsis(trimmedFull),
          keywordFrequencies: extractKeywordFrequencies(trimmedFull),
          keyPhrases: extractKeyPhrases(trimmedFull),
          entities: extractEventEntities(trimmedFull),
          timestamp: parseEventTimestamp(trimmedFull),
          length: trimmedFull.length,
          wordCount: (trimmedFull.match(/\S+/g) || []).length,
        };
        session = {
          sessionId,
          contentHash: hash,
          rawLength: trimmedFull.length,
          batches: [newBatch],
          coreBatches: [newBatch],
          otherBatches: [],
          totalBatches: 1,
          lastAccessed: Date.now(),
          avgBatchLength: trimmedFull.length,
          docFrequencies: new Map(),
          allTimestamps: newBatch.timestamp ? [newBatch.timestamp] : [],
          latestEventDayIndex: 1,
        };
        this.finalizeSessionMetadata(session);
        this.cache.set(sessionId, session);
      }
      return session!;
    }

    if (!trimmedEntry) {
      session.lastAccessed = Date.now();
      return session;
    }

    const newId = session.totalBatches + 1;
    const firstLine = trimmedEntry.split('\n')[0].replace(/^[#\s\-*]+/, '').slice(0, 60);
    const parsedTime = parseEventTimestamp(trimmedEntry);
    
    const newBatch: MemoryBatch = {
      id: newId,
      title: firstLine || `Event #${newId}`,
      content: trimmedEntry,
      isCore: false,
      synopsis: generateSynopsis(trimmedEntry),
      keywordFrequencies: extractKeywordFrequencies(trimmedEntry),
      keyPhrases: extractKeyPhrases(trimmedEntry),
      entities: extractEventEntities(trimmedEntry),
      timestamp: parsedTime,
      length: trimmedEntry.length,
      wordCount: (trimmedEntry.match(/\S+/g) || []).length,
    };

    session.batches.push(newBatch);
    session.otherBatches.push(newBatch);
    session.totalBatches = session.batches.length;
    session.rawLength += trimmedEntry.length;
    session.lastAccessed = Date.now();

    this.finalizeSessionMetadata(session);
    
    if (fullUpdatedLorebook) {
      session.contentHash = fastLorebookHash(fullUpdatedLorebook.trim());
      session.rawLength = fullUpdatedLorebook.trim().length;
    } else {
      session.contentHash = fastLorebookHash(`${session.contentHash}_${newId}`);
    }

    return session;
  }

  /**
   * Automatically turns a chat bubble summary into a searchable chunk,
   * prefixes it with main character, place, or item names so it is easy to find,
   * embeds it as plain text with no instruction, adds it to the BM25 index,
   * and associates sourceBubbleId.
   */
  public async addOrUpdateSummaryChunk(
    sessionId: string,
    params: {
      sourceBubbleId: string;
      summaryText: string;
      timestamp?: string;
      characterName?: string;
      mainEntities?: { characters?: string[]; locations?: string[]; items?: string[] };
      fullUpdatedLorebook?: string;
    },
    options?: LorebookMemoryOptions
  ): Promise<{ batch: MemoryBatch; totalBatches: number; vectorGenerated?: boolean; vectorDimension?: number; modelName?: string }> {
    let session = this.cache.get(sessionId);
    if (!session) {
      session = this.indexLorebookSync(params.fullUpdatedLorebook || "", sessionId);
    }

    const cleanSummary = (params.summaryText || "").trim();
    if (!cleanSummary) {
      throw new Error("Summary text is empty");
    }

    // Extract or build main character, place, and item names so chunk starts with them
    const extractedEnt = extractEventEntities(cleanSummary);
    const chars = Array.from(new Set([
      ...(params.mainEntities?.characters || []),
      ...(params.characterName ? [params.characterName] : []),
      ...extractedEnt.characters
    ])).filter(Boolean);

    const locs = Array.from(new Set([
      ...(params.mainEntities?.locations || []),
      ...extractedEnt.locations
    ])).filter(Boolean);

    const items = Array.from(new Set([
      ...(params.mainEntities?.items || []),
      ...extractedEnt.items
    ])).filter(Boolean);

    const headerParts: string[] = [];
    if (chars.length > 0) headerParts.push(`Character: ${chars.slice(0, 3).join(", ")}`);
    if (locs.length > 0) headerParts.push(`Location: ${locs.slice(0, 3).join(", ")}`);
    if (items.length > 0) headerParts.push(`Item: ${items.slice(0, 3).join(", ")}`);

    const headerSubject = headerParts.join(" | ") || (params.characterName ? `Character: ${params.characterName}` : "Memory Event");
    const cleanTimestamp = params.timestamp ? params.timestamp.trim() : new Date().toLocaleDateString("id-ID");
    
    // Start chunk with main character, place, or item names so it is easy to find!
    const chunkContent = `[${headerSubject}] - [Event ${cleanTimestamp}]: ${cleanSummary}`;
    const chunkHash = fastLorebookHash(chunkContent);

    // Prevent duplicate chunk if the exact same summary already exists
    const existingDuplicate = session.batches.find(b => b.contentHash === chunkHash || b.content.trim() === chunkContent);
    if (existingDuplicate) {
      existingDuplicate.sourceBubbleId = params.sourceBubbleId;
      return { 
        batch: existingDuplicate, 
        totalBatches: session.totalBatches,
        vectorGenerated: Boolean(existingDuplicate.vector && existingDuplicate.vector.length > 0),
        vectorDimension: existingDuplicate.vector?.length || 0,
        modelName: existingDuplicate.vectorModel
      };
    }

    // Check if updating an existing chunk with the same sourceBubbleId
    let targetBatch = session.batches.find(b => b.sourceBubbleId === params.sourceBubbleId);
    
    // Dynamically resolve provider, model name, and API key
    const provider = options?.embeddingProvider || (options?.embeddingModel?.startsWith("gemini") ? "gemini" : (options?.embeddingModel?.includes("/") ? "huggingface" : "gemini"));
    const isGemini = provider === "gemini";
    const modelName = (
      isGemini
        ? (options?.geminiEmbeddingModel || options?.embeddingModel || "gemini-embedding-2")
        : (options?.embeddingModel || options?.huggingfaceModel || "google/embeddinggemma-300m")
    ).trim();
    const endpointUrl = (options?.embeddingEndpoint || "").trim();
    const apiKey = (
      isGemini
        ? mergeApiKeyStrings(
            options?.apiKey,
            options?.geminiApiKey,
            options?.geminiEmbeddingApiKey,
            options?.embeddingApiKey,
            getStoredGeminiApiKey(),
            typeof process !== "undefined" ? process.env?.GEMINI_API_KEY : ""
          )
        : (options?.embeddingApiKey || options?.huggingfaceApiKey || (typeof process !== "undefined" ? process.env?.HF_TOKEN : "") || getStoredHfToken())
    ).trim();

    // Embed document with model-specific formatting (EmbeddingGemma 2: title: {title} | text: {content})
    let vec: number[] | null = null;
    const docTitle = `${headerSubject.slice(0, 45)} - [Event ${cleanTimestamp}]`;
    const docForEmbedding = formatLorebookDocumentForEmbedding(chunkContent, docTitle, modelName);
    
    // Check global vector cache to reuse vector if already computed
    const cacheKey = `${modelName}:::${chunkHash}`;
    const cached = getCachedVector(cacheKey);

    if (cached && cached.vector && cached.vector.length > 0) {
      vec = cached.vector;
    } else {
      try {
        vec = await computeEmbedding(docForEmbedding, modelName, endpointUrl, apiKey, isGemini ? "gemini" : "huggingface");
        if (vec && vec.length > 0) {
          setCachedVector(cacheKey, {
            vector: vec,
            modelName,
            textHash: chunkHash
          });
        }
      } catch (e) {
        console.warn("[AUTO-CHUNK SUMMARY] Notice while computing embedding for summary chunk:", e);
      }
    }

    if (targetBatch) {
      // Update existing chunk
      targetBatch.content = chunkContent;
      targetBatch.contentHash = chunkHash;
      targetBatch.title = `${headerSubject.slice(0, 45)} - [Event ${cleanTimestamp}]`;
      targetBatch.subject = headerSubject;
      targetBatch.synopsis = generateSynopsis(chunkContent);
      targetBatch.keywordFrequencies = extractKeywordFrequencies(chunkContent);
      targetBatch.keyPhrases = extractKeyPhrases(chunkContent);
      targetBatch.entities = extractEventEntities(chunkContent);
      targetBatch.length = chunkContent.length;
      targetBatch.wordCount = (chunkContent.match(/\S+/g) || []).length;
      if (vec && vec.length > 0) {
        targetBatch.vector = vec;
        targetBatch.vectorModel = modelName;
        targetBatch.cloudVector = vec;
        targetBatch.localVector = vec;
        if (!session.activeEmbeddingModel) {
          session.activeEmbeddingModel = modelName;
        }
      }
    } else {
      // Create new chunk batch
      const newId = session.totalBatches + 1;
      targetBatch = {
        id: newId,
        title: `${headerSubject.slice(0, 45)} - [Event ${cleanTimestamp}]`,
        content: chunkContent,
        isCore: false,
        synopsis: generateSynopsis(chunkContent),
        keywordFrequencies: extractKeywordFrequencies(chunkContent),
        keyPhrases: extractKeyPhrases(chunkContent),
        entities: extractEventEntities(chunkContent),
        timestamp: parseEventTimestamp(chunkContent),
        length: chunkContent.length,
        wordCount: (chunkContent.match(/\S+/g) || []).length,
        sourceBubbleId: params.sourceBubbleId,
        subject: headerSubject,
        contentHash: chunkHash,
        vector: (vec && vec.length > 0) ? vec : undefined,
        vectorModel: (vec && vec.length > 0) ? modelName : undefined,
        cloudVector: (vec && vec.length > 0) ? vec : undefined,
        localVector: (vec && vec.length > 0) ? vec : undefined,
      };
      if (vec && vec.length > 0 && !session.activeEmbeddingModel) {
        session.activeEmbeddingModel = modelName;
      }
      session.batches.push(targetBatch);
      session.otherBatches.push(targetBatch);
      session.totalBatches = session.batches.length;
    }

    this.finalizeSessionMetadata(session);
    if (params.fullUpdatedLorebook && params.fullUpdatedLorebook.trim()) {
      session.contentHash = fastLorebookHash(params.fullUpdatedLorebook.trim());
      session.rawLength = params.fullUpdatedLorebook.trim().length;
    } else {
      session.contentHash = fastLorebookHash(`${session.contentHash}_${params.sourceBubbleId}`);
    }
    session.lastAccessed = Date.now();
    const vectorGenerated = Boolean(vec && vec.length > 0);
    console.log(`[AUTO-CHUNK SUMMARY] Session ${sessionId} -> chunk saved for bubble '${params.sourceBubbleId}'. Total batches: ${session.totalBatches}, Vectored: ${vectorGenerated} (${vec?.length || 0}d via ${modelName})`);
    return { 
      batch: targetBatch, 
      totalBatches: session.totalBatches,
      vectorGenerated,
      vectorDimension: vec?.length || 0,
      modelName
    };
  }

  /**
   * Removes a summary chunk from both BM25 and vector indexes when its source bubble or summary is deleted.
   */
  public removeSummaryChunk(sessionId: string, sourceBubbleId: string): boolean {
    const session = this.cache.get(sessionId);
    if (!session || !sourceBubbleId) return false;

    const initialLen = session.batches.length;
    session.batches = session.batches.filter(b => b.sourceBubbleId !== sourceBubbleId);
    session.otherBatches = session.otherBatches.filter(b => b.sourceBubbleId !== sourceBubbleId);
    session.totalBatches = session.batches.length;

    if (session.batches.length !== initialLen) {
      this.finalizeSessionMetadata(session);
      session.contentHash = fastLorebookHash(`${session.contentHash}_del_${sourceBubbleId}`);
      session.lastAccessed = Date.now();
      console.log(`[LOREBOOK MEMORY] Removed summary chunk for bubble '${sourceBubbleId}'. Total batches now: ${session.totalBatches}`);
      return true;
    }
    return false;
  }

  /**
   * Evaluates the contextual dialogue to extract queries, temporal anchors, and callback intents
   */
  private analyzeDialogueContext(
    userQuery: string,
    recentMessages: { role: string; text: string }[] = [],
    queryExpansion?: QueryExpansionResult
  ): {
    searchTerms: Map<string, number>; // term -> importance weight (1.0 to 4.2)
    queryPhrases: string[];
    isCallback: boolean;
    temporalCues: {
      isYesterday: boolean;
      isLastNight: boolean;
      isEarlierToday: boolean;
      isDaysAgo: boolean;
      isPastOrigins: boolean;
      explicitDate?: { day: number; month?: number };
    };
    thematicCues: string[];
    detectedEntities: string[];
    isItemOrOwnershipQuery: boolean;
    isFactOrBioQuery: boolean;
    vehicleSpatialStatus: VehicleSpatialStatus;
    characterSituations: CharacterSituation[];
    activeStorylineSummary: string;
    outdatedLoreWarnings: string[];
    queriedItemCategories: Array<"phone" | "computer" | "vehicle" | "audio" | "accessory" | "clothing" | "general">;
    queriedAttributes: string[];
    lastUserText: string;
    queryExpansion?: QueryExpansionResult;
  } {
    const searchTerms = new Map<string, number>();
    const queryPhrases: string[] = [];
    const thematicCues: string[] = [];
    const detectedEntities: string[] = [];

    const lastUserText = userQuery || "";
    const lastModelText = recentMessages.filter(m => m.role === "model").slice(-1)[0]?.text || "";
    
    // Combine full active chat context text for comprehensive callback, temporal, and entity detection
    const allActiveContextTexts = recentMessages.map(m => m.text || "");
    const combinedRecent = `${lastUserText} ${lastModelText} ${allActiveContextTexts.join(" ")}`.toLowerCase();

    // 1. Detect Callback Intent & Retrospective Triggers across active chat context
    const isCallback = /\b(ingat(?:kah)?|inget|kenang(?:an)?|waktu itu|kala itu|tempo hari|dulu(?:nya)?|pernah|peristiwa|kejadian|pernahkah|masih ingat|janji(?:mu|ku|nya|an)?|rahasia|waktu kita|saat kita|ingat gak|ingat tidak|ingatkah kamu|cerita tentang|remember|recall|back then|that time|past event|earlier|yesterday)\b/i.test(combinedRecent);

    // 2. Detect Temporal Intent
    const temporalCues = {
      isYesterday: /\b(kemarin|yesterday|semalam)\b/i.test(combinedRecent),
      isLastNight: /\b(tadi malam|semalam|kemarin malam|last night)\b/i.test(combinedRecent),
      isEarlierToday: /\b(tadi|tadi siang|tadi sore|tadi pagi|earlier today)\b/i.test(combinedRecent),
      isDaysAgo: /\b(dua hari lalu|beberapa hari lalu|minggu lalu|days ago|last week)\b/i.test(combinedRecent),
      isPastOrigins: /\b(dulu|waktu pertama|awal mula|pertama kali|jaman dulu|masa lalu)\b/i.test(combinedRecent),
      explicitDate: undefined as { day: number; month?: number } | undefined,
    };

    const explicitDateMatch = combinedRecent.match(/\b(\d{1,2})[\/\-\.](\d{1,2})\b/) || 
      combinedRecent.match(/\b(\d{1,2})\s+(januari|februari|maret|april|mei|juni|juli|agustus|september|oktober|november|desember|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\b/i);

    if (explicitDateMatch) {
      const day = parseInt(explicitDateMatch[1], 10);
      let month: number | undefined = undefined;
      if (explicitDateMatch[2]) {
        if (/^\d+$/.test(explicitDateMatch[2])) {
          month = parseInt(explicitDateMatch[2], 10);
        } else {
          month = INDO_MONTHS[explicitDateMatch[2].toLowerCase()];
        }
      }
      if (day >= 1 && day <= 31) {
        temporalCues.explicitDate = { day, month };
      }
    }

    // 3. Extract Terms with Layered Recency Weighting across the active chat history context
    const addTokens = (text: string, weight: number) => {
      if (!text) return;
      const words = text.toLowerCase().match(/[\p{L}\p{N}_]{3,}/gu) || [];
      for (const w of words) {
        if (STOPWORDS.has(w)) continue;
        const curr = searchTerms.get(w) || 0;
        searchTerms.set(w, Math.max(curr, weight));
      }

      // Extract 2-gram phrases
      const cleanWords = words.filter(w => !STOPWORDS.has(w));
      for (let i = 0; i < cleanWords.length - 1; i++) {
        const phrase = `${cleanWords[i]} ${cleanWords[i + 1]}`;
        if (!queryPhrases.includes(phrase) && queryPhrases.length < 30) {
          queryPhrases.push(phrase);
        }
      }
    };

    // Primary priority: latest user query (3.5) and immediate model reply (2.2)
    addTokens(lastUserText, 3.5);
    addTokens(lastModelText, 2.2);

    // Isolated Query Expansion from Gemini Flash Lite: entities & implicit reasoning context bridges
    if (queryExpansion) {
      if (Array.isArray(queryExpansion.extractedEntities)) {
        for (const ent of queryExpansion.extractedEntities) {
          const trimmedEnt = (ent || "").trim();
          if (!trimmedEnt) continue;
          if (!detectedEntities.includes(trimmedEnt)) {
            detectedEntities.push(trimmedEnt);
          }
          // High boost for entity tokens
          const entWords = trimmedEnt.toLowerCase().match(/[\p{L}\p{N}_]{2,}/gu) || [];
          for (const ew of entWords) {
            if (!STOPWORDS.has(ew)) {
              searchTerms.set(ew, Math.max(searchTerms.get(ew) || 0, 4.2));
            }
          }
          if (trimmedEnt.includes(" ") && !queryPhrases.includes(trimmedEnt.toLowerCase())) {
            queryPhrases.unshift(trimmedEnt.toLowerCase());
          }
        }
      }

      if (Array.isArray(queryExpansion.expandedQueries)) {
        for (const eq of queryExpansion.expandedQueries) {
          const trimmedEq = (eq || "").trim();
          if (!trimmedEq) continue;
          addTokens(trimmedEq, 3.0);
          if (trimmedEq.includes(" ") && !queryPhrases.includes(trimmedEq.toLowerCase()) && queryPhrases.length < 50) {
            queryPhrases.push(trimmedEq.toLowerCase());
          }
        }
      }
    }

    // Contextual priority: messages within the active conversation history with gentle recency decay
    const activeLen = recentMessages.length;
    recentMessages.forEach((msg, idx) => {
      const distance = activeLen - 1 - idx;
      const recencyWeight = Math.max(1.0, 1.8 - distance * 0.08);
      addTokens(msg.text || "", recencyWeight);
    });

    // 4. Roleplay Event Themes from Query & Active Context
    if (/\b(cium|peluk|sayang|cinta|mesra|kencan|romantis|pelukan|ciuman)\b/i.test(combinedRecent)) thematicCues.push("romance");
    if (/\b(marah|tengkar|tampar|teriak|debat|kecewa|tangis|menangis|air mata|benci|putus)\b/i.test(combinedRecent)) thematicCues.push("conflict");
    if (/\b(janji|berjanji|sumpah|sepakat|komitmen)\b/i.test(combinedRecent)) thematicCues.push("promise");
    if (/\b(rahasia|mengaku|jujur|membongkar|ketahuan|pengakuan)\b/i.test(combinedRecent)) thematicCues.push("secret_revelation");
    if (/\b(sakit|luka|darah|pingsan|rumah sakit|obat)\b/i.test(combinedRecent)) thematicCues.push("crisis_injury");
    if (/\b(pergi|stasiun|bandara|liburan|mudik|jalan-jalan)\b/i.test(combinedRecent)) thematicCues.push("travel");

    // 5. Extract Entities mentioned in User Message & Active Context (character names, locations)
    const entitySources = [lastUserText, ...recentMessages.map(m => m.text || "")].join(" ");
    const charMatches = entitySources.matchAll(/\b(?:Mas|Mbak|Kak|Pak|Bu|Bang|Tuan|Nona)\s+([A-Z][a-z0-9_]+)/g);
    for (const m of charMatches) {
      const name = m[0].trim();
      if (!detectedEntities.includes(name)) detectedEntities.push(name);
    }

    const locMatches = entitySources.matchAll(/\b(?:di|ke|dari|pantai|stasiun|bandara|kafe|hotel|restoran|taman|vila)\s+([A-Z][a-z0-9_]+)/g);
    for (const m of locMatches) {
      const loc = m[1].trim();
      if (!detectedEntities.includes(loc)) detectedEntities.push(loc);
    }

    // 6. Detect Item, Gadget, Vehicle, and Ownership Queries
    const itemQueryRegex = /\b(hp|ponsel|handphone|smartphone|gadget|telepon|gawai|laptop|komputer|pc|macbook|ipad|tablet|kamera|earphone|headphone|airpods|tws|jam|arloji|kacamata|mobil|motor|kendaraan|sepeda|vespa|helm|tas|ransel|dompet|baju|pakaian|kaos|kemeja|jaket|hoodie|celana|sepatu|cincin|kalung|gelang|kado|hadiah|barang|milik|punya|kepemilikan|bawaan|bawa|pakai|gunakan|merek|merk|warna|tipe|model|spek|spesifikasi|pixel|iphone|galaxy)\b/i;

    const askingOwnershipAction = /\b(pakai|menggunakan|bawa|membawa|punya|memiliki|beli|membeli|koleksi|lihat|pinjam|tunjukkin)\s+(?:apa|yang\s+mana|merk|merek|tipe|model|warna|hp|ponsel|barang)?\b/i.test(lastUserText) ||
      /\b(?:apa|mana|gimana|seperti\s+apa)\s+(?:hp|ponsel|smartphone|laptop|mobil|motor|kendaraan|tas|baju|jam|warna|merk|tipe|model|spek)\b/i.test(lastUserText) ||
      /\b(what|which)\s+(?:phone|cellphone|smartphone|gadget|laptop|car|vehicle|motorcycle|brand|color|model|specs)\b/i.test(lastUserText) ||
      /\b(?:do\s+you\s+(?:have|own|use|carry|wear))\b/i.test(lastUserText);

    const isItemOrOwnershipQuery = askingOwnershipAction || itemQueryRegex.test(lastUserText);

    const queriedItemCategories: Array<"phone" | "computer" | "vehicle" | "audio" | "accessory" | "clothing" | "general"> = [];
    if (/\b(hp|ponsel|handphone|smartphone|phone|telepon|gawai|pixel|iphone|galaxy|fold|flip)\b/i.test(combinedRecent)) queriedItemCategories.push("phone");
    if (/\b(mobil|motor|kendaraan|sepeda|vespa|civic|nmax|mobilnya|motornya)\b/i.test(combinedRecent)) queriedItemCategories.push("vehicle");
    if (/\b(laptop|macbook|komputer|pc|ipad|tablet)\b/i.test(combinedRecent)) queriedItemCategories.push("computer");
    if (/\b(jam|arloji|kacamata|cincin|kalung|gelang)\b/i.test(combinedRecent)) queriedItemCategories.push("accessory");
    if (/\b(baju|pakaian|jaket|hoodie|celana|sepatu|tas|dompet)\b/i.test(combinedRecent)) queriedItemCategories.push("clothing");
    if (queriedItemCategories.length === 0 && isItemOrOwnershipQuery) queriedItemCategories.push("general");

    const queriedAttributes: string[] = [];
    if (/\b(warna|color|colour)\b/i.test(combinedRecent)) queriedAttributes.push("color");
    if (/\b(merk|merek|brand|tipe|type|model|spek|spesifikasi|specs)\b/i.test(combinedRecent)) queriedAttributes.push("brand_model");
    if (/\b(nama|name|siapa|who)\b/i.test(combinedRecent)) queriedAttributes.push("name");
    if (/\b(dimana|di\s+mana|tempat|lokasi|where|alamat)\b/i.test(combinedRecent)) queriedAttributes.push("location");
    // 7. Detect Biographical, Identity, & Relationship Queries
    const isFactOrBioQuery = /\b(siapa\s+nama|nama\s+(?:lengkap|kamu|sahabat|pacar|teman|orang\s+tua|ayah|ibu)|tinggal\s+di|rumah\s+kamu|alamat|tempat\s+tinggal|kerja\s+di|pekerjaan|kantor|profesi|umur|usia|lahir|ulang\s+tahun|hobi|kesukaan|keluarga)\b/i.test(combinedRecent) ||
      /\b(who\s+are\s+you|what\s+is\s+your\s+name|where\s+do\s+you\s+live|what\s+is\s+your\s+job|what\s+do\s+you\s+do)\b/i.test(combinedRecent);

    // 8. Real-time Vehicle Proximity & Spatial Accessibility Tracker
    const vehicleSpatialStatus = extractVehicleSpatialContinuity(lastUserText, recentMessages);

    // 9. Character Situational & Narrative Continuity Integration
    const characterSituations: CharacterSituation[] = queryExpansion?.characterSituations || [];
    const activeStorylineSummary: string = queryExpansion?.activeStorylineSummary || "";
    const outdatedLoreWarnings: string[] = queryExpansion?.outdatedLoreWarnings || [];

    for (const cs of characterSituations) {
      if (cs.characterName) {
        searchTerms.set(cs.characterName.toLowerCase(), Math.max(searchTerms.get(cs.characterName.toLowerCase()) || 0, 4.5));
        if (!detectedEntities.includes(cs.characterName)) detectedEntities.push(cs.characterName);
      }
      if (cs.currentLocation) {
        const locWords = cs.currentLocation.toLowerCase().match(/[\p{L}\p{N}_]{3,}/gu) || [];
        for (const lw of locWords) {
          if (!STOPWORDS.has(lw)) {
            searchTerms.set(lw, Math.max(searchTerms.get(lw) || 0, 4.0));
          }
        }
        if (!detectedEntities.includes(cs.currentLocation)) detectedEntities.push(cs.currentLocation);
        queryPhrases.unshift(`${cs.characterName.toLowerCase()} ${cs.currentLocation.toLowerCase()}`);
      }
      if (cs.currentActivity) {
        const actWords = cs.currentActivity.toLowerCase().match(/[\p{L}\p{N}_]{3,}/gu) || [];
        for (const aw of actWords) {
          if (!STOPWORDS.has(aw)) {
            searchTerms.set(aw, Math.max(searchTerms.get(aw) || 0, 3.8));
          }
        }
      }
    }

    // Boost specific item & vehicle search terms if an item or vehicle transit query is active
    if (isItemOrOwnershipQuery || vehicleSpatialStatus.isTransitIntent || vehicleSpatialStatus.nearbyUsableVehicles.length > 0) {
      const itemKeywordsMatch = combinedRecent.match(/\b(hp|ponsel|smartphone|pixel|iphone|galaxy|fold|mobil|motor|vespa|laptop|macbook|lexus|bus|bus\s+pribadi|private\s+bus|hiace|alphard|kendaraan|transportasi|warna|pink|merah|putih|hitam|kuning)\b/g);
      if (itemKeywordsMatch) {
        for (const kw of itemKeywordsMatch) {
          searchTerms.set(kw, Math.max(searchTerms.get(kw) || 0, 4.2));
        }
      }
      if (vehicleSpatialStatus.isTransitIntent) {
        searchTerms.set("bus", Math.max(searchTerms.get("bus") || 0, 4.5));
        searchTerms.set("pribadi", Math.max(searchTerms.get("pribadi") || 0, 4.0));
        searchTerms.set("lexus", Math.max(searchTerms.get("lexus") || 0, 4.0));
        searchTerms.set("kendaraan", Math.max(searchTerms.get("kendaraan") || 0, 4.0));
        queryPhrases.unshift("bus pribadi");
        queryPhrases.unshift("mobil lexus");
      }
    }

    return {
      searchTerms,
      queryPhrases,
      isCallback,
      temporalCues,
      thematicCues,
      detectedEntities,
      isItemOrOwnershipQuery,
      isFactOrBioQuery,
      vehicleSpatialStatus,
      characterSituations,
      activeStorylineSummary,
      outdatedLoreWarnings,
      queriedItemCategories,
      queriedAttributes,
      lastUserText,
      queryExpansion,
    };
  }

  /**
   * Scores memory batches using BM25+ Probabilistic Relevance, N-gram Phrase Matching,
   * Item & Inventory Ownership Linking, Temporal Anchoring, Entity Linking, and Conversational Sensitivity.
   */
  private scoreBatches(
    session: IndexedLorebookSession,
    contextAnalysis: ReturnType<typeof this.analyzeDialogueContext>
  ): Array<{
    batch: MemoryBatch;
    score: number;
    scoreBreakdown: {
      bm25: number;
      phraseBonus: number;
      entityBonus: number;
      implicitReasoningBonus?: number;
      temporalBonus: number;
      callbackBonus: number;
      itemBonus: number;
      bioBonus: number;
      recencyBonus: number;
    };
    matchedTerms: string[];
    matchedPhrases: string[];
    matchedEntities: string[];
    temporalRelation?: string;
  }> {
    const scored: Array<{
      batch: MemoryBatch;
      score: number;
      scoreBreakdown: any;
      matchedTerms: string[];
      matchedPhrases: string[];
      matchedEntities: string[];
      temporalRelation?: string;
    }> = [];

    const targetBatches = session.batches;
    const N = targetBatches.length || 1;
    const avgdl = session.avgBatchLength || 1000;
    const k1 = 1.4;
    const b = 0.65;

    const {
      searchTerms,
      queryPhrases,
      isCallback,
      temporalCues,
      thematicCues,
      detectedEntities,
      isItemOrOwnershipQuery,
      isFactOrBioQuery,
      queriedItemCategories,
      queriedAttributes,
      lastUserText,
    } = contextAnalysis;

    // Find the latest day index among event batches to calculate relative "kemarin" (yesterday)
    let latestDay = 1;
    for (const ob of targetBatches) {
      if (ob.timestamp?.dayIndex && ob.timestamp.dayIndex > latestDay) {
        latestDay = ob.timestamp.dayIndex;
      }
    }

    const totalBatchCount = targetBatches.length;

    for (let i = 0; i < targetBatches.length; i++) {
      const batch = targetBatches[i];
      const matchedTerms: string[] = [];
      const matchedPhrases: string[] = [];
      const matchedEntities: string[] = [];
      let temporalRelation: string | undefined = undefined;

      // 1. BM25+ Scoring with IDF
      let bm25Score = 0;
      for (const [term, queryWeight] of searchTerms.entries()) {
        const count = batch.keywordFrequencies.get(term) || 0;
        if (count > 0) {
          matchedTerms.push(term);
          const docFreq = session.docFrequencies.get(term) || 1;
          // Standard BM25 IDF
          const idf = Math.max(0.15, Math.log(1 + (N - docFreq + 0.5) / (docFreq + 0.5)));
          // Term Frequency saturation
          const tf = (count * (k1 + 1)) / (count + k1 * (1 - b + b * (batch.length / avgdl)));
          bm25Score += idf * tf * queryWeight * 2.2;
        }
      }

      // 2. Exact Multi-Word Phrase Matching
      let phraseBonus = 0;
      if (queryPhrases.length > 0 && batch.keyPhrases.length > 0) {
        const batchPhraseSet = new Set(batch.keyPhrases);
        for (const qp of queryPhrases) {
          if (batchPhraseSet.has(qp) || batch.content.toLowerCase().includes(qp)) {
            phraseBonus += 9.0;
            matchedPhrases.push(qp);
          }
        }
      }

      // 3. High-Precision Entity Recognition & Implicit Reasoning Matching
      let entityBonus = 0;
      let implicitReasoningBonus = 0;
      const lowerContent = batch.content.toLowerCase();
      const lowerTitle = batch.title.toLowerCase();

      // A. Explicit Entity Matching (proper nouns, items, titles, locations, NPCs, buildings)
      for (const ent of detectedEntities) {
        const entLower = ent.toLowerCase().trim();
        if (!entLower || entLower.length < 2) continue;

        let matched = false;
        // Exact match in Batch Title gets highest boost
        if (lowerTitle.includes(entLower)) {
          entityBonus += 25.0;
          matchedEntities.push(`Judul: ${ent}`);
          matched = true;
        } else if (lowerContent.includes(entLower)) {
          entityBonus += 16.0;
          matchedEntities.push(ent);
          matched = true;
        }

        // Check structured batch metadata
        if (
          batch.entities.characters.some(c => c.toLowerCase().includes(entLower)) ||
          batch.entities.locations.some(l => l.toLowerCase().includes(entLower)) ||
          batch.entities.items.some(it => it.toLowerCase().includes(entLower))
        ) {
          entityBonus += 18.0;
          if (!matched) matchedEntities.push(`Seksi: ${ent}`);
          matched = true;
        }
      }

      // B. Match thematic event archetypes (romance, conflict, promise, etc.)
      for (const theme of thematicCues) {
        if (batch.entities.eventTypes.includes(theme)) {
          entityBonus += 6.0;
          matchedEntities.push(`Tema: ${theme}`);
        }
      }

      // C. Deep Implicit Reasoning Context Bridges (e.g., user mentions "Giri Manik" -> subqueries bridge to "Tower Project")
      const expandedList = contextAnalysis.queryExpansion?.expandedQueries || [];
      if (expandedList.length > 0) {
        const rawUserLower = (lastUserText || "").toLowerCase().trim();
        for (const eq of expandedList) {
          const eqLower = eq.toLowerCase().trim();
          if (!eqLower || eqLower === rawUserLower || eqLower.length < 3) continue;

          if (lowerTitle.includes(eqLower)) {
            implicitReasoningBonus += 24.0;
            matchedEntities.push(`Jembatan Judul: ${eq}`);
          } else if (lowerContent.includes(eqLower)) {
            implicitReasoningBonus += 18.0;
            matchedEntities.push(`Jembatan: ${eq}`);
          } else {
            // Check multi-word bridge concept tokens
            const eqWords = eqLower.split(/\s+/).filter(w => !STOPWORDS.has(w) && w.length >= 3);
            if (eqWords.length >= 2 && eqWords.every(w => lowerContent.includes(w))) {
              implicitReasoningBonus += 14.0;
              matchedEntities.push(`Konteks Implisit: ${eq}`);
            }
          }
        }
      }

      // 4. Temporal Chronological Anchoring
      let temporalBonus = 0;
      if (batch.timestamp) {
        const bTime = batch.timestamp;

        // Check Explicit Calendar Date match (e.g. 21/08)
        if (temporalCues.explicitDate) {
          if (bTime.day === temporalCues.explicitDate.day) {
            if (!temporalCues.explicitDate.month || bTime.month === temporalCues.explicitDate.month) {
              temporalBonus += 32.0;
              temporalRelation = `Tanggal Sama (${bTime.day}/${bTime.month || ""})`;
            }
          }
        }

        // Check "Kemarin" (Yesterday) -> Batch from latestDay - 1
        if (temporalCues.isYesterday) {
          if (bTime.dayIndex !== undefined && bTime.dayIndex === latestDay - 1) {
            temporalBonus += 28.0;
            temporalRelation = "Kemarin (H-1 Linimasa)";
          } else if (i === totalBatchCount - 2 || i === totalBatchCount - 3) {
            // Fallback chronological position
            temporalBonus += 12.0;
            temporalRelation = "Peristiwa Terdahulu Dekat";
          }
        }

        // Check "Tadi Malam" (Last Night) -> Evening of latestDay - 1 or early hours of latestDay
        if (temporalCues.isLastNight) {
          if (bTime.hours !== undefined && (bTime.hours >= 19 || bTime.hours <= 4)) {
            temporalBonus += 24.0;
            temporalRelation = "Malam Hari";
          }
        }

        // Check "Tadi Siang / Tadi Sore" (Earlier Today) -> same latestDay
        if (temporalCues.isEarlierToday) {
          if (bTime.dayIndex === latestDay) {
            temporalBonus += 20.0;
            temporalRelation = "Hari yang Sama (Tadi)";
          }
        }

        // Check "Dulu / Awal Mula"
        if (temporalCues.isPastOrigins && i < 3) {
          temporalBonus += 18.0;
          temporalRelation = "Awal Mula Cerita";
        }
      }

      // 5. Item, Gadget, Vehicle & Ownership Relevance
      let itemBonus = 0;
      if (isItemOrOwnershipQuery) {
        // A. Match against extracted ownedSpecs
        if (batch.entities.ownedSpecs && batch.entities.ownedSpecs.length > 0) {
          for (const spec of batch.entities.ownedSpecs) {
            if (queriedItemCategories.includes(spec.category) || queriedItemCategories.includes("general")) {
              itemBonus += 38.0;
              matchedEntities.push(`Barang: ${spec.raw}`);
            }
            if (queriedAttributes.includes("color") && spec.color) {
              itemBonus += 26.0;
              matchedEntities.push(`Warna: ${spec.color}`);
            }
            if (spec.brand && lastUserText.toLowerCase().includes(spec.brand.toLowerCase())) {
              itemBonus += 30.0;
              matchedEntities.push(`Merek: ${spec.brand}`);
            }
          }
        }

        // B. Explicit Inventory / Ownership Headers in batch content
        if (/(?:Kepemilikan|Barang\s+Bawaan|Inventory|Gadget|Ponsel|HP|Kendaraan|Aksesoris)\s*[:=]/i.test(batch.content)) {
          itemBonus += 26.0;
          matchedEntities.push("Seksi Kepemilikan");
        }

        // C. Category content keywords
        const lowerContent = batch.content.toLowerCase();
        if (queriedItemCategories.includes("phone") && /\b(hp|ponsel|handphone|smartphone|pixel|iphone|galaxy|fold)\b/i.test(lowerContent)) {
          itemBonus += 28.0;
        }
        if (queriedItemCategories.includes("vehicle") && /\b(mobil|motor|kendaraan|vespa|civic|nmax)\b/i.test(lowerContent)) {
          itemBonus += 28.0;
        }
        if (queriedItemCategories.includes("computer") && /\b(laptop|macbook|komputer|pc|tablet|ipad)\b/i.test(lowerContent)) {
          itemBonus += 28.0;
        }
        if (queriedAttributes.includes("color") && /\b(warna\s+(?:pink|merah|putih|hitam|biru|kuning|silver|emas)|pink|merah|putih|hitam|kuning)\b/i.test(lowerContent)) {
          itemBonus += 22.0;
        }
      }

      // 6. Biographical, Fact, & Identity Query Relevance
      let bioBonus = 0;
      if (isFactOrBioQuery) {
        if (/(?:Karakter|Biodata|Profil|Pekerjaan|Tempat\s+Tinggal|Alamat|Sahabat|Teman|Usia|Umur|Skenario)\s*[:=]/i.test(batch.content) || (batch.isCore && /(?:tinggal\s+di|berusia|pekerjaan|sahabat|umur|tahun)/i.test(batch.content))) {
          bioBonus += 32.0;
          matchedEntities.push("Seksi Profil/Biodata");
        }
        for (const ent of detectedEntities) {
          if (batch.content.toLowerCase().includes(ent.toLowerCase())) {
            bioBonus += 22.0;
            if (!matchedEntities.includes(ent)) matchedEntities.push(ent);
          }
        }
      }

      // 7. Conversational Callback Sensitivity
      let callbackBonus = 0;
      if (isCallback) {
        // Boost matches on promises, secrets, or high-BM25 memories
        if (batch.entities.eventTypes.includes("promise") || batch.entities.eventTypes.includes("secret_revelation")) {
          callbackBonus += 14.0;
        }
        if (bm25Score > 3.0 || phraseBonus > 0) {
          callbackBonus += 12.0;
        }
      }

      // 8. Gentle Recency Baseline
      const recencyBonus = (batch.id / Math.max(1, session.totalBatches)) * 3.5;

      const totalScore = bm25Score + phraseBonus + entityBonus + implicitReasoningBonus + temporalBonus + callbackBonus + itemBonus + bioBonus + recencyBonus;

      // Merge and deduplicate matched records smoothly
      const uniqueMatchedTerms = Array.from(new Set(matchedTerms));
      const uniqueMatchedPhrases = Array.from(new Set(matchedPhrases));
      const uniqueMatchedEntities = Array.from(new Set(matchedEntities));

      scored.push({
        batch,
        score: totalScore,
        scoreBreakdown: {
          bm25: Math.round(bm25Score * 10) / 10,
          phraseBonus,
          entityBonus,
          implicitReasoningBonus,
          temporalBonus,
          callbackBonus,
          itemBonus,
          bioBonus,
          recencyBonus: Math.round(recencyBonus * 10) / 10,
        },
        matchedTerms: uniqueMatchedTerms,
        matchedPhrases: uniqueMatchedPhrases,
        matchedEntities: uniqueMatchedEntities,
        temporalRelation,
      });
    }

    scored.sort((a, b) => b.score - a.score);
    return scored;
  }

  public lastDebugLog: MemoryLookupDebugLog | null = null;

  /**
   * Executes Parallel Hybrid Search Engine (BM25 + Cloud Vector Search) with Reciprocal Rank Fusion (RRF).
   *
   * 1. BM25 Search runs on the raw user query across the ENTIRE lorebook (no pre-filtering).
   * 2. Vector Search runs on the formatted query ('Instruct: {instruction}\nQuery: {user query}')
   *    against normalized stored vectors of ALL chunks across the ENTIRE lorebook.
   * 3. Takes Top 30 (configurable candidateTopN) from BM25 and Top 30 from Vector Search.
   * 4. Merges candidate lists using Reciprocal Rank Fusion:
   *    RRF_score(chunk) = (weightBm25 / (k + rankBm25)) + (weightVector / (k + rankVector))
   * 5. Returns the Top 5 (configurable returnTopM) merged chunks with full debug log tracking.
   */
  public async executeHybridSearch(
    session: IndexedLorebookSession,
    rawUserQuery: string,
    contextAnalysis: ReturnType<typeof this.analyzeDialogueContext>,
    options?: LorebookMemoryOptions
  ): Promise<{
    mergedResults: Array<{
      batch: MemoryBatch;
      score: number;
      rrfScore: number;
      bm25Score: number;
      vectorSimilarity: number;
      bm25Rank?: number;
      vectorRank?: number;
      scoreBreakdown: any;
      matchedTerms: string[];
      matchedPhrases: string[];
      matchedEntities: string[];
      temporalRelation?: string;
    }>;
    debugLog: MemoryLookupDebugLog;
  }> {
    const provider = options?.embeddingProvider || (options?.embeddingModel?.startsWith("gemini") ? "gemini" : (options?.embeddingModel?.includes("/") ? "huggingface" : "gemini"));
    const isGemini = provider === "gemini";
    const modelName = (
      isGemini
        ? (options?.geminiEmbeddingModel || options?.embeddingModel || "gemini-embedding-2")
        : (options?.embeddingModel || options?.huggingfaceModel || "google/embeddinggemma-300m")
    ).trim();
    const endpointUrl = (options?.embeddingEndpoint || "").trim();
    const apiKey = (
      isGemini
        ? mergeApiKeyStrings(options?.apiKey, options?.geminiApiKey, options?.geminiEmbeddingApiKey, options?.embeddingApiKey, getStoredGeminiApiKey())
        : (options?.embeddingApiKey || options?.huggingfaceApiKey || getStoredHfToken())
    ).trim();
    
    const isGemma2 = isEmbeddingGemma2(modelName);
    const defaultInstruction = isGemma2 ? "search result" : "Given a roleplay message, retrieve past events and lore entries that are relevant to it";
    const defaultTemplate = isGemma2 ? "task: search result | query: {query}" : "Instruct: {instruction}\nQuery: {query}";

    const instruction = (options?.embeddingQueryInstruction || defaultInstruction).trim();
    const template = (options?.embeddingQueryTemplate || defaultTemplate).trim();
    const weightBm25 = typeof options?.memoryBm25Weight === "number" ? options.memoryBm25Weight : 1.0;
    const weightVector = typeof options?.memoryVectorWeight === "number" ? options.memoryVectorWeight : 1.0;
    const rrfK = typeof options?.memoryRrfK === "number" ? options.memoryRrfK : 60;
    const totalChunks = session.batches.length;
    const candidateTopN = typeof options?.candidatePoolSize === "number"
      ? Math.min(totalChunks, Math.max(1, options.candidatePoolSize))
      : (typeof options?.memoryCandidateTopN === "number" ? Math.min(totalChunks, options.memoryCandidateTopN) : Math.min(totalChunks, Math.max(50, 30)));
    const returnTopM = typeof options?.memoryReturnTopM === "number" ? options.memoryReturnTopM : 5;

    // 1. Run BM25 search on raw user query across ALL chunks (whole lorebook, no pre-filter)
    const bm25Scored = this.scoreBatches(session, contextAnalysis);
    const bm25Sorted = [...bm25Scored].sort((a, b) => b.score - a.score);
    const bm25TopCandidates = bm25Sorted.slice(0, candidateTopN);
    const bm25RankMap = new Map<number, { rank: number; score: number }>();
    bm25TopCandidates.forEach((item, idx) => {
      bm25RankMap.set(item.batch.id, { rank: idx + 1, score: item.score });
    });

    // 2. Vector Search on formatted query across ALL stored chunk vectors (whole lorebook)
    const formattedQuery = formatQueryWithInstruction(rawUserQuery, instruction, template, modelName);
    let vectorStatus: "success" | "fallback_bm25_only" | "failed" = "success";
    let vectorErrorMsg: string | undefined = undefined;
    let queryVector: number[] | null = null;

    // Trigger background document vector embedding with strict cooldown + key-pool reset
    const currentKeyFp = isGemini ? getKeyPoolFingerprint(apiKey) : "hf";
    if (session.lastApiKeyFingerprint && session.lastApiKeyFingerprint !== currentKeyFp) {
      session.lastEmbeddingAttempt = 0;
    }
    session.lastApiKeyFingerprint = currentKeyFp;
    const needsEmbed = session.batches.some(b => !b.vector || b.vectorModel !== modelName);
    const now = Date.now();
    const minCooldownMs = 180000; // 3-minute cooldown between background auto-embed attempts per session
    const canAttemptEmbed = !session.lastEmbeddingAttempt || (now - session.lastEmbeddingAttempt > minCooldownMs);
    if (needsEmbed && canAttemptEmbed && !(isGemini && isGeminiGlobalCooling(apiKey))) {
      session.lastEmbeddingAttempt = now;
      this.embedSessionBatches(session, modelName, endpointUrl, apiKey, isGemini ? "gemini" : "huggingface").catch(() => {});
    }

    const queryCacheKey = `${modelName}:::${fastLorebookHash(formattedQuery.trim())}`;
    const cachedQueryVec = getCachedQueryVector(queryCacheKey);
    if (cachedQueryVec && cachedQueryVec.length > 0) {
      queryVector = cachedQueryVec;
    } else {
      try {
        const timeoutPromise = new Promise<null>(resolve => setTimeout(() => resolve(null), 15000));
        queryVector = await Promise.race([
          computeEmbedding(formattedQuery, modelName, endpointUrl, apiKey, isGemini ? "gemini" : "huggingface"),
          timeoutPromise
        ]);

        if (queryVector && queryVector.length > 0) {
          setCachedQueryVector(queryCacheKey, queryVector);
          schedulePersistVectorCache();
        } else {
          vectorStatus = "fallback_bm25_only";
          vectorErrorMsg = isGemini
            ? (apiKey ? "Google AI Studio gemini-embedding-2 did not return a vector (fallback ke BM25)." : "Gemini API Key belum diisi di Pengaturan (fallback ke BM25).")
            : (apiKey ? "Hugging Face Cloud Inference did not return a vector." : "HF Token belum diisi di Pengaturan (fallback ke BM25).");
        }
      } catch (err: any) {
        vectorStatus = "failed";
        vectorErrorMsg = err?.message || String(err);
      }
    }

    const simMap = new Map<number, number>();
    const vectorSorted = queryVector
      ? [...session.batches].map(b => {
          const sim = (b.vector && b.vector.length > 0) ? dotProduct(queryVector, b.vector) : 0;
          simMap.set(b.id, Math.max(0, sim));
          return { batch: b, similarity: Math.max(0, sim) };
        }).sort((a, b) => b.similarity - a.similarity)
      : [];

    const vectorTopCandidates = vectorSorted.slice(0, candidateTopN);
    const vectorRankMap = new Map<number, { rank: number; similarity: number }>();
    vectorTopCandidates.forEach((item, idx) => {
      vectorRankMap.set(item.batch.id, { rank: idx + 1, similarity: item.similarity });
    });

    // 3. Reciprocal Rank Fusion (RRF) Merge
    const bm25ItemMap = new Map<number, typeof bm25Scored[0]>();
    bm25Scored.forEach(item => bm25ItemMap.set(item.batch.id, item));

    const hybridResults = session.batches.map(batch => {
      const bm25Item = bm25ItemMap.get(batch.id);
      const bData = bm25RankMap.get(batch.id);
      const vData = vectorRankMap.get(batch.id);

      const rrfBm25 = bData !== undefined ? (weightBm25 / (rrfK + bData.rank)) : 0;
      const rrfVec = vData !== undefined ? (weightVector / (rrfK + vData.rank)) : 0;
      const rrfTotal = rrfBm25 + rrfVec;

      const vecSim = vData?.similarity || simMap.get(batch.id) || 0;
      const bm25ScoreVal = bData?.score || bm25Item?.score || 0;

      // Composite scoring integrating RRF + narrative domain bonuses
      const compositeScore = (rrfTotal * 1000) +
        (bm25Item?.scoreBreakdown?.entityBonus || 0) * 0.8 +
        (bm25Item?.scoreBreakdown?.implicitReasoningBonus || 0) * 0.9 +
        (bm25Item?.scoreBreakdown?.temporalBonus || 0) * 0.6 +
        (bm25Item?.scoreBreakdown?.itemBonus || 0) * 0.7 +
        (bm25Item?.scoreBreakdown?.bioBonus || 0) * 0.7 +
        (bm25Item?.scoreBreakdown?.callbackBonus || 0) * 0.5 +
        (bm25Item?.scoreBreakdown?.recencyBonus || 0) * 0.2;

      return {
        batch,
        score: Math.round(compositeScore * 100) / 100,
        rrfScore: Math.round(rrfTotal * 10000) / 10000,
        bm25Score: Math.round(bm25ScoreVal * 100) / 100,
        vectorSimilarity: Math.round(vecSim * 1000) / 1000,
        bm25Rank: bData?.rank,
        vectorRank: vData?.rank,
        scoreBreakdown: {
          bm25: bm25Item?.scoreBreakdown?.bm25 || 0,
          phraseBonus: bm25Item?.scoreBreakdown?.phraseBonus || 0,
          entityBonus: bm25Item?.scoreBreakdown?.entityBonus || 0,
          implicitReasoningBonus: bm25Item?.scoreBreakdown?.implicitReasoningBonus || 0,
          temporalBonus: bm25Item?.scoreBreakdown?.temporalBonus || 0,
          callbackBonus: bm25Item?.scoreBreakdown?.callbackBonus || 0,
          itemBonus: bm25Item?.scoreBreakdown?.itemBonus || 0,
          bioBonus: bm25Item?.scoreBreakdown?.bioBonus || 0,
          recencyBonus: bm25Item?.scoreBreakdown?.recencyBonus || 0,
          localVectorSim: 0,
          geminiVectorSim: vecSim,
          rrfScore: rrfTotal,
          bm25Rank: bData?.rank || 999,
          localVectorRank: 0,
          geminiVectorRank: vData?.rank || 999,
        },
        matchedTerms: bm25Item?.matchedTerms || [],
        matchedPhrases: bm25Item?.matchedPhrases || [],
        matchedEntities: bm25Item?.matchedEntities || [],
        temporalRelation: bm25Item?.temporalRelation,
      };
    });

    const sortedMerged = hybridResults.sort((a, b) => b.score - a.score);

    // 4. Construct Debug Log
    const debugLog: MemoryLookupDebugLog = {
      timestamp: new Date().toISOString(),
      sessionId: session.sessionId,
      rawUserQuery,
      instructionUsed: instruction,
      templateUsed: template,
      formattedQuery,
      embeddingModel: modelName,
      embeddingEndpoint: endpointUrl,
      vectorSearchStatus: vectorStatus,
      vectorSearchError: vectorErrorMsg,
      bm25TopResults: bm25TopCandidates.map((item, idx) => ({
        rank: idx + 1,
        chunkId: item.batch.id,
        title: item.batch.title,
        score: Math.round(item.score * 100) / 100,
        preview: item.batch.content.slice(0, 100).replace(/\s+/g, " ") + (item.batch.content.length > 100 ? "..." : ""),
      })),
      vectorTopResults: vectorTopCandidates.map((item, idx) => ({
        rank: idx + 1,
        chunkId: item.batch.id,
        title: item.batch.title,
        similarity: Math.round(item.similarity * 1000) / 1000,
        preview: item.batch.content.slice(0, 100).replace(/\s+/g, " ") + (item.batch.content.length > 100 ? "..." : ""),
      })),
      finalMergedResults: sortedMerged.slice(0, Math.max(returnTopM, candidateTopN)).map((item, idx) => ({
        finalRank: idx + 1,
        chunkId: item.batch.id,
        title: item.batch.title,
        subject: getChunkSubjectLabel(item.batch),
        tokens: estimateTokenCount(item.batch.content),
        rrfScore: item.rrfScore,
        bm25Rank: item.bm25Rank,
        vectorRank: item.vectorRank,
        bm25Score: item.bm25Score,
        vectorSimilarity: item.vectorSimilarity,
        preview: item.batch.content.slice(0, 100).replace(/\s+/g, " ") + (item.batch.content.length > 100 ? "..." : ""),
      })),
    };

    this.lastDebugLog = debugLog;

    // Log clean formatted summary to console
    console.log(`\n==================== [SMART MEMORY HYBRID SEARCH DEBUG] ====================`);
    console.log(`[Time] ${debugLog.timestamp} | Session: ${debugLog.sessionId}`);
    console.log(`[Raw Query]: "${debugLog.rawUserQuery}"`);
    console.log(`[Instruction]: "${debugLog.instructionUsed}"`);
    console.log(`[Formatted Query]:\n${debugLog.formattedQuery}`);
    console.log(`[Model]: ${debugLog.embeddingModel} | Status: ${debugLog.vectorSearchStatus}${debugLog.vectorSearchError ? ` (${debugLog.vectorSearchError})` : ""}`);
    console.log(`--- BM25 Top Results (${debugLog.bm25TopResults.length} candidates, showing top 5) ---`);
    debugLog.bm25TopResults.slice(0, 5).forEach(r => console.log(`  ${r.rank}. [Chunk #${r.chunkId}] "${r.title}" | Score: ${r.score} | Prev: ${r.preview}`));
    console.log(`--- Vector Top Results (${debugLog.vectorTopResults.length} candidates, showing top 5) ---`);
    if (debugLog.vectorTopResults.length > 0) {
      debugLog.vectorTopResults.slice(0, 5).forEach(r => console.log(`  ${r.rank}. [Chunk #${r.chunkId}] "${r.title}" | Sim: ${r.similarity} | Prev: ${r.preview}`));
    } else {
      console.log(`  (None / Falling back to BM25)`);
    }
    console.log(`--- Final Merged RRF Top ${returnTopM} Results (k=${rrfK}, w_bm25=${weightBm25}, w_vec=${weightVector}) ---`);
    debugLog.finalMergedResults.forEach(r => {
      console.log(`  ${r.finalRank}. [Chunk #${r.chunkId}] "${r.title}" | RRF: ${r.rrfScore} | BM25 Rank: ${r.bm25Rank ?? "-"} (score: ${r.bm25Score ?? "-"}) | Vec Rank: ${r.vectorRank ?? "-"} (sim: ${r.vectorSimilarity ?? "-"})`);
    });
    console.log(`============================================================================\n`);

    return { mergedResults: sortedMerged, debugLog };
  }

  public async executeTripleHybridSearch(
    session: IndexedLorebookSession,
    contextAnalysis: ReturnType<typeof this.analyzeDialogueContext>,
    options?: LorebookMemoryOptions
  ): Promise<any[]> {
    const { mergedResults } = await this.executeHybridSearch(
      session,
      contextAnalysis.lastUserText || "",
      contextAnalysis,
      options
    );
    return mergedResults;
  }

  /**
   * Diagnostic / Inspection Tool for UI testing of Smart Memory Lookup
   */
  public async inspectMemoryLookup(
    rawLorebook: string | undefined | null,
    userQuery: string,
    recentMessages: { role: string; text: string }[] = [],
    sessionId: string = "default",
    options?: LorebookMemoryOptions
  ): Promise<MemoryLookupInspection> {
    const trimmed = (rawLorebook || "").trim();
    let session = this.getSession(sessionId);

    if ((!session || session.totalBatches === 0) && trimmed) {
      session = this.indexLorebookSync(trimmed, sessionId);
    }

    if (!session || session.totalBatches === 0) {
      return {
        userQuery,
        detectedCallback: false,
        detectedTemporalCues: [],
        detectedItemQuery: false,
        detectedBioQuery: false,
        queriedItemCategories: [],
        queriedAttributes: [],
        extractedSearchTerms: [],
        extractedPhrases: [],
        extractedEntities: [],
        expandedQueries: [],
        activeBatchesCount: 0,
        totalBatchesCount: 0,
        rankedBatches: [],
      };
    }

    // Step 0: Fast Local Entity Recognition & Context Bridges (deterministic, zero hallucinations)
    const queryExpansion = options?.queryExpansion || this.extractLocalEntitiesAndBridges(
      userQuery,
      recentMessages
    );

    const analysis = this.analyzeDialogueContext(userQuery, recentMessages, queryExpansion);
    const { mergedResults } = await this.executeHybridSearch(session, userQuery, analysis, options);

    const temporalCuesList: string[] = [];
    if (analysis.temporalCues.isYesterday) temporalCuesList.push("Kemarin");
    if (analysis.temporalCues.isLastNight) temporalCuesList.push("Tadi Malam");
    if (analysis.temporalCues.isEarlierToday) temporalCuesList.push("Tadi");
    if (analysis.temporalCues.isPastOrigins) temporalCuesList.push("Masa Lalu / Awal");
    if (analysis.temporalCues.explicitDate) {
      temporalCuesList.push(`Tanggal ${analysis.temporalCues.explicitDate.day}/${analysis.temporalCues.explicitDate.month || ""}`);
    }

    return {
      userQuery,
      detectedCallback: analysis.isCallback,
      detectedTemporalCues: temporalCuesList,
      detectedItemQuery: analysis.isItemOrOwnershipQuery,
      detectedBioQuery: analysis.isFactOrBioQuery,
      detectedVehicleStatus: analysis.vehicleSpatialStatus,
      detectedCharacterSituations: analysis.characterSituations,
      activeStorylineSummary: analysis.activeStorylineSummary,
      outdatedLoreWarnings: analysis.outdatedLoreWarnings,
      queriedItemCategories: analysis.queriedItemCategories,
      queriedAttributes: analysis.queriedAttributes,
      extractedSearchTerms: Array.from(analysis.searchTerms.keys()).slice(0, 15),
      extractedPhrases: analysis.queryPhrases.slice(0, 10),
      extractedEntities: queryExpansion.extractedEntities,
      expandedQueries: queryExpansion.expandedQueries,
      activeBatchesCount: Math.min(mergedResults.length, options?.memoryReturnTopM || 5),
      totalBatchesCount: session.totalBatches,
      rankedBatches: mergedResults.slice(0, 15).map((item, idx) => ({
        id: item.batch.id,
        title: item.batch.title,
        score: Math.round(item.score * 10) / 10,
        scoreBreakdown: item.scoreBreakdown,
        matchedTerms: item.matchedTerms,
        matchedPhrases: item.matchedPhrases,
        matchedEntities: item.matchedEntities,
        temporalRelation: item.temporalRelation,
        isActive: idx < (options?.memoryReturnTopM || 5),
        synopsis: item.batch.synopsis,
      })),
    };
  }

  /**
   * Upgraded Smart Memory Engine: Dynamic Context Window Token-Budgeted Prompt Builder
   * 
   * Strict adherence to user specifications:
   * 1. Reads slider value fresh on every turn (never hardcodes context size).
   * 2. Usable input budget = slider value minus max AI output tokens setting.
   * 3. No safety margin. Uses the full usable budget.
   * 4. Count tokens using calibrated estimateTokenCount.
   * 5. Fill order:
   *    1. System prompt and character instructions (always included)
   *    2. Pinned essentials (always included, if present)
   *    3. User's new message (always included)
   *    4. Recent chat history: newest first, backwards, up to recentChatShare % (default 40%)
   *    5. Retrieved memories: fill ALL remaining budget with best-ranked chunks
   *    - If chat doesn't use full share, give unused tokens to memories.
   *    - If memories run out of chunks, give leftover tokens back to chat.
   *    - Never cut chunk or message in half: if next doesn't fit, skip and try next smaller one.
   * 6. Retrieval path:
   *    1. Build query from latest user message + last 1-2 messages
   *    2. BM25 on raw query text
   *    3. Simultaneously embed query with instruction & run vector search
   *    4. Both searches run on whole lorebook
   *    5. Pool size = max(50, estimated chunks that fit * 2), capped at total chunks
   *    6. Merge with Reciprocal Rank Fusion (RRF)
   *    7. Rerank merged list with existing rerank step without fixed cap
   *    8. Take chunks in rank order until memory budget is full
   *    - If lorebook is small and everything fits, include everything.
   * 7. Prompt layout (top to bottom):
   *    1. System prompt and character instructions
   *    2. Pinned essentials
   *    3. Retrieved memories, labeled "Relevant memories (canon)"
   *       Line: "These memories are canon. Use them for names, places, items, and past events. If something is not in the memories or the recent chat, do not invent it."
   *       Lowest-ranked chunk first, best-ranked chunk last.
   *       Each chunk labeled with subject, e.g. [Location: Silver Tavern].
   *       Duplicate or near-identical chunks removed before adding.
   *    4. Recent chat history (chronological)
   *    5. User's new message
   * 8. Per-turn debug log recording slider value, output reserved, usable budget, tokens per section, chunks included, final merged ranking.
   */
  public async buildSmartMemoryContext(
    rawLorebook: string | undefined | null,
    newUserMessage: string,
    rawChatMessages: Array<{ role: "user" | "model"; text: string; id?: string }> = [],
    systemPrompt: string = "",
    sessionId: string = "default",
    sliderContextTokens: number = 0,
    maxOutputTokens: number = 4096,
    recentChatSharePercent: number = 40,
    options?: LorebookMemoryOptions
  ): Promise<SmartMemoryContextResult> {
    // 1. Read slider value fresh on every turn (Never hardcode a context size)
    const rawSlider = Number(sliderContextTokens);
    const sliderValue = rawSlider > 0 ? rawSlider : 1000000;
    const outputTokensReserved = Math.max(128, Number(maxOutputTokens) || 4096);
    
    // Usable input budget = slider value minus max AI output tokens setting. No safety margin.
    const usableInputBudget = Math.max(100, sliderValue - outputTokensReserved);

    // Section 1: System prompt and character instructions (always included)
    const cleanSystemPrompt = (systemPrompt || "").trim();
    const systemTokens = cleanSystemPrompt ? estimateTokenCount(cleanSystemPrompt) : 0;

    // Load or index lorebook session
    const trimmedLorebook = (rawLorebook || "").trim();
    let session: IndexedLorebookSession | null = null;
    if (trimmedLorebook) {
      session = await this.getOrIndexSession(trimmedLorebook, sessionId, options);
    } else {
      session = this.getSession(sessionId) || null;
    }

    // Section 2: Pinned essentials (always included, if present)
    let pinnedEssentialsText = (options?.pinnedEssentials || "").trim();
    if (!pinnedEssentialsText && session && session.coreBatches && session.coreBatches.length > 0) {
      pinnedEssentialsText = session.coreBatches.map(b => b.content.trim()).join("\n\n");
    }
    const pinnedTokens = pinnedEssentialsText ? estimateTokenCount(pinnedEssentialsText) : 0;

    // Section 3: The user's new message (always included)
    const cleanNewUserMsg = (newUserMessage || "").trim();
    const newUserTokens = cleanNewUserMsg ? estimateTokenCount(cleanNewUserMsg) : 0;

    // Calculate remaining token budget after mandatory sections
    const mandatoryTokens = systemTokens + pinnedTokens + newUserTokens;
    let remainingBudget = Math.max(0, usableInputBudget - mandatoryTokens);

    // Budget distribution: Recent chat share (default 40%)
    const chatShareFrac = Math.max(0.05, Math.min(0.95, (Number(recentChatSharePercent) || 40) / 100));
    const initialChatBudget = Math.floor(remainingBudget * chatShareFrac);
    let initialMemoryBudget = remainingBudget - initialChatBudget;

    // Filter valid chat messages (exclude empty ones)
    const validHistory = rawChatMessages.filter(m => m && m.text && m.text.trim());

    // Section 4: Recent chat history: newest messages first, going backwards.
    // "Never cut a chunk or message in half. If the next one doesn't fit, skip it and try the next smaller one."
    let currentChatTokens = 0;
    const includedChatIndices = new Set<number>();

    for (let i = validHistory.length - 1; i >= 0; i--) {
      const msgText = validHistory[i].text.trim();
      const msgTokens = estimateTokenCount(msgText);
      if (currentChatTokens + msgTokens <= initialChatBudget) {
        includedChatIndices.add(i);
        currentChatTokens += msgTokens;
      }
      // If doesn't fit, skip it and try next smaller one
    }

    // "If recent chat doesn't use its full share, give the unused tokens to memories."
    const unusedChatTokens = Math.max(0, initialChatBudget - currentChatTokens);
    let effectiveMemoryBudget = initialMemoryBudget + unusedChatTokens;

    // Section 5: Retrieved lorebook memories: fill ALL the remaining budget with best-ranked chunks
    const totalChunks = session ? session.batches.length : 0;
    const avgChunkTokens = session ? Math.max(20, Math.ceil(session.avgBatchLength / 3.6)) : 80;
    const estimatedChunksThatFit = Math.ceil(effectiveMemoryBudget / avgChunkTokens);
    // Pool size = max(50, estimated chunks that fit x 2), capped at total chunks
    const candidatePoolSize = Math.min(totalChunks, Math.max(50, estimatedChunksThatFit * 2));

    // Retrieval path Step 1: Build search query from user's latest message plus last 1-2 messages
    const precedingContext = validHistory.slice(-2).map(m => m.text.trim());
    const queryParts = [...precedingContext, cleanNewUserMsg].filter(Boolean);
    const searchQuery = queryParts.join("\n").trim() || cleanNewUserMsg || "lore memory recall";

    let selectedChunks: MemoryBatch[] = [];
    const selectedChunkIds = new Set<number>();
    let currentMemoryTokens = 0;
    let initialDebugLog: MemoryLookupDebugLog | null = null;
    let rerankedBatches: Array<{
      batch: MemoryBatch;
      score: number;
      rrfScore: number;
      bm25Score: number;
      vectorSimilarity: number;
      bm25Rank?: number;
      vectorRank?: number;
      rerankScore: number;
    }> = [];

    if (session && session.batches.length > 0) {
      // Step 2 & 3: Run BM25 on raw query text and simultaneously embed query with instruction & run vector search
      // Step 4: Both searches run on whole lorebook
      const queryExpansion = options?.queryExpansion || this.extractLocalEntitiesAndBridges(
        cleanNewUserMsg,
        validHistory.slice(-4)
      );
      const analysis = this.analyzeDialogueContext(cleanNewUserMsg, validHistory.slice(-4), queryExpansion);

      const hybrid = await this.executeHybridSearch(
        session,
        searchQuery,
        analysis,
        {
          ...options,
          candidatePoolSize,
        }
      );
      initialDebugLog = hybrid.debugLog;

      // Step 6 & 7: Merge both lists with RRF and rerank with composite score (remove any fixed cap)
      rerankedBatches = hybrid.mergedResults.map(item => {
        const rerankScore =
          item.score +
          item.scoreBreakdown.entityBonus * 1.5 +
          (item.scoreBreakdown.implicitReasoningBonus || 0) * 1.8;
        return { ...item, rerankScore };
      }).sort((a, b) => b.rerankScore - a.rerankScore);

      // "If the lorebook is small and everything fits, include everything."
      const nonCoreBatches = session.otherBatches.length > 0 ? session.otherBatches : session.batches;
      const allNonCoreText = nonCoreBatches.map(b => formatMemoryChunkForPrompt(b)).join("\n\n");
      const totalNonCoreTokens = estimateTokenCount(allNonCoreText);

      if (totalNonCoreTokens <= effectiveMemoryBudget) {
        // Everything fits! Include all chunks
        for (const b of nonCoreBatches) {
          selectedChunks.push(b);
          selectedChunkIds.add(b.id);
        }
        currentMemoryTokens = totalNonCoreTokens;
      } else {
        // Step 8: Take chunks in rank order until memory budget is full
        // "Never cut a chunk or message in half. If the next one doesn't fit, skip it and try the next smaller one."
        // "Remove duplicate or near-identical chunks before adding them."
        for (const item of rerankedBatches) {
          const batch = item.batch;
          if (batch.isCore) continue; // Core rules already in pinned essentials
          if (selectedChunkIds.has(batch.id)) continue;

          // Check duplicate or near-identical
          if (isRedundantBatch(batch, selectedChunks)) {
            continue;
          }

          const chunkFormatted = formatMemoryChunkForPrompt(batch);
          const chunkTokens = estimateTokenCount(chunkFormatted);

          if (currentMemoryTokens + chunkTokens <= effectiveMemoryBudget) {
            selectedChunks.push(batch);
            selectedChunkIds.add(batch.id);
            currentMemoryTokens += chunkTokens;
          }
          // If doesn't fit, skip and try next smaller one
        }
      }
    }

    // "If memories run out of chunks, give the leftover tokens back to recent chat."
    let unusedMemoryTokens = Math.max(0, effectiveMemoryBudget - currentMemoryTokens);
    if (unusedMemoryTokens > 0) {
      for (let i = validHistory.length - 1; i >= 0; i--) {
        if (includedChatIndices.has(i)) continue;
        const msgText = validHistory[i].text.trim();
        const msgTokens = estimateTokenCount(msgText);
        if (msgTokens <= unusedMemoryTokens) {
          includedChatIndices.add(i);
          unusedMemoryTokens -= msgTokens;
          currentChatTokens += msgTokens;
        }
      }
    }

    // Assemble recent chat history in chronological order (oldest to newest)
    const activeChatMessages: Array<{ role: "user" | "model"; text: string }> = [];
    for (let i = 0; i < validHistory.length; i++) {
      if (includedChatIndices.has(i)) {
        activeChatMessages.push({
          role: validHistory[i].role,
          text: validHistory[i].text.trim()
        });
      }
    }

    // Prompt layout (top to bottom):
    // 1. System prompt and character instructions.
    // 2. Pinned essentials.
    // 3. Retrieved memories, labeled "Relevant memories (canon)".
    //    Put the lowest-ranked chunk first and the best-ranked chunk last, so the best ones sit closest to the chat.
    //    Add line above memories: "These memories are canon. Use them for names, places, items, and past events. If something is not in the memories or the recent chat, do not invent it."
    //    Label each chunk with its subject, for example [Location: Silver Tavern].
    let retrievedMemoriesText = "";
    if (selectedChunks.length > 0) {
      // Put lowest-ranked first and best-ranked last
      const reversedForPrompt = [...selectedChunks].reverse();
      const chunkTexts = reversedForPrompt.map(b => formatMemoryChunkForPrompt(b));

      retrievedMemoriesText = `Relevant memories (canon)\nThese memories are canon. Use them for names, places, items, and past events. If something is not in the memories or the recent chat, do not invent it.\n\n` + chunkTexts.join("\n\n");
    }

    // Assemble full system prompt containing sections 1, 2, and 3
    let fullSystemPrompt = cleanSystemPrompt;
    if (pinnedEssentialsText) {
      fullSystemPrompt += (fullSystemPrompt ? "\n\n" : "") + `[PINNED ESSENTIALS / ATURAN INTI & KARAKTER]:\n${pinnedEssentialsText}`;
    }
    if (retrievedMemoriesText) {
      fullSystemPrompt += (fullSystemPrompt ? "\n\n" : "") + retrievedMemoriesText;
    }

    const modelName = (options?.embeddingModel || options?.huggingfaceModel || "google/embeddinggemma-300m").trim();
    const isGemma2 = isEmbeddingGemma2(modelName);
    const defaultInstruction = isGemma2 ? "search result" : "Given a roleplay message, retrieve past events and lore entries that are relevant to it";
    const defaultTemplate = isGemma2 ? "task: search result | query: {query}" : "Instruct: {instruction}\nQuery: {query}";
    const instructionUsed = options?.embeddingQueryInstruction || defaultInstruction;
    const templateUsed = options?.embeddingQueryTemplate || defaultTemplate;

    // Construct per-turn debug log
    const finalDebugLog: MemoryLookupDebugLog = {
      timestamp: new Date().toISOString(),
      sessionId,
      rawUserQuery: searchQuery,
      instructionUsed,
      templateUsed,
      formattedQuery: formatQueryWithInstruction(
        searchQuery,
        instructionUsed,
        templateUsed,
        modelName
      ),
      embeddingModel: modelName,
      embeddingEndpoint: (options?.embeddingEndpoint || "https://router.huggingface.co/hf-inference/models/{model}").trim(),
      vectorSearchStatus: initialDebugLog?.vectorSearchStatus || "no_api_key",
      vectorSearchError: initialDebugLog?.vectorSearchError,
      sliderValue,
      outputTokensReserved,
      usableBudget: usableInputBudget,
      tokensUsed: {
        system: systemTokens,
        pinned: pinnedTokens,
        recentChat: currentChatTokens,
        memories: currentMemoryTokens,
        newMessage: newUserTokens,
        total: systemTokens + pinnedTokens + currentChatTokens + currentMemoryTokens + newUserTokens,
      },
      chunksIncludedCount: selectedChunks.length,
      totalChunksInLorebook: totalChunks,
      bm25TopResults: initialDebugLog?.bm25TopResults || [],
      vectorTopResults: initialDebugLog?.vectorTopResults || [],
      finalMergedResults: rerankedBatches.map((item, idx) => ({
        finalRank: idx + 1,
        chunkId: item.batch.id,
        title: item.batch.title,
        subject: getChunkSubjectLabel(item.batch),
        tokens: estimateTokenCount(formatMemoryChunkForPrompt(item.batch)),
        isIncluded: selectedChunkIds.has(item.batch.id),
        rrfScore: item.rrfScore,
        bm25Rank: item.bm25Rank,
        vectorRank: item.vectorRank,
        bm25Score: item.bm25Score,
        vectorSimilarity: item.vectorSimilarity,
        preview: item.batch.content.slice(0, 100).replace(/\s+/g, " ") + (item.batch.content.length > 100 ? "..." : ""),
      })),
    };

    this.lastDebugLog = finalDebugLog;

    console.log(`\n[SMART MEMORY ENGINE] Per-Turn Token Budget (Session: ${sessionId})`);
    console.log(`  Slider: ${sliderValue} | Output Reserved: ${outputTokensReserved} | Usable Budget: ${usableInputBudget}`);
    console.log(`  Tokens: System=${systemTokens}, Pinned=${pinnedTokens}, Chat=${currentChatTokens}, Memories=${currentMemoryTokens}, NewUser=${newUserTokens} (Total: ${finalDebugLog.tokensUsed.total}/${usableInputBudget})`);
    console.log(`  Chunks: ${selectedChunks.length}/${totalChunks} included`);

    return {
      fullSystemPrompt,
      systemPromptOnly: cleanSystemPrompt,
      pinnedEssentialsText,
      retrievedMemoriesText,
      activeChatMessages,
      newUserMessage: cleanNewUserMsg,
      debugLog: finalDebugLog,
      totalBatches: totalChunks,
      activeBatches: selectedChunks.length,
      usableInputBudget,
      tokensUsed: finalDebugLog.tokensUsed,
    };
  }

  /**
   * Ultra-Smart Relevance Scoring & Roleplay Narrative Prompt Assembly
   * 
   * Assembles core scenario + prioritized recent events + highly relevant flashback/callback
   * batches into a coherent, deeply contextual prompt that guides the LLM to recall past events
   * with vivid fidelity, correct temporal pronouns ("kemarin" vs "tadi"), and narrative continuity.
   */
  public async compileBatchedContext(
    rawLorebook: string | undefined | null,
    userQuery: string,
    recentMessages: { role: string; text: string }[] = [],
    sessionId: string = "default",
    maxBudgetChars: number = 550000,
    options?: LorebookMemoryOptions
  ): Promise<{ compiledLorebook: string; totalBatches: number; activeBatches: number }> {
    const trimmed = (rawLorebook || "").trim();
    let session: IndexedLorebookSession | null = null;

    if (trimmed) {
      session = await this.getOrIndexSession(trimmed, sessionId, options);
    } else {
      session = this.getSession(sessionId) || null;
    }

    if (!session || session.totalBatches === 0) {
      if (trimmed) {
        return {
          compiledLorebook: `[LOREBOOK / MEMORI LATAR BELAKANG]:\n${trimmed}`,
          totalBatches: 1,
          activeBatches: 1,
        };
      }
      return { compiledLorebook: "", totalBatches: 0, activeBatches: 0 };
    }

    if (session.totalBatches <= 1) {
      const content = session.batches[0]?.content || trimmed;
      return {
        compiledLorebook: `[LOREBOOK / MEMORI LATAR BELAKANG]:\n${content.trim()}`,
        totalBatches: 1,
        activeBatches: 1,
      };
    }

    // Step 0: Fast Local Entity Recognition & Context Bridges (deterministic, zero hallucinations)
    const queryExpansion = options?.queryExpansion || this.extractLocalEntitiesAndBridges(
      userQuery,
      recentMessages
    );

    // Step 1: Deep Contextual & Temporal Dialogue Analysis (Combined BM25 query input)
    const analysis = this.analyzeDialogueContext(userQuery, recentMessages, queryExpansion);

    // Step 2: Parallel Hybrid Search Engine (BM25 + Cloud Vector Search) with RRF
    const { mergedResults } = await this.executeHybridSearch(session, userQuery, analysis, options);

    // Step 2b: Context Reranking & In-Place Diversity Filtering
    const getBatchWordSet = (content: string): Set<string> => {
      const words = content.toLowerCase().match(/[\p{L}\p{N}_]{4,}/gu) || [];
      return new Set(words.filter(w => !STOPWORDS.has(w)));
    };

    const isRedundantBatch = (candidate: MemoryBatch, selectedBatches: MemoryBatch[]): boolean => {
      const candidateWords = getBatchWordSet(candidate.content);
      if (candidateWords.size === 0) return false;

      for (const selected of selectedBatches) {
        if (selected.isCore) continue;
        if (selected.title.toLowerCase() === candidate.title.toLowerCase()) return true;
        const selectedWords = getBatchWordSet(selected.content);
        let intersection = 0;
        for (const w of candidateWords) {
          if (selectedWords.has(w)) intersection++;
        }
        const union = candidateWords.size + selectedWords.size - intersection;
        const jaccard = union > 0 ? intersection / union : 0;
        if (jaccard > 0.78) {
          return true;
        }
      }
      return false;
    };

    // Composite reranking score prioritizing high-precision entity matches and implicit reasoning bridges
    const rerankedBatches = [...mergedResults].map(item => {
      const rerankScore =
        item.score +
        item.scoreBreakdown.entityBonus * 1.5 +
        (item.scoreBreakdown.implicitReasoningBonus || 0) * 1.8;
      return { ...item, rerankScore };
    }).sort((a, b) => b.rerankScore - a.rerankScore);

    // Step 3: Budget Allocation
    const effectiveBudget = Math.max(8000, Math.min(maxBudgetChars, 200000));
    let remainingBudget = effectiveBudget;
    const activeBatchesMap = new Map<number, MemoryBatch>();
    const batchRecallReasons = new Map<number, string>();
    const archivedBatches: MemoryBatch[] = [];

    // 3a. Core rules/scenario are unconditionally included
    for (const core of session.coreBatches) {
      activeBatchesMap.set(core.id, core);
      remainingBudget -= core.length;
    }

    // 3b. If user is querying items, gadgets, or vehicles, guarantee batches containing those items are included
    if (analysis.isItemOrOwnershipQuery || analysis.vehicleSpatialStatus.isTransitIntent) {
      for (const b of session.batches) {
        const hasMatchingSpec = b.entities.ownedSpecs?.some(s => 
          analysis.queriedItemCategories.includes(s.category) || analysis.queriedItemCategories.includes("general") || s.category === "vehicle"
        );
        const hasItemHeader = /(?:Kepemilikan|Barang\s+Bawaan|Inventory|Gadget|Ponsel|HP|Kendaraan|Bus|Mobil|Aksesoris)\s*[:=]/i.test(b.content);
        if ((hasMatchingSpec || hasItemHeader) && !activeBatchesMap.has(b.id) && remainingBudget - b.length > 1000) {
          activeBatchesMap.set(b.id, b);
          remainingBudget -= b.length;
          batchRecallReasons.set(b.id, "Spesifikasi Kepemilikan Barang & Armada Kendaraan Karakter");
        }
      }
    }

    // 3c. If user is querying biographical facts, guarantee profile batches are included
    if (analysis.isFactOrBioQuery) {
      for (const b of session.batches) {
        const hasBioHeader = /(?:Karakter|Biodata|Profil|Pekerjaan|Tempat\s+Tinggal|Alamat)\s*[:=]/i.test(b.content);
        if (hasBioHeader && !activeBatchesMap.has(b.id) && remainingBudget - b.length > 1000) {
          activeBatchesMap.set(b.id, b);
          remainingBudget -= b.length;
          batchRecallReasons.set(b.id, "Biodata & Profil Identitas Karakter");
        }
      }
    }

    // 3d. Grounding in Recent History: guarantee the last 8 chronological event batches
    const recentEventBatches = session.otherBatches.slice(-8);
    for (const recent of recentEventBatches) {
      if (!activeBatchesMap.has(recent.id) && remainingBudget - recent.length > 2000) {
        activeBatchesMap.set(recent.id, recent);
        remainingBudget -= recent.length;
        batchRecallReasons.set(recent.id, "Konteks Kronologis Terkini (Alur Berkelanjutan)");
      }
    }

    // 3e. Select top relevant historical batches using reranked score and non-redundancy filtering
    for (const item of rerankedBatches) {
      if (activeBatchesMap.has(item.batch.id)) continue;

      if (isRedundantBatch(item.batch, Array.from(activeBatchesMap.values()))) {
        archivedBatches.push(item.batch);
        continue;
      }

      if (remainingBudget - item.batch.length > 2000) {
        activeBatchesMap.set(item.batch.id, item.batch);
        remainingBudget -= item.batch.length;

        const reasons: string[] = [];
        if (item.scoreBreakdown.implicitReasoningBonus && item.scoreBreakdown.implicitReasoningBonus > 0) {
          reasons.push("Penalaran Implisit & Jembatan Konteks Terkait");
        }
        if (item.matchedEntities.length > 0) {
          reasons.push(`Entitas: ${item.matchedEntities.slice(0, 3).join(", ")}`);
        }
        if (item.temporalRelation) reasons.push(`Waktu Relatif: ${item.temporalRelation}`);
        if (item.matchedPhrases.length > 0) reasons.push(`Frasa Cocok: "${item.matchedPhrases.slice(0, 2).join('", "')}"`);
        if (item.matchedTerms.length > 0) reasons.push(`Kata Kunci: ${item.matchedTerms.slice(0, 3).join(", ")}`);

        batchRecallReasons.set(item.batch.id, reasons.join(" | ") || "Relevansi Narasi & BM25+ Tinggi");
      } else {
        archivedBatches.push(item.batch);
      }
    }

    // Remaining other batches go to archived list
    for (const b of session.otherBatches) {
      if (!activeBatchesMap.has(b.id) && !archivedBatches.some(ab => ab.id === b.id)) {
        archivedBatches.push(b);
      }
    }

    // Chronological sort
    const activeBatches = Array.from(activeBatchesMap.values()).sort((a, b) => a.id - b.id);
    archivedBatches.sort((a, b) => a.id - b.id);

    // Collect all verified owned items and gadgets across active batches
    const verifiedSpecs: OwnedItemSpec[] = [];
    for (const ab of activeBatches) {
      if (ab.entities.ownedSpecs) {
        for (const spec of ab.entities.ownedSpecs) {
          if (!verifiedSpecs.some(v => v.raw.toLowerCase() === spec.raw.toLowerCase())) {
            verifiedSpecs.push(spec);
          }
        }
      }
    }

    // Step 4: High-Intelligence Roleplay Background Memory Context Packaging
    let compiled = `[ARSIP MEMORI EPISODIK & PENGETAHUAN LATAR BELAKANG (BACKGROUND EPISODIC MEMORY)]\n`;
    compiled += `Database Memori: Terarsip ${session.totalBatches} Batch Memori Riwayat Masa Lalu.\n\n`;
    compiled += `[PERINGATAN SANGAT PENTING & PROTOKOL RESPON]:\n`;
    compiled += `1. DILARANG MENGGABUNGKAN (COMPILE) ATAU MERANGKUM ISI BATCH KE OUTPUT: Jangan pernah menyalin, menggabungkan isi Batch 1, Batch 2, dst., atau merangkum ulang catatan di bawah ini ke dalam balasan Anda.\n`;
    compiled += `2. STATUS MEMORI: Seluruh Catatan Memori di bawah ini adalah rekaman peristiwa masa lalu yang SUDAH SELESAI TERJADI. Gunakan HANYA sebagai ingatan latar belakang / pengetahuan pasif karakter.\n`;
    compiled += `3. RESPON LANGSUNG KE PESAN PENGGUNA TERAKHIR (PRIORITAS UTAMA): Karakter Anda WAJIB menjawab, bereaksi, dan berinteraksi secara LANGSUNG terhadap PERTANYAAN, TINDAKAN, ATAU PROMPT TERAKHIR yang dikirimkan oleh pengguna di ruang percakapan saat ini!\n\n`;

    // Dynamic Roleplay Event, Entity & Item Ownership Recall Insight
    compiled += `=== [ANALISIS RECALL MEMORI & PANDUAN NARRATIF ROLEPLAY] ===\n`;

    // Active Storyline & Dynamic Character Situations
    if (analysis.activeStorylineSummary) {
      compiled += `★ RANGKUMAN ALUR & SITUASI ADEGAN AKTIF: ${analysis.activeStorylineSummary}\n\n`;
    }

    if (analysis.characterSituations && analysis.characterSituations.length > 0) {
      compiled += `★ STATUS & LOKASI REAL-TIME TOKOH / NPC (DYNAMIC CHARACTER SITUATION TRACKER):\n`;
      for (const cs of analysis.characterSituations) {
        compiled += `  • [${cs.characterName.toUpperCase()}]: ${cs.statusNote || `${cs.currentActivity || "Sedang beraktivitas"} di ${cs.currentLocation || "lokasi luar"}`}\n`;
      }
      compiled += `  • ATURAN STATUS REAL-TIME KARAKTER & NPC:\n`;
      compiled += `    1. Ketika karakter/NPC tersebut dihubungi (telepon/chat), disebut, atau muncul dalam adegan, karakter HARUS merespons secara konsisten dari lokasi dan status situasi terkininya!\n`;
      compiled += `    2. DILARANG KERAS menganggap karakter masih berada di kantor atau sedang melakukan rutinitas kerja lama jika situasi di percakapan terkini sudah menyatakan karakter sedang berada di alur lain.\n\n`;
    }

    if (analysis.outdatedLoreWarnings && analysis.outdatedLoreWarnings.length > 0) {
      compiled += `★ PERINGATAN KONSISTENSI ALUR & ANTI-REGRESI LORE LAMA:\n`;
      for (const warn of analysis.outdatedLoreWarnings) {
        compiled += `  - PERINGATAN: ${warn}\n`;
      }
      compiled += `\n`;
    }

    if (analysis.detectedEntities && analysis.detectedEntities.length > 0) {
      compiled += `★ ENTITAS & PENALARAN IMPLISIT TERDETEKSI: ${analysis.detectedEntities.join(", ")}\n`;
      if (queryExpansion?.expandedQueries && queryExpansion.expandedQueries.length > 0) {
        const bridgeQueries = queryExpansion.expandedQueries.filter(q => q.toLowerCase() !== (userQuery || "").toLowerCase());
        if (bridgeQueries.length > 0) {
          compiled += `★ JEMBATAN KONTEKS LORE / KONSEPTUAL: ${bridgeQueries.slice(0, 6).join(" | ")}\n`;
        }
      }
      compiled += `★ PANDUAN KONSISTENSI PENALARAN IMPLISIT: Hubungkan entitas yang disebut pengguna dengan fakta latar belakang, proyek, tempat, dan sejarah di dalam memori ini secara presisi tanpa berhalusinasi.\n\n`;
    }

    // Dynamic Real-time Vehicle Proximity & Spatial Accessibility Tracker
    const vStat = analysis.vehicleSpatialStatus;
    if (vStat.nearbyUsableVehicles.length > 0 || vStat.distantInaccessibleVehicles.length > 0 || vStat.isTransitIntent) {
      compiled += `★ ANALISIS KONTINUITAS LOGISTIK KENDARAAN & SPASIAL REAL-TIME:\n`;
      if (vStat.nearbyUsableVehicles.length > 0) {
        compiled += `  • KENDARAAN AKTIF & TERSEDIA DI LOKASI SAAT INI (SIAP DINAIKI):\n`;
        for (const nv of vStat.nearbyUsableVehicles) {
          compiled += `    - ${nv}\n`;
        }
      }
      if (vStat.distantInaccessibleVehicles.length > 0) {
        compiled += `  • KENDARAAN YANG SEDANG BERADA JAUH / TIDAK DI LOKASI (DILARANG LANGSUNG DINAIKI):\n`;
        for (const dv of vStat.distantInaccessibleVehicles) {
          compiled += `    - ${dv}\n`;
        }
      }
      compiled += `  • ATURAN STRICT LOGIKA KEBERANGKATAN & TRANSPORTASI:\n`;
      compiled += `    1. Ketika karakter dan NPC hendak bepergian, berangkat, atau meninggalkan tempat saat ini, WAJIB menggunakan kendaraan terdekat yang siap dinaiki dan berada di lokasi saat ini (seperti Bus Pribadi / Private Bus)!\n`;
      compiled += `    2. DILARANG KERAS berhalusinasi atau mendeskripsikan karakter menaiki kendaraan yang posisinya sedang berada jauh atau ditinggal (seperti mobil Lexus), karena kendaraan tersebut secara fisik tidak berada di tempat saat ini!\n\n`;
    }

    if (analysis.isItemOrOwnershipQuery) {
      compiled += `★ INTENSI KEPEMILIKAN / BARANG TERDETEKSI: Pengguna sedang menanyakan tentang barang bawaan, ponsel, kendaraan, atau spesifikasi milik karakter ("${userQuery}").\n`;
      if (verifiedSpecs.length > 0) {
        compiled += `★ DATA KEPEMILIKAN ASLI TERVERIFIKASI DARI MEMORI:\n`;
        for (const s of verifiedSpecs) {
          compiled += `  • [${s.category.toUpperCase()}]: ${s.raw}${s.color ? ` (Warna: ${s.color})` : ""}${s.brand ? ` (Merek: ${s.brand})` : ""}\n`;
        }
        compiled += `★ PERINGATAN KERAS ANTI-HALUSINASI (STRICT ZERO HALLUCINATION):\n`;
        compiled += `  - Karakter HANYA memiliki barang/perangkat di atas! DILARANG KERAS mengarang atau menyebut merek/model lain (contoh: jika tertulis Pixel 10 Pro Fold Pink, DILARANG MENYEBUT iPhone atau merek lain! Jika punya Vespa, DILARANG menyebut motor lain!).\n`;
        compiled += `  - Jawab pertanyaan barang/ponsel/warna dengan spesifikasi persis sesuai catatan di atas.\n\n`;
      }
    }

    if (analysis.isFactOrBioQuery) {
      compiled += `★ INTENSI FAKTA IDENTITAS / BIODATA TERDETEKSI: Pengguna sedang menanyakan tentang nama, tempat tinggal, pekerjaan, atau hubungan karakter.\n`;
      compiled += `★ PERINGATAN ANTI-HALUSINASI NAMA & LOKASI: Gunakan nama tokoh, sahabat, keluarga, pekerjaan, dan kota/tempat tinggal yang tercatat di dalam memori secara akurat 100%! JANGAN mengarang nama tokoh atau tempat fiktif lain yang berlawanan!\n\n`;
    }

    if (analysis.isCallback) {
      compiled += `★ INTENSI CALLBACK TERDETEKSI: Pengguna terdeteksi merujuk atau menanyakan peristiwa masa lalu ("ingat...", "waktu itu...", "janji...", dsb.). Karakter WAJIB menunjukkan memori yang tajam, nostalgia yang hidup, dan mengingat detail adegan tersebut secara alami tanpa menjadi bingung atau lupa!\n`;
    }
    if (analysis.temporalCues.isYesterday) {
      compiled += `★ REFERENSI WAKTU "KEMARIN": Peristiwa kemarin merujuk pada entri tanggal sebelum hari ini di linimasa. JANGAN PERNAH menyebut peristiwa kemarin dengan istilah "tadi siang" atau "tadi sore"!\n`;
    }
    if (analysis.temporalCues.isLastNight) {
      compiled += `★ REFERENSI WAKTU "TADI MALAM / SEMALAM": Fokuskan pada memori suasana malam/malam hari sebelum adegan saat ini.\n`;
    }

    compiled += `\n[PANDUAN UTAMA KONTINUITAS & ANTI-HALUSINASI]:\n`;
    compiled += `1. STRICT GROUNDING PADA BARANG & GADGET KEPEMILIKAN:\n`;
    compiled += `   - Karakter HANYA memiliki dan menggunakan barang, ponsel, kendaraan, dan aksesoris yang tercantum dalam Lorebook/Memori ini.\n`;
    compiled += `   - DILARANG KERAS berhalusinasi atau menyebut merk default (misal: jika karakter memiliki Pixel 10 Pro Fold Pink, DILARANG MENYEBUT iPhone 17 Pro Max atau warna lain!).\n`;
    compiled += `2. KONSISTENSI FAKTA, NAMA & TEMPAT:\n`;
    compiled += `   - Nama sahabat, pasangan, lokasi tempat tinggal, kafe, jalan, dan kota harus 100% konsisten dengan data Lorebook.\n`;
    compiled += `3. KONSISTENSI JANJI & PERISTIWA MASA LALU:\n`;
    compiled += `   - Jika dalam memori terpanggil karakter pernah membuat janji, menyembunyikan rahasia, mengalami luka, bertengkar, atau berbagi momen intim, karakter HARUS mengingat status emosional dan hubungan tersebut secara utuh.\n`;
    compiled += `4. KESINAMBUNGAN DENGAN OBROLAN AKTIF TERKINI (CHAT PRIMACY & DYNAMIC CHARACTER SITUATIONS):\n`;
    compiled += `   - Hubungkan kenangan masa lalu secara mulus ke topik, lokasi, dan status aktivitas real-time karakter yang sedang berlangsung di ruang obrolan saat ini (misalnya jika karakter/sahabat sedang liburan di Swiss, jangan merespons seolah-olah dia masih di kantor).\n`;
    compiled += `5. KONTINUITAS KENDARAAN & KETERSEDIAAN SPASIAL (SPATIAL & VEHICLE ACCESSIBILITY):\n`;
    compiled += `   - Selalu perhatikan posisi fisik dan ketersediaan kendaraan saat karakter hendak bepergian.\n`;
    compiled += `   - Jika alur cerita beberapa chat lalu mencatat suatu mobil (seperti Lexus) sedang berada jauh atau ditinggal di tempat sebelumnya, dan kendaraan terdekat yang siap digunakan di lokasi saat ini adalah Bus Pribadi, MAKA KARAKTER DAN NPC HARUS MENAIKI BUS PRIBADI TERSEBUT! Jangan pernah memanggil atau menaiki mobil yang sedang berada di tempat jauh seolah-olah mobil itu tiba-tiba ada di depan mata.\n\n`;

    compiled += `=== [CATATAN MEMORI MASA LALU YANG RELEVAN (${activeBatches.length}/${session.totalBatches})] ===\n`;
    compiled += `(PENTING: Di bawah ini adalah ingatan masa lalu karakter. DILARANG merangkum ulang teks ini ke balasan, melainkan jawablah prompt pengguna saat ini):\n`;
    for (const ab of activeBatches) {
      const reason = batchRecallReasons.get(ab.id) || (ab.isCore ? "Profil Karakter & Aturan Dasar Skenario" : "Memori Relevan");
      const dateTag = ab.timestamp?.raw ? ` [Waktu: ${ab.timestamp.raw}]` : "";
      compiled += `\n• [Catatan Riwayat #${ab.id}: ${ab.title}${dateTag} (${reason})]\n`;
      compiled += `${ab.content}\n`;
    }

    if (archivedBatches.length > 0) {
      compiled += `\n\n=== [INDEX ARSIP MEMORI JANGKA PANJANG LAINNYA (${archivedBatches.length} CATATAN)] ===\n`;
      compiled += `(Linimasa arsip memori jangka panjang yang juga diketahui dan diingat oleh karakter):\n`;
      
      const displayArchived = archivedBatches.length > 30
        ? [...archivedBatches.slice(0, 8), ...archivedBatches.slice(-18)]
        : archivedBatches;

      for (const arch of displayArchived) {
        const dateTag = arch.timestamp?.raw ? ` (${arch.timestamp.raw})` : "";
        const shortSynopsis = arch.synopsis.slice(0, 95).trim();
        compiled += `- [Riwayat #${arch.id}${dateTag}: ${arch.title}]: ${shortSynopsis}...\n`;
      }
      if (archivedBatches.length > displayArchived.length) {
        compiled += `... (${archivedBatches.length - displayArchived.length} entri timeline arsip lainnya tersimpan dalam memori jangka panjang) ...\n`;
      }
    }

    return {
      compiledLorebook: compiled,
      totalBatches: session.totalBatches,
      activeBatches: activeBatches.length,
    };
  }
}

export const lorebookMemoryEngine = LorebookMemoryEngine.getInstance();
