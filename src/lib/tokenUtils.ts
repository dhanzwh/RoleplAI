/**
 * Lightweight, zero-dependency token estimation and hashing utilities
 * Safe for both browser and Node.js environments.
 */

/**
 * Reused token segments and first-character classifiers avoid allocating a full
 * match array and running multiple regular expressions for every segment.
 * Segmentation and the per-segment estimate formula remain unchanged.
 */
const TOKEN_SEGMENT_REGEX = /[\p{L}\p{N}]+|[^\s\p{L}\p{N}]+|\s+/gu;
const TOKEN_WHITESPACE_REGEX = /^\s+$/;
const TOKEN_WORD_START_REGEX = /^[\p{L}\p{N}]/u;

const TOKEN_COUNT_CACHE_MAX_ENTRIES = 256;
const TOKEN_COUNT_CACHE_MAX_CHARS = 256_000;
const TOKEN_COUNT_CACHE_MAX_ENTRY_CHARS = 8_192;
const tokenCountCache = new Map<string, number>();
let tokenCountCacheChars = 0;

export function estimateTokenCount(text: string): number {
  if (!text) return 0;

  const cached = tokenCountCache.get(text);
  if (cached !== undefined) {
    // Refresh insertion order so frequently reused messages stay resident.
    tokenCountCache.delete(text);
    tokenCountCache.set(text, cached);
    return cached;
  }

  let count = 0;
  let match: RegExpExecArray | null;
  TOKEN_SEGMENT_REGEX.lastIndex = 0;
  while ((match = TOKEN_SEGMENT_REGEX.exec(text)) !== null) {
    const token = match[0];
    const first = token.charAt(0);
    if (TOKEN_WHITESPACE_REGEX.test(first)) {
      count += Math.ceil(token.length / 4);
    } else if (TOKEN_WORD_START_REGEX.test(first)) {
      count += Math.max(1, Math.ceil(token.length / 3.6));
    } else {
      count += Math.max(1, Math.ceil(token.length / 2));
    }
  }

  const result = Math.max(1, count);
  // Keep only modest strings: caching huge lorebooks would retain too much RAM.
  if (text.length <= TOKEN_COUNT_CACHE_MAX_ENTRY_CHARS && text.length <= TOKEN_COUNT_CACHE_MAX_CHARS) {
    while (
      tokenCountCache.size >= TOKEN_COUNT_CACHE_MAX_ENTRIES ||
      tokenCountCacheChars + text.length > TOKEN_COUNT_CACHE_MAX_CHARS
    ) {
      const oldest = tokenCountCache.keys().next().value;
      if (oldest === undefined) break;
      tokenCountCacheChars -= oldest.length;
      tokenCountCache.delete(oldest);
    }
    tokenCountCache.set(text, result);
    tokenCountCacheChars += text.length;
  }

  return result;
}

/**
 * Fast 32-bit hash function (FNV-1a variant with sampling for massive strings)
 */
export function fastLorebookHash(text: string): string {
  if (!text) return "0";
  const len = text.length;
  let hash = 2166136261;
  
  const sampleSize = Math.min(len, 4096);
  const step = Math.max(1, Math.floor(len / sampleSize));
  
  for (let i = 0; i < len; i += step) {
    hash ^= text.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  
  return `${(hash >>> 0).toString(16)}_${len}`;
}

/**
 * Hard limit of 29.5k tokens per request for Google AI Studio gemini-embedding-2.
 * Strictly prevents triggering the 30k TPM / 30,000 token per-request limit warning.
 */
export const GEMINI_EMBEDDING_MAX_TOKENS_PER_REQUEST = 29500;
export const GEMINI_EMBEDDING_SAFE_BATCH_TOKENS = 12000;

/**
 * Hard-clamps a text string so that its estimated token count strictly never exceeds maxTokens (default: 29,500).
 * Prevents exceeding Google AI Studio's 30k TPM / per-request token limit warnings.
 */
export function clampTextToTokenLimit(
  text: string, 
  maxTokens: number = GEMINI_EMBEDDING_MAX_TOKENS_PER_REQUEST
): string {
  if (!text) return "";
  const currentTokens = estimateTokenCount(text);
  if (currentTokens <= maxTokens) {
    return text;
  }

  // Fast proportional truncation with safety margin
  const ratio = maxTokens / currentTokens;
  const targetLen = Math.floor(text.length * ratio * 0.96);
  let sliced = text.slice(0, targetLen);

  // Iteratively reduce until strictly under maxTokens
  while (estimateTokenCount(sliced) > maxTokens && sliced.length > 50) {
    sliced = sliced.slice(0, Math.floor(sliced.length * 0.95));
  }
  return sliced;
}

/**
 * Dynamically partitions items into request batches where the sum of tokens in each batch
 * strictly never exceeds maxTokensPerRequest (default: 29,500 tokens).
 * Also clamps each individual item's text to maxTokensPerRequest.
 */
export function partitionTextsByTokenBudget<T extends { text: string; [key: string]: any }>(
  items: T[],
  maxTokensPerRequest: number = GEMINI_EMBEDDING_MAX_TOKENS_PER_REQUEST,
  maxItemsPerBatch: number = 16
): Array<{ items: T[]; totalTokens: number }> {
  if (!items || items.length === 0) return [];

  const batches: Array<{ items: T[]; totalTokens: number }> = [];
  let currentBatch: T[] = [];
  let currentTokens = 0;

  for (const item of items) {
    const rawText = item.text || "";
    const clampedText = clampTextToTokenLimit(rawText, maxTokensPerRequest);
    const itemTokens = estimateTokenCount(clampedText);
    const itemWithClampedText = { ...item, text: clampedText };

    // If adding this item pushes batch over the 29.5k token limit or max batch size, seal current batch
    if (
      currentBatch.length > 0 &&
      (currentTokens + itemTokens > maxTokensPerRequest || currentBatch.length >= maxItemsPerBatch)
    ) {
      batches.push({ items: currentBatch, totalTokens: currentTokens });
      currentBatch = [];
      currentTokens = 0;
    }

    currentBatch.push(itemWithClampedText);
    currentTokens += itemTokens;
  }

  if (currentBatch.length > 0) {
    batches.push({ items: currentBatch, totalTokens: currentTokens });
  }

  return batches;
}
