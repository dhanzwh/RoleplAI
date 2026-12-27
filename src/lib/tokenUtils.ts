/**
 * Lightweight, zero-dependency token estimation and hashing utilities
 * Safe for both browser and Node.js environments.
 */

/**
 * Accurately estimates token count for Gemini / LLM models based on BPE-style word,
 * punctuation, and whitespace segmentation (~3.6-3.8 chars/token).
 */
export function estimateTokenCount(text: string): number {
  if (!text) return 0;
  const tokens = text.match(/[\p{L}\p{N}]+|[^\s\p{L}\p{N}]+|\s+/gu);
  if (!tokens) return Math.max(1, Math.ceil(text.length / 3.8));
  let count = 0;
  for (const t of tokens) {
    if (/^\s+$/.test(t)) {
      count += Math.ceil(t.length / 4);
    } else if (/^[\p{L}\p{N}]+$/u.test(t)) {
      count += Math.max(1, Math.ceil(t.length / 3.6));
    } else {
      count += Math.max(1, Math.ceil(t.length / 2));
    }
  }
  return Math.max(1, count);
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
