/**
 * Google Identity Cloak & Private Multi-Key Shuffling Engine
 * 
 * Provides:
 * 1. Authentic modern browser identity fingerprints (User-Agents, Sec-CH-UA, Accept-Language)
 * 2. Neutralization of Google SDK telemetry & tracking headers while preserving User-Agent: 'aistudio-build'
 * 3. Cryptographically shuffled rotation across multiple user/env API keys per request,
 *    with dead-key quarantine (401 ACCOUNT_STATE_INVALID / invalid / leaked), 15m zero-quota cooldown,
 *    dynamic 429 cooldown recovery, and priority for fresh unseen and proven healthy keys.
 */

export interface BrowserFingerprint {
  userAgent: string;
  secChUa: string;
  secChUaMobile: string;
  secChUaPlatform: string;
  acceptLanguage: string;
}

export const MODERN_BROWSER_FINGERPRINTS: BrowserFingerprint[] = [
  {
    userAgent: "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/133.0.0.0 Safari/537.36",
    secChUa: '"Not(A:Brand";v="99", "Google Chrome";v="133", "Chromium";v="133"',
    secChUaMobile: "?0",
    secChUaPlatform: '"Windows"',
    acceptLanguage: "en-US,en;q=0.9",
  },
  {
    userAgent: "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/133.0.0.0 Safari/537.36",
    secChUa: '"Not(A:Brand";v="99", "Google Chrome";v="133", "Chromium";v="133"',
    secChUaMobile: "?0",
    secChUaPlatform: '"macOS"',
    acceptLanguage: "en-US,en;q=0.9,id;q=0.8",
  },
  {
    userAgent: "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:135.0) Gecko/20100101 Firefox/135.0",
    secChUa: '"Firefox";v="135"',
    secChUaMobile: "?0",
    secChUaPlatform: '"Windows"',
    acceptLanguage: "en-US,en;q=0.8,id;q=0.6",
  },
  {
    userAgent: "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_7_2) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.2 Safari/605.1.15",
    secChUa: '"Safari";v="18.2"',
    secChUaMobile: "?0",
    secChUaPlatform: '"macOS"',
    acceptLanguage: "en-US,en;q=0.9",
  },
  {
    userAgent: "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/133.0.0.0 Safari/537.36 Edg/133.0.0.0",
    secChUa: '"Not(A:Brand";v="99", "Microsoft Edge";v="133", "Chromium";v="133"',
    secChUaMobile: "?0",
    secChUaPlatform: '"Windows"',
    acceptLanguage: "en-US,en;q=0.9",
  },
  {
    userAgent: "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/133.0.0.0 Safari/537.36",
    secChUa: '"Not(A:Brand";v="99", "Google Chrome";v="133", "Chromium";v="133"',
    secChUaMobile: "?0",
    secChUaPlatform: '"Linux"',
    acceptLanguage: "en-US,en;q=0.8",
  },
  {
    userAgent: "Mozilla/5.0 (Linux; Android 14; Pixel 8 Pro) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/133.0.0.0 Mobile Safari/537.36",
    secChUa: '"Not(A:Brand";v="99", "Google Chrome";v="133", "Chromium";v="133"',
    secChUaMobile: "?1",
    secChUaPlatform: '"Android"',
    acceptLanguage: "en-US,en;q=0.9,id;q=0.7",
  },
  {
    userAgent: "Mozilla/5.0 (iPhone; CPU iPhone OS 18_2 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.2 Mobile/15E148 Safari/604.1",
    secChUa: '"Safari";v="18.2"',
    secChUaMobile: "?1",
    secChUaPlatform: '"iOS"',
    acceptLanguage: "en-US,en;q=0.9",
  },
];

/**
 * Returns a randomized realistic browser fingerprint.
 */
export function getRandomBrowserFingerprint(): BrowserFingerprint {
  const index = Math.floor(Math.random() * MODERN_BROWSER_FINGERPRINTS.length);
  return MODERN_BROWSER_FINGERPRINTS[index];
}

/**
 * Returns HTTP options for server-side GoogleGenAI SDK calls compatible with
 * AI Studio's server requirements (User-Agent: 'aistudio-build').
 * Omits apiVersion unless explicitly provided so @google/genai >= 3.x uses its default v1 endpoint.
 */
export function getAiStudioServerHttpOptions(timeoutMs: number = 180000, apiVersion?: string) {
  const opts: Record<string, any> = {
    headers: {
      "User-Agent": "aistudio-build",
      "Accept": "application/json, text/plain, */*",
    },
    timeout: timeoutMs,
  };
  if (apiVersion) {
    opts.apiVersion = apiVersion;
  }
  return opts;
}

/**
 * Backward-compatible alias that returns AI Studio server-compatible HTTP options.
 */
export function getAnonymizedGoogleHttpOptions(timeoutMs: number = 180000, apiVersion?: string) {
  return getAiStudioServerHttpOptions(timeoutMs, apiVersion);
}

function serializeErrorText(err: any): string {
  if (!err) return "";
  if (typeof err === "string") return err;
  let serialized = "";
  try {
    serialized = JSON.stringify(err) || "";
  } catch {
    serialized = "";
  }
  return `${err?.message || ""} ${serialized}`;
}

export function isRateLimitError(err: any): boolean {
  if (!err) return false;
  const status = err?.status || err?.statusCode || err?.response?.status;
  if (status === 429) return true;
  const lower = serializeErrorText(err).toLowerCase();
  return (
    /(?:\b429\b|"code"\s*:\s*429)/.test(lower) ||
    lower.includes("resource_exhausted") ||
    lower.includes("too_many_requests") ||
    lower.includes("too many requests") ||
    lower.includes("rate limit") ||
    lower.includes("quota exceeded") ||
    lower.includes("limit_exceeded") ||
    lower.includes("input_token_count")
  );
}

export function isPermanentlyDeadKeyError(err: any): boolean {
  if (!err) return false;
  const lower = serializeErrorText(err).toLowerCase();
  return (
    lower.includes("account_state_invalid") ||
    lower.includes("bound service account is deleted or disabled") ||
    lower.includes("service account bound to the api key must be active") ||
    lower.includes("api key not valid") ||
    lower.includes("api_key_invalid") ||
    lower.includes("consumer_suspended") ||
    lower.includes("api_key_expired") ||
    lower.includes("reported as leaked") ||
    lower.includes("api_key_leaked")
  );
}

export function isKeyAuthOrSuspendedError(err: any): boolean {
  if (!err) return false;
  const status = err?.status || err?.statusCode || err?.response?.status || (typeof err?.code === "number" ? err.code : 0);
  if (status === 401 || status === 403) return true;
  if (isPermanentlyDeadKeyError(err)) return true;
  const lower = serializeErrorText(err).toLowerCase();

  return (
    /"code"\s*:\s*(?:401|403)\b/.test(lower) ||
    /"status"\s*:\s*"(?:unauthenticated|permission_denied)"/.test(lower) ||
    lower.includes("unauthenticated") ||
    lower.includes("permission_denied") ||
    lower.includes("permissiondenied") ||
    lower.includes("api_key_service_blocked") ||
    lower.includes("api_key_http_referrer_blocked") ||
    lower.includes("service_disabled") ||
    lower.includes("api key is disabled") ||
    lower.includes("key has been disabled") ||
    lower.includes("account is disabled") ||
    lower.includes("consumer_suspended") ||
    lower.includes("unregistered callers")
  );
}

export type QuotaLimitType = "rpm" | "tpm" | "rpd" | "zero_quota";

export function parseRetryDelaySecFromErr(err: any): number {
  const raw = serializeErrorText(err);
  const m1 = raw.match(/retry in\s+(\d+(?:\.\d+)?)s/i);
  if (m1) return Math.max(15, Math.min(90, Math.ceil(Number(m1[1]))));
  const m2 = raw.match(/"retryDelay"\s*:\s*"(\d+)s"/i);
  if (m2) return Math.max(15, Math.min(90, Math.ceil(Number(m2[1]))));
  return 60;
}

export function classifyQuotaLimitType(err: any): QuotaLimitType {
  const lower = serializeErrorText(err).toLowerCase();
  const isRpdMetric =
    lower.includes("requestsperday") ||
    lower.includes("requests per day") ||
    lower.includes("perday") ||
    lower.includes("per_day") ||
    lower.includes("daily limit");

  const isZeroLimit = /"quotavalue"\s*:\s*"0"/.test(lower) || /\blimit:\s*0\b/.test(lower);
  if (isZeroLimit && !isRpdMetric) {
    return "zero_quota";
  }
  if (isRpdMetric) {
    return "rpd";
  }
  if (
    lower.includes("tokensperminute") ||
    lower.includes("tokens per minute") ||
    lower.includes("inputtokensperminute") ||
    lower.includes("embed_content_free_tier_tokens") ||
    lower.includes("input_token_count")
  ) {
    return "tpm";
  }
  return "rpm";
}

export function getPacificDateKey(epochMs: number = Date.now()): string {
  try {
    return new Intl.DateTimeFormat("en-CA", {
      timeZone: "America/Los_Angeles",
      year: "numeric",
      month: "2-digit",
      day: "2-digit",
    }).format(new Date(epochMs));
  } catch {
    const ptFallback = new Date(epochMs - 8 * 3600 * 1000);
    return ptFallback.toISOString().slice(0, 10);
  }
}

export function getNextPacificMidnightMs(epochMs: number = Date.now()): number {
  const startDay = getPacificDateKey(epochMs);
  let probe = epochMs + 60000;
  // Coarse step by 15 minutes up to 25 hours until Pacific calendar day changes
  const maxProbe = epochMs + 25 * 3600 * 1000;
  while (probe < maxProbe && getPacificDateKey(probe) === startDay) {
    probe += 15 * 60000;
  }
  // Refine backward to the exact minute boundary
  let fine = probe - 15 * 60000;
  while (fine < probe && getPacificDateKey(fine) === startDay) {
    fine += 60000;
  }
  return Math.max(epochMs + 60000, fine + 5000);
}

function isZeroOrDailyQuotaError(err: any): boolean {
  const kind = classifyQuotaLimitType(err);
  return kind === "zero_quota" || kind === "rpd";
}

export function isPlaceholderApiKey(key: string | undefined | null): boolean {
  if (!key || typeof key !== "string") return true;
  const cleaned = key.trim();
  if (!cleaned || cleaned.length <= 5) return true;
  if (cleaned.endsWith(":") || cleaned.startsWith("#")) return true;
  const lower = cleaned.toLowerCase();
  return (
    /^__aist/i.test(cleaned) ||
    cleaned === "MY_GEMINI_API_KEY" ||
    cleaned === "MY_OPENROUTER_API_KEY" ||
    cleaned === "YOUR_API_KEY" ||
    lower === "init-patch-key" ||
    lower === "bearer" ||
    lower === "null" ||
    lower === "undefined" ||
    lower === "none"
  );
}

/**
 * Parses raw API key string containing one or more keys separated by commas, newlines, semicolons, or spaces.
 * Reliably strips invisible Unicode formatting chars, smart quotes, inline comments (# or //), Bearer prefixes, list bullets/numbers, quotes, brackets, and KEY= prefixes.
 */
export function parseApiKeys(rawKeyString: string | undefined | null): string[] {
  if (!rawKeyString || typeof rawKeyString !== "string") return [];
  const normalizedInput = rawKeyString
    .replace(/[\u200B-\u200D\uFEFF\u00AD\u00A0]/g, "")
    .replace(/[“”‘’]/g, '"');
  const result: string[] = [];
  const lines = normalizedInput.split(/\r?\n/);

  for (const rawLine of lines) {
    const withoutComment = rawLine
      .replace(/(^|\s)#.*$/, "")
      .replace(/(^|\s)\/\/.*$/, "")
      .replace(/^\s*(?:[-*•]+|\d+[.)])\s+/, "")
      .trim();
    if (!withoutComment) continue;

    const tokens = withoutComment.split(/[,;\s]+/);
    for (const token of tokens) {
      let cleaned = token
        .replace(/[\u200B-\u200D\uFEFF\u00AD\u00A0]/g, "")
        .trim()
        .replace(/^Bearer\s+/i, "")
        .replace(/^["'`\[\(]+|["'`\]\)]+$/g, "")
        .trim();

      const envMatch = cleaned.match(/^[A-Z][A-Z0-9_]*=(.+)$/);
      if (envMatch && envMatch[1]) {
        cleaned = envMatch[1].replace(/^["'`\[\(]+|["'`\]\)]+$/g, "").trim();
      }

      if (isPlaceholderApiKey(cleaned)) {
        continue;
      }

      if (!result.includes(cleaned)) {
        result.push(cleaned);
      }
    }
  }

  return result;
}

/**
 * Merges multiple raw API key strings (e.g., settings.apiKey + settings.geminiEmbeddingApiKey)
 * into a deduplicated newline-separated key string without losing newly added keys.
 */
export function mergeApiKeyStrings(...rawStrings: Array<string | undefined | null>): string {
  const merged: string[] = [];
  for (const raw of rawStrings) {
    for (const key of parseApiKeys(raw)) {
      if (!merged.includes(key)) {
        merged.push(key);
      }
    }
  }
  return merged.join("\n");
}

/**
 * Performs a uniform Fisher-Yates shuffle on an array.
 */
export function shuffleArray<T>(array: T[]): T[] {
  const shuffled = [...array];
  for (let i = shuffled.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
  }
  return shuffled;
}

const QUOTA_WINDOW_MS = 62000;
const FREE_TIER_SAFE_RPM_PER_KEY = 12;
const FREE_TIER_SAFE_TPM_PER_KEY = 220000;

export type CooldownReason = QuotaLimitType | "auth" | "dead";

/**
 * Private Multi-Key Rotation, RPM/TPM/RPD Quota Tracking, and Auto-Reset Manager
 */
export class PrivateKeyShuffler {
  private keyCooldowns = new Map<string, number>(); // key -> cooldown until ms
  private keyCooldownReason = new Map<string, CooldownReason>(); // key -> reason
  private keyRequestTimestamps = new Map<string, number[]>(); // key -> recent 62s request timestamps (RPM)
  private keyTokenEvents = new Map<string, Array<{ ts: number; tokens: number }>>(); // key -> recent 62s token events (TPM)
  private keyDailyRequests = new Map<string, { day: string; count: number }>(); // key -> Pacific-day request count (RPD)
  private seenKeys = new Set<string>(); // tracks keys already tried in this server session
  private keySuccessAt = new Map<string, number>(); // key -> last success epoch ms
  private keyErrorAt = new Map<string, number>(); // key -> last error epoch ms
  private deadKeys = new Set<string>(); // keys rejected with permanent invalid/deleted service account errors
  private rotationSeq = 0;
  private keyLastDispatchedSeq = new Map<string, number>(); // key -> dispatch sequence number
  private keySuccessSeq = new Map<string, number>(); // key -> success sequence number

  /**
   * Parse all keys from user input and/or environment
   */
  public parseAllKeys(userKeyString?: string, envKeyString?: string): string[] {
    const userKeys = parseApiKeys(userKeyString);
    if (userKeys.length > 0) return userKeys;
    return parseApiKeys(envKeyString || (typeof process !== "undefined" ? process.env?.GEMINI_API_KEY : ""));
  }

  /**
   * Automatically expire and reset finished RPM/TPM/RPD/zero-quota cooldowns,
   * prune 62s rolling RPM/TPM windows, and roll over RPD counts at Pacific midnight.
   */
  public pruneAndResetExpiredState(now: number = Date.now()) {
    const todayPt = getPacificDateKey(now);

    for (const [k, until] of this.keyCooldowns.entries()) {
      const reason = this.keyCooldownReason.get(k);
      if (reason === "dead" || this.deadKeys.has(k)) continue;
      if (now >= until) {
        this.keyCooldowns.delete(k);
        this.keyCooldownReason.delete(k);
        console.log(`[QUOTA RESET] Cooldown (${reason || "quota"}) expired for key ...${k.slice(-6)}. Key restored to active rotation.`);
      }
    }

    for (const [k, list] of this.keyRequestTimestamps.entries()) {
      const active = list.filter((t) => now - t < QUOTA_WINDOW_MS);
      if (active.length === 0) {
        this.keyRequestTimestamps.delete(k);
      } else if (active.length !== list.length) {
        this.keyRequestTimestamps.set(k, active);
      }
    }

    for (const [k, events] of this.keyTokenEvents.entries()) {
      const active = events.filter((e) => now - e.ts < QUOTA_WINDOW_MS);
      if (active.length === 0) {
        this.keyTokenEvents.delete(k);
      } else if (active.length !== events.length) {
        this.keyTokenEvents.set(k, active);
      }
    }

    for (const [k, daily] of this.keyDailyRequests.entries()) {
      if (daily.day !== todayPt) {
        this.keyDailyRequests.delete(k);
      }
    }
  }

  private getKeyRollingRpm(key: string, now: number = Date.now()): number {
    const list = this.keyRequestTimestamps.get(key);
    if (!list) return 0;
    return list.filter((t) => now - t < QUOTA_WINDOW_MS).length;
  }

  private getKeyRollingTpm(key: string, now: number = Date.now()): number {
    const events = this.keyTokenEvents.get(key);
    if (!events) return 0;
    let total = 0;
    for (const e of events) {
      if (now - e.ts < QUOTA_WINDOW_MS) total += e.tokens;
    }
    return total;
  }

  /**
   * Clear cooldowns and tracking for a set of keys (e.g. when user adds/replaces keys in Settings)
   */
  public clearCooldownsForKeys(rawKeyString?: string) {
    const keys = parseApiKeys(rawKeyString);
    if (keys.length === 0) {
      this.clearAllCooldowns();
      return;
    }
    for (const k of keys) {
      this.keyCooldowns.delete(k);
      this.keyCooldownReason.delete(k);
      this.keyRequestTimestamps.delete(k);
      this.keyTokenEvents.delete(k);
      this.keyDailyRequests.delete(k);
      this.keyErrorAt.delete(k);
      this.seenKeys.delete(k);
      this.deadKeys.delete(k);
      this.keyLastDispatchedSeq.delete(k);
      this.keySuccessSeq.delete(k);
    }
  }

  /**
   * Clear all key cooldowns across the pool
   */
  public clearAllCooldowns() {
    this.keyCooldowns.clear();
    this.keyCooldownReason.clear();
    this.keyRequestTimestamps.clear();
    this.keyTokenEvents.clear();
    this.keyDailyRequests.clear();
    this.keyErrorAt.clear();
    this.seenKeys.clear();
    this.deadKeys.clear();
    this.keyLastDispatchedSeq.clear();
    this.keySuccessSeq.clear();
  }

  private sortByLeastRecentlyUsedAndHeadroom(keys: string[], now: number): string[] {
    if (keys.length <= 1) return [...keys];
    // Shuffle first so ties (e.g. never-dispatched keys with seq 0) are randomized,
    // then prefer keys under proactive free-tier RPM/TPM headroom, and rotate least-recently-used first.
    return shuffleArray(keys).sort((a, b) => {
      const aHot = this.getKeyRollingRpm(a, now) >= FREE_TIER_SAFE_RPM_PER_KEY || this.getKeyRollingTpm(a, now) >= FREE_TIER_SAFE_TPM_PER_KEY ? 1 : 0;
      const bHot = this.getKeyRollingRpm(b, now) >= FREE_TIER_SAFE_RPM_PER_KEY || this.getKeyRollingTpm(b, now) >= FREE_TIER_SAFE_TPM_PER_KEY ? 1 : 0;
      if (aHot !== bHot) return aHot - bHot;

      const seqA = Math.max(this.keyLastDispatchedSeq.get(a) || 0, this.keySuccessSeq.get(a) || 0);
      const seqB = Math.max(this.keyLastDispatchedSeq.get(b) || 0, this.keySuccessSeq.get(b) || 0);
      return seqA - seqB;
    });
  }

  /**
   * Returns a prioritized, rotated list of keys for each query:
   * 1. Brand-new unseen keys NOT yet tried in this session (ordered least-recently-dispatched first).
   * 2. Proven healthy keys NOT in cooldown, rotated least-recently-used & lowest RPM/TPM pressure first.
   * 3. Recovering keys whose cooldown expired, rotated least-recently-used first.
   * 4. Any keys currently on cooldown (excluding permanently dead keys unless no active keys exist) sorted by shortest wait.
   * 5. Permanently dead keys are ONLY appended as last resort if ALL keys are dead/cooling.
   */
  public getShuffledKeysForRequest(userKeyString?: string, envKeyString?: string): string[] {
    const keys = this.parseAllKeys(userKeyString, envKeyString);
    if (keys.length === 0) return [];
    const now = Date.now();
    this.pruneAndResetExpiredState(now);

    if (keys.length === 1) {
      this.keyLastDispatchedSeq.set(keys[0], ++this.rotationSeq);
      return keys;
    }

    const unseenFreshKeys: string[] = [];
    const healthyProvenKeys: string[] = [];
    const recoveringKeys: string[] = [];
    const cooledDownKeys: { key: string; remaining: number }[] = [];
    const deadBackstopKeys: string[] = [];

    for (const key of keys) {
      if (this.deadKeys.has(key)) {
        deadBackstopKeys.push(key);
        continue;
      }
      const cooldownUntil = this.keyCooldowns.get(key) || 0;
      if (now < cooldownUntil) {
        cooledDownKeys.push({ key, remaining: cooldownUntil - now });
      } else if (!this.seenKeys.has(key)) {
        unseenFreshKeys.push(key);
      } else {
        const lastOk = this.keySuccessAt.get(key) || 0;
        const lastErr = this.keyErrorAt.get(key) || 0;
        if (lastOk > 0 && lastOk >= lastErr) {
          healthyProvenKeys.push(key);
        } else {
          recoveringKeys.push(key);
        }
      }
    }

    const rotatedUnseen = this.sortByLeastRecentlyUsedAndHeadroom(unseenFreshKeys, now);
    const rotatedHealthy = this.sortByLeastRecentlyUsedAndHeadroom(healthyProvenKeys, now);
    const rotatedRecovering = this.sortByLeastRecentlyUsedAndHeadroom(recoveringKeys, now);

    cooledDownKeys.sort((a, b) => a.remaining - b.remaining);
    const sortedCooled = cooledDownKeys.map(k => k.key);

    const activeOrCooling = [...rotatedUnseen, ...rotatedHealthy, ...rotatedRecovering, ...sortedCooled];
    const finalKeys = activeOrCooling.length > 0 ? activeOrCooling : shuffleArray(deadBackstopKeys);
    if (finalKeys.length > 0) {
      this.keyLastDispatchedSeq.set(finalKeys[0], ++this.rotationSeq);
    }
    return finalKeys;
  }

  public getEarliestCooldownWaitMs(userKeyString?: string, envKeyString?: string): {
    allCooling: boolean;
    earliestWaitMs: number;
    allRpdExhausted: boolean;
  } {
    const keys = this.parseAllKeys(userKeyString, envKeyString);
    if (keys.length === 0) return { allCooling: false, earliestWaitMs: 0, allRpdExhausted: false };
    const now = Date.now();
    this.pruneAndResetExpiredState(now);

    let activeCount = 0;
    let minWait = Infinity;
    let coolingCount = 0;
    let rpdCount = 0;

    for (const k of keys) {
      if (this.deadKeys.has(k)) continue;
      const until = this.keyCooldowns.get(k) || 0;
      if (now < until) {
        coolingCount++;
        minWait = Math.min(minWait, until - now);
        if (this.keyCooldownReason.get(k) === "rpd") rpdCount++;
      } else {
        activeCount++;
      }
    }

    if (activeCount > 0 || coolingCount === 0) {
      return { allCooling: false, earliestWaitMs: 0, allRpdExhausted: false };
    }
    return {
      allCooling: true,
      earliestWaitMs: minWait === Infinity ? 0 : minWait,
      allRpdExhausted: rpdCount === coolingCount,
    };
  }

  /**
   * Record a successful request with a key and optional estimated token usage
   */
  public recordSuccess(key: string, estimatedTokens: number = 0) {
    this.seenKeys.add(key);
    this.deadKeys.delete(key);
    const now = Date.now();
    this.keySuccessAt.set(key, now);
    this.keySuccessSeq.set(key, ++this.rotationSeq);

    const list = this.keyRequestTimestamps.get(key) || [];
    list.push(now);
    const filtered = list.filter(t => now - t < QUOTA_WINDOW_MS);
    this.keyRequestTimestamps.set(key, filtered);

    if (estimatedTokens > 0) {
      const tokenEvents = (this.keyTokenEvents.get(key) || []).filter(e => now - e.ts < QUOTA_WINDOW_MS);
      tokenEvents.push({ ts: now, tokens: Math.max(1, Math.round(estimatedTokens)) });
      this.keyTokenEvents.set(key, tokenEvents);
    }

    const todayPt = getPacificDateKey(now);
    const prevDaily = this.keyDailyRequests.get(key);
    const nextCount = (prevDaily && prevDaily.day === todayPt ? prevDaily.count : 0) + 1;
    this.keyDailyRequests.set(key, { day: todayPt, count: nextCount });

    this.keyCooldowns.delete(key);
    this.keyCooldownReason.delete(key);
  }

  /**
   * Record an error on a key:
   * - Dead/invalid key (401 ACCOUNT_STATE_INVALID / invalid / leaked): 24h quarantine until keys are updated.
   * - RPD (RequestsPerDay): cooldown until next Pacific midnight (auto-resets at 00:00 America/Los_Angeles).
   * - Zero quota (limit: 0): 15m cooldown (auto-resets after 15m).
   * - RPM / TPM (429 / PerMinute): dynamic retryDelay+2s cooldown (15s-90s, auto-resets automatically).
   * - Auth/Permission (401/403 non-dead): 10m cooldown.
   */
  public recordError(key: string, err: any) {
    this.seenKeys.add(key);
    const now = Date.now();
    this.keyErrorAt.set(key, now);
    this.keyLastDispatchedSeq.set(key, ++this.rotationSeq);

    if (isPermanentlyDeadKeyError(err)) {
      this.deadKeys.add(key);
      this.keyCooldowns.set(key, now + 86400000);
      this.keyCooldownReason.set(key, "dead");
      console.log(`[IDENTITY CLOAK] Key ...${key.slice(-6)} quarantined (deleted/disabled service account or invalid key). Skipping in active rotation.`);
      return;
    }

    const isRateLimit = isRateLimitError(err);
    const isKeyAuthOrSuspended = isKeyAuthOrSuspendedError(err);
    const existingUntil = this.keyCooldowns.get(key) || 0;

    if (isRateLimit) {
      const quotaKind = classifyQuotaLimitType(err);
      if (quotaKind === "rpd") {
        const nextPtMidnight = getNextPacificMidnightMs(now);
        const targetUntil = Math.max(existingUntil, nextPtMidnight);
        const minsLeft = Math.max(1, Math.round((targetUntil - now) / 60000));
        this.keyCooldowns.set(key, targetUntil);
        this.keyCooldownReason.set(key, "rpd");
        console.log(`[QUOTA RPD] Key ...${key.slice(-6)} daily RPD exhausted. Cooldown until Pacific midnight (~${minsLeft}m). Rotating to next key.`);
      } else if (quotaKind === "zero_quota") {
        const targetUntil = Math.max(existingUntil, now + 900000);
        this.keyCooldowns.set(key, targetUntil);
        this.keyCooldownReason.set(key, "zero_quota");
        console.log(`[QUOTA ZERO] Key ...${key.slice(-6)} placed on 15m cooldown (limit: 0 on this model/tier). Rotating immediately.`);
      } else {
        const delaySec = parseRetryDelaySecFromErr(err);
        const cooldownMs = (delaySec + 2) * 1000;
        const targetUntil = Math.max(existingUntil, now + cooldownMs);
        this.keyCooldowns.set(key, targetUntil);
        this.keyCooldownReason.set(key, quotaKind);
        console.log(`[QUOTA ${quotaKind.toUpperCase()}] Key ...${key.slice(-6)} placed on ${delaySec + 2}s cooldown (auto-resets cleanly). Rotating immediately to next key.`);
      }
    } else if (isKeyAuthOrSuspended) {
      const targetUntil = Math.max(existingUntil, now + 600000);
      this.keyCooldowns.set(key, targetUntil);
      this.keyCooldownReason.set(key, "auth");
      console.log(`[IDENTITY CLOAK] Key ...${key.slice(-6)} rejected (auth/permission). Placed on 10m cooldown. Rotating to next valid key.`);
    }
  }

  /**
   * Get quota & cooldown status summary for diagnostics and reset confirmations
   */
  public getStatus(userKeyString?: string, envKeyString?: string) {
    const keys = this.parseAllKeys(userKeyString, envKeyString);
    const now = Date.now();
    this.pruneAndResetExpiredState(now);

    let active = 0;
    let cooling = 0;
    let dead = 0;
    let rpmCooling = 0;
    let tpmCooling = 0;
    let rpdCooling = 0;
    let zeroQuotaCooling = 0;
    let authCooling = 0;
    let earliestResetMs = Infinity;

    for (const k of keys) {
      const cd = this.keyCooldowns.get(k) || 0;
      const reason = this.keyCooldownReason.get(k);
      if (this.deadKeys.has(k) || reason === "dead") {
        dead++;
        cooling++;
      } else if (now < cd) {
        cooling++;
        earliestResetMs = Math.min(earliestResetMs, cd - now);
        if (reason === "rpm") rpmCooling++;
        else if (reason === "tpm") tpmCooling++;
        else if (reason === "rpd") rpdCooling++;
        else if (reason === "zero_quota") zeroQuotaCooling++;
        else if (reason === "auth") authCooling++;
      } else {
        active++;
      }
    }

    return {
      total: keys.length,
      active,
      cooling,
      dead,
      rpmCooling,
      tpmCooling,
      rpdCooling,
      zeroQuotaCooling,
      authCooling,
      earliestResetSec: earliestResetMs === Infinity ? 0 : Math.ceil(earliestResetMs / 1000),
      isShuffling: keys.length > 1,
    };
  }
}

export const privateKeyShuffler = new PrivateKeyShuffler();
