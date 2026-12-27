/**
 * Universal safe storage, localforage wrapper, and UUID utilities with memory fallbacks.
 * Prevents SecurityError exceptions in restricted iframes, Safari incognito, and non-secure HTTP contexts.
 */
import localforage from "localforage";

// In-memory key-value fallback when localStorage / sessionStorage is blocked
const memoryStore = new Map<string, string>();
const sessionMemoryStore = new Map<string, string>();

export const safeLocalStorage = {
  getItem(key: string): string | null {
    try {
      if (typeof window !== "undefined" && window.localStorage) {
        return window.localStorage.getItem(key);
      }
    } catch {
      // Access denied or SecurityError in iframe
    }
    return memoryStore.get(key) || null;
  },

  setItem(key: string, value: string): void {
    try {
      if (typeof window !== "undefined" && window.localStorage) {
        window.localStorage.setItem(key, value);
      }
    } catch {
      // Access denied or SecurityError in iframe
    }
    memoryStore.set(key, value);
  },

  removeItem(key: string): void {
    try {
      if (typeof window !== "undefined" && window.localStorage) {
        window.localStorage.removeItem(key);
      }
    } catch {
      // Access denied or SecurityError in iframe
    }
    memoryStore.delete(key);
  },

  clear(): void {
    try {
      if (typeof window !== "undefined" && window.localStorage) {
        window.localStorage.clear();
      }
    } catch {
      // Access denied or SecurityError in iframe
    }
    memoryStore.clear();
  }
};

export const safeSessionStorage = {
  getItem(key: string): string | null {
    try {
      if (typeof window !== "undefined" && window.sessionStorage) {
        return window.sessionStorage.getItem(key);
      }
    } catch {
      // Access denied or SecurityError in iframe
    }
    return sessionMemoryStore.get(key) || null;
  },

  setItem(key: string, value: string): void {
    try {
      if (typeof window !== "undefined" && window.sessionStorage) {
        window.sessionStorage.setItem(key, value);
      }
    } catch {
      // Access denied or SecurityError in iframe
    }
    sessionMemoryStore.set(key, value);
  },

  removeItem(key: string): void {
    try {
      if (typeof window !== "undefined" && window.sessionStorage) {
        window.sessionStorage.removeItem(key);
      }
    } catch {
      // Access denied or SecurityError in iframe
    }
    sessionMemoryStore.delete(key);
  },

  clear(): void {
    try {
      if (typeof window !== "undefined" && window.sessionStorage) {
        window.sessionStorage.clear();
      }
    } catch {
      // Access denied or SecurityError in iframe
    }
    sessionMemoryStore.clear();
  }
};

/**
 * Universal safe localforage proxy that never crashes when IndexedDB is restricted.
 */
export const safeLocalforage = {
  async getItem<T>(key: string): Promise<T | null> {
    try {
      const val = await localforage.getItem<T>(key);
      if (val !== null && val !== undefined) return val;
    } catch (e) {
      console.warn(`[safeLocalforage] getItem("${key}") fallback:`, e);
    }
    // Fallback to safeLocalStorage
    try {
      const raw = safeLocalStorage.getItem(key);
      if (raw) return JSON.parse(raw) as T;
    } catch {}
    return null;
  },

  async setItem<T>(key: string, value: T): Promise<T> {
    // Synchronously mirror lightweight config data (<100KB) to safeLocalStorage FIRST
    // so concurrent readers (like getStoredGeminiApiKey or getEffectiveSettings) never read stale keys
    // while IndexedDB write is still pending.
    if (
      key !== "chat_sessions" && 
      key !== "token_stats_logs" && 
      key !== "tavern_lorebook_vector_cache_v2" && 
      key !== "tavern_lorebook_query_cache_v2"
    ) {
      try {
        let serialized = JSON.stringify(value);
        if (serialized.length >= 100000 && key === "app_settings" && value && typeof value === "object") {
          const { chatBgImage: _stripBg, ...lightweightSettings } = value as any;
          serialized = JSON.stringify(lightweightSettings);
        }
        if (serialized.length < 100000) {
          safeLocalStorage.setItem(key, serialized);
        }
      } catch {}
    }
    try {
      await localforage.setItem<T>(key, value);
    } catch (e) {
      console.warn(`[safeLocalforage] setItem("${key}") fallback:`, e);
    }
    return value;
  },

  async removeItem(key: string): Promise<void> {
    try {
      await localforage.removeItem(key);
    } catch {}
    try {
      safeLocalStorage.removeItem(key);
    } catch {}
  },

  async clear(): Promise<void> {
    try {
      await localforage.clear();
    } catch {}
    try {
      safeLocalStorage.clear();
    } catch {}
  }
};

/**
 * Universal safe UUID generator.
 * Works even in insecure contexts (HTTP) or restricted webviews where crypto.randomUUID is undefined.
 */
export function safeRandomUUID(): string {
  try {
    if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
      return crypto.randomUUID();
    }
    if (typeof crypto !== "undefined" && typeof crypto.getRandomValues === "function") {
      return (([1e7] as any) + -1e3 + -4e3 + -8e3 + -1e11).replace(/[018]/g, (c: number) =>
        (c ^ (crypto.getRandomValues(new Uint8Array(1))[0] & (15 >> (c / 4)))).toString(16)
      );
    }
  } catch {
    // Fallback to timestamp + random
  }
  return "uuid-" + Date.now().toString(36) + "-" + Math.random().toString(36).substring(2, 10);
}
