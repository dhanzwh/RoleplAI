/**
 * Deterministic cleanup for a known duplicate honorific in the Dhanu family.
 *
 * "Abang" is the family's Indonesian sibling address; "Mas" is the Javanese
 * equivalent used by household staff. They are alternatives, not stackable
 * titles. When the model combines them for Dhanendra, prefer the family's
 * canonical "Abang Dhanendra" form. Other names and valid single titles are
 * intentionally untouched.
 */
export function normalizeCharacterAddressing(text: string): string {
  return String(text || "").replace(/\bMas[\t ]+Abang[\t ]+Dhanendra\b/gi, "Abang Dhanendra");
}

/**
 * Keeps a short suffix between streamed chunks so a phrase split by provider
 * token boundaries is normalized before it reaches the client.
 */
export function createCharacterAddressingNormalizer(retain = 96): {
  push: (chunk: string) => string;
  flush: () => string;
} {
  let pending = "";
  const retainedLength = Math.max(32, retain);
  return {
    push(chunk: string): string {
      pending += chunk || "";
      if (pending.length <= retainedLength) return "";
      const safeLength = pending.length - retainedLength;
      const safe = pending.slice(0, safeLength);
      pending = pending.slice(safeLength);
      return normalizeCharacterAddressing(safe);
    },
    flush(): string {
      const tail = normalizeCharacterAddressing(pending);
      pending = "";
      return tail;
    },
  };
}
