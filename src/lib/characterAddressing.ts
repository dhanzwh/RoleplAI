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
      let safeLength = pending.length - retainedLength;

      // Never split the known multi-token honorific at the emission boundary.
      // If the safe prefix ends after "Mas" or "Mas Abang", retain that
      // partial phrase until the following chunk can complete it.
      const boundaryPrefix = pending.slice(0, safeLength);
      if (!/\\bMas[\\t ]+Abang[\\t ]+Dhanendra\\b/i.test(boundaryPrefix)) {
        // The cut may land inside any token, including "Mas" itself.
        // Retain a suffix only when it is a genuine prefix of the exact
        // known address, so unrelated names and ordinary words stay untouched.
        const earliestCandidate = Math.max(0, safeLength - 20);
        for (let start = earliestCandidate; start < safeLength; start++) {
          if (start > 0 && /[A-Za-z]/.test(boundaryPrefix[start - 1] || "")) continue;
          const partialAddress = boundaryPrefix.slice(start).replace(/[\\t ]+/g, " ").toLowerCase();
          if ("mas abang dhanendra".startsWith(partialAddress)) {
            safeLength = start;
            break;
          }
        }
      }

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
