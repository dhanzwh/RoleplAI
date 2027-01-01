/**
 * Selects the Gemini Developer API version for chat generation.
 *
 * The current @google/genai SDK defaults the Gemini Developer API to stable v1.
 * Keep preview/experimental aliases and TTS models on v1beta where beta APIs
 * may still be required. A failed request can still use the server's alternate
 * version fallback.
 */
export function getPreferredGeminiApiVersion(modelName: string | undefined): "v1" | "v1beta" {
  const lower = (modelName || "").toLowerCase().trim();
  const requiresBeta =
    lower.includes("preview") ||
    lower.includes("experimental") ||
    lower.includes("latest") ||
    lower.includes("tts");

  return requiresBeta ? "v1beta" : "v1";
}

export function getAlternateGeminiApiVersion(currentVersion: "v1" | "v1beta"): "v1" | "v1beta" {
  return currentVersion === "v1beta" ? "v1" : "v1beta";
}
