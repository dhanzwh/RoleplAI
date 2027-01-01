import test from "node:test";
import assert from "node:assert/strict";
import { getAlternateGeminiApiVersion, getPreferredGeminiApiVersion } from "./geminiApiVersion";

test("uses the stable Gemini Developer API v1 for stable model IDs", () => {
  assert.equal(getPreferredGeminiApiVersion("gemini-2.5-flash"), "v1");
  assert.equal(getPreferredGeminiApiVersion("gemini-3.8-flash"), "v1");
  assert.equal(getPreferredGeminiApiVersion("gemma-3-27b-it"), "v1");
  assert.equal(getPreferredGeminiApiVersion(undefined), "v1");
});

test("keeps preview, experimental, latest and TTS model aliases on v1beta", () => {
  assert.equal(getPreferredGeminiApiVersion("gemini-2.5-flash-preview-05-20"), "v1beta");
  assert.equal(getPreferredGeminiApiVersion("gemini-experimental"), "v1beta");
  assert.equal(getPreferredGeminiApiVersion("gemini-flash-latest"), "v1beta");
  assert.equal(getPreferredGeminiApiVersion("gemini-2.5-flash-tts"), "v1beta");
});

test("alternate API version always selects the other supported endpoint", () => {
  assert.equal(getAlternateGeminiApiVersion("v1"), "v1beta");
  assert.equal(getAlternateGeminiApiVersion("v1beta"), "v1");
});
