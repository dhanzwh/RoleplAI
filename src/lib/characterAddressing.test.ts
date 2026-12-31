import test from "node:test";
import assert from "node:assert/strict";
import { createCharacterAddressingNormalizer, normalizeCharacterAddressing } from "./characterAddressing";

test("collapses the duplicated Mas + Abang address for Dhanendra", () => {
  assert.equal(normalizeCharacterAddressing("Mas Abang Dhanendra tersenyum."), "Abang Dhanendra tersenyum.");
  assert.equal(normalizeCharacterAddressing("MAS   ABANG Dhanendra datang."), "Abang Dhanendra datang.");
});

test("keeps the valid single family and Javanese addresses", () => {
  assert.equal(normalizeCharacterAddressing("Abang Dhanendra datang."), "Abang Dhanendra datang.");
  assert.equal(normalizeCharacterAddressing("Mas Dhanendra datang."), "Mas Dhanendra datang.");
});

test("does not rewrite the same words when they refer to another person", () => {
  assert.equal(normalizeCharacterAddressing("Mas Abang Dhaniswara datang."), "Mas Abang Dhaniswara datang.");
});

test("normalizes the phrase even when provider chunks split it at any boundary", () => {
  const source = "Pekerja itu berkata, 'Mas Abang Dhanendra sudah tiba.' Lalu tersenyum.";
  for (let split = 0; split <= source.length; split++) {
    const normalizer = createCharacterAddressingNormalizer(12);
    const actual = normalizer.push(source.slice(0, split)) + normalizer.push(source.slice(split)) + normalizer.flush();
    assert.equal(actual, "Pekerja itu berkata, 'Abang Dhanendra sudah tiba.' Lalu tersenyum.", "split " + split);
  }
});

test("handles one-character streaming chunks without changing valid addresses", () => {
  const source = "Mas Dhanendra and Abang Dhanendra; Mas Abang Dhanendra.";
  const normalizer = createCharacterAddressingNormalizer(8);
  const actual = [...source].map((char) => normalizer.push(char)).join("") + normalizer.flush();
  assert.equal(actual, "Mas Dhanendra and Abang Dhanendra; Abang Dhanendra.");
});
