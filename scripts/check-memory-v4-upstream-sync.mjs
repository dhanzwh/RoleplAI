import fs from "node:fs";
import path from "node:path";

const upstreamRoot = path.resolve(process.argv[2] ?? "../roleplay-memory-engine");
const vendoredRoot = path.resolve("src/lib/memoryV4");

function listTypeScriptFiles(directory) {
  if (!fs.existsSync(directory) || !fs.statSync(directory).isDirectory()) {
    throw new Error(`Required synchronization directory does not exist: ${directory}`);
  }
  return fs.readdirSync(directory)
    .filter((name) => name.endsWith(".ts") && fs.statSync(path.join(directory, name)).isFile())
    .sort();
}

const upstreamFiles = listTypeScriptFiles(upstreamRoot).filter((name) => name !== "index.ts"); // The engine package barrel is not vendored because RoleplAI imports explicit modules directly.
const vendoredFiles = listTypeScriptFiles(vendoredRoot);
const upstreamSet = new Set(upstreamFiles);
const vendoredSet = new Set(vendoredFiles);
const allNames = [...new Set([...upstreamFiles, ...vendoredFiles])].sort();
const mismatches = [];

for (const name of allNames) {
  if (!upstreamSet.has(name)) {
    mismatches.push(`app-only: src/lib/memoryV4/${name}`);
    continue;
  }
  if (!vendoredSet.has(name)) {
    mismatches.push(`upstream-only: ${name}`);
    continue;
  }

  const upstream = fs.readFileSync(path.join(upstreamRoot, name));
  const vendored = fs.readFileSync(path.join(vendoredRoot, name));
  if (!upstream.equals(vendored)) mismatches.push(`content differs: ${name}`);
}

if (mismatches.length > 0) {
  console.error("Memory V4 source synchronization check failed:");
  for (const mismatch of mismatches) console.error(` - ${mismatch}`);
  console.error("Sync the canonical TypeScript modules from roleplay-memory-engine/main into src/lib/memoryV4/.");
  process.exitCode = 1;
} else {
  console.log(`Memory V4 synchronization check passed: all ${upstreamFiles.length} canonical TypeScript files match the vendored app copies byte-for-byte.`);
}
