import { createHash } from "node:crypto";
import {
  cp,
  mkdir,
  readFile,
  readdir,
  rm,
  stat,
  writeFile,
} from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { execFileSync } from "node:child_process";

const root = fileURLToPath(new URL("..", import.meta.url));
const appAssets = path.join(root, "android-app/app/src/main/assets/roleplai");
const work = path.join(root, ".android-runtime-staging");

const run = (command, args, options = {}) =>
  execFileSync(command, args, { stdio: "inherit", ...options });

const serverBundle = path.join(root, "dist/server.cjs");
if (!(await stat(serverBundle).catch(() => null))) {
  throw new Error("dist/server.cjs is missing. Run npm run build before staging Android runtime.");
}

await rm(work, { recursive: true, force: true });
await mkdir(path.join(work, "dist"), { recursive: true });
await mkdir(path.join(work, "node_modules"), { recursive: true });
await cp(serverBundle, path.join(work, "dist/server.cjs"));

const runtimePackage = {
  name: "roleplai-android-runtime",
  private: true,
  version: "0.1.0",
  description: "Private Node.js runtime dependencies for the RoleplAI Android application.",
  dependencies: {
    "@google/genai": "3.12.0",
    dotenv: "17.4.1",
    express: "4.22.1",
    "node-fetch": "3.3.2"
  }
};
await writeFile(path.join(work, "package.json"), JSON.stringify(runtimePackage, null, 2) + "\n");
run("npm", [
  "install",
  "--prefix", work,
  "--omit=dev",
  "--ignore-scripts",
  "--no-audit",
  "--no-fund",
  "--package-lock=true"
], { cwd: root });

await rm(appAssets, { recursive: true, force: true });
await mkdir(appAssets, { recursive: true });
await cp(path.join(work, "dist"), path.join(appAssets, "dist"), { recursive: true });
await cp(path.join(work, "node_modules"), path.join(appAssets, "node_modules"), { recursive: true });
await cp(path.join(root, "android-app/bootstrap.cjs"), path.join(appAssets, "bootstrap.cjs"));

const files = [];
async function walk(directory, prefix = "") {
  for (const entry of await readdir(directory, { withFileTypes: true })) {
    if (entry.name === "bundle-files.txt" || entry.name === "bundle-version.txt") continue;
    const relative = prefix ? prefix + "/" + entry.name : entry.name;
    const full = path.join(directory, entry.name);
    if (entry.isDirectory()) await walk(full, relative);
    else if (entry.isFile()) files.push(relative);
  }
}
await walk(appAssets);
files.sort();

const digest = createHash("sha256");
for (const relative of files) {
  digest.update(relative + "\0");
  digest.update(await readFile(path.join(appAssets, relative)));
}
const version = digest.digest("hex");
await writeFile(path.join(appAssets, "bundle-files.txt"), files.join("\n") + "\n");
await writeFile(path.join(appAssets, "bundle-version.txt"), "0.1.0+" + version.slice(0, 16) + "\n");

console.log("RoleplAI Android runtime staged:");
console.log("  files:", files.length);
const totalBytes = (await Promise.all(files.map(async relative => (await stat(path.join(appAssets, relative))).size))).reduce((sum, size) => sum + size, 0);
console.log("  size:", (totalBytes / (1024 * 1024)).toFixed(1) + " MiB");
console.log("  bundle:", version.slice(0, 16));
