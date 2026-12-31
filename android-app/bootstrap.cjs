"use strict";

const fs = require("node:fs");
const path = require("node:path");

const configPath = process.argv[2];
if (!configPath) throw new Error("Missing RoleplAI Android runtime configuration path.");

const config = JSON.parse(fs.readFileSync(configPath, "utf8"));
const runtimeRoot = path.resolve(config.runtimeRoot);
const dataRoot = path.resolve(config.dataRoot);

process.env.NODE_ENV = "production";
process.env.ROLEPLAI_MOBILE = "1";
process.env.ROLEPLAI_MOBILE_TOKEN = String(config.token || "");
process.env.ROLEPLAI_NATIVE_MODEL_URL = config.nativeModelPort ? "http://127.0.0.1:" + Number(config.nativeModelPort) : "";
process.env.ROLEPLAI_DATA_DIR = dataRoot;
process.env.ROLEPLAI_READY_FILE = path.resolve(config.readyFile);
process.env.PORT = "0";
process.chdir(runtimeRoot);

process.on("uncaughtException", (error) => {
  console.error("[ANDROID RUNTIME] Uncaught exception:", error && error.stack || error);
});
process.on("unhandledRejection", (reason) => {
  console.error("[ANDROID RUNTIME] Unhandled rejection:", reason);
});

require(path.join(runtimeRoot, "dist", "server.cjs"));
