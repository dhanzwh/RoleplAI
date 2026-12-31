/**
 * Roleplay Memory Engine (Alpha) — Host Application Integration Adapter.
 *
 * Bridges the canonical alpha modules (imported verbatim from
 * https://github.com/dhanzwh/roleplay-memory-engine into ./memoryV4/) with the
 * existing Express + React roleplay server while keeping legacy
 * `src/lib/lorebookMemoryEngine.ts` completely untouched.
 *
 * Design guarantees for future coding agents:
 * 1. IMMUTABLE LOREBOOK: Original lorebook strings/files are treated strictly
 *    as read-only source material. Every sync calculates SHA-256 before and
 *    after import and verifies both hashes match.
 * 2. SEPARATE DERIVED STORAGE: Snapshots (`.snapshot.json`), binary semantic
 *    sidecars (`.semantic.rpmi`), audit logs (`.audit.json`), and rollback
 *    backups live strictly under `data/memory-v4/` (confined with path
 *    resolution + trailing separator checks against path traversal).
 * 3. EXPLICIT FALLBACK: Optional Jina-ColBERT-v2 semantic retrieval via
 *    `AndroidColbertSemanticAdapter` is wired when a native bridge and `.rpmi`
 *    index are supplied; otherwise the adapter explicitly falls back to BM25F
 *    and records a clear diagnostic warning.
 * 4. SAFE MIGRATIONS & ROLLBACK: Loads v3 (v3.9/alpha), v2 (v3.8), and v1 (v3.7)
 *    campaign snapshots via `RoleplayMemoryEngine.fromJSON` and automatically
 *    writes a rollback backup before any restore, import, or migration overwrite.
 * 5. DETERMINISTIC GUARDS: Preserves character knowledge isolation, country
 *    identity locks (Sweden vs Switzerland, etc.), episodic separation,
 *    causal recall (only when explicit seed episode ID is provided), and
 *    speaker voice constraints (e.g. Satria Dirgantara, Pak Ujang).
 */

import crypto from "crypto";
import fs from "fs";
import path from "path";
import type { Chunk } from "./memoryV4/lorebookSearch";
import { createNpcProfileCandidatesFromLorebook } from "./memoryV4/npcProfile";
import type { NpcProfileEvolution, NpcProfileReviewStatus } from "./memoryV4/npcProfile";
import type { WorldEntityInput, WorldFactInput, WorldReviewStatus } from "./memoryV4/temporalWorldState";
import type { KnowledgeEvent, KnowledgeEventInput, KnowledgeUtteranceInput } from "./memoryV4/knowledgeGraph";
import type { MemoryIngestInput, MemoryRecord, MemoryReviewStatus } from "./memoryV4/memoryIntelligence";
import type { StoryTimeAnchorInput } from "./memoryV4/relativeStoryTime";
import { buildStructuredLoreSearchText } from "./memoryV4/lorebookStructure";
import type { StructuredLoreEntry } from "./memoryV4/lorebookStructure";
import {
  RoleplayMemoryEngine,
  type LegacyMemoryEngineSnapshot,
  type LegacyV2MemoryEngineSnapshot,
  type LegacyV3MemoryEngineSnapshot,
  type LegacyV4MemoryEngineSnapshot,
  type LegacyV5MemoryEngineSnapshot,
  type MemoryContextOptions,
  type MemoryContextResult,
  type MemoryEngineSnapshot,
} from "./memoryV4/roleplayMemoryEngine";
import { SemanticRetrievalIndex } from "./memoryV4/semanticRetrieval";
import { DenseSemanticIndex, OnDeviceDenseRetrieval } from "./memoryV4/onDeviceDenseRetrieval";
import { createAndroidNativeModelBridge, type AndroidNativeModelBridge } from "./memoryV4/androidNativeModelBridge";
import {
  AndroidColbertSemanticAdapter,
  type AndroidColbertBridge,
} from "./memoryV4/androidSemanticBridge";
import { JINA_COLBERT_V2_ANDROID } from "./memoryV4/semanticModelConfig";
import type { VoiceDirective, VoiceSceneContext, VoiceValidationResult } from "./memoryV4/characterVoice";
import type { GeographicOutputValidation } from "./memoryV4/geographicIdentity";
import { estimateTokenCount } from "./tokenUtils";
import { registerEnvironmentalActivity as registerEnvironmentalActivityRecord } from "./memoryV4/environmentalGrounding";
import type { EnvironmentalActivityInput } from "./memoryV4/environmentalGrounding";
import type { RoleplayModeProfile, RoleplayModeResolution } from "./memoryV4/roleplayMode";

/** Supported persisted campaign snapshot union for backward-compatible restores. */
export type AnyMemoryV4Snapshot =
  | MemoryEngineSnapshot
  | LegacyV5MemoryEngineSnapshot
  | LegacyV4MemoryEngineSnapshot
  | LegacyV3MemoryEngineSnapshot
  | LegacyV2MemoryEngineSnapshot
  | LegacyMemoryEngineSnapshot;

export interface LorebookImmutabilityAudit {
  sessionId: string;
  lorebookSha256Before: string;
  lorebookSha256After: string;
  unchanged: boolean;
  chunkCount: number;
  sourceRevision: string;
  syncedAt: string;
}

export interface MemoryV4BackupEntry {
  backupId: string;
  reason: string;
  createdAt: string;
  sizeBytes: number;
  snapshotVersion: number;
}

export interface MemoryV4SessionStatus {
  sessionId: string;
  engineVersion: "alpha";
  snapshotSchemaVersion: 6;
  roleplayMode: RoleplayModeProfile | null;
  recordsCount: number;
  revision: number;
  episodesCount: number;
  countriesCount: number;
  voiceProfiles: string[];
  npcProfiles: string[];
  socialRelationships: number;
  worldEntities: number;
  activeWorldFacts: number;
  npcProfileEvolutions: number;
  npcKnowledgeGrants: number;
  retrievalMode: "embeddinggemma-qwen-hybrid" | "embeddinggemma-dense" | "colbert-hybrid" | "bm25f-fallback";
  denseSemanticIndexLoaded: boolean;
  denseSemanticDocumentsCount: number;
  nativeDenseBridgeAttached: boolean;
  colbertModel: {
    modelId: string;
    androidArtifactId: string;
    artifactBytes: number;
    artifactSha256: string;
    vectorDimension: number;
    maxQueryTokens: number;
    recommendedDocumentTokens: number;
    license: string;
    usage: string;
    attribution: string;
    onnxRuntimeVersion: string;
  };
  semanticIndexLoaded: boolean;
  semanticDocumentsCount: number;
  nativeBridgeAttached: boolean;
  lastLorebookAudit: LorebookImmutabilityAudit | null;
  backups: MemoryV4BackupEntry[];
  warnings: string[];
}

export interface MemoryV4TurnOptions {
  sessionId: string;
  query: string;
  lorebook?: string;
  recentMessages?: Array<{ role: "user" | "model"; text: string }>;
  storyTimeAnchor?: StoryTimeAnchorInput;
  strictKnowledge?: boolean;
  perspectiveCharacterIds?: string[];
  activeSpeakerIds?: string[];
  addresseeIds?: string[];
  sceneContext?: VoiceSceneContext;
  activeWorldEntityIds?: string[];
  includeWorldEvolution?: boolean;
  includePlannedWorldChanges?: boolean;
  requestedLanguage?: string;
  environmentLanguage?: string;
  recallFromEpisodeId?: string;
  includeCausalRecall?: boolean;
  tokenBudget?: number;
  maxItems?: number;
  maxEpisodes?: number;
}

export interface MemoryV4TurnResult {
  context: MemoryContextResult;
  voiceDirectives: VoiceDirective[];
  promptBlock: string;
  retrievalMode: "embeddinggemma-qwen-hybrid" | "embeddinggemma-dense" | "colbert-hybrid" | "bm25f-fallback";
  countryLockIds: string[];
  lorebookAudit: LorebookImmutabilityAudit | null;
  warnings: string[];
}

export interface MemoryV4OutputValidationResult {
  geography: GeographicOutputValidation;
  voices: VoiceValidationResult[];
  valid: boolean;
  warnings: string[];
}

interface SessionState {
  engine: RoleplayMemoryEngine;
  semanticIndex: SemanticRetrievalIndex | null;
  nativeBridge: AndroidColbertBridge | null;
  denseIndex: DenseSemanticIndex;
  lastLorebookHash: string | null;
  lastAudit: LorebookImmutabilityAudit | null;
}

const DEFAULT_BASE_DIR = process.env.ROLEPLAI_DATA_DIR
  ? path.resolve(process.env.ROLEPLAI_DATA_DIR, "memory-v4")
  : path.resolve(process.cwd(), "data", "memory-v4");
const MAX_BACKUPS_PER_SESSION = 20;
const IMMUTABLE_LOREBOOK_NAMESPACE = "lorebook:immutable";

export function computeSha256(input: string | Uint8Array): string {
  return crypto.createHash("sha256").update(input).digest("hex");
}

/**
 * Sanitizes an untrusted sessionId into a safe filename stem so user-supplied
 * IDs can never escape `data/memory-v4/` via `..`, `/`, or null bytes.
 */
export function sanitizeSessionId(rawSessionId: string): string {
  const trimmed = String(rawSessionId || "default").trim();
  const safeChars = trimmed.replace(/[^a-zA-Z0-9_-]/g, "_").replace(/_+/g, "_").slice(0, 64);
  const digest = computeSha256(trimmed).slice(0, 12);
  if (!safeChars || safeChars === "_" || safeChars === trimmed && /^\.+$/.test(trimmed)) {
    return `session_${digest}`;
  }
  return safeChars === trimmed ? safeChars : `${safeChars}_${digest}`;
}

/**
 * Resolves a file path strictly inside `baseDir` and verifies the boundary
 * with a trailing `path.sep` check to prevent path traversal.
 */
function resolveConfinedPath(baseDir: string, ...segments: string[]): string {
  const normalizedBase = path.resolve(baseDir);
  const resolved = path.resolve(normalizedBase, ...segments);
  if (!resolved.startsWith(normalizedBase + path.sep)) {
    throw new Error("Invalid session storage path outside confined memory-v4 directory.");
  }
  return resolved;
}

/**
 * Deterministic, read-only lorebook splitter producing `Chunk[]` compatible
 * with `RoleplayMemoryEngine.importLorebookChunks`.
 *
 * It never modifies the caller's original string or attempts to rewrite lore
 * entries. Each chunk receives a stable content-order ID and extracted header
 * keywords so BM25F/graph expansion can index sections accurately.
 */
export function splitImmutableLorebookIntoChunks(rawLorebook: string): Chunk[] {
  if (!rawLorebook || !rawLorebook.trim()) return [];

  // Work strictly over read-only line slices; never alter original input reference.
  const lines = rawLorebook.split(/\r?\n/);
  const sections: Array<{ title: string; bodyLines: string[] }> = [];
  let currentTitle = "Lorebook Section";
  let currentLines: string[] = [];

  const headingPattern = /^(?:#{1,4}\s+(.+)|\[([^\]]{2,90})\]|={3,}\s*(.+?)\s*={3,}|-{3,}\s*(.+?)\s*-{3,})$/;

  const flush = () => {
    const body = currentLines.join("\n").trim();
    if (!body) {
      currentLines = [];
      return;
    }
    // Event headers are hard entry boundaries. Keep each dated occurrence as
    // its own source-backed chunk so participants, place and time metadata can
    // be extracted independently instead of being blended across adjacent scenes.
    const eventMarkers = [...body.matchAll(/^\s*(?:[-*]\s*)?\[Event\s+\d{1,2}[/-]\d{1,2}[/-]\d{4}[^\]]*\]\s*:/gim)];
    if (eventMarkers.length > 0) {
      for (let i = 0; i < eventMarkers.length; i++) {
        const start = i === 0 ? 0 : (eventMarkers[i].index ?? 0);
        const end = i + 1 < eventMarkers.length ? (eventMarkers[i + 1].index ?? body.length) : body.length;
        const entryText = body.slice(start, end).trim();
        if (!entryText) continue;
        const markerLabel = eventMarkers[i][0].replace(/^\s*[-*]\s*/, "").replace(/\s*:\s*$/, "").slice(0, 72);
        sections.push({
          title: eventMarkers.length === 1 ? currentTitle : `${currentTitle} | ${markerLabel}`,
          bodyLines: [entryText],
        });
      }
      currentLines = [];
      return;
    }

    // Bound very large non-event sections into deterministic ~1800-char segments without mutating wording.
    const maxChars = 1800;
    if (body.length <= maxChars) {
      sections.push({ title: currentTitle, bodyLines: [body] });
    } else {
      const paragraphs = body.split(/\n{2,}/);
      let buf = "";
      let partIdx = 1;
      for (const para of paragraphs) {
        if (!para.trim()) continue;
        if (buf && buf.length + para.length + 2 > maxChars) {
          sections.push({
            title: `${currentTitle} (Part ${partIdx})`,
            bodyLines: [buf.trim()],
          });
          buf = para;
          partIdx++;
        } else {
          buf = buf ? `${buf}\n\n${para}` : para;
        }
      }
      if (buf.trim()) {
        sections.push({
          title: partIdx > 1 ? `${currentTitle} (Part ${partIdx})` : currentTitle,
          bodyLines: [buf.trim()],
        });
      }
    }
    currentLines = [];
  };

  for (const line of lines) {
    const match = line.trim().match(headingPattern);
    if (match) {
      const candidateTitle = (match[1] || match[2] || match[3] || match[4] || "").trim();
      if (candidateTitle && candidateTitle.length <= 120) {
        flush();
        currentTitle = candidateTitle;
        continue;
      }
    }
    currentLines.push(line);
  }
  flush();

  return sections.map((section, idx) => {
    const text = section.bodyLines.join("\n");
    const keys = Array.from(
      new Set(
        section.title
          .split(/[^a-zA-Z0-9\u00C0-\u024F]+/)
          .map((token) => token.trim().toLowerCase())
          .filter((token) => token.length >= 3 && token !== "part" && token !== "section" && token !== "lorebook")
      )
    ).slice(0, 12);

    return {
      id: `chunk-${String(idx + 1).padStart(4, "0")}`,
      title: section.title,
      text,
      keys,
      order: idx + 1,
      kind: "canon",
      // Leave `knowledge` undefined (public world canon unless explicit metadata exists)
      // while strict-mode callers still enforce explicit perspective checks.
    };
  });
}

function parseIdList(value: string[] | string | undefined): string[] {
  if (!value) return [];
  if (Array.isArray(value)) {
    return Array.from(new Set(value.map((s) => String(s || "").trim()).filter(Boolean)));
  }
  return Array.from(
    new Set(
      String(value)
        .split(/[,;\n]+/)
        .map((s) => s.trim())
        .filter(Boolean)
    )
  );
}

/**
 * Validates that a parsed snapshot object matches v1, v2, or v3 schemas before
 * handing it to `RoleplayMemoryEngine.fromJSON`.
 */
function validateSnapshotPayload(payload: unknown): AnyMemoryV4Snapshot {
  if (!payload || typeof payload !== "object") {
    throw new Error("Snapshot payload must be a JSON object.");
  }
  const obj = payload as Record<string, unknown>;
  const version = obj.version;
  if (version !== 1 && version !== 2 && version !== 3 && version !== 4 && version !== 5 && version !== 6) {
    throw new Error(`Unsupported Memory Engine snapshot version: ${String(version)}. Expected 1, 2, 3, 4, 5, or 6.`);
  }
  if (!Array.isArray(obj.records)) {
    throw new Error("Snapshot is missing valid 'records' array.");
  }
  if (!obj.indexManifest || typeof obj.indexManifest !== "object") {
    throw new Error("Snapshot is missing valid 'indexManifest' object.");
  }
  return payload as AnyMemoryV4Snapshot;
}

export class MemoryV4HostManager {
  private readonly baseDir: string;
  private readonly nativeDenseBridge: AndroidNativeModelBridge | null;
  private readonly backupsDir: string;
  private readonly sessions = new Map<string, SessionState>();

  constructor(baseDir: string = DEFAULT_BASE_DIR) {
    this.baseDir = path.resolve(baseDir);
    this.nativeDenseBridge = process.env.ROLEPLAI_NATIVE_MODEL_URL ? createAndroidNativeModelBridge(process.env.ROLEPLAI_NATIVE_MODEL_URL) : null;
    this.backupsDir = resolveConfinedPath(this.baseDir, "backups");
    this.ensureDirs();
  }

  private ensureDirs(): void {
    fs.mkdirSync(this.baseDir, { recursive: true });
    fs.mkdirSync(this.backupsDir, { recursive: true });
  }

  private getSessionPaths(sessionId: string) {
    const safeId = sanitizeSessionId(sessionId);
    return {
      safeId,
      snapshotPath: resolveConfinedPath(this.baseDir, `${safeId}.snapshot.json`),
      sidecarPath: resolveConfinedPath(this.baseDir, `${safeId}.semantic.rpmi`),
      auditPath: resolveConfinedPath(this.baseDir, `${safeId}.audit.json`),
      denseIndexPath: resolveConfinedPath(this.baseDir, `${safeId}.dense.json`),
    };
  }

  /**
   * Loads an existing session from disk (supporting v1/v2 → v3 migration) or
   * initializes a fresh `RoleplayMemoryEngine` with core geography and voice rules.
   */
  public getOrLoadSession(sessionId: string): SessionState {
    const { safeId, snapshotPath, sidecarPath, auditPath, denseIndexPath } = this.getSessionPaths(sessionId);
    const cached = this.sessions.get(safeId);
    if (cached) return cached;

    let engine: RoleplayMemoryEngine | null = null;
    if (fs.existsSync(snapshotPath)) {
      try {
        const raw = fs.readFileSync(snapshotPath, "utf8");
        const parsed = validateSnapshotPayload(JSON.parse(raw));
        if (parsed.version !== 6) {
          this.writeBackupFromFile(safeId, snapshotPath, `pre-migration-schema-${parsed.version}-to-6`);
        }
        engine = RoleplayMemoryEngine.fromJSON(parsed);
        if (parsed.version !== 6) {
          this.persistSnapshot(safeId, engine);
        }
      } catch (err) {
        console.warn(`[MEMORY ALPHA] Failed to restore snapshot for ${safeId}, initializing clean engine:`, err);
      }
    }

    if (!engine) {
      engine = new RoleplayMemoryEngine();
    }

    let semanticIndex: SemanticRetrievalIndex | null = null;
    if (fs.existsSync(sidecarPath)) {
      try {
        const bytes = fs.readFileSync(sidecarPath);
        semanticIndex = SemanticRetrievalIndex.fromBinary(new Uint8Array(bytes));
      } catch (err) {
        console.warn(`[MEMORY ALPHA] Failed to restore .rpmi sidecar for ${safeId}; continuing with BM25F fallback:`, err);
      }
    }

    let denseIndex = new DenseSemanticIndex(768);
    if (fs.existsSync(denseIndexPath)) {
      try {
        denseIndex = DenseSemanticIndex.fromJSON(JSON.parse(fs.readFileSync(denseIndexPath, "utf8")));
      } catch (error) {
        console.warn(`[MEMORY ALPHA] Failed to restore dense sidecar for ${safeId}; it will be rebuilt from lorebook sources:`, error);
      }
    }

    let lastAudit: LorebookImmutabilityAudit | null = null;
    if (fs.existsSync(auditPath)) {
      try {
        lastAudit = JSON.parse(fs.readFileSync(auditPath, "utf8")) as LorebookImmutabilityAudit;
      } catch {
        lastAudit = null;
      }
    }

    const state: SessionState = {
      engine,
      semanticIndex,
      nativeBridge: null,
      denseIndex,
      lastLorebookHash: lastAudit?.lorebookSha256After || null,
      lastAudit,
    };
    this.sessions.set(safeId, state);
    return state;
  }

  private persistDenseIndex(safeId: string, index: DenseSemanticIndex): void {
    this.ensureDirs();
    const target = resolveConfinedPath(this.baseDir, `${safeId}.dense.json`);
    const tmp = resolveConfinedPath(this.baseDir, `${safeId}.dense.json.tmp`);
    if (index.size === 0) {
      if (fs.existsSync(tmp)) fs.unlinkSync(tmp);
      if (fs.existsSync(target)) fs.unlinkSync(target);
      return;
    }
    fs.writeFileSync(tmp, JSON.stringify(index.toJSON()), "utf8");
    fs.renameSync(tmp, target);
  }

  private persistSnapshot(safeId: string, engine: RoleplayMemoryEngine): void {
    this.ensureDirs();
    const target = resolveConfinedPath(this.baseDir, `${safeId}.snapshot.json`);
    const tmp = resolveConfinedPath(this.baseDir, `${safeId}.snapshot.json.tmp`);
    const serialized = JSON.stringify(engine.toJSON(), null, 2);
    // Atomic write-then-rename protects campaign snapshots from partial writes.
    fs.writeFileSync(tmp, serialized, "utf8");
    fs.renameSync(tmp, target);
  }

  /** Persists the derived semantic sidecar atomically after source lifecycle changes. */
  private persistSemanticIndex(safeId: string, index: SemanticRetrievalIndex): void {
    this.ensureDirs();
    const target = resolveConfinedPath(this.baseDir, `${safeId}.semantic.rpmi`);
    const tmp = resolveConfinedPath(this.baseDir, `${safeId}.semantic.rpmi.tmp`);
    if (index.size === 0) {
      if (fs.existsSync(tmp)) fs.unlinkSync(tmp);
      if (fs.existsSync(target)) fs.unlinkSync(target);
      return;
    }
    fs.writeFileSync(tmp, index.toBinary());
    fs.renameSync(tmp, target);
  }

  /**
   * Removes vectors whenever the authoritative source ledger reports a
   * changed, added, or removed record. A changed text can retain the same
   * sourceRevision and stable segment ID, so revision strings alone are not
   * sufficient to decide whether an embedding is still valid.
   */
  private invalidateSemanticDocuments(safeId: string, state: SessionState, recordIds: string[]): number {
    if (recordIds.length === 0) return 0;
    let removed = 0;
    if (state.semanticIndex) {
      for (const recordId of new Set(recordIds)) {
        if (state.semanticIndex.remove(recordId)) removed++;
      }
      if (removed > 0) this.persistSemanticIndex(safeId, state.semanticIndex);
    }
    const denseRemoved = state.denseIndex.removeMany(recordIds);
    if (denseRemoved.length > 0) this.persistDenseIndex(safeId, state.denseIndex);
    return removed + denseRemoved.length;
  }

  private persistAudit(safeId: string, audit: LorebookImmutabilityAudit): void {
    this.ensureDirs();
    const target = resolveConfinedPath(this.baseDir, `${safeId}.audit.json`);
    const tmp = resolveConfinedPath(this.baseDir, `${safeId}.audit.json.tmp`);
    fs.writeFileSync(tmp, JSON.stringify(audit, null, 2), "utf8");
    fs.renameSync(tmp, target);
  }

  private writeBackupFromFile(safeId: string, sourceFile: string, reason: string): MemoryV4BackupEntry | null {
    if (!fs.existsSync(sourceFile)) return null;
    const raw = fs.readFileSync(sourceFile, "utf8");
    let snapshotVersion = 3;
    try {
      const parsed = JSON.parse(raw);
      if (typeof parsed?.version === "number") snapshotVersion = parsed.version;
    } catch {
      snapshotVersion = 0;
    }
    return this.writeBackupFromString(safeId, raw, reason, snapshotVersion);
  }

  private writeBackupFromString(
    safeId: string,
    rawJson: string,
    reason: string,
    snapshotVersion: number
  ): MemoryV4BackupEntry {
    this.ensureDirs();
    const cleanReason = reason.replace(/[^a-zA-Z0-9_-]/g, "-").slice(0, 32) || "manual";
    const stamp = new Date().toISOString().replace(/[:.]/g, "-");
    const backupId = `${stamp}_${cleanReason}`;
    const backupFile = resolveConfinedPath(this.backupsDir, `${safeId}.${backupId}.snapshot.json`);
    fs.writeFileSync(backupFile, rawJson, "utf8");
    this.pruneOldBackups(safeId);
    const stat = fs.statSync(backupFile);
    return {
      backupId,
      reason: cleanReason,
      createdAt: stat.mtime.toISOString(),
      sizeBytes: stat.size,
      snapshotVersion,
    };
  }

  private pruneOldBackups(safeId: string): void {
    const entries = this.listBackupsForSafeId(safeId);
    if (entries.length <= MAX_BACKUPS_PER_SESSION) return;
    const toRemove = entries.slice(MAX_BACKUPS_PER_SESSION);
    for (const entry of toRemove) {
      try {
        const filePath = resolveConfinedPath(this.backupsDir, `${safeId}.${entry.backupId}.snapshot.json`);
        if (fs.existsSync(filePath)) fs.unlinkSync(filePath);
      } catch {
        // Ignore cleanup errors for individual old backups.
      }
    }
  }

  private listBackupsForSafeId(safeId: string): MemoryV4BackupEntry[] {
    if (!fs.existsSync(this.backupsDir)) return [];
    const prefix = `${safeId}.`;
    const suffix = ".snapshot.json";
    const files = fs
      .readdirSync(this.backupsDir)
      .filter((name) => name.startsWith(prefix) && name.endsWith(suffix));

    const results: MemoryV4BackupEntry[] = [];
    for (const name of files) {
      const backupId = name.slice(prefix.length, name.length - suffix.length);
      if (!/^[a-zA-Z0-9_-]+$/.test(backupId)) continue;
      const fullPath = resolveConfinedPath(this.backupsDir, name);
      const stat = fs.statSync(fullPath);
      let snapshotVersion = 3;
      const parts = backupId.split("_");
      const reason = parts.slice(1).join("_") || "snapshot";
      try {
        const head = fs.readFileSync(fullPath, "utf8").slice(0, 128);
        const match = head.match(/"version"\s*:\s*(\d+)/);
        if (match) snapshotVersion = Number(match[1]);
      } catch {
        snapshotVersion = 0;
      }
      results.push({
        backupId,
        reason,
        createdAt: stat.mtime.toISOString(),
        sizeBytes: stat.size,
        snapshotVersion,
      });
    }

    return results.sort((a, b) => b.createdAt.localeCompare(a.createdAt));
  }

  /**
   * Attaches an optional Android ONNX ColBERT native bridge for a session.
   * Server-side Node runtime does not execute `onnxruntime-android`; this hook
   * exists for host/bridge testing and future Android/WebView integration.
   */
  public attachColbertBridge(sessionId: string, bridge: AndroidColbertBridge | null): void {
    const state = this.getOrLoadSession(sessionId);
    state.nativeBridge = bridge;
  }

  /**
   * Reads the raw lorebook immutably, verifies SHA-256 before and after chunking
   * and import, and stores ONLY derived memory records/index metadata in
   * `data/memory-v4/`.
   */
  public syncLorebookReadOnly(
    sessionId: string,
    rawLorebook: string,
    options?: { force?: boolean }
  ): LorebookImmutabilityAudit {
    const { safeId } = this.getSessionPaths(sessionId);
    const state = this.getOrLoadSession(sessionId);

    const lorebookSha256Before = computeSha256(rawLorebook);
    if (
      !options?.force &&
      state.lastLorebookHash === lorebookSha256Before &&
      state.lastAudit
    ) {
      // Upgrade existing v4.5 sessions too: seed missing profile candidates even when lorebook bytes are unchanged.
      let addedCandidates = false;
      for (const candidate of createNpcProfileCandidatesFromLorebook(rawLorebook)) {
        const existing = state.engine.npcProfiles.get(candidate.characterId);
        if (!existing || (existing.reviewStatus === "candidate" && existing.source.startsWith("lorebook-catalog:"))) {
          if (!existing) addedCandidates = true;
          state.engine.registerNpcProfile(candidate);
        }
      }
      if (addedCandidates) this.persistSnapshot(safeId, state.engine);
      return state.lastAudit;
    }

    const chunks = splitImmutableLorebookIntoChunks(rawLorebook);
    const sourceRevision = `sha256:${lorebookSha256Before.slice(0, 16)}`;

    // Import into the alpha facade under a dedicated immutable namespace.
    // Other sources (e.g. derived turns, curated episodes) remain preserved.
    const importResult = state.engine.importLorebookChunks(IMMUTABLE_LOREBOOK_NAMESPACE, chunks, sourceRevision);
    this.invalidateSemanticDocuments(safeId, state, [
      ...importResult.index.added,
      ...importResult.index.updated,
      ...importResult.index.removed,
    ]);
    // Reuse the existing deterministic entity catalogue to seed review-only NPC profiles.
    // Existing accepted/manual profiles are never overwritten by lorebook refreshes.
    const profileCandidates = createNpcProfileCandidatesFromLorebook(rawLorebook);
    for (const candidate of profileCandidates) {
      const existing = state.engine.npcProfiles.get(candidate.characterId);
      if (!existing || (existing.reviewStatus === "candidate" && existing.source.startsWith("lorebook-catalog:"))) {
        state.engine.registerNpcProfile(candidate);
      }
    }

    const lorebookSha256After = computeSha256(rawLorebook);
    if (lorebookSha256Before !== lorebookSha256After) {
      throw new Error("CRITICAL: Immutable lorebook SHA-256 changed during sync.");
    }

    const audit: LorebookImmutabilityAudit = {
      sessionId: safeId,
      lorebookSha256Before,
      lorebookSha256After,
      unchanged: lorebookSha256Before === lorebookSha256After,
      chunkCount: chunks.length,
      sourceRevision,
      syncedAt: new Date().toISOString(),
    };

    state.lastLorebookHash = lorebookSha256After;
    state.lastAudit = audit;
    this.persistSnapshot(safeId, state.engine);
    this.persistAudit(safeId, audit);
    return audit;
  }

  /**
   * Ingests one immutable source turn under a stable host-provided ID.
   * Re-ingesting the same ID replaces its derived segments, making retries and
   * edits idempotent without rewriting the original source text.
   */
  /** Ingests a batch of source turns and persists one session snapshot. */
  public ingestSourceMessages(
    sessionId: string,
    inputs: MemoryIngestInput[]
  ): { sourcesCount: number; recordsCount: number; revision: number } {
    const { safeId } = this.getSessionPaths(sessionId);
    const state = this.getOrLoadSession(sessionId);
    let recordsCount = 0;
    const changedRecordIds = new Set<string>();
    for (const input of inputs) {
      const result = state.engine.ingest(input);
      recordsCount += result.records.length;
      for (const id of [...result.index.added, ...result.index.updated, ...result.index.removed]) {
        changedRecordIds.add(id);
      }
    }
    this.invalidateSemanticDocuments(safeId, state, [...changedRecordIds]);
    if (inputs.length > 0) this.persistSnapshot(safeId, state.engine);
    return { sourcesCount: inputs.length, recordsCount, revision: state.engine.currentRevision };
  }
  public ingestSourceMessage(
    sessionId: string,
    input: MemoryIngestInput
  ): { recordsCount: number; revision: number; sourceId: string } {
    const { safeId } = this.getSessionPaths(sessionId);
    const state = this.getOrLoadSession(sessionId);
    const result = state.engine.ingest(input);
    this.invalidateSemanticDocuments(safeId, state, [
      ...result.index.added,
      ...result.index.updated,
      ...result.index.removed,
    ]);
    this.persistSnapshot(safeId, state.engine);
    return {
      recordsCount: result.records.length,
      revision: state.engine.currentRevision,
      sourceId: input.id,
    };
  }

  /**
   * Removes every derived segment for one exact source message. This is the
   * host's rewind/delete hook; unrelated messages and episode records survive.
   */
  public removeSourceMessage(
    sessionId: string,
    sourceId: string
  ): { removedCount: number; revision: number } {
    const { safeId } = this.getSessionPaths(sessionId);
    const state = this.getOrLoadSession(sessionId);
    const removedIds = state.engine.removeSource(sourceId);
    const removedCount = removedIds.length;
    this.invalidateSemanticDocuments(safeId, state, removedIds);
    if (removedCount > 0) this.persistSnapshot(safeId, state.engine);
    return { removedCount, revision: state.engine.currentRevision };
  }

  /** Lists source-backed records for the host candidate-review surface. */
  public listMemoryRecords(sessionId: string, filters?: { sourceId?: string; reviewStatus?: MemoryReviewStatus }): MemoryRecord[] {
    const state = this.getOrLoadSession(sessionId);
    return state.engine.list(filters?.sourceId).filter((record) => !filters?.reviewStatus || record.reviewStatus === filters.reviewStatus);
  }
  /** Saves a human-reviewed metadata overlay while preserving the imported lorebook prose byte-for-byte. */
  public updateLorebookEntryMetadata(
    sessionId: string,
    entryId: string,
    patch: Partial<StructuredLoreEntry>,
    reviewedBy = "user",
  ): { record: MemoryRecord; backup: MemoryV4BackupEntry } {
    const { safeId } = this.getSessionPaths(sessionId);
    const state = this.getOrLoadSession(sessionId);
    const existing = state.engine.get(entryId);
    if (!existing || existing.sourceType !== "immutable-lorebook" || !existing.lorebookStructure) {
      throw new Error("Unknown structured lorebook entry.");
    }
    const backup = this.createBackup(sessionId, "before-lorebook-metadata-edit");
    const record = state.engine.updateLorebookStructure(entryId, patch, reviewedBy);
    this.invalidateSemanticDocuments(safeId, state, [entryId]);
    this.persistSnapshot(safeId, state.engine);
    return { record, backup };
  }

  /** Registers an accepted/candidate NPC identity profile for this campaign. */
  public registerNpcProfile(sessionId: string, profile: import("./memoryV4/npcProfile").NpcIdentityProfile) {
    const { safeId } = this.getSessionPaths(sessionId);
    const state = this.getOrLoadSession(sessionId);
    const result = state.engine.registerNpcProfile(profile);
    this.persistSnapshot(safeId, state.engine);
    return result;
  }
  /** Registers one explicit directed social relation without inferring an inverse edge. */
  public registerNpcRelationship(sessionId: string, input: { id?:string; from: string; relation: import("./memoryV4/socialRelations").SocialRelation; to: string; source: string; confidence?: number; note?: string; validFrom?:number }) {
    const { safeId } = this.getSessionPaths(sessionId);
    const state = this.getOrLoadSession(sessionId);
    const result = state.engine.registerNpcRelationship(input);
    this.persistSnapshot(safeId, state.engine);
    return result;
  }
  public listNpcProfiles(sessionId: string) { return this.getOrLoadSession(sessionId).engine.npcProfiles.list(); }
  public listNpcRelationships(sessionId: string) { return this.getOrLoadSession(sessionId).engine.social.history(); }

  public registerNpcEvolution(sessionId:string,input:Omit<NpcProfileEvolution,'reviewStatus'|'recordedAt'> & {reviewStatus?:NpcProfileReviewStatus;recordedAt?:number}) {
    const {safeId}=this.getSessionPaths(sessionId); const state=this.getOrLoadSession(sessionId);
    const result=state.engine.registerNpcEvolution(input); this.persistSnapshot(safeId,state.engine); return result;
  }
  public listNpcEvolutions(sessionId:string,characterId?:string) { return this.getOrLoadSession(sessionId).engine.npcProfiles.listEvolutions({characterId}); }
  public reviewNpcEvolution(sessionId:string,id:string,status:NpcProfileReviewStatus) {
    const {safeId}=this.getSessionPaths(sessionId); const state=this.getOrLoadSession(sessionId);
    const result=state.engine.reviewNpcEvolution(id,status); this.persistSnapshot(safeId,state.engine); return result;
  }
  public endNpcRelationship(sessionId:string,edgeId:string,effectiveAt:number,source:string) {
    const {safeId}=this.getSessionPaths(sessionId); const state=this.getOrLoadSession(sessionId);
    const result=state.engine.endNpcRelationship(edgeId,effectiveAt,source); this.persistSnapshot(safeId,state.engine); return result;
  }

  public registerWorldEntity(sessionId:string,input:WorldEntityInput) {
    const {safeId}=this.getSessionPaths(sessionId); const state=this.getOrLoadSession(sessionId);
    const result=state.engine.registerWorldEntity(input); this.persistSnapshot(safeId,state.engine); return result;
  }
  public registerEnvironmentalActivity(sessionId:string,input:EnvironmentalActivityInput) {
    const {safeId}=this.getSessionPaths(sessionId); const state=this.getOrLoadSession(sessionId);
    const result=registerEnvironmentalActivityRecord(state.engine.worldState,input); this.persistSnapshot(safeId,state.engine); return result;
  }
  public listWorldEntities(sessionId:string) { return this.getOrLoadSession(sessionId).engine.worldState.listEntities(); }
  public reviewWorldEntity(sessionId:string,entityId:string,status:WorldReviewStatus) {
    const {safeId}=this.getSessionPaths(sessionId); const state=this.getOrLoadSession(sessionId);
    const result=state.engine.worldState.reviewEntity(entityId,status); this.persistSnapshot(safeId,state.engine); return result;
  }
  public addWorldFact(sessionId:string,input:WorldFactInput,mode:'active'|'planned'|'candidate'='active') {
    const {safeId}=this.getSessionPaths(sessionId); const state=this.getOrLoadSession(sessionId);
    const result=mode==='planned' ? state.engine.worldState.planFact(input) : mode==='candidate' ? state.engine.proposeWorldFact(input) : state.engine.addWorldFact(input);
    this.persistSnapshot(safeId,state.engine); return result;
  }
  public listWorldFacts(sessionId:string,query:import("./memoryV4/temporalWorldState").WorldQuery={}) { return this.getOrLoadSession(sessionId).engine.worldState.query(query); }
  public reviewWorldFact(sessionId:string,factId:string,status:WorldReviewStatus,eventId:string,source:string,timestamp?:number) {
    const {safeId}=this.getSessionPaths(sessionId); const state=this.getOrLoadSession(sessionId);
    const result=state.engine.reviewWorldFact(factId,status,eventId,source,timestamp); this.persistSnapshot(safeId,state.engine); return result;
  }
  public activateWorldPlan(sessionId:string,factId:string,eventId:string,options:{activatedAt?:number;supersedeFactIds?:string[];source:string}) {
    const {safeId}=this.getSessionPaths(sessionId); const state=this.getOrLoadSession(sessionId);
    const result=state.engine.worldState.activatePlan(factId,eventId,options); this.persistSnapshot(safeId,state.engine); return result;
  }
  public supersedeWorldFact(sessionId:string,oldFactId:string,replacement:WorldFactInput,eventId:string) {
    const {safeId}=this.getSessionPaths(sessionId); const state=this.getOrLoadSession(sessionId);
    const result=state.engine.worldState.supersedeFact(oldFactId,replacement,eventId); this.persistSnapshot(safeId,state.engine); return result;
  }

  public registerKnowledgeCharacter(sessionId:string,input:{id:string;name:string;aliases?:string[];age?:string;role?:string;relationships?:string[];facts?:string[];source?:string;confidence?:number}) {
    const {safeId}=this.getSessionPaths(sessionId); const state=this.getOrLoadSession(sessionId);
    const result=state.engine.knowledge.registerCharacter(input); this.persistSnapshot(safeId,state.engine); return result;
  }
  public registerKnowledgeEvent(sessionId:string,input:Omit<KnowledgeEventInput,'time'> & {time:string|number}):KnowledgeEvent {
    const {safeId}=this.getSessionPaths(sessionId); const state=this.getOrLoadSession(sessionId);
    const result=state.engine.recordKnowledgeEvent(input); this.persistSnapshot(safeId,state.engine); return result;
  }
  public recordKnowledgeUtterance(sessionId:string,input:Omit<KnowledgeUtteranceInput,'time'> & {time:string|number}):KnowledgeEvent {
    const {safeId}=this.getSessionPaths(sessionId); const state=this.getOrLoadSession(sessionId);
    const result=state.engine.recordKnowledgeUtterance(input); this.persistSnapshot(safeId,state.engine); return result;
  }
  public recordKnowledgeWitness(sessionId:string,input:{eventId:string;characterId:string;factIds?:string[]}) {
    const {safeId}=this.getSessionPaths(sessionId); const state=this.getOrLoadSession(sessionId);
    const result=state.engine.recordKnowledgeWitness(input.eventId,input.characterId,input.factIds ?? []); this.persistSnapshot(safeId,state.engine); return result;
  }
  public recordKnowledgeTelling(sessionId:string,input:{fromCharacterId:string;toCharacterId:string;eventId:string;viaEventId:string;factIds?:string[];evidence?:string}) {
    const {safeId}=this.getSessionPaths(sessionId); const state=this.getOrLoadSession(sessionId);
    const result=state.engine.recordKnowledgeTelling(input.fromCharacterId,input.toCharacterId,input.eventId,input.factIds ?? [],input.evidence,input.viaEventId); this.persistSnapshot(safeId,state.engine); return result;
  }
  public recordKnowledgeReport(sessionId:string,input:{id:string;reporterId:string;recipientId:string;knowledgeId:string;evidence:string;time:string|number;place?:string;confidence?:number}):KnowledgeEvent {
    const {safeId}=this.getSessionPaths(sessionId); const state=this.getOrLoadSession(sessionId);
    const result=state.engine.recordKnowledgeReport(input); this.persistSnapshot(safeId,state.engine); return result;
  }
  public recordKnowledgeRumor(sessionId:string,input:{id:string;recipientId:string;claim:string;sourceCharacterId?:string;evidence?:string;confidence?:number;time:string|number;place?:string}):KnowledgeEvent {
    const {safeId}=this.getSessionPaths(sessionId); const state=this.getOrLoadSession(sessionId);
    const result=state.engine.recordKnowledgeRumor(input); this.persistSnapshot(safeId,state.engine); return result;
  }
  public recordKnowledgeInference(sessionId:string,input:{id:string;characterId:string;claim:string;basedOnKnowledgeIds:string[];evidence:string;confidence?:number;time:string|number;place?:string}):KnowledgeEvent {
    const {safeId}=this.getSessionPaths(sessionId); const state=this.getOrLoadSession(sessionId);
    const result=state.engine.recordKnowledgeInference(input); this.persistSnapshot(safeId,state.engine); return result;
  }
  public getNpcKnowledge(sessionId:string,characterId:string,asOf?:number) { return this.getOrLoadSession(sessionId).engine.knowledge.renderKnowledgeForCharacter(characterId,asOf); }
  /** Explicitly changes one source-backed memory candidate review state. */
  public reviewMemoryRecord(sessionId: string, recordId: string, reviewStatus: MemoryReviewStatus): void {
    const { safeId } = this.getSessionPaths(sessionId);
    const state = this.getOrLoadSession(sessionId);
    state.engine.setReviewStatus(recordId, reviewStatus);
    this.persistSnapshot(safeId, state.engine);
  }
  /** Returns the stored campaign presentation mode without exposing mutable session state. */
  public getRoleplayMode(sessionId: string): RoleplayModeProfile | null {
    return this.getOrLoadSession(sessionId).engine.getRoleplayMode();
  }

  /** Applies an explicit, validated campaign mode selected by the user or host UI. */
  public setRoleplayMode(sessionId: string, profile: unknown): RoleplayModeProfile {
    const { safeId } = this.getSessionPaths(sessionId);
    const state = this.getOrLoadSession(sessionId);
    const result = state.engine.setRoleplayMode(profile);
    this.persistSnapshot(safeId, state.engine);
    return result;
  }

  /** Clears presentation mode while retaining the session's actual campaign memories and world state. */
  public clearRoleplayMode(sessionId: string): void {
    const { safeId } = this.getSessionPaths(sessionId);
    const state = this.getOrLoadSession(sessionId);
    state.engine.clearRoleplayMode();
    this.persistSnapshot(safeId, state.engine);
  }

  /** Detects explicit user-requested mode changes and persists only accepted transitions. */
  public resolveRoleplayMode(sessionId: string, text: string, campaignContext?: string): RoleplayModeResolution {
    const { safeId } = this.getSessionPaths(sessionId);
    const state = this.getOrLoadSession(sessionId);
    const result = state.engine.resolveRoleplayMode({ text, campaignContext });
    if (result.changed) this.persistSnapshot(safeId, state.engine);
    return result;
  }

  /**
   * Builds bounded alpha roleplay context (memories, episodes, optional causal
   * recall, country locks, and character voice directives) for one chat turn.
   * Uses `AndroidColbertSemanticAdapter` when both a native bridge and loaded
   * `.rpmi` index are present; otherwise falls back explicitly to BM25F.
   */
  public async buildContextForTurn(input: MemoryV4TurnOptions): Promise<MemoryV4TurnResult> {
    const state = this.getOrLoadSession(input.sessionId);
    const warnings: string[] = [];

    let lorebookAudit: LorebookImmutabilityAudit | null = state.lastAudit;
    if (typeof input.lorebook === "string" && input.lorebook.trim() !== "") {
      lorebookAudit = this.syncLorebookReadOnly(input.sessionId, input.lorebook);
    }

    const perspectiveCharacterIds = parseIdList(input.perspectiveCharacterIds);
    const activeSpeakerIds = parseIdList(input.activeSpeakerIds);
    const addresseeIds = parseIdList(input.addresseeIds);

    const contextOptions: MemoryContextOptions = {
      tokenBudget: input.tokenBudget ?? 2400,
      maxItems: input.maxItems ?? 10,
      maxEpisodes: input.maxEpisodes ?? 4,
      countTokens: estimateTokenCount,
      strictKnowledge: Boolean(input.strictKnowledge),
      perspectiveCharacterIds: perspectiveCharacterIds.length ? perspectiveCharacterIds : undefined,
      identityCharacterIds: activeSpeakerIds.length ? activeSpeakerIds : undefined,
      activeWorldEntityIds: parseIdList(input.activeWorldEntityIds),
      includeWorldEvolution: input.includeWorldEvolution,
      includePlannedWorldChanges: input.includePlannedWorldChanges,
      includeSourceLabels: true,
      includeStoryTime: true,
      includeEpisodes: true,
      storyTimeAnchor: input.storyTimeAnchor,
      recallFromEpisodeId: input.includeCausalRecall ? input.recallFromEpisodeId : undefined,
    };

    let context: MemoryContextResult;
    let retrievalMode: MemoryV4TurnResult["retrievalMode"] = "bm25f-fallback";

    if (this.nativeDenseBridge) {
      try {
        const health = await this.nativeDenseBridge.health();
        if (health.embeddingGemmaInstalled) {
          const sourceRecords = state.engine.list().filter(record => record.sourceId.startsWith(`${IMMUTABLE_LOREBOOK_NAMESPACE}:`));
          const denseRevisionFor = (record: MemoryRecord) => `${record.sourceRevision ?? ""}:meta:${record.lorebookStructure?.reviewedAt ?? 0}`;
          const missingRecords = sourceRecords.filter(record => !state.denseIndex.has(record.id) || state.denseIndex.getSourceRevision(record.id) !== denseRevisionFor(record)).slice(0, 12);
          if (missingRecords.length > 0) {
            const adapter = new OnDeviceDenseRetrieval(state.denseIndex, this.nativeDenseBridge, health.qwenRerankerInstalled ? this.nativeDenseBridge : undefined);
            const indexed = await adapter.indexDocuments(missingRecords.map(record => ({
              id: record.id,
              title: record.title,
              text: record.lorebookStructure ? `${record.text}\n${buildStructuredLoreSearchText(record.lorebookStructure)}` : record.text,
              sourceRevision: denseRevisionFor(record),
            })));
            this.persistDenseIndex(this.getSessionPaths(input.sessionId).safeId, state.denseIndex);
            if (indexed.failed.length > 0) warnings.push(`Dense indexing skipped ${indexed.failed.length} lorebook entries: ${indexed.failed[0].message}`);
          }
          const documents = new Map(sourceRecords.map(record => [record.id, {
            id: record.id,
            title: record.title,
            text: record.lorebookStructure ? `${record.text}\n${buildStructuredLoreSearchText(record.lorebookStructure)}` : record.text,
            sourceRevision: denseRevisionFor(record),
          }]));
          const allowedDocumentIds = state.engine.getEligibleMemoryIds(contextOptions);
          if (state.denseIndex.size > 0) {
            const searchOptions = { allowedDocumentIds, candidateLimit: 12, resultLimit: 8 };
            let hits;
            if (health.qwenRerankerInstalled) {
              try {
                const rerankedAdapter = new OnDeviceDenseRetrieval(state.denseIndex, this.nativeDenseBridge, this.nativeDenseBridge);
                hits = await rerankedAdapter.search(input.query, documents, searchOptions);
                retrievalMode = "embeddinggemma-qwen-hybrid";
              } catch (rerankerError) {
                warnings.push(`Qwen reranking failed; dense-only recall used. ${rerankerError instanceof Error ? rerankerError.message : String(rerankerError)}`);
                const denseOnlyAdapter = new OnDeviceDenseRetrieval(state.denseIndex, this.nativeDenseBridge);
                hits = await denseOnlyAdapter.search(input.query, documents, searchOptions);
                retrievalMode = "embeddinggemma-dense";
              }
            } else {
              const denseOnlyAdapter = new OnDeviceDenseRetrieval(state.denseIndex, this.nativeDenseBridge);
              hits = await denseOnlyAdapter.search(input.query, documents, searchOptions);
              retrievalMode = "embeddinggemma-dense";
            }
            contextOptions.externalSemanticHits = hits.map(hit => ({
              id: hit.id,
              score: hit.rerankerScore ?? hit.cosineScore,
            }));
          }
          if (missingRecords.length > 0) warnings.push(`EmbeddingGemma is indexing lorebook entries in small batches (${state.denseIndex.size}/${sourceRecords.length} indexed).`);
        } else {
          warnings.push("EmbeddingGemma 2 is not installed; BM25F/RRF remains active.");
        }
      } catch (error) {
        warnings.push(`On-device dense retrieval failed; BM25F/RRF fallback used. ${error instanceof Error ? error.message : String(error)}`);
      }
    }

    if (state.nativeBridge && state.semanticIndex && state.semanticIndex.size > 0) {
      const adapter = new AndroidColbertSemanticAdapter(
        state.engine,
        state.semanticIndex,
        state.nativeBridge
      );
      context = await adapter.buildContext(input.query, contextOptions);
      const fellBack = context.warnings.some((w) => w.includes("BM25F fallback was used"));
      if (retrievalMode === "bm25f-fallback") retrievalMode = fellBack ? "bm25f-fallback" : "colbert-hybrid";
    } else {
      context = state.engine.buildContext(input.query, contextOptions);
      if (retrievalMode === "bm25f-fallback" && !state.nativeBridge && !this.nativeDenseBridge) {
        warnings.push(
          "ColBERT native Android ONNX bridge not attached in this runtime; BM25F/RRF lexical fallback used."
        );
      } else if (retrievalMode === "bm25f-fallback" && (!state.semanticIndex || state.semanticIndex.size === 0)) {
        warnings.push(
          "No .rpmi semantic sidecar vectors loaded for this session; BM25F/RRF lexical fallback used."
        );
      }
    }

    // Resolve voice directives only for explicitly registered speaker profiles
    // so we never invent accents, dialects, or pronouns for unknown characters.
    const voiceDirectives: VoiceDirective[] = [];
    for (const speakerId of activeSpeakerIds) {
      const directive = state.engine.buildVoiceDirective({
        speakerId,
        addresseeIds: addresseeIds.length ? addresseeIds : undefined,
        sceneContext: input.sceneContext || "daily",
        requestedLanguage: input.requestedLanguage,
        environmentLanguage: input.environmentLanguage,
      });
      voiceDirectives.push(directive);
      warnings.push(...directive.warnings);
    }

    const combinedWarnings = Array.from(new Set([...context.warnings, ...warnings]));

    const blockParts: string[] = [];
    if (context.items.length > 0 || context.episodeItems.length > 0 || context.narrativeBlock || context.geographicGuard || context.worldEvolutionBlock || context.knowledgeBlock || activeSpeakerIds.length > 0 || perspectiveCharacterIds.length > 0) {
      blockParts.push(context.memoryBlock);
    }
    if (voiceDirectives.length > 0) {
      blockParts.push(voiceDirectives.map((d) => d.prompt).join("\n\n"));
    }

    return {
      context,
      voiceDirectives,
      promptBlock: blockParts.join("\n\n").trim(),
      retrievalMode,
      countryLockIds: context.countryLockIds,
      lorebookAudit,
      warnings: combinedWarnings,
    };
  }

  /**
   * Validates generated assistant text against active country identity locks
   * and speaker voice constraints. Does not rewrite or censor output.
   */
  public validateAssistantOutput(params: {
    sessionId: string;
    text: string;
    expectedCountryIds?: string[];
    allowedAdditionalCountryIds?: string[];
    speakerChecks?: Array<{
      speakerId: string;
      text?: string;
      addresseeIds?: string[];
      sceneContext?: VoiceSceneContext;
      requestedLanguage?: string;
      environmentLanguage?: string;
    }>;
  }): MemoryV4OutputValidationResult {
    const state = this.getOrLoadSession(params.sessionId);
    const geography = state.engine.validateGeneratedGeography(
      params.text,
      params.expectedCountryIds || [],
      params.allowedAdditionalCountryIds || []
    );

    const voices: VoiceValidationResult[] = [];
    const warnings: string[] = [];

    if (!geography.valid) {
      warnings.push(
        `Geographic identity mismatch detected: ${geography.mismatches.map((c) => c.canonicalName).join(", ")}`
      );
    }

    for (const check of params.speakerChecks || []) {
      const voiceRes = state.engine.validateGeneratedVoice(check.text ?? params.text, {
        speakerId: check.speakerId,
        addresseeIds: check.addresseeIds,
        sceneContext: check.sceneContext || "daily",
        requestedLanguage: check.requestedLanguage,
        environmentLanguage: check.environmentLanguage,
      });
      voices.push(voiceRes);
      for (const violation of voiceRes.violations) {
        warnings.push(`[Voice ${check.speakerId}] ${violation.kind}: ${violation.matchedText}`);
      }
    }

    return {
      geography,
      voices,
      valid: geography.valid && voices.every((v) => v.valid),
      warnings,
    };
  }

  public getStatus(sessionId: string): MemoryV4SessionStatus {
    const { safeId } = this.getSessionPaths(sessionId);
    const state = this.getOrLoadSession(sessionId);
    const backups = this.listBackupsForSafeId(safeId);
    const warnings: string[] = [];
    const hasColbert = Boolean(state.nativeBridge && state.semanticIndex && state.semanticIndex.size > 0);
    if (!state.nativeBridge) {
      warnings.push("Android ONNX ColBERT runner is not active in this web server environment; using BM25F/RRF fallback.");
    }
    if (!state.semanticIndex || state.semanticIndex.size === 0) {
      warnings.push("No .rpmi semantic sidecar vectors are currently loaded.");
    }

    return {
      sessionId: safeId,
      engineVersion: "alpha",
      snapshotSchemaVersion: 6,
      roleplayMode: state.engine.getRoleplayMode(),
      recordsCount: state.engine.size,
      revision: state.engine.currentRevision,
      episodesCount: state.engine.episodes.list().length,
      countriesCount: state.engine.geography.listCountries().length,
      voiceProfiles: state.engine.voices.listProfiles().map((p) => p.characterId),
      npcProfiles: state.engine.npcProfiles.list().map((p) => p.characterId),
      socialRelationships: state.engine.social.toJSON().edges.length,
      worldEntities: state.engine.worldState.listEntities().length,
      activeWorldFacts: state.engine.worldState.query().length,
      npcProfileEvolutions: state.engine.npcProfiles.listEvolutions().length,
      npcKnowledgeGrants: state.engine.knowledge.toJSON().grants.length,
      retrievalMode: hasColbert ? "colbert-hybrid" : state.denseIndex.size > 0 ? "embeddinggemma-dense" : "bm25f-fallback",
      denseSemanticIndexLoaded: state.denseIndex.size > 0,
      denseSemanticDocumentsCount: state.denseIndex.size,
      nativeDenseBridgeAttached: Boolean(this.nativeDenseBridge),
      colbertModel: {
        modelId: JINA_COLBERT_V2_ANDROID.modelId,
        androidArtifactId: JINA_COLBERT_V2_ANDROID.androidArtifactId,
        artifactBytes: JINA_COLBERT_V2_ANDROID.artifactBytes,
        artifactSha256: JINA_COLBERT_V2_ANDROID.artifactSha256,
        vectorDimension: JINA_COLBERT_V2_ANDROID.vectorDimension,
        maxQueryTokens: JINA_COLBERT_V2_ANDROID.maxQueryTokens,
        recommendedDocumentTokens: JINA_COLBERT_V2_ANDROID.recommendedDocumentTokens,
        license: JINA_COLBERT_V2_ANDROID.license,
        usage: JINA_COLBERT_V2_ANDROID.usage,
        attribution: JINA_COLBERT_V2_ANDROID.attribution,
        onnxRuntimeVersion: JINA_COLBERT_V2_ANDROID.androidRuntimeVersion,
      },
      semanticIndexLoaded: Boolean(state.semanticIndex),
      semanticDocumentsCount: state.semanticIndex?.size ?? 0,
      nativeBridgeAttached: Boolean(state.nativeBridge),
      lastLorebookAudit: state.lastAudit,
      backups,
      warnings,
    };
  }

  public createBackup(sessionId: string, reason: string = "manual"): MemoryV4BackupEntry {
    const { safeId } = this.getSessionPaths(sessionId);
    const state = this.getOrLoadSession(sessionId);
    const snapshot = state.engine.toJSON();
    const raw = JSON.stringify(snapshot, null, 2);
    return this.writeBackupFromString(safeId, raw, reason, snapshot.version);
  }

  public exportSnapshot(sessionId: string): MemoryEngineSnapshot {
    const state = this.getOrLoadSession(sessionId);
    return state.engine.toJSON();
  }

  /**
   * Restores a v1, v2, or v3 snapshot safely: creates a rollback backup of the
   * current state first, migrates legacy snapshots to v3 via `fromJSON`, and
   * persists atomically.
   */
  public restoreSnapshot(
    sessionId: string,
    payload: unknown,
    reason: string = "restore"
  ): { migratedFromVersion: number; snapshotVersion: 5; backupCreated: MemoryV4BackupEntry | null; status: MemoryV4SessionStatus } {
    const { safeId, snapshotPath } = this.getSessionPaths(sessionId);
    const validated = validateSnapshotPayload(payload);
    const migratedFromVersion = validated.version;

    // Validate before touching disk or memory state.
    const nextEngine = RoleplayMemoryEngine.fromJSON(validated);

    // Always capture rollback point before replacing persisted state.
    let backupCreated: MemoryV4BackupEntry | null = null;
    if (fs.existsSync(snapshotPath)) {
      backupCreated = this.writeBackupFromFile(safeId, snapshotPath, `pre-${reason}`);
    } else {
      backupCreated = this.createBackup(sessionId, `pre-${reason}`);
    }

    const state = this.getOrLoadSession(sessionId);
    state.engine = nextEngine;
    this.persistSnapshot(safeId, nextEngine);

    return {
      migratedFromVersion,
      snapshotVersion: 5,
      backupCreated,
      status: this.getStatus(sessionId),
    };
  }

  public rollbackToBackup(
    sessionId: string,
    backupId?: string
  ): { restoredBackupId: string; status: MemoryV4SessionStatus } {
    const { safeId } = this.getSessionPaths(sessionId);
    const backups = this.listBackupsForSafeId(safeId);
    if (backups.length === 0) {
      throw new Error("No rollback backups exist for this session.");
    }

    const target = backupId ? backups.find((b) => b.backupId === backupId) : backups[0];
    if (!target) {
      throw new Error(`Backup not found: ${backupId}`);
    }
    if (!/^[a-zA-Z0-9_-]+$/.test(target.backupId)) {
      throw new Error("Invalid backup ID.");
    }

    const backupFile = resolveConfinedPath(this.backupsDir, `${safeId}.${target.backupId}.snapshot.json`);
    const raw = fs.readFileSync(backupFile, "utf8");
    const parsed = validateSnapshotPayload(JSON.parse(raw));
    const nextEngine = RoleplayMemoryEngine.fromJSON(parsed);

    const state = this.getOrLoadSession(sessionId);
    state.engine = nextEngine;
    this.persistSnapshot(safeId, nextEngine);

    return {
      restoredBackupId: target.backupId,
      status: this.getStatus(sessionId),
    };
  }

  public exportRpmiSidecar(sessionId: string): Uint8Array | null {
    const state = this.getOrLoadSession(sessionId);
    if (!state.semanticIndex) return null;
    return state.semanticIndex.toBinary();
  }

  public importRpmiSidecar(sessionId: string, binary: Uint8Array): { documentsCount: number; revision: number } {
    const { safeId, sidecarPath } = this.getSessionPaths(sessionId);
    const index = SemanticRetrievalIndex.fromBinary(binary);
    const state = this.getOrLoadSession(sessionId);
    this.ensureDirs();
    const tmp = resolveConfinedPath(this.baseDir, `${safeId}.semantic.rpmi.tmp`);
    fs.writeFileSync(tmp, Buffer.from(binary));
    fs.renameSync(tmp, sidecarPath);
    state.semanticIndex = index;
    return {
      documentsCount: index.size,
      revision: index.currentRevision,
    };
  }
}

export const memoryV4Manager = new MemoryV4HostManager();
