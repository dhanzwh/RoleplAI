import React, { useState, useRef, useEffect } from "react";
import localforage from "localforage";
import { 
  X, Check, Sparkles, Brain, Sliders, Volume2, Image as ImageIcon, 
  RefreshCw, Trash2, ArrowUp, ArrowDown, Loader2, 
  Layers, Shield, SlidersHorizontal, MessageSquare, ExternalLink, Eye, EyeOff,
  Download, Upload, FileText, Database, HardDrive, AlertCircle, CheckCircle2, AlertTriangle, Zap, Cpu, Globe, MapPin
} from "lucide-react";
import { GeminiSettings, PlayingAudio } from "../lib/gemini";
import { cn } from "../lib/utils";
import { safeLocalStorage, safeLocalforage } from "../lib/storage";
import { 
  lorebookMemoryEngine, 
  globalVectorCache, 
  queryVectorCache, 
  clearPersistentVectorStore,
  clearGeminiEmbeddingCooldown
} from "../lib/lorebookMemoryEngine";
import { mergeApiKeyStrings, parseApiKeys } from "../lib/identityCloak";

export interface SettingsModalProps {
  isOpen: boolean;
  onClose: () => void;
  settings: GeminiSettings;
  setSettings: React.Dispatch<React.SetStateAction<GeminiSettings>>;
  activeSessionId: string | null;
  sessions?: any[];
  setSessions: React.Dispatch<React.SetStateAction<any[]>>;
  audioSource?: PlayingAudio | null;
  clearAllAudioCache: () => Promise<void>;
  googleClientId: string;
  setGoogleClientId: (id: string) => void;
  googleToken: string | null;
  googleUser: { name: string; email: string; picture: string } | null;
  handleGoogleLogin: () => void;
  handleGoogleLogout: () => void;
  syncId: string;
  setSyncId: (id: string) => void;
  isSyncing: boolean;
  handlePushSync: (targetId?: string) => Promise<void>;
  handlePullSync: () => Promise<void>;
  isAutoSyncEnabled: boolean;
  setIsAutoSyncEnabled: (val: boolean) => void;
  lastSyncedAt: string | null;
  tokenStatsLogs?: any[];
  handleExportSettings?: (includeApiKeys?: boolean) => void;
  handleImportSettings?: (file: File) => void;
  handleExportStats?: () => void;
  handleImportStats?: (file: File) => void;
  handleExportFullBackup?: () => void;
  handleImportFullBackup?: (file: File) => void;
  onOpenBackgroundModal: () => void;
  autoRegenerateOnError?: boolean;
  onToggleAutoRegenerate?: () => void;
  activeSceneBg?: {
    image?: string;
    label?: string;
    sourceUrl?: string;
    sourceTitle?: string;
  };
  isDetectingSceneBg?: boolean;
  onClearSceneBg?: () => void;
  onRefreshSceneBg?: () => Promise<void>;
  onShowToast?: (message: string, type?: "success" | "error") => void;
}

import { BG_PRESETS, parseApiKeysCount } from "../constants/bgPresets";
export { BG_PRESETS, parseApiKeysCount };

type SettingsTab = "model" | "params" | "memory" | "tts" | "appearance" | "prompt" | "openrouter_plugins" | "sync" | "safety";

export function SettingsModal(props: SettingsModalProps) {
  const {
    isOpen,
    onClose,
    settings,
    setSettings,
    activeSessionId,
    sessions = [],
    setSessions,
    audioSource,
    clearAllAudioCache,
    googleClientId,
    setGoogleClientId,
    googleToken,
    googleUser,
    handleGoogleLogin,
    handleGoogleLogout,
    syncId,
    setSyncId,
    isSyncing,
    handlePushSync,
    handlePullSync,
    isAutoSyncEnabled,
    setIsAutoSyncEnabled,
    lastSyncedAt,
    tokenStatsLogs = [],
    handleExportSettings,
    handleImportSettings,
    handleExportStats,
    handleImportStats,
    handleExportFullBackup,
    handleImportFullBackup,
    onOpenBackgroundModal,
    autoRegenerateOnError,
    onToggleAutoRegenerate,
    activeSceneBg,
    isDetectingSceneBg,
    onClearSceneBg,
    onRefreshSceneBg,
    onShowToast
  } = props;

  const [activeTab, setActiveTab] = useState<SettingsTab>("model");
  const [showDebugModal, setShowDebugModal] = useState<boolean>(false);
  const [debugLogData, setDebugLogData] = useState<any>(null);
  const [isLoadingDebug, setIsLoadingDebug] = useState<boolean>(false);
  const [includeApiKeysInExport, setIncludeApiKeysInExport] = useState<boolean>(true);

  const settingsFileInputRef = useRef<HTMLInputElement>(null);
  const statsFileInputRef = useRef<HTMLInputElement>(null);
  const fullBackupFileInputRef = useRef<HTMLInputElement>(null);
  const resetCooldownTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const syncResetServerCooldown = (rawKeys: string) => {
    const cleaned = (rawKeys || "").trim();
    clearGeminiEmbeddingCooldown(cleaned);
    if (!cleaned) return;
    fetch("/api/keys/reset-cooldown", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ apiKey: cleaned })
    }).catch(() => {});
  };

  const [isTestingEmbedding, setIsTestingEmbedding] = useState<boolean>(false);
  const [embeddingTestResult, setEmbeddingTestResult] = useState<any>(null);
  const [isTestingGemini, setIsTestingGemini] = useState(false);
  const [geminiConnectionResult, setGeminiConnectionResult] = useState<any>(null);

  const handleTestGeminiConnection = async () => {
    if (parseApiKeys(settings.apiKey).length === 0) {
      setGeminiConnectionResult({ success: false, error: "Isi API Key Gemini terlebih dahulu." });
      return;
    }
    setIsTestingGemini(true);
    setGeminiConnectionResult(null);
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 35000);
    try {
      const response = await fetch("/api/gemini/connection-test", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ apiKey: settings.apiKey, model: settings.model }),
        signal: controller.signal
      });
      const result = await response.json().catch(() => ({}));
      if (!response.ok || !result.success) {
        throw new Error(result.error || `Server returned HTTP ${response.status}`);
      }
      setGeminiConnectionResult(result);
    } catch (error: any) {
      setGeminiConnectionResult({
        success: false,
        error: error?.name === "AbortError"
          ? "Tes koneksi melewati batas 35 detik. Periksa server atau koneksi jaringan."
          : (error?.message || String(error))
      });
    } finally {
      clearTimeout(timeout);
      setIsTestingGemini(false);
    }
  };
  const [isReEmbedding, setIsReEmbedding] = useState<boolean>(false);
  const [reEmbeddingStatusMsg, setReEmbeddingStatusMsg] = useState<string>("");
  const [reEmbeddingProgress, setReEmbeddingProgress] = useState<{ completed: number; total: number } | null>(null);
  const [showHfToken, setShowHfToken] = useState<boolean>(false);
  const [vectorCacheCount, setVectorCacheCount] = useState<number>(globalVectorCache.size);
  const [queryCacheCount, setQueryCacheCount] = useState<number>(queryVectorCache.size);
  const [isClearingCache, setIsClearingCache] = useState<boolean>(false);
  const [cacheStatusMsg, setCacheStatusMsg] = useState<string | null>(null);
  const [memoryV4Status, setMemoryV4Status] = useState<any>(null);
  const [isLoadingV4, setIsLoadingV4] = useState<boolean>(false);
  const [memoryV4Message, setMemoryV4Message] = useState<string | null>(null);
  const [lorebookStructurePreview, setLorebookStructurePreview] = useState<any>(null);
  const [lorebookEntries, setLorebookEntries] = useState<any[]>([]);
  const [lorebookEntriesTotal, setLorebookEntriesTotal] = useState<number>(0);
  const [lorebookEntriesQuery, setLorebookEntriesQuery] = useState<string>("");
  const [lorebookEntriesCategory, setLorebookEntriesCategory] = useState<string>("");
  const [editingLorebookEntryId, setEditingLorebookEntryId] = useState<string | null>(null);
  const [lorebookMetadataDraft, setLorebookMetadataDraft] = useState<any>(null);

  const getActiveV4SessionId = () => activeSessionId || "default";

  const refreshMemoryV4Status = async () => {
    setIsLoadingV4(true);
    try {
      const res = await fetch(`/api/memory-v4/${encodeURIComponent(getActiveV4SessionId())}/status`);
      const data = await res.json();
      if (data.success) {
        setMemoryV4Status(data.status);
        setMemoryV4Message(null);
      } else {
        setMemoryV4Message(data.error || "Failed to load memory status.");
      }
    } catch (err: any) {
      setMemoryV4Message(err?.message || String(err));
    } finally {
      setIsLoadingV4(false);
    }
  };

  const syncMemoryV4ReadOnly = async () => {
    const activeSession = sessions.find((s: any) => s.id === activeSessionId);
    const rawLorebook = activeSession?.lorebook || "";
    if (!rawLorebook.trim()) {
      setMemoryV4Message("No lorebook content in active session to sync.");
      return;
    }
    setIsLoadingV4(true);
    try {
      const res = await fetch(`/api/memory-v4/${encodeURIComponent(getActiveV4SessionId())}/sync`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ lorebook: rawLorebook, force: true }),
      });
      const data = await res.json();
      if (data.success) {
        setMemoryV4Status(data.status);
        setMemoryV4Message(
          `Synced ${data.audit.chunkCount} chunks read-only. SHA-256 unchanged: ${data.audit.unchanged ? "YES" : "NO"}`
        );
        await loadStructuredLoreEntries();
      } else {
        setMemoryV4Message(data.error || "Read-only sync failed.");
      }
    } catch (err: any) {
      setMemoryV4Message(err?.message || String(err));
    } finally {
      setIsLoadingV4(false);
    }
  };

  const previewMemoryV4Structure = async () => {
    const activeSession = sessions.find((s: any) => s.id === activeSessionId);
    const rawLorebook = activeSession?.lorebook || "";
    if (!rawLorebook.trim()) {
      setMemoryV4Message("Lorebook aktif masih kosong.");
      return;
    }
    setIsLoadingV4(true);
    try {
      const res = await fetch(`/api/memory-v4/${encodeURIComponent(getActiveV4SessionId())}/lorebook/preview`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ lorebook: rawLorebook }),
      });
      const data = await res.json();
      if (!res.ok || !data.success) throw new Error(data.error || "Lorebook analysis failed.");
      setLorebookStructurePreview(data);
      setMemoryV4Message(`Analisis selesai: ${data.summary.entries} entry terdeteksi. Sumber asli tidak diubah.`);
    } catch (err: any) {
      setMemoryV4Message(err?.message || String(err));
    } finally {
      setIsLoadingV4(false);
    }
  };

  const loadStructuredLoreEntries = async () => {
    setIsLoadingV4(true);
    try {
      const params = new URLSearchParams({ q: lorebookEntriesQuery, category: lorebookEntriesCategory, limit: "40" });
      const res = await fetch(`/api/memory-v4/${encodeURIComponent(getActiveV4SessionId())}/lorebook/entries?${params.toString()}`);
      const data = await res.json();
      if (!res.ok || !data.success) throw new Error(data.error || "Failed to load structured lore entries.");
      setLorebookEntries(data.entries || []);
      setLorebookEntriesTotal(Number(data.total) || 0);
    } catch (err: any) {
      setMemoryV4Message(err?.message || String(err));
    } finally {
      setIsLoadingV4(false);
    }
  };


  const beginLorebookMetadataEdit = (entry: any) => {
    setEditingLorebookEntryId(entry.id);
    setLorebookMetadataDraft({
      title: entry.title || "",
      category: entry.category || "general",
      dateLabel: entry.dateLabel || "",
      isoDate: entry.date || "",
      timeLabel: entry.time || "",
      location: entry.location || "",
      participants: (entry.participants || []).join(", "),
      fields: (entry.fields || []).map((field: any) => `${field.key}: ${field.value}`).join("\n"),
      searchTags: (entry.searchTags || []).join(", "),
    });
  };

  const saveLorebookMetadata = async (entryId: string) => {
    if (!lorebookMetadataDraft) return;
    const fields = String(lorebookMetadataDraft.fields || "").split(/\r?\n/).map((line: string) => {
      const separator = line.indexOf(":");
      return separator > 0 ? { key: line.slice(0, separator).trim(), value: line.slice(separator + 1).trim() } : null;
    }).filter((field: any) => field && field.key && field.value);
    setIsLoadingV4(true);
    try {
      const res = await fetch(`/api/memory-v4/${encodeURIComponent(getActiveV4SessionId())}/lorebook/entries/${encodeURIComponent(entryId)}/metadata`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          metadata: {
            title: lorebookMetadataDraft.title,
            category: lorebookMetadataDraft.category,
            dateLabel: lorebookMetadataDraft.dateLabel || null,
            isoDate: lorebookMetadataDraft.isoDate || null,
            timeLabel: lorebookMetadataDraft.timeLabel || null,
            location: lorebookMetadataDraft.location || null,
            participants: String(lorebookMetadataDraft.participants || "").split(",").map((value: string) => value.trim()).filter(Boolean),
            fields,
            searchTags: String(lorebookMetadataDraft.searchTags || "").split(",").map((value: string) => value.trim()).filter(Boolean),
          },
        }),
      });
      const data = await res.json();
      if (!res.ok || !data.success) throw new Error(data.error || "Metadata update failed.");
      setEditingLorebookEntryId(null);
      setLorebookMetadataDraft(null);
      setMemoryV4Message(`Metadata saved. Rollback backup: ${data.backupId}. Original lorebook text was not changed.`);
      await loadStructuredLoreEntries();
    } catch (err: any) {
      setMemoryV4Message(err?.message || String(err));
    } finally {
      setIsLoadingV4(false);
    }
  };

  const backupMemoryV4 = async () => {
    setIsLoadingV4(true);
    try {
      const res = await fetch(`/api/memory-v4/${encodeURIComponent(getActiveV4SessionId())}/backup`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ reason: "manual-settings" }),
      });
      const data = await res.json();
      if (data.success) {
        setMemoryV4Status(data.status);
        setMemoryV4Message(`Backup saved: ${data.backup.backupId}`);
      } else {
        setMemoryV4Message(data.error || "Backup failed.");
      }
    } catch (err: any) {
      setMemoryV4Message(err?.message || String(err));
    } finally {
      setIsLoadingV4(false);
    }
  };

  const rollbackMemoryV4 = async () => {
    const latestBackup = memoryV4Status?.backups?.[0];
    if (!latestBackup) {
      setMemoryV4Message("No rollback backup available yet.");
      return;
    }
    if (!window.confirm(`Rollback memory state to backup ${latestBackup.backupId}?`)) {
      return;
    }
    setIsLoadingV4(true);
    try {
      const res = await fetch(`/api/memory-v4/${encodeURIComponent(getActiveV4SessionId())}/rollback`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ backupId: latestBackup.backupId }),
      });
      const data = await res.json();
      if (data.success) {
        setMemoryV4Status(data.status);
        setMemoryV4Message(`Rolled back to ${data.restoredBackupId}`);
      } else {
        setMemoryV4Message(data.error || "Rollback failed.");
      }
    } catch (err: any) {
      setMemoryV4Message(err?.message || String(err));
    } finally {
      setIsLoadingV4(false);
    }
  };

  const handleRefreshCacheStats = async () => {
    setVectorCacheCount(globalVectorCache.size);
    setQueryCacheCount(queryVectorCache.size);
    try {
      const res = await fetch("/api/embeddings/stats");
      if (res.ok) {
        const data = await res.json();
        setCacheStatusMsg(`Server memiliki ${data.totalCached} vektor tersimpan di disk. Browser memiliki ${globalVectorCache.size} vektor di IndexedDB.`);
      }
    } catch (_) {}
  };

  const handleClearVectorCache = async () => {
    if (!window.confirm("Hapus seluruh cache vektor embedding lokal dan server? Anda harus menekan 'Re-Vektor Ulang Seluruh Lorebook' kembali setelah ini.")) {
      return;
    }
    setIsClearingCache(true);
    try {
      await clearPersistentVectorStore();
      await fetch("/api/embeddings/clear-cache", { method: "POST" });
      setVectorCacheCount(0);
      setQueryCacheCount(0);
      setCacheStatusMsg("Seluruh cache vektor di browser dan server telah dibersihkan.");
    } catch (err: any) {
      setCacheStatusMsg(`Gagal membersihkan cache: ${err.message || String(err)}`);
    } finally {
      setIsClearingCache(false);
    }
  };

  const persistSettingsToStorage = (next: GeminiSettings) => {
    safeLocalforage.setItem("app_settings", next);
    try {
      const { chatBgImage, ...rest } = next;
      const lightweight =
        chatBgImage && chatBgImage.length > 4096
          ? rest
          : next;
      safeLocalStorage.setItem("app_settings", JSON.stringify(lightweight));
    } catch (_) {}
  };

  const updateSettings = (
    updater: Partial<GeminiSettings> | ((prev: GeminiSettings) => GeminiSettings)
  ) => {
    setSettings((prev) => {
      const next =
        typeof updater === "function"
          ? updater(prev)
          : { ...prev, ...updater };
      persistSettingsToStorage(next);
      return next;
    });
  };

  const handleClose = () => {
    setSettings((prev) => {
      persistSettingsToStorage(prev);
      syncResetServerCooldown(
        mergeApiKeyStrings(prev.apiKey, prev.geminiEmbeddingApiKey, prev.embeddingApiKey)
      );
      return prev;
    });
    onClose();
  };

  const handleManualReEmbedWholeLorebook = async () => {
    const isGemini = (settings.embeddingProvider || "gemini") === "gemini";
    const currentModel = (
      isGemini
        ? (settings.geminiEmbeddingModel || settings.embeddingModel || "gemini-embedding-2")
        : (settings.embeddingModel || settings.huggingfaceModel || "google/embeddinggemma-300m")
    ).trim();
    const activeApiKey = (
      isGemini
        ? mergeApiKeyStrings(settings.apiKey, settings.geminiEmbeddingApiKey, settings.embeddingApiKey)
        : (settings.huggingfaceApiKey || settings.embeddingApiKey || "")
    ).trim();
    if (isGemini && activeApiKey) {
      syncResetServerCooldown(activeApiKey);
    }
    const endpointUrl = (settings.embeddingEndpoint || "").trim();

    setIsReEmbedding(true);
    setReEmbeddingStatusMsg(
      isGemini
        ? `Mem-vektor ulang seluruh Lorebook via Google AI Studio (${currentModel}) dengan rotasi kunci API acak (100 RPM / 30k TPM)...`
        : `Mem-vektor ulang seluruh Lorebook via Hugging Face Cloud (${currentModel})...`
    );
    setEmbeddingTestResult(null);

    try {
      const currentSessionData = sessions.find(s => s.id === activeSessionId) || sessions[0];
      const lorebookText = (currentSessionData?.lorebook || "").trim();
      let activeIndexed = activeSessionId ? lorebookMemoryEngine.getSession(activeSessionId) : null;

      // If in-memory engine hasn't indexed this session yet, or text changed, index it now
      if ((!activeIndexed || activeIndexed.batches.length === 0) && lorebookText) {
        activeIndexed = lorebookMemoryEngine.indexLorebookSync(lorebookText, activeSessionId || currentSessionData?.id || "default");
      }

      if (activeIndexed && activeIndexed.batches && activeIndexed.batches.length > 0) {
        const count = await lorebookMemoryEngine.reEmbedEntireLorebook(
          activeIndexed,
          currentModel,
          (completed, total) => {
            setReEmbeddingProgress({ completed, total });
          },
          activeApiKey,
          endpointUrl,
          isGemini ? "gemini" : "huggingface"
        );
        const exportedVectored = lorebookMemoryEngine.exportVectoredSession(activeSessionId || currentSessionData?.id || "default");
        if (exportedVectored && setSessions) {
          setSessions(prev => prev.map(s => {
            if (s.id === (activeSessionId || currentSessionData?.id)) {
              return { ...s, vectoredLorebook: exportedVectored };
            }
            return s;
          }));
        }

        // Proactively push computed vectors to server cache so server is also 100% warmed
        try {
          const vectorsMap: Record<string, number[]> = {};
          if (exportedVectored?.batches) {
            for (const b of exportedVectored.batches) {
              if (b.vector && b.contentHash) {
                vectorsMap[b.contentHash] = b.vector;
              }
            }
          }
          if (Object.keys(vectorsMap).length > 0) {
            fetch("/api/embeddings/sync-cache", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ model: currentModel, vectors: vectorsMap })
            }).catch(() => {});
          }
        } catch (_) {}

        setReEmbeddingStatusMsg(`Selesai! ${count} entri Lorebook berhasil di-vektor ulang menggunakan model '${currentModel}'. Vektor tersimpan permanen di IndexedDB.`);
      } else {
        // Also ensure any sessions with lorebook are indexed
        for (const s of sessions) {
          if (s.lorebook && s.lorebook.trim()) {
            lorebookMemoryEngine.indexLorebookSync(s.lorebook.trim(), s.id);
          }
        }
        const totalCount = await lorebookMemoryEngine.reEmbedAllSessions(
          currentModel,
          (completed, total) => {
            setReEmbeddingProgress({ completed, total });
          },
          activeApiKey,
          endpointUrl,
          isGemini ? "gemini" : "huggingface"
        );
        if (setSessions) {
          setSessions(prev => prev.map(s => {
            const exp = lorebookMemoryEngine.exportVectoredSession(s.id);
            return exp ? { ...s, vectoredLorebook: exp } : s;
          }));
        }
        setReEmbeddingStatusMsg(
          totalCount > 0 
            ? `Selesai! ${totalCount} entri Lorebook berhasil di-vektor ulang menggunakan '${currentModel}'. Vektor tersimpan permanen di IndexedDB.` 
            : "Lorebook aktif belum memiliki entri untuk di-vektor. Tuliskan catatan di menu Lorebook terlebih dahulu."
        );
      }
    } catch (err: any) {
      console.error("[EMBEDDING] Re-embed error:", err);
      setReEmbeddingStatusMsg(`Gagal: ${err.message || String(err)}`);
    } finally {
      setIsReEmbedding(false);
      setTimeout(() => {
        setReEmbeddingProgress(null);
      }, 6000);
    }
  };

  const handleTestEmbedding = async () => {
    setIsTestingEmbedding(true);
    setEmbeddingTestResult(null);
    try {
      const isGemini = (settings.embeddingProvider || "gemini") === "gemini";
      const currentModel = (
        isGemini
          ? (settings.geminiEmbeddingModel || settings.embeddingModel || "gemini-embedding-2")
          : (settings.embeddingModel || settings.huggingfaceModel || "google/embeddinggemma-300m")
      ).trim();
      const activeApiKey = (
        isGemini
          ? mergeApiKeyStrings(settings.apiKey, settings.geminiEmbeddingApiKey, settings.embeddingApiKey)
          : (settings.huggingfaceApiKey || settings.embeddingApiKey || "")
      ).trim();
      if (isGemini && activeApiKey) {
        syncResetServerCooldown(activeApiKey);
      }
      const endpointUrl = (settings.embeddingEndpoint || "").trim();

      const res = await fetch("/api/test-embedding", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          provider: isGemini ? "gemini" : "huggingface",
          model: currentModel,
          apiKey: activeApiKey,
          endpoint: endpointUrl
        })
      });
      const contentType = res.headers.get("content-type") || "";
      if (res.ok && contentType.includes("application/json")) {
        const data = await res.json();
        setEmbeddingTestResult(data);
      } else {
        const text = await res.text();
        setEmbeddingTestResult({
          success: false,
          error: `Respon server non-JSON (${res.status}): ${text.slice(0, 80)}`,
          suggestion: isGemini
            ? "Pastikan koneksi server aktif dan Gemini API Key valid."
            : "Pastikan koneksi server aktif dan kredensial Hugging Face valid."
        });
      }
    } catch (e: any) {
      setEmbeddingTestResult({
        success: false,
        error: e.message || String(e),
        suggestion: "Gagal menghubungkan ke endpoint embedding server."
      });
    } finally {
      setIsTestingEmbedding(false);
    }
  };

  const fetchDebugLog = async () => {
    setIsLoadingDebug(true);
    try {
      const res = await fetch("/api/lorebook/debug");
      if (res.ok) {
        const data = await res.json();
        setDebugLogData(data.debugLog);
        setShowDebugModal(true);
      }
    } catch (e) {
      console.warn("Error fetching debug log:", e);
    } finally {
      setIsLoadingDebug(false);
    }
  };

  const isOpenRouter = settings.apiProvider === "openrouter";
  const isNemotron = isOpenRouter && (settings.model?.includes("nemotron") || !settings.model || settings.model.startsWith("gemini"));

  useEffect(() => {
    if (!isOpenRouter && activeTab === "openrouter_plugins") {
      setActiveTab("model");
    }
  }, [isOpenRouter, activeTab]);

  if (!isOpen) return null;

  const tabs: { id: SettingsTab; label: string; icon: any; badge?: string }[] = [
    { id: "model", label: "Model & API", icon: Brain, badge: isOpenRouter ? "OpenRouter" : "Gemini" },
    { id: "params", label: "Parameter & Token", icon: SlidersHorizontal, badge: isOpenRouter ? (isNemotron ? "Nemotron 550B" : "OpenRouter") : undefined },
    { id: "memory", label: "Memori & Hybrid Search", icon: Layers, badge: "Hybrid RRF" },
    { id: "tts", label: "Suara & Audio TTS", icon: Volume2, badge: settings.ttsVoice || "Kore" },
    { id: "appearance", label: "Tampilan & Wallpaper", icon: ImageIcon, badge: settings.autoSceneBg ? "Auto Scene" : (settings.chatBgImage ? `${settings.chatBgOpacity ?? 35}%` : undefined) },
    { id: "prompt", label: "Persona & Prompt", icon: MessageSquare },
    ...(isOpenRouter ? [{ id: "openrouter_plugins" as SettingsTab, label: "Plugin OpenRouter", icon: Globe, badge: settings.openRouterWebSearch ? "Web Search" : "Nonaktif" }] : []),
    { id: "sync", label: "Cloud Sync & Backup", icon: RefreshCw, badge: googleToken ? "Connected" : undefined },
    { id: "safety", label: "Keamanan & Cache", icon: Shield, badge: isOpenRouter ? "Bypassed" : undefined },
  ];

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/85 backdrop-blur-sm p-3 sm:p-4 animate-in fade-in duration-150">
      <div className="bg-[#24131d] border border-[#4d283c] rounded-2xl w-full max-w-4xl max-h-[92vh] flex flex-col shadow-2xl overflow-hidden">
        {/* Header */}
        <div className="bg-[#2a1622] border-b border-[#4d283c] px-5 py-4 flex items-center justify-between shrink-0">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-xl bg-pink-600/20 border border-pink-500/30 flex items-center justify-center text-pink-400 shadow-sm">
              <Sliders size={20} />
            </div>
            <div>
              <h2 className="text-lg font-bold text-gray-100">Pengaturan Sistem</h2>
              <p className="text-xs text-gray-400">Konfigurasi model, suara, wallpaper, dan sinkronisasi awan</p>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => handleExportSettings?.(includeApiKeysInExport)}
              className="hidden sm:inline-flex items-center gap-1.5 px-2.5 py-1.5 bg-[#38222d] hover:bg-[#482c3a] text-gray-200 border border-[#4d283c] rounded-lg text-[11px] font-medium transition-all cursor-pointer shadow-sm active:scale-95"
              title="Ekspor seluruh pengaturan aplikasi ke file .json untuk perangkat lain"
            >
              <Download size={12} className="text-emerald-400" />
              <span>Ekspor Pengaturan</span>
            </button>
            <button
              type="button"
              onClick={() => settingsFileInputRef.current?.click()}
              className="hidden sm:inline-flex items-center gap-1.5 px-2.5 py-1.5 bg-[#38222d] hover:bg-[#482c3a] text-gray-200 border border-[#4d283c] rounded-lg text-[11px] font-medium transition-all cursor-pointer shadow-sm active:scale-95"
              title="Impor file pengaturan .json dari perangkat lain"
            >
              <Upload size={12} className="text-pink-400" />
              <span>Impor Pengaturan</span>
            </button>
            <button 
              onClick={handleClose}
              className="p-2 text-gray-400 hover:text-white hover:bg-[#38222d] rounded-full transition-colors cursor-pointer"
            >
              <X size={20} />
            </button>
          </div>
        </div>

        {/* Modal Body: Left Category Tabs + Right Tab Content */}
        <div className="flex flex-col md:flex-row flex-1 overflow-hidden">
          {/* Category Tabs Sidebar */}
          <div className="w-full md:w-64 bg-[#1a0c14]/95 border-b md:border-b-0 md:border-r border-[#3d1f2e] p-2.5 md:p-3 flex md:flex-col gap-1.5 overflow-x-auto md:overflow-y-auto shrink-0 custom-scrollbar">
            {tabs.map(tab => {
              const Icon = tab.icon;
              const isActive = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  className={cn(
                    "flex items-center justify-between gap-2.5 px-3 py-2.5 rounded-xl text-xs font-semibold transition-all whitespace-nowrap md:whitespace-normal text-left cursor-pointer shrink-0 md:shrink select-none",
                    isActive
                      ? "bg-gradient-to-r from-pink-600 to-pink-700 text-white shadow-md shadow-pink-950/40"
                      : "text-gray-400 hover:text-gray-200 hover:bg-[#281420]"
                  )}
                >
                  <div className="flex items-center gap-2.5">
                    <Icon size={16} className={isActive ? "text-white" : "text-pink-400/80"} />
                    <span>{tab.label}</span>
                  </div>
                  {tab.badge && (
                    <span className={cn(
                      "text-[10px] font-mono px-1.5 py-0.2 rounded-full hidden md:inline-block",
                      isActive ? "bg-white/20 text-white" : "bg-pink-950/60 text-pink-300 border border-pink-500/20"
                    )}>
                      {tab.badge}
                    </span>
                  )}
                </button>
              );
            })}
          </div>

          {/* Tab Content Panel */}
          <div className="flex-1 overflow-y-auto p-4 sm:p-6 space-y-6 custom-scrollbar bg-[#211019]/60">
            {/* TAB 1: MODEL & API */}
            {activeTab === "model" && (
              <div className="space-y-5 animate-in fade-in duration-150">
                <div className="border-b border-[#3d1f2e] pb-3">
                  <h3 className="text-sm font-bold text-gray-200">Konfigurasi Model & Penyedia AI</h3>
                  <p className="text-xs text-gray-400">Pilih provider, kelola API Key multi-rotasi, dan tentukan mode reasoning.</p>
                </div>

                {/* API Provider */}
                <div className="space-y-2 bg-[#1a0c14] border border-[#3d1f2e] rounded-xl p-4">
                  <div className="flex items-center justify-between">
                    <label className="block text-xs font-semibold text-gray-300 uppercase tracking-wider">Penyedia API (Provider)</label>
                    <span className={cn(
                      "text-[10px] font-mono px-2 py-0.5 rounded-full border font-bold",
                      isOpenRouter 
                        ? "bg-purple-950/80 text-purple-300 border-purple-500/40" 
                        : "bg-pink-950/80 text-pink-300 border-pink-500/40"
                    )}>
                      {isOpenRouter ? "OpenRouter Gateway Active" : "Google Gemini AI Studio Active"}
                    </span>
                  </div>
                  <select 
                    value={settings.apiProvider || "gemini"}
                    onChange={e => {
                      const newProvider = e.target.value as "gemini" | "openrouter";
                      if (newProvider === "openrouter") {
                        updateSettings((prev) => ({
                          ...prev,
                          apiProvider: "openrouter" as const,
                          model: (prev.model && !prev.model.toLowerCase().includes("gemini")) ? prev.model : "nvidia/nemotron-3-ultra-550b-a55b",
                          temperature: 1.0,
                          topP: 0.95,
                          maxOutputTokens: Math.max(prev.maxOutputTokens || 4096, 4096),
                          thinkingEnabled: true
                        }));
                      } else {
                        updateSettings((prev) => ({
                          ...prev,
                          apiProvider: "gemini" as const,
                          model: prev.model?.toLowerCase().includes("gemini") ? prev.model.replace(/^models\//, "") : "gemini-3.8-flash",
                          temperature: 0.9,
                          topP: 0.95,
                          maxOutputTokens: Math.min(prev.maxOutputTokens || 4096, 8192)
                        }));
                      }
                    }}
                    className="w-full bg-[#24131d] border border-[#4d283c] rounded-lg px-3.5 py-2.5 text-sm text-gray-200 focus:outline-none focus:border-pink-500 font-medium cursor-pointer"
                  >
                    <option value="gemini">Google Gemini AI Studio (Direkomendasikan)</option>
                    <option value="openrouter">OpenRouter AI (Multi-Model Gateway • NVIDIA Nemotron)</option>
                  </select>
                </div>

                {settings.apiProvider === "openrouter" ? (
                  <div className="space-y-4 animate-in fade-in duration-150">
                    {/* OpenRouter Mode Active Notice */}
                    <div className="p-3.5 bg-gradient-to-r from-purple-950/60 to-[#22101f] border border-purple-500/30 rounded-xl space-y-1 text-xs">
                      <div className="flex items-center justify-between">
                        <span className="font-bold text-purple-300 flex items-center gap-1.5">
                          <Cpu size={15} className="text-purple-400" />
                          <span>Mode OpenRouter Aktif — Pengaturan Gemini Dinonaktifkan</span>
                        </span>
                        <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-purple-900/40 text-purple-200 border border-purple-500/30">
                          Frontier Routing
                        </span>
                      </div>
                      <p className="text-[11.5px] text-gray-300 leading-relaxed">
                        Semua parameter Gemini AI Studio (filter keamanan, kuota token internal) dinonaktifkan dan disesuaikan secara khusus dengan ekosistem OpenRouter.
                      </p>
                    </div>

                    {/* API Key OpenRouter Card */}
                    <div className="space-y-3 bg-[#1a0c14] border border-[#3d1f2e] rounded-xl p-4 md:p-5">
                      <div className="flex items-center justify-between flex-wrap gap-2">
                        <div>
                          <label className="block text-xs font-bold text-gray-200 uppercase tracking-wider">
                            API Key OpenRouter
                          </label>
                          <span className="text-[11px] text-gray-400">
                            Mendukung rotasi multi-kunci otomatis dan load balancing
                          </span>
                        </div>
                        <div className="flex items-center gap-1.5 flex-wrap">
                          <span className="text-[10.5px] font-semibold px-2 py-0.5 rounded-full bg-emerald-950/70 text-emerald-300 border border-emerald-700/50 flex items-center gap-1">
                            🛡️ Identity Cloaking ON
                          </span>
                          {parseApiKeysCount(settings.openRouterApiKey) > 1 ? (
                            <span className="text-[10.5px] font-semibold px-2.5 py-0.5 rounded-full bg-purple-900/60 text-purple-300 border border-purple-700/50 flex items-center gap-1">
                              🔀 Shuffling ({parseApiKeysCount(settings.openRouterApiKey)} Kunci Terdeteksi)
                            </span>
                          ) : (
                            <span className="text-[11px] text-gray-300 bg-[#25131e] px-2.5 py-0.5 rounded-lg border border-[#4d283c]">
                              {parseApiKeysCount(settings.openRouterApiKey) === 1 ? "1 Kunci Aktif" : "Kunci Belum Diisi"}
                            </span>
                          )}
                        </div>
                      </div>
                      <textarea 
                        rows={6}
                        value={settings.openRouterApiKey || ""}
                        onChange={e => {
                          const val = e.target.value;
                          updateSettings({ openRouterApiKey: val });
                        }}
                        placeholder="sk-or-v1-..."
                        className="w-full bg-[#1b0e16] border border-[#522b40] focus:border-purple-500 rounded-xl px-4 py-3 text-sm text-gray-100 focus:outline-none font-mono leading-relaxed min-h-[140px] resize-y shadow-inner custom-scrollbar selection:bg-purple-500/40"
                      />
                      <p className="text-[11px] text-gray-400 leading-relaxed">
                        💡 Tip: Masukkan satu atau beberapa API Key OpenRouter (pisahkan dengan koma atau baris baru). Sistem otomatis merotasi kunci secara acak di setiap permintaan chat turn.
                      </p>
                    </div>

                    {/* OpenRouter Model Selection */}
                    <div className="space-y-3 bg-[#1a0c14] border border-[#3d1f2e] rounded-xl p-4 md:p-5">
                      <div className="flex items-center justify-between">
                        <label className="block text-xs font-bold text-gray-200 uppercase tracking-wider">
                          Model ID OpenRouter
                        </label>
                        <span className="text-[10.5px] font-mono text-purple-300 bg-purple-950/80 px-2 py-0.5 rounded border border-purple-800/40 font-semibold truncate max-w-[200px]">
                          {settings.model || "nvidia/nemotron-3-ultra-550b-a55b"}
                        </span>
                      </div>
                      <input 
                        type="text" 
                        value={settings.model}
                        onChange={e => {
                          const val = e.target.value;
                          updateSettings({ model: val });
                        }}
                        placeholder="nvidia/nemotron-3-ultra-550b-a55b"
                        className="w-full bg-[#1b0e16] border border-[#522b40] focus:border-purple-500 rounded-xl px-4 py-2.5 text-sm text-gray-100 focus:outline-none font-mono shadow-inner"
                      />

                      {/* Quick Model Presets */}
                      <div className="space-y-1.5 pt-1">
                        <span className="text-[11px] text-gray-400 font-medium">Pilihan Cepat Model Populer:</span>
                        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                          <button
                            type="button"
                            onClick={() => {
                              updateSettings((prev) => ({
                                ...prev,
                                model: "nvidia/nemotron-3-ultra-550b-a55b",
                                temperature: 1.0,
                                topP: 0.95,
                                maxOutputTokens: Math.max(prev.maxOutputTokens || 4096, 4096),
                                thinkingEnabled: true,
                                repetitionPenalty: prev.repetitionPenalty || 1.05
                              }));
                            }}
                            className={cn(
                              "p-2.5 rounded-xl border text-left transition-all cursor-pointer flex flex-col gap-0.5",
                              settings.model === "nvidia/nemotron-3-ultra-550b-a55b"
                                ? "bg-emerald-950/70 border-emerald-500/80 text-emerald-200 shadow-sm ring-1 ring-emerald-500/50"
                                : "bg-[#24131d] border-[#4d283c] text-gray-300 hover:text-white hover:bg-[#2d1825]"
                            )}
                          >
                            <div className="flex items-center justify-between">
                              <span className="text-xs font-bold text-emerald-300 flex items-center gap-1.5">
                                <Cpu size={13} className="text-emerald-400" />
                                ★ NVIDIA Nemotron 3 Ultra (550B MoE)
                              </span>
                              <span className="text-[9.5px] font-mono px-1.5 py-0.2 rounded bg-emerald-900/60 text-emerald-300">
                                Rekomendasi
                              </span>
                            </div>
                            <span className="text-[10px] text-gray-400 font-mono">nvidia/nemotron-3-ultra-550b-a55b • 1M Konteks</span>
                          </button>

                          <button
                            type="button"
                            onClick={() => {
                              updateSettings((prev) => ({
                                ...prev,
                                model: "nvidia/nemotron-3-ultra-550b-a55b:free",
                                temperature: 1.0,
                                topP: 0.95,
                                maxOutputTokens: Math.max(prev.maxOutputTokens || 4096, 4096),
                                thinkingEnabled: true
                              }));
                            }}
                            className={cn(
                              "p-2.5 rounded-xl border text-left transition-all cursor-pointer flex flex-col gap-0.5",
                              settings.model === "nvidia/nemotron-3-ultra-550b-a55b:free"
                                ? "bg-emerald-950/70 border-emerald-500/80 text-emerald-200 shadow-sm ring-1 ring-emerald-500/50"
                                : "bg-[#24131d] border-[#4d283c] text-gray-300 hover:text-white hover:bg-[#2d1825]"
                            )}
                          >
                            <div className="flex items-center justify-between">
                              <span className="text-xs font-bold text-emerald-300">NVIDIA Nemotron 3 Ultra (Free Tier)</span>
                              <span className="text-[9.5px] font-mono px-1.5 py-0.2 rounded bg-emerald-900/60 text-emerald-300">Free</span>
                            </div>
                            <span className="text-[10px] text-gray-400 font-mono">nvidia/nemotron-3-ultra-550b-a55b:free</span>
                          </button>

                          <button
                            type="button"
                            onClick={() => {
                              updateSettings({
                                model: "deepseek/deepseek-r1",
                                temperature: 0.6,
                                topP: 0.95,
                                thinkingEnabled: true
                              });
                            }}
                            className={cn(
                              "p-2 rounded-lg border text-left transition-all cursor-pointer text-xs",
                              settings.model === "deepseek/deepseek-r1"
                                ? "bg-purple-950/70 border-purple-500 text-purple-200"
                                : "bg-[#24131d] border-[#4d283c] text-gray-400 hover:text-gray-200"
                            )}
                          >
                            <div className="font-semibold text-gray-200">DeepSeek R1 (Reasoning 671B)</div>
                            <div className="text-[10px] text-gray-400 font-mono">deepseek/deepseek-r1</div>
                          </button>

                          <button
                            type="button"
                            onClick={() => {
                              updateSettings({
                                model: "meta-llama/llama-3.3-70b-instruct",
                                temperature: 0.8,
                                topP: 0.9
                              });
                            }}
                            className={cn(
                              "p-2 rounded-lg border text-left transition-all cursor-pointer text-xs",
                              settings.model === "meta-llama/llama-3.3-70b-instruct"
                                ? "bg-purple-950/70 border-purple-500 text-purple-200"
                                : "bg-[#24131d] border-[#4d283c] text-gray-400 hover:text-gray-200"
                            )}
                          >
                            <div className="font-semibold text-gray-200">Meta Llama 3.3 70B Instruct</div>
                            <div className="text-[10px] text-gray-400 font-mono">meta-llama/llama-3.3-70b-instruct</div>
                          </button>
                        </div>
                      </div>
                    </div>

                    {/* NVIDIA Nemotron 3 Ultra Specification & Tuned Card */}
                    {isNemotron && (
                      <div className="p-4 bg-gradient-to-br from-[#102419] to-[#151c17] border border-emerald-500/40 rounded-xl space-y-3 shadow-md animate-in fade-in">
                        <div className="flex items-center justify-between border-b border-emerald-500/20 pb-2">
                          <div className="flex items-center gap-2">
                            <Cpu size={18} className="text-emerald-400" />
                            <div>
                              <div className="text-xs font-bold text-emerald-300 uppercase tracking-wider">
                                NVIDIA Nemotron 3 Ultra (550B LatentMoE)
                              </div>
                              <div className="text-[10.5px] text-gray-300">Frontier-Scale Hybrid Transformer-Mamba Architecture</div>
                            </div>
                          </div>
                          <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-emerald-950 border border-emerald-700/60 text-emerald-300 font-bold">
                            55B Active / 550B Total
                          </span>
                        </div>

                        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-[11px] font-mono">
                          <div className="bg-[#0b1710] p-2 rounded-lg border border-emerald-900/50 text-center">
                            <span className="text-[9.5px] uppercase text-gray-400 block font-sans">Jendela Konteks</span>
                            <span className="text-emerald-300 font-bold">1,000,000 Tok</span>
                          </div>
                          <div className="bg-[#0b1710] p-2 rounded-lg border border-emerald-900/50 text-center">
                            <span className="text-[9.5px] uppercase text-gray-400 block font-sans">Max Output</span>
                            <span className="text-emerald-300 font-bold">182,520 Tok</span>
                          </div>
                          <div className="bg-[#0b1710] p-2 rounded-lg border border-emerald-900/50 text-center">
                            <span className="text-[9.5px] uppercase text-gray-400 block font-sans">Rekomendasi Temp</span>
                            <span className="text-emerald-300 font-bold">1.0</span>
                          </div>
                          <div className="bg-[#0b1710] p-2 rounded-lg border border-emerald-900/50 text-center">
                            <span className="text-[9.5px] uppercase text-gray-400 block font-sans">Rekomendasi Top-P</span>
                            <span className="text-emerald-300 font-bold">0.95</span>
                          </div>
                        </div>

                        <div className="flex items-center justify-between gap-3 pt-1">
                          <p className="text-[11px] text-gray-300 leading-relaxed">
                            Dilengkapi kemampuan penalaran mendalam dan ekstraksi tag <code className="text-emerald-300 font-mono">&lt;think&gt;</code> otomatis langsung ke accordion penalaran obrolan.
                          </p>
                          <button
                            type="button"
                            onClick={() => {
                              updateSettings((prev) => ({
                                ...prev,
                                temperature: 1.0,
                                topP: 0.95,
                                maxOutputTokens: Math.max(prev.maxOutputTokens || 4096, 8192),
                                thinkingEnabled: true,
                                repetitionPenalty: 1.05
                              }));
                              onShowToast?.("Parameter resmi rekomendasi NVIDIA Nemotron 3 Ultra berhasil diterapkan!", "success");
                            }}
                            className="shrink-0 px-3 py-1.5 bg-emerald-700 hover:bg-emerald-600 text-white rounded-lg text-xs font-bold transition-all shadow-sm active:scale-95 cursor-pointer"
                          >
                            ⚡ Terapkan Setting NVIDIA
                          </button>
                        </div>
                      </div>
                    )}

                    {/* OpenRouter Reasoning / Thinking Configuration */}
                    <div className="space-y-3 bg-[#1a0c14] border border-[#3d1f2e] rounded-xl p-4">
                      <div className="flex items-center justify-between">
                        <div>
                          <div className="text-sm font-semibold text-gray-200 flex items-center gap-1.5">
                            <Brain size={16} className={settings.thinkingEnabled ? "text-purple-400 animate-pulse" : "text-gray-400"} />
                            <span>Mode Berpikir (Reasoning / Thinking Trace)</span>
                          </div>
                          <p className="text-xs text-gray-500 mt-0.5">Penalaran internal eksplisit untuk Nemotron 3 Ultra dan model reasoning OpenRouter.</p>
                        </div>
                        <label className="relative inline-flex items-center cursor-pointer">
                          <input
                            type="checkbox"
                            checked={settings.thinkingEnabled ?? true}
                            onChange={(e) => {
                              updateSettings({ thinkingEnabled: e.target.checked });
                            }}
                            className="sr-only peer"
                          />
                          <div className="w-11 h-6 bg-[#38222d] peer-focus:outline-none rounded-full peer peer-checked:after:translate-x-full peer-checked:after:border-white after:content-[''] after:absolute after:top-[2px] after:left-[2px] after:bg-white after:rounded-full after:h-5 after:w-5 after:transition-all peer-checked:bg-purple-600"></div>
                        </label>
                      </div>

                      {settings.thinkingEnabled && (
                        <div className="pt-3 border-t border-[#3d1f2e]/60 space-y-2">
                          <label className="block text-xs font-semibold text-gray-300">Level Upaya Penalaran (Reasoning Effort)</label>
                          <div className="grid grid-cols-3 gap-2">
                            {(["LOW", "MEDIUM", "HIGH"] as const).map((lvl) => (
                              <button
                                key={lvl}
                                type="button"
                                onClick={() => {
                                  updateSettings({ thinkingLevel: lvl as any });
                                }}
                                className={cn(
                                  "py-2 px-3 rounded-xl border text-xs font-bold transition-all text-center cursor-pointer active:scale-95",
                                  (settings.thinkingLevel === lvl || (!settings.thinkingLevel && lvl === "HIGH"))
                                    ? "bg-purple-600 border-purple-500 text-white shadow-md shadow-purple-950/40"
                                    : "bg-[#24131d] border-[#4d283c] text-gray-400 hover:text-gray-200"
                                )}
                              >
                                {lvl === "LOW" ? "Low (Cepat)" : lvl === "MEDIUM" ? "Medium" : "High (Maksimal)"}
                              </button>
                            ))}
                          </div>
                        </div>
                      )}
                    </div>

                    {/* Auto-Regenerate on Error Setting Card */}
                    {onToggleAutoRegenerate && (
                      <div className="flex items-center justify-between p-4 bg-[#1a0c14] border border-[#3d1f2e] rounded-xl gap-4">
                        <div className="space-y-1 max-w-lg">
                          <div className="flex items-center gap-2">
                            <span className="text-xs font-semibold text-gray-200 uppercase tracking-wider flex items-center gap-1.5">
                              <span className="text-amber-400">🔁</span> Auto-Regenerate Saat Error (Rotasi OpenRouter)
                            </span>
                            <span className={cn(
                              "text-[10px] font-bold px-2 py-0.5 rounded-full border",
                              autoRegenerateOnError 
                                ? "bg-amber-950/80 text-amber-300 border-amber-500/50 animate-pulse" 
                                : "bg-gray-800 text-gray-400 border-gray-700"
                            )}>
                              {autoRegenerateOnError ? "AKTIF" : "NONAKTIF"}
                            </span>
                          </div>
                          <p className="text-[11.5px] text-gray-400 leading-relaxed">
                            Jika endpoint OpenRouter mengalami antrean padat, kuota habis (429), atau kendala jaringan, sistem otomatis mencoba ulang dan merotasi kunci OpenRouter Anda hingga narasi berhasil diterima.
                          </p>
                        </div>
                        <button
                          type="button"
                          onClick={onToggleAutoRegenerate}
                          className={cn(
                            "relative inline-flex h-6 w-11 shrink-0 cursor-pointer rounded-full border-2 border-transparent transition-colors duration-200 ease-in-out focus:outline-none shadow-inner",
                            autoRegenerateOnError ? "bg-amber-600 shadow-amber-900/50" : "bg-gray-700"
                          )}
                          title="Klik untuk menyalakan/mematikan Auto-Regenerate secara manual"
                        >
                          <span
                            className={cn(
                              "pointer-events-none inline-block h-5 w-5 transform rounded-full bg-white shadow-md ring-0 transition duration-200 ease-in-out",
                              autoRegenerateOnError ? "translate-x-5" : "translate-x-0"
                            )}
                          />
                        </button>
                      </div>
                    )}

                    {/* OpenRouter Context Compression (Middle-Out) Plugin */}
                    <div className="space-y-2 bg-[#1a0c14] border border-[#3d1f2e] rounded-xl p-4">
                      <div className="flex items-center justify-between">
                        <div>
                          <div className="text-xs font-semibold text-gray-200 flex items-center gap-1.5">
                            <Layers size={14} className="text-purple-400" />
                            <span>Plugin Kompresi Konteks (Middle-Out Truncation)</span>
                          </div>
                          <p className="text-[11px] text-gray-400 mt-0.5">
                            Secara otomatis memangkas bagian tengah obrolan jika batas token provider OpenRouter terlampaui.
                          </p>
                        </div>
                        <label className="relative inline-flex items-center cursor-pointer shrink-0 ml-3">
                          <input 
                            type="checkbox"
                            checked={Boolean(settings.openRouterMiddleOut)}
                            onChange={e => {
                              updateSettings({ openRouterMiddleOut: e.target.checked });
                            }}
                            className="sr-only peer"
                          />
                          <div className="w-9 h-5 bg-[#38222d] peer-focus:outline-none rounded-full peer peer-checked:after:translate-x-full peer-checked:after:border-white after:content-[''] after:absolute after:top-[2px] after:left-[2px] after:bg-white after:rounded-full after:h-4 after:w-4 after:transition-all peer-checked:bg-purple-600"></div>
                        </label>
                      </div>
                    </div>
                  </div>
                ) : (
                  <>
                    {/* Gemini API Key */}
                    <div className="space-y-3 bg-[#1a0c14] border border-[#3d1f2e] rounded-xl p-4 md:p-5">
                      <div className="flex items-center justify-between flex-wrap gap-2">
                        <div>
                          <label className="block text-xs font-bold text-gray-200 uppercase tracking-wider">
                            API Key Gemini (Google AI Studio)
                          </label>
                          <span className="text-[11px] text-gray-400">
                            Mendukung rotasi multi-kunci otomatis untuk membagi beban trafik
                          </span>
                        </div>
                        <div className="flex items-center gap-1.5 flex-wrap">
                          <button
                            type="button"
                            onClick={async () => {
                              const merged = mergeApiKeyStrings(settings.apiKey, settings.geminiEmbeddingApiKey, settings.embeddingApiKey);
                              clearGeminiEmbeddingCooldown(merged);
                              try {
                                await fetch("/api/keys/reset-cooldown", {
                                  method: "POST",
                                  headers: { "Content-Type": "application/json" },
                                  body: JSON.stringify({ apiKey: merged, clearAll: true })
                                });
                                onShowToast?.("Cooldown kuota RPM/TPM/RPD & karantina kunci berhasil direset.", "success");
                              } catch {
                                onShowToast?.("Cooldown lokal berhasil direset.", "success");
                              }
                            }}
                            className="text-[10.5px] font-semibold px-2.5 py-0.5 rounded-full bg-[#2b1723] hover:bg-[#3c2031] text-amber-300 border border-amber-500/40 flex items-center gap-1 transition-colors cursor-pointer"
                            title="Reset manual seluruh cooldown kuota RPM/TPM/RPD dan karantina kunci"
                          >
                            <RefreshCw size={11} />
                            <span>Reset Cooldown</span>
                          </button>
                          {parseApiKeysCount(settings.apiKey) > 1 ? (
                            <span className="text-[10.5px] font-semibold px-2.5 py-0.5 rounded-full bg-pink-900/60 text-pink-300 border border-pink-700/50 flex items-center gap-1">
                              🔀 Rotation Active ({parseApiKeysCount(settings.apiKey)} Kunci)
                            </span>
                          ) : (
                            <span className="text-[11px] text-gray-300 bg-[#25131e] px-2.5 py-0.5 rounded-lg border border-[#4d283c]">
                              {parseApiKeysCount(settings.apiKey) === 1 ? "1 Kunci Aktif" : "Kunci Belum Diisi"}
                            </span>
                          )}
                        </div>
                      </div>
                      <textarea 
                        rows={8}
                        value={settings.apiKey}
                        onChange={e => {
                          const val = e.target.value;
                          updateSettings((prev) => {
                            const next = { ...prev, apiKey: val };
                            const merged = mergeApiKeyStrings(val, next.geminiEmbeddingApiKey, next.embeddingApiKey);
                            clearGeminiEmbeddingCooldown(merged);
                            if (resetCooldownTimerRef.current) {
                              clearTimeout(resetCooldownTimerRef.current);
                            }
                            resetCooldownTimerRef.current = setTimeout(() => {
                              syncResetServerCooldown(merged);
                            }, 400);
                            return next;
                          });
                        }}
                        placeholder="Masukkan satu atau beberapa API Key Gemini (1 kunci per baris, atau pisahkan dengan koma)..."
                        className="w-full bg-[#1b0e16] border border-[#522b40] focus:border-pink-500 rounded-xl px-4 py-3.5 text-sm text-gray-100 focus:outline-none font-mono leading-relaxed min-h-[180px] resize-y shadow-inner custom-scrollbar selection:bg-pink-500/40"
                      />
                      <div className="flex flex-wrap items-center gap-2">
                        <button
                          type="button"
                          onClick={handleTestGeminiConnection}
                          disabled={isTestingGemini}
                          className={cn(
                            "inline-flex items-center gap-1.5 px-3 py-2 rounded-lg text-xs font-semibold border transition-all",
                            isTestingGemini
                              ? "bg-[#38222d] border-[#4d283c] text-gray-400 cursor-wait"
                              : "bg-emerald-900/30 hover:bg-emerald-900/50 border-emerald-700/50 text-emerald-200 cursor-pointer"
                          )}
                        >
                          {isTestingGemini ? <Loader2 size={13} className="animate-spin" /> : <Zap size={13} />}
                          {isTestingGemini ? "Menghubungi Google AI Studio..." : "Tes Koneksi Gemini"}
                        </button>
                        {geminiConnectionResult && (
                          <span className={cn(
                            "text-[11px] font-mono",
                            geminiConnectionResult.success ? "text-emerald-300" : "text-rose-300"
                          )}>
                            {geminiConnectionResult.success
                              ? `✓ Server terhubung • ${geminiConnectionResult.model} • ${geminiConnectionResult.latencyMs} ms • ${geminiConnectionResult.keysAttempted} key`
                              : `✕ ${geminiConnectionResult.error}`}
                          </span>
                        )}
                      </div>
                      {geminiConnectionResult?.success && (
                        <p className="text-[10.5px] text-emerald-300/80">
                          Balasan uji: <span className="font-mono">{geminiConnectionResult.replyPreview}</span>
                        </p>
                      )}
                      <div className="space-y-1 text-[11px] text-gray-400 leading-relaxed bg-[#23121c]/60 p-2.5 rounded-lg border border-[#3d1f2e]/60">
                        <p className="flex items-start gap-1.5 text-gray-300">
                          <span className="text-pink-400 font-bold shrink-0">🔀</span>
                          <span>
                            <strong className="text-pink-300">Private Multi-Key Rotation:</strong> Setiap query (chat turn, ringkasan naratif, TTS suara, dan vektor Lorebook) otomatis merotasi kunci secara bergilir dan independen. Jika kuota satu kunci terkena limit (429), sistem langsung beralih ke kunci berikutnya secara transparan.
                          </span>
                        </p>
                        <p className="flex items-start gap-1.5 text-gray-300 pt-0.5">
                          <span className="text-emerald-400 font-bold shrink-0">🛡️</span>
                          <span>
                            <strong className="text-emerald-300">Identity Cloaking:</strong> Setiap panggilan mengacak User-Agent browser modern, Sec-CH-UA, dan Accept-Language serta meniadakan header pelacakan SDK, sehingga server Google tidak dapat mengidentifikasi atau menghubungkan bahwa request berasal dari satu pengguna.
                          </span>
                        </p>
                      </div>
                    </div>

                    {/* Auto-Regenerate on Error Setting Card */}
                    {onToggleAutoRegenerate && (
                      <div className="flex items-center justify-between p-4 bg-[#1a0c14] border border-[#3d1f2e] rounded-xl gap-4">
                        <div className="space-y-1 max-w-lg">
                          <div className="flex items-center gap-2">
                            <span className="text-xs font-semibold text-gray-200 uppercase tracking-wider flex items-center gap-1.5">
                              <span className="text-amber-400">🔁</span> Auto-Regenerate Saat Error (Rotasi Kunci)
                            </span>
                            <span className={cn(
                              "text-[10px] font-bold px-2 py-0.5 rounded-full border",
                              autoRegenerateOnError 
                                ? "bg-amber-950/80 text-amber-300 border-amber-500/50 animate-pulse" 
                                : "bg-gray-800 text-gray-400 border-gray-700"
                            )}>
                              {autoRegenerateOnError ? "AKTIF" : "NONAKTIF"}
                            </span>
                          </div>
                          <p className="text-[11.5px] text-gray-400 leading-relaxed">
                            Jika AI mengalami kendala seperti batas kuota (<em>rate limit 429</em>), kunci ditolak (<em>403/invalid</em>), lonjakan server, atau respons kosong, sistem akan terus mencoba ulang secara otomatis dengan merotasi kunci API. Begitu AI berhasil merespons dengan sempurna tanpa error, fitur ini akan mati secara otomatis.
                          </p>
                        </div>
                        <button
                          type="button"
                          onClick={onToggleAutoRegenerate}
                          className={cn(
                            "relative inline-flex h-6 w-11 shrink-0 cursor-pointer rounded-full border-2 border-transparent transition-colors duration-200 ease-in-out focus:outline-none shadow-inner",
                            autoRegenerateOnError ? "bg-amber-600 shadow-amber-900/50" : "bg-gray-700"
                          )}
                          title="Klik untuk menyalakan/mematikan Auto-Regenerate secara manual"
                        >
                          <span
                            className={cn(
                              "pointer-events-none inline-block h-5 w-5 transform rounded-full bg-white shadow-md ring-0 transition duration-200 ease-in-out",
                              autoRegenerateOnError ? "translate-x-5" : "translate-x-0"
                            )}
                          />
                        </button>
                      </div>
                    )}

                    {/* Model Selection */}
                    <div className="space-y-2 bg-[#1a0c14] border border-[#3d1f2e] rounded-xl p-4">
                      <label className="block text-xs font-semibold text-gray-300 uppercase tracking-wider">Model Gemini AI</label>
                      <select 
                        value={(settings.model || "gemini-3.8-flash").replace(/^models\//, "")}
                        onChange={e => {
                          const nextModel = e.target.value;
                          const lowerNext = nextModel.toLowerCase();
                          const isNextHelium = lowerNext.includes("gemini-helium");
                          const isNextG4 = /\bgemini-4(?:[.-]|$)/.test(lowerNext) || isNextHelium;
                          const isNextHighReasoning =
                            isNextHelium ||
                            lowerNext.includes("gemini-4-hydrogen") ||
                            lowerNext.includes("4-hydrogen") ||
                            lowerNext.includes("gemini-4-neon") ||
                            lowerNext.includes("4-neon");
                          updateSettings((prev) => {
                            let nextThinkingLevel = prev.thinkingLevel;
                            if (isNextG4) {
                              if (nextThinkingLevel === "MINIMAL" && !isNextHelium) {
                                nextThinkingLevel = "LOW";
                              } else if (!isNextHighReasoning && nextThinkingLevel === "XHIGH") {
                                nextThinkingLevel = "HIGH";
                              } else if (!nextThinkingLevel) {
                                nextThinkingLevel = isNextHighReasoning ? "HIGH" : "MEDIUM";
                              }
                            } else {
                              if (nextThinkingLevel === "XHIGH" || nextThinkingLevel === "MEDIUM") {
                                nextThinkingLevel = nextThinkingLevel === "XHIGH" ? "HIGH" : "LOW";
                              }
                            }
                            return { ...prev, model: nextModel, thinkingLevel: nextThinkingLevel };
                          });
                        }}
                        className="w-full bg-[#24131d] border border-[#4d283c] rounded-lg px-3.5 py-2.5 text-sm text-gray-200 focus:outline-none focus:border-pink-500 font-sans"
                      >
                        <optgroup label="Gemini Helium (Terbaru)">
                          <option value="gemini-helium">Gemini Helium (Flash Tier • Cepat, Efisien &amp; 5 Level Berpikir)</option>
                        </optgroup>
                        <optgroup label="Gemini 4 (Flagship Terbaru)">
                          <option value="gemini-4-hydrogen">Gemini 4 Hydrogen (Flash Tier • Cepat, Agentic &amp; Cerdas)</option>
                          <option value="gemini-4-neon">Gemini 4 Neon (Fast Tier • Responsif &amp; Penalaran)</option>
                          <option value="gemini-4-argon">Gemini 4 Argon (Pro Tier • Penalaran Mendalam [Paid Key])</option>
                          <option value="gemini-4-carbon">Gemini 4 Carbon (Deep Reasoning • Tugas Kompleks [Paid Key])</option>
                        </optgroup>
                        <optgroup label="Gemini 3.8">
                          <option value="gemini-3.8-flash">Gemini 3.8 Flash (Cepat, Cerdas &amp; Responsif)</option>
                        </optgroup>
                        <optgroup label="Gemini 3.7 (Latest)">
                          <option value="gemini-3.7-flash">Gemini 3.7 Flash (Ultra Fast)</option>
                        </optgroup>
                        <optgroup label="Gemini 3.6">
                          <option value="gemini-3.6-flash">Gemini 3.6 Flash</option>
                        </optgroup>
                        <optgroup label="Gemini 3.5 (Paling Direkomendasikan)">
                          <option value="gemini-3.5-flash">Gemini 3.5 Flash (Terbaik &amp; Seimbang)</option>
                          <option value="gemini-3.5-flash-lite">Gemini 3.5 Flash Lite (Hemat Kuota &amp; Cepat)</option>
                        </optgroup>
                        <optgroup label="Gemma 4 (Open Models)">
                          <option value="gemma-4-31b-it">Gemma 4 31B</option>
                          <option value="gemma-4-26b-a4b-it">Gemma 4 26B</option>
                        </optgroup>
                        <optgroup label="Gemini Latest Aliases">
                          <option value="gemini-flash-latest">Gemini Flash Latest</option>
                          <option value="gemini-pro-latest">Gemini Pro Latest</option>
                          <option value="gemini-flash-lite-latest">Gemini Flash Lite Latest</option>
                        </optgroup>
                        <optgroup label="Experimental / Lab">
                          <option value="gemini-3.1-pro-experimental">Gemini 3.1 Pro (Experimental)</option>
                          <option value="gemini-3.1-flash-experimental">Gemini 3.1 Flash (Experimental)</option>
                        </optgroup>
                        <optgroup label="Gemini 3.1">
                          <option value="gemini-3.1-pro-preview">Gemini 3.1 Pro Preview</option>
                          <option value="gemini-3.1-flash-preview">Gemini 3.1 Flash Preview</option>
                          <option value="gemini-3.1-flash-lite">Gemini 3.1 Flash Lite</option>
                        </optgroup>
                      </select>
                      {(/\bgemini-4(?:[.-]|$)/.test((settings.model || "").toLowerCase()) || (settings.model || "").toLowerCase().includes("gemini-helium")) && (() => {
                        const lowerInfo = (settings.model || "").toLowerCase();
                        const isHeliumInfo = lowerInfo.includes("gemini-helium");
                        const isHydrogenOrNeon = lowerInfo.includes("hydrogen") || lowerInfo.includes("neon");
                        return (
                          <div className="mt-2 p-2.5 bg-pink-950/30 border border-pink-500/30 rounded-lg text-[11px] text-pink-200/90 leading-relaxed space-y-1">
                            <div className="font-semibold text-pink-300">
                              {isHeliumInfo ? "Adaptasi Resmi: Gemini Helium" : "Adaptasi Resmi: Keluarga Gemini 4 Series"}
                            </div>
                            <p>
                              • <strong>Sampling Otomatis:</strong> Temperature, Top P, dan Top K dikelola otomatis oleh model (tidak dikirim ke API sesuai spesifikasi resmi).<br />
                              • <strong>Mode Berpikir:</strong> Saat nonaktif menggunakan level <code className="text-pink-300">{isHeliumInfo ? "MINIMAL" : "LOW"}</code> (<code>includeThoughts: false</code>) agar respons cepat; saat aktif{" "}
                              {isHeliumInfo
                                ? <>Gemini Helium mendukung <code className="text-pink-300">MINIMAL / LOW / MEDIUM / HIGH (Default) / XHIGH</code>.</>
                                : isHydrogenOrNeon
                                  ? <>Hydrogen &amp; Neon mendukung <code className="text-pink-300">LOW / MEDIUM / HIGH (Default) / XHIGH</code>.</>
                                  : <>Argon &amp; Carbon mendukung <code className="text-pink-300">LOW / MEDIUM (Default) / HIGH</code> (memerlukan <strong>Paid API Key</strong>).</>}<br />
                              • <strong>Kapasitas &amp; Caching:</strong> Konteks terpadu <strong>1.048.576 token</strong>, output tunggal default hingga <strong>65.536 token</strong>, serta Implicit Caching otomatis (explicit caching tidak didukung).
                            </p>
                          </div>
                        );
                      })()}
                    </div>

                    {/* Mode Berpikir / Reasoning */}
                    <div className="space-y-3 bg-[#1a0c14] border border-[#3d1f2e] rounded-xl p-4">
                      <div className="flex items-center justify-between">
                        <div>
                          <div className="text-sm font-semibold text-gray-200 flex items-center gap-1.5">
                            <Brain size={16} className={settings.thinkingEnabled ? "text-pink-400 animate-pulse" : "text-gray-400"} />
                            <span>Mode Berpikir (Reasoning Mode)</span>
                          </div>
                          <p className="text-xs text-gray-500 mt-0.5">Penalaran internal Gemini 3 &amp; 4 series sebelum memberikan respon.</p>
                        </div>
                        <label className="relative inline-flex items-center cursor-pointer">
                          <input
                            type="checkbox"
                            checked={settings.thinkingEnabled ?? false}
                            onChange={(e) => updateSettings({ thinkingEnabled: e.target.checked })}
                            className="sr-only peer"
                          />
                          <div className="w-11 h-6 bg-[#38222d] peer-focus:outline-none rounded-full peer peer-checked:after:translate-x-full peer-checked:after:border-white after:content-[''] after:absolute after:top-[2px] after:left-[2px] after:bg-white after:rounded-full after:h-5 after:w-5 after:transition-all peer-checked:bg-pink-600"></div>
                        </label>
                      </div>

                      {settings.thinkingEnabled && (
                        <div className="pt-3 border-t border-[#3d1f2e]/60 space-y-2">
                          <label className="block text-xs font-semibold text-gray-300">Level Berpikir (Thinking Level)</label>
                          {(() => {
                            const lowerM = (settings.model || "").toLowerCase();
                            const isHelium = lowerM.includes("gemini-helium");
                            const isG4 = /\bgemini-4(?:[.-]|$)/.test(lowerM) || isHelium;
                            const isHighReasoning =
                              isHelium ||
                              lowerM.includes("gemini-4-hydrogen") ||
                              lowerM.includes("4-hydrogen") ||
                              lowerM.includes("gemini-4-neon") ||
                              lowerM.includes("4-neon");
                            if (isG4) {
                              const levels = isHelium
                                ? (["MINIMAL", "LOW", "MEDIUM", "HIGH", "XHIGH"] as const)
                                : isHighReasoning
                                  ? (["LOW", "MEDIUM", "HIGH", "XHIGH"] as const)
                                  : (["LOW", "MEDIUM", "HIGH"] as const);
                              const defaultLvl = isHighReasoning ? "HIGH" : "MEDIUM";
                              const effectiveLvl = settings.thinkingLevel === "MINIMAL" && !isHelium
                                ? "LOW"
                                : (!isHighReasoning && settings.thinkingLevel === "XHIGH")
                                  ? "HIGH"
                                  : (settings.thinkingLevel || defaultLvl);
                              return (
                                <div className={cn("grid gap-2", isHelium ? "grid-cols-5" : isHighReasoning ? "grid-cols-4" : "grid-cols-3")}>
                                  {levels.map((lvl) => (
                                    <button
                                      key={lvl}
                                      type="button"
                                      onClick={() => updateSettings({ thinkingLevel: lvl })}
                                      className={cn(
                                        "py-2 px-2 rounded-xl border text-xs font-bold transition-all text-center cursor-pointer active:scale-95",
                                        effectiveLvl === lvl
                                          ? "bg-pink-600 border-pink-500 text-white shadow-md shadow-pink-950/40"
                                          : "bg-[#24131d] border-[#4d283c] text-gray-400 hover:text-gray-200"
                                      )}
                                    >
                                      {lvl === "MINIMAL" ? "Minimal" : lvl === "LOW" ? "Low" : lvl === "MEDIUM" ? "Medium" : lvl === "HIGH" ? "High" : "XHigh"}
                                    </button>
                                  ))}
                                </div>
                              );
                            }
                            return (
                              <div className="grid grid-cols-3 gap-2">
                                {(["MINIMAL", "LOW", "HIGH"] as const).map((lvl) => (
                                  <button
                                    key={lvl}
                                    type="button"
                                    onClick={() => updateSettings({ thinkingLevel: lvl })}
                                    className={cn(
                                      "py-2 px-3 rounded-xl border text-xs font-bold transition-all text-center cursor-pointer active:scale-95",
                                      settings.thinkingLevel === lvl || (!settings.thinkingLevel && lvl === "HIGH")
                                        ? "bg-pink-600 border-pink-500 text-white shadow-md shadow-pink-950/40"
                                        : "bg-[#24131d] border-[#4d283c] text-gray-400 hover:text-gray-200"
                                    )}
                                  >
                                    {lvl === "MINIMAL" ? "Low (Cepat)" : lvl === "LOW" ? "Medium" : "High (Maksimal)"}
                                  </button>
                                ))}
                              </div>
                            );
                          })()}
                        </div>
                      )}
                    </div>

                    {/* Hugging Face Cloud Inference Vector Embedding */}
                    <div className="space-y-3 bg-[#1a0c14] border border-[#3d1f2e] rounded-xl p-4">
                      <div className="flex items-center justify-between">
                        <div className="flex items-center gap-2">
                          <Layers size={16} className="text-pink-400" />
                          <label className="text-xs font-semibold text-gray-200 uppercase tracking-wider">
                            Vector Embedding (Hugging Face Cloud Inference)
                          </label>
                        </div>
                        <span className="text-[10px] font-semibold px-2 py-0.5 rounded-full bg-pink-950/80 text-pink-300 border border-pink-700/50">
                          Cloud GPU • High-Speed
                        </span>
                      </div>
                      <p className="text-xs text-gray-400 leading-relaxed">
                        Inferensi embedding berjalan di Hugging Face Cloud Inference dengan model <code className="text-pink-300 font-mono">google/embeddinggemma-300m</code>. Memproses teks dan mem-vektor Lorebook secara instan tanpa membebani memori lokal.
                      </p>

                      <div className="bg-[#24131d]/80 rounded-lg p-3 border border-[#3d1f2e] text-[11px] text-gray-300 space-y-1.5">
                        <div className="flex items-center justify-between">
                          <span className="text-gray-400">Model Embedding:</span>
                          <span className="font-mono text-pink-300 font-semibold">{settings.embeddingModel || settings.huggingfaceModel || "google/embeddinggemma-300m"}</span>
                        </div>
                        <p className="text-[10.5px] text-gray-400">
                          Konfigurasi HF Token, opsi model, dan tombol re-vektor seluruh Lorebook dapat diakses pada tab <strong>Memori &amp; Hybrid Search</strong>.
                        </p>
                      </div>
                    </div>
                  </>
                )}

                {/* Free Roleplay Context Grounding (Non-Google Search & Non-Google Maps) */}
                <div className="space-y-3 bg-[#1a0c14] border border-emerald-500/30 rounded-xl p-4">
                  <div className="flex items-center justify-between gap-2 border-b border-[#3d1f2e]/70 pb-2.5">
                    <div>
                      <div className="text-sm font-semibold text-gray-200 flex items-center gap-2">
                        <Globe size={15} className="text-emerald-400 shrink-0" />
                        <span>Grounding Konteks Roleplay (Non-Google)</span>
                      </div>
                      <p className="text-[11px] text-gray-400 mt-0.5 leading-relaxed">
                        Memperkaya realisme cerita dengan fakta web, cuaca lokal, peta, dan jarak rute nyata menggunakan layanan gratis tanpa Google Search/Maps grounding.
                      </p>
                    </div>
                  </div>

                  {/* Toggle 1: Free Web Search Grounding */}
                  <div className="flex items-center justify-between gap-4 pt-1">
                    <div className="min-w-0">
                      <div className="text-xs font-semibold text-gray-200 flex items-center gap-1.5">
                        <Globe size={13} className="text-emerald-400 shrink-0" />
                        <span>Free Web Search Grounding (Roleplay Context)</span>
                      </div>
                      <p className="text-[11px] text-gray-400 mt-0.5 leading-relaxed">
                        Menelusuri fakta tempat, pengetahuan umum, &amp; berita terkini via DuckDuckGo, Wikipedia (EN/ID), Wikivoyage, Wikidata, dan Bing News RSS.
                      </p>
                    </div>
                    <label className="relative inline-flex items-center cursor-pointer shrink-0">
                      <input
                        type="checkbox"
                        checked={settings.enableWebSearchGrounding !== false}
                        onChange={(e) => updateSettings({ enableWebSearchGrounding: e.target.checked })}
                        className="sr-only peer"
                      />
                      <div className="w-11 h-6 bg-[#38222d] peer-focus:outline-none rounded-full peer peer-checked:after:translate-x-full peer-checked:after:border-white after:content-[''] after:absolute after:top-[2px] after:left-[2px] after:bg-white after:rounded-full after:h-5 after:w-5 after:transition-all peer-checked:bg-emerald-600"></div>
                    </label>
                  </div>

                  {/* Toggle 2: Free Maps & Route Grounding */}
                  <div className="flex items-center justify-between gap-4 pt-3 border-t border-[#3d1f2e]/60">
                    <div className="min-w-0">
                      <div className="text-xs font-semibold text-gray-200 flex items-center gap-1.5">
                        <MapPin size={13} className="text-pink-400 shrink-0" />
                        <span>Free Maps &amp; Route Grounding (Spatial Context)</span>
                      </div>
                      <p className="text-[11px] text-gray-400 mt-0.5 leading-relaxed">
                        Mengambil alamat jalan nyata, area sekitar, jarak tempuh rute berkendara, &amp; cuaca lokal via OpenStreetMap Nominatim, Photon, OSRM, dan Open-Meteo.
                      </p>
                    </div>
                    <label className="relative inline-flex items-center cursor-pointer shrink-0">
                      <input
                        type="checkbox"
                        checked={settings.enableMapsGrounding !== false}
                        onChange={(e) => updateSettings({ enableMapsGrounding: e.target.checked })}
                        className="sr-only peer"
                      />
                      <div className="w-11 h-6 bg-[#38222d] peer-focus:outline-none rounded-full peer peer-checked:after:translate-x-full peer-checked:after:border-white after:content-[''] after:absolute after:top-[2px] after:left-[2px] after:bg-white after:rounded-full after:h-5 after:w-5 after:transition-all peer-checked:bg-pink-600"></div>
                    </label>
                  </div>
                </div>
              </div>
            )}

            {/* TAB 2: PARAMETERS & TOKENS */}
            {activeTab === "params" && (
              <div className="space-y-5 animate-in fade-in duration-150">
                <div className="border-b border-[#3d1f2e] pb-3 flex items-center justify-between flex-wrap gap-2">
                  <div>
                    <h3 className="text-sm font-bold text-gray-200">
                      {isOpenRouter ? "Parameter Generasi OpenRouter & Jendela Konteks" : "Parameter Generasi & Jendela Konteks"}
                    </h3>
                    <p className="text-xs text-gray-400">
                      {isOpenRouter 
                        ? "Diselaraskan secara khusus dengan arsitektur NVIDIA Nemotron 3 Ultra 550B MoE & OpenRouter Gateway."
                        : "Atur kreativitas balasan AI, kuota token obrolan, dan batas ringkasan Lorebook."}
                    </p>
                  </div>
                  {isOpenRouter && (
                    <button
                      type="button"
                      onClick={() => {
                        updateSettings((prev) => ({
                          ...prev,
                          temperature: 1.0,
                          topP: 0.95,
                          topK: 40,
                          maxOutputTokens: Math.max(prev.maxOutputTokens || 4096, 8192),
                          repetitionPenalty: 1.05,
                          frequencyPenalty: 0,
                          presencePenalty: 0,
                          minP: 0.05,
                          maxContextTokens: 262144
                        }));
                        onShowToast?.("Parameter disetel ulang ke konfigurasi resmi NVIDIA Nemotron 3 Ultra!", "success");
                      }}
                      className="px-2.5 py-1.5 bg-emerald-950/80 hover:bg-emerald-900 border border-emerald-500/40 text-emerald-200 rounded-lg text-[11px] font-bold transition-all shadow-sm flex items-center gap-1.5 cursor-pointer"
                    >
                      <Cpu size={13} className="text-emerald-400" />
                      <span>★ Reset ke Rekomendasi NVIDIA Nemotron</span>
                    </button>
                  )}
                </div>

                {!isOpenRouter && (/\bgemini-4(?:[.-]|$)/.test((settings.model || "").toLowerCase()) || (settings.model || "").toLowerCase().includes("gemini-helium")) && (
                  <div className="p-3 bg-pink-950/30 border border-pink-500/30 rounded-xl text-xs text-pink-200/90 leading-relaxed">
                    Model <strong>{(settings.model || "").toLowerCase().includes("gemini-helium") ? "Gemini Helium" : "seri Gemini 4"}</strong> ({settings.model}) mengelola parameter sampling (<em>Temperature, Top P, Top K</em>) secara otomatis di sisi model, sehingga kontrol tersebut dinonaktifkan dan tidak dikirimkan ke API. Batas output tunggal resmi ditingkatkan hingga <strong>65.536 token</strong> dengan jendela konteks terpadu <strong>1.048.576 token</strong>.
                  </div>
                )}

                {(() => {
                  const isGemini4Selected = !isOpenRouter && (/\bgemini-4(?:[.-]|$)/.test((settings.model || "").toLowerCase()) || (settings.model || "").toLowerCase().includes("gemini-helium"));
                  const maxOutputLimit = isGemini4Selected ? 65536 : isOpenRouter ? 32768 : 8192;
                  const autoSamplingLabel = (settings.model || "").toLowerCase().includes("gemini-helium") ? "Auto (Helium)" : "Auto (Gemini 4)";
                  return (
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                  {/* Temperature */}
                  <div className={cn(
                    "space-y-2 bg-[#1a0c14] border border-[#3d1f2e] rounded-xl p-4 transition-opacity",
                    isGemini4Selected && "opacity-50 pointer-events-none"
                  )}>
                    <div className="flex justify-between items-center">
                      <label className="text-xs font-semibold text-gray-300 uppercase">
                        Temperature {isOpenRouter && "(NVIDIA Rekomendasi: 1.0)"}
                      </label>
                      <span className={cn(
                        "text-xs font-mono font-bold px-2 py-0.5 rounded",
                        isOpenRouter ? "text-emerald-400 bg-emerald-950/60 border border-emerald-800/40" : "text-pink-400"
                      )}>
                        {isGemini4Selected ? autoSamplingLabel : settings.temperature}
                      </span>
                    </div>
                    <input 
                      type="range" min="0" max="2" step="0.05" 
                      disabled={isGemini4Selected}
                      value={settings.temperature}
                      onChange={e => {
                        const val = parseFloat(e.target.value);
                        updateSettings({ temperature: val });
                      }}
                      className={cn("w-full cursor-pointer", isOpenRouter ? "accent-emerald-500" : "accent-pink-500")}
                    />
                    <div className="flex items-center justify-between text-[10px] text-gray-400 pt-0.5">
                      <span>Presisi (0.0)</span>
                      {isOpenRouter ? (
                        <div className="flex gap-1.5">
                          <button
                            type="button"
                            onClick={() => {
                              updateSettings({ temperature: 1.0 });
                            }}
                            className="px-1.5 py-0.5 rounded bg-emerald-950 text-emerald-300 border border-emerald-700/50 hover:bg-emerald-900 cursor-pointer font-mono"
                          >
                            1.0 (NVIDIA)
                          </button>
                          <button
                            type="button"
                            onClick={() => {
                              updateSettings({ temperature: 1.2 });
                            }}
                            className="px-1.5 py-0.5 rounded bg-[#24131d] text-gray-300 border border-[#4d283c] hover:bg-[#321927] cursor-pointer font-mono"
                          >
                            1.2 (Kreatif)
                          </button>
                        </div>
                      ) : (
                        <span>Seimbang (0.9)</span>
                      )}
                      <span>Eksploratif (2.0)</span>
                    </div>
                  </div>

                  {/* Top P */}
                  <div className={cn(
                    "space-y-2 bg-[#1a0c14] border border-[#3d1f2e] rounded-xl p-4 transition-opacity",
                    isGemini4Selected && "opacity-50 pointer-events-none"
                  )}>
                    <div className="flex justify-between items-center">
                      <label className="text-xs font-semibold text-gray-300 uppercase">
                        Top P {isOpenRouter && "(NVIDIA Rekomendasi: 0.95)"}
                      </label>
                      <span className={cn(
                        "text-xs font-mono font-bold px-2 py-0.5 rounded",
                        isOpenRouter ? "text-emerald-400 bg-emerald-950/60 border border-emerald-800/40" : "text-pink-400"
                      )}>
                        {isGemini4Selected ? autoSamplingLabel : settings.topP}
                      </span>
                    </div>
                    <input 
                      type="range" min="0" max="1" step="0.01" 
                      disabled={isGemini4Selected}
                      value={settings.topP}
                      onChange={e => {
                        const val = parseFloat(e.target.value);
                        updateSettings({ topP: val });
                      }}
                      className={cn("w-full cursor-pointer", isOpenRouter ? "accent-emerald-500" : "accent-pink-500")}
                    />
                    <div className="flex items-center justify-between text-[10px] text-gray-400 pt-0.5">
                      <span>Fokus (0.1)</span>
                      {isOpenRouter ? (
                        <div className="flex gap-1.5">
                          <button
                            type="button"
                            onClick={() => {
                              updateSettings({ topP: 0.95 });
                            }}
                            className="px-1.5 py-0.5 rounded bg-emerald-950 text-emerald-300 border border-emerald-700/50 hover:bg-emerald-900 cursor-pointer font-mono"
                          >
                            0.95 (NVIDIA)
                          </button>
                          <button
                            type="button"
                            onClick={() => {
                              updateSettings({ topP: 0.90 });
                            }}
                            className="px-1.5 py-0.5 rounded bg-[#24131d] text-gray-300 border border-[#4d283c] hover:bg-[#321927] cursor-pointer font-mono"
                          >
                            0.90
                          </button>
                        </div>
                      ) : (
                        <span>Standar (0.95)</span>
                      )}
                      <span>Penuh (1.0)</span>
                    </div>
                  </div>

                  {/* Top K */}
                  <div className={cn(
                    "space-y-2 bg-[#1a0c14] border border-[#3d1f2e] rounded-xl p-4 transition-opacity",
                    isGemini4Selected && "opacity-50 pointer-events-none"
                  )}>
                    <div className="flex justify-between items-center">
                      <label className="text-xs font-semibold text-gray-300 uppercase">Top K</label>
                      <span className={cn(
                        "text-xs font-mono font-bold px-2 py-0.5 rounded",
                        isOpenRouter ? "text-emerald-400 bg-emerald-950/60 border border-emerald-800/40" : "text-pink-400"
                      )}>
                        {isGemini4Selected ? autoSamplingLabel : (settings.topK === 0 ? "Disabled" : settings.topK)}
                      </span>
                    </div>
                    <input 
                      type="range" min="0" max="100" step="1" 
                      disabled={isGemini4Selected}
                      value={settings.topK ?? 40}
                      onChange={e => {
                        const val = parseInt(e.target.value);
                        updateSettings({ topK: val });
                      }}
                      className={cn("w-full cursor-pointer", isOpenRouter ? "accent-emerald-500" : "accent-pink-500")}
                    />
                    <p className="text-[10px] text-gray-500">
                      Jumlah token kandidat teratas yang dievaluasi {isOpenRouter && "(0 = dinonaktifkan/otomatis oleh provider)."}
                    </p>
                  </div>

                  {/* Max Output Tokens */}
                  <div className="space-y-2 bg-[#1a0c14] border border-[#3d1f2e] rounded-xl p-4">
                    <div className="flex justify-between items-center">
                      <label className="text-xs font-semibold text-gray-300 uppercase">
                        Max Output Token Per Respon
                      </label>
                      <span className={cn(
                        "text-xs font-mono font-bold px-2 py-0.5 rounded",
                        isOpenRouter ? "text-emerald-400 bg-emerald-950/60 border border-emerald-800/40" : "text-pink-400"
                      )}>
                        {settings.maxOutputTokens?.toLocaleString()} token
                      </span>
                    </div>
                    <input 
                      type="range" 
                      min="512" 
                      max={maxOutputLimit} 
                      step={(isOpenRouter || isGemini4Selected) ? 512 : 256} 
                      value={Math.min(settings.maxOutputTokens || 4096, maxOutputLimit)}
                      onChange={e => {
                        const val = parseInt(e.target.value);
                        updateSettings({ maxOutputTokens: val });
                      }}
                      className={cn("w-full cursor-pointer", isOpenRouter ? "accent-emerald-500" : "accent-pink-500")}
                    />
                    <div className="flex items-center justify-between text-[10px] text-gray-400 pt-0.5">
                      <span>512</span>
                      {(isOpenRouter || isGemini4Selected) ? (
                        <div className="flex gap-1">
                          {(isGemini4Selected
                            ? [4096, 8192, 16384, 32768, 65536]
                            : [2048, 4096, 8192, 16384, 32768]
                          ).map(tok => (
                            <button
                              key={tok}
                              type="button"
                              onClick={() => {
                                updateSettings({ maxOutputTokens: tok });
                              }}
                              className={cn(
                                "px-1.5 py-0.5 rounded text-[9.5px] font-mono cursor-pointer border",
                                settings.maxOutputTokens === tok 
                                  ? (isOpenRouter ? "bg-emerald-950 text-emerald-300 border-emerald-600 font-bold" : "bg-pink-950 text-pink-300 border-pink-600 font-bold")
                                  : "bg-[#24131d] text-gray-400 border-[#4d283c] hover:bg-[#321927]"
                              )}
                            >
                              {tok >= 1000 ? `${tok / 1024}k` : tok}
                            </button>
                          ))}
                        </div>
                      ) : (
                        <span>Maks Gemini: 8,192</span>
                      )}
                      <span>{maxOutputLimit >= 65536 ? "64k" : maxOutputLimit >= 32768 ? "32k" : "8k"}</span>
                    </div>
                  </div>
                </div>
                  );
                })()}

                {/* Advanced OpenRouter Sampling Parameters (Repetition, Frequency, Presence Penalty, Min P) */}
                {isOpenRouter && (
                  <div className="space-y-3 bg-[#170e15] border border-purple-500/30 rounded-xl p-4 animate-in fade-in">
                    <div className="flex items-center justify-between border-b border-[#3d1f2e] pb-2">
                      <div className="flex items-center gap-2">
                        <SlidersHorizontal size={15} className="text-purple-400" />
                        <span className="text-xs font-bold text-purple-200 uppercase tracking-wider">
                          Sampling Tingkat Lanjut OpenRouter (Nemotron Optimized)
                        </span>
                      </div>
                      <span className="text-[10px] font-mono text-purple-300 bg-purple-950 px-2 py-0.5 rounded border border-purple-800/40">
                        OpenRouter Native
                      </span>
                    </div>

                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 pt-1">
                      {/* Repetition Penalty */}
                      <div className="space-y-1.5 bg-[#1f101c] p-3 rounded-lg border border-[#48203a]">
                        <div className="flex justify-between items-center text-xs">
                          <span className="font-semibold text-gray-300">Repetition Penalty</span>
                          <span className="font-mono text-purple-300 font-bold">{settings.repetitionPenalty ?? 1.0}</span>
                        </div>
                        <input 
                          type="range" min="1.0" max="2.0" step="0.01" 
                          value={settings.repetitionPenalty ?? 1.0}
                          onChange={e => {
                            const val = parseFloat(e.target.value);
                            updateSettings({ repetitionPenalty: val });
                          }}
                          className="w-full accent-purple-500 cursor-pointer"
                        />
                        <p className="text-[10px] text-gray-500">Mencegah AI mengulang kata atau frasa yang sama (rekomendasi: 1.05 - 1.15).</p>
                      </div>

                      {/* Min P */}
                      <div className="space-y-1.5 bg-[#1f101c] p-3 rounded-lg border border-[#48203a]">
                        <div className="flex justify-between items-center text-xs">
                          <span className="font-semibold text-gray-300">Min P (Probabilitas Minimum)</span>
                          <span className="font-mono text-purple-300 font-bold">{settings.minP ?? 0.0}</span>
                        </div>
                        <input 
                          type="range" min="0.0" max="0.5" step="0.01" 
                          value={settings.minP ?? 0.0}
                          onChange={e => {
                            const val = parseFloat(e.target.value);
                            updateSettings({ minP: val });
                          }}
                          className="w-full accent-purple-500 cursor-pointer"
                        />
                        <p className="text-[10px] text-gray-500">Memangkas token tidak masuk akal relatif terhadap token paling mungkin (rekomendasi: 0.05).</p>
                      </div>

                      {/* Frequency Penalty */}
                      <div className="space-y-1.5 bg-[#1f101c] p-3 rounded-lg border border-[#48203a]">
                        <div className="flex justify-between items-center text-xs">
                          <span className="font-semibold text-gray-300">Frequency Penalty</span>
                          <span className="font-mono text-purple-300 font-bold">{settings.frequencyPenalty ?? 0.0}</span>
                        </div>
                        <input 
                          type="range" min="-2.0" max="2.0" step="0.1" 
                          value={settings.frequencyPenalty ?? 0.0}
                          onChange={e => {
                            const val = parseFloat(e.target.value);
                            updateSettings({ frequencyPenalty: val });
                          }}
                          className="w-full accent-purple-500 cursor-pointer"
                        />
                        <p className="text-[10px] text-gray-500">Penalti bertahap seberapa sering sebuah token muncul dalam respons.</p>
                      </div>

                      {/* Presence Penalty */}
                      <div className="space-y-1.5 bg-[#1f101c] p-3 rounded-lg border border-[#48203a]">
                        <div className="flex justify-between items-center text-xs">
                          <span className="font-semibold text-gray-300">Presence Penalty</span>
                          <span className="font-mono text-purple-300 font-bold">{settings.presencePenalty ?? 0.0}</span>
                        </div>
                        <input 
                          type="range" min="-2.0" max="2.0" step="0.1" 
                          value={settings.presencePenalty ?? 0.0}
                          onChange={e => {
                            const val = parseFloat(e.target.value);
                            updateSettings({ presencePenalty: val });
                          }}
                          className="w-full accent-purple-500 cursor-pointer"
                        />
                        <p className="text-[10px] text-gray-500">Mendorong AI memperkenalkan topik baru dengan menghukum topik yang sudah ada.</p>
                      </div>
                    </div>
                  </div>
                )}

                {/* Lorebook Summarizer Token Budget */}
                <div className="space-y-2 bg-[#1a0c14] border border-[#3d1f2e] rounded-xl p-4">
                  <div className="flex justify-between items-center">
                    <div>
                      <label className="text-xs font-semibold text-gray-300 uppercase block">Batas Token Ringkasan AI (Lorebook)</label>
                      <span className="text-[11px] text-gray-500">Budget token AI untuk mengarsipkan detail alur cerita & aksi ke Lorebook</span>
                    </div>
                    <span className="text-sm font-mono font-bold text-pink-400">{settings.summaryMaxTokens ?? 4096} token</span>
                  </div>
                  <input 
                    type="range" min="1024" max="8192" step="256" 
                    value={settings.summaryMaxTokens ?? 4096}
                    onChange={e => {
                      const val = parseInt(e.target.value);
                      updateSettings({ summaryMaxTokens: val });
                    }}
                    className="w-full accent-pink-500 cursor-pointer"
                  />
                </div>

                {/* Auto Summarization & Vectorization Toggle */}
                <div className="space-y-2 bg-[#1a0c14] border border-[#3d1f2e] rounded-xl p-4">
                  <div className="flex justify-between items-center">
                    <div>
                      <label className="text-xs font-semibold text-gray-300 uppercase block">Auto Summarization &amp; Vectorization</label>
                      <span className="text-[11px] text-gray-500">Otomatis ringkas dan vektor setiap respon AI baru yang selesai digenerasi langsung ke Lorebook &amp; database memori</span>
                    </div>
                    <label className="relative inline-flex items-center cursor-pointer shrink-0 ml-3">
                      <input 
                        type="checkbox" 
                        checked={Boolean(settings.autoSummarize)}
                        onChange={e => {
                          updateSettings({ autoSummarize: e.target.checked });
                        }}
                        className="sr-only peer"
                      />
                      <div className="w-9 h-5 bg-[#38222d] peer-focus:outline-none rounded-full peer peer-checked:after:translate-x-full peer-checked:after:border-white after:content-[''] after:absolute after:top-[2px] after:left-[2px] after:bg-white after:border-gray-300 after:border after:rounded-full after:h-4 after:w-4 after:transition-all peer-checked:bg-pink-600"></div>
                    </label>
                  </div>
                  <p className="text-[10px] text-gray-400">
                    Ketika diaktifkan, setiap respon AI yang diringkas akan otomatis dibuatkan embedding vektornya sehingga langsung terindeks dalam pencarian Hybrid Search (BM25 + Vector).
                  </p>
                </div>

                {/* Max Context Window */}
                <div className="space-y-3 bg-[#1a0c14] border border-[#3d1f2e] rounded-xl p-4">
                  <div className="flex justify-between items-center">
                    <div>
                      <label className="text-xs font-semibold text-gray-300 uppercase block">
                        Batas Jendela Konteks Obrolan (Context Window)
                      </label>
                      <span className="text-[11px] text-gray-500">
                        {isNemotron 
                          ? "NVIDIA Nemotron 3 Ultra mendukung arsitektur native hingga 1,000,000 token (OpenRouter standar: 262k token)." 
                          : "Batas token untuk riwayat obrolan yang dikirim ke model"}
                      </span>
                    </div>
                    <div className="flex items-center gap-2">
                      {settings.maxContextTokens === 0 ? (
                        <span className="text-xs font-bold font-mono text-purple-400 bg-purple-950/60 px-2 py-0.5 rounded border border-purple-500/30">
                          Unlimited (Auto)
                        </span>
                      ) : (
                        <span className={cn(
                          "text-xs font-bold font-mono px-2 py-0.5 rounded border",
                          isOpenRouter ? "text-emerald-300 bg-emerald-950/60 border-emerald-800/40" : "text-pink-400 bg-pink-950/60 border-pink-800/40"
                        )}>
                          {settings.maxContextTokens?.toLocaleString()} tokens
                        </span>
                      )}
                    </div>
                  </div>
                  <div className="flex items-center gap-4">
                    <input 
                      type="range" 
                      min="1024" 
                      max="1000000" 
                      step="1024" 
                      value={settings.maxContextTokens === 0 ? 1000000 : settings.maxContextTokens}
                      onChange={e => {
                        const val = parseInt(e.target.value);
                        updateSettings({ maxContextTokens: val });
                      }}
                      className={cn("flex-1 cursor-pointer", isOpenRouter ? "accent-emerald-500" : "accent-pink-500")}
                      disabled={settings.maxContextTokens === 0}
                    />
                    <label className="flex items-center gap-2 text-xs font-semibold text-gray-300 cursor-pointer select-none shrink-0">
                      <input 
                        type="checkbox" 
                        checked={settings.maxContextTokens === 0}
                        onChange={(e) => {
                          updateSettings({ maxContextTokens: e.target.checked ? 0 : (isOpenRouter ? 262144 : 8192) });
                        }}
                        className="rounded bg-[#38222d] text-pink-500 focus:ring-pink-500"
                      />
                      Unlimited
                    </label>
                  </div>

                  {/* Context Window Presets */}
                  <div className="flex items-center gap-1.5 flex-wrap pt-1 text-[10.5px]">
                    <span className="text-gray-500">Pilihan Cepat:</span>
                    {[
                      { label: "32k", val: 32768 },
                      { label: "64k", val: 65536 },
                      { label: "128k", val: 131072 },
                      { label: "262k (OpenRouter)", val: 262144 },
                      { label: "1M (Nemotron Full)", val: 1000000 },
                      { label: "Unlimited", val: 0 }
                    ].map(p => (
                      <button
                        key={p.label}
                        type="button"
                        onClick={() => {
                          updateSettings({ maxContextTokens: p.val });
                        }}
                        className={cn(
                          "px-2 py-0.5 rounded font-mono border transition-all cursor-pointer",
                          settings.maxContextTokens === p.val
                            ? "bg-emerald-950 text-emerald-300 border-emerald-600 font-bold"
                            : "bg-[#24131d] text-gray-400 border-[#4d283c] hover:bg-[#321927]"
                        )}
                      >
                        {p.label}
                      </button>
                    ))}
                  </div>
                </div>

                {/* Recent Chat History Share */}
                <div className="space-y-3 bg-[#1a0c14] border border-[#3d1f2e] rounded-xl p-4">
                  <div className="flex justify-between items-center">
                    <div>
                      <label className="text-xs font-semibold text-gray-300 uppercase block">Porsi Riwayat Obrolan Terkini (Recent Chat Share)</label>
                      <span className="text-[11px] text-gray-500">Porsi dari sisa budget token untuk obrolan terkini (default 40%, sisanya dialokasikan ke Memori Lorebook)</span>
                    </div>
                    <span className="text-xs font-bold font-mono text-pink-400">
                      {settings.recentChatShare ?? 40}% Chat / {100 - (settings.recentChatShare ?? 40)}% Lorebook
                    </span>
                  </div>
                  <div className="flex items-center gap-4">
                    <input 
                      type="range" min="10" max="90" step="5" 
                      value={settings.recentChatShare ?? 40}
                      onChange={e => {
                        const val = parseInt(e.target.value);
                        updateSettings({ recentChatShare: val });
                      }}
                      className="flex-1 accent-pink-500 cursor-pointer"
                    />
                  </div>
                  <p className="text-[10px] text-gray-500">
                    Jika riwayat chat tidak menghabiskan porsinya, sisa token otomatis diberikan ke Lorebook. Jika memori habis, sisa token dikembalikan ke chat.
                  </p>
                </div>
              </div>
            )}

            {/* TAB: MEMORI & HYBRID SEARCH */}
            {activeTab === "memory" && (
              <div className="space-y-5 animate-in fade-in duration-150">
                <div className="border-b border-[#3d1f2e] pb-3 flex items-center justify-between">
                  <div>
                    <h3 className="text-sm font-bold text-gray-200">Engine Memori Cerdas (Hybrid Search: BM25 + Vector)</h3>
                    <p className="text-xs text-gray-400">Konfigurasi model embedding, instruksi kueri kustom, Reciprocal Rank Fusion (RRF), dan pembobotan memori.</p>
                  </div>
                  <button
                    type="button"
                    onClick={fetchDebugLog}
                    disabled={isLoadingDebug}
                    className="flex items-center gap-1.5 px-3 py-1.5 bg-pink-600/20 hover:bg-pink-600/30 border border-pink-500/40 text-pink-300 rounded-lg text-xs font-semibold transition-all cursor-pointer shadow-sm active:scale-95"
                  >
                    {isLoadingDebug ? <Loader2 size={13} className="animate-spin" /> : <Eye size={13} />}
                    <span>Debug Log Terakhir</span>
                  </button>
                </div>

                {/* 1. Embedding Model & Provider Selection */}
                <div className="space-y-4 bg-[#1a0c14] border border-[#3d1f2e] rounded-xl p-4">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2">
                      <Brain size={16} className="text-pink-400" />
                      <label className="text-xs font-semibold text-gray-200 uppercase tracking-wider">
                        1. Engine & Model Vektor Embedding (Cloud Inference)
                      </label>
                    </div>
                    <span className="text-[10px] font-semibold px-2 py-0.5 rounded-full bg-pink-950/80 text-pink-300 border border-pink-700/50 font-mono">
                      Cloud GPU • High-Speed Inference
                    </span>
                  </div>

                  {/* Provider Tabs / Segmented Buttons */}
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 bg-[#24131d] p-1.5 rounded-xl border border-[#4d283c]">
                    <button
                      type="button"
                      onClick={() => {
                        updateSettings((prev) => ({
                          ...prev,
                          embeddingProvider: "gemini",
                          embeddingModel: prev.geminiEmbeddingModel || "gemini-embedding-2",
                          embeddingQueryInstruction: "search result",
                          embeddingQueryTemplate: "task: search result | query: {query}"
                        }));
                      }}
                      className={cn(
                        "flex items-center justify-between p-2.5 rounded-lg border text-left transition-all cursor-pointer",
                        (settings.embeddingProvider || "gemini") === "gemini"
                          ? "bg-gradient-to-r from-pink-900/60 to-purple-900/60 border-pink-500 text-white shadow-sm"
                          : "bg-transparent border-transparent text-gray-400 hover:text-gray-200 hover:bg-white/5"
                      )}
                    >
                      <div className="flex items-center gap-2">
                        <Sparkles size={16} className={cn((settings.embeddingProvider || "gemini") === "gemini" ? "text-pink-300" : "text-gray-500")} />
                        <div>
                          <div className="text-xs font-bold leading-tight flex items-center gap-1.5">
                            <span>Google AI Studio</span>
                            <span className="text-[9.5px] px-1.5 py-0.2 bg-emerald-950 text-emerald-300 border border-emerald-700/60 rounded">Rekomendasi</span>
                          </div>
                          <div className="text-[10.5px] text-gray-400">gemini-embedding-2 (3072d)</div>
                        </div>
                      </div>
                      <span className="text-[10px] font-mono text-pink-300/80 hidden sm:inline">100 RPM • Max 29.5k Tok/Req</span>
                    </button>

                    <button
                      type="button"
                      onClick={() => {
                        updateSettings((prev) => ({
                          ...prev,
                          embeddingProvider: "huggingface",
                          embeddingModel: prev.huggingfaceModel || "google/embeddinggemma-300m",
                          embeddingQueryInstruction: "search result",
                          embeddingQueryTemplate: "task: search result | query: {query}"
                        }));
                      }}
                      className={cn(
                        "flex items-center justify-between p-2.5 rounded-lg border text-left transition-all cursor-pointer",
                        settings.embeddingProvider === "huggingface"
                          ? "bg-gradient-to-r from-pink-900/60 to-purple-900/60 border-pink-500 text-white shadow-sm"
                          : "bg-transparent border-transparent text-gray-400 hover:text-gray-200 hover:bg-white/5"
                      )}
                    >
                      <div className="flex items-center gap-2">
                        <Brain size={16} className={cn(settings.embeddingProvider === "huggingface" ? "text-pink-300" : "text-gray-500")} />
                        <div>
                          <div className="text-xs font-bold leading-tight">Hugging Face Cloud</div>
                          <div className="text-[10.5px] text-gray-400">embeddinggemma-300m (768d)</div>
                        </div>
                      </div>
                      <span className="text-[10px] font-mono text-gray-400 hidden sm:inline">HF Token Read</span>
                    </button>
                  </div>

                  {/* PROVIDER 1: Google AI Studio Content */}
                  {(settings.embeddingProvider || "gemini") === "gemini" && (
                    <div className="space-y-3 pt-1 animate-in fade-in">
                      <p className="text-xs text-gray-400 leading-relaxed">
                        Menggunakan model Google AI Studio <code className="text-pink-300 font-mono">gemini-embedding-2</code> (3072 dimensi). Kuota: <strong>100 RPM</strong> dan <strong>30k TPM</strong> dengan <strong className="text-pink-300">Hard Limit 29.5k token/request</strong>. Dilengkapi sistem <strong>Fisher-Yates random key shuffling pada setiap request</strong> untuk query dan re-vektor seluruh Lorebook.
                      </p>

                      {/* Gemini Key Shuffling Notice & Info */}
                      <div className="p-3 bg-[#24131d] border border-pink-500/30 rounded-xl space-y-1.5 text-xs">
                        <div className="flex items-center justify-between">
                          <span className="font-semibold text-pink-300 flex items-center gap-1.5">
                            <Zap size={13} className="text-pink-400" />
                            <span>Setup Rotasi Kunci API & True Native Batching</span>
                          </span>
                          <span className="text-[10.5px] font-mono px-2 py-0.5 rounded-md bg-pink-950 border border-pink-700/50 text-pink-300">
                            {(() => {
                              const keysCount = parseApiKeys(mergeApiKeyStrings(settings.apiKey, settings.geminiEmbeddingApiKey, settings.embeddingApiKey)).length;
                              return keysCount > 1 ? `${keysCount} Kunci API Terdeteksi` : (keysCount === 1 ? "1 Kunci API Terdeteksi" : "Menggunakan Env Server");
                            })()}
                          </span>
                        </div>
                        <p className="text-[11px] text-gray-300 leading-relaxed">
                          Sistem otomatis memproses kueri dan pemvektoran Lorebook via <strong>Dynamic Token-Budget Native Batching</strong> (hard limit <strong>29.5k token per request</strong> untuk mencegah limit warning 30k) serta membagi beban antar kunci secara <strong>Round-Robin merata</strong>. Dilengkapi <strong>Persistent Vector Caching</strong> (0 request untuk teks yang sama), proteksi batas aman RPM per kunci, dan cooldown otomatis 60 detik jika ada kunci yang terkena 429 tanpa menggagalkan proses.
                        </p>
                        <p className="text-[10.5px] text-gray-400 pt-0.5">
                          💡 Tip: Tambahkan beberapa Gemini API Key (dipisah koma atau baris baru) di tab <strong>Model & API</strong> untuk melipatgandakan kuota RPM & TPM secara optimal.
                        </p>
                      </div>

                      {/* Gemini Embedding Model Selection */}
                      <div className="space-y-2">
                        <label className="text-[11px] font-semibold text-gray-300 block">
                          Model Google AI Studio Embedding
                        </label>
                        <input
                          type="text"
                          value={settings.geminiEmbeddingModel || settings.embeddingModel || "gemini-embedding-2"}
                          onChange={(e) => {
                            const val = e.target.value.trim();
                            updateSettings({
                              geminiEmbeddingModel: val,
                              embeddingModel: val
                            });
                          }}
                          placeholder="gemini-embedding-2"
                          className="w-full bg-[#24131d] border border-[#4d283c] rounded-lg px-3 py-2 text-xs text-gray-200 focus:outline-none focus:border-pink-500 font-mono"
                        />

                        {/* Quick Presets for Gemini */}
                        <div className="flex flex-wrap items-center gap-1.5 pt-1">
                          <span className="text-[10px] text-gray-400">Pilihan Cepat:</span>
                          <button
                            type="button"
                            onClick={() => {
                              updateSettings({
                                geminiEmbeddingModel: "gemini-embedding-2",
                                embeddingModel: "gemini-embedding-2",
                                embeddingQueryInstruction: "search result",
                                embeddingQueryTemplate: "task: search result | query: {query}"
                              });
                            }}
                            className={cn(
                              "px-2.5 py-1 rounded-md text-[10.5px] font-mono border transition-all cursor-pointer",
                              (settings.geminiEmbeddingModel === "gemini-embedding-2" || settings.embeddingModel === "gemini-embedding-2" || !settings.geminiEmbeddingModel)
                                ? "bg-pink-900/60 border-pink-500 text-pink-200 shadow-sm font-semibold"
                                : "bg-[#24131d] border-[#4d283c] text-gray-400 hover:text-gray-200"
                            )}
                          >
                            ★ gemini-embedding-2 (Rekomendasi - 3072d • Hard Limit 29.5k Token • 100 RPM)
                          </button>

                          <button
                            type="button"
                            onClick={() => {
                              updateSettings({
                                geminiEmbeddingModel: "gemini-embedding-2-preview",
                                embeddingModel: "gemini-embedding-2-preview",
                                embeddingQueryInstruction: "search result",
                                embeddingQueryTemplate: "task: search result | query: {query}"
                              });
                            }}
                            className={cn(
                              "px-2.5 py-1 rounded-md text-[10.5px] font-mono border transition-all cursor-pointer",
                              (settings.geminiEmbeddingModel === "gemini-embedding-2-preview" || settings.embeddingModel === "gemini-embedding-2-preview")
                                ? "bg-pink-900/60 border-pink-500 text-pink-200 shadow-sm font-semibold"
                                : "bg-[#24131d] border-[#4d283c] text-gray-400 hover:text-gray-200"
                            )}
                          >
                            gemini-embedding-2-preview (3072d)
                          </button>
                        </div>
                      </div>
                    </div>
                  )}

                  {/* PROVIDER 2: Hugging Face Cloud Content */}
                  {settings.embeddingProvider === "huggingface" && (
                    <div className="space-y-3 pt-1 animate-in fade-in">
                      <p className="text-xs text-gray-400 leading-relaxed">
                        Menggunakan Hugging Face Cloud Inference API dengan model <code className="text-pink-300 font-mono">google/embeddinggemma-300m</code> (Google Gemma 2 Asymmetric Retrieval 768 dimensi). Cepat, hemat resource lokal, dan terintegrasi dengan BM25 Hybrid Memory Engine.
                      </p>

                      {/* Hugging Face Token (Read) */}
                      <div className="space-y-1.5">
                        <div className="flex items-center justify-between">
                          <label className="text-[11px] font-semibold text-gray-300 flex items-center gap-1.5">
                            <span>Hugging Face Access Token (HF Token)</span>
                            <span className="text-[10px] text-pink-400 font-mono">(Role: Read)</span>
                          </label>
                          <a
                            href="https://huggingface.co/settings/tokens"
                            target="_blank"
                            rel="noreferrer"
                            className="text-[10px] text-pink-400 hover:text-pink-300 underline inline-flex items-center gap-0.5"
                          >
                            <span>Buat Token di HF</span>
                            <ExternalLink size={10} />
                          </a>
                        </div>
                        <div className="relative">
                          <input
                            type={showHfToken ? "text" : "password"}
                            value={settings.huggingfaceApiKey || settings.embeddingApiKey || ""}
                            onChange={(e) => {
                              const val = e.target.value.trim();
                              updateSettings({
                                huggingfaceApiKey: val,
                                embeddingApiKey: val
                              });
                            }}
                            placeholder="hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
                            className="w-full bg-[#24131d] border border-[#4d283c] rounded-lg pl-3 pr-10 py-2 text-xs text-gray-200 focus:outline-none focus:border-pink-500 font-mono"
                          />
                          <button
                            type="button"
                            onClick={() => setShowHfToken(!showHfToken)}
                            className="absolute right-2.5 top-1/2 -translate-y-1/2 text-gray-400 hover:text-gray-200 p-1"
                            title={showHfToken ? "Sembunyikan Token" : "Tampilkan Token"}
                          >
                            {showHfToken ? <EyeOff size={14} /> : <Eye size={14} />}
                          </button>
                        </div>
                        <p className="text-[10.5px] text-gray-500">
                          Token gratis Hugging Face (tipe Read). Token ini memastikan kueri dan pemvektoran Lorebook berjalan lancar tanpa rate limit.
                        </p>
                      </div>

                      {/* HF Embedding Model Selection */}
                      <div className="space-y-2">
                        <label className="text-[11px] font-semibold text-gray-300 block">
                          Nama Model Embedding (Hugging Face Repository)
                        </label>
                        <input
                          type="text"
                          value={settings.embeddingModel || settings.huggingfaceModel || "google/embeddinggemma-300m"}
                          onChange={(e) => {
                            const val = e.target.value.trim();
                            updateSettings({
                              embeddingModel: val,
                              huggingfaceModel: val
                            });
                          }}
                          placeholder="google/embeddinggemma-300m"
                          className="w-full bg-[#24131d] border border-[#4d283c] rounded-lg px-3 py-2 text-xs text-gray-200 focus:outline-none focus:border-pink-500 font-mono"
                        />

                        {/* Quick Presets for HF */}
                        <div className="flex flex-wrap items-center gap-1.5 pt-1">
                          <span className="text-[10px] text-gray-400">Pilihan Cepat:</span>
                          <button
                            type="button"
                            onClick={() => {
                              updateSettings({
                                embeddingModel: "google/embeddinggemma-300m",
                                huggingfaceModel: "google/embeddinggemma-300m",
                                embeddingQueryInstruction: "search result",
                                embeddingQueryTemplate: "task: search result | query: {query}"
                              });
                            }}
                            className={cn(
                              "px-2.5 py-1 rounded-md text-[10.5px] font-mono border transition-all cursor-pointer",
                              (settings.embeddingModel === "google/embeddinggemma-300m" || (!settings.embeddingModel && !settings.huggingfaceModel))
                                ? "bg-pink-900/60 border-pink-500 text-pink-200 shadow-sm font-semibold"
                                : "bg-[#24131d] border-[#4d283c] text-gray-400 hover:text-gray-200"
                            )}
                          >
                            ★ google/embeddinggemma-300m (Rekomendasi - 768d)
                          </button>

                          <button
                            type="button"
                            onClick={() => {
                              updateSettings({
                                embeddingModel: "google/embeddinggemma-2",
                                huggingfaceModel: "google/embeddinggemma-2",
                                embeddingQueryInstruction: "search result",
                                embeddingQueryTemplate: "task: search result | query: {query}"
                              });
                            }}
                            className={cn(
                              "px-2.5 py-1 rounded-md text-[10.5px] font-mono border transition-all cursor-pointer",
                              (settings.embeddingModel === "google/embeddinggemma-2" || settings.huggingfaceModel === "google/embeddinggemma-2")
                                ? "bg-pink-900/60 border-pink-500 text-pink-200 shadow-sm font-semibold"
                                : "bg-[#24131d] border-[#4d283c] text-gray-400 hover:text-gray-200"
                            )}
                          >
                            google/embeddinggemma-2 (768d)
                          </button>

                          <button
                            type="button"
                            onClick={() => {
                              updateSettings({
                                embeddingModel: "BAAI/bge-m3",
                                huggingfaceModel: "BAAI/bge-m3",
                                embeddingQueryInstruction: "",
                                embeddingQueryTemplate: "{query}"
                              });
                            }}
                            className={cn(
                              "px-2.5 py-1 rounded-md text-[10.5px] font-mono border transition-all cursor-pointer",
                              (settings.embeddingModel === "BAAI/bge-m3" || settings.huggingfaceModel === "BAAI/bge-m3")
                                ? "bg-pink-900/60 border-pink-500 text-pink-200 shadow-sm font-semibold"
                                : "bg-[#24131d] border-[#4d283c] text-gray-400 hover:text-gray-200"
                            )}
                          >
                            BAAI/bge-m3 (1024d)
                          </button>
                        </div>
                      </div>

                      {/* Custom Endpoint URL */}
                      <div className="space-y-1.5">
                        <label className="text-[11px] font-semibold text-gray-300 block">
                          Endpoint URL Hugging Face (Default: Router Inference)
                        </label>
                        <input
                          type="text"
                          value={settings.embeddingEndpoint || "https://router.huggingface.co/hf-inference/models/{model}"}
                          onChange={(e) => updateSettings({ embeddingEndpoint: e.target.value.trim() })}
                          placeholder="https://router.huggingface.co/hf-inference/models/{model}"
                          className="w-full bg-[#24131d] border border-[#4d283c] rounded-lg px-3 py-2 text-xs text-gray-200 focus:outline-none focus:border-pink-500 font-mono"
                        />
                        <p className="text-[10.5px] text-gray-500">
                          Gunakan <code className="text-gray-400 font-mono">&#123;model&#125;</code> sebagai placeholder nama model di URL.
                        </p>
                      </div>
                    </div>
                  )}

                  {/* Status & Re-embedding Message Banner */}
                  {(reEmbeddingStatusMsg || isReEmbedding || reEmbeddingProgress) && (
                    <div className="p-3 bg-[#24131d] border border-pink-500/40 rounded-xl text-xs space-y-1.5 animate-in fade-in">
                      <div className="flex items-center justify-between gap-2">
                        <div className="flex items-center gap-2 text-pink-300 font-semibold text-[11px]">
                          {isReEmbedding ? <Loader2 size={13} className="animate-spin text-pink-400 shrink-0" /> : <CheckCircle2 size={13} className="text-emerald-400 shrink-0" />}
                          <span>{reEmbeddingStatusMsg || "Sedang memproses..."}</span>
                        </div>
                        {reEmbeddingProgress && (
                          <span className="text-[10.5px] font-mono text-gray-400">
                            {reEmbeddingProgress.completed} / {reEmbeddingProgress.total} entri
                          </span>
                        )}
                      </div>
                      {reEmbeddingProgress && reEmbeddingProgress.total > 0 && (
                        <div className="w-full bg-black/40 h-1.5 rounded-full overflow-hidden">
                          <div 
                            className="bg-pink-500 h-full transition-all duration-200"
                            style={{ width: `${Math.round((reEmbeddingProgress.completed / reEmbeddingProgress.total) * 100)}%` }}
                          />
                        </div>
                      )}
                    </div>
                  )}

                  {/* Manual Re-embed & Test Connection Buttons */}
                  <div className="border-t border-[#3d1f2e]/60 pt-3 flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        onClick={handleManualReEmbedWholeLorebook}
                        disabled={isReEmbedding}
                        className={cn(
                          "inline-flex items-center gap-1.5 px-3 py-1.5 bg-[#38222d] hover:bg-[#482c3a] text-gray-200 border border-[#4d283c] rounded-lg text-xs font-semibold transition-all cursor-pointer shadow-sm active:scale-95",
                          isReEmbedding && "opacity-50 cursor-not-allowed"
                        )}
                      >
                        <RefreshCw size={12} className={cn("text-pink-400", isReEmbedding && "animate-spin")} />
                        <span>Re-Vektor Ulang Seluruh Lorebook</span>
                      </button>

                      <button
                        type="button"
                        onClick={handleTestEmbedding}
                        disabled={isTestingEmbedding || isReEmbedding}
                        className={cn(
                          "inline-flex items-center gap-1.5 px-3 py-1.5 bg-pink-900/40 hover:bg-pink-900/60 text-pink-200 border border-pink-700/50 rounded-lg text-xs font-semibold transition-all cursor-pointer shadow-sm active:scale-95",
                          (isTestingEmbedding || isReEmbedding) && "opacity-50 cursor-not-allowed"
                        )}
                      >
                        {isTestingEmbedding ? (
                          <>
                            <Loader2 size={12} className="animate-spin text-pink-400" />
                            <span>Menguji Cloud Inference...</span>
                          </>
                        ) : (
                          <>
                            <Zap size={12} className="text-pink-400" />
                            <span>Tes Koneksi Cloud Inference</span>
                          </>
                        )}
                      </button>
                    </div>

                    {embeddingTestResult && (
                      <span className="text-[11px] font-mono text-gray-400">
                        Latensi: {embeddingTestResult.latencyMs} ms
                      </span>
                    )}
                  </div>

                  {/* Test Results Display */}
                  {embeddingTestResult && (
                    <div className={cn(
                      "p-3 rounded-xl border text-xs space-y-1.5 animate-in fade-in duration-150",
                      embeddingTestResult.success
                        ? "bg-emerald-950/40 border-emerald-500/40 text-emerald-200"
                        : "bg-rose-950/40 border-rose-500/40 text-rose-200"
                    )}>
                      <div className="flex items-center gap-1.5 font-bold">
                        {embeddingTestResult.success ? (
                          <>
                            <CheckCircle2 size={15} className="text-emerald-400" />
                            <span className="text-emerald-300">
                              {embeddingTestResult.isGeminiEmbedding
                                ? "Koneksi Google AI Studio Embedding Berhasil!"
                                : "Koneksi Hugging Face Cloud Inference Berhasil!"}
                            </span>
                          </>
                        ) : (
                          <>
                            <AlertCircle size={15} className="text-rose-400" />
                            <span className="text-rose-300">
                              {embeddingTestResult.provider || "Gagal Terhubung ke Cloud Embedding"}
                            </span>
                          </>
                        )}
                      </div>

                      {embeddingTestResult.success ? (
                        <div className="text-[11px] text-emerald-200/90 space-y-0.5">
                          <p>• Provider: <strong className="text-white">{embeddingTestResult.provider}</strong></p>
                          <p>• Model: <code className="text-emerald-300 font-mono">{embeddingTestResult.resolvedModel}</code></p>
                          <p>• Dimensi Vektor: <strong className="text-white">{embeddingTestResult.dimension}</strong> floats (Normalisasi L2 Unit Vector)</p>
                          <p>• Latensi Cloud: <span className="font-mono">{embeddingTestResult.latencyMs} ms</span></p>
                          {embeddingTestResult.totalKeys !== undefined && (
                            <p>• Setup API Key Shuffling: <span className="font-mono text-emerald-300">{embeddingTestResult.totalKeys} Kunci Aktif Teracak Acak</span></p>
                          )}
                          {embeddingTestResult.targetUrl && (
                            <p className="text-[10.5px] text-gray-400 truncate">
                              • Endpoint: <code className="text-gray-300 font-mono">{embeddingTestResult.targetUrl}</code>
                            </p>
                          )}
                          {embeddingTestResult.bestPracticesApplied && (
                            <p className="text-[10.5px] text-emerald-300 font-mono">
                              • Konfigurasi: {embeddingTestResult.bestPracticesApplied}
                            </p>
                          )}
                          <p className="pt-1 text-[10.5px] text-emerald-300/80">
                            ✓ Siap digunakan untuk pemvektoran seluruh Lorebook dan Hybrid Search (BM25 + Vector).
                          </p>
                        </div>
                      ) : (
                        <div className="text-[11px] text-rose-200/90 space-y-1">
                          <p>• Pesan Error: <code className="bg-black/40 px-1 py-0.5 rounded text-rose-300">{embeddingTestResult.error}</code></p>
                          {embeddingTestResult.suggestion && (
                            <p className="text-amber-300 font-medium pt-1">
                              💡 Solusi: {embeddingTestResult.suggestion}
                            </p>
                          )}
                        </div>
                      )}
                    </div>
                  )}
                </div>

                {/* Local Cache & Quota Efficiency Card */}
                <div className="bg-[#170a13] border border-[#3d1f2e] rounded-xl p-4 space-y-3">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2">
                      <Database size={16} className="text-pink-400" />
                      <label className="text-xs font-semibold text-gray-200 uppercase tracking-wider">
                        Penyimpanan Cache Vektor Lokal & Efisiensi RPD
                      </label>
                    </div>
                    <span className="text-[10px] font-semibold px-2 py-0.5 rounded-full bg-emerald-950/80 text-emerald-300 border border-emerald-700/50 flex items-center gap-1">
                      <CheckCircle2 size={10} /> 100% Cache Hit Protection
                    </span>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
                    <div className="bg-[#24131d] border border-[#4d283c]/60 rounded-lg p-2.5 space-y-1">
                      <div className="text-[11px] text-gray-400 font-medium">Cache Vektor Dokumen (IndexedDB + Disk)</div>
                      <div className="text-base font-mono font-bold text-pink-400">
                        {globalVectorCache.size} <span className="text-xs font-normal text-gray-400">vektor tersimpan permanen</span>
                      </div>
                      <p className="text-[10px] text-gray-500">
                        Vektor dokumen lorebook tersimpan di IndexedDB browser dan disk server. Tidak akan di-vektor ulang saat chat.
                      </p>
                    </div>

                    <div className="bg-[#24131d] border border-[#4d283c]/60 rounded-lg p-2.5 space-y-1">
                      <div className="text-[11px] text-gray-400 font-medium">Cache Kueri Pencarian (LRU Persistent)</div>
                      <div className="text-base font-mono font-bold text-emerald-400">
                        {queryVectorCache.size} <span className="text-xs font-normal text-gray-400">kueri di-cache</span>
                      </div>
                      <p className="text-[10px] text-gray-500">
                        Kueri pesan yang berulang memakai vektor dari cache (0 API call & 0 RPM/TPM terpakai).
                      </p>
                    </div>
                  </div>

                  <div className="bg-[#1f0d19]/80 border border-[#3d1f2e] rounded-lg p-2.5 text-[11px] text-gray-300 space-y-1">
                    <div className="font-semibold text-pink-300 flex items-center gap-1.5">
                      <Shield size={12} className="text-pink-400" />
                      Perlindungan Kuota & Efisiensi Google AI Studio (gemini-embedding-2):
                    </div>
                    <ul className="list-disc list-inside space-y-0.5 text-gray-400 text-[10.5px]">
                      <li><strong className="text-gray-200">Native Batching:</strong> Hingga 16 entri atau 29.5k token dipadatkan ke dalam 1 request API tunggal (menghemat 94% kuota RPD).</li>
                      <li><strong className="text-gray-200">Anti-Spam Cooldown:</strong> Background embedding saat chat diberi jeda 3 menit per sesi sehingga pengetikan chat berturut-turut tidak akan membombardir kuota harian (RPD).</li>
                      <li><strong className="text-gray-200">Incremental Summary Isolation:</strong> Ringkasan dialog baru hanya mem-vektor 1 entri baru, tanpa pernah mem-vektor ulang seluruh lorebook lama.</li>
                    </ul>
                  </div>

                  {cacheStatusMsg && (
                    <div className="p-2 rounded-lg bg-[#24131d] border border-pink-500/30 text-xs text-pink-200 font-mono">
                      {cacheStatusMsg}
                    </div>
                  )}

                  <div className="flex flex-wrap items-center gap-2 pt-1">
                    <button
                      type="button"
                      onClick={handleRefreshCacheStats}
                      className="inline-flex items-center gap-1.5 px-2.5 py-1.5 bg-[#2d1825] hover:bg-[#3d2032] text-gray-200 border border-[#4d283c] rounded-lg text-xs font-medium transition-all cursor-pointer"
                    >
                      <RefreshCw size={11} className="text-pink-400" />
                      <span>Cek Status & Sinkronkan Cache</span>
                    </button>

                    <button
                      type="button"
                      onClick={handleClearVectorCache}
                      disabled={isClearingCache}
                      className="inline-flex items-center gap-1.5 px-2.5 py-1.5 bg-rose-950/40 hover:bg-rose-900/60 text-rose-300 border border-rose-800/40 rounded-lg text-xs font-medium transition-all cursor-pointer"
                    >
                      <Trash2 size={11} className="text-rose-400" />
                      <span>{isClearingCache ? "Membersihkan..." : "Bersihkan Cache Vektor"}</span>
                    </button>
                  </div>
                </div>

                {/* 2. Query Instruction & Template */}
                <div className="space-y-4 bg-[#1a0c14] border border-[#3d1f2e] rounded-xl p-4">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2">
                      <MessageSquare size={16} className="text-pink-400" />
                      <label className="text-xs font-semibold text-gray-200 uppercase tracking-wider">
                        2. Instruksi & Template Kueri (Query Side Only)
                      </label>
                    </div>
                    <span className="text-[10px] font-semibold px-2 py-0.5 rounded-full bg-emerald-950/80 text-emerald-300 border border-emerald-700/50">
                      Query Only • No Doc Prefix
                    </span>
                  </div>

                  <div className="space-y-2">
                    <label className="block text-[11px] font-semibold text-gray-300">
                      Instruksi Kueri (Query Instruction)
                    </label>
                    <textarea
                      rows={2}
                      value={settings.embeddingQueryInstruction ?? "search result"}
                      onChange={(e) => updateSettings({ embeddingQueryInstruction: e.target.value })}
                      placeholder="search result"
                      className="w-full bg-[#24131d] border border-[#4d283c] rounded-lg p-2.5 text-xs text-gray-200 focus:outline-none focus:border-pink-500 font-sans"
                    />
                  </div>

                  <div className="space-y-1.5">
                    <label className="block text-[11px] font-semibold text-gray-300">
                      Format Template Instruksi (Query Template)
                    </label>
                    <input
                      type="text"
                      value={settings.embeddingQueryTemplate || "task: search result | query: {query}"}
                      onChange={(e) => updateSettings({ embeddingQueryTemplate: e.target.value })}
                      placeholder="task: search result | query: {query}"
                      className="w-full bg-[#24131d] border border-[#4d283c] rounded-lg px-3 py-2 text-xs text-gray-200 focus:outline-none focus:border-pink-500 font-mono"
                    />
                  </div>

                  <div className="bg-[#24131d]/70 rounded-lg p-3 border border-[#3d1f2e] text-[11px] text-gray-400 space-y-1">
                    <div>📌 <strong className="text-gray-200">Aturan Eksekusi Embedding:</strong></div>
                    <ul className="list-disc list-inside space-y-0.5 text-gray-400 text-[10px]">
                      <li>Instruksi di atas <strong>hanya</strong> ditambahkan pada sisi kueri pencarian via template (tanpa spasi/newline ekstra).</li>
                      <li>Dokumen/potongan Lorebook di-embed sebagai teks murni tanpa instruksi dan tanpa awalan.</li>
                      <li>BM25 selalu berjalan pada kueri mentah pengguna tanpa instruksi.</li>
                      <li>Mengubah instruksi ini <strong>tidak akan</strong> memicu re-embedding dokumen lorebook.</li>
                    </ul>
                  </div>
                </div>

                {/* 3. Hybrid Search & Fusion Tuning (RRF & Weights) */}
                <div className="space-y-4 bg-[#1a0c14] border border-[#3d1f2e] rounded-xl p-4">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2">
                      <SlidersHorizontal size={16} className="text-pink-400" />
                      <label className="text-xs font-semibold text-gray-200 uppercase tracking-wider">
                        3. Pembobotan & Reciprocal Rank Fusion (RRF)
                      </label>
                    </div>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                    {/* BM25 Weight */}
                    <div className="space-y-1.5 bg-[#24131d] p-3 rounded-lg border border-[#4d283c]/60">
                      <div className="flex justify-between items-center text-xs">
                        <span className="font-semibold text-gray-300">Bobot BM25 (Kata Kunci & Frase)</span>
                        <span className="font-mono text-pink-400 font-bold">{settings.memoryBm25Weight ?? 1.0}</span>
                      </div>
                      <input
                        type="range" min="0.1" max="3.0" step="0.1"
                        value={settings.memoryBm25Weight ?? 1.0}
                        onChange={(e) => updateSettings({ memoryBm25Weight: parseFloat(e.target.value) })}
                        className="w-full accent-pink-500 cursor-pointer"
                      />
                      <p className="text-[10px] text-gray-500">Bobot kecocokan kata kunci, nama karakter, entitas, dan linimasa waktu.</p>
                    </div>

                    {/* Vector Weight */}
                    <div className="space-y-1.5 bg-[#24131d] p-3 rounded-lg border border-[#4d283c]/60">
                      <div className="flex justify-between items-center text-xs">
                        <span className="font-semibold text-gray-300">Bobot Vektor (Kemiripan Semantik)</span>
                        <span className="font-mono text-pink-400 font-bold">{settings.memoryVectorWeight ?? 1.0}</span>
                      </div>
                      <input
                        type="range" min="0.1" max="3.0" step="0.1"
                        value={settings.memoryVectorWeight ?? 1.0}
                        onChange={(e) => updateSettings({ memoryVectorWeight: parseFloat(e.target.value) })}
                        className="w-full accent-pink-500 cursor-pointer"
                      />
                      <p className="text-[10px] text-gray-500">Bobot kemiripan vektor semantik dari model embedding cloud.</p>
                    </div>

                    {/* RRF Constant (k) */}
                    <div className="space-y-1.5 bg-[#24131d] p-3 rounded-lg border border-[#4d283c]/60">
                      <div className="flex justify-between items-center text-xs">
                        <span className="font-semibold text-gray-300">Konstanta RRF (k)</span>
                        <span className="font-mono text-pink-400 font-bold">{settings.memoryRrfK ?? 60}</span>
                      </div>
                      <input
                        type="range" min="10" max="100" step="5"
                        value={settings.memoryRrfK ?? 60}
                        onChange={(e) => updateSettings({ memoryRrfK: parseInt(e.target.value) })}
                        className="w-full accent-pink-500 cursor-pointer"
                      />
                      <p className="text-[10px] text-gray-500">Standar Reciprocal Rank Fusion: 60 (RRF = weight / (k + rank)).</p>
                    </div>

                    {/* Candidate Top N & Return Top M */}
                    <div className="space-y-1.5 bg-[#24131d] p-3 rounded-lg border border-[#4d283c]/60">
                      <div className="flex justify-between items-center text-xs">
                        <span className="font-semibold text-gray-300">Top Kandidat & Hasil Akhir</span>
                        <span className="font-mono text-pink-400 font-bold">Top {settings.memoryCandidateTopN ?? 30} ➔ Top {settings.memoryReturnTopM ?? 5}</span>
                      </div>
                      <div className="grid grid-cols-2 gap-2 pt-1">
                        <div>
                          <label className="text-[10px] text-gray-400 block">Kandidat Tiap Search (N)</label>
                          <select
                            value={settings.memoryCandidateTopN ?? 30}
                            onChange={(e) => updateSettings({ memoryCandidateTopN: parseInt(e.target.value) })}
                            className="w-full bg-[#1a0c14] border border-[#4d283c] rounded px-2 py-1 text-xs text-gray-200"
                          >
                            <option value={10}>Top 10</option>
                            <option value={20}>Top 20</option>
                            <option value={30}>Top 30 (Standar)</option>
                            <option value={50}>Top 50</option>
                          </select>
                        </div>
                        <div>
                          <label className="text-[10px] text-gray-400 block">Return ke Prompt (M)</label>
                          <select
                            value={settings.memoryReturnTopM ?? 5}
                            onChange={(e) => updateSettings({ memoryReturnTopM: parseInt(e.target.value) })}
                            className="w-full bg-[#1a0c14] border border-[#4d283c] rounded px-2 py-1 text-xs text-gray-200"
                          >
                            <option value={3}>Top 3</option>
                            <option value={5}>Top 5 (Standar)</option>
                            <option value={8}>Top 8</option>
                            <option value={10}>Top 10</option>
                            <option value={15}>Top 15</option>
                          </select>
                        </div>
                      </div>
                    </div>
                  </div>
                </div>

                {/* Roleplay Memory Engine (Alpha) (Optional Layer + BM25F/RRF Fallback) */}
                <div className="space-y-4 bg-[#1a0c14] border border-[#3d1f2e] rounded-xl p-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <Shield size={16} className="text-pink-400" />
                      <div>
                        <div className="text-xs font-semibold text-gray-200 uppercase tracking-wider">
                          Roleplay Memory Engine (Alpha)
                        </div>
                        <p className="text-[11px] text-gray-400">
                          Knowledge isolation, episodic identity, geographic locks, voice rules, and optional Android ONNX ColBERT.
                        </p>
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={refreshMemoryV4Status}
                      disabled={isLoadingV4}
                      className="flex items-center gap-1.5 px-2.5 py-1 bg-[#24131d] hover:bg-[#2f1826] border border-[#4d283c] text-gray-200 rounded-lg text-[11px] font-medium cursor-pointer"
                    >
                      {isLoadingV4 ? <Loader2 size={12} className="animate-spin" /> : <RefreshCw size={12} />}
                      <span>Refresh Status</span>
                    </button>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                    <label className="flex items-center justify-between gap-2 bg-[#24131d] border border-[#4d283c] rounded-lg px-3 py-2 cursor-pointer">
                      <span className="text-xs text-gray-200">Enable memory layer</span>
                      <input
                        type="checkbox"
                        checked={settings.enableMemoryV4 !== false}
                        onChange={(e) => updateSettings({ enableMemoryV4: e.target.checked })}
                        className="accent-pink-500"
                      />
                    </label>
                    <label className="flex items-center justify-between gap-2 bg-[#24131d] border border-[#4d283c] rounded-lg px-3 py-2 cursor-pointer">
                      <span className="text-xs text-gray-200">Strict Knowledge POV</span>
                      <input
                        type="checkbox"
                        checked={Boolean(settings.memoryV4StrictKnowledge)}
                        onChange={(e) => updateSettings({ memoryV4StrictKnowledge: e.target.checked })}
                        className="accent-pink-500"
                      />
                    </label>
                    <label className="flex items-center justify-between gap-2 bg-[#24131d] border border-[#4d283c] rounded-lg px-3 py-2 cursor-pointer">
                      <span className="text-xs text-gray-200">Causal Recall</span>
                      <input
                        type="checkbox"
                        checked={Boolean(settings.memoryV4IncludeCausalRecall)}
                        onChange={(e) => updateSettings({ memoryV4IncludeCausalRecall: e.target.checked })}
                        className="accent-pink-500"
                      />
                    </label>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    <div className="space-y-1">
                      <label className="text-[11px] text-gray-300 font-medium">
                        Perspective Character IDs (comma-separated)
                      </label>
                      <input
                        type="text"
                        value={settings.memoryV4PerspectiveIds || ""}
                        onChange={(e) => updateSettings({ memoryV4PerspectiveIds: e.target.value })}
                        placeholder="e.g. character:satria-dirgantara"
                        className="w-full bg-[#24131d] border border-[#4d283c] rounded-lg px-3 py-1.5 text-xs text-gray-200 placeholder:text-gray-500"
                      />
                    </div>
                    <div className="space-y-1">
                      <label className="text-[11px] text-gray-300 font-medium">
                        Active Speaker Voice IDs (comma-separated)
                      </label>
                      <input
                        type="text"
                        value={settings.memoryV4ActiveSpeakerIds || ""}
                        onChange={(e) => updateSettings({ memoryV4ActiveSpeakerIds: e.target.value })}
                        placeholder="e.g. character:satria-dirgantara, character:pak-ujang"
                        className="w-full bg-[#24131d] border border-[#4d283c] rounded-lg px-3 py-1.5 text-xs text-gray-200 placeholder:text-gray-500"
                      />
                    </div>
                  </div>

                  <div className="flex flex-wrap gap-2">
                    <button
                      type="button"
                      onClick={syncMemoryV4ReadOnly}
                      disabled={isLoadingV4}
                      className="flex items-center gap-1.5 px-3 py-1.5 bg-pink-600/20 hover:bg-pink-600/30 border border-pink-500/40 text-pink-200 rounded-lg text-xs font-medium cursor-pointer"
                    >
                      <Database size={13} />
                      <span>Sync Lorebook (Read-Only)</span>
                    </button>
                    <button
                      type="button"
                      onClick={previewMemoryV4Structure}
                      disabled={isLoadingV4}
                      className="flex items-center gap-1.5 px-3 py-1.5 bg-[#24131d] hover:bg-[#2f1826] border border-[#4d283c] text-gray-200 rounded-lg text-xs font-medium cursor-pointer"
                    >
                      <Database size={13} />
                      <span>Analyze Lorebook Structure</span>
                    </button>
                    <button
                      type="button"
                      onClick={backupMemoryV4}
                      disabled={isLoadingV4}
                      className="flex items-center gap-1.5 px-3 py-1.5 bg-[#24131d] hover:bg-[#2f1826] border border-[#4d283c] text-gray-200 rounded-lg text-xs font-medium cursor-pointer"
                    >
                      <HardDrive size={13} />
                      <span>Backup Snapshot</span>
                    </button>
                    <button
                      type="button"
                      onClick={rollbackMemoryV4}
                      disabled={isLoadingV4 || !memoryV4Status?.backups?.length}
                      className="flex items-center gap-1.5 px-3 py-1.5 bg-[#24131d] hover:bg-[#2f1826] border border-[#4d283c] text-gray-200 rounded-lg text-xs font-medium disabled:opacity-40 cursor-pointer"
                    >
                      <RefreshCw size={13} />
                      <span>Rollback Latest</span>
                    </button>
                  </div>

                  {lorebookStructurePreview?.summary && (
                    <div className="space-y-3 bg-[#24131d] border border-[#4d283c] rounded-lg p-3">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <strong className="text-xs text-gray-100">Structured Lorebook Preview</strong>
                        <span className="text-[10px] text-gray-400">Read-only analysis · source unchanged</span>
                      </div>
                      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-[11px]">
                        <div className="rounded-md bg-black/20 p-2"><div className="text-gray-400">Entries</div><strong className="text-white text-base">{lorebookStructurePreview.summary.entries}</strong></div>
                        <div className="rounded-md bg-black/20 p-2"><div className="text-gray-400">Dates</div><strong className="text-white text-base">{lorebookStructurePreview.summary.withDate}</strong></div>
                        <div className="rounded-md bg-black/20 p-2"><div className="text-gray-400">Locations</div><strong className="text-white text-base">{lorebookStructurePreview.summary.withLocation}</strong></div>
                        <div className="rounded-md bg-black/20 p-2"><div className="text-gray-400">Participants</div><strong className="text-white text-base">{lorebookStructurePreview.summary.withParticipants}</strong></div>
                      </div>
                      <div className="flex flex-wrap gap-1.5">
                        {Object.entries(lorebookStructurePreview.summary.categoryCounts || {}).map(([category, count]) => (
                          <span key={category} className="text-[10px] rounded-full px-2 py-1 bg-pink-950/50 border border-pink-800/40 text-pink-200">{category}: {String(count)}</span>
                        ))}
                      </div>
                      <div className="space-y-1.5 max-h-64 overflow-y-auto">
                        {(lorebookStructurePreview.samples || []).slice(0, 12).map((entry: any, index: number) => (
                          <div key={`${entry.title}-${index}`} className="rounded-md border border-[#4d283c]/70 bg-black/15 p-2 text-[10px]">
                            <div className="flex flex-wrap gap-2 items-center">
                              <strong className="text-gray-100">{entry.title}</strong>
                              <span className="text-pink-300">{entry.category}</span>
                              {entry.date && <span className="text-gray-400">{entry.date} {entry.time || ""}</span>}
                            </div>
                            {entry.location && <div className="text-gray-300 mt-1">Place: {entry.location}</div>}
                            {entry.participants?.length > 0 && <div className="text-gray-400 mt-1">People: {entry.participants.join(", ")}</div>}
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  <div className="space-y-2 bg-[#24131d] border border-[#4d283c] rounded-lg p-3">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <strong className="text-xs text-gray-100">Lorebook Entry Browser</strong>
                      <span className="text-[10px] text-gray-400">{lorebookEntriesTotal} structured entries</span>
                    </div>
                    <div className="grid grid-cols-1 sm:grid-cols-[1fr_160px_auto] gap-2">
                      <input
                        value={lorebookEntriesQuery}
                        onChange={e => setLorebookEntriesQuery(e.target.value)}
                        placeholder="Search title, character, date, place, or detail..."
                        className="w-full bg-black/20 border border-[#4d283c] rounded-lg px-3 py-2 text-xs text-gray-200 placeholder:text-gray-500"
                      />
                      <select
                        value={lorebookEntriesCategory}
                        onChange={e => setLorebookEntriesCategory(e.target.value)}
                        className="bg-black/20 border border-[#4d283c] rounded-lg px-2 py-2 text-xs text-gray-200"
                      >
                        <option value="">All categories</option>
                        <option value="event">Events</option>
                        <option value="character">Characters</option>
                        <option value="relationship">Relationships</option>
                        <option value="location">Locations</option>
                        <option value="organization">Organizations</option>
                        <option value="world-rule">World rules</option>
                        <option value="object">Objects</option>
                        <option value="general">General</option>
                      </select>
                      <button
                        type="button"
                        onClick={loadStructuredLoreEntries}
                        disabled={isLoadingV4}
                        className="px-3 py-2 rounded-lg border border-pink-500/40 bg-pink-600/20 text-pink-200 text-xs disabled:opacity-40"
                      >
                        Search entries
                      </button>
                    </div>
                    {lorebookEntries.length > 0 ? (
                      <div className="space-y-1.5 max-h-72 overflow-y-auto">
                        {lorebookEntries.map((entry: any) => (
                          <details key={entry.id} className="rounded-md border border-[#4d283c]/70 bg-black/15 p-2">
                            <summary className="cursor-pointer text-[11px] text-gray-100">
                              <span className="font-semibold">{entry.title}</span>
                              <span className="ml-2 text-pink-300">{entry.category}</span>
                              {entry.date && <span className="ml-2 text-gray-400">{entry.date}</span>}
                            </summary>
                            <div className="mt-2 space-y-2 text-[10px] text-gray-300">
                              {entry.location && <div>Place: {entry.location}</div>}
                              {entry.participants?.length > 0 && <div>Participants: {entry.participants.join(", ")}</div>}
                              {entry.fields?.slice(0, 8).map((field: any, index: number) => <div key={index}><span className="text-gray-500">{field.key}:</span> {field.value}</div>)}
                              {entry.reviewedAt && <div className="text-emerald-300/80">Metadata reviewed {new Date(entry.reviewedAt).toLocaleString()} by {entry.reviewedBy || "user"}</div>}
                              {editingLorebookEntryId === entry.id && lorebookMetadataDraft ? (
                                <div className="space-y-2 rounded-lg border border-pink-500/30 bg-black/20 p-3">
                                  <label className="block">Title<input value={lorebookMetadataDraft.title} onChange={e => setLorebookMetadataDraft((prev: any) => ({ ...prev, title: e.target.value }))} className="mt-1 w-full bg-black/30 border border-[#4d283c] rounded px-2 py-1.5 text-xs" /></label>
                                  <label className="block">Category<select value={lorebookMetadataDraft.category} onChange={e => setLorebookMetadataDraft((prev: any) => ({ ...prev, category: e.target.value }))} className="mt-1 w-full bg-black/30 border border-[#4d283c] rounded px-2 py-1.5 text-xs"><option value="event">Event</option><option value="character">Character</option><option value="relationship">Relationship</option><option value="location">Location</option><option value="organization">Organization</option><option value="world-rule">World rule</option><option value="object">Object</option><option value="general">General</option></select></label>
                                  <div className="grid grid-cols-2 gap-2">
                                    <label>Date (YYYY-MM-DD)<input value={lorebookMetadataDraft.isoDate} onChange={e => setLorebookMetadataDraft((prev: any) => ({ ...prev, isoDate: e.target.value }))} placeholder="2026-05-05" className="mt-1 w-full bg-black/30 border border-[#4d283c] rounded px-2 py-1.5 text-xs" /></label>
                                    <label>Time<input value={lorebookMetadataDraft.timeLabel} onChange={e => setLorebookMetadataDraft((prev: any) => ({ ...prev, timeLabel: e.target.value }))} placeholder="14:30" className="mt-1 w-full bg-black/30 border border-[#4d283c] rounded px-2 py-1.5 text-xs" /></label>
                                  </div>
                                  <label className="block">Location<input value={lorebookMetadataDraft.location} onChange={e => setLorebookMetadataDraft((prev: any) => ({ ...prev, location: e.target.value }))} className="mt-1 w-full bg-black/30 border border-[#4d283c] rounded px-2 py-1.5 text-xs" /></label>
                                  <label className="block">Participants (comma separated)<input value={lorebookMetadataDraft.participants} onChange={e => setLorebookMetadataDraft((prev: any) => ({ ...prev, participants: e.target.value }))} className="mt-1 w-full bg-black/30 border border-[#4d283c] rounded px-2 py-1.5 text-xs" /></label>
                                  <label className="block">Additional fields (one <code>key: value</code> per line)<textarea value={lorebookMetadataDraft.fields} onChange={e => setLorebookMetadataDraft((prev: any) => ({ ...prev, fields: e.target.value }))} rows={3} className="mt-1 w-full bg-black/30 border border-[#4d283c] rounded px-2 py-1.5 text-xs" /></label>
                                  <label className="block">Search tags (comma separated)<input value={lorebookMetadataDraft.searchTags} onChange={e => setLorebookMetadataDraft((prev: any) => ({ ...prev, searchTags: e.target.value }))} className="mt-1 w-full bg-black/30 border border-[#4d283c] rounded px-2 py-1.5 text-xs" /></label>
                                  <div className="flex gap-2">
                                    <button type="button" onClick={() => saveLorebookMetadata(entry.id)} disabled={isLoadingV4} className="px-3 py-1.5 rounded bg-pink-600/30 border border-pink-500/40 text-pink-100 disabled:opacity-40">Save metadata</button>
                                    <button type="button" onClick={() => { setEditingLorebookEntryId(null); setLorebookMetadataDraft(null); }} className="px-3 py-1.5 rounded border border-[#4d283c] text-gray-300">Cancel</button>
                                  </div>
                                </div>
                              ) : (
                                <button type="button" onClick={() => beginLorebookMetadataEdit(entry)} className="px-3 py-1.5 rounded border border-pink-500/30 bg-pink-600/10 text-pink-200">Edit metadata</button>
                              )}
                              <div className="pt-1 text-gray-500 whitespace-pre-wrap break-words"><span className="text-gray-400">Original source (read-only)</span>{"\n"}{entry.sourceText?.slice(0, 1400)}</div>
                            </div>
                          </details>
                        ))}
                      </div>
                    ) : (
                      <p className="text-[10px] text-gray-500">Belum ada hasil. Jalankan Sync Lorebook atau tekan Search entries setelah sinkronisasi.</p>
                    )}
                  </div>

                  {memoryV4Message && (
                    <div className="text-[11px] text-emerald-300 bg-emerald-950/30 border border-emerald-700/40 rounded-lg px-3 py-2">
                      {memoryV4Message}
                    </div>
                  )}

                  {memoryV4Status && (
                    <div className="text-[11px] text-gray-300 bg-[#24131d] border border-[#4d283c] rounded-lg p-3 space-y-1">
                      <div className="flex flex-wrap gap-x-4 gap-y-1">
                        <span>Snapshot schema: <strong className="text-white">{memoryV4Status.snapshotSchemaVersion}</strong></span>
                        <span>Records: <strong className="text-white">{memoryV4Status.recordsCount}</strong></span>
                        <span>Episodes: <strong className="text-white">{memoryV4Status.episodesCount}</strong></span>
                        <span>Backups: <strong className="text-white">{memoryV4Status.backups?.length ?? 0}</strong></span>
                        <span>Mode: <strong className="text-pink-300">{memoryV4Status.retrievalMode}</strong></span>
                        <span>Dense vectors: <strong className="text-white">{memoryV4Status.denseSemanticDocumentsCount ?? 0}</strong></span>
                      </div>
                      {memoryV4Status.lastLorebookAudit && (
                        <div className="text-gray-400 font-mono text-[10px] break-all">
                          Lorebook SHA-256: {memoryV4Status.lastLorebookAudit.lorebookSha256After} (unchanged: {String(memoryV4Status.lastLorebookAudit.unchanged)})
                        </div>
                      )}
                    </div>
                  )}

                  <div className="text-[11px] text-gray-400 bg-[#24131d]/70 border border-[#3d1f2e] rounded-lg p-3 leading-relaxed">
                    <strong className="text-gray-200">Optional on-device semantic retrieval:</strong> Android can use EmbeddingGemma 2 for dense recall and Qwen3-Reranker-0.6B for cross-encoder reranking. Both are optional, downloaded on demand, and stored privately. BM25F remains the fallback. Legacy ONNX ColBERT stays a separate optional path.
                  </div>
                </div>
              </div>
            )}

            {/* TAB 3: TTS & AUDIO */}
            {activeTab === "tts" && (
              <div className="space-y-5 animate-in fade-in duration-150">
                <div className="border-b border-[#3d1f2e] pb-3">
                  <h3 className="text-sm font-bold text-gray-200">Suara & Sintesis Audio (Gemini TTS)</h3>
                  <p className="text-xs text-gray-400">Atur suara narator/karakter, volume, efek Studio HQ, dan modulasi pitch.</p>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                  {/* TTS Model */}
                  <div className="space-y-2 bg-[#1a0c14] border border-[#3d1f2e] rounded-xl p-4">
                    <label className="block text-xs font-semibold text-gray-300 uppercase">Model TTS</label>
                    <select
                      value={settings.ttsModel || "gemini-3.8-flash-lite-tts"}
                      onChange={e => updateSettings({ ttsModel: e.target.value })}
                      className="w-full bg-[#24131d] border border-[#4d283c] rounded-lg px-3 py-2 text-xs text-gray-200 focus:outline-none focus:border-pink-500 font-sans"
                    >
                      <optgroup label="Gemini 3.8 (Terbaru)">
                        <option value="gemini-3.8-flash-lite-tts">Gemini 3.8 Flash Lite TTS (Cepat & Alami)</option>
                        <option value="gemini-3.8-flash-tts">Gemini 3.8 Flash TTS (Ekspresif)</option>
                      </optgroup>
                      <optgroup label="Gemini 3.1">
                        <option value="gemini-3.1-flash-tts-preview">Gemini 3.1 Flash TTS Preview</option>
                      </optgroup>
                    </select>
                  </div>

                  {/* TTS Voice */}
                  <div className="space-y-2 bg-[#1a0c14] border border-[#3d1f2e] rounded-xl p-4">
                    <label className="block text-xs font-semibold text-gray-300 uppercase">Karakter Suara (Gemini Voice)</label>
                    <select
                      value={settings.ttsVoice || "Kore"}
                      onChange={e => updateSettings({ ttsVoice: e.target.value })}
                      className="w-full bg-[#24131d] border border-[#4d283c] rounded-lg px-3 py-2 text-xs text-gray-200 focus:outline-none focus:border-pink-500"
                    >
                      <option value="Aoede">Aoede (Wanita - Tenang & Hangat)</option>
                      <option value="Charon">Charon (Pria - Berat & Berwibawa)</option>
                      <option value="Fenrir">Fenrir (Pria - Ceria & Bersemangat)</option>
                      <option value="Kore">Kore (Wanita - Jelas & Profesional)</option>
                      <option value="Leda">Leda (Wanita - Lembut & Teduh)</option>
                      <option value="Orus">Orus (Pria - Seimbang & Ramah)</option>
                      <option value="Puck">Puck (Pria - Muda & Energik)</option>
                      <option value="Zephyr">Zephyr (Wanita - Dinamis)</option>
                    </select>
                  </div>
                </div>

                {/* Volume & ElevenLabs HQ Enhancer */}
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                  {/* Volume */}
                  <div className="space-y-2 bg-[#1a0c14] border border-[#3d1f2e] rounded-xl p-4">
                    <div className="flex justify-between items-center">
                      <label className="block text-xs font-semibold text-gray-300 uppercase">Volume Suara</label>
                      <span className="text-xs text-pink-400 font-mono font-bold">{Math.round((settings.volume ?? 1.0) * 100)}%</span>
                    </div>
                    <div className="flex items-center gap-3">
                      <Volume2 className="w-4 h-4 text-gray-400 shrink-0" />
                      <input
                        type="range" min="0" max="1" step="0.05"
                        value={settings.volume ?? 1.0}
                        onChange={e => {
                          const newVol = parseFloat(e.target.value);
                          updateSettings({ volume: newVol });
                          if (audioSource?.gainNode) {
                            try {
                              audioSource.gainNode.gain.setValueAtTime(newVol, audioSource.audioCtx.currentTime);
                            } catch (err) {
                              console.warn(err);
                            }
                          }
                        }}
                        className="w-full accent-pink-500 cursor-pointer"
                      />
                    </div>
                  </div>

                  {/* ElevenLabs Polish */}
                  <div className="bg-[#1a0c14] border border-[#3d1f2e] rounded-xl p-4 flex items-center justify-between gap-3">
                    <div>
                      <span className="block text-xs font-semibold text-gray-200">ElevenLabs HQ Studio Polish</span>
                      <span className="block text-[10px] text-gray-500 mt-0.5">Dynamic EQ & kompresi studio agar vokal tebal dan jernih</span>
                    </div>
                    <label className="relative inline-flex items-center cursor-pointer shrink-0">
                      <input
                        type="checkbox"
                        checked={settings.studioPolish ?? true}
                        onChange={(e) => updateSettings({ studioPolish: e.target.checked })}
                        className="sr-only peer"
                      />
                      <div className="w-11 h-6 bg-[#38222d] peer-focus:outline-none rounded-full peer peer-checked:after:translate-x-full peer-checked:after:border-white after:content-[''] after:absolute after:top-[2px] after:left-[2px] after:bg-white after:rounded-full after:h-5 after:w-5 after:transition-all peer-checked:bg-pink-600"></div>
                    </label>
                  </div>
                </div>

                {/* Pitch Slider */}
                <div className="space-y-3 bg-[#1a0c14] border border-[#3d1f2e] rounded-xl p-4">
                  <div className="flex justify-between items-center">
                    <label className="block text-xs font-semibold text-gray-300 uppercase">Pitch & Modulasi Kematangan Suara</label>
                    <span className="text-xs text-pink-400 font-bold bg-pink-950/60 border border-pink-500/30 px-2 py-0.5 rounded capitalize">
                      {settings.ttsPitch || "adult"}
                    </span>
                  </div>
                  <input
                    type="range" min="0" max="4" step="1"
                    value={["child", "kid", "teen", "adult", "mature"].indexOf(settings.ttsPitch || "adult")}
                    onChange={e => {
                      const pitchArray: Array<"child" | "kid" | "teen" | "adult" | "mature"> = ["child", "kid", "teen", "adult", "mature"];
                      updateSettings({ ttsPitch: pitchArray[parseInt(e.target.value)] });
                    }}
                    className="w-full accent-pink-500 cursor-pointer"
                  />
                  <div className="flex justify-between text-[10px] text-gray-500 font-medium">
                    <span>Child</span>
                    <span>Kid</span>
                    <span>Teen</span>
                    <span>Adult (Default)</span>
                    <span>Mature</span>
                  </div>
                </div>

                {/* Custom TTS Prompt */}
                <div className="space-y-2 bg-[#1a0c14] border border-[#3d1f2e] rounded-xl p-4">
                  <div className="flex items-center justify-between">
                    <label className="block text-xs font-semibold text-gray-300 uppercase">Custom Prompt TTS</label>
                    <span className="text-[11px] text-gray-500 font-mono">{(settings.ttsPrompt || "").length} karakter</span>
                  </div>
                  <textarea 
                    value={settings.ttsPrompt || ""}
                    onChange={e => updateSettings({ ttsPrompt: e.target.value })}
                    rows={4}
                    className="w-full min-h-[110px] bg-[#24131d] border border-[#4d283c] rounded-lg px-3.5 py-2.5 text-sm text-gray-200 focus:outline-none focus:border-pink-500 font-mono resize-y leading-relaxed"
                    placeholder="Contoh: Baca dengan intonasi hangat, santai, dan bersahabat..."
                  />
                </div>
              </div>
            )}

            {/* TAB 4: APPEARANCE & WALLPAPER */}
            {activeTab === "appearance" && (
              <div className="space-y-5 animate-in fade-in duration-150">
                <div className="border-b border-[#3d1f2e] pb-3 flex items-center justify-between">
                  <div>
                    <h3 className="text-sm font-bold text-gray-200">Tampilan Background & Opacity</h3>
                    <p className="text-xs text-gray-400">Atur wallpaper obrolan, transparansi, dan efisiensi grafis.</p>
                  </div>
                  <button
                    type="button"
                    onClick={onOpenBackgroundModal}
                    className="text-xs text-pink-400 hover:text-pink-300 font-semibold flex items-center gap-1 hover:underline cursor-pointer"
                  >
                    Buka Editor Popup <ExternalLink size={12} />
                  </button>
                </div>

                {/* Auto Scene Background Toggle Card */}
                <div className="space-y-3 bg-[#1a0c14] border border-pink-500/30 rounded-xl p-4">
                  <div className="flex items-center justify-between gap-4">
                    <div>
                      <div className="text-sm font-semibold text-gray-200 flex items-center gap-2">
                        <Sparkles size={15} className="text-pink-400 shrink-0" />
                        <span>Auto Background Adegan Roleplay (Foto Nyata)</span>
                      </div>
                      <p className="text-xs text-gray-400 mt-1 leading-relaxed">
                        Mendeteksi perubahan latar tempat dari respons AI lewat Gemini 3.5 Flash Lite (misalnya bandara, hotel tertentu + kota, hingga ruangan spesifik seperti kamar mandi) dan mengganti wallpaper otomatis dengan foto nyata dari layanan gambar stok &amp; mesin pencari gratis (Shutterstock, Getty Images, Openverse, Flickr, dsb.).
                      </p>
                    </div>
                    <label className="relative inline-flex items-center cursor-pointer shrink-0">
                      <input
                        type="checkbox"
                        checked={Boolean(settings.autoSceneBg)}
                        onChange={(e) => updateSettings({ autoSceneBg: e.target.checked })}
                        className="sr-only peer"
                      />
                      <div className="w-11 h-6 bg-[#38222d] peer-focus:outline-none rounded-full peer peer-checked:after:translate-x-full peer-checked:after:border-white after:content-[''] after:absolute after:top-[2px] after:left-[2px] after:bg-white after:rounded-full after:h-5 after:w-5 after:transition-all peer-checked:bg-pink-600"></div>
                    </label>
                  </div>

                  {(settings.autoSceneBg || activeSceneBg?.image) && (
                    <div className="pt-3 border-t border-[#3d1f2e]/70 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                      <div className="flex items-center gap-3 min-w-0">
                        {activeSceneBg?.image && (
                          <img
                            src={activeSceneBg.image}
                            alt={activeSceneBg.label || "Latar adegan aktif"}
                            className="w-14 h-10 rounded-lg object-cover border border-[#4d283c] shrink-0"
                          />
                        )}
                        <div className="min-w-0">
                          <div className="text-xs font-medium text-gray-200 truncate">
                            {activeSceneBg?.label ? `Adegan Aktif: ${activeSceneBg.label}` : "Menunggu deteksi adegan dari respons AI berikutnya"}
                          </div>
                          {activeSceneBg?.sourceUrl && (
                            <a
                              href={activeSceneBg.sourceUrl}
                              target="_blank"
                              rel="noopener noreferrer"
                              className="text-[11px] text-pink-400 hover:text-pink-300 inline-flex items-center gap-1 mt-0.5 truncate max-w-xs"
                            >
                              Sumber foto <ExternalLink size={10} />
                            </a>
                          )}
                        </div>
                      </div>

                      <div className="flex items-center gap-2 shrink-0">
                        {onRefreshSceneBg && (
                          <button
                            type="button"
                            onClick={() => onRefreshSceneBg()}
                            disabled={Boolean(isDetectingSceneBg)}
                            className="inline-flex items-center gap-1.5 px-3 py-1.5 bg-[#2d1b24] hover:bg-[#3d2431] border border-[#4d283c] text-gray-200 rounded-lg text-xs font-medium transition-all cursor-pointer disabled:opacity-50"
                          >
                            {isDetectingSceneBg ? <Loader2 size={12} className="animate-spin text-pink-400" /> : <RefreshCw size={12} className="text-pink-400" />}
                            <span>{isDetectingSceneBg ? "Mendeteksi..." : "Deteksi Sekarang"}</span>
                          </button>
                        )}
                        {activeSceneBg?.image && onClearSceneBg && (
                          <button
                            type="button"
                            onClick={() => onClearSceneBg()}
                            className="inline-flex items-center gap-1 px-2.5 py-1.5 text-red-400 hover:text-red-300 hover:bg-red-950/30 border border-red-500/20 rounded-lg text-xs font-medium transition-all cursor-pointer"
                          >
                            <Trash2 size={12} />
                            <span>Reset</span>
                          </button>
                        )}
                      </div>
                    </div>
                  )}
                </div>

                {/* Quick Opacity & Blur Sliders */}
                <div className="space-y-4 bg-[#1a0c14] border border-[#3d1f2e] rounded-xl p-4">
                  {/* Opacity */}
                  <div className="space-y-2">
                    <div className="flex justify-between items-center">
                      <label className="text-xs font-semibold text-gray-300 uppercase flex items-center gap-1.5">
                        <Sliders size={13} className="text-pink-400" />
                        Tingkat Opacity Wallpaper
                      </label>
                      <span className="text-xs font-mono font-bold text-pink-400">{settings.chatBgOpacity ?? 35}%</span>
                    </div>
                    <input
                      type="range" min="0" max="100" step="1"
                      value={settings.chatBgOpacity ?? 35}
                      onChange={e => setSettings(prev => ({ ...prev, chatBgOpacity: parseInt(e.target.value) || 0 }))}
                      className="w-full accent-pink-500 cursor-pointer"
                    />
                    <div className="flex justify-between text-[10px] text-gray-500">
                      <span>0% (Transparan Penuh)</span>
                      <span>35% (Standar)</span>
                      <span>100% (Pekat)</span>
                    </div>
                  </div>

                  {/* Blur */}
                  <div className="space-y-2 pt-3 border-t border-[#3d1f2e]/60">
                    <div className="flex justify-between items-center">
                      <label className="text-xs font-semibold text-gray-300 uppercase flex items-center gap-1.5">
                        <Eye size={13} className="text-pink-400" />
                        Efek Blur Background
                      </label>
                      <span className="text-xs font-mono font-bold text-pink-400">{settings.chatBgBlur ?? 0}px</span>
                    </div>
                    <input
                      type="range" min="0" max="20" step="1"
                      value={settings.chatBgBlur ?? 0}
                      onChange={e => setSettings(prev => ({ ...prev, chatBgBlur: parseInt(e.target.value) || 0 }))}
                      className="w-full accent-pink-500 cursor-pointer"
                    />
                  </div>
                </div>

                {/* Wallpaper Presets */}
                <div className="space-y-2.5 bg-[#1a0c14] border border-[#3d1f2e] rounded-xl p-4">
                  <label className="text-xs font-semibold text-gray-300 uppercase block">Galeri Wallpaper Cepat</label>
                  <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5">
                    {BG_PRESETS.map((preset) => {
                      const isSelected = settings.chatBgImage === preset.url;
                      return (
                        <div
                          key={preset.name}
                          onClick={() => setSettings(prev => ({ ...prev, chatBgImage: preset.url }))}
                          className={cn(
                            "relative rounded-xl overflow-hidden border cursor-pointer group transition-all h-20 flex flex-col justify-end p-2",
                            isSelected
                              ? "border-pink-500 ring-2 ring-pink-500/50"
                              : "border-[#4d283c] hover:border-pink-500/40"
                          )}
                        >
                          <img 
                            src={preset.thumb} 
                            alt={preset.name}
                            className="absolute inset-0 w-full h-full object-cover group-hover:scale-105 transition-transform" 
                          />
                          <div className="absolute inset-0 bg-gradient-to-t from-black/80 via-black/20 to-transparent" />
                          <span className="relative z-10 text-[11px] font-semibold text-white truncate drop-shadow">{preset.name}</span>
                          {isSelected && (
                            <div className="absolute top-1.5 right-1.5 z-10 w-4 h-4 rounded-full bg-pink-600 text-white flex items-center justify-center">
                              <Check size={10} />
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                  {settings.chatBgImage && (
                    <button
                      type="button"
                      onClick={() => setSettings(prev => ({ ...prev, chatBgImage: "" }))}
                      className="mt-2 text-xs text-red-400 hover:text-red-300 flex items-center gap-1 cursor-pointer"
                    >
                      <Trash2 size={12} /> Hapus Wallpaper (Kembali Transparan)
                    </button>
                  )}
                </div>
              </div>
            )}

            {/* TAB 5: SYSTEM PROMPT */}
            {activeTab === "prompt" && (
              <div className="space-y-5 animate-in fade-in duration-150">
                <div className="border-b border-[#3d1f2e] pb-3">
                  <h3 className="text-sm font-bold text-gray-200">Persona & System Prompt Default</h3>
                  <p className="text-xs text-gray-400">Instruksi global untuk model AI sebelum memulai skenario roleplay.</p>
                </div>

                <div className="space-y-3 bg-[#1a0c14] border border-[#3d1f2e] rounded-xl p-4 md:p-5">
                  <div className="flex items-center justify-between flex-wrap gap-2">
                    <label className="block text-xs font-semibold text-gray-300 uppercase tracking-wide">System Prompt Global</label>
                    <div className="flex items-center gap-2">
                      <span className="text-[11px] font-mono text-pink-400 bg-pink-950/50 border border-pink-500/20 px-2 py-0.5 rounded">
                        {(settings.systemPrompt || "").length} karakter
                      </span>
                      <span className="text-[11px] font-mono text-gray-400 bg-gray-900 border border-gray-700/50 px-2 py-0.5 rounded">
                        ~{Math.round(((settings.systemPrompt || "").length || 0) / 4)} token
                      </span>
                    </div>
                  </div>
                  <textarea 
                    value={settings.systemPrompt}
                    onChange={e => {
                      const newVal = e.target.value;
                      updateSettings({ systemPrompt: newVal });
                      if (activeSessionId) {
                        setSessions(prev => prev.map(s => s.id === activeSessionId ? { ...s, systemPrompt: newVal } : s));
                      }
                    }}
                    rows={14}
                    className="w-full min-h-[340px] bg-[#24131d] border border-[#4d283c] rounded-xl px-4 py-3 text-[14px] text-gray-200 focus:outline-none focus:border-pink-500 focus:ring-1 focus:ring-pink-500/40 font-mono leading-relaxed resize-y shadow-inner"
                    placeholder="Tuliskan instruksi persona sistem dasar di sini..."
                  />
                  <div className="flex items-center justify-between text-[11px] text-gray-500 pt-1">
                    <span>Catatan: Untuk aturan dunia dan memori cerita spesifik per obrolan, gunakan menu <strong>Lorebook</strong>.</span>
                    <span className="text-gray-500 text-[10px]">Tarik sudut kanan bawah untuk memperbesar</span>
                  </div>
                </div>
              </div>
            )}

            {/* TAB 6: OPENROUTER PLUGINS */}
            {activeTab === "openrouter_plugins" && isOpenRouter && (
              <div className="space-y-5 animate-in fade-in duration-150">
                <div className="border-b border-[#3d1f2e] pb-3">
                  <h3 className="text-sm font-bold text-gray-200">
                    Plugin Akses Web &amp; Konteks (OpenRouter)
                  </h3>
                  <p className="text-xs text-gray-400">
                    Konfigurasi plugin web search dan kompresi konteks untuk model OpenRouter &amp; Nemotron.
                  </p>
                </div>

                <div className="space-y-4">
                    {/* OpenRouter Web Search Plugin */}
                    <div className="space-y-3 bg-[#1a0c14] border border-emerald-900/40 rounded-xl p-4">
                      <div className="flex items-center justify-between">
                        <div className="flex items-center gap-2.5">
                          <div className="p-2 rounded-lg bg-emerald-950/60 border border-emerald-500/30 text-emerald-300">
                            <Globe size={18} />
                          </div>
                          <div>
                            <div className="text-sm font-bold text-gray-200 flex items-center gap-2">
                              OpenRouter Online Web Search Plugin
                              <span className="text-[10px] bg-emerald-950 text-emerald-300 border border-emerald-500/30 px-1.5 py-0.5 rounded font-mono">
                                plugin: web
                              </span>
                            </div>
                            <div className="text-xs text-gray-400 mt-0.5">
                              Suntikkan pencarian web langsung ke prompt {isNemotron ? "NVIDIA Nemotron 3 Ultra" : "OpenRouter"}
                            </div>
                          </div>
                        </div>
                        <label className="relative inline-flex items-center cursor-pointer">
                          <input 
                            type="checkbox" 
                            className="sr-only peer"
                            checked={!!settings.openRouterWebSearch}
                            onChange={(e) => {
                              updateSettings({ openRouterWebSearch: e.target.checked });
                            }}
                          />
                          <div className="w-11 h-6 bg-[#38222d] peer-focus:outline-none rounded-full peer peer-checked:after:translate-x-full peer-checked:after:border-white after:content-[''] after:absolute after:top-[2px] after:left-[2px] after:bg-white after:rounded-full after:h-5 after:w-5 after:transition-all peer-checked:bg-emerald-600"></div>
                        </label>
                      </div>
                      <div className="text-[11px] text-emerald-200/80 bg-emerald-950/30 border border-emerald-500/20 rounded-lg p-2.5 leading-relaxed">
                        Saat aktif, OpenRouter otomatis menelusuri web sebelum merespons untuk memberikan informasi terkini, referensi tempat, berita, dan trivia tanpa batasan fiksi.
                      </div>
                    </div>

                    {/* Middle-Out Compression Plugin */}
                    <div className="space-y-3 bg-[#1a0c14] border border-[#3d1f2e] rounded-xl p-4">
                      <div className="flex items-center justify-between">
                        <div className="flex items-center gap-2.5">
                          <div className="p-2 rounded-lg bg-purple-950/60 border border-purple-500/30 text-purple-300">
                            <Layers size={18} />
                          </div>
                          <div>
                            <div className="text-sm font-bold text-gray-200 flex items-center gap-2">
                              Middle-Out Context Compression
                              <span className="text-[10px] bg-purple-950 text-purple-300 border border-purple-500/30 px-1.5 py-0.5 rounded font-mono">
                                plugin: context-compression
                              </span>
                            </div>
                            <div className="text-xs text-gray-400 mt-0.5">
                              Kompresi bagian tengah riwayat pesan secara cerdas jika konteks sangat panjang
                            </div>
                          </div>
                        </div>
                        <label className="relative inline-flex items-center cursor-pointer">
                          <input 
                            type="checkbox" 
                            className="sr-only peer"
                            checked={!!settings.openRouterMiddleOut}
                            onChange={(e) => {
                              updateSettings({ openRouterMiddleOut: e.target.checked });
                            }}
                          />
                          <div className="w-11 h-6 bg-[#38222d] peer-focus:outline-none rounded-full peer peer-checked:after:translate-x-full peer-checked:after:border-white after:content-[''] after:absolute after:top-[2px] after:left-[2px] after:bg-white after:rounded-full after:h-5 after:w-5 after:transition-all peer-checked:bg-purple-600"></div>
                        </label>
                      </div>
                    </div>
                  </div>
              </div>
            )}

            {/* TAB 7: CLOUD SYNC */}
            {activeTab === "sync" && (
              <div className="space-y-5 animate-in fade-in duration-150">
                <div className="border-b border-[#3d1f2e] pb-3">
                  <h3 className="text-sm font-bold text-gray-200">Google Drive Cloud Sync & Multi-Device</h3>
                  <p className="text-xs text-gray-400">Sinkronkan percakapan, lorebook, dan audio cache antar perangkat via Google Drive.</p>
                </div>

                <div className="space-y-4 bg-[#1a0c14] border border-[#3d1f2e] rounded-xl p-4">
                  {/* Google Login Section */}
                  <div className="space-y-2">
                    <label className="block text-xs font-semibold text-gray-300 uppercase">Google Drive Session</label>
                    {googleToken && googleUser ? (
                      <div className="flex items-center justify-between bg-[#24131d] border border-pink-500/30 rounded-xl p-3">
                        <div className="flex items-center gap-3 min-w-0">
                          {googleUser.picture ? (
                            <img src={googleUser.picture} alt="Profile" className="w-9 h-9 rounded-full border border-pink-500/30" />
                          ) : (
                            <div className="w-9 h-9 rounded-full bg-pink-900/30 flex items-center justify-center text-pink-400 font-bold border border-pink-500/30">G</div>
                          )}
                          <div className="min-w-0">
                            <div className="text-xs font-semibold text-gray-100 truncate">{googleUser.name}</div>
                            <div className="text-[10px] text-gray-400 truncate">{googleUser.email}</div>
                          </div>
                        </div>
                        <button
                          type="button"
                          onClick={handleGoogleLogout}
                          className="px-3 py-1.5 bg-red-950/40 hover:bg-red-900/60 text-red-200 rounded-lg text-xs font-medium transition-all cursor-pointer"
                        >
                          Logout
                        </button>
                      </div>
                    ) : (
                      <button
                        type="button"
                        onClick={handleGoogleLogin}
                        className="w-full flex items-center justify-center gap-2 px-4 py-2.5 bg-white hover:bg-gray-100 text-gray-900 rounded-xl text-xs font-bold transition-all shadow-md cursor-pointer"
                      >
                        Hubungkan Google Drive
                      </button>
                    )}
                  </div>

                  {/* Sync ID */}
                  <div className="space-y-2 border-t border-[#3d1f2e]/60 pt-3">
                    <label className="block text-xs font-semibold text-gray-300 uppercase">Sync ID / Kunci Berkas</label>
                    <div className="flex gap-2">
                      <input 
                        type="text" 
                        value={syncId}
                        onChange={e => {
                          const val = e.target.value.replace(/[^a-zA-Z0-9_-]/g, "");
                          setSyncId(val);
                          safeLocalStorage.setItem("sync_id", val);
                        }}
                        placeholder="mas-dhanu-roleplay"
                        className="flex-1 bg-[#24131d] border border-[#4d283c] rounded-lg px-3 py-2 text-xs text-gray-200 font-mono focus:outline-none focus:border-pink-500"
                      />
                      <button
                        type="button"
                        onClick={() => {
                          const randomId = "dhanu_" + Math.random().toString(36).substring(2, 10);
                          setSyncId(randomId);
                          safeLocalStorage.setItem("sync_id", randomId);
                        }}
                        className="px-3 py-2 bg-[#38222d] hover:bg-[#482c3a] text-gray-200 rounded-lg text-xs font-medium transition-colors cursor-pointer"
                      >
                        Generate
                      </button>
                    </div>
                  </div>

                  {/* Push / Pull controls */}
                  <div className="flex gap-3 pt-2">
                    <button
                      type="button"
                      disabled={isSyncing || !syncId.trim() || !googleToken}
                      onClick={() => handlePushSync()}
                      className={cn(
                        "flex-1 flex items-center justify-center gap-2 px-4 py-2.5 bg-pink-600 hover:bg-pink-700 text-white rounded-xl text-xs font-semibold transition-all shadow-md cursor-pointer",
                        (isSyncing || !syncId.trim() || !googleToken) && "opacity-40 cursor-not-allowed bg-gray-700"
                      )}
                    >
                      {isSyncing ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <ArrowUp className="w-3.5 h-3.5" />}
                      Unggah ke Drive (Push)
                    </button>

                    <button
                      type="button"
                      disabled={isSyncing || !syncId.trim() || !googleToken}
                      onClick={() => handlePullSync()}
                      className={cn(
                        "flex-1 flex items-center justify-center gap-2 px-4 py-2.5 bg-[#38222d] hover:bg-[#482c3a] text-gray-200 border border-[#4d283c] rounded-xl text-xs font-semibold transition-all cursor-pointer",
                        (isSyncing || !syncId.trim() || !googleToken) && "opacity-45 cursor-not-allowed"
                      )}
                    >
                      {isSyncing ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <ArrowDown className="w-3.5 h-3.5" />}
                      Tarik dari Drive (Pull)
                    </button>
                  </div>

                  {/* Auto Sync Toggle */}
                  <div className="flex items-center justify-between border-t border-[#3d1f2e]/60 pt-3">
                    <div>
                      <div className="text-xs text-gray-200 font-semibold">Auto Drive Sync (Otomatis)</div>
                      <div className="text-[10px] text-gray-500">Unggah otomatis ke Google Drive setelah jeda percakapan</div>
                    </div>
                    <label className="relative inline-flex items-center cursor-pointer">
                      <input 
                        type="checkbox" 
                        disabled={!googleToken || !syncId.trim()}
                        className="sr-only peer"
                        checked={isAutoSyncEnabled}
                        onChange={(e) => {
                          const checked = e.target.checked;
                          setIsAutoSyncEnabled(checked);
                          safeLocalStorage.setItem("auto_sync_enabled", checked ? "true" : "false");
                          if (checked && syncId.trim() && googleToken) {
                            handlePushSync(syncId);
                          }
                        }}
                      />
                      <div className={cn(
                        "w-9 h-5 bg-[#38222d] peer-focus:outline-none rounded-full peer peer-checked:after:translate-x-full peer-checked:after:border-white after:content-[''] after:absolute after:top-[2px] after:left-[2px] after:bg-white after:rounded-full after:h-4 after:w-4 after:transition-all peer-checked:bg-pink-600",
                        (!googleToken || !syncId.trim()) && "opacity-30 cursor-not-allowed"
                      )}></div>
                    </label>
                  </div>

                  {lastSyncedAt && (
                    <div className="text-[10px] text-pink-400 font-mono flex items-center gap-1 bg-pink-950/20 px-2.5 py-1 rounded-md border border-pink-900/30 w-fit">
                      <Check className="w-3 h-3" /> Sinkronisasi Terakhir: {lastSyncedAt}
                    </div>
                  )}

                  <div className="p-3 bg-emerald-950/20 border border-emerald-500/20 rounded-xl text-xs text-emerald-300/90 space-y-1">
                    <div className="font-semibold flex items-center gap-1.5 text-emerald-300">
                      <Check className="w-4 h-4 text-emerald-400" />
                      Cakupan Sinkronisasi Multi-Device Google Drive:
                    </div>
                    <ul className="text-[11px] text-gray-300 space-y-0.5 list-disc list-inside">
                      <li>Obrolan & Karakter Roleplay Aktif</li>
                      <li>Semua Pengaturan & Konfigurasi Parameter Model</li>
                      <li>Log & Riwayat Statistik Audit Penggunaan Token AI</li>
                      <li>Cache Audio Suara TTS</li>
                    </ul>
                  </div>
                </div>

                {/* Direct Manual File Export / Import Section */}
                <div className="space-y-4 bg-[#1a0c14] border border-[#3d1f2e] rounded-xl p-4">
                  <div className="border-b border-[#3d1f2e]/60 pb-2">
                    <div className="flex items-center gap-2">
                      <HardDrive className="w-4 h-4 text-pink-400" />
                      <h4 className="text-xs font-bold text-gray-200 uppercase tracking-wider">Ekspor & Impor File Manual Antar Perangkat</h4>
                    </div>
                    <p className="text-[11px] text-gray-400 mt-0.5">
                      Pindahkan Pengaturan dan Statistik AI ke perangkat lain tanpa batas secara offline menggunakan file JSON.
                    </p>
                  </div>

                  {/* Hidden file inputs */}
                  <input
                    ref={settingsFileInputRef}
                    type="file"
                    accept=".json,application/json"
                    className="hidden"
                    onChange={(e) => {
                      const file = e.target.files?.[0];
                      if (file && handleImportSettings) handleImportSettings(file);
                      e.target.value = "";
                    }}
                  />
                  <input
                    ref={statsFileInputRef}
                    type="file"
                    accept=".json,application/json"
                    className="hidden"
                    onChange={(e) => {
                      const file = e.target.files?.[0];
                      if (file && handleImportStats) handleImportStats(file);
                      e.target.value = "";
                    }}
                  />
                  <input
                    ref={fullBackupFileInputRef}
                    type="file"
                    accept=".json,application/json"
                    className="hidden"
                    onChange={(e) => {
                      const file = e.target.files?.[0];
                      if (file && handleImportFullBackup) handleImportFullBackup(file);
                      e.target.value = "";
                    }}
                  />

                  {/* 1. Settings Export & Import */}
                  <div className="p-3 bg-[#24131d]/60 border border-[#4d283c] rounded-xl space-y-2.5">
                    <div className="flex items-center justify-between">
                      <div>
                        <div className="text-xs font-semibold text-gray-200">Pengaturan Aplikasi (Settings)</div>
                        <div className="text-[10px] text-gray-400">Model, Prompt, Parameter, Tema & Tampilan</div>
                      </div>
                      <label className="flex items-center gap-1.5 text-[10px] text-gray-400 cursor-pointer select-none">
                        <input
                          type="checkbox"
                          checked={includeApiKeysInExport}
                          onChange={(e) => setIncludeApiKeysInExport(e.target.checked)}
                          className="rounded border-[#4d283c] text-pink-600 focus:ring-0 w-3 h-3 bg-[#1a0c14]"
                        />
                        <span>Sertakan API Key</span>
                      </label>
                    </div>

                    <div className="flex gap-2">
                      <button
                        type="button"
                        onClick={() => handleExportSettings?.(includeApiKeysInExport)}
                        className="flex-1 flex items-center justify-center gap-1.5 px-3 py-2 bg-[#38222d] hover:bg-[#482c3a] text-gray-200 border border-[#4d283c] rounded-lg text-xs font-medium transition-all cursor-pointer active:scale-95 shadow-sm"
                      >
                        <Download className="w-3.5 h-3.5 text-emerald-400" />
                        <span>Ekspor Pengaturan (.json)</span>
                      </button>

                      <button
                        type="button"
                        onClick={() => settingsFileInputRef.current?.click()}
                        className="flex-1 flex items-center justify-center gap-1.5 px-3 py-2 bg-[#38222d] hover:bg-[#482c3a] text-gray-200 border border-[#4d283c] rounded-lg text-xs font-medium transition-all cursor-pointer active:scale-95 shadow-sm"
                      >
                        <Upload className="w-3.5 h-3.5 text-pink-400" />
                        <span>Impor Pengaturan (.json)</span>
                      </button>
                    </div>
                  </div>

                  {/* 2. AI Usage Statistics Export & Import */}
                  <div className="p-3 bg-[#24131d]/60 border border-[#4d283c] rounded-xl space-y-2.5">
                    <div className="flex items-center justify-between">
                      <div>
                        <div className="text-xs font-semibold text-gray-200">Statistik Penggunaan AI (Token Usage)</div>
                        <div className="text-[10px] text-gray-400">
                          Riwayat audit token & metrik respons model ({tokenStatsLogs.length} entri tersimpan)
                        </div>
                      </div>
                    </div>

                    <div className="flex gap-2">
                      <button
                        type="button"
                        disabled={tokenStatsLogs.length === 0}
                        onClick={() => handleExportStats?.()}
                        className={cn(
                          "flex-1 flex items-center justify-center gap-1.5 px-3 py-2 bg-[#38222d] hover:bg-[#482c3a] text-gray-200 border border-[#4d283c] rounded-lg text-xs font-medium transition-all cursor-pointer active:scale-95 shadow-sm",
                          tokenStatsLogs.length === 0 && "opacity-40 cursor-not-allowed active:scale-100"
                        )}
                      >
                        <Download className="w-3.5 h-3.5 text-emerald-400" />
                        <span>Ekspor Statistik (.json)</span>
                      </button>

                      <button
                        type="button"
                        onClick={() => statsFileInputRef.current?.click()}
                        className="flex-1 flex items-center justify-center gap-1.5 px-3 py-2 bg-[#38222d] hover:bg-[#482c3a] text-gray-200 border border-[#4d283c] rounded-lg text-xs font-medium transition-all cursor-pointer active:scale-95 shadow-sm"
                      >
                        <Upload className="w-3.5 h-3.5 text-pink-400" />
                        <span>Impor Statistik (.json)</span>
                      </button>
                    </div>
                  </div>

                  {/* 3. Full Backup (Sessions + Settings + Stats) */}
                  <div className="p-3 bg-[#24131d]/60 border border-[#4d283c] rounded-xl space-y-2.5">
                    <div className="flex items-center justify-between">
                      <div>
                        <div className="text-xs font-semibold text-gray-200">Cadangan Penuh (Full App Backup)</div>
                        <div className="text-[10px] text-gray-400">
                          Semua obrolan, karakter, pengaturan, dan statistik AI dalam 1 file
                        </div>
                      </div>
                    </div>

                    <div className="flex gap-2">
                      <button
                        type="button"
                        onClick={() => handleExportFullBackup?.()}
                        className="flex-1 flex items-center justify-center gap-1.5 px-3 py-2 bg-[#38222d] hover:bg-[#482c3a] text-gray-200 border border-[#4d283c] rounded-lg text-xs font-medium transition-all cursor-pointer active:scale-95 shadow-sm"
                      >
                        <Download className="w-3.5 h-3.5 text-blue-400" />
                        <span>Ekspor Cadangan Lengkap</span>
                      </button>

                      <button
                        type="button"
                        onClick={() => fullBackupFileInputRef.current?.click()}
                        className="flex-1 flex items-center justify-center gap-1.5 px-3 py-2 bg-[#38222d] hover:bg-[#482c3a] text-gray-200 border border-[#4d283c] rounded-lg text-xs font-medium transition-all cursor-pointer active:scale-95 shadow-sm"
                      >
                        <Upload className="w-3.5 h-3.5 text-yellow-400" />
                        <span>Pulihkan Cadangan Lengkap</span>
                      </button>
                    </div>
                  </div>
                </div>
              </div>
            )}

            {/* TAB 8: SAFETY & STORAGE */}
            {activeTab === "safety" && (
              <div className="space-y-5 animate-in fade-in duration-150">
                <div className="border-b border-[#3d1f2e] pb-3">
                  <h3 className="text-sm font-bold text-gray-200">
                    {isOpenRouter ? "Status Keamanan & Pengelolaan Penyimpanan" : "Keamanan & Pengelolaan Penyimpanan"}
                  </h3>
                  <p className="text-xs text-gray-400">
                    {isOpenRouter 
                      ? "Filter sensor bawaan Gemini AI Studio dilewati secara otomatis untuk OpenRouter." 
                      : "Kontrol filter konten dan pemeliharaan cache audio lokal browser."}
                  </p>
                </div>

                {isOpenRouter ? (
                  <div className="space-y-4">
                    {/* OpenRouter Uncensored / Bypass Info Card */}
                    <div className="bg-[#1a0c14] border border-emerald-900/40 rounded-xl p-4 md:p-5 space-y-3.5 shadow-lg">
                      <div className="flex items-center justify-between flex-wrap gap-2">
                        <div className="flex items-center gap-2.5">
                          <div className="p-2 rounded-xl bg-emerald-950/60 border border-emerald-500/40 text-emerald-400">
                            <Shield className="w-5 h-5" />
                          </div>
                          <div>
                            <h4 className="text-sm font-bold text-gray-100 flex items-center gap-2">
                              Filter Keamanan Gemini AI Studio Dinonaktifkan
                            </h4>
                            <p className="text-[11px] text-gray-400">
                              Mode Bebas Sensor Aktif untuk OpenRouter & Nemotron 3 Ultra
                            </p>
                          </div>
                        </div>
                        <span className="text-[10px] font-bold font-mono px-2.5 py-1 rounded-full bg-emerald-950/80 text-emerald-300 border border-emerald-700/50 flex items-center gap-1.5">
                          <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse"></span>
                          Bypass Aktif • Uncensored
                        </span>
                      </div>

                      <p className="text-[11.5px] text-gray-300 leading-relaxed bg-[#24131d]/90 border border-emerald-500/20 rounded-xl p-3.5">
                        Saat terhubung ke <strong>OpenRouter</strong> menggunakan model <strong>{settings.model || "nvidia/nemotron-3-ultra-550b-a55b"}</strong>, seluruh pembatasan sensor dan filter kategori bahaya Gemini AI Studio (seperti <em>HARM_CATEGORY_HARASSMENT</em>, <em>HARM_CATEGORY_HATE_SPEECH</em>, <em>HARM_CATEGORY_SEXUALLY_EXPLICIT</em>, dan <em>HARM_CATEGORY_DANGEROUS_CONTENT</em>) <strong>dilewati secara penuh</strong>. Tidak ada intervensi sensor atau penolakan moral kaku yang diterapkan pada prompt dan respons roleplay Anda.
                      </p>

                      <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5 pt-1">
                        <div className="bg-[#24131d]/60 border border-[#4d283c] rounded-lg p-2.5 flex flex-col gap-1">
                          <span className="text-[11px] font-bold text-emerald-300 flex items-center gap-1">
                            ✓ Bebas Penolakan
                          </span>
                          <span className="text-[10px] text-gray-400 leading-normal">
                            Tidak ada peringatan atau penolakan kaku dari sistem guardrail Google.
                          </span>
                        </div>
                        <div className="bg-[#24131d]/60 border border-[#4d283c] rounded-lg p-2.5 flex flex-col gap-1">
                          <span className="text-[11px] font-bold text-emerald-300 flex items-center gap-1">
                            ✓ Realistis & Bebas
                          </span>
                          <span className="text-[10px] text-gray-400 leading-normal">
                            Adegan ekstrem, rasa sakit, bahaya, dan NSFW dieksekusi secara alami.
                          </span>
                        </div>
                        <div className="bg-[#24131d]/60 border border-[#4d283c] rounded-lg p-2.5 flex flex-col gap-1">
                          <span className="text-[11px] font-bold text-emerald-300 flex items-center gap-1">
                            ✓ Free Will NPC
                          </span>
                          <span className="text-[10px] text-gray-400 leading-normal">
                            Setiap karakter bertindak mandiri dan realistis mengikuti situasi.
                          </span>
                        </div>
                      </div>
                    </div>
                  </div>
                ) : (
                  /* Safety Toggles for Gemini */
                  <div className="space-y-3 bg-[#1a0c14] border border-[#3d1f2e] rounded-xl p-4">
                    <div className="flex items-center justify-between">
                      <div>
                        <div className="text-xs font-semibold text-gray-200">Safety Filter Standar</div>
                        <div className="text-[10px] text-gray-500">Blokir konten berbahaya (Hate speech, Harassment)</div>
                      </div>
                      <label className="relative inline-flex items-center cursor-pointer">
                        <input 
                          type="checkbox" 
                          className="sr-only peer"
                          checked={settings.safetyFilter}
                          onChange={(e) => updateSettings({ safetyFilter: e.target.checked })}
                        />
                        <div className="w-11 h-6 bg-[#38222d] peer-focus:outline-none rounded-full peer peer-checked:after:translate-x-full peer-checked:after:border-white after:content-[''] after:absolute after:top-[2px] after:left-[2px] after:bg-white after:rounded-full after:h-5 after:w-5 after:transition-all peer-checked:bg-pink-600"></div>
                      </label>
                    </div>

                    <div className="flex items-center justify-between border-t border-[#3d1f2e]/60 pt-3">
                      <div>
                        <div className="text-xs font-semibold text-gray-200">Izinkan NSFW / Roleplay Vulgar</div>
                        <div className="text-[10px] text-gray-500">Nonaktifkan filter ketat untuk dialog peran dewasa/eksplisit</div>
                      </div>
                      <label className="relative inline-flex items-center cursor-pointer">
                        <input 
                          type="checkbox" 
                          className="sr-only peer"
                          checked={settings.nsfwVulgarity}
                          onChange={(e) => updateSettings({ nsfwVulgarity: e.target.checked })}
                        />
                        <div className="w-11 h-6 bg-[#38222d] peer-focus:outline-none rounded-full peer peer-checked:after:translate-x-full peer-checked:after:border-white after:content-[''] after:absolute after:top-[2px] after:left-[2px] after:bg-white after:rounded-full after:h-5 after:w-5 after:transition-all peer-checked:bg-pink-600"></div>
                      </label>
                    </div>
                  </div>
                )}

                {/* Storage Cache */}
                <div className="bg-[#1a0c14] border border-[#3d1f2e] rounded-xl p-4 flex items-center justify-between gap-4">
                  <div>
                    <div className="text-xs font-semibold text-gray-200">Cache Audio Suara Lokal</div>
                    <div className="text-[10px] text-gray-500 mt-0.5">Semua suara TTS yang telah dibuat disimpan lokal agar dapat diputar instan tanpa kuota API tambahan.</div>
                  </div>
                  <button
                    type="button"
                    onClick={async () => {
                      try {
                        await clearAllAudioCache();
                        onShowToast?.("Cache audio berhasil dibersihkan!", "success");
                      } catch (err) {
                        onShowToast?.("Gagal membersihkan cache: " + String(err), "error");
                      }
                    }}
                    className="flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold bg-red-950/40 hover:bg-red-900/60 border border-red-500/30 text-red-200 rounded-lg transition-all shrink-0 cursor-pointer"
                  >
                    <Trash2 className="w-3.5 h-3.5" /> Bersihkan Cache
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Footer */}
        <div className="px-5 py-3.5 border-t border-[#4d283c] bg-[#2a1622] flex items-center justify-between shrink-0">
          <div className="text-[11px] text-gray-500 font-mono">
            Gemini Roleplay UI • <span className="text-pink-400">Dhanu</span>
          </div>
          <button 
            onClick={handleClose}
            className="flex items-center gap-2 px-5 py-2 bg-gradient-to-r from-pink-600 to-pink-700 hover:from-pink-500 hover:to-pink-600 text-white rounded-xl text-xs font-bold transition-all shadow-md active:scale-95 cursor-pointer"
          >
            <Check size={16} />
            Simpan Pengaturan
          </button>
        </div>
      </div>

      {/* Debug Log Modal */}
      {showDebugModal && (
        <div className="fixed inset-0 z-60 flex items-center justify-center bg-black/90 backdrop-blur-md p-3 sm:p-5 animate-in fade-in duration-150">
          <div className="bg-[#1f0f1b] border border-[#522541] rounded-2xl w-full max-w-3xl max-h-[88vh] flex flex-col shadow-2xl overflow-hidden">
            {/* Debug Modal Header */}
            <div className="bg-[#2a1324] border-b border-[#4d233e] px-5 py-3.5 flex items-center justify-between shrink-0">
              <div className="flex items-center gap-2.5">
                <div className="w-8 h-8 rounded-lg bg-pink-600/20 border border-pink-500/30 flex items-center justify-center text-pink-400">
                  <Eye size={17} />
                </div>
                <div>
                  <h3 className="text-sm font-bold text-gray-100">Debug Log Hybrid Search Terakhir</h3>
                  <p className="text-[11px] text-gray-400">Inspeksi pencarian BM25, vektor kemiripan, dan penggabungan RRF</p>
                </div>
              </div>
              <button
                type="button"
                onClick={() => setShowDebugModal(false)}
                className="p-1.5 text-gray-400 hover:text-white hover:bg-[#3d1a33] rounded-full transition-colors cursor-pointer"
              >
                <X size={18} />
              </button>
            </div>

            {/* Debug Modal Content */}
            <div className="flex-1 overflow-y-auto p-4 sm:p-5 space-y-4 text-xs custom-scrollbar">
              {!debugLogData ? (
                <div className="p-8 text-center text-gray-400 space-y-2">
                  <p className="text-sm font-semibold">Belum ada aktivitas pencarian memori yang terekam.</p>
                  <p className="text-xs text-gray-500">Kirim sebuah pesan di obrolan terlebih dahulu untuk melihat hasil hybrid search BM25 + Vector.</p>
                </div>
              ) : (
                <>
                  {/* Meta Overview & Per-Turn Token Budget Breakdown */}
                  <div className="space-y-3 bg-[#150a12] p-4 rounded-xl border border-[#3d1a32]">
                    <div className="flex items-center justify-between border-b border-[#3d1a32]/60 pb-2">
                      <div className="flex items-center gap-2">
                        <Layers size={16} className="text-pink-400" />
                        <span className="text-xs font-bold text-gray-200 uppercase tracking-wider">
                          Alokasi Budget Token Per-Turn (Smart Memory Engine)
                        </span>
                      </div>
                      <span className="font-mono text-[11px] text-gray-400">
                        {new Date(debugLogData.timestamp).toLocaleTimeString()} • Sesi: {debugLogData.sessionId}
                      </span>
                    </div>

                    {/* Budget Overview Cards */}
                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 pt-1">
                      <div className="bg-[#24131d] p-2.5 rounded-lg border border-[#4d283c]">
                        <span className="text-[10px] uppercase text-gray-400 font-semibold block">Slider Value</span>
                        <span className="text-sm font-mono font-bold text-pink-400">
                          {debugLogData.sliderValue ? `${debugLogData.sliderValue.toLocaleString()} tok` : "1,000,000"}
                        </span>
                      </div>
                      <div className="bg-[#24131d] p-2.5 rounded-lg border border-[#4d283c]">
                        <span className="text-[10px] uppercase text-gray-400 font-semibold block">Output Reserved</span>
                        <span className="text-sm font-mono font-bold text-amber-300">
                          {debugLogData.outputTokensReserved ? `${debugLogData.outputTokensReserved.toLocaleString()} tok` : "4,096"}
                        </span>
                      </div>
                      <div className="bg-[#24131d] p-2.5 rounded-lg border border-[#4d283c]">
                        <span className="text-[10px] uppercase text-gray-400 font-semibold block">Usable Budget</span>
                        <span className="text-sm font-mono font-bold text-emerald-400">
                          {debugLogData.usableBudget ? `${debugLogData.usableBudget.toLocaleString()} tok` : "-"}
                        </span>
                      </div>
                      <div className="bg-[#24131d] p-2.5 rounded-lg border border-[#4d283c]">
                        <span className="text-[10px] uppercase text-gray-400 font-semibold block">Chunks Masuk</span>
                        <span className="text-sm font-mono font-bold text-purple-300">
                          {debugLogData.chunksIncludedCount ?? 0} / {debugLogData.totalChunksInLorebook ?? 0} Chunks
                        </span>
                      </div>
                    </div>

                    {/* Section Token Usage Breakdown */}
                    {debugLogData.tokensUsed && (
                      <div className="space-y-2 bg-[#1f0f1a] p-3 rounded-lg border border-[#481e39]">
                        <div className="flex justify-between items-center text-[11px]">
                          <span className="text-gray-300 font-semibold">Penggunaan Token Tiap Bagian:</span>
                          <span className="font-mono font-bold text-pink-300">
                            Total: {debugLogData.tokensUsed.total?.toLocaleString()} / {debugLogData.usableBudget?.toLocaleString()} tokens
                          </span>
                        </div>
                        <div className="grid grid-cols-2 sm:grid-cols-5 gap-2 text-[11px] font-mono">
                          <div className="bg-[#150a12] p-1.5 rounded border border-[#3d1a32] text-center">
                            <span className="text-[9px] uppercase text-gray-400 block font-sans">System Prompt</span>
                            <span className="text-gray-200 font-bold">{debugLogData.tokensUsed.system?.toLocaleString()} tok</span>
                          </div>
                          <div className="bg-[#150a12] p-1.5 rounded border border-[#3d1a32] text-center">
                            <span className="text-[9px] uppercase text-gray-400 block font-sans">Pinned Essentials</span>
                            <span className="text-gray-200 font-bold">{debugLogData.tokensUsed.pinned?.toLocaleString()} tok</span>
                          </div>
                          <div className="bg-[#150a12] p-1.5 rounded border border-[#3d1a32] text-center">
                            <span className="text-[9px] uppercase text-gray-400 block font-sans">Pesan Baru User</span>
                            <span className="text-gray-200 font-bold">{debugLogData.tokensUsed.newMessage?.toLocaleString()} tok</span>
                          </div>
                          <div className="bg-[#150a12] p-1.5 rounded border border-[#3d1a32] text-center">
                            <span className="text-[9px] uppercase text-gray-400 block font-sans">Recent Chat</span>
                            <span className="text-blue-300 font-bold">{debugLogData.tokensUsed.recentChat?.toLocaleString()} tok</span>
                          </div>
                          <div className="bg-[#150a12] p-1.5 rounded border border-[#3d1a32] text-center col-span-2 sm:col-span-1">
                            <span className="text-[9px] uppercase text-gray-400 block font-sans">Memori Lorebook</span>
                            <span className="text-purple-300 font-bold">{debugLogData.tokensUsed.memories?.toLocaleString()} tok</span>
                          </div>
                        </div>

                        {/* Visual Progress Bar */}
                        {debugLogData.usableBudget > 0 && (
                          <div className="w-full bg-[#150a12] rounded-full h-2 overflow-hidden flex border border-[#3d1a32]">
                            <div 
                              style={{ width: `${Math.min(100, ((debugLogData.tokensUsed.system + debugLogData.tokensUsed.pinned + debugLogData.tokensUsed.newMessage) / debugLogData.usableBudget) * 100)}%` }}
                              className="bg-gray-400"
                              title="Mandatory"
                            />
                            <div 
                              style={{ width: `${Math.min(100, (debugLogData.tokensUsed.recentChat / debugLogData.usableBudget) * 100)}%` }}
                              className="bg-blue-500"
                              title="Recent Chat"
                            />
                            <div 
                              style={{ width: `${Math.min(100, (debugLogData.tokensUsed.memories / debugLogData.usableBudget) * 100)}%` }}
                              className="bg-purple-500"
                              title="Retrieved Memories"
                            />
                          </div>
                        )}
                      </div>
                    )}

                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 pt-1 text-[11px]">
                      <div>
                        <span className="text-[10px] uppercase text-gray-500 font-semibold block">Model Embedding</span>
                        <span className="font-mono text-pink-300">{debugLogData.embeddingModel}</span>
                      </div>
                      <div>
                        <span className="text-[10px] uppercase text-gray-500 font-semibold block">Status Pencarian Vektor</span>
                        <span className={cn(
                          "font-semibold font-mono",
                          debugLogData.vectorSearchStatus === "success" ? "text-emerald-400" : "text-amber-400"
                        )}>
                          {debugLogData.vectorSearchStatus} {debugLogData.vectorSearchError ? `(${debugLogData.vectorSearchError})` : ""}
                        </span>
                      </div>
                      <div className="sm:col-span-2">
                        <span className="text-[10px] uppercase text-gray-500 font-semibold block">Kueri Pencarian Gabungan (Latest Message + 1-2 Preceding)</span>
                        <span className="font-semibold text-gray-100 italic whitespace-pre-wrap block bg-[#200e1b] p-2 rounded border border-[#3d1a32]">
                          "{debugLogData.rawUserQuery || '-'}"
                        </span>
                      </div>
                    </div>
                  </div>

                  {/* 1. BM25 Top Results */}
                  <div className="space-y-2">
                    <div className="flex items-center justify-between">
                      <h4 className="font-bold text-gray-200 flex items-center gap-1.5">
                        <span className="w-2 h-2 rounded-full bg-blue-400"></span>
                        <span>Hasil Top BM25 (Pencarian Kata Kunci, Entitas & Relasi Waktu)</span>
                      </h4>
                      <span className="text-[10px] text-gray-400 font-mono">{debugLogData.bm25TopResults?.length || 0} kandidat</span>
                    </div>
                    <div className="bg-[#150a12] rounded-xl border border-[#3d1a32] overflow-hidden">
                      {(!debugLogData.bm25TopResults || debugLogData.bm25TopResults.length === 0) ? (
                        <p className="p-3 text-gray-500 text-center">Tidak ada kandidat BM25</p>
                      ) : (
                        <div className="divide-y divide-[#2a1324] max-h-48 overflow-y-auto custom-scrollbar">
                          {debugLogData.bm25TopResults.map((item: any) => (
                            <div key={item.chunkId} className="p-2.5 hover:bg-[#200e1c] flex items-start justify-between gap-3">
                              <div className="space-y-0.5 min-w-0 flex-1">
                                <div className="flex items-center gap-2">
                                  <span className="font-mono text-blue-400 font-bold">#{item.rank}</span>
                                  <span className="font-semibold text-gray-200 truncate">{item.title}</span>
                                </div>
                                <p className="text-[11px] text-gray-400 truncate">{item.preview}</p>
                              </div>
                              <span className="font-mono text-blue-300 font-bold bg-blue-950/60 px-2 py-0.5 rounded border border-blue-800/40 shrink-0">
                                Skor: {item.score}
                              </span>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  </div>

                  {/* 2. Vector Top Results */}
                  <div className="space-y-2">
                    <div className="flex items-center justify-between">
                      <h4 className="font-bold text-gray-200 flex items-center gap-1.5">
                        <span className="w-2 h-2 rounded-full bg-pink-400"></span>
                        <span>Hasil Top Vektor (Kemiripan Semantik / Cosine Dot Product)</span>
                      </h4>
                      <span className="text-[10px] text-gray-400 font-mono">{debugLogData.vectorTopResults?.length || 0} kandidat</span>
                    </div>
                    <div className="bg-[#150a12] rounded-xl border border-[#3d1a32] overflow-hidden">
                      {(!debugLogData.vectorTopResults || debugLogData.vectorTopResults.length === 0) ? (
                        <p className="p-3 text-gray-500 text-center">
                          {debugLogData.vectorSearchStatus === "fallback_bm25_only" || debugLogData.vectorSearchStatus === "no_api_key"
                            ? "Vektor tidak aktif (Berjalan pada fallback BM25 murni)"
                            : "Tidak ada kandidat vektor"}
                        </p>
                      ) : (
                        <div className="divide-y divide-[#2a1324] max-h-48 overflow-y-auto custom-scrollbar">
                          {debugLogData.vectorTopResults.map((item: any) => (
                            <div key={item.chunkId} className="p-2.5 hover:bg-[#200e1c] flex items-start justify-between gap-3">
                              <div className="space-y-0.5 min-w-0 flex-1">
                                <div className="flex items-center gap-2">
                                  <span className="font-mono text-pink-400 font-bold">#{item.rank}</span>
                                  <span className="font-semibold text-gray-200 truncate">{item.title}</span>
                                </div>
                                <p className="text-[11px] text-gray-400 truncate">{item.preview}</p>
                              </div>
                              <span className="font-mono text-pink-300 font-bold bg-pink-950/60 px-2 py-0.5 rounded border border-pink-800/40 shrink-0">
                                Sim: {item.similarity}
                              </span>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  </div>

                  {/* 3. Final Merged RRF Ranking */}
                  <div className="space-y-2">
                    <div className="flex items-center justify-between">
                      <h4 className="font-bold text-gray-200 flex items-center gap-1.5">
                        <span className="w-2 h-2 rounded-full bg-emerald-400"></span>
                        <span>Peringkat Akhir Hasil Penggabungan (Reciprocal Rank Fusion ➔ Prompt)</span>
                      </h4>
                      <span className="text-[10px] text-emerald-400 font-mono font-bold">
                        {debugLogData.finalMergedResults?.filter((r: any) => r.isIncluded !== false).length || debugLogData.chunksIncludedCount || 0} Chunks Terpilih
                      </span>
                    </div>
                    <div className="bg-[#150a12] rounded-xl border border-[#3d1a32] overflow-hidden">
                      {(!debugLogData.finalMergedResults || debugLogData.finalMergedResults.length === 0) ? (
                        <p className="p-3 text-gray-500 text-center">Tidak ada entri memori yang diproses</p>
                      ) : (
                        <div className="divide-y divide-[#2a1324] max-h-64 overflow-y-auto custom-scrollbar">
                          {debugLogData.finalMergedResults.map((item: any) => {
                            const isIncluded = item.isIncluded ?? true;
                            return (
                              <div key={item.chunkId} className={cn(
                                "p-3 space-y-1.5 transition-colors",
                                isIncluded ? "hover:bg-[#200e1c] bg-[#1a0c16]/50" : "opacity-60 hover:opacity-90 bg-black/20"
                              )}>
                                <div className="flex items-center justify-between gap-2 flex-wrap">
                                  <div className="flex items-center gap-2 min-w-0">
                                    <span className="font-mono text-emerald-400 font-bold">#{item.finalRank || item.mergedRank}</span>
                                    {item.subject && (
                                      <span className="text-[10px] font-semibold px-1.5 py-0.5 rounded bg-pink-950/80 text-pink-300 border border-pink-700/40">
                                        {item.subject}
                                      </span>
                                    )}
                                    <span className="font-bold text-gray-100 truncate">{item.title}</span>
                                  </div>
                                  <div className="flex items-center gap-2 font-mono text-[11px] shrink-0">
                                    {isIncluded ? (
                                      <span className="bg-emerald-950/80 text-emerald-300 border border-emerald-700/60 px-2 py-0.5 rounded text-[10px] font-bold">
                                        ✓ Masuk Prompt ({item.tokens || 0} tok)
                                      </span>
                                    ) : (
                                      <span className="bg-gray-800/80 text-gray-400 border border-gray-700 px-2 py-0.5 rounded text-[10px]">
                                        Di Luar Budget ({item.tokens || 0} tok)
                                      </span>
                                    )}
                                    <span className="text-gray-400 bg-[#251020] px-1.5 py-0.5 rounded border border-[#481e3a]">
                                      RRF: {item.rrfScore}
                                    </span>
                                  </div>
                                </div>
                                <p className="text-[11px] text-gray-300 leading-relaxed bg-[#1b0c17] p-2 rounded border border-[#38162e]">
                                  {item.preview}
                                </p>
                              </div>
                            );
                          })}
                        </div>
                      )}
                    </div>
                  </div>
                </>
              )}
            </div>

            {/* Debug Modal Footer */}
            <div className="bg-[#2a1324] border-t border-[#4d233e] px-5 py-2.5 flex justify-end">
              <button
                type="button"
                onClick={() => setShowDebugModal(false)}
                className="px-4 py-1.5 bg-[#3d1a33] hover:bg-[#4d2141] text-gray-200 rounded-xl text-xs font-semibold transition-colors cursor-pointer"
              >
                Tutup
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
