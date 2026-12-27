/**
 * Cross-device Export and Import utilities for Settings, AI Usage Statistics,
 * and Full Backups.
 */
import { GeminiSettings } from "./gemini";

export function downloadJsonFile(filename: string, data: any): void {
  try {
    const jsonString = JSON.stringify(data, null, 2);
    const blob = new Blob([jsonString], { type: "application/json;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.style.display = "none";
    document.body.appendChild(a);
    a.click();
    setTimeout(() => {
      try {
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
      } catch (_) {}
    }, 300);
  } catch (err) {
    console.error("Gagal mendownload file JSON:", err);
    throw new Error("Gagal mengunduh file JSON: " + (err instanceof Error ? err.message : String(err)));
  }
}

/**
 * High-performance, crash-proof bundle downloader for sessions with large vector embeddings and chat histories.
 * Uses compact JSON (no null, 2 expansion on millions of array floats) to eliminate V8 string limits and OOM tab crashes.
 */
export function downloadJsonBundle(filename: string, data: any): void {
  const cleanFilename = (filename || "chat_bundle.json")
    .replace(/[/\\?%*:|"<>]/g, '_')
    .trim();

  try {
    const jsonString = JSON.stringify(data);
    const blob = new Blob([jsonString], { type: "application/json;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = cleanFilename;
    a.style.display = "none";
    document.body.appendChild(a);
    a.click();
    setTimeout(() => {
      try {
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
      } catch (_) {}
    }, 500);
  } catch (err: any) {
    console.warn("Primary JSON stringify failed, attempting resilient fallback without audio cache...", err);
    try {
      // Safe fallback: clone shallowly and remove massive cachedAudios
      const safeData = { ...data };
      if (safeData.cachedAudios) {
        delete safeData.cachedAudios;
      }
      const jsonString = JSON.stringify(safeData);
      const blob = new Blob([jsonString], { type: "application/json;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = cleanFilename;
      a.style.display = "none";
      document.body.appendChild(a);
      a.click();
      setTimeout(() => {
        try {
          document.body.removeChild(a);
          URL.revokeObjectURL(url);
        } catch (_) {}
      }, 500);
    } catch (fallbackErr: any) {
      console.error("Gagal mendownload bundel JSON:", fallbackErr);
      throw new Error("Gagal mengunduh bundel JSON: " + (fallbackErr instanceof Error ? fallbackErr.message : String(fallbackErr)));
    }
  }
}

/**
 * Export Settings to a downloadable JSON file
 */
export function exportSettingsFile(settings: GeminiSettings, includeApiKeys: boolean = true): void {
  const dateStr = new Date().toISOString().slice(0, 10);
  const settingsToExport = { ...settings };
  if (!includeApiKeys) {
    delete settingsToExport.apiKey;
    delete settingsToExport.openRouterApiKey;
  }
  const payload = {
    app: "TavernGeminiRoleplay",
    type: "settings_backup",
    exportedAt: new Date().toISOString(),
    version: 2,
    includeApiKeys,
    settings: settingsToExport
  };
  downloadJsonFile(`Tavern_Settings_${dateStr}.json`, payload);
}

/**
 * Export AI Usage Statistics to a downloadable JSON file
 */
export function exportStatsFile(tokenStatsLogs: any[]): void {
  const dateStr = new Date().toISOString().slice(0, 10);
  const totalPromptTokens = tokenStatsLogs.reduce((acc, l) => acc + (Number(l.promptTokens) || 0), 0);
  const totalCandidateTokens = tokenStatsLogs.reduce((acc, l) => acc + (Number(l.candidatesTokens) || 0), 0);
  const payload = {
    app: "TavernGeminiRoleplay",
    type: "ai_stats_backup",
    exportedAt: new Date().toISOString(),
    version: 2,
    metricsSummary: {
      totalRecords: tokenStatsLogs.length,
      totalPromptTokens,
      totalCandidateTokens,
      totalTokens: totalPromptTokens + totalCandidateTokens
    },
    tokenStatsLogs
  };
  downloadJsonFile(`Tavern_AI_Stats_${dateStr}.json`, payload);
}

/**
 * Export Full Backup (Sessions, Settings, and Statistics)
 */
export function exportFullBackupFile(sessions: any[], settings: GeminiSettings, tokenStatsLogs: any[]): void {
  const dateStr = new Date().toISOString().slice(0, 10);
  const payload = {
    app: "TavernGeminiRoleplay",
    type: "full_backup",
    exportedAt: new Date().toISOString(),
    version: 2,
    totalSessions: sessions.length,
    totalStatsRecords: tokenStatsLogs.length,
    sessions,
    settings,
    tokenStatsLogs
  };
  downloadJsonFile(`Tavern_FullBackup_${dateStr}.json`, payload);
}

/**
 * Parse & Validate imported Settings
 */
export function parseImportedSettings(jsonText: string): GeminiSettings {
  const data = JSON.parse(jsonText);
  const incoming = data.settings || (data.model ? data : null);
  if (!incoming || typeof incoming !== "object") {
    throw new Error("Format file pengaturan tidak valid. File harus berisi objek pengaturan aplikasi.");
  }
  return incoming as GeminiSettings;
}

/**
 * Parse & Validate imported Statistics
 */
export function parseImportedStats(jsonText: string): any[] {
  const data = JSON.parse(jsonText);
  let logs: any[] = [];
  if (Array.isArray(data)) {
    logs = data;
  } else if (Array.isArray(data.tokenStatsLogs)) {
    logs = data.tokenStatsLogs;
  } else if (Array.isArray(data.logs)) {
    logs = data.logs;
  } else {
    throw new Error("Format file statistik tidak valid. Tidak ditemukan data array tokenStatsLogs.");
  }
  return logs;
}

/**
 * Parse & Validate Full Backup
 */
export function parseImportedFullBackup(jsonText: string): {
  sessions?: any[];
  settings?: GeminiSettings;
  tokenStatsLogs?: any[];
} {
  const data = JSON.parse(jsonText);
  if (!data || typeof data !== "object") {
    throw new Error("Format file cadangan tidak valid.");
  }
  return {
    sessions: Array.isArray(data.sessions) ? data.sessions : undefined,
    settings: data.settings && typeof data.settings === "object" ? data.settings : undefined,
    tokenStatsLogs: Array.isArray(data.tokenStatsLogs) ? data.tokenStatsLogs : undefined
  };
}
