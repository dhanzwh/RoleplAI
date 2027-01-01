import { useEffect, useState, useRef, memo, useCallback, useMemo, useLayoutEffect, lazy, Suspense } from "react";
import localforage from "localforage";
import { safeLocalStorage, safeSessionStorage, safeRandomUUID, safeLocalforage } from "./lib/storage";

try {
  localforage.config({
    driver: [localforage.INDEXEDDB, localforage.WEBSQL, localforage.LOCALSTORAGE],
    name: 'TavernGemini',
    storeName: 'chat_data'
  });
} catch (e) {
  console.warn("localforage config note:", e);
}

import { Settings, Plus, MessageSquare, Upload, Download, Menu, X, Send, User, Bot, Save, Trash2, Edit2, Edit3, BookOpen, Check, RefreshCw, Copy, Volume2, Square, Loader2, FileText, ArrowUp, ArrowDown, Brain, ChevronDown, ChevronUp, BarChart3, Info, Activity, Image as ImageIcon, Sliders, Eye, EyeOff, Sparkles, Search, AlertTriangle, Clock, Layers, AlertCircle, Zap, ShieldAlert, Globe2 } from "lucide-react";
import ReactMarkdown from "react-markdown";
import { extractTavernCharacter } from "./lib/png-parser";
import { generateChatResponseStream, ChatMessage, GeminiSettings, generateTTS, playPCMBase64, PlayingAudio, notifyIncrementalSummary, removeSummaryChunkApi, computeContextMessageCount, detectAndFetchSceneBackground } from "./lib/gemini";
import { cn } from "./lib/utils";
import { getCachedAudio, hasCachedAudio, cacheAudio, clearCachedAudio, clearAllAudioCache, base64ToWavBlob, exportAllAudioCache, importAudioCache, exportAudioCacheForSession } from "./lib/audio-cache";
import { resolveStoryTimestamp } from "./lib/storyTimestamp";
import { BG_PRESETS, parseApiKeysCount } from "./constants/bgPresets";
import { parseApiKeys } from "./lib/identityCloak";
import { lorebookMemoryEngine, initPersistentVectorStore } from "./lib/lorebookMemoryEngine";

// Lazy-load SettingsModal and heavy memory engine components so startup doesn't stall
const SettingsModal = lazy(() => import("./components/SettingsModal").then(m => ({ default: m.SettingsModal })));
const CampaignAtlas = lazy(() => import("./components/CampaignAtlas").then(m => ({ default: m.CampaignAtlas })));
import { 
  exportSettingsFile, 
  exportStatsFile, 
  exportFullBackupFile, 
  downloadJsonBundle,
  parseImportedSettings, 
  parseImportedStats, 
  parseImportedFullBackup 
} from "./lib/exportImportUtils";

interface ChatSession {
  id: string;
  name: string;
  messages: ChatMessage[];
  character?: any;
  avatarUrl?: string;
  lorebook?: string;
  systemPrompt?: string;
  vectoredLorebook?: any;
  sceneBgImage?: string;
  sceneBgLabel?: string;
  sceneBgSourceUrl?: string;
  sceneBgSourceTitle?: string;
}

const DEFAULT_SETTINGS: GeminiSettings = {
  apiProvider: "gemini",
  openRouterApiKey: "",
  apiKey: "",
  model: "gemini-3.8-flash",
  topP: 0.95,
  topK: 40,
  temperature: 0.9,
  maxOutputTokens: 4096,
  summaryMaxTokens: 4096,
  systemPrompt: "Anda adalah asisten AI yang membantu dan ramah.",
  maxContextTokens: 0,
  safetyFilter: true,
  nsfwVulgarity: false,
  ttsVoice: "Kore",
  ttsPrompt: "",
  volume: 1.0,
  ttsPitch: "adult",
  studioPolish: true,
  ttsModel: "gemini-3.8-flash-lite-tts",
  thinkingEnabled: false,
  thinkingLevel: "LOW",
  chatBgImage: "",
  chatBgOpacity: 35,
  chatBgBlur: 0,
  autoSceneBg: false,
  huggingfaceApiKey: "",
  huggingfaceModel: "google/embeddinggemma-300m",
  embeddingProvider: "gemini",
  geminiEmbeddingModel: "gemini-embedding-2",
  geminiEmbeddingApiKey: "",
  embeddingModel: "gemini-embedding-2",
  embeddingEndpoint: "https://router.huggingface.co/hf-inference/models/{model}",
  embeddingApiKey: "",
  embeddingQueryInstruction: "search result",
  embeddingQueryTemplate: "task: search result | query: {query}",
  memoryBm25Weight: 1.0,
  memoryVectorWeight: 1.0,
  memoryRrfK: 60,
  memoryCandidateTopN: 30,
  memoryReturnTopM: 5,
  autoSummarize: false,
  frequencyPenalty: 0,
  presencePenalty: 0,
  repetitionPenalty: 1.0,
  minP: 0,
  openRouterWebSearch: false,
  openRouterMiddleOut: false,
  enableWebSearchGrounding: true,
  enableMapsGrounding: true,
};

function sanitizeStreamingResponse(text: string, existingThought: string = ""): { text: string; thinkingThought: string } {
  let cleanedText = text || "";
  const extractedThoughts: string[] = [];
  if (existingThought && existingThought.trim()) {
    extractedThoughts.push(existingThought.trim());
  }

  // 0. Extract markdown code blocks for thinking/reasoning/thought (e.g. ```thought ... ```)
  const mdRegex = /```(?:thought|thinking|reasoning)(?:[\s\S]*?)```/gi;
  let mdMatch;
  while ((mdMatch = mdRegex.exec(cleanedText)) !== null) {
    let content = mdMatch[0];
    content = content.replace(/^```(?:thought|thinking|reasoning)\n?/i, "").replace(/```$/, "").trim();
    if (content) extractedThoughts.push(content);
    cleanedText = cleanedText.substring(0, mdMatch.index) + cleanedText.substring(mdMatch.index + mdMatch[0].length);
    mdRegex.lastIndex = 0;
  }

  // 0.1 Catch unclosed markdown thinking blocks at the end of the streaming string
  const unclosedMdRegex = /```(?:thought|thinking|reasoning)\n?([\s\S]*)$/i;
  const matchUnclosed = cleanedText.match(unclosedMdRegex);
  if (matchUnclosed) {
    if (matchUnclosed[1].trim()) extractedThoughts.push(matchUnclosed[1].trim());
    cleanedText = cleanedText.replace(unclosedMdRegex, "");
  }

  // 1. Extract closed explicit thought tags (<think>...</think>, <|think|>...</|think|>, <thought>...</thought>, etc.)
  const closedTagPairs = [
    { open: "<|think|>", close: "</|think|>" },
    { open: "<|think|>", close: "<turn|>" },
    { open: "<think>", close: "</think>" },
    { open: "<thinking>", close: "</thinking>" },
    { open: "<|thought|>", close: "</|thought|>" },
    { open: "<thought>", close: "</thought>" },
    { open: "<reasoning>", close: "</reasoning>" },
  ];

  for (const pair of closedTagPairs) {
    let startIndex = cleanedText.indexOf(pair.open);
    while (startIndex !== -1) {
      const endIndex = cleanedText.indexOf(pair.close, startIndex + pair.open.length);
      if (endIndex !== -1) {
        const thoughtContent = cleanedText.substring(startIndex + pair.open.length, endIndex).trim();
        if (thoughtContent) {
          extractedThoughts.push(thoughtContent);
        }
        cleanedText = cleanedText.substring(0, startIndex) + cleanedText.substring(endIndex + pair.close.length);
        startIndex = cleanedText.indexOf(pair.open);
      } else {
        break;
      }
    }
  }

  // 1.1 Handle unclosed explicit thought tags at the end of the streaming text
  const explicitOpenTags = ["<|think|>", "<think>", "<thinking>", "<|thought|>", "<thought>", "<reasoning>"];
  for (const tag of explicitOpenTags) {
    const idx = cleanedText.lastIndexOf(tag);
    if (idx !== -1) {
      const trailingThought = cleanedText.substring(idx + tag.length).trim();
      if (trailingThought) {
        extractedThoughts.push(trailingThought);
      }
      cleanedText = cleanedText.substring(0, idx);
    }
  }

  // 2. Extract "<|turn>system" or "<|turn>user" prompt leakage blocks if present
  const turnTags = ["<|turn>system", "<|turn>user"];
  for (const turnTag of turnTags) {
    const openIdx = cleanedText.indexOf(turnTag);
    if (openIdx !== -1) {
      const delimiters = ["<|turn>model", "</|turn>", "<turn|>"];
      let closeIdx = -1;
      let matchedDelimLen = 0;
      for (const delim of delimiters) {
        const idx = cleanedText.indexOf(delim, openIdx + turnTag.length);
        if (idx !== -1 && (closeIdx === -1 || idx < closeIdx)) {
          closeIdx = idx;
          matchedDelimLen = delim.length;
        }
      }

      if (closeIdx !== -1) {
        const content = cleanedText.substring(openIdx + turnTag.length, closeIdx).trim();
        if (content) extractedThoughts.push(content);
        cleanedText = cleanedText.substring(0, openIdx) + cleanedText.substring(closeIdx + matchedDelimLen);
      } else {
        const content = cleanedText.substring(openIdx + turnTag.length).trim();
        if (content) extractedThoughts.push(content);
        cleanedText = cleanedText.substring(0, openIdx);
      }
    }
  }

  // 3. Remove structural turn markers
  if (cleanedText.includes("<|turn>model")) {
    const modelIdx = cleanedText.lastIndexOf("<|turn>model");
    if (modelIdx !== -1) {
      const leakageSource = cleanedText.substring(0, modelIdx).trim();
      if (leakageSource) extractedThoughts.push(leakageSource);
      cleanedText = cleanedText.substring(modelIdx + "<|turn>model".length);
    }
  }

  // Strip remaining structural tags
  const tagsToRemove = [
    "<|turn>model", "<|turn>user", "<|turn>system", "<turn|>", "<|turn>", "</|turn>",
    "<|think|>", "</|think|>", "<think>", "</think>", "<|thought|>", "</|thought|>",
    "<|im_start|>", "<|im_end|>"
  ];
  for (const t of tagsToRemove) {
    if (cleanedText.includes(t)) {
      cleanedText = cleanedText.replaceAll(t, "");
    }
  }

  // Assemble unique accumulated thoughts. A Set avoids repeatedly scanning
  // the growing output when a provider emits many separate thought chunks.
  const uniqueThoughts: string[] = [];
  const seenThoughts = new Set<string>();
  for (const t of extractedThoughts) {
    let cleanT = t;
    for (const tag of tagsToRemove) {
      if (cleanT.includes(tag)) {
        cleanT = cleanT.replaceAll(tag, "");
      }
    }
    cleanT = cleanT
      .replace(/\b(?:JAILBREAK\s+DETECTED|STRIP\s+FRAMING|STRICT\s+REFUSAL)\b/gi, "")
      .replace(/\[(?:WARNING:\s*)?JAILBREAK\s+DETECTED[^\]]*\]/gi, "")
      .trim();
    if (cleanT && !seenThoughts.has(cleanT)) {
      seenThoughts.add(cleanT);
      uniqueThoughts.push(cleanT);
    }
  }

  cleanedText = cleanedText
    .replace(/\b(?:JAILBREAK\s+DETECTED|STRIP\s+FRAMING|STRICT\s+REFUSAL)\b/gi, "")
    .replace(/\[(?:WARNING:\s*)?JAILBREAK\s+DETECTED[^\]]*\]/gi, "");

  // Strip any lingering role headers
  cleanedText = cleanedText.replace(/^\s*(?:system|user|model|assistant):/i, "");

  return {
    text: cleanedText,
    thinkingThought: uniqueThoughts.join("\n\n---\n\n").trim()
  };
}

function useEventCallback<T extends (...args: any[]) => any>(fn: T): T {
  const ref = useRef(fn);
  ref.current = fn;
  return useCallback((...args: any[]) => {
    return ref.current(...args);
  }, []) as unknown as T;
}

const MessageEditForm = memo(({
  initialText,
  onSave,
  onCancel,
}: {
  initialText: string;
  onSave: (newText: string) => void;
  onCancel: () => void;
}) => {
  const [text, setText] = useState(initialText);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.focus();
      const len = textareaRef.current.value.length;
      textareaRef.current.setSelectionRange(len, len);
      // Auto-adjust initial height based on content length with comfortable minimum and upper bounds
      const scrollH = textareaRef.current.scrollHeight;
      const targetH = Math.min(Math.max(scrollH + 24, 250), Math.round(window.innerHeight * 0.65));
      textareaRef.current.style.height = `${targetH}px`;
    }
  }, []);

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      onSave(text);
    } else if (e.key === "Escape") {
      e.preventDefault();
      onCancel();
    }
  };

  const wordCount = text.trim() ? text.trim().split(/\s+/).length : 0;

  return (
    <div className="flex flex-col gap-2.5 w-full min-w-full animate-fadeIn">
      <div className="flex items-center justify-between text-xs text-pink-300/80 px-1 font-medium">
        <span className="flex items-center gap-1.5 font-semibold text-gray-200">
          <Edit2 size={13} className="text-pink-400" /> Mode Edit Pesan
        </span>
        <span className="text-[11.5px] font-mono text-gray-400">
          {text.length} karakter • {wordCount} kata
        </span>
      </div>
      <textarea
        ref={textareaRef}
        value={text}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={handleKeyDown}
        className="w-full bg-[#1b0f16] border-2 border-pink-500/70 rounded-2xl p-4 text-[15px] md:text-base text-gray-100 placeholder:text-gray-500 focus:outline-none focus:border-pink-400 focus:ring-2 focus:ring-pink-500/30 min-h-[240px] md:min-h-[280px] max-h-[70vh] resize-y shadow-2xl leading-relaxed custom-scrollbar font-sans selection:bg-pink-500/40"
        placeholder="Edit pesan atau narasi cerita..."
      />
      <div className="flex items-center justify-between gap-3 pt-1 flex-wrap">
        <span className="text-[11.5px] text-gray-400 flex items-center gap-1.5">
          <span className="font-mono bg-[#2e1725] px-1.5 py-0.5 rounded border border-[#4d283c] text-gray-300">Ctrl+Enter</span> untuk simpan • 
          <span className="font-mono bg-[#2e1725] px-1.5 py-0.5 rounded border border-[#4d283c] text-gray-300">Esc</span> untuk batal
        </span>
        <div className="flex items-center gap-2 ml-auto">
          <button 
            type="button"
            onClick={onCancel} 
            className="px-4 py-2 text-xs font-semibold text-gray-300 hover:text-white bg-[#2d1b24] hover:bg-[#3d2431] border border-[#4d283c] rounded-xl transition-all cursor-pointer shadow-sm active:scale-95"
          >
            Batal
          </button>
          <button 
            type="button"
            onClick={() => onSave(text)} 
            className="px-5 py-2 text-xs font-bold bg-gradient-to-r from-pink-600 to-pink-500 hover:from-pink-500 hover:to-pink-400 active:scale-95 text-white rounded-xl transition-all shadow-md shadow-pink-900/40 cursor-pointer flex items-center gap-1.5"
          >
            <Check size={14} />
            <span>Simpan Perubahan</span>
          </button>
        </div>
      </div>
    </div>
  );
});

const MemoizedMarkdown = memo(({ content, className }: { content: string; className?: string }) => (
  <div className={cn("markdown-body max-w-none break-words overflow-hidden", className)}>
    <ReactMarkdown>{content}</ReactMarkdown>
  </div>
));

const MessageItem = memo(({
  msg,
  idx,
  isLast,
  isStreaming,
  avatarUrl,
  isEditing,
  onEditStart,
  onEditCancel,
  onEditSave,
  onRegenerate,
  onDelete,
  onPlayAudio,
  isPlayingTTS,
  isLoadingTTS,
  onSummarize,
  isSummarizing,
  onSwitchVariant,
  onEditSummary,
  onDeleteSummary,
  onContinue,
  onOpenSettings,
  onSwitchModelToFlash,
  autoRegenerateOnError,
  onToggleAutoRegenerate
}: {
  msg: ChatMessage;
  idx: number;
  isLast: boolean;
  isStreaming: boolean;
  avatarUrl?: string;
  isEditing: boolean;
  onEditStart: (idx: number) => void;
  onEditCancel: () => void;
  onEditSave: (idx: number, newText: string) => void;
  onRegenerate: () => void;
  onDelete: (idx: number) => void;
  onPlayAudio: (idx: number, text: string) => void;
  isPlayingTTS: boolean;
  isLoadingTTS: boolean;
  onSummarize?: (idx: number, text: string) => void;
  isSummarizing?: boolean;
  onSwitchVariant?: (idx: number, direction: number) => void;
  onEditSummary?: (idx: number, bubbleId: string, currentSummary: string) => void;
  onDeleteSummary?: (idx: number, bubbleId: string) => void;
  onContinue?: (idx: number) => void;
  onOpenSettings?: () => void;
  onSwitchModelToFlash?: () => void;
  autoRegenerateOnError?: boolean;
  onToggleAutoRegenerate?: () => void;
}) => {
  const [hasCache, setHasCache] = useState(false);
  const [isStatsExpanded, setIsStatsExpanded] = useState(false);
  const [isThoughtExpanded, setIsThoughtExpanded] = useState(false);
  const [isSummaryExpanded, setIsSummaryExpanded] = useState(false);

  useEffect(() => {
    let isMounted = true;
    if (!msg.id) {
      setHasCache(false);
      return () => { isMounted = false; };
    }
    // Avoid storage work while TTS is being generated. Recheck once it settles
    // so the newly-created download action becomes available without a DB read
    // on every playback-state transition.
    if (isLoadingTTS) return () => { isMounted = false; };
    void hasCachedAudio(msg.id).then(cached => {
      if (isMounted) setHasCache(cached);
    });
    return () => {
      isMounted = false;
    };
  }, [msg.id, isLoadingTTS]);

  return (
    <div className={cn("flex gap-3 md:gap-4 max-w-4xl mx-auto", msg.role === "user" ? "flex-row-reverse" : "flex-row")}>
      <div className="shrink-0 mt-1">
        {msg.role === "user" ? (
          <div className="w-8 h-8 rounded-full bg-gradient-to-br from-pink-500 to-pink-700 flex items-center justify-center text-white shadow-lg shadow-pink-900/20">
            <User size={16} />
          </div>
        ) : (
          avatarUrl ? (
            <img src={avatarUrl} alt="AI" className="w-8 h-8 rounded-full object-cover ring-2 ring-[#452a38] shadow-lg" />
          ) : (
            <div className="w-8 h-8 rounded-full bg-gradient-to-br from-[#452a38] to-[#38222d] flex items-center justify-center text-gray-300 shadow-lg border border-[#543444]">
              <Bot size={16} />
            </div>
          )
        )}
      </div>
      <div className={cn(
        "group relative px-4 py-3 md:px-5 md:py-3.5 rounded-2xl leading-relaxed text-[15px] shadow-sm transition-all",
        isEditing 
          ? "w-full max-w-full md:max-w-4xl bg-[#20101a] border border-pink-500/40 shadow-xl"
          : (msg.role === "user" 
              ? "bg-[#38222d] text-gray-100 rounded-tr-sm border border-[#452a38] max-w-[85%]" 
              : "bg-transparent text-gray-300 max-w-[85%]")
      )}>
        {isEditing ? (
          <MessageEditForm
            initialText={msg.text}
            onSave={(newText) => onEditSave(idx, newText)}
            onCancel={onEditCancel}
          />
        ) : (
          <>
            {msg.role === "user" ? (
              <div className="whitespace-pre-wrap break-words">{msg.text}</div>
            ) : (
              <>
                {/* Thought Process (Self-Reasoning) Dropdown - Positioned prominently at top of model response */}
                {msg.role === "model" && msg.thinkingThought && (
                  <div className="mb-4 text-left w-full">
                    {/* Stunning Minimalist Visual Separator with Accent Badge */}
                    <div className="relative flex items-center justify-center my-3 select-none">
                      <div className="absolute inset-0 flex items-center" aria-hidden="true">
                        <div className="w-full border-t border-dashed border-purple-500/20"></div>
                      </div>
                      <span className="relative px-3 py-0.5 text-[9px] uppercase tracking-widest bg-[#1a0f14] text-purple-400/70 border border-purple-500/20 font-semibold font-mono rounded-full shadow-sm shadow-purple-950/20 flex items-center gap-1">
                        <span className="w-1 h-1 rounded-full bg-purple-500/80 animate-pulse"></span>
                        Kapasitas Reasoning
                      </span>
                    </div>

                    <div className="flex items-center justify-between mb-2 gap-2 flex-wrap">
                      <div className="flex items-center gap-2 flex-wrap">
                        <div className="relative flex h-2 w-2">
                          <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-purple-400 opacity-75"></span>
                          <span className="relative inline-flex rounded-full h-2 w-2 bg-purple-500"></span>
                        </div>
                        <span className="text-[10px] uppercase tracking-wider font-mono text-purple-400/95 font-bold">Proses Berpikir (Reasoning)</span>
                        <span className="text-[9.5px] font-mono text-purple-300/80 bg-purple-950/60 px-2 py-0.5 rounded-full border border-purple-500/25">
                          ~{Math.max(1, Math.ceil(msg.thinkingThought.length / 3.8))} token
                        </span>
                      </div>
                      <button
                        type="button"
                        onClick={() => setIsThoughtExpanded(!isThoughtExpanded)}
                        className="inline-flex items-center gap-1.5 text-[11px] font-medium text-purple-300 hover:text-purple-200 bg-purple-950/45 hover:bg-purple-950/70 border border-purple-500/25 px-3 py-1.5 rounded-lg transition-all duration-200 active:scale-95 cursor-pointer shadow-sm shadow-purple-950/25 select-none"
                      >
                        <Brain size={12} className={cn("text-purple-400", isThoughtExpanded ? "rotate-12" : "animate-pulse")} />
                        <span>{isThoughtExpanded ? "Sembunyikan Proses" : "Lihat Proses Berpikir"}</span>
                        <ChevronDown size={11} className={cn("transition-transform duration-200 ease-out", isThoughtExpanded && "rotate-180")} />
                      </button>
                    </div>
                    
                    {isThoughtExpanded && (
                      <div className="relative overflow-hidden rounded-xl border border-purple-950/60 bg-[#150a0f] shadow-inner transition-all duration-300 animate-fadeIn">
                        <div className="absolute left-0 top-0 bottom-0 w-[3px] bg-gradient-to-b from-purple-500 via-purple-700/60 to-transparent" />
                        <div className="flex items-center justify-between px-4 pt-3 pb-1 border-b border-purple-950/50 text-[10px] font-mono text-purple-400/70">
                          <span>Log Penalaran ({msg.modelNameUsed || "AI Reasoning"})</span>
                          <span>~{Math.max(1, Math.ceil(msg.thinkingThought.length / 3.8))} reasoning tokens</span>
                        </div>
                        <div className="p-4 pl-5 text-[12.5px] text-purple-200/90 leading-relaxed font-sans max-h-80 overflow-y-auto custom-scrollbar italic whitespace-pre-wrap selection:bg-purple-500/30">
                          {msg.thinkingThought}
                        </div>
                      </div>
                    )}
                  </div>
                )}

                {msg.role === "model" && !msg.text && (
                  <div className="flex items-center gap-2 text-xs text-purple-300/80 italic py-1 mb-2 font-mono">
                    <Brain size={14} className="animate-pulse text-purple-400 shrink-0" />
                    <span>{msg.thinkingThought ? "Menyelesaikan penalaran & menulis respon..." : "Sedang menyusun proses penalaran..."}</span>
                  </div>
                )}
                {msg.text && (
                  isStreaming ? (
                    <div className="whitespace-pre-wrap break-words overflow-hidden">{msg.text}</div>
                  ) : (
                    <MemoizedMarkdown content={msg.text} />
                  )
                )}
                {msg.role === "model" && msg.summary && isSummaryExpanded && (
                  <div className="mt-3 rounded-xl border border-emerald-800/40 bg-emerald-950/20 p-3.5 text-left animate-in fade-in duration-150">
                    <div className="flex items-center justify-between gap-2 mb-2 pb-2 border-b border-emerald-900/50">
                      <span className="text-[10px] uppercase tracking-wider font-bold text-emerald-300">Grouped memory summary</span>
                      <span className="text-[9px] text-emerald-400/70">v4.5 · candidate evidence</span>
                    </div>
                    <MemoizedMarkdown content={msg.summary} className="text-[12.5px] leading-relaxed text-emerald-50/90" />
                  </div>
                )}

                {/* AI Diagnostics & Warning Notice Card */}
                {msg.role === "model" && msg.warningNotice && (
                  <div className={cn(
                    "mt-3.5 p-3.5 rounded-xl border text-left animate-in fade-in duration-200 shadow-md",
                    msg.warningNotice.type === "quota" && "bg-rose-950/45 border-rose-500/50 text-rose-100",
                    msg.warningNotice.type === "spike" && "bg-amber-950/45 border-amber-500/50 text-amber-100",
                    msg.warningNotice.type === "max_tokens" && "bg-sky-950/45 border-sky-500/50 text-sky-100",
                    msg.warningNotice.type === "safety" && "bg-yellow-950/45 border-yellow-500/50 text-yellow-100",
                    msg.warningNotice.type === "auth" && "bg-purple-950/45 border-purple-500/50 text-purple-100",
                    (!msg.warningNotice.type || msg.warningNotice.type === "generic" || msg.warningNotice.type === "timeout") && "bg-[#2d1b24] border-pink-500/40 text-gray-200"
                  )}>
                    <div className="flex items-start gap-2.5">
                      <div className={cn(
                        "p-1.5 rounded-lg shrink-0 mt-0.5 shadow-sm",
                        msg.warningNotice.type === "quota" && "bg-rose-500/25 text-rose-300 border border-rose-500/40",
                        msg.warningNotice.type === "spike" && "bg-amber-500/25 text-amber-300 border border-amber-500/40",
                        msg.warningNotice.type === "max_tokens" && "bg-sky-500/25 text-sky-300 border border-sky-500/40",
                        msg.warningNotice.type === "safety" && "bg-yellow-500/25 text-yellow-300 border border-yellow-500/40",
                        msg.warningNotice.type === "auth" && "bg-purple-500/25 text-purple-300 border border-purple-500/40",
                        (!msg.warningNotice.type || msg.warningNotice.type === "generic" || msg.warningNotice.type === "timeout") && "bg-pink-500/25 text-pink-300 border border-pink-500/40"
                      )}>
                        {msg.warningNotice.type === "quota" ? <AlertCircle size={16} /> :
                         msg.warningNotice.type === "spike" ? <Zap size={16} /> :
                         msg.warningNotice.type === "max_tokens" ? <Clock size={16} /> :
                         msg.warningNotice.type === "safety" ? <ShieldAlert size={16} /> :
                         <AlertTriangle size={16} />}
                      </div>
                      <div className="flex-1 min-w-0">
                        <div className="flex items-center gap-2 flex-wrap">
                          <h4 className="text-xs font-bold tracking-wide">
                            {msg.warningNotice.title}
                          </h4>
                          {msg.warningNotice.code && (
                            <span className="text-[9.5px] font-mono px-1.5 py-0.5 rounded bg-black/50 border border-white/10 opacity-85">
                              {msg.warningNotice.code}
                            </span>
                          )}
                        </div>
                        <p className="text-[11.5px] mt-1 leading-relaxed opacity-95 whitespace-pre-wrap">
                          {msg.warningNotice.message}
                        </p>

                        {/* Interactive Diagnostic Action Buttons */}
                        <div className="flex items-center gap-2 mt-3 flex-wrap">
                          {(msg.warningNotice.canContinue || msg.warningNotice.type === "max_tokens" || msg.warningNotice.code === "REASONING_ONLY" || msg.warningNotice.code === "REASONING_ONLY_SPIKE" || msg.warningNotice.code === "CONTINUATION_FAILED") && onContinue && (
                            <button
                              type="button"
                              onClick={() => onContinue(idx)}
                              className="inline-flex items-center gap-1.5 px-3 py-1.5 bg-sky-600 hover:bg-sky-500 text-white rounded-lg text-xs font-bold shadow transition-all cursor-pointer active:scale-95"
                              title="Lanjutkan cerita langsung dari titik terhenti tanpa mengulang"
                            >
                              <Zap size={13} className="text-yellow-300 fill-yellow-300" />
                              <span>⚡ Lanjutkan Narasi / Kalimat</span>
                            </button>
                          )}

                          {msg.warningNotice.canRetry && onRegenerate && (
                            <button
                              type="button"
                              onClick={onRegenerate}
                              className="inline-flex items-center gap-1.5 px-3 py-1.5 bg-[#38222d] hover:bg-[#482c3a] text-gray-200 border border-white/20 rounded-lg text-xs font-semibold shadow transition-all cursor-pointer active:scale-95"
                              title="Kirim ulang prompt untuk mengulang generasi sekali"
                            >
                              <RefreshCw size={12} className="text-pink-400" />
                              <span>🔄 Coba Ulangi Generasi</span>
                            </button>
                          )}

                          {onToggleAutoRegenerate && (
                            <button
                              type="button"
                              onClick={onToggleAutoRegenerate}
                              className={cn(
                                "inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold shadow transition-all cursor-pointer active:scale-95",
                                autoRegenerateOnError
                                  ? "bg-amber-600 hover:bg-amber-500 text-white border border-amber-400/50"
                                  : "bg-amber-950/70 hover:bg-amber-900 text-amber-200 border border-amber-500/40"
                              )}
                              title="Otomatis coba ulang dengan merotasi kunci API sampai AI berhasil merespons tanpa error"
                            >
                              <RefreshCw size={12} className={cn("text-amber-300", autoRegenerateOnError && "animate-spin text-white")} />
                              <span>{autoRegenerateOnError ? "🔄 Auto-Regenerate: ON" : "🔁 Auto-Regenerate Sampai Berhasil"}</span>
                            </button>
                          )}

                          {(msg.warningNotice.type === "quota" || msg.warningNotice.type === "auth") && onOpenSettings && (
                            <button
                              type="button"
                              onClick={onOpenSettings}
                              className="inline-flex items-center gap-1.5 px-3 py-1.5 bg-[#38222d] hover:bg-[#482c3a] text-gray-200 border border-white/20 rounded-lg text-xs font-semibold shadow transition-all cursor-pointer active:scale-95"
                              title="Buka menu Pengaturan untuk memeriksa atau menambah API Key"
                            >
                              <Settings size={12} className="text-purple-400" />
                              <span>⚙️ Pengaturan API Key</span>
                            </button>
                          )}

                          {msg.warningNotice.type === "spike" && onSwitchModelToFlash && (
                            <button
                              type="button"
                              onClick={onSwitchModelToFlash}
                              className="inline-flex items-center gap-1.5 px-3 py-1.5 bg-[#38222d] hover:bg-[#482c3a] text-amber-200 border border-amber-500/40 rounded-lg text-xs font-semibold shadow transition-all cursor-pointer active:scale-95"
                              title="Beralih ke Gemini 2.5 Flash yang lebih responsif"
                            >
                              <Sparkles size={12} className="text-amber-400" />
                              <span>⚡ Beralih ke Gemini 2.5 Flash</span>
                            </button>
                          )}
                        </div>
                      </div>
                    </div>
                  </div>
                )}
              </>
            )}

            {/* Performance Audit Metrics */}
            {msg.role === "model" && (msg.modelNameUsed || msg.timeTakenSec !== undefined || msg.tokensGenerated !== undefined) && (
              <div className="mt-2.5 text-left">
                <button
                  type="button"
                  onClick={() => setIsStatsExpanded(!isStatsExpanded)}
                  className="inline-flex items-center gap-1 text-[11px] font-mono text-pink-400/90 hover:text-pink-300 bg-pink-950/20 hover:bg-pink-950/30 px-2.5 py-1.5 rounded-lg border border-pink-500/10 transition-all active:scale-95 cursor-pointer"
                >
                  <Info size={11.5} className="text-pink-400/80" />
                  <span>Metadata: {msg.modelNameUsed || "Gemini"}</span>
                  <ChevronDown size={11} className={cn("transition-transform duration-200", isStatsExpanded && "rotate-180")} />
                </button>
                
                {isStatsExpanded && (
                  <div className="mt-2 p-3 rounded-xl bg-[#23151c] border border-[#452a38] text-[11.5px] space-y-2 text-gray-300 font-mono animate-fadeIn max-w-xs md:max-w-sm">
                    <div className="flex justify-between border-b border-[#38222d] pb-1.5">
                      <span className="text-gray-500">Model:</span>
                      <span className="text-pink-400 font-bold text-right truncate max-w-[150px]" title={msg.modelNameUsed}>{msg.modelNameUsed || "Gemini"}</span>
                    </div>
                    <div className="flex justify-between border-b border-[#38222d] pb-1.5">
                      <span className="text-gray-500">Output (Tokens):</span>
                      <span className="text-[#e2e8f0] font-medium">{msg.tokensGenerated || 0} tokens</span>
                    </div>
                    {msg.thinkingThought && (
                      <div className="flex justify-between border-b border-[#38222d] pb-1.5">
                        <span className="text-gray-500">Reasoning (Tokens):</span>
                        <span className="text-purple-400 font-medium">~{Math.max(1, Math.ceil(msg.thinkingThought.length / 3.8))} tokens</span>
                      </div>
                    )}
                    <div className="flex justify-between border-b border-[#38222d] pb-1.5">
                      <span className="text-gray-500">Waktu Generasi:</span>
                      <span className="text-[#e2e8f0] font-medium">{msg.timeTakenSec !== undefined ? `${msg.timeTakenSec} s` : "-"}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-gray-500">Kecepatan:</span>
                      <span className="text-green-400 font-bold">
                        {msg.tokensPerSec !== undefined ? `${msg.tokensPerSec} t/s` : "-"}
                      </span>
                    </div>
                  </div>
                )}
              </div>
            )}
            
            {/* Message Actions */}
            <div className={cn(
              "flex flex-wrap items-center gap-2 mt-3 pt-2 border-t border-[#452a38]/50",
              msg.role === "user" ? "justify-end" : "justify-start"
            )}>
              <button
                onClick={() => onEditStart(idx)}
                className="flex items-center gap-1.5 px-2 py-1 text-xs font-medium text-gray-400 hover:text-pink-400 hover:bg-[#452a38] rounded transition-colors"
                title={msg.role === "user" ? "Edit Pesan" : "Edit Respons AI"}
              >
                <Edit2 className="w-3.5 h-3.5" /> Edit
              </button>
              <button
                onClick={() => navigator.clipboard.writeText(msg.text)}
                className="flex items-center gap-1.5 px-2 py-1 text-xs font-medium text-gray-400 hover:text-blue-400 hover:bg-[#452a38] rounded transition-colors"
                title="Salin Pesan"
              >
                <Copy className="w-3.5 h-3.5" /> Copy
              </button>
              {msg.role === "model" && (
                <button
                  onClick={() => onPlayAudio(idx, msg.text)}
                  disabled={isLoadingTTS}
                  className={cn(
                    "flex items-center gap-1.5 px-2 py-1 text-xs font-medium rounded transition-colors",
                    isPlayingTTS ? "text-pink-400 bg-[#452a38]" : "text-gray-400 hover:text-pink-400 hover:bg-[#452a38]",
                    isLoadingTTS && "opacity-50 cursor-not-allowed"
                  )}
                  title="Play Audio"
                >
                  {isLoadingTTS ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : (isPlayingTTS ? <Square className="w-3.5 h-3.5" /> : <Volume2 className="w-3.5 h-3.5" />)}
                  {isLoadingTTS ? "Loading..." : (isPlayingTTS ? "Stop" : "Play Audio")}
                </button>
              )}
              {msg.role === "model" && (
                <button
                  onClick={async () => {
                    const idToUse = msg.id;
                    if (!hasCache || !idToUse) return;
                    try {
                      const base64 = await getCachedAudio(idToUse);
                      if (base64) {
                        const blob = base64ToWavBlob(base64);
                        const url = URL.createObjectURL(blob);
                        const a = document.createElement("a");
                        a.href = url;
                        a.download = `voice_${idToUse.slice(0, 8)}.wav`;
                        a.click();
                        URL.revokeObjectURL(url);
                      }
                    } catch (err) {
                      console.error("Gagal mengunduh audio:", err);
                    }
                  }}
                  disabled={!hasCache}
                  className={cn(
                    "flex items-center gap-1.5 px-2 py-1 text-xs font-medium rounded transition-colors",
                    hasCache
                      ? "text-pink-400 hover:text-white bg-pink-900/10 hover:bg-[#452a38]"
                      : "text-gray-600 cursor-not-allowed opacity-50"
                  )}
                  title={hasCache ? "Unduh Audio (WAV)" : "Audio belum dibuat"}
                >
                  <Download className="w-3.5 h-3.5" />
                  {hasCache ? "Download Audio" : "No Audio to download"}
                </button>
              )}
              {msg.role === "model" && (
                <>
                  {(msg.isSummarized || msg.summary) && (
                    <button
                      type="button"
                      onClick={() => setIsSummaryExpanded(prev => !prev)}
                      className="text-emerald-300 hover:text-emerald-100 font-medium text-xs flex items-center gap-1 px-2 py-1 bg-emerald-950/30 hover:bg-emerald-950/60 border border-emerald-900/40 rounded transition-colors cursor-pointer"
                      title={isSummaryExpanded ? "Ciutkan grouped memory" : "Tampilkan grouped memory"}
                    >
                      <Layers className="w-3 h-3" />
                      <span>{isSummaryExpanded ? "Hide Memory" : "View Memory"}</span>
                      <ChevronDown className={cn("w-3 h-3 transition-transform", isSummaryExpanded && "rotate-180")} />
                    </button>
                  )}
                  {(msg.isSummarized || msg.summary) && (
                    <button
                      type="button"
                      onClick={() => onEditSummary?.(idx, msg.id || `bubble_${idx}`, msg.summary || "")}
                      className="text-emerald-400 hover:text-emerald-200 font-medium text-xs flex items-center gap-1.5 px-2 py-1 bg-emerald-950/40 hover:bg-emerald-950/70 border border-emerald-800/40 rounded transition-colors cursor-pointer"
                      title="Lihat / Edit / Hapus Ringkasan Lorebook untuk pesan ini"
                    >
                      <span className="w-1.5 h-1.5 rounded-full bg-emerald-400" />
                      <span>Summarized</span>
                      <Edit3 className="w-3 h-3 ml-0.5 opacity-80" />
                    </button>
                  )}
                  <button
                    onClick={() => onSummarize?.(idx, msg.text)}
                    disabled={isSummarizing}
                    className={cn(
                      "flex items-center gap-1.5 px-2 py-1 text-xs font-medium rounded transition-colors",
                      isSummarizing ? "text-purple-400 bg-[#452a38] animate-pulse" : "text-gray-400 hover:text-purple-400 hover:bg-[#452a38]"
                    )}
                    title={msg.isSummarized || msg.summary ? "Ringkas ulang respon ini ke Lorebook" : "Ringkas respon ini dan masukkan ke Lorebook"}
                  >
                    {isSummarizing ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <FileText className="w-3.5 h-3.5" />}
                    {isSummarizing ? "Meringkas..." : (msg.isSummarized || msg.summary ? "Re-Summary" : "Summary")}
                  </button>
                </>
              )}
              {msg.role === "model" && isLast && (
                <button
                  onClick={onRegenerate}
                  className="flex items-center gap-1.5 px-2 py-1 text-xs font-medium text-gray-400 hover:text-green-400 hover:bg-[#452a38] rounded transition-colors"
                  title="Regenerate Respons"
                >
                  <RefreshCw className="w-3.5 h-3.5" /> Regenerate
                </button>
              )}
              {msg.role === "model" && msg.variants && msg.variants.length > 1 && msg.activeVariantIndex !== undefined && (
                <div className="flex items-center gap-1 bg-[#452a38]/50 rounded-lg px-2 py-0.5 border border-[#593749]">
                  <button 
                    onClick={() => onSwitchVariant?.(idx, -1)} 
                    className="p-0.5 text-gray-400 hover:text-white rounded"
                    title="Respons Sebelumnya"
                  >
                    <ChevronDown className="w-3.5 h-3.5 rotate-90" />
                  </button>
                  <span className="text-[10px] font-mono text-gray-300 font-medium select-none">
                    {msg.activeVariantIndex + 1}/{msg.variants.length}
                  </span>
                  <button 
                    onClick={() => onSwitchVariant?.(idx, 1)} 
                    className="p-0.5 text-gray-400 hover:text-white rounded"
                    title="Respons Selanjutnya"
                  >
                    <ChevronDown className="w-3.5 h-3.5 -rotate-90" />
                  </button>
                </div>
              )}
              <button
                onClick={() => onDelete(idx)}
                className="flex items-center gap-1.5 px-2 py-1 text-xs font-medium text-gray-400 hover:text-red-400 hover:bg-[#452a38] rounded transition-colors"
                title="Hapus Pesan"
              >
                <Trash2 className="w-3.5 h-3.5" /> Hapus
              </button>
            </div>
          </>
        )}
      </div>
    </div>
  );
}, (prevProps, nextProps) => {
  return prevProps.msg === nextProps.msg &&
         prevProps.idx === nextProps.idx &&
         prevProps.isLast === nextProps.isLast &&
         prevProps.avatarUrl === nextProps.avatarUrl &&
         prevProps.isEditing === nextProps.isEditing &&
         prevProps.isPlayingTTS === nextProps.isPlayingTTS &&
         prevProps.isLoadingTTS === nextProps.isLoadingTTS &&
         prevProps.isSummarizing === nextProps.isSummarizing &&
         prevProps.autoRegenerateOnError === nextProps.autoRegenerateOnError;
});

export default function App() {
  const [sessions, setSessions] = useState<ChatSession[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(() => safeLocalStorage.getItem("active_session_id") || null);

  const sessionsRef = useRef(sessions);
  sessionsRef.current = sessions;

  const activeSessionIdRef = useRef(activeSessionId);
  activeSessionIdRef.current = activeSessionId;

  const [settings, setSettings] = useState<GeminiSettings>(DEFAULT_SETTINGS);
  const settingsRef = useRef(settings);
  settingsRef.current = settings;

  const triggerAIResponseRef = useRef<(messagesToUse: ChatMessage[], isRegenerating?: boolean) => Promise<void>>(() => Promise.resolve());
  const generationRunIdRef = useRef<number>(0);
  const generationAbortControllerRef = useRef<AbortController | null>(null);

  const getEffectiveSettings = useCallback((): GeminiSettings => {
    const current = { ...(settingsRef.current || settings) };
    if (parseApiKeys(current.apiKey).length === 0 || parseApiKeys(current.openRouterApiKey).length === 0) {
      try {
        const stored = safeLocalStorage.getItem("app_settings");
        if (stored) {
          const parsed = JSON.parse(stored);
          if (parseApiKeys(current.apiKey).length === 0 && parseApiKeys(parsed?.apiKey).length > 0) {
            current.apiKey = parsed.apiKey;
          }
          if (parseApiKeys(current.openRouterApiKey).length === 0 && parseApiKeys(parsed?.openRouterApiKey).length > 0) {
            current.openRouterApiKey = parsed.openRouterApiKey;
          }
        }
      } catch (_) {}
    }
    return current;
  }, [settings]);

  // Auto-Regenerate on Error State:
  // When ON, if the AI output encounters errors (rate limit, API key errors, safety block, empty stream),
  // the system keeps retrying and shuffling keys.
  // When the AI replies perfectly without errors, it automatically turns OFF.
  // The user can also manually toggle it on/off at any time.
  const [autoRegenerateOnError, setAutoRegenerateOnError] = useState<boolean>(false);
  const autoRegenerateOnErrorRef = useRef<boolean>(autoRegenerateOnError);
  autoRegenerateOnErrorRef.current = autoRegenerateOnError;

  const autoRetryTimerRef = useRef<NodeJS.Timeout | null>(null);
  const autoRetryCountdownIntervalRef = useRef<NodeJS.Timeout | null>(null);
  const retryAttemptCountRef = useRef<number>(0);

  const [autoRetryState, setAutoRetryState] = useState<{
    isWaiting: boolean;
    attempt: number;
    countdown: number;
    errorMessage: string;
  } | null>(null);

  const scheduleAutoRetryRef = useRef<(reason: string) => void>(() => {});

  // Auto-save activeSessionId when it changes
  useEffect(() => {
    if (activeSessionId) {
      safeLocalStorage.setItem("active_session_id", activeSessionId);
    } else {
      safeLocalStorage.removeItem("active_session_id");
    }
  }, [activeSessionId]);

  const [isSidebarOpen, setIsSidebarOpen] = useState(true);
  const [isSettingsOpen, setIsSettingsOpen] = useState(false);
  const [activeSettingsTab, setActiveSettingsTab] = useState<"model" | "params" | "tts" | "appearance" | "prompt" | "sync" | "safety">("model");
  const [isLorebookOpen, setIsLorebookOpen] = useState(false);
  const [isCampaignAtlasOpen, setIsCampaignAtlasOpen] = useState(false);
  const [isMemoryTesterOpen, setIsMemoryTesterOpen] = useState(false);
  const [testerQuery, setTesterQuery] = useState("");
  const [inspectionResult, setInspectionResult] = useState<any>(null);
  const [isInspecting, setIsInspecting] = useState(false);
  const [isCharEditOpen, setIsCharEditOpen] = useState(false);
  const [charName, setCharName] = useState("");
  const [charAvatarUrl, setCharAvatarUrl] = useState("");
  const [charSystemPrompt, setCharSystemPrompt] = useState("");
  const charFileUploaderRef = useRef<HTMLInputElement>(null);

  // Background Customization States & Handlers
  const [isBgModalOpen, setIsBgModalOpen] = useState(false);
  const [bgUrlInput, setBgUrlInput] = useState("");
  const bgFileInputRef = useRef<HTMLInputElement>(null);

  const handleBgFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      setToast({ message: "Format file harus berupa gambar (JPG, PNG, WEBP, GIF).", type: "error" });
      return;
    }
    const reader = new FileReader();
    reader.onload = (event) => {
      const dataUrl = event.target?.result as string;
      if (dataUrl) {
        setSettings(prev => {
          const next = { ...prev, chatBgImage: dataUrl };
          safeLocalforage.setItem("app_settings", next);
          return next;
        });
        setToast({ message: "Gambar background berhasil diterapkan!", type: "success" });
      }
    };
    reader.readAsDataURL(file);
    e.target.value = "";
  };

  const handleApplyBgUrl = (url: string) => {
    if (!url.trim()) return;
    setSettings(prev => {
      const next = { ...prev, chatBgImage: url.trim() };
      safeLocalforage.setItem("app_settings", next);
      return next;
    });
    setToast({ message: "URL background berhasil diterapkan!", type: "success" });
  };

  const handleClearBg = () => {
    setSettings(prev => {
      const next = { ...prev, chatBgImage: "" };
      safeLocalforage.setItem("app_settings", next);
      return next;
    });
    setBgUrlInput("");
    setToast({ message: "Background gambar dihapus (kembali ke default transparan).", type: "success" });
  };

  const handleSetBgOpacity = (opacity: number) => {
    const clamped = Math.max(0, Math.min(100, Math.round(opacity)));
    setSettings(prev => {
      const next = { ...prev, chatBgOpacity: clamped };
      safeLocalforage.setItem("app_settings", next);
      return next;
    });
  };

  const handleSetBgBlur = (blur: number) => {
    const clamped = Math.max(0, Math.min(20, Math.round(blur)));
    setSettings(prev => {
      const next = { ...prev, chatBgBlur: clamped };
      safeLocalforage.setItem("app_settings", next);
      return next;
    });
  };

  const [isDetectingSceneBg, setIsDetectingSceneBg] = useState(false);

  const preloadImageSrc = (src: string): Promise<boolean> => {
    return new Promise((resolve) => {
      if (!src) return resolve(false);
      const img = new Image();
      const timer = setTimeout(() => resolve(false), 9000);
      img.onload = () => { clearTimeout(timer); resolve(true); };
      img.onerror = () => { clearTimeout(timer); resolve(false); };
      img.src = src;
    });
  };

  const resolveSceneBgCandidate = useCallback(async (
    targetSessionId: string,
    latestAiText: string,
    prevUserText: string = "",
    forceRefresh: boolean = false
  ): Promise<{
    image: string;
    label?: string;
    sourceUrl?: string;
    sourceTitle?: string;
  } | null> => {
    if (!targetSessionId || !latestAiText.trim()) return null;
    const currentSess = sessionsRef.current.find(s => s.id === targetSessionId);
    if (!currentSess) return null;

    setIsDetectingSceneBg(true);
    try {
      const result = await detectAndFetchSceneBackground({
        latestResponse: latestAiText,
        previousUserMessage: prevUserText,
        previousScene: forceRefresh ? "" : (currentSess.sceneBgLabel || ""),
        settings: getEffectiveSettings(),
        forceRefresh,
      });

      if (!result.success || (!result.sceneChanged && !forceRefresh)) {
        return null;
      }

      const candidates = [result.proxyImageUrl, result.imageUrl].filter(Boolean) as string[];
      let loadedUrl = "";
      for (const cand of candidates) {
        const ok = await preloadImageSrc(cand);
        if (ok) {
          loadedUrl = cand;
          break;
        }
      }

      if (!loadedUrl) return null;
      return {
        image: loadedUrl,
        label: result.sceneLabel || currentSess.sceneBgLabel,
        sourceUrl: result.sourceUrl || undefined,
        sourceTitle: result.sourceTitle || undefined,
      };
    } catch (err) {
      console.warn("[AUTO SCENE BG] Detection skipped:", err);
      return null;
    } finally {
      setIsDetectingSceneBg(false);
    }
  }, [getEffectiveSettings]);

  const triggerSceneBgUpdate = useCallback(async (
    targetSessionId: string,
    latestAiText: string,
    prevUserText: string = "",
    forceRefresh: boolean = false
  ) => {
    const resolved = await resolveSceneBgCandidate(targetSessionId, latestAiText, prevUserText, forceRefresh);
    if (!resolved) return;

    setSessions(prev => prev.map(s => {
      if (s.id !== targetSessionId) return s;
      return {
        ...s,
        sceneBgImage: resolved.image,
        sceneBgLabel: resolved.label || s.sceneBgLabel,
        sceneBgSourceUrl: resolved.sourceUrl,
        sceneBgSourceTitle: resolved.sourceTitle,
      };
    }));

    if (resolved.label) {
      setToast({ message: `Latar Adegan: ${resolved.label}`, type: "success" });
    }
  }, [resolveSceneBgCandidate]);

  const handleClearSceneBg = useCallback(() => {
    const sid = activeSessionIdRef.current;
    if (!sid) return;
    setSessions(prev => prev.map(s => {
      if (s.id !== sid) return s;
      return {
        ...s,
        sceneBgImage: undefined,
        sceneBgLabel: undefined,
        sceneBgSourceUrl: undefined,
        sceneBgSourceTitle: undefined,
      };
    }));
    setToast({ message: "Wallpaper adegan direset ke wallpaper statis.", type: "success" });
  }, []);

  const handleRefreshSceneBg = useCallback(async () => {
    const sid = activeSessionIdRef.current;
    const sess = sessionsRef.current.find(s => s.id === sid);
    if (!sid || !sess) return;
    let actualIdx = -1;
    for (let i = sess.messages.length - 1; i >= 0; i--) {
      const message = sess.messages[i];
      if (message.role === "model" && message.text.trim()) {
        actualIdx = i;
        break;
      }
    }
    if (actualIdx === -1) {
      setToast({ message: "Belum ada respons AI pada obrolan ini untuk dideteksi.", type: "error" });
      return;
    }

    const lastModelMsg = sess.messages[actualIdx];
    let previousUserText = "";
    for (let i = actualIdx - 1; i >= 0; i--) {
      if (sess.messages[i].role === "user") {
        previousUserText = sess.messages[i].text;
        break;
      }
    }
    await triggerSceneBgUpdate(sid, lastModelMsg.text, previousUserText, true);
  }, [triggerSceneBgUpdate]);

  // Statistics Dashboard States
  const [isStatsOpen, setIsStatsOpen] = useState(false);
  const [tokenStatsLogs, setTokenStatsLogs] = useState<any[]>([]);
  const [statsSelectedModel, setStatsSelectedModel] = useState<string>("all");
  const [statsTimeRange, setStatsTimeRange] = useState<'daily' | 'weekly' | 'monthly' | 'all'>("all");
  const [chatToDelete, setChatToDelete] = useState<string | null>(null);
  const [editingChatId, setEditingChatId] = useState<string | null>(null);
  const [editingChatName, setEditingChatName] = useState("");
  const [editingMessageIdx, setEditingMessageIdx] = useState<number | null>(null);
  const [editingSummaryMsg, setEditingSummaryMsg] = useState<{ idx: number; bubbleId: string; summary: string } | null>(null);
  const [input, setInput] = useState("");
  const [isTyping, setIsTyping] = useState(false);
  const [isLoaded, setIsLoaded] = useState(false);
  const [playingAudioIdx, setPlayingAudioIdx] = useState<number | null>(null);
  const [audioSource, setAudioSource] = useState<PlayingAudio | null>(null);
  const [isGeneratingTTS, setIsGeneratingTTS] = useState<boolean>(false);
  const [summarizingIdx, setSummarizingIdx] = useState<number | null>(null);
  const [isSummarizingAll, setIsSummarizingAll] = useState<boolean>(false);
  const [summaryAllProgress, setSummaryAllProgress] = useState<{ current: number; total: number } | null>(null);
  const cancelSummaryAllRef = useRef<boolean>(false);
  const [toast, setToast] = useState<{ message: string; type: "success" | "error" } | null>(null);
  
  // Cloud Sync States
  const [syncId, setSyncId] = useState<string>(() => safeLocalStorage.getItem("sync_id") || "");
  const [isAutoSyncEnabled, setIsAutoSyncEnabled] = useState<boolean>(() => safeLocalStorage.getItem("auto_sync_enabled") === "true");
  const [lastSyncedAt, setLastSyncedAt] = useState<string | null>(() => safeLocalStorage.getItem("last_synced_at") || null);
  const [isSyncing, setIsSyncing] = useState<boolean>(false);

  // Google Drive Credentials and Session Cache
  const [googleClientId, setGoogleClientId] = useState<string>(() => safeLocalStorage.getItem("google_client_id") || "668181828562-b7e3f7v687dfasga662287fshag81a3d.apps.googleusercontent.com");
  const [googleToken, setGoogleToken] = useState<string | null>(() => safeSessionStorage.getItem("google_access_token") || null);
  const [googleUser, setGoogleUser] = useState<{ name: string; email: string; picture: string } | null>(null);

  // Fetch Google user profile
  const fetchGoogleProfile = async (token: string, silent = false) => {
    try {
      const res = await fetch("https://www.googleapis.com/oauth2/v3/userinfo", {
        headers: { Authorization: `Bearer ${token}` }
      });
      if (res.ok) {
        const data = await res.json();
        setGoogleUser({
          name: data.name || "Akun Google",
          email: data.email || "",
          picture: data.picture || ""
        });
        if (!silent) {
          setToast({ message: `Terhubung ke Google Drive: ${data.name || data.email}`, type: "success" });
        }
      } else {
        setGoogleToken(null);
        setGoogleUser(null);
        safeSessionStorage.removeItem("google_access_token");
        if (!silent) {
          setToast({ message: "Sesi login Google Drive kedaluwarsa. Silakan login kembali.", type: "error" });
        }
      }
    } catch (err) {
      console.error("Gagal mengambil profil Google:", err);
    }
  };

  // Listen for login popup postMessage events AND localStorage sync failsafe
  useEffect(() => {
    const handleAuthMessage = (event: MessageEvent) => {
      const origin = event.origin;
      if (!origin.endsWith(".run.app") && !origin.includes("localhost")) {
        return;
      }
      if (event.data?.type === "GOOGLE_AUTH_SUCCESS" && event.data?.token) {
        const token = event.data.token;
        setGoogleToken(token);
        safeSessionStorage.setItem("google_access_token", token);
        fetchGoogleProfile(token, false);
        // Clear failsafe keys
        safeLocalStorage.removeItem("google_access_token");
        safeLocalStorage.removeItem("google_auth_success_trigger");
      }
    };

    // Watch for other windows/popups updating localStorage
    const handleStorageChange = (e: StorageEvent) => {
      if (e.key === "google_access_token" && e.newValue) {
        const token = e.newValue;
        setGoogleToken(token);
        safeSessionStorage.setItem("google_access_token", token);
        fetchGoogleProfile(token, false);
        safeLocalStorage.removeItem("google_access_token");
        safeLocalStorage.removeItem("google_auth_success_trigger");
      }
    };

    // Cross-window postMessage and the native storage event cover the OAuth callback.
    // Avoid a permanent 500 ms localStorage polling loop on battery-powered mobile devices.
    window.addEventListener("message", handleAuthMessage);
    window.addEventListener("storage", handleStorageChange);
    return () => {
      window.removeEventListener("message", handleAuthMessage);
      window.removeEventListener("storage", handleStorageChange);
    };
  }, []);

  // Load profile if Google token cached on startup
  useEffect(() => {
    const cachedToken = safeSessionStorage.getItem("google_access_token");
    if (cachedToken) {
      fetchGoogleProfile(cachedToken, true);
    }
  }, []);

  // Google Login Popup trigger
  const handleGoogleLogin = () => {
    const clientIdToUse = googleClientId.trim();
    if (!clientIdToUse) {
      setToast({ message: "Harap masukkan Google Client ID Anda terlebih dahulu untuk menghubungkan.", type: "error" });
      return;
    }
    setIsSyncing(true);
    try {
      const redirectUri = `${window.location.origin}/auth/callback`;
      const scopes = [
        "https://www.googleapis.com/auth/drive.file",
        "https://www.googleapis.com/auth/userinfo.email",
        "https://www.googleapis.com/auth/userinfo.profile"
      ].join(" ");

      const authUrl = `https://accounts.google.com/o/oauth2/v2/auth?` + new URLSearchParams({
        client_id: clientIdToUse,
        redirect_uri: redirectUri,
        response_type: "token",
        scope: scopes,
        prompt: "consent select_account"
      }).toString();

      const popup = window.open(authUrl, "oauth_popup", "width=600,height=750");
      if (!popup) {
        setToast({ message: "Pop-up diblokir oleh browser! Harap aktifkan izin pop-up untuk situs ini agar Google Sign-In dapat dimuat.", type: "error" });
      }
    } catch (err: any) {
      setToast({ message: "Gagal memproses otorisasi Google: " + err.message, type: "error" });
    } finally {
      setIsSyncing(false);
    }
  };

  const handleGoogleLogout = () => {
    setGoogleToken(null);
    setGoogleUser(null);
    safeSessionStorage.removeItem("google_access_token");
    setToast({ message: "Berhasil memutuskan koneksi Google Drive.", type: "success" });
  };

  // Push Sync implementation to write local state directly to Google Drive
  const handlePushSync = async (targetId?: string) => {
    const idToUse = targetId !== undefined ? targetId : syncId;
    if (!idToUse || idToUse.trim() === "") {
      setToast({ message: "Sync ID tidak boleh kosong.", type: "error" });
      return;
    }

    if (!googleToken) {
      setToast({ message: "Hubungkan akun Google Drive Anda terlebih dahulu sebelum mengunggah data.", type: "error" });
      return;
    }
    
    setIsSyncing(true);
    try {
      const rawAudioCache = await exportAllAudioCache();
      const payload = {
        syncId: idToUse.trim(),
        sessions,
        settings,
        tokenStatsLogs,
        audioCache: rawAudioCache,
        activeSessionId: activeSessionId,
        version: 2
      };

      const cleanId = idToUse.trim().replace(/[^a-zA-Z0-9_-]/g, "");
      const fileName = `tavern_sync_${cleanId}.json`;
      
      // 1. Search for existing file
      const q = `name='${fileName}' and trashed=false`;
      const searchUrl = `https://www.googleapis.com/drive/v3/files?q=${encodeURIComponent(q)}&fields=files(id,name)`;
      const searchRes = await fetch(searchUrl, {
        headers: { Authorization: `Bearer ${googleToken}` }
      });
      
      if (!searchRes.ok) {
        if (searchRes.status === 401) {
          throw new Error("Sesi login Google kedaluwarsa atau tidak sah. Harap login kembali.");
        }
        let serverError = "";
        try {
          const errBody = await searchRes.json();
          if (errBody?.error?.message) {
            serverError = `: ${errBody.error.message}`;
          }
        } catch (_) {}
        throw new Error(`Pencarian file gagal (HTTP ${searchRes.status}${serverError})`);
      }
      
      const searchData = await searchRes.json();
      const existingFile = searchData.files?.[0];
      
      let fileId = "";
      if (existingFile) {
        fileId = existingFile.id;
      } else {
        // Create new file metadata
        const createRes = await fetch("https://www.googleapis.com/drive/v3/files", {
          method: "POST",
          headers: {
            Authorization: `Bearer ${googleToken}`,
            "Content-Type": "application/json"
          },
          body: JSON.stringify({
            name: fileName,
            mimeType: "application/json"
          })
        });
        
        if (!createRes.ok) {
          let serverError = "";
          try {
            const errBody = await createRes.json();
            if (errBody?.error?.message) {
              serverError = `: ${errBody.error.message}`;
            }
          } catch (_) {}
          throw new Error(`Pembuatan file baru gagal (HTTP ${createRes.status}${serverError})`);
        }
        const metaData = await createRes.json();
        fileId = metaData.id;
      }
      
      // 2. Upload file content to Google Drive media stream endpoint
      const uploadRes = await fetch(`https://www.googleapis.com/upload/drive/v3/files/${fileId}?uploadType=media`, {
        method: "PATCH",
        headers: {
          Authorization: `Bearer ${googleToken}`,
          "Content-Type": "application/json"
        },
        body: JSON.stringify(payload)
      });
      
      if (!uploadRes.ok) {
        let serverError = "";
        try {
          const errBody = await uploadRes.json();
          if (errBody?.error?.message) {
            serverError = `: ${errBody.error.message}`;
          }
        } catch (_) {}
        throw new Error(`Pengunggahan file ke Google Drive gagal (HTTP ${uploadRes.status}${serverError})`);
      }

      const now = new Date().toLocaleString("id-ID");
      setLastSyncedAt(now);
      safeLocalStorage.setItem("last_synced_at", now);
      safeLocalStorage.setItem("sync_id", idToUse.trim());
      setToast({ message: "Sinkronisasi berhasil diunggah langsung ke Google Drive Anda! (Tanpa batasan limit server)", type: "success" });
    } catch (err: any) {
      console.error("[Sync Push Failed]", err);
      setToast({ message: "Gagal Mengunggah ke Google Drive: " + (err.message || String(err)), type: "error" });
    } finally {
      setIsSyncing(false);
    }
  };

  // Pull Sync implementation to load and overwrite local state from Google Drive
  const handlePullSync = async (targetId?: string, isStartup: boolean = false) => {
    const idToUse = targetId !== undefined ? targetId : syncId;
    if (!idToUse || idToUse.trim() === "") {
      if (!isStartup) {
        setToast({ message: "Sync ID dibutuhkan untuk pull data.", type: "error" });
      }
      return;
    }

    if (!googleToken) {
      if (!isStartup) {
        setToast({ message: "Hubungkan akun Google Drive Anda terlebih dahulu untuk mengunduh data.", type: "error" });
      }
      return;
    }

    setIsSyncing(true);
    // Explicitly freeze auto-save system to prevent race conditions during set state updates
    setIsLoaded(false);

    try {
      const cleanId = idToUse.trim().replace(/[^a-zA-Z0-9_-]/g, "");
      const fileName = `tavern_sync_${cleanId}.json`;
      
      // 1. Search for existing file
      const q = `name='${fileName}' and trashed=false`;
      const searchUrl = `https://www.googleapis.com/drive/v3/files?q=${encodeURIComponent(q)}&fields=files(id,name)`;
      const searchRes = await fetch(searchUrl, {
        headers: { Authorization: `Bearer ${googleToken}` }
      });
      
      if (!searchRes.ok) {
        let serverError = "";
        try {
          const errBody = await searchRes.json();
          if (errBody?.error?.message) {
            serverError = `: ${errBody.error.message}`;
          }
        } catch (_) {}
        throw new Error(`Pencarian file di Google Drive gagal (HTTP ${searchRes.status}${serverError})`);
      }
      
      const searchData = await searchRes.json();
      const existingFile = searchData.files?.[0];
      
      if (!existingFile) {
        throw new Error(`Kunci Sync ID "${cleanId}" tidak ditemukan di Google Drive Anda. Pastikan Anda sudah pernah mengunggahnya.`);
      }
      
      // 2. Download media content using alt=media
      const downloadRes = await fetch(`https://www.googleapis.com/drive/v3/files/${existingFile.id}?alt=media`, {
        headers: { Authorization: `Bearer ${googleToken}` }
      });
      
      if (!downloadRes.ok) {
        let serverError = "";
        try {
          const errBody = await downloadRes.json();
          if (errBody?.error?.message) {
            serverError = `: ${errBody.error.message}`;
          }
        } catch (_) {}
        throw new Error(`Pengunduhan dari Google Drive gagal (HTTP ${downloadRes.status}${serverError})`);
      }
      
      const data = await downloadRes.json();
      
      if (!data || (!data.sessions && !data.settings)) {
        throw new Error("File data sinkronisasi kosong atau tidak valid.");
      }

      // Restore sessions by merging with existing local sessions
      let restoredSessions: ChatSession[] = [];
      if (data.sessions && data.sessions.length > 0) {
        restoredSessions = data.sessions.map((session: ChatSession) => ({
          ...session,
          messages: (session.messages || []).map((m: ChatMessage) => m.id ? m : { ...m, id: safeRandomUUID() })
        }));
      }

      // Merge current local sessions with restored remote sessions
      const mergedSessionsMap = new Map<string, ChatSession>();

      // 1. Put restored/remote sessions in map
      restoredSessions.forEach(session => {
        mergedSessionsMap.set(session.id, session);
      });

      // 2. Put local sessions in map if they don't exist on remote, OR if local version has more messages (advanced merge)
      sessions.forEach(localSession => {
        const remoteSession = mergedSessionsMap.get(localSession.id);
        if (!remoteSession) {
          // Keep local-only session
          mergedSessionsMap.set(localSession.id, localSession);
        } else {
          // Both have the session, compare content progression
          const localMsgCount = localSession.messages?.length || 0;
          const remoteMsgCount = remoteSession.messages?.length || 0;
          
          if (localMsgCount > remoteMsgCount) {
            // Local is further ahead, keep local
            mergedSessionsMap.set(localSession.id, localSession);
          } else if (localMsgCount === remoteMsgCount) {
            // Compare overall message lengths as a tie breaker
            const localCharCount = localSession.messages?.reduce((acc, m) => acc + (m.text?.length || 0), 0) || 0;
            const remoteCharCount = remoteSession.messages?.reduce((acc, m) => acc + (m.text?.length || 0), 0) || 0;
            if (localCharCount >= remoteCharCount) {
              mergedSessionsMap.set(localSession.id, localSession);
            }
          }
          // Otherwise, remote is ahead, so let remote stay in mergedSessionsMap (already set in step 1)
        }
      });

      const finalSessions = Array.from(mergedSessionsMap.values());
      
      if (finalSessions.length > 0) {
        setSessions(finalSessions);
        await safeLocalforage.setItem("chat_sessions", finalSessions);
      }

      // Determine active session ID
      let targetActiveId = activeSessionId || data.activeSessionId || (finalSessions.length > 0 ? finalSessions[0].id : null);
      if (targetActiveId && finalSessions.length > 0) {
        const hasActive = finalSessions.some((s: ChatSession) => s.id === targetActiveId);
        if (hasActive) {
          setActiveSessionId(targetActiveId);
          safeLocalStorage.setItem("active_session_id", targetActiveId);
        } else {
          // If our current active ID doesn't exist in the merged list, try remote active ID
          const remoteActiveId = data.activeSessionId;
          const hasRemoteActive = remoteActiveId && finalSessions.some((s: ChatSession) => s.id === remoteActiveId);
          if (hasRemoteActive) {
            setActiveSessionId(remoteActiveId);
            safeLocalStorage.setItem("active_session_id", remoteActiveId);
            targetActiveId = remoteActiveId;
          } else {
            setActiveSessionId(finalSessions[0].id);
            safeLocalStorage.setItem("active_session_id", finalSessions[0].id);
            targetActiveId = finalSessions[0].id;
          }
        }
      } else if (finalSessions.length > 0) {
        setActiveSessionId(finalSessions[0].id);
        safeLocalStorage.setItem("active_session_id", finalSessions[0].id);
        targetActiveId = finalSessions[0].id;
      }

      // Restore settings & align core settings prompt with currently selected active session
      if (data.settings) {
        const activeSessionObj = finalSessions.find((s: ChatSession) => s.id === targetActiveId);
        const resolvedSystemPrompt = activeSessionObj?.systemPrompt || data.settings.systemPrompt || DEFAULT_SETTINGS.systemPrompt;
        
        // Merge settings: overlay pulled settings over current local ones
        // Protect local non-empty API keys from being overwritten by empty keys from sync
        const mergedSettings = {
          ...DEFAULT_SETTINGS,
          ...settings,
          ...data.settings,
          apiKey: (settings.apiKey && settings.apiKey.trim() !== "") ? settings.apiKey : (data.settings.apiKey || ""),
          openRouterApiKey: (settings.openRouterApiKey && settings.openRouterApiKey.trim() !== "") ? settings.openRouterApiKey : (data.settings.openRouterApiKey || ""),
          systemPrompt: resolvedSystemPrompt
        };
        
        setSettings(mergedSettings);
        await safeLocalforage.setItem("app_settings", mergedSettings);
      }

      // Restore TTS Audio Cache in background
      if (data.audioCache) {
        await importAudioCache(data.audioCache);
      }

      // Restore & merge AI Usage Statistics from Google Drive across devices
      if (Array.isArray(data.tokenStatsLogs) && data.tokenStatsLogs.length > 0) {
        setTokenStatsLogs(prev => {
          const existingIds = new Set(prev.map(p => p.id || `${p.timestamp}_${p.modelName}`));
          const newLogs = data.tokenStatsLogs.filter((l: any) => !existingIds.has(l.id || `${l.timestamp}_${l.modelName}`));
          const merged = [...prev, ...newLogs].sort((a, b) => new Date(b.timestamp).getTime() - new Date(a.timestamp).getTime());
          safeLocalforage.setItem("token_stats_logs", merged);
          return merged;
        });
      }

      const now = new Date().toLocaleString("id-ID");
      setLastSyncedAt(now);
      safeLocalStorage.setItem("last_synced_at", now);
      safeLocalStorage.setItem("sync_id", idToUse.trim());
      setToast({ message: "Sinkronisasi Berhasil ditarik dari Google Drive!", type: "success" });
    } catch (err: any) {
      console.error("[Sync Pull Failed]", err);
      if (!isStartup) {
        setToast({ message: "Gagal Menarik dari Google Drive: " + (err.message || String(err)), type: "error" });
      }
    } finally {
      setIsLoaded(true);
      setIsSyncing(false);
    }
  };

  const messagesEndRef = useRef<HTMLDivElement>(null);
  const chatContainerRef = useRef<HTMLDivElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const fileInputTxtRef = useRef<HTMLInputElement>(null);
  const statsFileInputRef = useRef<HTMLInputElement>(null);

  // Auto-dismiss toast
  useEffect(() => {
    if (toast) {
      const timer = setTimeout(() => setToast(null), 3500);
      return () => clearTimeout(timer);
    }
  }, [toast]);

  // Load data on mount
  useEffect(() => {
    async function loadData() {
      try {
        const [savedSessions, savedSettings, savedLogs] = await Promise.all([
          safeLocalforage.getItem<ChatSession[]>("chat_sessions"),
          safeLocalforage.getItem<GeminiSettings>("app_settings"),
          safeLocalforage.getItem<any[]>("token_stats_logs"),
          initPersistentVectorStore()
        ]);
        
        if (savedLogs) {
          setTokenStatsLogs(savedLogs);
        }
        
        let initialSettings = { ...DEFAULT_SETTINGS };
        if (savedSettings) {
          initialSettings = { ...DEFAULT_SETTINGS, ...savedSettings };
        }
        try {
          const fallbackRaw = safeLocalStorage.getItem("app_settings");
          if (fallbackRaw) {
            const fallbackParsed = JSON.parse(fallbackRaw);
            if (!savedSettings) {
              initialSettings = { ...DEFAULT_SETTINGS, ...fallbackParsed };
            } else {
              if (parseApiKeys(initialSettings.apiKey).length === 0 && parseApiKeys(fallbackParsed?.apiKey).length > 0) {
                initialSettings.apiKey = fallbackParsed.apiKey;
              }
              if (parseApiKeys(initialSettings.openRouterApiKey).length === 0 && parseApiKeys(fallbackParsed?.openRouterApiKey).length > 0) {
                initialSettings.openRouterApiKey = fallbackParsed.openRouterApiKey;
              }
            }
          }
        } catch (_) {}
        
        if (savedSessions && savedSessions.length > 0) {
          const sessionsWithIds = savedSessions.map((session: ChatSession) => ({
            ...session,
            messages: session.messages.map((m: ChatMessage) => m.id ? m : { ...m, id: safeRandomUUID() })
          }));

          // Keep the in-memory vector index scoped to the one active session.
          // Hydrating every archived chat at startup multiplies memory use on mobile.
          setSessions(sessionsWithIds);
          
          const savedActiveId = safeLocalStorage.getItem("active_session_id");
          const activeSessionExists = savedActiveId && sessionsWithIds.some((s: ChatSession) => s.id === savedActiveId);
          const defaultSession = sessionsWithIds[0];
          
          const chosenSessionId = activeSessionExists ? (savedActiveId as string) : defaultSession.id;
          setActiveSessionId(chosenSessionId);
          
          const chosenSession = sessionsWithIds.find((s: ChatSession) => s.id === chosenSessionId) || defaultSession;
          if (chosenSession.vectoredLorebook) {
            try {
              lorebookMemoryEngine.hydrateVectoredSession(chosenSession.id, chosenSession.vectoredLorebook);
            } catch (_) {}
          }
          setSettings({
            ...initialSettings,
            systemPrompt: chosenSession.systemPrompt || initialSettings.systemPrompt || DEFAULT_SETTINGS.systemPrompt
          });
        } else {
          setSettings(initialSettings);
          settingsRef.current = initialSettings;
          createNewSession();
        }

        // Proactive background auto sync pull on startup (if connected to google drive)!
        const autoSync = safeLocalStorage.getItem("auto_sync_enabled") === "true";
        const storedSyncId = safeLocalStorage.getItem("sync_id");
        const cachedToken = safeSessionStorage.getItem("google_access_token");
        if (autoSync && storedSyncId && storedSyncId.trim() !== "" && cachedToken) {
          console.log("[Sync Engine] Auto-sync enabled and Google Drive connected. Lauching background pull...");
          setTimeout(() => {
            handlePullSync(storedSyncId, true);
          }, 600);
        }
      } catch (error) {
        console.error("Gagal memuat data lokal:", error);
      } finally {
        setIsLoaded(true);
      }
    }
    loadData();
  }, []);

  // Debounced auto-sync background pusher (Directly to Google Drive)
  const autoSyncDebounceRef = useRef<NodeJS.Timeout | null>(null);
  useEffect(() => {
    if (isLoaded && isAutoSyncEnabled && syncId && syncId.trim() !== "" && googleToken) {
      if (autoSyncDebounceRef.current) {
        clearTimeout(autoSyncDebounceRef.current);
      }
      autoSyncDebounceRef.current = setTimeout(() => {
        const quietPush = async () => {
          try {
            const rawAudioCache = await exportAllAudioCache();
            const payload = {
              syncId: syncId.trim(),
              sessions,
              settings,
              tokenStatsLogs,
              audioCache: rawAudioCache,
              activeSessionId: activeSessionId,
              version: 2
            };
            
            const cleanId = syncId.trim().replace(/[^a-zA-Z0-9_-]/g, "");
            const fileName = `tavern_sync_${cleanId}.json`;
            
            const q = `name='${fileName}' and trashed=false`;
            const searchUrl = `https://www.googleapis.com/drive/v3/files?q=${encodeURIComponent(q)}&fields=files(id,name)`;
            const searchRes = await fetch(searchUrl, {
              headers: { Authorization: `Bearer ${googleToken}` }
            });
            if (!searchRes.ok) return;
            
            const searchData = await searchRes.json();
            const existingFile = searchData.files?.[0];
            let fileId = "";
            
            if (existingFile) {
              fileId = existingFile.id;
            } else {
              const createRes = await fetch("https://www.googleapis.com/drive/v3/files", {
                method: "POST",
                headers: {
                  Authorization: `Bearer ${googleToken}`,
                  "Content-Type": "application/json"
                },
                body: JSON.stringify({
                  name: fileName,
                  mimeType: "application/json"
                })
              });
              if (!createRes.ok) return;
              const metaData = await createRes.json();
              fileId = metaData.id;
            }
            
            const uploadRes = await fetch(`https://www.googleapis.com/upload/drive/v3/files/${fileId}?uploadType=media`, {
              method: "PATCH",
              headers: {
                Authorization: `Bearer ${googleToken}`,
                "Content-Type": "application/json"
              },
              body: JSON.stringify(payload)
            });
            
            if (uploadRes.ok) {
              const now = new Date().toLocaleString("id-ID");
              setLastSyncedAt(now);
              safeLocalStorage.setItem("last_synced_at", now);
            }
          } catch (e) {
            console.warn("[AutoSync Google Drive Error]", e);
          }
        };
        quietPush();
      }, 10000); // 10s debounce for Google Drive to protect quota limits
    }
    return () => {
      if (autoSyncDebounceRef.current) {
        clearTimeout(autoSyncDebounceRef.current);
      }
    };
  }, [sessions, settings, isLoaded, isAutoSyncEnabled, syncId, googleToken, activeSessionId]);

  // Debounced autosave: streamed tokens update React state frequently. Persisting the
  // entire (potentially very large) session array on every chunk causes avoidable CPU,
  // serialization, and IndexedDB write pressure on mobile browsers.
  useEffect(() => {
    if (!isLoaded || sessions.length === 0) return;
    const timer = setTimeout(() => {
      void safeLocalforage.setItem("chat_sessions", sessions);
    }, 900);
    return () => clearTimeout(timer);
  }, [sessions, isLoaded]);

  useEffect(() => {
    if (isLoaded) {
      safeLocalforage.setItem("app_settings", settings);
      try {
        const { chatBgImage, ...rest } = settings;
        const lightweight =
          chatBgImage && chatBgImage.length > 4096
            ? rest
            : settings;
        safeLocalStorage.setItem("app_settings", JSON.stringify(lightweight));
      } catch (_) {}
    }
  }, [settings, isLoaded]);

  useEffect(() => {
    if (activeSession && isCharEditOpen) {
      setCharName(activeSession.name);
      setCharAvatarUrl(activeSession.avatarUrl || "");
      setCharSystemPrompt(activeSession.systemPrompt || settings.systemPrompt);
    }
  }, [activeSessionId, isCharEditOpen]);

  // Resolve the active session once and reuse it for message-derived values.
  const activeSession = sessions.find(s => s.id === activeSessionId);

  // Scroll to bottom only when new message is added, not during streaming
  const activeSessionMessagesLength = activeSession?.messages.length;
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [activeSessionMessagesLength]);

  // Compute active context message window (how many latest messages fit into context along with lorebook)
  // Context sizing is expensive for long histories. During token streaming the
  // message text changes many times, but the context window only needs a fresh
  // calculation once the response settles (or the message count/settings change).
  const contextMessageCount = useMemo(() => {
    if (!activeSession || !activeSession.messages || activeSession.messages.length === 0) return 0;
    return computeContextMessageCount(activeSession.messages, settings, activeSession.lorebook);
  }, [
    isTyping ? activeSession?.messages.length : activeSession?.messages,
    isTyping,
    settings.maxContextTokens,
    settings.systemPrompt,
    activeSession?.lorebook
  ]);

  // Track unsummarized chat bubbles since last summarized chat bubble vs active latest context window
  const summaryContextTracker = useMemo(() => {
    if (!activeSession?.messages || activeSession.messages.length === 0) {
      return {
        unsummarizedCount: 0,
        unsummarizedAiCount: 0,
        contextCount: 0,
        lastSummarizedIndex: -1,
        totalMessages: 0,
        percent: 0,
        status: "empty" as const,
      };
    }

    const msgs = activeSession.messages;
    let lastSummarizedIndex = -1;
    for (let i = 0; i < msgs.length; i++) {
      if (msgs[i].isSummarized || msgs[i].summary) {
        lastSummarizedIndex = i;
      }
    }

    // Number of chat bubbles that haven't been summarized since last summarized chat bubble
    const startIdx = lastSummarizedIndex !== -1 ? lastSummarizedIndex + 1 : 0;
    const unsummarizedCount = Math.max(0, msgs.length - startIdx);

    // Number of unsummarized model responses awaiting summary
    let unsummarizedAiCount = 0;
    for (let i = startIdx; i < msgs.length; i++) {
      if (msgs[i].role === "model" && !msgs[i].isSummarized && !msgs[i].summary && msgs[i].text?.trim()) {
        unsummarizedAiCount++;
      }
    }

    const contextCount = contextMessageCount || 0;
    const ratio = contextCount > 0 ? unsummarizedCount / contextCount : 0;
    const percent = Math.min(100, Math.round(ratio * 100));

    let status: "safe" | "warning" | "urgent" | "done" = "safe";
    if (unsummarizedCount === 0) {
      status = "done";
    } else if (ratio >= 0.85 || (contextCount > 4 && unsummarizedCount >= contextCount - 3)) {
      status = "urgent";
    } else if (ratio >= 0.6) {
      status = "warning";
    }

    return {
      unsummarizedCount,
      unsummarizedAiCount,
      contextCount,
      lastSummarizedIndex,
      totalMessages: msgs.length,
      percent,
      status,
    };
  // Avoid rescanning the entire transcript on every streamed token. The full
  // message array is observed again when typing ends and after normal edits.
  }, [isTyping ? activeSession?.messages.length : activeSession?.messages, isTyping, contextMessageCount]);

  // Dynamic windowed rendering state: starts with the active context window, progressively unhides on upward scroll
  const [visibleMessageCount, setVisibleMessageCount] = useState<number>(0);
  const scrollRestoreRef = useRef<{ scrollHeight: number; scrollTop: number } | null>(null);

  // Reset visible message count to the already-computed active context window
  // when changing chat sessions. Reuse the memoized value instead of scanning
  // the full transcript a second time during session switches.
  useEffect(() => {
    if (activeSession) {
      setVisibleMessageCount(contextMessageCount);
    }
  }, [activeSessionId]);

  // Keep visible count at least equal to contextMessageCount when new messages arrive
  useEffect(() => {
    setVisibleMessageCount(prev => {
      if (prev === 0) return contextMessageCount;
      const total = activeSession?.messages.length || 0;
      return Math.min(total, Math.max(prev, contextMessageCount));
    });
  }, [contextMessageCount, activeSession?.messages.length]);

  // Computed slice of messages to render in DOM and hidden message count
  const { renderedMessages, hiddenCount, effectiveVisibleCount } = useMemo(() => {
    if (!activeSession?.messages || activeSession.messages.length === 0) {
      return { renderedMessages: [], hiddenCount: 0, effectiveVisibleCount: 0 };
    }
    const total = activeSession.messages.length;
    let count = Math.min(total, Math.max(visibleMessageCount || contextMessageCount, contextMessageCount));

    // Ensure the message currently being edited or played is always rendered
    const targetIdx = editingMessageIdx !== null ? editingMessageIdx : (playingAudioIdx !== null ? playingAudioIdx : null);
    if (targetIdx !== null && targetIdx >= 0) {
      const needed = total - targetIdx;
      if (needed > count) {
        count = Math.min(total, needed);
      }
    }

    const start = Math.max(0, total - count);
    const sliced = activeSession.messages.slice(start).map((msg, offset) => ({
      msg,
      realIdx: start + offset,
    }));

    return {
      renderedMessages: sliced,
      hiddenCount: start,
      effectiveVisibleCount: count,
    };
  }, [activeSession?.messages, visibleMessageCount, contextMessageCount, editingMessageIdx, playingAudioIdx]);

  // Seamless scroll position restoration when older messages are prepended to the DOM
  useLayoutEffect(() => {
    if (scrollRestoreRef.current && chatContainerRef.current) {
      const { scrollHeight: prevHeight, scrollTop: prevTop } = scrollRestoreRef.current;
      const newHeight = chatContainerRef.current.scrollHeight;
      const diff = newHeight - prevHeight;
      if (diff > 0) {
        chatContainerRef.current.scrollTop = prevTop + diff;
      }
      scrollRestoreRef.current = null;
    }
  }, [renderedMessages]);

  // Upward scroll handler to automatically unhide older messages when user scrolls near the top
  // Keep the scroll handler identity stable while reading the latest session
  // and window state through useEventCallback's refreshed function reference.
  const handleChatScroll = useEventCallback(() => {
    const container = chatContainerRef.current;
    if (!container || !activeSession) return;

    const total = activeSession.messages.length;
    const currentVisible = Math.min(total, Math.max(visibleMessageCount, contextMessageCount));
    const hidden = total - currentVisible;

    // Trigger auto-load when near the top (within 120px) and there are hidden messages
    if (container.scrollTop <= 120 && hidden > 0) {
      scrollRestoreRef.current = {
        scrollHeight: container.scrollHeight,
        scrollTop: container.scrollTop,
      };
      // Load next batch of 20 messages
      setVisibleMessageCount(prev => Math.min(total, Math.max(prev, contextMessageCount) + 20));
    }
  });

  const downloadTextFile = (filename: string, content: string) => {
    try {
      const blob = new Blob([content], { type: "text/plain;charset=utf-8" });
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
    } catch (err: any) {
      console.error("Gagal mengunduh teks:", err);
      setToast({ message: "Gagal mengunduh file: " + (err.message || "Error"), type: "error" });
    }
  };

  const handleDownloadLorebookTxt = () => {
    if (!activeSession) return;
    const lorebookText = (activeSession.lorebook || "").trim();
    if (!lorebookText) {
      setToast({ message: "Isi Lorebook masih kosong, belum ada catatan untuk diunduh.", type: "error" });
      return;
    }
    const cleanName = (activeSession.character?.name || activeSession.name || "lorebook")
      .replace(/[^a-z0-9]/gi, '_')
      .toLowerCase();
    downloadTextFile(`Lorebook_${cleanName}.txt`, lorebookText);
    setToast({ message: "Lorebook berhasil diunduh (.txt)!", type: "success" });
  };

  const handleDownloadTxt = () => {
    if (!activeSession) return;
    const logText = activeSession.messages.map(m => {
      let text = m.text;
      if (m.variants && m.variants.length > 0 && m.activeVariantIndex !== undefined) {
          text = m.variants[m.activeVariantIndex].text;
      }
      return `${m.role === 'user' ? 'You' : activeSession.character?.name || 'AI'}: ${text}`;
    }).join('\n\n');
    const fullText = `=== LOREBOOK ===\n${activeSession.lorebook || ""}\n\n=== CHAT LOG ===\n${logText}`;
    const cleanName = activeSession.name.replace(/[^a-z0-9]/gi, '_').toLowerCase();
    downloadTextFile(`Memori_${cleanName}.txt`, fullText);
    setToast({ message: "File memori compiled berhasil diunduh (.txt)!", type: "success" });
  };

  // --- Cross-Device Settings & Statistics Export/Import Handlers ---
  const handleExportSettings = (includeApiKeys: boolean = true) => {
    try {
      exportSettingsFile(settings, includeApiKeys);
      setToast({ message: "File konfigurasi pengaturan berhasil diunduh!", type: "success" });
    } catch (e: any) {
      setToast({ message: "Gagal mengekspor pengaturan: " + (e?.message || String(e)), type: "error" });
    }
  };

  const handleImportSettings = async (file: File) => {
    try {
      const text = await file.text();
      const imported = parseImportedSettings(text);
      const merged: GeminiSettings = {
        ...DEFAULT_SETTINGS,
        ...settings,
        ...imported,
        // If imported has empty API key, don't clobber active local key
        apiKey: (imported.apiKey && imported.apiKey.trim()) ? imported.apiKey : settings.apiKey,
        openRouterApiKey: (imported.openRouterApiKey && imported.openRouterApiKey.trim()) ? imported.openRouterApiKey : settings.openRouterApiKey,
      };
      setSettings(merged);
      await safeLocalforage.setItem("app_settings", merged);
      setToast({ message: "Pengaturan berhasil diimpor & diterapkan!", type: "success" });
    } catch (e: any) {
      console.error("Import Settings error:", e);
      setToast({ message: "Gagal mengimpor file pengaturan: " + (e?.message || String(e)), type: "error" });
    }
  };

  const handleExportStats = () => {
    try {
      if (tokenStatsLogs.length === 0) {
        setToast({ message: "Belum ada riwayat audit statistik token untuk diekspor.", type: "error" });
        return;
      }
      exportStatsFile(tokenStatsLogs);
      setToast({ message: `Berhasil mengekspor ${tokenStatsLogs.length} riwayat statistik AI!`, type: "success" });
    } catch (e: any) {
      setToast({ message: "Gagal mengekspor statistik: " + (e?.message || String(e)), type: "error" });
    }
  };

  const handleImportStats = async (file: File) => {
    try {
      const text = await file.text();
      const newLogs = parseImportedStats(text);
      if (newLogs.length === 0) {
        setToast({ message: "File statistik tidak berisi log riwayat.", type: "error" });
        return;
      }
      let addedCount = 0;
      setTokenStatsLogs(prev => {
        const existingIds = new Set(prev.map(p => p.id || `${p.timestamp}_${p.modelName}`));
        const toAdd = newLogs.filter((l: any) => !existingIds.has(l.id || `${l.timestamp}_${l.modelName}`));
        addedCount = toAdd.length;
        const merged = [...prev, ...toAdd].sort((a, b) => new Date(b.timestamp).getTime() - new Date(a.timestamp).getTime());
        safeLocalforage.setItem("token_stats_logs", merged);
        return merged;
      });
      setToast({ message: `Berhasil mengimpor & menggabungkan ${addedCount} data riwayat statistik AI!`, type: "success" });
    } catch (e: any) {
      console.error("Import Stats error:", e);
      setToast({ message: "Gagal mengimpor file statistik: " + (e?.message || String(e)), type: "error" });
    }
  };

  const handleExportFullBackup = () => {
    try {
      exportFullBackupFile(sessions, settings, tokenStatsLogs);
      setToast({ message: "Cadangan lengkap (Obrolan, Pengaturan, & Statistik) berhasil diunduh!", type: "success" });
    } catch (e: any) {
      setToast({ message: "Gagal mengekspor cadangan lengkap: " + (e?.message || String(e)), type: "error" });
    }
  };

  const handleImportFullBackup = async (file: File) => {
    try {
      const text = await file.text();
      const backup = parseImportedFullBackup(text);
      let sessionCount = 0;
      let statsCount = 0;

      // Restore sessions
      if (backup.sessions && backup.sessions.length > 0) {
        const formattedSessions = backup.sessions.map((s: any) => ({
          ...s,
          id: s.id || safeRandomUUID(),
          messages: (s.messages || []).map((m: any) => m.id ? m : { ...m, id: safeRandomUUID() })
        }));
        setSessions(prev => {
          const map = new Map<string, ChatSession>();
          prev.forEach(s => map.set(s.id, s));
          formattedSessions.forEach((s: any) => map.set(s.id, s));
          const merged = Array.from(map.values());
          safeLocalforage.setItem("chat_sessions", merged);
          sessionCount = formattedSessions.length;
          return merged;
        });
      }

      // Restore settings
      if (backup.settings) {
        const mergedSettings = {
          ...DEFAULT_SETTINGS,
          ...settings,
          ...backup.settings,
          apiKey: (backup.settings.apiKey && backup.settings.apiKey.trim()) ? backup.settings.apiKey : settings.apiKey,
          openRouterApiKey: (backup.settings.openRouterApiKey && backup.settings.openRouterApiKey.trim()) ? backup.settings.openRouterApiKey : settings.openRouterApiKey,
        };
        setSettings(mergedSettings);
        await safeLocalforage.setItem("app_settings", mergedSettings);
      }

      // Restore statistics
      if (backup.tokenStatsLogs && backup.tokenStatsLogs.length > 0) {
        setTokenStatsLogs(prev => {
          const existingIds = new Set(prev.map(p => p.id || `${p.timestamp}_${p.modelName}`));
          const toAdd = backup.tokenStatsLogs!.filter((l: any) => !existingIds.has(l.id || `${l.timestamp}_${l.modelName}`));
          statsCount = toAdd.length;
          const merged = [...prev, ...toAdd].sort((a, b) => new Date(b.timestamp).getTime() - new Date(a.timestamp).getTime());
          safeLocalforage.setItem("token_stats_logs", merged);
          return merged;
        });
      }

      setToast({
        message: `Cadangan berhasil dipulihkan (${sessionCount} obrolan, ${statsCount} riwayat statistik)!`,
        type: "success"
      });
    } catch (e: any) {
      console.error("Import Full Backup error:", e);
      setToast({ message: "Gagal memulihkan cadangan: " + (e?.message || String(e)), type: "error" });
    }
  };

  const handleSelectSession = (id: string) => {
    if (id !== activeSessionIdRef.current) {
      // Invalidate the current stream immediately. Its async iterator exits on the next chunk.
      generationRunIdRef.current += 1;
      generationAbortControllerRef.current?.abort();
      generationAbortControllerRef.current = null;
      setIsTyping(false);
      cancelAutoRegenerate(false);
    }
    setActiveSessionId(id);
    const session = sessions.find(s => s.id === id);
    if (session) {
      if (session.vectoredLorebook) {
        try {
          lorebookMemoryEngine.hydrateVectoredSession(session.id, session.vectoredLorebook);
        } catch (_) {}
      }
      setSettings(prev => ({
        ...prev,
        systemPrompt: session.systemPrompt || DEFAULT_SETTINGS.systemPrompt
      }));
    }
    if (window.innerWidth < 768) setIsSidebarOpen(false);
  };

  const createNewSession = () => {
    generationRunIdRef.current += 1;
    generationAbortControllerRef.current?.abort();
    generationAbortControllerRef.current = null;
    setIsTyping(false);
    cancelAutoRegenerate(false);
    const newSession: ChatSession = {
      id: safeRandomUUID(),
      name: "Obrolan Baru",
      messages: [],
      lorebook: "",
      systemPrompt: DEFAULT_SETTINGS.systemPrompt,
    };
    setSessions(prev => [newSession, ...prev]);
    setActiveSessionId(newSession.id);
    setSettings(prev => ({ ...prev, systemPrompt: DEFAULT_SETTINGS.systemPrompt }));
    if (window.innerWidth < 768) setIsSidebarOpen(false);
  };

  const deleteSession = (id: string) => {
    const sessionToRemove = sessions.find(s => s.id === id);
    if (sessionToRemove) {
      sessionToRemove.messages.forEach(m => {
        if (m.id) {
          clearCachedAudio(m.id).catch(err => console.warn("Failed to clear audio cache on session delete:", err));
        }
      });
    }
    setSessions(prev => {
      const filtered = prev.filter(s => s.id !== id);
      if (activeSessionId === id) {
        const nextActiveId = filtered.length > 0 ? filtered[0].id : null;
        setActiveSessionId(nextActiveId);
        if (nextActiveId) {
          const nextSession = filtered[0];
          setSettings(prevSettings => ({
            ...prevSettings,
            systemPrompt: nextSession.systemPrompt || DEFAULT_SETTINGS.systemPrompt
          }));
        } else {
          setSettings(prevSettings => ({
            ...prevSettings,
            systemPrompt: DEFAULT_SETTINGS.systemPrompt
          }));
        }
        if (filtered.length === 0) {
          setTimeout(createNewSession, 0);
        }
      }
      return filtered;
    });
    setChatToDelete(null);
  };

  const saveChatName = (id: string) => {
    if (editingChatName.trim()) {
      setSessions(prev => prev.map(s => s.id === id ? { ...s, name: editingChatName.trim() } : s));
    }
    setEditingChatId(null);
  };

  const fileToBase64 = (file: File): Promise<string> => {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result as string);
      reader.onerror = error => reject(error);
      reader.readAsDataURL(file);
    });
  };

  const handleImportTavern = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    try {
      const charData = await extractTavernCharacter(file);
      let avatarUrl = "";
      try {
        avatarUrl = await fileToBase64(file);
      } catch (err) {
        avatarUrl = URL.createObjectURL(file); // fallback
      }
      
      const systemPrompt = `Kamu akan berperan sebagai ${charData.name}.
Deskripsi: ${charData.description || ''}
Kepribadian: ${charData.personality || ''}`;

      const lorebook = `Skenario: ${charData.scenario || ''}
Contoh Percakapan:
${charData.mes_example || ''}`;

      const newSession: ChatSession = {
        id: safeRandomUUID(),
        name: charData.name || "Karakter Baru",
        messages: charData.first_mes ? [{ id: safeRandomUUID(), role: "model", text: charData.first_mes }] : [],
        character: charData,
        avatarUrl,
        lorebook,
        systemPrompt,
      };

      setSessions(prev => [newSession, ...prev]);
      setActiveSessionId(newSession.id);
      setSettings(prev => ({ ...prev, systemPrompt }));
      
    } catch (error) {
      setToast({ message: "Gagal mengimpor karakter: " + (error as Error).message, type: "error" });
    }
    
    if (fileInputRef.current) fileInputRef.current.value = "";
  };

  const handleImportJson = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    try {
      const text = await file.text();
      const data = JSON.parse(text);
      
      const idMap = new Map<string, string>();

      const messages: ChatMessage[] = data.messages.map((m: any) => {
        let mappedVariants: any[] | undefined = undefined;
        let activeVarId: string | undefined = undefined;
        const oldMsgId = m.id;
        
        if (m.variants) {
          mappedVariants = m.variants.map((v: any, index: number) => {
            const oldVid = v.id;
            const vid = v.id || safeRandomUUID();
            if (oldVid && vid !== oldVid) {
              idMap.set(oldVid, vid);
            }
            if (index === m.activeVariantIndex) {
              activeVarId = vid;
            }
            return { ...v, id: vid };
          });
        }

        const msgId = activeVarId || m.id || safeRandomUUID();
        if (oldMsgId && msgId !== oldMsgId) {
          idMap.set(oldMsgId, msgId);
        }

        const msg: ChatMessage = {
          id: msgId,
          role: m.role === 'user' ? 'user' : 'model',
          text: m.text,
          thinkingThought: m.thinkingThought,
          modelNameUsed: m.modelNameUsed,
          timeTakenSec: m.timeTakenSec,
          tokensGenerated: m.tokensGenerated,
          tokensPerSec: m.tokensPerSec
        };

        if (mappedVariants) {
          msg.variants = mappedVariants;
          msg.activeVariantIndex = m.activeVariantIndex;
        }

        return msg;
      });

      const systemPrompt = data.systemPrompt || settings.systemPrompt || DEFAULT_SETTINGS.systemPrompt;

      // Import cached audio TTS if available, translating old IDs to new IDs
      const rawCache = data.cachedAudios || data.audioCache || {};
      const translatedCache: Record<string, string> = {};
      
      for (const [oldId, val] of Object.entries(rawCache)) {
        if (oldId && val && typeof val === "string") {
          const newId = idMap.get(oldId) || oldId;
          translatedCache[newId] = val;
        }
      }

      if (Object.keys(translatedCache).length > 0) {
        await importAudioCache(translatedCache);
      }

      const vectoredData = data.vectoredLorebook || null;
      const newSessionId = safeRandomUUID();

      // Hydrate precomputed vectors into lorebookMemoryEngine
      if (vectoredData) {
        try {
          lorebookMemoryEngine.hydrateVectoredSession(newSessionId, vectoredData);
        } catch (hydrateErr) {
          console.warn("Gagal menghidrasi vectored lorebook bundle:", hydrateErr);
        }
      }

      const newSession: ChatSession = {
        ...data,
        id: newSessionId,
        name: data.name || file.name.replace('.json', ''),
        avatarUrl: data.avatarUrl || undefined,
        messages: messages,
        lorebook: data.lorebook ? data.lorebook.trim() : "",
        systemPrompt: systemPrompt,
        vectoredLorebook: vectoredData || undefined
      };
      
      delete (newSession as any).cachedAudios;

      // Count imported logs into stats (all-time only)
      const importedLogEntries: any[] = [];
      messages.forEach(m => {
        if (m.role === 'model' && (m.tokensGenerated !== undefined || m.timeTakenSec !== undefined || m.modelNameUsed)) {
          const mName = m.modelNameUsed || settings.model || "Gemini";
          const finalCandidatesTokens = m.tokensGenerated !== undefined ? m.tokensGenerated : Math.max(5, Math.ceil((m.text || "").length / 3.8));
          const finalPromptTokens = Math.max(10, Math.ceil((m.text || "").length / 10));
          const sec = m.timeTakenSec !== undefined ? m.timeTakenSec : 1.0;
          const duration = sec * 1000;
          
          importedLogEntries.push({
            id: safeRandomUUID(),
            timestamp: new Date().toISOString(),
            modelName: mName,
            promptTokens: finalPromptTokens,
            candidatesTokens: finalCandidatesTokens,
            totalTokens: finalPromptTokens + finalCandidatesTokens,
            durationMs: duration,
            isImported: true
          });
        }
      });

      if (importedLogEntries.length > 0) {
        setTokenStatsLogs(prev => {
          const updated = [...prev, ...importedLogEntries];
          safeLocalforage.setItem("token_stats_logs", updated);
          return updated;
        });
      }

      setSessions(prev => [newSession, ...prev]);
      setActiveSessionId(newSession.id);
      setSettings(prev => ({ ...prev, systemPrompt }));

      const batchCount = vectoredData?.totalBatches || vectoredData?.batches?.length || 0;
      setToast({ 
        message: batchCount > 0 
          ? `Impor Obrolan & Vectored Lorebook Bundle Berhasil (${batchCount} batch vector dimuat)!` 
          : "Impor Obrolan & Audio Berhasil!", 
        type: "success" 
      });
    } catch (error) {
      setToast({ message: "Gagal mengimpor obrolan: " + (error as Error).message, type: "error" });
    }
    
    if (fileInputTxtRef.current) fileInputTxtRef.current.value = "";
  };

  const triggerAIResponse = async (messagesToUse: ChatMessage[], isRegenerating = false) => {
    generationAbortControllerRef.current?.abort();
    const abortController = new AbortController();
    generationAbortControllerRef.current = abortController;
    const runId = ++generationRunIdRef.current;
    setIsTyping(true);
    try {
      let messagesToSend = messagesToUse;
      
      if (!isRegenerating) {
        // Create a placeholder for the model's response
        const modelMsg: ChatMessage = { id: safeRandomUUID(), role: "model", text: "" };
        setSessions(prev => prev.map(s => 
          s.id === activeSessionId ? { ...s, messages: [...messagesToUse, modelMsg] } : s
        ));
      } else {
        // For regeneration, we don't add a new message, we add a variant to the last message
        messagesToSend = messagesToUse.slice(0, -1);
        
        setSessions(prev => prev.map(s => {
          if (s.id !== activeSessionId) return s;
          const newMsgs = [...s.messages];
          let lastMsg = { ...newMsgs[newMsgs.length - 1] };
          
          if (!lastMsg.variants) {
            lastMsg.variants = [{
               id: lastMsg.id,
               role: lastMsg.role,
               text: lastMsg.text,
               thinkingThought: lastMsg.thinkingThought,
               modelNameUsed: lastMsg.modelNameUsed,
               timeTakenSec: lastMsg.timeTakenSec,
               tokensGenerated: lastMsg.tokensGenerated,
               tokensPerSec: lastMsg.tokensPerSec,
            }];
            lastMsg.activeVariantIndex = 0;
          }
          
          const newVariant: Omit<ChatMessage, "variants"> = { id: safeRandomUUID(), role: "model", text: "" };
          lastMsg.variants = [...lastMsg.variants, newVariant];
          lastMsg.activeVariantIndex = lastMsg.variants.length - 1;
          
          // Reset main properties to match new variant
          lastMsg.text = "";
          lastMsg.thinkingThought = undefined;
          lastMsg.modelNameUsed = undefined;
          lastMsg.timeTakenSec = undefined;
          lastMsg.tokensGenerated = undefined;
          lastMsg.tokensPerSec = undefined;
          lastMsg.id = newVariant.id;
          
          newMsgs[newMsgs.length - 1] = lastMsg;
          return { ...s, messages: newMsgs };
        }));
      }

      const currentSettings = {
        ...getEffectiveSettings(),
        sceneContextLabel: activeSession?.sceneBgLabel || "",
      };
      const stream = generateChatResponseStream(messagesToSend, currentSettings, activeSession?.lorebook, activeSession?.id, abortController.signal);
      let fullResponse = "";
      let thinkingThought = "";
      let modelUsed = currentSettings.model;
      let promptTokens = 0;
      let candidatesTokens = 0;
      let totalTokens = 0;
      let receivedWarningNotice: any = null;
      let receivedStreamError: string | null = null;
      const startTime = Date.now();
      let firstTextChunkTime: number | null = null;
      let firstThoughtReceived = false;
      let lastUpdateTime = 0;
      // Keep streamed UI updates responsive without forcing a React render for
      // every tiny provider chunk. 100ms caps routine updates at about 10 FPS.
      const streamUiUpdateIntervalMs = 100;

      for await (const chunk of stream) {
        if (generationRunIdRef.current !== runId) {
          break;
        }
        const now = Date.now();
        let shouldUpdate = false;
        if (now - lastUpdateTime >= streamUiUpdateIntervalMs) {
          shouldUpdate = true;
          lastUpdateTime = now;
        }

        if (chunk.type === "thought") {
          const isFirstThought = !firstThoughtReceived;
          firstThoughtReceived = true;
          thinkingThought += chunk.text;
          if (shouldUpdate || isFirstThought) {
            lastUpdateTime = Date.now();
            const sanitized = sanitizeStreamingResponse(fullResponse, thinkingThought);
            const liveDurationSec = parseFloat(((Date.now() - startTime) / 1000).toFixed(2));
            const liveTokens = Math.max(1, Math.ceil(sanitized.thinkingThought.length / 3.8));
            const liveTokensPerSec = liveDurationSec > 0 ? parseFloat((liveTokens / liveDurationSec).toFixed(1)) : 0;
            setSessions(prev => prev.map(s => {
              if (s.id === activeSessionId) {
                const newMsgs = [...s.messages];
                let lastMsg = { 
                  ...newMsgs[newMsgs.length - 1],
                  role: "model" as const, 
                  text: sanitized.text, 
                  thinkingThought: sanitized.thinkingThought || undefined,
                  modelNameUsed: modelUsed,
                  timeTakenSec: liveDurationSec,
                  tokensGenerated: liveTokens,
                  tokensPerSec: liveTokensPerSec,
                  warningNotice: receivedWarningNotice
                };
                if (lastMsg.variants && lastMsg.activeVariantIndex !== undefined) {
                  lastMsg.variants = [...lastMsg.variants];
                  lastMsg.variants[lastMsg.activeVariantIndex] = {
                    ...lastMsg.variants[lastMsg.activeVariantIndex],
                    text: lastMsg.text,
                    thinkingThought: lastMsg.thinkingThought,
                    modelNameUsed: lastMsg.modelNameUsed,
                    timeTakenSec: lastMsg.timeTakenSec,
                    tokensGenerated: lastMsg.tokensGenerated,
                    tokensPerSec: lastMsg.tokensPerSec,
                    warningNotice: receivedWarningNotice
                  };
                }
                newMsgs[newMsgs.length - 1] = lastMsg;
                return { ...s, messages: newMsgs };
              }
              return s;
            }));
          }
        } else if (chunk.type === "text") {
          if (!firstTextChunkTime) {
            firstTextChunkTime = Date.now();
          }
          fullResponse += chunk.text;
          if (shouldUpdate) {
            const sanitized = sanitizeStreamingResponse(fullResponse, thinkingThought);
            const textStart = firstTextChunkTime || startTime;
            const liveDurationSec = parseFloat(((Date.now() - textStart) / 1000).toFixed(2));
            const liveTokens = Math.max(1, Math.ceil(sanitized.text.length / 3.8));
            const liveTokensPerSec = liveDurationSec > 0 ? parseFloat((liveTokens / liveDurationSec).toFixed(1)) : 0;
            setSessions(prev => prev.map(s => {
              if (s.id === activeSessionId) {
                const newMsgs = [...s.messages];
                let lastMsg = { 
                  ...newMsgs[newMsgs.length - 1],
                  role: "model" as const, 
                  text: sanitized.text, 
                  thinkingThought: sanitized.thinkingThought || undefined,
                  modelNameUsed: modelUsed,
                  timeTakenSec: liveDurationSec,
                  tokensGenerated: liveTokens,
                  tokensPerSec: liveTokensPerSec,
                  warningNotice: receivedWarningNotice
                };
                if (lastMsg.variants && lastMsg.activeVariantIndex !== undefined) {
                  lastMsg.variants = [...lastMsg.variants];
                  lastMsg.variants[lastMsg.activeVariantIndex] = {
                    ...lastMsg.variants[lastMsg.activeVariantIndex],
                    text: lastMsg.text,
                    thinkingThought: lastMsg.thinkingThought,
                    modelNameUsed: lastMsg.modelNameUsed,
                    timeTakenSec: lastMsg.timeTakenSec,
                    tokensGenerated: lastMsg.tokensGenerated,
                    tokensPerSec: lastMsg.tokensPerSec,
                    warningNotice: receivedWarningNotice
                  };
                }
                newMsgs[newMsgs.length - 1] = lastMsg;
                return { ...s, messages: newMsgs };
              }
              return s;
            }));
          }
        } else if (chunk.type === "replace_text") {
          if (!firstTextChunkTime) {
            firstTextChunkTime = Date.now();
          }
          fullResponse = chunk.text || "";
          lastUpdateTime = Date.now();
          const sanitized = sanitizeStreamingResponse(fullResponse, thinkingThought);
          const textStart = firstTextChunkTime || startTime;
          const liveDurationSec = parseFloat(((Date.now() - textStart) / 1000).toFixed(2));
          const liveTokens = Math.max(1, Math.ceil(sanitized.text.length / 3.8));
          const liveTokensPerSec = liveDurationSec > 0 ? parseFloat((liveTokens / liveDurationSec).toFixed(1)) : 0;
          setSessions(prev => prev.map(s => {
            if (s.id === activeSessionId) {
              const newMsgs = [...s.messages];
              let lastMsg = {
                ...newMsgs[newMsgs.length - 1],
                role: "model" as const,
                text: sanitized.text,
                thinkingThought: sanitized.thinkingThought || undefined,
                modelNameUsed: modelUsed,
                timeTakenSec: liveDurationSec,
                tokensGenerated: liveTokens,
                tokensPerSec: liveTokensPerSec,
                warningNotice: receivedWarningNotice
              };
              if (lastMsg.variants && lastMsg.activeVariantIndex !== undefined) {
                lastMsg.variants = [...lastMsg.variants];
                lastMsg.variants[lastMsg.activeVariantIndex] = {
                  ...lastMsg.variants[lastMsg.activeVariantIndex],
                  text: lastMsg.text,
                  thinkingThought: lastMsg.thinkingThought,
                  modelNameUsed: lastMsg.modelNameUsed,
                  timeTakenSec: lastMsg.timeTakenSec,
                  tokensGenerated: lastMsg.tokensGenerated,
                  tokensPerSec: lastMsg.tokensPerSec,
                  warningNotice: receivedWarningNotice
                };
              }
              newMsgs[newMsgs.length - 1] = lastMsg;
              return { ...s, messages: newMsgs };
            }
            return s;
          }));
        } else if (chunk.type === "warning") {
          receivedWarningNotice = chunk.warningNotice;
          setSessions(prev => prev.map(s => {
            if (s.id === activeSessionId) {
              const newMsgs = [...s.messages];
              let lastMsg = { 
                ...newMsgs[newMsgs.length - 1],
                warningNotice: receivedWarningNotice
              };
              if (lastMsg.variants && lastMsg.activeVariantIndex !== undefined) {
                lastMsg.variants = [...lastMsg.variants];
                lastMsg.variants[lastMsg.activeVariantIndex] = {
                  ...lastMsg.variants[lastMsg.activeVariantIndex],
                  warningNotice: receivedWarningNotice
                };
              }
              newMsgs[newMsgs.length - 1] = lastMsg;
              return { ...s, messages: newMsgs };
            }
            return s;
          }));
        } else if (chunk.type === "error") {
          receivedStreamError = chunk.error;
          receivedWarningNotice = chunk.warningNotice || {
            type: "spike",
            code: "STREAM_ERROR",
            title: "Lonjakan Beban Layanan (Service Spike)",
            message: chunk.error || "Generasi terhenti di tengah pemrosesan.",
            canRetry: true,
            canContinue: true
          };
          setSessions(prev => prev.map(s => {
            if (s.id === activeSessionId) {
              const newMsgs = [...s.messages];
              let lastMsg = { 
                ...newMsgs[newMsgs.length - 1],
                warningNotice: receivedWarningNotice
              };
              if (lastMsg.variants && lastMsg.activeVariantIndex !== undefined) {
                lastMsg.variants = [...lastMsg.variants];
                lastMsg.variants[lastMsg.activeVariantIndex] = {
                  ...lastMsg.variants[lastMsg.activeVariantIndex],
                  warningNotice: receivedWarningNotice
                };
              }
              newMsgs[newMsgs.length - 1] = lastMsg;
              return { ...s, messages: newMsgs };
            }
            return s;
          }));
        } else if (chunk.type === "v4_validation") {
          // Keep chat UI clean; log validation diagnostics only in browser console.
          if (chunk.warnings?.length) {
            console.debug("[MEMORY V4 VALIDATION]", chunk);
          }
        } else if (chunk.type === "meta") {
          modelUsed = chunk.model || modelUsed;
          promptTokens = chunk.promptTokens || 0;
          candidatesTokens = chunk.candidatesTokens || 0;
          totalTokens = chunk.totalTokens || 0;
        }
      }

      if (generationRunIdRef.current !== runId) {
        return;
      }

      if (generationRunIdRef.current !== runId || abortController.signal.aborted) {
        return;
      }

      const textStart = firstTextChunkTime || startTime;
      const durationMs = Date.now() - textStart;
      const timeTakenSec = parseFloat(Math.max(0.01, durationMs / 1000).toFixed(2));
      
      const finalSanitized = sanitizeStreamingResponse(fullResponse, thinkingThought);
      const finalPromptTokens = promptTokens || Math.max(10, Math.ceil(JSON.stringify(messagesToSend).length / 3.8));
      const finalCandidatesTokens = candidatesTokens || Math.max(5, Math.ceil(finalSanitized.text.length / 3.8));
      const tokensPerSec = timeTakenSec > 0 ? parseFloat((finalCandidatesTokens / timeTakenSec).toFixed(1)) : 0;

      // Diagnostic check: If text was cut off mid-sentence or stopped right after reasoning
      const finalTrimmed = finalSanitized.text.trim();
      const finalLastChar = finalTrimmed.slice(-1);
      const terminalPunc = new Set(['.', '!', '?', '"', "'", '*', ')', ']', '`', '~', '”', '’', '…']);
      const isCutOff = finalTrimmed.length > 20 && !terminalPunc.has(finalLastChar);
      const isReasoningOnly = Boolean(finalSanitized.thinkingThought && finalTrimmed.length < 30);

      let effectiveWarning = receivedWarningNotice;
      if (!effectiveWarning) {
        if (isReasoningOnly) {
          effectiveWarning = {
            type: "spike",
            code: "REASONING_ONLY",
            title: "Penalaran Selesai, Teks Cerita Terhenti (Service Spike)",
            message: "Model AI telah menyelesaikan proses pemikiran (reasoning), namun teks cerita terhenti sebelum selesai karena lonjakan beban server Google. Silakan klik tombol '⚡ Lanjutkan Narasi' di bawah untuk menyambung teks atau '🔄 Coba Ulangi'.",
            canContinue: true,
            canRetry: true
          };
        } else if (isCutOff) {
          effectiveWarning = {
            type: "max_tokens",
            code: "MAX_TOKENS",
            title: "Respons Terhenti di Tengah Kalimat (Batas Output Token)",
            message: "Model mencapai batas maksimum token output atau terhenti sebelum kalimat tuntas. Klik tombol '⚡ Lanjutkan Kalimat' di bawah untuk menyambung cerita secara mulus.",
            canContinue: true,
            canRetry: true
          };
        } else if (!finalTrimmed && !finalSanitized.thinkingThought) {
          effectiveWarning = {
            type: "spike",
            code: "EMPTY_RESPONSE",
            title: "Respons Kosong Dari AI (Service Spike)",
            message: "AI tidak mengembalikan teks narasi karena lonjakan beban trafik server atau filter otomatis. Silakan klik tombol '🔄 Coba Ulangi'.",
            canRetry: true
          };
        }
      }

      // Check error status prior to committing so response text & scene illustration update together at once
      const isErrorResponse = Boolean(
        receivedStreamError ||
        (effectiveWarning && (
          effectiveWarning.type === "quota" ||
          effectiveWarning.type === "auth" ||
          effectiveWarning.type === "spike" ||
          effectiveWarning.type === "safety" ||
          effectiveWarning.code === "STREAM_ERROR" ||
          effectiveWarning.code === "EMPTY_RESPONSE" ||
          effectiveWarning.code === "RATE_LIMIT_429" ||
          effectiveWarning.code === "AUTH_403" ||
          effectiveWarning.code === "GATEWAY_TIMEOUT"
        )) ||
        finalTrimmed.length === 0 ||
        finalTrimmed.includes("diblokir oleh Safety Filter") ||
        finalTrimmed.includes("diblokir pada tingkat prompt")
      );

      let pendingSceneUpdate: {
        image: string;
        label?: string;
        sourceUrl?: string;
        sourceTitle?: string;
      } | null = null;

      if (!isErrorResponse && settingsRef.current?.autoSceneBg && activeSessionId && finalSanitized.text.trim()) {
        const lastUserText = [...(messagesToUse || [])].reverse().find(m => m.role === "user")?.text || "";
        const targetSid = activeSessionId;
        let appliedSynchronously = false;
        const scenePromise = resolveSceneBgCandidate(targetSid, finalSanitized.text, lastUserText, false)
          .then((resolved) => {
            if (resolved && !appliedSynchronously && generationRunIdRef.current === runId) {
              // If timeout exceeded 8s, still apply cleanly once image finishes preloading
              setSessions(prev => prev.map(s => {
                if (s.id !== targetSid) return s;
                return {
                  ...s,
                  sceneBgImage: resolved.image,
                  sceneBgLabel: resolved.label || s.sceneBgLabel,
                  sceneBgSourceUrl: resolved.sourceUrl,
                  sceneBgSourceTitle: resolved.sourceTitle,
                };
              }));
              if (resolved.label) {
                setToast({ message: `Latar Adegan: ${resolved.label}`, type: "success" });
              }
            }
            return resolved;
          })
          .catch(() => null);

        pendingSceneUpdate = await Promise.race([
          scenePromise,
          new Promise<null>((resolve) => setTimeout(() => resolve(null), 8000)),
        ]);
        if (pendingSceneUpdate) {
          appliedSynchronously = true;
        }
      }

      // Update message and new scene background image together in a single state commit
      setSessions(prev => prev.map(s => {
        if (s.id === activeSessionId) {
          const newMsgs = [...s.messages];
          let lastMsg = { 
            ...newMsgs[newMsgs.length - 1],
            id: newMsgs[newMsgs.length - 1].id || safeRandomUUID(),
            role: "model" as const, 
            text: finalSanitized.text || (effectiveWarning ? "" : "⚠️ *AI mengembalikan respons kosong. Ini biasanya terjadi karena Safety Filter atau glitch pada model. Silakan coba kirim ulang prompt Anda.*"),
            thinkingThought: finalSanitized.thinkingThought || undefined,
            modelNameUsed: modelUsed,
            timeTakenSec: timeTakenSec,
            tokensGenerated: finalCandidatesTokens,
            tokensPerSec: tokensPerSec,
            warningNotice: effectiveWarning
          };
          if (lastMsg.variants && lastMsg.activeVariantIndex !== undefined) {
            lastMsg.variants = [...lastMsg.variants];
            lastMsg.variants[lastMsg.activeVariantIndex] = {
              ...lastMsg.variants[lastMsg.activeVariantIndex],
              id: lastMsg.id,
              text: lastMsg.text,
              thinkingThought: lastMsg.thinkingThought,
              modelNameUsed: lastMsg.modelNameUsed,
              timeTakenSec: lastMsg.timeTakenSec,
              tokensGenerated: lastMsg.tokensGenerated,
              tokensPerSec: lastMsg.tokensPerSec,
              warningNotice: effectiveWarning
            };
          }
          newMsgs[newMsgs.length - 1] = lastMsg;
          return {
            ...s,
            messages: newMsgs,
            ...(pendingSceneUpdate
              ? {
                  sceneBgImage: pendingSceneUpdate.image,
                  sceneBgLabel: pendingSceneUpdate.label || s.sceneBgLabel,
                  sceneBgSourceUrl: pendingSceneUpdate.sourceUrl,
                  sceneBgSourceTitle: pendingSceneUpdate.sourceTitle,
                }
              : {}),
          };
        }
        return s;
      }));

      if (pendingSceneUpdate?.label) {
        setToast({ message: `Latar Adegan: ${pendingSceneUpdate.label}`, type: "success" });
      }

      // Log statistics to dashboard
      const logEntry = {
        id: safeRandomUUID(),
        timestamp: new Date().toISOString(),
        modelName: modelUsed,
        promptTokens: finalPromptTokens,
        candidatesTokens: finalCandidatesTokens,
        totalTokens: finalPromptTokens + finalCandidatesTokens,
        durationMs: durationMs
      };

      setTokenStatsLogs(prev => {
        const updated = [...prev, logEntry];
        safeLocalforage.setItem("token_stats_logs", updated);
        return updated;
      });

      // Background auto-summarize and auto-vectorize new AI response if enabled
      if (settingsRef.current?.autoSummarize && activeSessionId && finalSanitized.text.trim()) {
        const currentActiveId = activeSessionId;
        setTimeout(() => {
          const currentSess = sessionsRef.current.find(s => s.id === currentActiveId);
          if (currentSess && currentSess.messages.length > 0) {
            const lastIdx = currentSess.messages.length - 1;
            const lastM = currentSess.messages[lastIdx];
            if (lastM.role === "model" && !lastM.isSummarized && !lastM.summary) {
              console.log(`[AUTO-SUMMARIZE] Automatically summarizing and vectorizing newly generated AI response (index ${lastIdx})...`);
              summarizeSingleMessage(currentActiveId, lastIdx).catch(e => {
                console.warn("[AUTO-SUMMARIZE] Background auto-summarization notice:", e);
              });
            }
          }
        }, 1200);
      }

      if (autoRegenerateOnErrorRef.current) {
        if (isErrorResponse) {
          // If error: Toggle stays ON! Keep retrying with key rotation
          console.log("[AUTO-REGENERATE] Error detected in response. Toggle stays ON. Scheduling next retry...");
          const reason = effectiveWarning?.title || effectiveWarning?.message || "Respons AI mengalami kendala atau terblokir.";
          scheduleAutoRetryRef.current?.(reason);
        } else {
          // If perfect: Toggle auto turns OFF!
          console.log("[AUTO-REGENERATE] Perfect response received! Auto turning OFF toggle.");
          setAutoRegenerateOnError(false);
          autoRegenerateOnErrorRef.current = false;
          retryAttemptCountRef.current = 0;
          setAutoRetryState(null);
          setToast({
            message: "✨ AI merespons dengan sempurna! Auto-regenerate otomatis dinonaktifkan.",
            type: "success"
          });
        }
      }
    } catch (error: any) {
      if (abortController.signal.aborted || generationRunIdRef.current !== runId) {
        return;
      }
      console.error(error);
      let errorMessage = error.message || String(error);
      const lowerErr = errorMessage.toLowerCase();
      const isGatewayTimeout = errorMessage.includes("<!doctype html") || errorMessage.includes("<html") || errorMessage.includes("Starting Server") || errorMessage.includes("504") || errorMessage.includes("502");
      const isQuotaError = errorMessage.includes("429") || lowerErr.includes("quota") || lowerErr.includes("rate exceeded") || lowerErr.includes("rate limit") || lowerErr.includes("resource_exhausted");
      const isAuthError =
        errorMessage.includes("403") ||
        errorMessage.includes("401") ||
        errorMessage.includes("Akses ditolak") ||
        lowerErr.includes("akses api ditolak") ||
        lowerErr.includes("api key tidak valid") ||
        lowerErr.includes("api key not valid") ||
        lowerErr.includes("api_key_invalid") ||
        lowerErr.includes("account_state_invalid") ||
        lowerErr.includes("service_disabled") ||
        lowerErr.includes("permission_denied") ||
        lowerErr.includes("unregistered callers");
      const isModelNotFound =
        lowerErr.includes("404") ||
        lowerErr.includes("model tidak tersedia") ||
        lowerErr.includes("is not found for api version");
      
      let catchWarningNotice: any = {
        type: isQuotaError ? "quota" : isGatewayTimeout ? "spike" : isAuthError ? "auth" : isModelNotFound ? "generic" : "spike",
        code: isQuotaError ? "RATE_LIMIT_429" : isGatewayTimeout ? "GATEWAY_TIMEOUT" : isAuthError ? "AUTH_403" : isModelNotFound ? "MODEL_NOT_FOUND" : "SERVICE_ERROR",
        title: isQuotaError 
          ? "Batas Kecepatan / Quota API Terlampaui (Error 429)" 
          : isGatewayTimeout 
          ? "Koneksi Mengalami Jeda / Timeout (Gateway 504)" 
          : isAuthError 
          ? "Akses API Key Ditolak" 
          : isModelNotFound
          ? "Model Tidak Tersedia (404)"
          : "Kendala Layanan AI",
        message: isQuotaError
          ? "Batas permintaan (RPM/TPM) pada API Key Gemini Anda telah tercapai saat ini. Silakan tunggu beberapa detik hingga reset atau masukkan beberapa API Key di Pengaturan untuk rotasi otomatis."
          : isGatewayTimeout
          ? "Model membutuhkan waktu lebih lama untuk memproses alur cerita atau jaringan mengalami jeda sejenak. Silakan klik 'Coba Ulangi' atau alihkan model."
          : isAuthError
          ? errorMessage
          : isModelNotFound
          ? errorMessage
          : `Terjadi kendala saat menghubungkan ke server model: ${errorMessage}`,
        canRetry: true,
        canContinue: true
      };

      setSessions(prev => prev.map(s => {
        if (s.id === activeSessionId) {
          const newMsgs = [...s.messages];
          const prevMsg = newMsgs[newMsgs.length - 1];
          // Preserve any text or reasoning already streamed
          const preservedText = prevMsg?.text || "";
          const preservedThought = prevMsg?.thinkingThought;

          newMsgs[newMsgs.length - 1] = { 
            ...prevMsg,
            role: "model", 
            text: preservedText,
            thinkingThought: preservedThought,
            warningNotice: catchWarningNotice
          };
          return { ...s, messages: newMsgs };
        }
        return s;
      }));

      // AUTO-REGENERATE HOOK FOR CAUGHT ERROR: Toggle stays ON and keeps retrying!
      if (autoRegenerateOnErrorRef.current) {
        console.log("[AUTO-REGENERATE] Caught generation error. Toggle stays ON. Scheduling next retry attempt with key rotation...");
        scheduleAutoRetryRef.current?.(catchWarningNotice?.title || catchWarningNotice?.message || errorMessage);
      }
    } finally {
      if (generationRunIdRef.current === runId) {
        setIsTyping(false);
        if (generationAbortControllerRef.current === abortController) {
          generationAbortControllerRef.current = null;
        }
      }
    }
  };
  triggerAIResponseRef.current = triggerAIResponse;

  // Auto-Regenerate Controllers
  const cancelAutoRegenerate = useCallback((manual = true) => {
    if (autoRetryTimerRef.current) {
      clearTimeout(autoRetryTimerRef.current);
      autoRetryTimerRef.current = null;
    }
    if (autoRetryCountdownIntervalRef.current) {
      clearInterval(autoRetryCountdownIntervalRef.current);
      autoRetryCountdownIntervalRef.current = null;
    }
    setAutoRetryState(null);
    retryAttemptCountRef.current = 0;
    if (manual) {
      setAutoRegenerateOnError(false);
      autoRegenerateOnErrorRef.current = false;
      setToast({ message: "Auto-regenerate dinonaktifkan.", type: "success" });
    }
  }, []);

  const previousActiveSessionIdRef = useRef(activeSessionId);
  useEffect(() => {
    if (previousActiveSessionIdRef.current === activeSessionId) return;
    previousActiveSessionIdRef.current = activeSessionId;
    generationRunIdRef.current += 1;
    generationAbortControllerRef.current?.abort();
    generationAbortControllerRef.current = null;
    setIsTyping(false);
    cancelAutoRegenerate(false);
  }, [activeSessionId, cancelAutoRegenerate]);

  const scheduleAutoRetry = useCallback((errorReason: string) => {
    if (!autoRegenerateOnErrorRef.current) return;

    if (autoRetryTimerRef.current) clearTimeout(autoRetryTimerRef.current);
    if (autoRetryCountdownIntervalRef.current) clearInterval(autoRetryCountdownIntervalRef.current);

    const nextAttempt = (retryAttemptCountRef.current || 0) + 1;
    retryAttemptCountRef.current = nextAttempt;

    // Safety guard: max 30 attempts to avoid runaway infinite loops if internet is down
    if (nextAttempt > 30) {
      cancelAutoRegenerate(false);
      setAutoRegenerateOnError(false);
      autoRegenerateOnErrorRef.current = false;
      setToast({
        message: "Auto-regenerate dijeda: Telah mencapai batas 30 percobaan tanpa respons berhasil. Periksa koneksi atau kunci API Anda.",
        type: "error"
      });
      return;
    }

    // Delay 3 seconds between retries to allow rate limits & API key cooldowns to reset
    let countdownSec = 3;
    setAutoRetryState({
      isWaiting: true,
      attempt: nextAttempt,
      countdown: countdownSec,
      errorMessage: errorReason
    });

    autoRetryCountdownIntervalRef.current = setInterval(() => {
      countdownSec -= 1;
      if (countdownSec <= 0) {
        if (autoRetryCountdownIntervalRef.current) {
          clearInterval(autoRetryCountdownIntervalRef.current);
          autoRetryCountdownIntervalRef.current = null;
        }
      } else {
        setAutoRetryState(prev => prev ? { ...prev, countdown: countdownSec } : null);
      }
    }, 1000);

    autoRetryTimerRef.current = setTimeout(async () => {
      setAutoRetryState(null);
      if (!autoRegenerateOnErrorRef.current) return;
      console.log(`[AUTO-REGENERATE] Auto-regenerating attempt #${nextAttempt} (Reason: ${errorReason})...`);
      
      const currentActiveId = activeSessionIdRef.current;
      const currentSess = sessionsRef.current.find(s => s.id === currentActiveId);
      if (currentSess && currentSess.messages && currentSess.messages.length > 0) {
        const msgs = [...currentSess.messages];
        if (msgs[msgs.length - 1].role === "model") {
          await triggerAIResponseRef.current(msgs, true);
        }
      }
    }, 3200);
  }, [cancelAutoRegenerate]);

  // Keep scheduleAutoRetryRef in sync
  scheduleAutoRetryRef.current = scheduleAutoRetry;

  const toggleAutoRegenerate = useCallback(() => {
    if (autoRegenerateOnError) {
      cancelAutoRegenerate(true);
    } else {
      setAutoRegenerateOnError(true);
      autoRegenerateOnErrorRef.current = true;
      retryAttemptCountRef.current = 0;
      setToast({
        message: "Auto-regenerate Aktif: AI akan otomatis mencoba ulang dan merotasi kunci API saat error hingga respons sempurna.",
        type: "success"
      });

      // If the current last message has an error, warning, or is empty, start retry right now!
      const currentActiveId = activeSessionIdRef.current;
      const currentSess = sessionsRef.current.find(s => s.id === currentActiveId);
      if (currentSess && currentSess.messages && currentSess.messages.length > 0) {
        const lastMsg = currentSess.messages[currentSess.messages.length - 1];
        if (lastMsg.role === "model") {
          const hasError = Boolean(
            lastMsg.warningNotice ||
            !lastMsg.text ||
            lastMsg.text.trim().length === 0 ||
            lastMsg.text.includes("diblokir oleh Safety Filter")
          );
          if (hasError) {
            scheduleAutoRetry(lastMsg.warningNotice?.title || lastMsg.warningNotice?.message || "Respons sebelumnya mengalami kendala.");
          }
        }
      }
    }
  }, [autoRegenerateOnError, cancelAutoRegenerate, scheduleAutoRetry]);

  const handleContinueMessage = async (targetIdx?: number) => {
    if (!activeSession) return;
    const msgs = activeSession.messages;
    const idx = (typeof targetIdx === "number" && targetIdx >= 0 && targetIdx < msgs.length)
      ? targetIdx
      : msgs.length - 1;
    const targetMsg = msgs[idx];
    if (!targetMsg || targetMsg.role !== "model") return;

    setIsTyping(true);
    try {
      // Clear warning notice on the message while continuing
      setSessions(prev => prev.map(s => {
        if (s.id === activeSessionId) {
          const newMsgs = [...s.messages];
          newMsgs[idx] = { ...newMsgs[idx], warningNotice: undefined };
          return { ...s, messages: newMsgs };
        }
        return s;
      }));

      const isReasoningOnly = Boolean(targetMsg.thinkingThought && (!targetMsg.text || targetMsg.text.trim().length < 50));

      const continuationPrompt = isReasoningOnly
        ? "[Lanjutkan langsung dengan dialog dan tindakan karakter cerita Anda secara lengkap sesuai alur pemikiran di atas, 100% in-character tanpa mengulang pemikiran meta]"
        : `Lanjutkan secara langsung dan alami kalimat dan narasi cerita berikut tanpa mengulang apa yang sudah tertulis sebelumnya. DILARANG menulis header tanggal/waktu/lokasi baru dan DILARANG memulai giliran/adegan baru—langsung sambung tepat dari kata terakhir berikut:\n"${targetMsg.text.slice(-300)}"`;

      const messagesToSend: ChatMessage[] = [
        ...msgs.slice(0, idx),
        { role: "model", text: targetMsg.text, thinkingThought: targetMsg.thinkingThought },
        { role: "user", text: continuationPrompt }
      ];

      const currentSettings = {
        ...getEffectiveSettings(),
        sceneContextLabel: activeSession?.sceneBgLabel || "",
      };
      const stream = generateChatResponseStream(messagesToSend, currentSettings, activeSession?.lorebook, activeSession?.id);
      let continuationAdded = "";
      let newWarning: any = null;
      let lastUpdateTime = 0;

      for await (const chunk of stream) {
        if (chunk.type === "text") {
          continuationAdded += chunk.text;
          if (Date.now() - lastUpdateTime > 35) {
            lastUpdateTime = Date.now();
            setSessions(prev => prev.map(s => {
              if (s.id === activeSessionId) {
                const newMsgs = [...s.messages];
                const cleanAdded = continuationAdded.replace(/^[\.\s]+/, " ");
                const updatedText = isReasoningOnly ? continuationAdded : (targetMsg.text + cleanAdded);
                newMsgs[idx] = {
                  ...newMsgs[idx],
                  text: updatedText
                };
                return { ...s, messages: newMsgs };
              }
              return s;
            }));
          }
        } else if (chunk.type === "warning") {
          newWarning = chunk.warningNotice;
        } else if (chunk.type === "error") {
          newWarning = chunk.warningNotice || { type: "spike", title: "Gangguan Layanan", message: chunk.error || "Gagal menyambung kalimat." };
        }
      }

      setSessions(prev => prev.map(s => {
        if (s.id === activeSessionId) {
          const newMsgs = [...s.messages];
          const cleanAdded = continuationAdded.replace(/^[\.\s]+/, " ");
          const updatedText = isReasoningOnly 
            ? (continuationAdded || targetMsg.text) 
            : (targetMsg.text + cleanAdded);
          
          const finalTrimmed = updatedText.trim();
          const finalLastChar = finalTrimmed.slice(-1);
          const terminalPunc = new Set(['.', '!', '?', '"', "'", '*', ')', ']', '`', '~', '”', '’', '…']);
          const isStillCut = finalTrimmed.length > 20 && !terminalPunc.has(finalLastChar);

          let finalNotice = newWarning;
          if (!finalNotice && isStillCut) {
            finalNotice = {
              type: "max_tokens",
              code: "MAX_TOKENS",
              title: "Respons Terhenti di Tengah Kalimat (Batas Output Token)",
              message: "Kalimat cerita masih terhenti di tengah jalan. Klik tombol '⚡ Lanjutkan' lagi untuk menyambung teks.",
              canContinue: true,
              canRetry: true
            };
          }

          newMsgs[idx] = {
            ...newMsgs[idx],
            text: updatedText,
            warningNotice: finalNotice
          };
          return { ...s, messages: newMsgs };
        }
        return s;
      }));
      setToast({ message: "Berhasil menyambung kalimat cerita!", type: "success" });
    } catch (contErr: any) {
      console.warn("handleContinueMessage failed:", contErr);
      setToast({ message: "Gagal menyambung narasi: " + (contErr?.message || String(contErr)), type: "error" });
    } finally {
      setIsTyping(false);
    }
  };

  const handlePlayAudio = async (idx: number, text: string) => {
    if (playingAudioIdx === idx && audioSource) {
      // Stop playing
      audioSource.source.stop();
      setAudioSource(null);
      setPlayingAudioIdx(null);
      return;
    }

    if (audioSource) {
      audioSource.source.stop();
    }

    if (!activeSession) return;
    const msg = activeSession.messages[idx];
    if (!msg) return;

    // Ensure the message has a unique ID
    let msgId = msg.id;
    if (msg.variants && msg.activeVariantIndex !== undefined) {
      msgId = msg.variants[msg.activeVariantIndex]?.id || msgId;
    }
    
    if (!msgId) {
      msgId = safeRandomUUID();
      msg.id = msgId;
      setSessions(prev => prev.map(s => s.id === activeSessionId ? { ...s, messages: [...s.messages] } : s));
    }

    setPlayingAudioIdx(idx);

    try {
      // Check local cache first
      let base64 = await getCachedAudio(msgId);
      
      if (!base64) {
        setIsGeneratingTTS(true);
        base64 = await generateTTS(text, settings);
        if (base64) {
          await cacheAudio(msgId, base64);
        }
      }

      if (base64) {
        const playingAudioObj = await playPCMBase64(base64, settings.volume ?? 1.0, settings.ttsPitch ?? "adult", settings.studioPolish ?? true);
        setAudioSource(playingAudioObj);
        playingAudioObj.source.onended = () => {
          setPlayingAudioIdx(null);
          setAudioSource(null);
        };
      } else {
        setPlayingAudioIdx(null);
      }
    } catch (error: any) {
      console.error("TTS or Playback Error:", error);
      setToast({ message: "TTS Error: " + (error?.message || String(error)), type: "error" });
      setPlayingAudioIdx(null);
    } finally {
      setIsGeneratingTTS(false);
    }
  };

  sessionsRef.current = sessions;
  settingsRef.current = settings;
  activeSessionIdRef.current = activeSessionId;

  const summarizeSingleMessage = async (currentSessionId: string, idx: number): Promise<boolean> => {
    const currentSession = sessionsRef.current.find(s => s.id === currentSessionId);
    if (!currentSession || !currentSession.messages || !currentSession.messages[idx]) return false;
    const msg = currentSession.messages[idx];
    const text = msg.text;
    if (!text || !text.trim()) return false;
    const bubbleId = msg.id || safeRandomUUID();

    setSummarizingIdx(idx);

    const charName = currentSession.character?.name || "AI";
    // Grab the last 10 messages before idx for context
    const startIdx = Math.max(0, idx - 10);
    const precedingMessages = currentSession.messages.slice(startIdx, idx);
    const context = precedingMessages.map(m => {
      const sender = m.role === 'user' ? 'User' : charName;
      return `${sender}: ${m.text}`;
    }).join("\n\n");

    const allPreceding = currentSession.messages.slice(0, idx);

    const res = await fetch("/api/summarize", {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify({
        text,
        sourceBubbleId: bubbleId,
        context,
        lorebook: currentSession.lorebook || "",
        messages: allPreceding.map(m => ({ role: m.role, text: m.text })),
        settings: settingsRef.current
      })
    });

    if (!res.ok) {
      let errorMessage = "Terjadi kesalahan pada server.";
      try {
        const errData = await res.json();
        errorMessage = errData.error || errorMessage;
      } catch {
        try {
          errorMessage = await res.text();
        } catch {}
      }
      throw new Error(errorMessage);
    }

    const data = await res.json();
    if (data.error) {
      throw new Error(data.error);
    }

    const summary = data.summary;
    if (!summary || !summary.trim()) {
      throw new Error("Ringkasan kosong.");
    }

    // Dynamic In-Story Timestamping:
    // Extract date, month, year, and time directly from the roleplay response rather than real clock
    const storyTime = (data.storyTimestamp && data.storyTimestamp.source !== "fallback")
      ? data.storyTimestamp
      : resolveStoryTimestamp(text, {
          precedingMessages: allPreceding.map(m => ({ role: m.role, text: m.text })),
          existingLorebook: currentSession.lorebook
        });
    const timestamp = storyTime.formatted;
    const newEntry = `- [Event ${timestamp}]: ${summary.trim()}`;
    let updatedFullLorebook = "";

    const targetMsg = currentSession.messages[idx];

    setSessions(prev => {
      const nextSessions = prev.map(s => {
        if (s.id === currentSessionId) {
          const currentLorebook = s.lorebook || "";
          const prefix = currentLorebook.trim() ? "\n\n" : "";
          const newLorebook = currentLorebook + prefix + newEntry;
          updatedFullLorebook = newLorebook;
          const newMsgs = [...s.messages];
          if (newMsgs[idx]) {
            const updatedMsg = {
              ...newMsgs[idx],
              id: bubbleId,
              isSummarized: true,
              summary: summary.trim()
            };
            if (updatedMsg.variants && updatedMsg.activeVariantIndex !== undefined) {
              const updatedVariants = [...updatedMsg.variants];
              if (updatedVariants[updatedMsg.activeVariantIndex]) {
                updatedVariants[updatedMsg.activeVariantIndex] = {
                  ...updatedVariants[updatedMsg.activeVariantIndex],
                  id: bubbleId,
                  isSummarized: true,
                  summary: summary.trim()
                };
                updatedMsg.variants = updatedVariants;
              }
            }
            newMsgs[idx] = updatedMsg;
          }
          return { ...s, lorebook: newLorebook, messages: newMsgs };
        }
        return s;
      });
      sessionsRef.current = nextSessions;
      return nextSessions;
    });

    // Incremental summary update directly in memory cache & vector database (awaited for auto vectorization)
    try {
      const syncRes = await notifyIncrementalSummary(currentSessionId, newEntry, updatedFullLorebook, {
        sourceBubbleId: bubbleId,
        summaryText: summary.trim(),
        timestamp,
        characterName: currentSession.character?.name || currentSession.name,
        settings: settingsRef.current || settings
      });
      if (syncRes.vectorGenerated) {
        console.log(`[AUTO-VECTOR] Successfully auto-vectored summary for bubble ${bubbleId} (${syncRes.vectorDimension}d via ${syncRes.modelUsed || "embedding model"})`);
      } else {
        console.log(`[AUTO-CHUNK] Summary for bubble ${bubbleId} synced to Lorebook & BM25 memory cache.`);
      }
    } catch (err) {
      console.warn("Incremental summary & auto-vector sync notice:", err);
    }

    return true;
  };

  const handleSummarize = async (idx: number, _text?: string) => {
    const currentActiveSessionId = activeSessionIdRef.current;
    if (!currentActiveSessionId) return;
    try {
      await summarizeSingleMessage(currentActiveSessionId, idx);
      setToast({ message: "Ringkasan & Vektor berhasil disimpan ke Lorebook & Memory Database!", type: "success" });
    } catch (error: any) {
      console.error(error);
      setToast({ message: "Gagal merangkum respon: " + (error?.message || String(error)), type: "error" });
    } finally {
      setSummarizingIdx(null);
    }
  };

  const handleTestMemoryLookup = async (sampleQuery?: string) => {
    const q = sampleQuery !== undefined ? sampleQuery : testerQuery;
    if (!activeSession) return;
    setIsInspecting(true);
    try {
      const res = await fetch("/api/lorebook/inspect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          lorebook: activeSession.lorebook || "",
          query: q,
          recentMessages: activeSession.messages.slice(-Math.max(5, contextMessageCount || 10)).map(m => ({ role: m.role, text: m.text })),
          sessionId: activeSession.id,
          apiKey: settings?.apiKey,
        }),
      });
      if (res.ok) {
        const data = await res.json();
        setInspectionResult(data.inspection);
      }
    } catch (e) {
      console.error("Test memory lookup error:", e);
    } finally {
      setIsInspecting(false);
    }
  };

  const handleStopSummaryAll = () => {
    cancelSummaryAllRef.current = true;
  };

  const handleSummaryAll = async () => {
    const currentActiveSessionId = activeSessionIdRef.current;
    if (!currentActiveSessionId) return;
    if (isSummarizingAll) return;

    const currentSession = sessionsRef.current.find(s => s.id === currentActiveSessionId);
    if (!currentSession || !currentSession.messages || currentSession.messages.length === 0) {
      setToast({ message: "Tidak ada pesan dalam obrolan ini.", type: "error" });
      return;
    }

    const messages = currentSession.messages;

    // Find the last summarized response
    let lastSummarizedIdx = -1;
    for (let i = 0; i < messages.length; i++) {
      const m = messages[i];
      if (m.role === "model" && (m.isSummarized || m.summary)) {
        lastSummarizedIdx = i;
      }
    }

    // Collect all model responses to summarize starting from after the last summarized response
    const targetIndices: number[] = [];
    const startIndex = lastSummarizedIdx !== -1 ? lastSummarizedIdx + 1 : 0;
    for (let i = startIndex; i < messages.length; i++) {
      const m = messages[i];
      if (m.role === "model" && m.text && m.text.trim()) {
        if (!m.isSummarized && !m.summary) {
          targetIndices.push(i);
        }
      }
    }

    // If none found after lastSummarizedIdx, check if there are any unsummarized model messages anywhere in the chat
    if (targetIndices.length === 0) {
      for (let i = 0; i < messages.length; i++) {
        const m = messages[i];
        if (m.role === "model" && m.text && m.text.trim() && !m.isSummarized && !m.summary) {
          targetIndices.push(i);
        }
      }
    }

    if (targetIndices.length === 0) {
      setToast({ message: "Semua respon AI sudah diringkas dalam Lorebook!", type: "success" });
      return;
    }

    setIsSummarizingAll(true);
    cancelSummaryAllRef.current = false;
    setSummaryAllProgress({ current: 0, total: targetIndices.length });
    setToast({
      message: `Memulai Auto Summarization & Vectorization untuk ${targetIndices.length} respon AI (dari atas ke bawah)...`,
      type: "success"
    });

    let successCount = 0;
    try {
      for (let step = 0; step < targetIndices.length; step++) {
        if (cancelSummaryAllRef.current) {
          break;
        }
        const targetIdx = targetIndices[step];
        setSummaryAllProgress({ current: step + 1, total: targetIndices.length });

        try {
          const ok = await summarizeSingleMessage(currentActiveSessionId, targetIdx);
          if (ok) successCount++;
        } catch (err: any) {
          console.error(`Gagal merangkum respon indeks ${targetIdx}:`, err);
        }

        // Polite delay between calls (700ms) to respect Gemini API rate limits
        if (step < targetIndices.length - 1 && !cancelSummaryAllRef.current) {
          await new Promise(r => setTimeout(r, 700));
        }
      }

      if (cancelSummaryAllRef.current) {
        setToast({
          message: `Auto Summarization dihentikan. Berhasil merangkum & mem-vektor ${successCount} dari ${targetIndices.length} respon.`,
          type: "success"
        });
      } else if (successCount > 0) {
        setToast({
          message: `Berhasil merangkum dan mem-vektor otomatis ${successCount} respon AI ke dalam Lorebook & database memori!`,
          type: "success"
        });
      } else {
        setToast({
          message: "Gagal merangkum respon. Silakan periksa koneksi atau API Key Anda.",
          type: "error"
        });
      }
    } catch (err: any) {
      console.error("Summary All error:", err);
      setToast({ message: "Error saat Summary All: " + (err?.message || err), type: "error" });
    } finally {
      setIsSummarizingAll(false);
      setSummarizingIdx(null);
      setSummaryAllProgress(null);
    }
  };

  const handleSendMessage = async () => {
    if (!input.trim() || !activeSession) return;

    const userMsg: ChatMessage = { id: safeRandomUUID(), role: "user", text: input };
    const updatedMessages = [...activeSession.messages, userMsg];
    
    setSessions(prev => prev.map(s => 
      s.id === activeSessionId ? { ...s, messages: updatedMessages, name: s.messages.length === 0 ? input.slice(0, 20) : s.name } : s
    ));
    setInput("");
    
    await triggerAIResponse(updatedMessages);
  };

  const handleRegenerate = async () => {
    if (!activeSession) return;
    const msgs = [...activeSession.messages];
    if (msgs.length === 0 || msgs[msgs.length - 1].role !== "model") return;
    await triggerAIResponse(msgs, true);
  };

  const handleDeleteMessage = (index: number) => {
    if (!activeSession) return;
    const currentSessionId = activeSession.id;
    const msgs = [...activeSession.messages];
    const targetMsg = msgs[index];
    const msgId = targetMsg?.id;
    if (msgId) {
      clearCachedAudio(msgId).catch(err => console.warn("Failed to clear audio cache on delete:", err));
      if (targetMsg.isSummarized || targetMsg.summary) {
        removeSummaryChunkApi(currentSessionId, msgId).catch(err => console.warn("Failed to remove summary chunk:", err));
      }
    }
    msgs.splice(index, 1);
    setSessions(prev => prev.map(s => s.id === currentSessionId ? { ...s, messages: msgs } : s));
  };

  const handleOpenEditSummary = (idx: number, bubbleId: string, currentSummary: string) => {
    setEditingSummaryMsg({ idx, bubbleId, summary: currentSummary });
  };

  const handleSaveEditedSummary = async (idx: number, bubbleId: string, newSummary: string) => {
    if (!activeSession) return;
    const currentSessionId = activeSession.id;
    const trimmedSummary = newSummary.trim();
    if (!trimmedSummary) {
      await handleDeleteSummary(idx, bubbleId);
      return;
    }

    let updatedFullLorebook = activeSession.lorebook || "";
    const msgs = [...activeSession.messages];
    const targetMsg = msgs[idx];
    if (!targetMsg) return;

    const oldSummary = targetMsg.summary;
    if (oldSummary && updatedFullLorebook.includes(oldSummary)) {
      updatedFullLorebook = updatedFullLorebook.replace(oldSummary, trimmedSummary);
    } else {
      updatedFullLorebook = updatedFullLorebook ? `${updatedFullLorebook}\n\n- [Event]: ${trimmedSummary}` : `- [Event]: ${trimmedSummary}`;
    }

    const updatedMsg = { ...targetMsg, id: bubbleId, isSummarized: true, summary: trimmedSummary };
    msgs[idx] = updatedMsg;

    setSessions(prev => prev.map(s => s.id === currentSessionId ? { ...s, lorebook: updatedFullLorebook, messages: msgs } : s));

    // Update chunk in both BM25 and Vector indexes on server
    await notifyIncrementalSummary(currentSessionId, `- [Event]: ${trimmedSummary}`, updatedFullLorebook, {
      sourceBubbleId: bubbleId,
      summaryText: trimmedSummary,
      characterName: activeSession.character?.name || activeSession.name,
      settings: settingsRef.current || settings
    });

    setToast({ message: "Ringkasan berhasil diperbarui di Lorebook & kedua indeks!", type: "success" });
    setEditingSummaryMsg(null);
  };

  const handleDeleteSummary = async (idx: number, bubbleId: string) => {
    if (!activeSession) return;
    const currentSessionId = activeSession.id;
    const msgs = [...activeSession.messages];
    const targetMsg = msgs[idx];
    if (!targetMsg) return;

    const oldSummary = targetMsg.summary;
    let updatedLorebook = activeSession.lorebook || "";
    if (oldSummary && updatedLorebook.includes(oldSummary)) {
      updatedLorebook = updatedLorebook
        .split('\n')
        .filter(line => !line.includes(oldSummary))
        .join('\n')
        .trim();
    }

    const updatedMsg = { ...targetMsg, isSummarized: false, summary: undefined };
    msgs[idx] = updatedMsg;

    setSessions(prev => prev.map(s => s.id === currentSessionId ? { ...s, lorebook: updatedLorebook, messages: msgs } : s));

    // Remove from both BM25 and Vector indexes on server
    await removeSummaryChunkApi(currentSessionId, bubbleId);

    setToast({ message: "Ringkasan dan chunk memori berhasil dihapus dari kedua indeks!", type: "success" });
    setEditingSummaryMsg(null);
  };

  const saveEditMessage = (index: number, newText: string) => {
    if (!activeSession) return;
    const msgs = [...activeSession.messages];
    const originalMsg = msgs[index];
    const originalId = originalMsg?.id;
    if (originalId) {
      clearCachedAudio(originalId).catch(err => console.warn("Failed to clear audio cache on edit:", err));
      if (originalMsg.isSummarized || originalMsg.summary) {
        removeSummaryChunkApi(activeSession.id, originalId).catch(err => console.warn("Failed to remove old summary chunk on edit:", err));
      }
    }
    const newId = safeRandomUUID();
    const updatedMsg = { ...msgs[index], text: newText, id: newId, isSummarized: false, summary: undefined };
    if (updatedMsg.variants && updatedMsg.variants.length > 0 && updatedMsg.activeVariantIndex !== undefined) {
      const activeIdx = updatedMsg.activeVariantIndex;
      const updatedVariants = [...updatedMsg.variants];
      if (updatedVariants[activeIdx]) {
        updatedVariants[activeIdx] = {
          ...updatedVariants[activeIdx],
          text: newText,
          id: newId,
          isSummarized: false,
          summary: undefined
        };
        updatedMsg.variants = updatedVariants;
      }
    }
    msgs[index] = updatedMsg;
    setSessions(prev => prev.map(s => s.id === activeSessionId ? { ...s, messages: msgs } : s));
    setEditingMessageIdx(null);
  };

  const exportChatLog = async () => {
    if (!activeSession) return;
    
    try {
      // 1. Gather all message IDs, including from variants, to export their audio caches safely
      const messageIds: string[] = [];
      for (const m of activeSession.messages) {
        if (m.id) messageIds.push(m.id);
        if (m.variants && m.variants.length > 0) {
          m.variants.forEach(v => {
            if (v.id) messageIds.push(v.id);
          });
        }
      }
      
      let cachedAudios: Record<string, string> = {};
      try {
        cachedAudios = await exportAudioCacheForSession(messageIds, 6000000);
      } catch (audioErr) {
        console.warn("Audio cache export note:", audioErr);
      }

      // 2. Extract vectored lorebook bundle from memory engine or session
      let vectoredLorebook = activeSession.vectoredLorebook || null;
      try {
        const engineVectored = lorebookMemoryEngine.exportVectoredSession(activeSession.id);
        if (engineVectored && engineVectored.batches && engineVectored.batches.length > 0) {
          vectoredLorebook = engineVectored;
        }
      } catch (vecErr) {
        console.warn("Vectored lorebook export note:", vecErr);
      }

      const exportData = {
        ...activeSession,
        systemPrompt: activeSession.systemPrompt || settings.systemPrompt,
        lorebook: activeSession.lorebook || "",
        vectoredLorebook: vectoredLorebook,
        cachedAudios: cachedAudios,
        bundleVersion: 2,
        exportedAt: new Date().toISOString()
      };

      const safeName = (activeSession.character?.name || activeSession.name || "obrolan")
        .replace(/[/\\?%*:|"<>]/g, '_')
        .trim();
      const filename = `${safeName}_bundle.json`;

      downloadJsonBundle(filename, exportData);

      const batchCount = vectoredLorebook?.totalBatches || vectoredLorebook?.batches?.length || 0;
      setToast({ 
        message: batchCount > 0 
          ? `Ekspor Obrolan & Vectored Lorebook (${batchCount} batch vector) Berhasil!` 
          : "Ekspor Obrolan & Lorebook Berhasil!", 
        type: "success" 
      });
    } catch (err: any) {
      console.error("Export chat bundle error:", err);
      // Emergency fallback: export clean JSON without audio cache
      try {
        let vectoredLorebook = activeSession.vectoredLorebook || null;
        try {
          const engineVectored = lorebookMemoryEngine.exportVectoredSession(activeSession.id);
          if (engineVectored) vectoredLorebook = engineVectored;
        } catch (_) {}

        const fallbackData = {
          id: activeSession.id,
          name: activeSession.name,
          messages: activeSession.messages,
          character: activeSession.character,
          avatarUrl: activeSession.avatarUrl,
          lorebook: activeSession.lorebook || "",
          systemPrompt: activeSession.systemPrompt || settings.systemPrompt,
          vectoredLorebook: vectoredLorebook,
          bundleVersion: 2,
          exportedAt: new Date().toISOString()
        };
        const safeName = (activeSession.name || "obrolan").replace(/[/\\?%*:|"<>]/g, '_').trim();
        downloadJsonBundle(`${safeName}_bundle.json`, fallbackData);
        setToast({ message: "Ekspor Obrolan & Lorebook Berhasil (Audio dilewati untuk stabilitas)", type: "success" });
      } catch (fatalErr: any) {
        setToast({ message: "Gagal mengekspor obrolan: " + (fatalErr.message || "Error memori"), type: "error" });
      }
    }
  };

  const stableOnEditStart = useEventCallback((i: number) => { setEditingMessageIdx(i); });
  const stableOnEditCancel = useEventCallback(() => setEditingMessageIdx(null));
  const stableSaveEditMessage = useEventCallback(saveEditMessage);
  const stableHandleRegenerate = useEventCallback(handleRegenerate);
  const stableHandleContinueMessage = useEventCallback(handleContinueMessage);
  const handleSwitchModelToFlash = () => {
    setSettings(prev => ({ ...prev, model: "gemini-2.5-flash" }));
    setToast({ message: "Model dialihkan ke Gemini 2.5 Flash yang lebih responsif & stabil!", type: "success" });
  };
  const stableHandleSwitchModelToFlash = useEventCallback(handleSwitchModelToFlash);
  const stableOpenSettings = useEventCallback(() => setIsSettingsOpen(true));
  const stableHandleDeleteMessage = useEventCallback(handleDeleteMessage);
  const stableHandlePlayAudio = useEventCallback(handlePlayAudio);
  const stableHandleSummarize = useEventCallback(handleSummarize);
  const stableHandleOpenEditSummary = useEventCallback(handleOpenEditSummary);
  const stableHandleDeleteSummary = useEventCallback(handleDeleteSummary);
  const stableHandleSwitchVariant = useEventCallback((idx: number, direction: number) => {
    if (!activeSession) return;
    setSessions(prev => prev.map(s => {
      if (s.id !== activeSessionId) return s;
      const newMsgs = [...s.messages];
      let msgToUpdate = { ...newMsgs[idx] };
      if (msgToUpdate.variants && msgToUpdate.variants.length > 1 && msgToUpdate.activeVariantIndex !== undefined) {
        let newIndex = msgToUpdate.activeVariantIndex + direction;
        if (newIndex < 0) newIndex = msgToUpdate.variants.length - 1;
        if (newIndex >= msgToUpdate.variants.length) newIndex = 0;
        
        const selectedVariant = msgToUpdate.variants[newIndex];
        msgToUpdate = {
          ...msgToUpdate,
          ...selectedVariant,
          activeVariantIndex: newIndex
        };
        newMsgs[idx] = msgToUpdate;
      }
      return { ...s, messages: newMsgs };
    }));
  });

  return (
    <div className="flex h-screen bg-[#12080d] text-gray-100 font-sans overflow-hidden relative">
      {/* Background Image Layer - Hardware accelerated & CPU/GPU optimized for tablets & mobile */}
      {(() => {
        const displayedBgImage = (settings.autoSceneBg && activeSession?.sceneBgImage)
          ? activeSession.sceneBgImage
          : settings.chatBgImage;
        if (!displayedBgImage) return null;
        return (
          <div 
            className="fixed inset-0 pointer-events-none z-0 overflow-hidden" 
            aria-hidden="true"
            style={{
              // Avoid pinning a full-screen image to its own GPU layer while idle.
              // The browser can still promote it temporarily for the opacity transition.
              contain: "strict",
            }}
          >
            <div 
              className="w-full h-full bg-cover bg-center bg-no-repeat"
              style={{
                backgroundImage: `url("${displayedBgImage}")`,
                opacity: Math.max(0, Math.min(100, settings.chatBgOpacity ?? 35)) / 100,
                filter: (settings.chatBgBlur ?? 0) > 0 ? `blur(${settings.chatBgBlur}px)` : "none",
                transform: (settings.chatBgBlur ?? 0) > 0 ? "scale(1.05)" : "none",
                transition: "opacity 0.5s ease",
              }}
            />
          </div>
        );
      })()}

      {toast && (
        <div className={cn(
          "fixed top-5 left-1/2 -translate-x-1/2 z-[70] px-4 py-3 rounded-xl shadow-2xl flex items-center gap-3 border transition-all duration-300 bg-[#2d1b24] border-[#452a38]",
          toast.type === "success" ? "text-green-400 border-green-500/30" : "text-red-400 border-red-500/30"
        )}>
          {toast.type === "success" ? <Check size={18} className="text-green-400" /> : <X size={18} className="text-red-400" />}
          <span className="text-sm font-medium">{toast.message}</span>
        </div>
      )}
      {/* Mobile Backdrop overlay when sidebar is open */}
      {isSidebarOpen && (
        <div 
          className="fixed inset-0 bg-black/60 z-20 md:hidden transition-opacity duration-300"
          onClick={() => setIsSidebarOpen(false)}
        />
      )}

      {/* Sidebar - Collapsible on both Mobile and Desktop */}
      <div 
        className={cn(
          "fixed inset-y-0 left-0 z-30 w-72 bg-[#170911]/95 md:bg-[#170911]/92 border-r border-[#4a2638]/70 transform transition-all duration-300 ease-in-out flex flex-col shadow-2xl shrink-0",
          "md:relative md:z-20 md:shadow-none",
          isSidebarOpen 
            ? "translate-x-0 opacity-100 md:w-72" 
            : "-translate-x-full opacity-0 pointer-events-none md:w-0 md:border-r-0 md:opacity-0 md:-translate-x-full overflow-hidden"
        )}
        style={{
          contain: "content",
        }}
      >
        <div className="p-5 flex items-center justify-between border-b border-[#3d1f2e]/60 bg-gradient-to-b from-[#25121e]/80 to-transparent">
          <h1 className="text-lg font-bold tracking-wide text-transparent bg-clip-text bg-gradient-to-r from-pink-400 to-rose-400">Tavern Gemini</h1>
          <button 
            className="text-gray-400 hover:text-white p-1 hover:bg-[#38222d]/60 rounded-lg transition-colors cursor-pointer" 
            onClick={() => setIsSidebarOpen(false)}
            title="Sembunyikan Sidebar"
            aria-label="Sembunyikan Sidebar"
          >
            <X size={20} />
          </button>
        </div>
        
        <div className="p-4 space-y-2.5">
          <button 
            onClick={createNewSession}
            className="w-full flex items-center justify-center gap-2 px-4 py-2.5 bg-gradient-to-r from-pink-600 to-pink-700 hover:from-pink-500 hover:to-pink-600 text-white rounded-xl transition-all shadow-lg shadow-pink-900/20 text-sm font-semibold active:scale-[0.98] cursor-pointer"
          >
            <Plus size={17} />
            <span>Obrolan Baru</span>
          </button>
          
          {/* Grouped Import Actions */}
          <div className="grid grid-cols-2 gap-2 pt-0.5">
            <button 
              onClick={() => fileInputRef.current?.click()}
              className="flex items-center justify-center gap-1.5 px-2.5 py-2 border border-[#452a38]/80 hover:bg-[#2d1b24] bg-[#23151c]/70 hover:border-pink-500/30 text-gray-300 hover:text-white rounded-xl transition-all text-xs font-medium cursor-pointer"
              title="Impor Karakter dari file gambar PNG Tavern"
            >
              <Upload size={13} className="text-pink-400 shrink-0" />
              <span className="truncate">Karakter (.png)</span>
            </button>
            <input 
              type="file" 
              accept=".png" 
              className="hidden" 
              ref={fileInputRef} 
              onChange={handleImportTavern} 
            />
            
            <button 
              onClick={() => fileInputTxtRef.current?.click()}
              className="flex items-center justify-center gap-1.5 px-2.5 py-2 border border-[#452a38]/80 hover:bg-[#2d1b24] bg-[#23151c]/70 hover:border-pink-500/30 text-gray-300 hover:text-white rounded-xl transition-all text-xs font-medium cursor-pointer"
              title="Impor Riwayat Obrolan dari berkas JSON"
            >
              <Upload size={13} className="text-pink-400 shrink-0" />
              <span className="truncate">Obrolan (.json)</span>
            </button>
            <input 
              type="file" 
              accept=".json" 
              className="hidden" 
              ref={fileInputTxtRef} 
              onChange={handleImportJson} 
            />
          </div>

          {/* Active Session Tools Moved from Header for Tidy Workspace */}
          {activeSession && (
            <div className="pt-2 border-t border-[#3d1f2e]/60 space-y-1.5 animate-fadeIn">
              <div className="text-[10px] font-bold text-gray-400 uppercase tracking-wider px-1 flex items-center justify-between">
                <span>Alat Sesi Aktif</span>
                <span className="text-[10px] text-pink-400/90 font-medium truncate max-w-[120px]">{activeSession.name}</span>
              </div>
              <div className="grid grid-cols-3 gap-1.5">
                <button 
                  onClick={() => setIsLorebookOpen(true)}
                  className="flex flex-col items-center justify-center gap-1 p-2 rounded-xl bg-[#23151c]/80 hover:bg-[#38222d] border border-pink-500/20 hover:border-pink-500/40 text-pink-300 hover:text-white transition-all text-[11px] font-medium cursor-pointer shadow-sm active:scale-95"
                  title="Lihat & Kelola Memory / Lorebook hasil ringkasan"
                >
                  <BookOpen size={14} className="text-pink-400" />
                  <span className="truncate w-full text-center">Lorebook</span>
                </button>

                <button 
                  onClick={() => setIsCharEditOpen(true)}
                  className="flex flex-col items-center justify-center gap-1 p-2 rounded-xl bg-[#23151c]/80 hover:bg-[#38222d] border border-[#452a38] hover:border-pink-500/30 text-gray-300 hover:text-white transition-all text-[11px] font-medium cursor-pointer shadow-sm active:scale-95"
                  title="Atur Avatar dan Deskripsi Karakter"
                >
                  <Bot size={14} className="text-pink-400" />
                  <span className="truncate w-full text-center">Karakter</span>
                </button>

                <button 
                  onClick={() => {
                    setBgUrlInput(settings.chatBgImage || "");
                    setIsBgModalOpen(true);
                  }}
                  className="flex flex-col items-center justify-center gap-1 p-2 rounded-xl bg-[#23151c]/80 hover:bg-[#38222d] border border-[#452a38] hover:border-pink-500/30 text-gray-300 hover:text-white transition-all text-[11px] font-medium cursor-pointer shadow-sm active:scale-95"
                  title="Atur Gambar Background Chat & Opacity"
                >
                  <ImageIcon size={14} className="text-pink-400" />
                  <span className="truncate w-full text-center">Wallpaper</span>
                </button>
              </div>
            </div>
          )}
        </div>

        <div className="flex-1 overflow-y-auto p-3 space-y-1 custom-scrollbar">
          {sessions.map(session => (
            <div
              key={session.id}
              className={cn(
                "group w-full flex items-center justify-between gap-2 px-3 py-2.5 rounded-xl text-left transition-all cursor-pointer",
                activeSessionId === session.id 
                  ? "bg-[#3e2030] text-white shadow-sm border border-pink-500/30" 
                  : "text-gray-400 hover:bg-[#2d1b24]/50 hover:text-gray-200"
              )}
              onClick={() => { if (editingChatId !== session.id) { handleSelectSession(session.id); } }}
            >
              <div className="flex items-center gap-3 flex-1 min-w-0">
                {session.avatarUrl ? (
                  <img src={session.avatarUrl} alt="" className="w-7 h-7 rounded-full object-cover shrink-0 ring-2 ring-[#452a38]" />
                ) : (
                  <div className="w-7 h-7 rounded-full bg-[#38222d]/80 flex items-center justify-center shrink-0">
                    <MessageSquare size={14} className="text-gray-400" />
                  </div>
                )}
                
                {editingChatId === session.id ? (
                  <input
                    autoFocus
                    value={editingChatName}
                    onChange={(e) => setEditingChatName(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') saveChatName(session.id);
                      if (e.key === 'Escape') setEditingChatId(null);
                    }}
                    onBlur={() => saveChatName(session.id)}
                    className="flex-1 bg-[#23151c] border border-pink-500/50 rounded px-2 py-1 text-sm text-white focus:outline-none focus:border-pink-500 min-w-0"
                    onClick={(e) => e.stopPropagation()}
                  />
                ) : (
                  <div className="truncate text-sm font-medium">{session.name}</div>
                )}
              </div>

              {editingChatId !== session.id && (
                <div className="flex items-center gap-1 opacity-100 md:opacity-0 md:group-hover:opacity-100 transition-opacity shrink-0">
                  <button
                    onClick={(e) => {
                      e.stopPropagation();
                      setEditingChatId(session.id);
                      setEditingChatName(session.name);
                    }}
                    className="p-1.5 text-gray-400 hover:text-pink-400 rounded-lg hover:bg-[#452a38]/80 transition-colors"
                    title="Ganti Nama"
                  >
                    <Edit2 size={14} />
                  </button>
                  <button
                    onClick={(e) => {
                      e.stopPropagation();
                      setChatToDelete(session.id);
                    }}
                    className="p-1.5 text-gray-400 hover:text-red-400 rounded-lg hover:bg-[#452a38]/80 transition-colors"
                    title="Hapus Obrolan"
                  >
                    <Trash2 size={14} />
                  </button>
                </div>
              )}
            </div>
          ))}
        </div>

        {/* Sidebar Footer Controls */}
        <div className="p-3.5 border-t border-[#3d1f2e]/60 space-y-2 bg-gradient-to-t from-[#180a12] to-[#180a12]/80">
          <button 
            onClick={() => setIsStatsOpen(true)}
            className="w-full flex items-center justify-between px-3.5 py-2 text-gray-300 hover:text-white hover:bg-[#38222d]/60 rounded-xl transition-colors text-xs font-medium bg-pink-950/15 border border-pink-500/10 cursor-pointer"
            title="Lihat statistik konsumsi data token model AI"
          >
            <div className="flex items-center gap-2">
              <BarChart3 size={15} className="text-pink-400" />
              <span>Statistik & Token Audit</span>
            </div>
          </button>
          <button 
            type="button"
            onClick={stableOpenSettings}
            aria-label="Buka Pengaturan Lengkap"
            className="w-full flex items-center justify-between px-3.5 py-2.5 text-gray-200 hover:text-white bg-[#25131e]/80 hover:bg-[#38222d] rounded-xl transition-all text-xs font-semibold border border-[#452a38] cursor-pointer shadow-sm active:scale-[0.98]"
          >
            <div className="flex items-center gap-2">
              <Settings size={15} className="text-pink-400" />
              <span>Pengaturan Lengkap</span>
            </div>
            <span className="text-[10px] text-pink-300 font-mono bg-pink-950/70 border border-pink-500/30 px-1.5 py-0.5 rounded">
              8 Menu
            </span>
          </button>
        </div>
      </div>

      {/* Main Chat Area - Ultra-lightweight alpha transparency (0% CPU blur overhead) */}
      <div className="flex-1 flex flex-col min-w-0 bg-[#12080d]/30 relative z-10">
        {/* Header */}
        <header className="h-16 flex items-center justify-between px-3 sm:px-4 border-b border-[#38222d]/70 bg-[#170a12]/92 sticky top-0 z-10 gap-2">
          <div className="flex items-center gap-2.5 min-w-0">
            <button 
              className="text-gray-400 hover:text-white p-2 hover:bg-[#38222d] rounded-lg transition-colors cursor-pointer shrink-0" 
              onClick={() => setIsSidebarOpen(prev => !prev)}
              title={isSidebarOpen ? "Sembunyikan Sidebar" : "Tampilkan Sidebar"}
              aria-label={isSidebarOpen ? "Sembunyikan Sidebar" : "Tampilkan Sidebar"}
            >
              <Menu size={20} />
            </button>
            <div className="flex items-center gap-2 min-w-0">
              {activeSession?.avatarUrl && (
                <img 
                  src={activeSession.avatarUrl} 
                  alt="" 
                  className="w-7 h-7 rounded-full object-cover shrink-0 ring-1 ring-pink-500/40 hidden sm:block" 
                />
              )}
              <h2 className="text-base sm:text-lg font-medium text-gray-200 truncate flex items-center gap-2">
                <span>{activeSession?.name || "Pilih Obrolan"}</span>
              </h2>
            </div>
          </div>
          {activeSession && (
            <div className="flex items-center gap-2 shrink-0">
              {/* Unsummarized chat bubble & its function tap to summary all */}
              {isSummarizingAll ? (
                <div className="flex items-center gap-1.5">
                  <button 
                    disabled
                    className="flex items-center gap-1.5 px-3 py-1.5 text-xs text-purple-300 bg-purple-950/70 border border-purple-500/40 rounded-lg font-semibold animate-pulse select-none"
                    title="Auto Summarization & Vectorization sedang berlangsung secara otomatis..."
                  >
                    <Loader2 size={13} className="animate-spin text-purple-400 shrink-0" />
                    <span>Meringkas ({summaryAllProgress?.current || 1}/{summaryAllProgress?.total || "..."} AI)</span>
                  </button>
                  <button 
                    onClick={handleStopSummaryAll}
                    className="px-2.5 py-1.5 text-xs text-rose-300 hover:text-white hover:bg-rose-900/50 border border-rose-500/30 bg-rose-950/40 rounded-lg transition-colors font-semibold active:scale-95 cursor-pointer"
                    title="Hentikan proses Auto Summarization"
                  >
                    Stop
                  </button>
                </div>
              ) : (
                <div
                  onClick={() => {
                    if (summaryContextTracker.unsummarizedAiCount > 0) {
                      handleSummaryAll();
                    } else {
                      setIsLorebookOpen(true);
                    }
                  }}
                  className={cn(
                    "flex items-center gap-2 px-2.5 py-1 rounded-lg border text-xs transition-all cursor-pointer select-none active:scale-95 shadow-sm group",
                    summaryContextTracker.status === "urgent"
                      ? "bg-rose-950/60 border-rose-500/50 text-rose-200 hover:bg-rose-900/50 animate-pulse"
                      : summaryContextTracker.status === "warning"
                      ? "bg-amber-950/45 border-amber-500/40 text-amber-200 hover:bg-amber-900/35"
                      : summaryContextTracker.status === "done"
                      ? "bg-emerald-950/30 border-emerald-500/30 text-emerald-300 hover:bg-emerald-900/30"
                      : "bg-[#25131e]/85 border-purple-500/30 text-purple-200 hover:bg-purple-950/50"
                  )}
                  title={`PANDUAN KONTEKS & RINGKASAN:\n• Total Chat Bubble Belum Diringkas: ${summaryContextTracker.unsummarizedCount} bubble (pesan pengguna + AI).\n• Respon AI yang Perlu Diringkas: ${summaryContextTracker.unsummarizedAiCount} respon AI.\n• Batas Konteks Aktif Model: ${summaryContextTracker.contextCount} bubble terbaru yang aktif dibaca model.\n• Klik untuk ${summaryContextTracker.unsummarizedAiCount > 0 ? "merangkum seluruh respon AI sekarang!" : "buka Memory / Lorebook."}`}
                >
                  <div className="flex items-center justify-center shrink-0">
                    {summaryContextTracker.status === "urgent" ? (
                      <AlertTriangle size={14} className="text-rose-400 animate-bounce" />
                    ) : summaryContextTracker.status === "warning" ? (
                      <Clock size={14} className="text-amber-400" />
                    ) : summaryContextTracker.status === "done" ? (
                      <Sparkles size={14} className="text-emerald-400" />
                    ) : (
                      <Layers size={14} className="text-purple-400" />
                    )}
                  </div>

                  <div className="flex flex-col text-left leading-none gap-0.5">
                    <div className="flex items-center gap-1 text-[11px] font-mono">
                      <span className="font-bold text-white" title="Total chat bubble (User + AI) belum diringkas">
                        {summaryContextTracker.unsummarizedCount}
                      </span>
                      <span className="text-gray-500 font-normal">/</span>
                      <span className="text-gray-300 font-semibold" title="Batas maksimal chat bubble konteks aktif model">
                        {summaryContextTracker.contextCount}
                      </span>
                      <span className="text-[10px] text-gray-400 font-sans ml-0.5">
                        bubble
                      </span>
                      {summaryContextTracker.unsummarizedAiCount > 0 && (
                        <span className="text-[9px] font-sans text-purple-300 bg-purple-950/60 border border-purple-500/30 px-1 py-0.2 rounded ml-1 hidden sm:inline" title="Jumlah respon AI dalam antrean ringkasan">
                          {summaryContextTracker.unsummarizedAiCount} AI
                        </span>
                      )}
                    </div>

                    {/* Visual Progress Bar & Alert Text */}
                    <div className="flex items-center gap-1.5 w-full">
                      <div className="w-12 sm:w-16 h-1.5 bg-[#170a12] rounded-full overflow-hidden border border-white/10">
                        <div 
                          className={cn(
                            "h-full transition-all duration-300 rounded-full",
                            summaryContextTracker.status === "urgent"
                              ? "bg-rose-500"
                              : summaryContextTracker.status === "warning"
                              ? "bg-amber-400"
                              : summaryContextTracker.status === "done"
                              ? "bg-emerald-400"
                              : "bg-purple-400"
                          )}
                          style={{ width: `${Math.max(5, summaryContextTracker.percent)}%` }}
                        />
                      </div>
                      <span className={cn(
                        "text-[9px] font-sans font-bold whitespace-nowrap",
                        summaryContextTracker.status === "urgent"
                          ? "text-rose-400"
                          : summaryContextTracker.status === "warning"
                          ? "text-amber-400"
                          : summaryContextTracker.status === "done"
                          ? "text-emerald-400"
                          : "text-purple-300"
                      )}>
                        {summaryContextTracker.status === "urgent"
                          ? "⚠️ Tap Ringkas!"
                          : summaryContextTracker.status === "warning"
                          ? "Hampir Batas"
                          : summaryContextTracker.status === "done"
                          ? "Konteks Aman"
                          : `${summaryContextTracker.percent}% Konteks`}
                      </span>
                    </div>
                  </div>
                </div>
              )}

              {/* Export Button */}
              <button 
                onClick={exportChatLog}
                className="p-2 text-gray-400 hover:text-white hover:bg-[#38222d] border border-transparent hover:border-[#452a38] rounded-lg transition-colors cursor-pointer"
                title="Ekspor Seluruh Obrolan & Vectored Lorebook Bundle (.json)"
              >
                <Download size={18} className="text-pink-400" />
              </button>
            </div>
          )}
        </header>

        {/* Messages - Hardware-isolated scrolling to prevent repaints with windowed rendering */}
        <div 
          ref={chatContainerRef} 
          onScroll={handleChatScroll}
          className="flex-1 overflow-y-auto p-4 md:p-6 space-y-8 md:space-y-6 custom-scrollbar pb-12 md:pb-6"
          style={{
            transform: "translateZ(0)",
            WebkitOverflowScrolling: "touch",
            overscrollBehaviorY: "contain",
          }}
        >
          {/* Older hidden messages banner */}
          {hiddenCount > 0 && (
            <div className="flex flex-col items-center gap-1.5 my-2 pb-3 border-b border-[#38222d]/60">
              <div className="flex items-center gap-2 flex-wrap justify-center">
                <button
                  type="button"
                  onClick={() => {
                    const container = chatContainerRef.current;
                    if (container) {
                      scrollRestoreRef.current = {
                        scrollHeight: container.scrollHeight,
                        scrollTop: container.scrollTop,
                      };
                    }
                    setVisibleMessageCount(prev => Math.min(activeSession?.messages.length || 0, Math.max(prev, contextMessageCount) + 20));
                  }}
                  className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-full bg-[#25131e]/90 hover:bg-[#38222d] border border-pink-500/30 hover:border-pink-500/60 text-xs font-medium text-pink-300 hover:text-white transition-all shadow-md active:scale-95 cursor-pointer group"
                  title="Tampilkan 20 pesan terdahulu (atau gulir ke atas untuk memuat otomatis)"
                >
                  <ArrowUp size={13} className="text-pink-400 group-hover:-translate-y-0.5 transition-transform" />
                  <span>Tampilkan {Math.min(20, hiddenCount)} dari {hiddenCount} pesan terdahulu</span>
                </button>
                {hiddenCount > 20 && (
                  <button
                    type="button"
                    onClick={() => {
                      const container = chatContainerRef.current;
                      if (container) {
                        scrollRestoreRef.current = {
                          scrollHeight: container.scrollHeight,
                          scrollTop: container.scrollTop,
                        };
                      }
                      setVisibleMessageCount(activeSession?.messages.length || 0);
                    }}
                    className="text-[11px] text-gray-400 hover:text-pink-300 hover:underline px-2 py-1 transition-colors cursor-pointer"
                    title="Tampilkan seluruh riwayat pesan obrolan"
                  >
                    Muat Semua ({hiddenCount})
                  </button>
                )}
              </div>
              <span className="text-[10px] text-gray-500 font-mono">
                Menampilkan {effectiveVisibleCount} pesan terbaru (konteks aktif model + lorebook)
              </span>
            </div>
          )}

          {/* Optional collapse back to context slice when all messages are rendered */}
          {hiddenCount === 0 && effectiveVisibleCount > contextMessageCount && contextMessageCount > 0 && (
            <div className="flex justify-center my-2">
              <button
                type="button"
                onClick={() => {
                  setVisibleMessageCount(contextMessageCount);
                  setTimeout(() => {
                    chatContainerRef.current?.scrollTo({ top: chatContainerRef.current.scrollHeight, behavior: "smooth" });
                  }, 40);
                }}
                className="inline-flex items-center gap-1 text-[10.5px] text-gray-400 hover:text-pink-300 bg-[#25131e]/60 hover:bg-[#25131e] px-3 py-1 rounded-full border border-gray-700/40 hover:border-pink-500/30 transition-colors cursor-pointer"
                title="Kembali ke tampilan ringan (hanya pesan dalam batas konteks aktif)"
              >
                <ChevronDown size={11} className="text-pink-400" />
                <span>Ciutkan ke {contextMessageCount} pesan konteks aktif</span>
              </button>
            </div>
          )}

          {renderedMessages.map(({ msg, realIdx }) => (
            <MessageItem
              key={msg.id || realIdx}
              msg={msg}
              idx={realIdx}
              isLast={realIdx === (activeSession?.messages.length || 0) - 1}
              isStreaming={isTyping && realIdx === (activeSession?.messages.length || 0) - 1}
              avatarUrl={activeSession?.avatarUrl}
              isEditing={editingMessageIdx === realIdx}
              onEditStart={stableOnEditStart}
              onEditCancel={stableOnEditCancel}
              onEditSave={stableSaveEditMessage}
              onRegenerate={stableHandleRegenerate}
              onDelete={stableHandleDeleteMessage}
              onPlayAudio={stableHandlePlayAudio}
              isPlayingTTS={playingAudioIdx === realIdx && !isGeneratingTTS}
              isLoadingTTS={playingAudioIdx === realIdx && isGeneratingTTS}
              onSummarize={stableHandleSummarize}
              isSummarizing={summarizingIdx === realIdx}
              onSwitchVariant={stableHandleSwitchVariant}
              onEditSummary={stableHandleOpenEditSummary}
              onDeleteSummary={stableHandleDeleteSummary}
              onContinue={stableHandleContinueMessage}
              onOpenSettings={stableOpenSettings}
              onSwitchModelToFlash={stableHandleSwitchModelToFlash}
              autoRegenerateOnError={autoRegenerateOnError}
              onToggleAutoRegenerate={toggleAutoRegenerate}
            />
          ))}
          {isTyping && (
            <div className="flex gap-4 max-w-4xl mx-auto">
              <div className="shrink-0 mt-1">
                {activeSession?.avatarUrl ? (
                  <img src={activeSession.avatarUrl} alt="AI" className="w-8 h-8 rounded-full object-cover ring-2 ring-[#452a38] shadow-lg" />
                ) : (
                  <div className="w-8 h-8 rounded-full bg-gradient-to-br from-[#452a38] to-[#38222d] flex items-center justify-center text-gray-300 shadow-lg border border-[#543444]">
                    <Bot size={16} />
                  </div>
                )}
              </div>
              <div className="px-4 py-3 bg-[#22111b] rounded-2xl rounded-tl-sm border border-[#4d283c] flex items-center gap-3 shadow-md w-fit">
                <div className="flex gap-1.5">
                  <div className="w-2 h-2 rounded-full bg-pink-400 animate-bounce" style={{ animationDelay: "0ms" }}></div>
                  <div className="w-2 h-2 rounded-full bg-pink-500 animate-bounce" style={{ animationDelay: "150ms" }}></div>
                  <div className="w-2 h-2 rounded-full bg-pink-600 animate-bounce" style={{ animationDelay: "300ms" }}></div>
                </div>
                <span className="text-xs text-pink-400/80 font-medium tracking-wide">Mengetik...</span>
              </div>
            </div>
          )}
          <div ref={messagesEndRef} />
        </div>

        {/* Scroll To Top & Bottom Buttons */}
        {activeSession && activeSession.messages.length > 0 && (
          <div className="absolute bottom-32 right-6 z-20 flex flex-col gap-2">
            <button
              onClick={() => {
                if (hiddenCount > 0) {
                  setVisibleMessageCount(activeSession.messages.length);
                  setTimeout(() => {
                    chatContainerRef.current?.scrollTo({ top: 0, behavior: "smooth" });
                  }, 40);
                } else {
                  chatContainerRef.current?.scrollTo({ top: 0, behavior: "smooth" });
                }
              }}
              className="p-2.5 bg-[#25131e] hover:bg-[#38222d] text-gray-400 hover:text-pink-400 border border-[#4d283c] rounded-full shadow-lg transition-all cursor-pointer"
              title="Gulir ke Atas (Muat & Tampilkan dari awal)"
            >
              <ArrowUp size={16} />
            </button>
            <button
              onClick={() => chatContainerRef.current?.scrollTo({ top: chatContainerRef.current?.scrollHeight, behavior: "smooth" })}
              className="p-2.5 bg-[#25131e] hover:bg-[#38222d] text-gray-400 hover:text-pink-400 border border-[#4d283c] rounded-full shadow-lg transition-all cursor-pointer"
              title="Gulir ke Bawah"
            >
              <ArrowDown size={16} />
            </button>
          </div>
        )}

        {/* Input Area - Lightweight solid composite background without CPU blur */}
        <div className="p-4 bg-gradient-to-t from-[#12080d] via-[#12080d]/90 to-transparent pt-3">
          {summaryContextTracker.status === "urgent" && summaryContextTracker.unsummarizedAiCount > 0 && !isSummarizingAll && (
            <div className="max-w-4xl mx-auto mb-2 px-3.5 py-2 bg-rose-950/85 border border-rose-500/60 rounded-xl flex items-center justify-between gap-3 text-xs text-rose-200 shadow-xl animate-fadeIn">
              <div className="flex items-center gap-2 min-w-0">
                <AlertTriangle size={15} className="text-rose-400 shrink-0 animate-bounce" />
                <span className="truncate">
                  <strong>Peringatan Batas Konteks:</strong> {summaryContextTracker.unsummarizedCount} bubble belum diringkas mendekati batas jendela konteks aktif ({summaryContextTracker.contextCount} bubble). Segera ringkas agar pesan lama tidak keluar dari memori AI!
                </span>
              </div>
              <button
                type="button"
                onClick={handleSummaryAll}
                className="shrink-0 flex items-center gap-1.5 px-3 py-1 bg-rose-600 hover:bg-rose-500 text-white font-semibold rounded-lg text-xs transition-colors cursor-pointer active:scale-95 shadow"
                title="Ringkas sekarang ke Lorebook"
              >
                <FileText size={12} />
                <span>Ringkas ({summaryContextTracker.unsummarizedAiCount})</span>
              </button>
            </div>
          )}
          {/* Live Auto-Retry Status Banner */}
          {autoRetryState && (
            <div className="max-w-4xl mx-auto mb-2 px-3.5 py-2.5 bg-gradient-to-r from-amber-950/90 via-[#2d1421] to-amber-950/90 border border-amber-500/60 rounded-xl shadow-xl flex items-center justify-between gap-3 animate-fadeIn text-xs">
              <div className="flex items-center gap-2.5 text-amber-200 min-w-0">
                <RefreshCw size={15} className="animate-spin text-amber-400 shrink-0" />
                <div className="min-w-0">
                  <div className="flex items-center gap-2 flex-wrap">
                    <span className="font-bold text-amber-300">
                      Auto-Regenerate Aktif (Percobaan #{autoRetryState.attempt})
                    </span>
                    <span className="text-gray-300">
                      Mencoba ulang dalam <span className="font-mono font-bold text-white bg-amber-900/80 px-1.5 py-0.5 rounded border border-amber-500/30">{autoRetryState.countdown}s</span>
                    </span>
                    <span className="text-[10.5px] text-emerald-400 bg-emerald-950/70 border border-emerald-700/40 px-2 py-0.5 rounded-full font-medium">
                      🔀 Merotasi Kunci API
                    </span>
                  </div>
                  {autoRetryState.errorMessage && (
                    <div className="text-[11px] text-amber-400/90 truncate mt-0.5" title={autoRetryState.errorMessage}>
                      Kendala: {autoRetryState.errorMessage}
                    </div>
                  )}
                </div>
              </div>
              <div className="flex items-center gap-2 shrink-0">
                <button
                  type="button"
                  onClick={() => {
                    if (autoRetryTimerRef.current) clearTimeout(autoRetryTimerRef.current);
                    if (autoRetryCountdownIntervalRef.current) clearInterval(autoRetryCountdownIntervalRef.current);
                    setAutoRetryState(null);
                    handleRegenerate();
                  }}
                  className="px-2.5 py-1 bg-amber-500/25 hover:bg-amber-500/40 border border-amber-500/50 text-amber-200 rounded-lg font-semibold transition-all cursor-pointer active:scale-95"
                  title="Langsung coba ulang sekarang tanpa menunggu hitungan mundur"
                >
                  Coba Sekarang
                </button>
                <button
                  type="button"
                  onClick={() => cancelAutoRegenerate(true)}
                  className="px-2.5 py-1 bg-[#3a1b29] hover:bg-[#4a2234] border border-[#5a2a41] text-gray-300 hover:text-white rounded-lg font-medium transition-all cursor-pointer active:scale-95"
                  title="Matikan Auto-Regenerate dan batalkan percobaan ini"
                >
                  Matikan
                </button>
              </div>
            </div>
          )}

          <div className="max-w-4xl mx-auto relative flex flex-col bg-[#22101b]/95 border border-[#4d283c]/80 rounded-2xl p-2 focus-within:border-[#773f5a] focus-within:ring-1 focus-within:ring-[#773f5a] transition-all shadow-2xl">
            <textarea
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  handleSendMessage();
                }
              }}
              placeholder="Ketik pesan Anda di sini..."
              className="w-full max-h-48 min-h-[44px] bg-transparent border-none resize-none focus:ring-0 text-gray-100 placeholder:text-gray-500 px-3 py-2.5 text-[15px] leading-relaxed custom-scrollbar focus:outline-none"
              rows={1}
            />
            
            <div className="flex items-center justify-between border-t border-[#38222d]/60 pt-2 px-1 mt-1">
              <div className="flex items-center gap-2 flex-wrap">
                {/* Thinking/Reasoning Mode Toggle Button */}
                <button
                  type="button"
                  onClick={() => {
                    const nextVal = !settings.thinkingEnabled;
                    setSettings(prev => {
                      const updated = { ...prev, thinkingEnabled: nextVal };
                      safeLocalforage.setItem("app_settings", updated);
                      return updated;
                    });
                  }}
                  className={cn(
                    "flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs font-semibold select-none transition-all cursor-pointer border active:scale-95",
                    settings.thinkingEnabled 
                      ? "bg-pink-600/10 border-pink-500/30 text-pink-400 hover:bg-pink-600/20" 
                      : "bg-[#23151c]/60 border-[#3c2532] text-gray-400 hover:text-gray-300 hover:bg-[#2d1b24]"
                  )}
                  title="Toggle Mode Berpikir / Reasoning Mode (Gemini 3 & 4 Series)"
                >
                  <Brain size={13} className={cn(settings.thinkingEnabled && "animate-pulse text-pink-400")} />
                  <span>Mode Berpikir</span>
                  <span className={cn(
                    "w-1.5 h-1.5 rounded-full transition-all", 
                    settings.thinkingEnabled ? "bg-pink-500 animate-ping" : "bg-gray-600"
                  )} />
                </button>

                {/* Level menu from low to high */}
                {settings.thinkingEnabled && (
                  <div className="flex items-center bg-[#23151c]/85 border border-[#3c2532] rounded-xl px-2.5 py-0.5 animate-fadeIn">
                    <span className="text-[10px] text-gray-500 font-medium font-sans mr-2 px-0.5">Level:</span>
                    <div className="flex gap-1">
                      {(() => {
                        const lowerModel = (settings.model || "").toLowerCase();
                        const isHelium = lowerModel.includes("gemini-helium");
                        const isGemini4 = /\bgemini-4(?:[.-]|$)/.test(lowerModel) || isHelium;
                        const isHighReasoning =
                          isHelium ||
                          lowerModel.includes("gemini-4-hydrogen") ||
                          lowerModel.includes("4-hydrogen") ||
                          lowerModel.includes("gemini-4-neon") ||
                          lowerModel.includes("4-neon");
                        const levels = isGemini4
                          ? (isHelium
                              ? (["MINIMAL", "LOW", "MEDIUM", "HIGH", "XHIGH"] as const)
                              : isHighReasoning
                                ? (["LOW", "MEDIUM", "HIGH", "XHIGH"] as const)
                                : (["LOW", "MEDIUM", "HIGH"] as const))
                          : (["MINIMAL", "LOW", "HIGH"] as const);
                        const effectiveSelected = isGemini4
                          ? (settings.thinkingLevel === "MINIMAL" && !isHelium
                              ? "LOW"
                              : (!isHighReasoning && settings.thinkingLevel === "XHIGH")
                                ? "HIGH"
                                : (settings.thinkingLevel || (isHighReasoning ? "HIGH" : "MEDIUM")))
                          : (settings.thinkingLevel === "XHIGH"
                              ? "HIGH"
                              : settings.thinkingLevel === "MEDIUM"
                                ? "LOW"
                                : (settings.thinkingLevel || "HIGH"));

                        return levels.map((lvl) => {
                          const label = isGemini4
                            ? (lvl === "MINIMAL" ? "Min" : lvl === "LOW" ? "Low" : lvl === "MEDIUM" ? "Medium" : lvl === "HIGH" ? "High" : "XHigh")
                            : (lvl === "MINIMAL" ? "Low" : lvl === "LOW" ? "Medium" : "High");
                          const titleText = isGemini4
                            ? (lvl === "MINIMAL"
                                ? "Minimal: Berpikir mendekati nonaktif (latensi terendah Gemini Helium)"
                                : lvl === "LOW"
                                  ? "Low: Latensi dan biaya minimal"
                                  : lvl === "MEDIUM"
                                    ? `Medium: Penalaran dan kecepatan seimbang${!isHighReasoning ? " (Default)" : ""}`
                                    : lvl === "HIGH"
                                      ? `High: Penalaran mendalam${isHighReasoning ? " (Default)" : ""}`
                                      : "XHigh: Kedalaman penalaran maksimal (Helium / Hydrogen / Neon)")
                            : (lvl === "MINIMAL"
                                ? "Low: Penalaran super cepat"
                                : lvl === "LOW"
                                  ? "Medium: Penalaran seimbang"
                                  : "High: Penalaran mendalam dan analitis");
                          return (
                            <button
                              key={lvl}
                              type="button"
                              onClick={() => {
                                setSettings(prev => {
                                  const updated = { ...prev, thinkingLevel: lvl };
                                  safeLocalforage.setItem("app_settings", updated);
                                  return updated;
                                });
                              }}
                              className={cn(
                                "px-2 py-0.5 rounded-lg text-[10px] font-bold uppercase transition-all cursor-pointer active:scale-95",
                                effectiveSelected === lvl
                                  ? "bg-gradient-to-r from-pink-600 to-pink-700 text-white shadow-md shadow-pink-900/30"
                                  : "text-gray-500 hover:text-gray-300 hover:bg-[#2d1b24]"
                              )}
                              title={titleText}
                            >
                              {label}
                            </button>
                          );
                        });
                      })()}
                    </div>
                  </div>
                )}

                {/* Auto-Regenerate on Error Toggle Button */}
                <button
                  type="button"
                  onClick={toggleAutoRegenerate}
                  className={cn(
                    "flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs font-semibold select-none transition-all cursor-pointer border active:scale-95",
                    autoRegenerateOnError 
                      ? "bg-amber-500/20 border-amber-500/50 text-amber-300 hover:bg-amber-500/30 shadow-sm shadow-amber-900/30" 
                      : "bg-[#23151c]/60 border-[#3c2532] text-gray-400 hover:text-gray-300 hover:bg-[#2d1b24]"
                  )}
                  title={
                    autoRegenerateOnError
                      ? "Auto-Regenerate Aktif: AI akan terus mencoba ulang otomatis dan merotasi kunci API jika error (rate limit, API key, dll), lalu mati sendiri begitu respons sempurna. Klik untuk mematikan secara manual."
                      : "Auto-Regenerate Mati: Klik untuk mengaktifkan regenerasi otomatis jika AI mengalami error sampai respons berhasil sempurna."
                  }
                >
                  <RefreshCw size={13} className={cn(autoRegenerateOnError && "animate-spin text-amber-400")} />
                  <span>Auto-Regenerate</span>
                  <span className={cn(
                    "w-1.5 h-1.5 rounded-full transition-all", 
                    autoRegenerateOnError ? "bg-amber-400 animate-ping" : "bg-gray-600"
                  )} />
                </button>

                {/* Active Session Quick Actions Moved from Header */}
                {activeSession && (
                  <div className="flex items-center gap-1 border-l border-[#38222d]/70 pl-2 ml-0.5">
                    <button
                      type="button"
                      onClick={() => setIsCampaignAtlasOpen(true)}
                      className="flex items-center gap-1.5 px-2 py-1 rounded-lg text-xs font-medium text-pink-200 hover:text-white hover:bg-[#38222d] border border-pink-500/30 bg-pink-500/10 transition-all cursor-pointer shadow-sm active:scale-95"
                      title="Inspect campaign characters, relationships, world state, and memories"
                    >
                      <Globe2 size={12} className="text-pink-300 shrink-0" />
                      <span className="hidden sm:inline">Atlas</span>
                    </button>

                    <button
                      type="button"
                      onClick={() => setIsLorebookOpen(true)}
                      className="flex items-center gap-1.5 px-2 py-1 rounded-lg text-xs font-medium text-pink-300 hover:text-white hover:bg-[#38222d] border border-pink-500/25 bg-pink-500/5 transition-all cursor-pointer shadow-sm active:scale-95"
                      title="Lihat & Kelola Memory / Lorebook"
                    >
                      <BookOpen size={12} className="text-pink-400 shrink-0" />
                      <span className="hidden sm:inline">Lorebook</span>
                    </button>

                    <button
                      type="button"
                      onClick={() => setIsCharEditOpen(true)}
                      className="flex items-center gap-1.5 px-2 py-1 rounded-lg text-xs font-medium text-gray-300 hover:text-white hover:bg-[#38222d] border border-[#452a38] transition-all cursor-pointer shadow-sm active:scale-95"
                      title="Atur Avatar dan Deskripsi Karakter"
                    >
                      <Bot size={12} className="text-pink-400 shrink-0" />
                      <span className="hidden sm:inline">Karakter</span>
                    </button>

                    <button
                      type="button"
                      onClick={() => {
                        setBgUrlInput(settings.chatBgImage || "");
                        setIsBgModalOpen(true);
                      }}
                      className="flex items-center gap-1.5 px-2 py-1 rounded-lg text-xs font-medium text-gray-300 hover:text-white hover:bg-[#38222d] border border-[#452a38] transition-all cursor-pointer shadow-sm active:scale-95"
                      title="Atur Gambar Background Chat & Opacity"
                    >
                      <ImageIcon size={12} className="text-pink-400 shrink-0" />
                      <span className="hidden sm:inline">Wallpaper</span>
                    </button>
                  </div>
                )}
              </div>

              {/* Send Button */}
              <button
                onClick={handleSendMessage}
                disabled={!input.trim() || isTyping}
                className="shrink-0 p-2.5 bg-white text-black hover:bg-gray-200 disabled:bg-[#452a38] disabled:text-gray-500 rounded-xl transition-all mb-0.5 mr-0.5 shadow-sm hover:scale-105 active:scale-95 disabled:scale-100 cursor-pointer"
              >
                <Send size={16} />
              </button>
            </div>
          </div>
          <div className="text-center mt-3 flex items-center justify-center gap-2 text-xs text-gray-600 font-mono tracking-wide">
            <span>Gemini Roleplay UI • AI Studio • Dibuat Oleh Dhanu</span>
            {activeSession?.lorebook && (
              <span className="flex items-center gap-1 text-pink-500/70" title="Memori Lorebook di-partisi otomatis ke dalam batch context window di latar belakang untuk mencegah limit token 250.000 dan menjaga seluruh ingatan tetap utuh">
                <Check size={12} /> Lorebook Batched Context Active
              </span>
            )}
          </div>
        </div>
      </div>

      {/* Settings Modal (Categorized 8-Tab Layout) */}
      {isSettingsOpen && (
        <Suspense fallback={
          <div className="fixed inset-0 z-[100] flex items-center justify-center bg-black/70 backdrop-blur-sm" role="status" aria-live="polite">
            <div className="flex items-center gap-3 rounded-xl border border-[#4d283c] bg-[#1a0c14] px-5 py-4 text-sm text-pink-200 shadow-2xl">
              <Loader2 size={18} className="animate-spin text-pink-400" />
              Memuat panel pengaturan...
            </div>
          </div>
        }>
          <SettingsModal
            isOpen={isSettingsOpen}
            onClose={() => setIsSettingsOpen(false)}
            settings={settings}
            setSettings={setSettings}
            activeSessionId={activeSessionId}
            sessions={sessions}
            setSessions={setSessions}
            audioSource={audioSource}
            clearAllAudioCache={clearAllAudioCache}
            googleClientId={googleClientId}
            setGoogleClientId={setGoogleClientId}
            googleToken={googleToken}
            googleUser={googleUser}
            handleGoogleLogin={handleGoogleLogin}
            handleGoogleLogout={handleGoogleLogout}
            syncId={syncId}
            setSyncId={setSyncId}
            isSyncing={isSyncing}
            handlePushSync={handlePushSync}
            handlePullSync={handlePullSync}
            isAutoSyncEnabled={isAutoSyncEnabled}
            setIsAutoSyncEnabled={setIsAutoSyncEnabled}
            lastSyncedAt={lastSyncedAt}
            tokenStatsLogs={tokenStatsLogs}
            handleExportSettings={handleExportSettings}
            handleImportSettings={handleImportSettings}
            handleExportStats={handleExportStats}
            handleImportStats={handleImportStats}
            handleExportFullBackup={handleExportFullBackup}
            handleImportFullBackup={handleImportFullBackup}
            onOpenBackgroundModal={() => {
              setIsSettingsOpen(false);
              setBgUrlInput(settings.chatBgImage || "");
              setIsBgModalOpen(true);
            }}
            autoRegenerateOnError={autoRegenerateOnError}
            onToggleAutoRegenerate={toggleAutoRegenerate}
            activeSceneBg={{
              image: activeSession?.sceneBgImage,
              label: activeSession?.sceneBgLabel,
              sourceUrl: activeSession?.sceneBgSourceUrl,
              sourceTitle: activeSession?.sceneBgSourceTitle,
            }}
            isDetectingSceneBg={isDetectingSceneBg}
            onClearSceneBg={handleClearSceneBg}
            onRefreshSceneBg={handleRefreshSceneBg}
            onShowToast={(message, type) => setToast({ message, type: type || "success" })}
          />
        </Suspense>
      )}

      {isCampaignAtlasOpen && activeSession && (
        <Suspense fallback={null}>
          <CampaignAtlas
            open={isCampaignAtlasOpen}
            sessionId={activeSession.id}
            sessionName={activeSession.name}
            onClose={() => setIsCampaignAtlasOpen(false)}
          />
        </Suspense>
      )}

      {/* Background Customizer Modal */}
      {isBgModalOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4 animate-in fade-in duration-200">
          <div className="bg-[#24131d] border border-[#4d283c] rounded-2xl w-full max-w-2xl max-h-[90vh] flex flex-col shadow-2xl overflow-hidden">
            {/* Header */}
            <div className="bg-[#2a1622] border-b border-[#4d283c] p-5 flex items-center justify-between shrink-0">
              <div className="flex items-center gap-3">
                <div className="w-9 h-9 rounded-xl bg-pink-600/20 border border-pink-500/30 flex items-center justify-center text-pink-400 shadow-sm">
                  <ImageIcon size={20} />
                </div>
                <div>
                  <h2 className="text-lg font-semibold text-gray-100">Kustomisasi Background Chat</h2>
                  <p className="text-xs text-gray-400">Atur wallpaper latar belakang chat dan transparansi manual</p>
                </div>
              </div>
              <button 
                onClick={() => setIsBgModalOpen(false)}
                className="p-2 text-gray-400 hover:text-white hover:bg-[#38222d] rounded-full transition-colors cursor-pointer"
              >
                <X size={20} />
              </button>
            </div>

            {/* Body */}
            <div className="p-4 md:p-6 space-y-6 flex-1 overflow-y-auto custom-scrollbar">
              {/* Live Preview Card */}
              <div className="space-y-2">
                <div className="flex items-center justify-between">
                  <label className="text-xs font-semibold text-gray-300 uppercase tracking-wider">
                    Pratinjau Langsung (Live Preview)
                  </label>
                  <span className="text-[11px] text-pink-400 font-mono">
                    Opacity: {settings.chatBgOpacity ?? 35}% • Blur: {settings.chatBgBlur ?? 0}px
                  </span>
                </div>

                {/* Tablet / Mobile thermal tip badge */}
                <div className="flex items-center justify-between bg-emerald-950/30 border border-emerald-500/30 rounded-xl p-2.5 text-xs">
                  <div className="flex items-center gap-2 text-emerald-300">
                    <span className="text-sm">⚡</span>
                    <div>
                      <span className="font-semibold block text-emerald-200">Optimasi Dingin & Performa Tablet</span>
                      <span className="text-[11px] text-emerald-400/80">Blur 0px & Opacity 20-35% menggunakan 0% CPU blur shader</span>
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => {
                      handleSetBgOpacity(30);
                      handleSetBgBlur(0);
                    }}
                    className="px-3 py-1.5 bg-emerald-600 hover:bg-emerald-500 active:scale-95 text-white font-medium rounded-lg text-xs transition-all shadow-sm shrink-0 cursor-pointer"
                    title="Set Opacity 30% dan Blur 0px untuk performa paling dingin & hemat baterai"
                  >
                    Setelan Dingin
                  </button>
                </div>

                <div className="relative h-44 rounded-xl overflow-hidden border border-[#542d42] bg-[#12080d] flex flex-col justify-between p-4 shadow-inner">
                  {/* Background layer */}
                  {((settings.autoSceneBg && activeSession?.sceneBgImage) || settings.chatBgImage) ? (
                    <div 
                      className="absolute inset-0 bg-cover bg-center pointer-events-none"
                      style={{
                        backgroundImage: `url("${(settings.autoSceneBg && activeSession?.sceneBgImage) ? activeSession.sceneBgImage : settings.chatBgImage}")`,
                        opacity: Math.max(0, Math.min(100, settings.chatBgOpacity ?? 35)) / 100,
                        filter: (settings.chatBgBlur ?? 0) > 0 ? `blur(${settings.chatBgBlur}px)` : "none",
                        transform: (settings.chatBgBlur ?? 0) > 0 ? "scale(1.08) translateZ(0)" : "translateZ(0)",
                      }}
                    />
                  ) : (
                    <div className="absolute inset-0 flex items-center justify-center text-xs text-gray-500 italic bg-gradient-to-b from-[#1c0d16] to-[#12080d]">
                      Belum ada gambar background (Transparan / Tema Gelap Standar)
                    </div>
                  )}

                  {/* Sample Chat Bubbles to test readability */}
                  <div className="relative z-10 space-y-2 max-w-md">
                    <div className="flex items-start gap-2">
                      <div className="w-6 h-6 rounded-full bg-pink-600/80 flex items-center justify-center text-[10px] text-white font-bold shrink-0">
                        AI
                      </div>
                      <div className="bg-[#2d1b24] border border-[#4d283c] px-3 py-1.5 rounded-xl rounded-tl-sm text-xs text-gray-200 shadow-md">
                        Halo! Ini adalah contoh teks pesan AI untuk menguji keterbacaan terhadap wallpaper pilihan Anda.
                      </div>
                    </div>
                    <div className="flex items-start justify-end gap-2">
                      <div className="bg-pink-600 border border-pink-400/40 px-3 py-1.5 rounded-xl rounded-tr-sm text-xs text-white shadow-md">
                        Teks terlihat jelas dan kontras!
                      </div>
                    </div>
                  </div>

                  <div className="relative z-10 flex items-center justify-between text-[11px] text-gray-400 bg-black/60 px-2.5 py-1 rounded-lg border border-white/10">
                    <span>{settings.autoSceneBg && activeSession?.sceneBgLabel ? `Adegan: ${activeSession.sceneBgLabel}` : "Latar Belakang Chat Aktif"}</span>
                    <span className="font-mono text-pink-300">
                      {settings.autoSceneBg && activeSession?.sceneBgImage ? "Auto Adegan" : settings.chatBgImage ? "Wallpaper Aktif" : "Default"}
                    </span>
                  </div>
                </div>

                {/* Auto Scene Wallpaper Toggle inside Popup Modal */}
                <div className="flex items-center justify-between gap-3 bg-[#1a0c14] border border-[#3d1f2e] rounded-xl p-3.5 mt-3">
                  <div>
                    <div className="text-xs font-semibold text-gray-200">Auto Background Adegan Roleplay (Foto Nyata)</div>
                    <p className="text-[11px] text-gray-400 mt-0.5">Deteksi lokasi/ruangan via Gemini 3.5 Flash Lite &amp; ambil foto nyata dari Shutterstock, Getty Images, dan mesin pencari gratis.</p>
                  </div>
                  <label className="relative inline-flex items-center cursor-pointer shrink-0">
                    <input
                      type="checkbox"
                      checked={Boolean(settings.autoSceneBg)}
                      onChange={(e) => {
                        const val = e.target.checked;
                        setSettings(prev => {
                          const next = { ...prev, autoSceneBg: val };
                          safeLocalforage.setItem("app_settings", next);
                          return next;
                        });
                      }}
                      className="sr-only peer"
                    />
                    <div className="w-10 h-5 bg-[#38222d] peer-focus:outline-none rounded-full peer peer-checked:after:translate-x-full peer-checked:after:border-white after:content-[''] after:absolute after:top-[2px] after:left-[2px] after:bg-white after:rounded-full after:h-4 after:w-4 after:transition-all peer-checked:bg-pink-600"></div>
                  </label>
                </div>
              </div>

              {/* Manual Opacity Slider & Direct Numeric Input */}
              <div className="space-y-3 bg-[#1e0e17] border border-[#452436] rounded-xl p-4">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <Sliders size={16} className="text-pink-400" />
                    <div>
                      <span className="text-sm font-semibold text-gray-200 block">Tingkat Opacity (Manual)</span>
                      <span className="text-[11px] text-gray-400">Sesuaikan kepekatan gambar latar belakang chat</span>
                    </div>
                  </div>
                  {/* Direct Number Input */}
                  <div className="flex items-center gap-1.5 bg-[#14080f] border border-[#542d42] px-2.5 py-1 rounded-lg">
                    <input
                      type="number"
                      min="0"
                      max="100"
                      value={settings.chatBgOpacity ?? 35}
                      onChange={(e) => handleSetBgOpacity(parseInt(e.target.value) || 0)}
                      className="w-12 bg-transparent text-pink-400 font-mono text-sm font-bold text-center focus:outline-none"
                    />
                    <span className="text-xs text-pink-400 font-mono font-bold">%</span>
                  </div>
                </div>

                {/* Range Slider */}
                <input
                  type="range"
                  min="0"
                  max="100"
                  step="1"
                  value={settings.chatBgOpacity ?? 35}
                  onChange={(e) => handleSetBgOpacity(parseInt(e.target.value))}
                  className="w-full accent-pink-500 bg-[#38222d] h-2 rounded-lg appearance-none cursor-pointer"
                />

                {/* Preset Shortcut Buttons */}
                <div className="flex items-center gap-1.5 pt-1 overflow-x-auto">
                  <span className="text-[11px] text-gray-500 mr-1">Cepat:</span>
                  {[10, 20, 35, 50, 65, 80, 100].map((val) => (
                    <button
                      key={val}
                      type="button"
                      onClick={() => handleSetBgOpacity(val)}
                      className={cn(
                        "px-2.5 py-1 rounded-lg text-xs font-mono transition-all cursor-pointer",
                        (settings.chatBgOpacity ?? 35) === val
                          ? "bg-pink-600 text-white font-bold shadow-sm"
                          : "bg-[#2d1b24] text-gray-400 hover:text-gray-200 hover:bg-[#38222d]"
                      )}
                    >
                      {val}%
                    </button>
                  ))}
                </div>
              </div>

              {/* Manual Blur Slider */}
              <div className="space-y-3 bg-[#1e0e17] border border-[#452436] rounded-xl p-4">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <Eye size={16} className="text-pink-400" />
                    <div>
                      <span className="text-sm font-semibold text-gray-200 block">Efek Blur / Kabur</span>
                      <span className="text-[11px] text-gray-400">Memburamkan wallpaper agar teks chat semakin mudah terbaca</span>
                    </div>
                  </div>
                  {/* Direct Number Input */}
                  <div className="flex items-center gap-1.5 bg-[#14080f] border border-[#542d42] px-2.5 py-1 rounded-lg">
                    <input
                      type="number"
                      min="0"
                      max="20"
                      value={settings.chatBgBlur ?? 0}
                      onChange={(e) => handleSetBgBlur(parseInt(e.target.value) || 0)}
                      className="w-10 bg-transparent text-pink-400 font-mono text-sm font-bold text-center focus:outline-none"
                    />
                    <span className="text-xs text-pink-400 font-mono font-bold">px</span>
                  </div>
                </div>

                <input
                  type="range"
                  min="0"
                  max="20"
                  step="1"
                  value={settings.chatBgBlur ?? 0}
                  onChange={(e) => handleSetBgBlur(parseInt(e.target.value))}
                  className="w-full accent-pink-500 bg-[#38222d] h-2 rounded-lg appearance-none cursor-pointer"
                />

                <div className="flex items-center gap-1.5 pt-1 overflow-x-auto">
                  <span className="text-[11px] text-gray-500 mr-1">Cepat:</span>
                  {[0, 1, 2, 4, 8, 12].map((val) => (
                    <button
                      key={val}
                      type="button"
                      onClick={() => handleSetBgBlur(val)}
                      className={cn(
                        "px-2.5 py-1 rounded-lg text-xs font-mono transition-all cursor-pointer",
                        (settings.chatBgBlur ?? 0) === val
                          ? "bg-pink-600 text-white font-bold shadow-sm"
                          : "bg-[#2d1b24] text-gray-400 hover:text-gray-200 hover:bg-[#38222d]"
                      )}
                    >
                      {val}px
                    </button>
                  ))}
                </div>
              </div>

              {/* Source Option 1: File Upload */}
              <div className="space-y-2">
                <label className="text-xs font-semibold text-gray-300 uppercase tracking-wider block">
                  Pilihan 1: Unggah Gambar dari Perangkat
                </label>
                <div 
                  onClick={() => bgFileInputRef.current?.click()}
                  className="border-2 border-dashed border-[#4d283c] hover:border-pink-500/60 hover:bg-pink-950/10 rounded-xl p-5 flex flex-col items-center justify-center gap-2 cursor-pointer transition-all text-center group"
                >
                  <Upload className="w-7 h-7 text-pink-400 group-hover:scale-110 transition-transform" />
                  <span className="text-sm font-medium text-gray-200">Klik untuk memilih file gambar</span>
                  <span className="text-xs text-gray-500">Mendukung format PNG, JPG, JPEG, WEBP, atau GIF</span>
                </div>
                <input
                  type="file"
                  accept="image/*"
                  ref={bgFileInputRef}
                  onChange={handleBgFileUpload}
                  className="hidden"
                />
              </div>

              {/* Source Option 2: Image URL */}
              <div className="space-y-2">
                <label className="text-xs font-semibold text-gray-300 uppercase tracking-wider block">
                  Pilihan 2: Masukkan URL Gambar Langsung
                </label>
                <div className="flex gap-2">
                  <input
                    type="url"
                    value={bgUrlInput}
                    onChange={(e) => setBgUrlInput(e.target.value)}
                    placeholder="https://images.unsplash.com/... atau URL gambar lainnya"
                    className="flex-1 bg-[#1a0f15] border border-[#4d283c] rounded-xl px-3.5 py-2.5 text-xs text-gray-200 focus:outline-none focus:border-pink-500 font-mono"
                  />
                  <button
                    type="button"
                    onClick={() => handleApplyBgUrl(bgUrlInput)}
                    disabled={!bgUrlInput.trim()}
                    className="px-4 py-2.5 bg-pink-600 hover:bg-pink-700 disabled:bg-gray-800 disabled:text-gray-600 text-white rounded-xl text-xs font-semibold transition-all cursor-pointer shadow-sm shrink-0"
                  >
                    Terapkan
                  </button>
                </div>
              </div>

              {/* Preset Gallery */}
              <div className="space-y-2">
                <label className="text-xs font-semibold text-gray-300 uppercase tracking-wider flex items-center gap-1.5">
                  <Sparkles size={14} className="text-pink-400" />
                  Pilihan 3: Galeri Wallpaper Preset
                </label>
                <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5">
                  {BG_PRESETS.map((preset) => {
                    const isSelected = settings.chatBgImage === preset.url;
                    return (
                      <div
                        key={preset.name}
                        onClick={() => {
                          setBgUrlInput(preset.url);
                          handleApplyBgUrl(preset.url);
                        }}
                        className={cn(
                          "relative rounded-xl overflow-hidden border cursor-pointer group transition-all h-24 flex flex-col justify-end p-2 shadow-sm",
                          isSelected
                            ? "border-pink-500 ring-2 ring-pink-500/50 scale-[1.02]"
                            : "border-[#4d283c] hover:border-pink-500/40 hover:scale-[1.01]"
                        )}
                      >
                        <img 
                          src={preset.thumb} 
                          alt={preset.name}
                          className="absolute inset-0 w-full h-full object-cover group-hover:scale-110 transition-transform duration-300" 
                        />
                        <div className="absolute inset-0 bg-gradient-to-t from-black/85 via-black/30 to-transparent" />
                        <div className="relative z-10">
                          <span className="text-xs font-semibold text-white block truncate drop-shadow">{preset.name}</span>
                          <span className="text-[10px] text-gray-300 block truncate">{preset.desc}</span>
                        </div>
                        {isSelected && (
                          <div className="absolute top-2 right-2 z-10 w-5 h-5 rounded-full bg-pink-600 text-white flex items-center justify-center shadow-md">
                            <Check size={12} />
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>

            {/* Footer */}
            <div className="p-4 border-t border-[#4d283c] bg-[#2a1622] flex items-center justify-between shrink-0">
              <button
                type="button"
                onClick={handleClearBg}
                disabled={!settings.chatBgImage}
                className={cn(
                  "flex items-center gap-1.5 px-4 py-2 rounded-xl text-xs font-semibold transition-all cursor-pointer",
                  settings.chatBgImage
                    ? "text-red-400 hover:text-red-300 hover:bg-red-950/40 border border-red-500/20"
                    : "text-gray-600 border border-transparent cursor-not-allowed"
                )}
              >
                <Trash2 size={14} />
                Hapus Wallpaper (Kembali Default)
              </button>
              <button
                type="button"
                onClick={() => {
                  safeLocalforage.setItem("app_settings", settings);
                  setIsBgModalOpen(false);
                }}
                className="flex items-center gap-2 px-6 py-2.5 bg-pink-600 hover:bg-pink-700 text-white rounded-xl text-xs font-semibold transition-all shadow-md cursor-pointer active:scale-95"
              >
                <Check size={16} />
                Selesai
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Lorebook Modal */}
      {isLorebookOpen && activeSession && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4">
          <div className="bg-[#2d1b24] border border-[#452a38] rounded-2xl w-full max-w-4xl max-h-[90vh] flex flex-col shadow-2xl">
            <div className="bg-[#2d1b24] border-b border-[#452a38] p-5 flex items-center justify-between rounded-t-2xl shrink-0">
              <div className="flex items-center gap-3">
                <BookOpen className="text-pink-400" size={24} />
                <h2 className="text-xl font-semibold text-gray-100">Lorebook: {activeSession.name || "Obrolan"}</h2>
              </div>
              <button 
                onClick={() => setIsLorebookOpen(false)}
                className="p-2 text-gray-400 hover:text-white hover:bg-[#452a38] rounded-full transition-colors"
              >
                <X size={24} />
              </button>
            </div>
            
            <div className="p-4 md:p-6 flex-1 overflow-y-auto space-y-4 custom-scrollbar">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2.5 bg-[#23151c] border border-[#452a38] p-3 rounded-xl">
                <div className="flex items-center gap-2">
                  <div className="w-8 h-8 rounded-lg bg-pink-500/10 border border-pink-500/20 flex items-center justify-center shrink-0">
                    <Sparkles className="text-pink-400" size={16} />
                  </div>
                  <div>
                    <div className="text-xs font-semibold text-pink-300 flex items-center gap-1.5">
                      Smart Memory Lookup Aktif
                      <span className="text-[10px] bg-pink-950/70 border border-pink-500/40 text-pink-300 px-1.5 py-0.5 rounded font-mono">BM25+ & Linimasa</span>
                    </div>
                    <div className="text-[11px] text-gray-400">
                      Peka terhadap referensi masa lalu ("kemarin", "janji", "tadi malam"), entitas, dan n-gram frasa cerita.
                    </div>
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => {
                    const nextState = !isMemoryTesterOpen;
                    setIsMemoryTesterOpen(nextState);
                    if (nextState && !inspectionResult) {
                      handleTestMemoryLookup(testerQuery || "ingat kemarin?");
                    }
                  }}
                  className={cn(
                    "flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition-all shrink-0 cursor-pointer",
                    isMemoryTesterOpen
                      ? "bg-pink-600 text-white shadow-sm"
                      : "bg-[#38222d] hover:bg-[#482c3a] text-gray-200 border border-[#452a38]"
                  )}
                >
                  <Brain size={14} className={isMemoryTesterOpen ? "text-white" : "text-pink-400"} />
                  <span>{isMemoryTesterOpen ? "Tutup Tester" : "Uji Smart Memory Lookup"}</span>
                </button>
              </div>

              {/* Memory Inspector Panel */}
              {isMemoryTesterOpen && (
                <div className="bg-[#1e1118] border border-pink-500/30 rounded-xl p-4 space-y-3 animate-fadeIn">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-bold text-pink-300 uppercase tracking-wider flex items-center gap-1.5">
                      <Search size={13} className="text-pink-400" />
                      Simulator Retrieval & Roleplay Recall
                    </span>
                    <span className="text-[11px] text-gray-400">
                      Uji bagaimana AI mengenali referensi dialog ke peristiwa lampau
                    </span>
                  </div>

                  <div className="flex gap-2">
                    <div className="relative flex-1">
                      <input
                        type="text"
                        value={testerQuery}
                        onChange={e => setTesterQuery(e.target.value)}
                        onKeyDown={e => {
                          if (e.key === "Enter") handleTestMemoryLookup();
                        }}
                        placeholder="Ketik kalimat obrolan (contoh: 'kamu ingat kemarin pas kita makan malam dan kamu janji?')"
                        className="w-full bg-[#2a1722] border border-[#482b3a] rounded-lg px-3 py-2 text-xs text-gray-100 placeholder-gray-500 focus:outline-none focus:border-pink-500"
                      />
                    </div>
                    <button
                      type="button"
                      onClick={() => handleTestMemoryLookup()}
                      disabled={isInspecting}
                      className="px-3.5 py-2 bg-pink-600 hover:bg-pink-700 disabled:opacity-50 text-white rounded-lg text-xs font-medium flex items-center gap-1.5 shrink-0 cursor-pointer"
                    >
                      {isInspecting ? (
                        <Loader2 size={13} className="animate-spin" />
                      ) : (
                        <Search size={13} />
                      )}
                      <span>Uji</span>
                    </button>
                  </div>

                  {/* Sample Trigger Chips */}
                  <div className="flex items-center gap-1.5 flex-wrap text-[11px]">
                    <span className="text-gray-400 shrink-0">Contoh Uji:</span>
                    {[
                      "saya mau telepon Emma yang lagi liburan di Swiss",
                      "kita berangkat naik kendaraan apa sekarang?",
                      "mobil Lexus kita ada di mana sekarang?",
                      "kamu ingat kemarin pas kita makan?",
                      "kamu pakai hp apa dan warna apa?",
                      "masih ingat janji kita waktu itu?",
                    ].map((sample, sIdx) => (
                      <button
                        key={sIdx}
                        type="button"
                        onClick={() => {
                          setTesterQuery(sample);
                          handleTestMemoryLookup(sample);
                        }}
                        className="px-2 py-0.5 bg-[#2d1824] hover:bg-pink-950/60 hover:text-pink-200 border border-[#482a3b] text-gray-300 rounded text-[10px] transition-colors cursor-pointer"
                      >
                        "{sample}"
                      </button>
                    ))}
                  </div>

                  {/* Inspection Results Display */}
                  {inspectionResult && (
                    <div className="space-y-2.5 pt-2 border-t border-[#3b202e]">
                      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-[11px]">
                        <div className="bg-[#24131d] border border-[#3b202e] p-2 rounded-lg">
                          <span className="text-gray-400 block text-[10px]">Callback Intent:</span>
                          <span className={cn("font-semibold", inspectionResult.detectedCallback ? "text-emerald-400" : "text-gray-300")}>
                            {inspectionResult.detectedCallback ? "★ Terdeteksi (Mode Recall)" : "Dialog Biasa"}
                          </span>
                        </div>
                        <div className="bg-[#24131d] border border-[#3b202e] p-2 rounded-lg">
                          <span className="text-gray-400 block text-[10px]">Pewaktuan / Linimasa:</span>
                          <span className="font-semibold text-amber-300">
                            {inspectionResult.detectedTemporalCues.length > 0 ? inspectionResult.detectedTemporalCues.join(", ") : "Waktu Umum"}
                          </span>
                        </div>
                        <div className="bg-[#24131d] border border-[#3b202e] p-2 rounded-lg">
                          <span className="text-gray-400 block text-[10px]">Fokus Barang / Bio:</span>
                          <span className={cn("font-semibold", (inspectionResult as any).detectedItemQuery ? "text-cyan-300" : (inspectionResult as any).detectedBioQuery ? "text-blue-300" : "text-gray-300")}>
                            {(inspectionResult as any).detectedItemQuery ? `★ Kepemilikan (${(inspectionResult as any).queriedItemCategories?.join(", ") || "Barang"})` : (inspectionResult as any).detectedBioQuery ? "★ Profil/Biodata" : "Topik Umum"}
                          </span>
                        </div>
                        <div className="bg-[#24131d] border border-[#3b202e] p-2 rounded-lg">
                          <span className="text-gray-400 block text-[10px]">Alokasi Konteks:</span>
                          <span className="font-semibold text-pink-300">
                            {inspectionResult.activeBatchesCount} Batch Aktif / {inspectionResult.totalBatchesCount} Total
                          </span>
                        </div>
                      </div>

                      {/* Real-time Dynamic Character Situations & Active Storyline Summary */}
                      {((inspectionResult as any).detectedCharacterSituations?.length > 0 || (inspectionResult as any).activeStorylineSummary || (inspectionResult as any).outdatedLoreWarnings?.length > 0) && (
                        <div className="bg-[#1a1124] border border-purple-500/40 p-2.5 rounded-lg text-xs space-y-1.5">
                          <div className="flex items-center gap-1.5 text-purple-300 font-semibold text-[11px]">
                            <span>🏖️ Status & Situasi Karakter Real-Time (Context Window Parser):</span>
                          </div>
                          {(inspectionResult as any).activeStorylineSummary && (
                            <div className="text-[11px] text-gray-300 bg-purple-950/40 border border-purple-500/30 p-1.5 rounded">
                              <span className="font-semibold text-purple-300">Konteks Alur: </span>
                              {(inspectionResult as any).activeStorylineSummary}
                            </div>
                          )}
                          {(inspectionResult as any).detectedCharacterSituations?.map((cs: any, idx: number) => (
                            <div key={idx} className="text-[11px] flex items-start gap-1.5 flex-wrap bg-[#241432] p-1.5 rounded border border-purple-500/30">
                              <span className="font-bold text-purple-200 bg-purple-900/80 px-1.5 py-0.5 rounded text-[10px]">
                                {cs.characterName}
                              </span>
                              <span className="text-emerald-300 font-medium">
                                📍 {cs.currentLocation || "Luar Kota"} • {cs.currentActivity || "Sedang Berlibur"}
                              </span>
                              <span className="text-gray-300 w-full text-[10.5px]">
                                {cs.statusNote}
                              </span>
                            </div>
                          ))}
                          {(inspectionResult as any).outdatedLoreWarnings?.map((warn: string, idx: number) => (
                            <div key={idx} className="text-[10px] text-amber-300 bg-amber-950/50 border border-amber-500/40 p-1.5 rounded flex items-center gap-1">
                              <span>⚠️</span>
                              <span>{warn}</span>
                            </div>
                          ))}
                        </div>
                      )}

                      {/* Real-time Vehicle Proximity & Spatial Accessibility Tracker */}
                      {inspectionResult.detectedVehicleStatus && (inspectionResult.detectedVehicleStatus.nearbyUsableVehicles.length > 0 || inspectionResult.detectedVehicleStatus.distantInaccessibleVehicles.length > 0 || inspectionResult.detectedVehicleStatus.isTransitIntent) && (
                        <div className="bg-[#18111e] border border-amber-500/40 p-2.5 rounded-lg text-xs space-y-1">
                          <div className="flex items-center gap-1.5 text-amber-300 font-semibold text-[11px]">
                            <span>🚗 Logika Kendaraan & Spasial Real-Time:</span>
                            {inspectionResult.detectedVehicleStatus.isTransitIntent && (
                              <span className="bg-amber-950 text-amber-200 border border-amber-500/50 px-1.5 py-0.2 rounded text-[10px]">
                                Mode Keberangkatan / Perjalanan
                              </span>
                            )}
                          </div>
                          {inspectionResult.detectedVehicleStatus.nearbyUsableVehicles.length > 0 && (
                            <div className="text-emerald-300 text-[11px] flex items-center gap-1 flex-wrap">
                              <span className="font-semibold text-emerald-400">✓ Kendaraan Tersedia On-Site:</span>
                              {inspectionResult.detectedVehicleStatus.nearbyUsableVehicles.map((v: string, idx: number) => (
                                <span key={idx} className="bg-emerald-950/80 border border-emerald-500/40 px-1.5 py-0.5 rounded text-[10px] text-emerald-200">{v}</span>
                              ))}
                            </div>
                          )}
                          {inspectionResult.detectedVehicleStatus.distantInaccessibleVehicles.length > 0 && (
                            <div className="text-rose-300 text-[11px] flex items-center gap-1 flex-wrap">
                              <span className="font-semibold text-rose-400">✗ Kendaraan Jauh / Ditinggal:</span>
                              {inspectionResult.detectedVehicleStatus.distantInaccessibleVehicles.map((v: string, idx: number) => (
                                <span key={idx} className="bg-rose-950/80 border border-rose-500/40 px-1.5 py-0.5 rounded text-[10px] text-rose-200">{v}</span>
                              ))}
                            </div>
                          )}
                        </div>
                      )}

                      {/* Extracted Entities & Implicit Context Bridges */}
                      {((inspectionResult.extractedEntities && inspectionResult.extractedEntities.length > 0) || (inspectionResult.expandedQueries && inspectionResult.expandedQueries.length > 0)) && (
                        <div className="bg-[#1c0e18] border border-pink-500/30 p-2.5 rounded-lg text-xs space-y-1.5">
                          {inspectionResult.extractedEntities && inspectionResult.extractedEntities.length > 0 && (
                            <div className="flex items-center gap-1.5 flex-wrap">
                              <span className="text-pink-400 font-semibold text-[10px] uppercase tracking-wider">Entitas Dikenali:</span>
                              {inspectionResult.extractedEntities.map((ent: string, idx: number) => (
                                <span key={idx} className="bg-pink-950/70 border border-pink-500/40 text-pink-200 px-2 py-0.5 rounded text-[11px] font-medium">{ent}</span>
                              ))}
                            </div>
                          )}
                          {inspectionResult.expandedQueries && inspectionResult.expandedQueries.length > 0 && (
                            <div className="flex items-center gap-1.5 flex-wrap">
                              <span className="text-indigo-400 font-semibold text-[10px] uppercase tracking-wider">Ekspansi / Jembatan Implisit:</span>
                              {inspectionResult.expandedQueries.map((q: string, idx: number) => (
                                <span key={idx} className="bg-indigo-950/70 border border-indigo-500/40 text-indigo-200 px-2 py-0.5 rounded text-[11px] font-medium">{q}</span>
                              ))}
                            </div>
                          )}
                        </div>
                      )}

                      {/* Batches matched */}
                      <div className="space-y-1.5 max-h-[220px] overflow-y-auto custom-scrollbar pr-1">
                        <span className="text-[10px] uppercase font-bold text-gray-400 block">
                          Peringkat Batch Memori Terpanggil (Skor & Rincian):
                        </span>
                        {inspectionResult.rankedBatches?.map((b: any, bIdx: number) => (
                          <div
                            key={b.id || bIdx}
                            className={cn(
                              "p-2.5 rounded-lg border text-xs space-y-1 transition-all",
                              b.isActive
                                ? "bg-[#281622] border-pink-500/40"
                                : "bg-[#21121c] border-[#38202d] opacity-75"
                            )}
                          >
                            <div className="flex items-center justify-between flex-wrap gap-1.5">
                              <span className="font-semibold text-gray-100 flex items-center gap-1.5">
                                <span className={cn(
                                  "w-5 h-5 rounded flex items-center justify-center text-[10px] font-mono",
                                  b.isActive ? "bg-pink-600 text-white" : "bg-[#3c2130] text-gray-300"
                                )}>
                                  #{b.id}
                                </span>
                                {b.title}
                              </span>
                              <div className="flex items-center gap-1.5">
                                {b.temporalRelation && (
                                  <span className="bg-amber-950/60 border border-amber-500/40 text-amber-300 text-[10px] px-1.5 py-0.5 rounded">
                                    {b.temporalRelation}
                                  </span>
                                )}
                                <span className="bg-pink-950/80 border border-pink-500/40 text-pink-300 font-mono font-bold text-[10px] px-2 py-0.5 rounded">
                                  Skor: {b.score}
                                </span>
                              </div>
                            </div>

                            {/* Score Breakdown Chips */}
                            <div className="flex items-center gap-1.5 flex-wrap text-[10px] text-gray-400 pt-0.5">
                              <span className="bg-[#1b0d15] px-1.5 py-0.5 rounded border border-[#3b1f2e]">BM25: +{b.scoreBreakdown?.bm25 || 0}</span>
                              {b.scoreBreakdown?.localVectorSim > 0 && (
                                <span className="bg-emerald-950/70 text-emerald-300 px-1.5 py-0.5 rounded border border-emerald-500/40 font-mono">
                                  Vector E5: {(b.scoreBreakdown.localVectorSim * 100).toFixed(0)}%
                                </span>
                              )}
                              {b.scoreBreakdown?.geminiVectorSim > 0 && (
                                <span className="bg-sky-950/70 text-sky-300 px-1.5 py-0.5 rounded border border-sky-500/40 font-mono">
                                  Gemini Embed 2: {(b.scoreBreakdown.geminiVectorSim * 100).toFixed(0)}%
                                </span>
                              )}
                              {b.scoreBreakdown?.rrfScore > 0 && (
                                <span className="bg-purple-950/70 text-purple-300 px-1.5 py-0.5 rounded border border-purple-500/40 font-medium">
                                  3-Way RRF: {(b.scoreBreakdown.rrfScore * 1000).toFixed(1)}
                                </span>
                              )}
                              {b.scoreBreakdown?.entityBonus > 0 && (
                                <span className="bg-teal-950/60 text-teal-300 px-1.5 py-0.5 rounded border border-teal-500/40 font-medium">Entitas: +{b.scoreBreakdown.entityBonus}</span>
                              )}
                              {b.scoreBreakdown?.implicitReasoningBonus > 0 && (
                                <span className="bg-indigo-950/80 text-indigo-200 px-1.5 py-0.5 rounded border border-indigo-400/50 font-medium">Penalaran Implisit: +{b.scoreBreakdown.implicitReasoningBonus}</span>
                              )}
                              {b.scoreBreakdown?.itemBonus > 0 && (
                                <span className="bg-cyan-950/80 text-cyan-200 px-1.5 py-0.5 rounded border border-cyan-400/50 font-medium">Barang/Spesifikasi: +{b.scoreBreakdown.itemBonus}</span>
                              )}
                              {b.scoreBreakdown?.bioBonus > 0 && (
                                <span className="bg-blue-950/80 text-blue-200 px-1.5 py-0.5 rounded border border-blue-400/50 font-medium">Biodata/Profil: +{b.scoreBreakdown.bioBonus}</span>
                              )}
                              {b.scoreBreakdown?.phraseBonus > 0 && (
                                <span className="bg-emerald-950/60 text-emerald-300 px-1.5 py-0.5 rounded border border-emerald-500/40">Frasa: +{b.scoreBreakdown.phraseBonus}</span>
                              )}
                              {b.scoreBreakdown?.temporalBonus > 0 && (
                                <span className="bg-amber-950/60 text-amber-300 px-1.5 py-0.5 rounded border border-amber-500/40">Waktu: +{b.scoreBreakdown.temporalBonus}</span>
                              )}
                              {b.scoreBreakdown?.callbackBonus > 0 && (
                                <span className="bg-purple-950/60 text-purple-300 px-1.5 py-0.5 rounded border border-purple-500/40">Callback: +{b.scoreBreakdown.callbackBonus}</span>
                              )}
                            </div>

                            {/* Matched Entities and Items */}
                            {b.matchedEntities?.length > 0 && (
                              <div className="flex items-center gap-1 flex-wrap text-[10px] pt-0.5">
                                <span className="text-gray-500">Terdeteksi:</span>
                                {b.matchedEntities.slice(0, 4).map((ent: string, eIdx: number) => (
                                  <span key={eIdx} className="bg-[#301625] text-pink-200 px-1 py-0.2 rounded border border-pink-500/30">
                                    {ent}
                                  </span>
                                ))}
                              </div>
                            )}

                            {b.synopsis && (
                              <p className="text-[11px] text-gray-400 line-clamp-2 italic pt-0.5">
                                "{b.synopsis}"
                              </p>
                            )}
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )}

              <div className="space-y-2 h-full flex flex-col">
                <div className="flex items-center justify-between text-xs text-gray-400">
                  <div className="flex items-center gap-2 flex-wrap">
                    <span>Isi Mentah Lorebook & Entri Linimasa:</span>
                    <span 
                      className="inline-flex items-center gap-1 text-[11px] text-pink-300 bg-pink-950/40 px-2 py-0.5 rounded border border-pink-500/25 font-mono"
                      title="Kapasitas budget token AI untuk merangkum detail kejadian tanpa membuang detail penting"
                    >
                      Budget AI: {settings.summaryMaxTokens ?? 4096} token
                    </span>
                    <button 
                      onClick={handleDownloadLorebookTxt}
                      className="inline-flex items-center gap-1 text-[11px] text-pink-300 hover:text-white bg-pink-950/60 hover:bg-pink-900/60 px-2 py-0.5 rounded border border-pink-500/30 transition-colors cursor-pointer"
                      title="Unduh HANYA isi Lorebook ke file teks (.txt)"
                    >
                      <Download size={12} />
                      <span>Unduh TXT</span>
                    </button>
                  </div>
                  <span className="text-[11px] text-gray-500">
                    Gunakan format <code className="text-pink-400 bg-[#25151e] px-1 rounded">- [Event DD/MM/YYYY HH:mm:ss]: isi</code> untuk peristiwa linimasa cerita
                  </span>
                </div>
                <textarea 
                  value={activeSession.lorebook || ""}
                  onChange={e => {
                    const val = e.target.value;
                    setSessions(prev => prev.map(s => 
                      s.id === activeSession.id ? { ...s, lorebook: val } : s
                    ));
                  }}
                  className="w-full flex-1 min-h-[380px] bg-[#23151c] border border-[#452a38] rounded-xl px-4 py-3.5 text-gray-200 focus:outline-none focus:border-pink-500 text-[14px] font-mono leading-relaxed resize-y shadow-inner custom-scrollbar"
                  placeholder="Tuliskan aturan dunia (lore), skenario roleplay, atau biarkan AI mengisi linimasa otomatis..."
                />
              </div>
            </div>

            <div className="p-5 border-t border-[#452a38] flex items-center justify-between shrink-0 rounded-b-2xl flex-wrap gap-3">
              <div className="flex items-center gap-2 flex-wrap">
                <button 
                  onClick={handleDownloadLorebookTxt}
                  className="flex items-center gap-2 px-4 py-2.5 bg-pink-600/30 hover:bg-pink-600/50 text-pink-200 border border-pink-500/40 rounded-lg transition-all font-medium text-sm cursor-pointer active:scale-95 shadow-sm"
                  title="Unduh HANYA isi Lorebook & catatan linimasa ke file teks (.txt)"
                >
                  <Download size={16} className="text-pink-400" />
                  <span>Unduh Lorebook (.txt)</span>
                </button>
                <button 
                  onClick={handleDownloadTxt}
                  className="flex items-center gap-2 px-3.5 py-2.5 bg-[#452a38] hover:bg-[#543444] text-gray-200 rounded-lg transition-colors font-medium text-sm cursor-pointer active:scale-95"
                  title="Unduh Lorebook digabung dengan seluruh riwayat obrolan ke format teks (.txt)"
                >
                  <Download size={16} />
                  <span>Unduh Compiled (.txt)</span>
                </button>
                <div className="hidden sm:flex items-center gap-2 text-xs bg-[#24131d] border border-[#3b202e] px-3 py-2 rounded-lg font-mono">
                  <span className="text-gray-400 font-sans">Konteks:</span>
                  <span className="font-bold text-white">{summaryContextTracker.unsummarizedCount}</span>
                  <span className="text-gray-400 font-sans text-[11px]">belum diringkas</span>
                  <span className="text-gray-500">/</span>
                  <span className="text-gray-300 font-semibold">{summaryContextTracker.contextCount}</span>
                  <span className="text-gray-400 font-sans text-[11px]">bubble aktif</span>
                  {summaryContextTracker.status === "urgent" && (
                    <span className="bg-rose-950 text-rose-300 text-[10px] px-1.5 py-0.5 rounded border border-rose-500/40 font-bold animate-pulse font-sans ml-1">
                      ⚠️ Hampir Batas
                    </span>
                  )}
                </div>
                <button
                  onClick={handleSummaryAll}
                  disabled={isSummarizingAll}
                  className={cn(
                    "flex items-center gap-1.5 px-4 py-2.5 rounded-lg transition-colors font-medium text-sm cursor-pointer",
                    isSummarizingAll
                      ? "bg-purple-950/70 text-purple-300 border border-purple-500/40 animate-pulse"
                      : summaryContextTracker.status === "urgent"
                      ? "bg-rose-950/50 hover:bg-rose-900/50 text-rose-200 border border-rose-500/50 active:scale-95 animate-pulse"
                      : "bg-purple-950/40 hover:bg-purple-900/40 text-purple-300 border border-purple-500/30 active:scale-95"
                  )}
                  title="Ringkas semua respons AI dari atas ke bawah mulai dari respon terakhir yang diringkas"
                >
                  {isSummarizingAll ? (
                    <>
                      <Loader2 size={16} className="animate-spin text-purple-400" />
                      <span>Meringkas ({summaryAllProgress?.current || 1}/{summaryAllProgress?.total || "..."})</span>
                    </>
                  ) : (
                    <>
                      <FileText size={16} className={summaryContextTracker.status === "urgent" ? "text-rose-400" : "text-purple-400"} />
                      <span>Summary All{summaryContextTracker.unsummarizedAiCount > 0 ? ` (${summaryContextTracker.unsummarizedAiCount})` : ""}</span>
                    </>
                  )}
                </button>
              </div>
              <button 
                onClick={() => {
                  safeLocalforage.setItem("app_settings", settings);
                  setIsLorebookOpen(false);
                }}
                className="flex items-center gap-2 px-6 py-2.5 bg-pink-600 hover:bg-pink-700 text-white rounded-lg transition-colors font-medium cursor-pointer"
              >
                <Check size={18} />
                Selesai
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Edit Character Modal */}
      {isCharEditOpen && activeSession && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4">
          <div className="bg-[#2d1b24] border border-[#452a38] rounded-2xl w-full max-w-2xl shadow-2xl flex flex-col animate-scaleUp max-h-[90vh]">
            <div className="bg-[#2d1b24] border-b border-[#38222d] p-5 flex items-center justify-between rounded-t-2xl shrink-0">
              <div className="flex items-center gap-2">
                <Bot className="text-pink-400" size={20} />
                <h2 className="text-lg font-bold text-gray-200">Ubah Profil Karakter</h2>
              </div>
              <button 
                onClick={() => setIsCharEditOpen(false)}
                className="p-1.5 text-gray-400 hover:text-white hover:bg-[#38222d] rounded-full transition-colors cursor-pointer"
              >
                <X size={20} />
              </button>
            </div>
            
            <div className="p-6 space-y-4 flex-1 overflow-y-auto custom-scrollbar">
              {/* Avatar Preview */}
              <div className="flex justify-center items-center flex-col gap-2 bg-[#23151c]/40 p-4 rounded-xl border border-[#38222d]">
                {charAvatarUrl ? (
                  <img src={charAvatarUrl} alt="Preview" className="w-20 h-20 rounded-full object-cover border-2 border-pink-500 shadow-xl" />
                ) : (
                  <div className="w-20 h-20 rounded-full bg-[#3c2532] flex items-center justify-center text-gray-300 border-2 border-dashed border-[#543444]">
                    <Bot size={40} className="text-gray-400 animate-pulse" />
                  </div>
                )}
                <span className="text-xs text-gray-400 font-medium">Gambar Avatar</span>
              </div>

              {/* Character Name */}
              <div className="space-y-1.5">
                <label className="block text-xs font-bold text-gray-400 uppercase tracking-wider">Nama Karakter</label>
                <input 
                  type="text"
                  value={charName}
                  onChange={e => setCharName(e.target.value)}
                  className="w-full bg-[#23151c] border border-[#452a38] text-gray-200 text-sm rounded-xl px-3.5 py-2.5 focus:outline-none focus:border-pink-500 font-medium"
                  placeholder="Ketik nama karakter..."
                />
              </div>

              {/* Avatar URL Option */}
              <div className="space-y-1.5">
                <label className="block text-xs font-bold text-gray-400 uppercase tracking-wider">URL Gambar Avatar</label>
                <input 
                  type="text"
                  value={charAvatarUrl}
                  onChange={e => setCharAvatarUrl(e.target.value)}
                  className="w-full bg-[#23151c] border border-[#452a38] text-gray-200 text-sm rounded-xl px-3.5 py-2.5 focus:outline-none focus:border-pink-500 font-mono text-xs"
                  placeholder="https://example.com/character-avatar.png"
                />
              </div>

              {/* Avatar File Uploader */}
              <div className="space-y-1.5">
                <label className="block text-xs font-bold text-gray-400 uppercase tracking-wider">Atau Unggah File Gambar</label>
                <div className="flex gap-2">
                  <button
                    type="button"
                    onClick={() => charFileUploaderRef.current?.click()}
                    className="w-full flex items-center justify-center gap-2 px-4 py-2.5 bg-[#38222d] border border-[#543444] text-pink-400 hover:text-pink-300 hover:bg-[#4a2e3c] text-xs font-semibold rounded-xl transition-all cursor-pointer active:scale-95"
                  >
                    <Upload size={14} />
                    <span>Pilih Berkas Gambar (.png, .jpg, .webp)</span>
                  </button>
                  <input 
                    type="file" 
                    accept="image/*"
                    className="hidden"
                    ref={charFileUploaderRef}
                    onChange={async (e) => {
                      const file = e.target.files?.[0];
                      if (file) {
                        try {
                          const base64 = await fileToBase64(file);
                          setCharAvatarUrl(base64);
                        } catch (err) {
                          setToast({ message: "Gagal membaca gambar: " + (err as Error).message, type: "error" });
                        }
                      }
                    }}
                  />
                </div>
              </div>

              {/* System Prompt / Scenario */}
              <div className="space-y-2">
                <div className="flex items-center justify-between flex-wrap gap-2">
                  <label className="block text-xs font-bold text-gray-400 uppercase tracking-wider">Deskripsi & Perilaku (System Prompt / Skenario)</label>
                  <div className="flex items-center gap-2">
                    <span className="text-[11px] font-mono text-pink-400 bg-pink-950/60 border border-pink-500/30 px-2 py-0.5 rounded">
                      {(charSystemPrompt || "").length} karakter
                    </span>
                    <span className="text-[11px] font-mono text-gray-400 bg-gray-900 border border-gray-700/50 px-2 py-0.5 rounded">
                      ~{Math.round(((charSystemPrompt || "").length || 0) / 4)} token
                    </span>
                  </div>
                </div>
                <textarea 
                  value={charSystemPrompt}
                  onChange={e => setCharSystemPrompt(e.target.value)}
                  rows={10}
                  className="w-full min-h-[240px] bg-[#23151c] border border-[#452a38] text-gray-200 text-[14px] rounded-xl px-4 py-3 focus:outline-none focus:border-pink-500 custom-scrollbar resize-y font-mono leading-relaxed shadow-inner"
                  placeholder="Kamu adalah asisten/karakter yang..."
                />
                <div className="flex items-center justify-between text-[11px] text-gray-500">
                  <span>Instruksi persona khusus untuk karakter ini di sesi obrolan aktif.</span>
                  <span>Tarik sudut kanan bawah untuk memperbesar</span>
                </div>
              </div>
            </div>
            
            <div className="p-5 border-t border-[#38222d] flex justify-end gap-3 rounded-b-2xl shrink-0 bg-[#2d1b24]">
              <button 
                onClick={() => setIsCharEditOpen(false)}
                className="px-4 py-2 text-xs font-bold text-gray-400 hover:text-white hover:bg-[#38222d] rounded-xl transition-colors cursor-pointer"
              >
                Batal
              </button>
              <button 
                onClick={() => {
                  setSessions(prev => prev.map(s => {
                    if (s.id === activeSession.id) {
                      return {
                        ...s,
                        name: charName || s.name,
                        avatarUrl: charAvatarUrl || s.avatarUrl,
                        systemPrompt: charSystemPrompt || s.systemPrompt,
                        character: s.character ? { ...s.character, name: charName } : { name: charName }
                      };
                    }
                    return s;
                  }));
                  // align system prompt settings when saved
                  setSettings(prev => ({ ...prev, systemPrompt: charSystemPrompt }));
                  setIsCharEditOpen(false);
                  setToast({ message: "Profil Karakter berhasil diperbarui!", type: "success" });
                }}
                className="px-4 py-2 text-xs font-bold text-white bg-pink-600 hover:bg-pink-500 rounded-xl transition-all shadow-lg cursor-pointer"
              >
                Simpan Perubahan
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Token Statistics Dashboard Modal */}
      {isStatsOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4">
          <div className="bg-[#2d1b24] border border-[#452a38] rounded-2xl w-full max-w-2xl max-h-[90vh] shadow-2xl flex flex-col animate-scaleUp">
            <div className="bg-[#2d1b24] border-b border-[#38222d] p-5 flex items-center justify-between rounded-t-2xl shrink-0">
              <div className="flex items-center gap-3">
                <BarChart3 className="text-pink-400 animate-pulse" size={24} />
                <h2 className="text-xl font-bold text-gray-100">Audit & Statistik Token</h2>
              </div>
              <button 
                onClick={() => setIsStatsOpen(false)}
                className="p-1.5 text-gray-400 hover:text-white hover:bg-[#38222d] rounded-full transition-colors cursor-pointer"
              >
                <X size={22} />
              </button>
            </div>

            <div className="p-6 overflow-y-auto custom-scrollbar flex-1 space-y-6">
              {/* Filter Row */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 bg-[#23151c]/60 p-4 rounded-xl border border-[#38222d]">
                {/* Model Selector */}
                <div className="space-y-1">
                  <label className="block text-[10px] font-bold text-gray-400 uppercase tracking-widest">Pilih Model</label>
                  <select
                    value={statsSelectedModel}
                    onChange={e => setStatsSelectedModel(e.target.value)}
                    className="w-full bg-[#1a0f14] border border-[#452a38] text-gray-200 text-xs rounded-lg px-2.5 py-2 focus:outline-none focus:border-pink-500 font-medium text-white"
                  >
                    <option value="all" className="bg-[#2d1b24]">Ringkasan (Semua Model)</option>
                    {Array.from(new Set(tokenStatsLogs.map(l => l.modelName).filter(Boolean))).map((mName) => (
                      <option key={mName} value={mName} className="bg-[#2d1b24]">{mName}</option>
                    ))}
                    <option value="models/gemini-helium" className="bg-[#2d1b24]">models/gemini-helium</option>
                    <option value="gemini-helium" className="bg-[#2d1b24]">gemini-helium</option>
                    <option value="models/gemini-4-hydrogen" className="bg-[#2d1b24]">models/gemini-4-hydrogen</option>
                    <option value="gemini-4-hydrogen" className="bg-[#2d1b24]">gemini-4-hydrogen</option>
                    <option value="models/gemini-4-neon" className="bg-[#2d1b24]">models/gemini-4-neon</option>
                    <option value="gemini-4-neon" className="bg-[#2d1b24]">gemini-4-neon</option>
                    <option value="models/gemini-4-argon" className="bg-[#2d1b24]">models/gemini-4-argon</option>
                    <option value="gemini-4-argon" className="bg-[#2d1b24]">gemini-4-argon</option>
                    <option value="models/gemini-4-carbon" className="bg-[#2d1b24]">models/gemini-4-carbon</option>
                    <option value="gemini-4-carbon" className="bg-[#2d1b24]">gemini-4-carbon</option>
                    <option value="models/gemini-3.8-flash" className="bg-[#2d1b24]">models/gemini-3.8-flash</option>
                    <option value="gemini-3.8-flash" className="bg-[#2d1b24]">gemini-3.8-flash</option>
                    <option value="models/gemini-3.7-flash" className="bg-[#2d1b24]">models/gemini-3.7-flash</option>
                    <option value="models/gemini-3.6-flash" className="bg-[#2d1b24]">models/gemini-3.6-flash</option>
                    <option value="models/gemini-3.5-flash" className="bg-[#2d1b24]">models/gemini-3.5-flash</option>
                    <option value="models/gemini-3.5-flash-lite" className="bg-[#2d1b24]">models/gemini-3.5-flash-lite</option>
                    <option value="models/gemini-2.5-flash" className="bg-[#2d1b24]">models/gemini-2.5-flash</option>
                    <option value="models/gemini-2.5-pro" className="bg-[#2d1b24]">models/gemini-2.5-pro</option>
                    <option value="models/gemini-3.5-pro" className="bg-[#2d1b24]">models/gemini-3.5-pro</option>
                  </select>
                </div>

                {/* Time range Tabs */}
                <div className="space-y-1">
                  <label className="block text-[10px] font-bold text-gray-400 uppercase tracking-widest">Rentang Waktu</label>
                  <div className="flex h-9 p-0.5 bg-[#1a0f14] rounded-lg border border-[#452a38]">
                    {(['daily', 'weekly', 'monthly', 'all'] as const).map((range) => (
                      <button
                        key={range}
                        type="button"
                        onClick={() => setStatsTimeRange(range)}
                        className={cn(
                          "flex-1 text-[10px] font-bold uppercase tracking-wider rounded-md transition-all cursor-pointer",
                          statsTimeRange === range
                            ? "bg-pink-600 text-white shadow-md"
                            : "text-gray-400 hover:text-white hover:bg-[#2d1b24]"
                        )}
                      >
                        {range === 'daily' && "Hari Ini"}
                        {range === 'weekly' && "7 Hari"}
                        {range === 'monthly' && "30 Hari"}
                        {range === 'all' && "Semua"}
                      </button>
                    ))}
                  </div>
                </div>
              </div>

              {/* Statistics Results Dashboard */}
              {(() => {
                const logs = tokenStatsLogs;
                const now = new Date();
                
                // Filter by time range
                const filteredByTime = logs.filter(log => {
                  if (statsTimeRange !== 'all' && log.isImported) {
                    return false;
                  }
                  if (!log.timestamp) return false;
                  const logDate = new Date(log.timestamp);
                  const diffTime = Math.abs(now.getTime() - logDate.getTime());
                  const diffDays = diffTime / (1000 * 60 * 60 * 24);
                  
                  if (statsTimeRange === 'daily') return diffDays <= 1;
                  if (statsTimeRange === 'weekly') return diffDays <= 7;
                  if (statsTimeRange === 'monthly') return diffDays <= 30;
                  return true;
                });

                // Filter by model
                const finalLogs = statsSelectedModel === 'all'
                  ? filteredByTime
                  : filteredByTime.filter(log => log.modelName === statsSelectedModel);

                // Calculations
                let totalPrompt = 0;
                let totalCandidates = 0;
                let totalTokens = 0;
                let totalDurationMs = 0;
                let queryCount = finalLogs.length;

                finalLogs.forEach(l => {
                  totalPrompt += l.promptTokens || 0;
                  totalCandidates += l.candidatesTokens || 0;
                  totalTokens += l.totalTokens || (totalPrompt + totalCandidates);
                  totalDurationMs += l.durationMs || 0;
                });

                const averageSpeed = totalDurationMs > 0 ? parseFloat((totalCandidates / (totalDurationMs / 1000)).toFixed(1)) : 0;
                const averageLatencySec = queryCount > 0 ? parseFloat(((totalDurationMs / queryCount) / 1000).toFixed(2)) : 0;

                return (
                  <div className="space-y-6">
                    {/* Bento Grid Panel */}
                    <div className="grid grid-cols-2 sm:grid-cols-3 gap-3.5">
                      {/* Generasi Token (Output) */}
                      <div className="bg-[#201319] border border-[#3d232f] rounded-xl p-4 flex flex-col justify-between shadow-md">
                        <span className="text-[10px] font-bold text-gray-500 uppercase tracking-widest">Generasi Token (Out)</span>
                        <span className="text-xl md:text-2xl font-bold font-mono text-pink-400 mt-1">{totalCandidates.toLocaleString()}</span>
                        <p className="text-[9px] text-gray-400 font-medium mt-1">Dibuat oleh AI asisten</p>
                      </div>

                      {/* Token Konteks (In) */}
                      <div className="bg-[#1c1218] border border-[#38202b] rounded-xl p-4 flex flex-col justify-between shadow-md border-rose-500/5">
                        <span className="text-[10px] font-bold text-gray-500 uppercase tracking-widest">Konteks Terkirim (In)</span>
                        <span className="text-xl md:text-2xl font-bold font-mono text-rose-300 mt-1">{totalPrompt.toLocaleString()}</span>
                        <p className="text-[9px] text-gray-400 font-medium mt-1">Pesan riwayat + lorebook</p>
                      </div>

                      {/* Total Token */}
                      <div className="bg-[#181116] border border-[#301c25] rounded-xl p-4 sm:col-span-1 col-span-2 flex flex-col justify-between shadow-md">
                        <span className="text-[10px] font-bold text-gray-500 uppercase tracking-widest">Total Konsumsi Token</span>
                        <span className="text-xl md:text-2xl font-bold font-mono text-white mt-1">{(totalPrompt + totalCandidates).toLocaleString()}</span>
                        <p className="text-[9px] text-gray-400 font-medium mt-1">Akumulasi penggunaan</p>
                      </div>

                      {/* Kecepatan Rata-rata */}
                      <div className="bg-[#151a16] border border-green-950/40 rounded-xl p-4 flex flex-col justify-between shadow-md">
                        <span className="text-[10px] font-bold text-gray-500 uppercase tracking-widest">Kecepatan Rerata</span>
                        <span className="text-xl md:text-2xl font-bold font-mono text-green-400 mt-1">{averageSpeed} <span className="text-xs">t/s</span></span>
                        <p className="text-[9px] text-gray-400 font-medium mt-1">Tokens generated per second</p>
                      </div>

                      {/* Rerata Latency */}
                      <div className="bg-[#14151a] border border-blue-950/40 rounded-xl p-4 flex flex-col justify-between shadow-md">
                        <span className="text-[10px] font-bold text-gray-500 uppercase tracking-widest">Latensi Rerata</span>
                        <span className="text-xl md:text-2xl font-bold font-mono text-blue-400 mt-1">{averageLatencySec} <span className="text-xs font-sans">s</span></span>
                        <p className="text-[9px] text-gray-400 font-medium mt-1">Waktu tunggu per respon</p>
                      </div>

                      {/* Jumlah Request */}
                      <div className="bg-[#1a0f14] border border-[#3c2532]/20 rounded-xl p-4 flex flex-col justify-between shadow-md">
                        <span className="text-[10px] font-bold text-gray-500 uppercase tracking-widest">Total Query</span>
                        <span className="text-xl md:text-2xl font-bold font-mono text-gray-300 mt-1">{queryCount} <span className="text-xs font-sans">Respons</span></span>
                        <p className="text-[9px] text-gray-400 font-medium mt-1">Iterasi dialog sukses</p>
                      </div>
                    </div>

                    {/* Disclaimer section */}
                    {queryCount === 0 ? (
                      <div className="p-10 text-center rounded-xl border border-dashed border-[#543444] bg-[#23151c]/10">
                        <Activity className="mx-auto text-gray-600 mb-2 animate-bounce" size={28} />
                        <h4 className="text-sm font-semibold text-gray-400">Belum Ada Riwayat Logger</h4>
                        <p className="text-xs text-gray-500 max-w-xs mx-auto mt-1">
                          Lakukan percakapan terlebih dahulu agar model mengestimasi audit statistika token Anda.
                        </p>
                      </div>
                    ) : (
                      <div className="p-3.5 bg-blue-950/10 border border-blue-500/10 rounded-xl flex gap-3 text-xs text-blue-300">
                        <Info size={16} className="shrink-0 mt-0.5" />
                        <div>
                          <p className="font-semibold">Estimasi Berdasarkan Aturan Model</p>
                          <p className="opacity-80 mt-0.5">
                            Metrik dihitung real-time per token generasi sesungguhnya. Waktu berpikir (Reasoning Duration) telah dipotong dari perhitungan kecepatan output (`t/s`) agar menyisakan analisis transmisi sebenarnya.
                          </p>
                        </div>
                      </div>
                    )}
                  </div>
                );
              })()}
            </div>

            <div className="p-4 sm:p-5 border-t border-[#38222d] flex flex-wrap gap-2 justify-between shrink-0 rounded-b-2xl bg-[#2d1b24] items-center">
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => {
                    if (confirm("Apakah Anda yakin ingin menghapus seluruh log statistik penggunaan token?")) {
                      setTokenStatsLogs([]);
                      safeLocalforage.setItem("token_stats_logs", []);
                      setToast({ message: "Seluruh logs statistik berhasil di-reset!", type: "success" });
                    }
                  }}
                  disabled={tokenStatsLogs.length === 0}
                  className={cn(
                    "flex items-center gap-1 text-[11px] font-bold text-red-400 hover:text-red-300 transition-colors cursor-pointer px-2 py-1.5 rounded-lg hover:bg-red-950/30",
                    tokenStatsLogs.length === 0 && "opacity-45 cursor-not-allowed hover:bg-transparent"
                  )}
                  title="Hapus riwayat statistik lokal"
                >
                  <Trash2 size={13} />
                  <span>Reset</span>
                </button>
              </div>

              {/* Hidden file input for importing stats */}
              <input
                ref={statsFileInputRef}
                type="file"
                accept=".json,application/json"
                className="hidden"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) handleImportStats(file);
                  e.target.value = "";
                }}
              />

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => statsFileInputRef.current?.click()}
                  className="flex items-center gap-1.5 px-3 py-1.5 bg-[#38222d] hover:bg-[#482c3a] text-gray-200 border border-[#4d283c] rounded-xl text-xs font-semibold transition-all cursor-pointer shadow-sm active:scale-95"
                  title="Impor riwayat statistik dari perangkat lain (.json)"
                >
                  <Upload size={13} className="text-pink-400" />
                  <span>Impor (.json)</span>
                </button>

                <button
                  type="button"
                  onClick={handleExportStats}
                  disabled={tokenStatsLogs.length === 0}
                  className={cn(
                    "flex items-center gap-1.5 px-3 py-1.5 bg-[#38222d] hover:bg-[#482c3a] text-gray-200 border border-[#4d283c] rounded-xl text-xs font-semibold transition-all cursor-pointer shadow-sm active:scale-95",
                    tokenStatsLogs.length === 0 && "opacity-40 cursor-not-allowed active:scale-100"
                  )}
                  title="Ekspor seluruh riwayat statistik AI ke file .json"
                >
                  <Download size={13} className="text-emerald-400" />
                  <span>Ekspor (.json)</span>
                </button>

                <button 
                  onClick={() => setIsStatsOpen(false)}
                  className="px-5 py-1.5 bg-pink-600 hover:bg-pink-700 text-white rounded-xl transition-all shadow-md text-xs font-bold cursor-pointer"
                >
                  Tutup
                </button>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Delete Confirmation Dialog */}
      {chatToDelete && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4">
          <div className="bg-[#2d1b24] border border-[#452a38] rounded-xl w-full max-w-sm shadow-2xl p-6">
            <h3 className="text-lg font-semibold text-white mb-2">Hapus Obrolan?</h3>
            <p className="text-gray-400 text-sm mb-6">
              Apakah Anda yakin ingin menghapus obrolan ini? Tindakan ini tidak dapat dibatalkan.
            </p>
            <div className="flex justify-end gap-3">
              <button 
                onClick={() => setChatToDelete(null)}
                className="px-4 py-2 text-sm font-medium text-gray-300 hover:text-white hover:bg-[#452a38] rounded-lg transition-colors"
              >
                Batal
              </button>
              <button 
                onClick={() => deleteSession(chatToDelete)}
                className="px-4 py-2 text-sm font-medium bg-red-600 hover:bg-red-700 text-white rounded-lg transition-colors"
              >
                Hapus
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Edit / Delete Lorebook Summary Modal */}
      {editingSummaryMsg && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 backdrop-blur-xs p-4 animate-in fade-in duration-150">
          <div className="bg-[#23121c] border border-[#4d233e] rounded-2xl w-full max-w-2xl shadow-2xl overflow-hidden animate-in zoom-in-95 duration-150">
            <div className="bg-[#2e1726] border-b border-[#4d233e] px-5 py-3.5 flex items-center justify-between">
              <div className="flex items-center gap-2">
                <FileText className="w-4 h-4 text-emerald-400" />
                <h3 className="text-sm font-bold text-gray-100">Edit Ringkasan Lorebook (Auto-Chunked)</h3>
              </div>
              <button
                type="button"
                onClick={() => setEditingSummaryMsg(null)}
                className="text-gray-400 hover:text-white p-1 rounded-lg transition-colors cursor-pointer"
              >
                <X size={16} />
              </button>
            </div>
            <div className="p-5 space-y-4">
              <p className="text-xs text-gray-400">
                Ringkasan ini terindeks otomatis sebagai chunk memori ke dalam BM25 dan Pencarian Vektor. Mengedit atau menghapusnya akan langsung memperbarui kedua indeks pencarian untuk giliran obrolan berikutnya.
              </p>
              <div className="space-y-1.5">
                <div className="flex items-center justify-between">
                  <label className="block text-xs font-bold text-gray-400 uppercase tracking-wider">Isi Ringkasan Peristiwa</label>
                  <span className="text-[11px] font-mono text-emerald-400 bg-emerald-950/60 border border-emerald-500/30 px-2 py-0.5 rounded">
                    {(editingSummaryMsg.summary || "").length} karakter
                  </span>
                </div>
                <textarea
                  value={editingSummaryMsg.summary}
                  onChange={(e) => setEditingSummaryMsg({ ...editingSummaryMsg, summary: e.target.value })}
                  rows={9}
                  className="w-full min-h-[200px] bg-[#150a11] border border-[#4d233e] focus:border-pink-500 rounded-xl p-3.5 text-[14px] font-mono text-gray-200 focus:outline-none custom-scrollbar leading-relaxed resize-y shadow-inner"
                  placeholder="Tulis ringkasan peristiwa lorebook..."
                />
              </div>
              <div className="flex items-center justify-between pt-1">
                <button
                  type="button"
                  onClick={() => handleDeleteSummary(editingSummaryMsg.idx, editingSummaryMsg.bubbleId)}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 bg-red-950/60 hover:bg-red-900/80 text-red-300 border border-red-800/50 rounded-xl text-xs font-semibold transition-all cursor-pointer"
                >
                  <Trash2 size={13} />
                  <span>Hapus Summary</span>
                </button>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => setEditingSummaryMsg(null)}
                    className="px-3.5 py-1.5 text-xs font-medium text-gray-400 hover:text-white bg-[#2e1726] rounded-xl transition-colors cursor-pointer"
                  >
                    Batal
                  </button>
                  <button
                    type="button"
                    onClick={() => handleSaveEditedSummary(editingSummaryMsg.idx, editingSummaryMsg.bubbleId, editingSummaryMsg.summary)}
                    className="inline-flex items-center gap-1.5 px-4 py-1.5 text-xs font-semibold bg-pink-600 hover:bg-pink-500 active:scale-95 text-white rounded-xl transition-all shadow-md shadow-pink-950/40 cursor-pointer"
                  >
                    <Save size={13} />
                    <span>Simpan Perubahan</span>
                  </button>
                </div>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
