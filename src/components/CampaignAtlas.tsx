import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import {
  AlertCircle,
  BookOpen,
  CalendarClock,
  CheckCircle2,
  CircleHelp,
  Database,
  Globe2,
  Layers3,
  Network,
  RefreshCw,
  Search,
  ShieldCheck,
  Sparkles,
  Users,
  X,
  type LucideIcon,
} from "lucide-react";

type AtlasTab = "overview" | "characters" | "relationships" | "world" | "memories";
type AnyRecord = Record<string, any>;

interface AtlasData {
  status: AnyRecord | null;
  mode: AnyRecord | null;
  profiles: AnyRecord[];
  relationships: AnyRecord[];
  entities: AnyRecord[];
  facts: AnyRecord[];
  memories: AnyRecord[];
  evolutions: AnyRecord[];
}

interface CampaignAtlasProps {
  open: boolean;
  sessionId: string;
  sessionName: string;
  onClose: () => void;
}

const EMPTY_DATA: AtlasData = {
  status: null,
  mode: null,
  profiles: [],
  relationships: [],
  entities: [],
  facts: [],
  memories: [],
  evolutions: [],
};

const TABS: Array<{ id: AtlasTab; label: string; icon: LucideIcon }> = [
  { id: "overview", label: "Overview", icon: Layers3 },
  { id: "characters", label: "Characters", icon: Users },
  { id: "relationships", label: "Relationships", icon: Network },
  { id: "world", label: "World", icon: Globe2 },
  { id: "memories", label: "Memories", icon: BookOpen },
];

function asArray(value: unknown): AnyRecord[] {
  return Array.isArray(value) ? value : [];
}

function displayValue(value: unknown, fallback = "Not recorded"): string {
  if (typeof value === "string" && value.trim()) return value.trim();
  if (typeof value === "number" && Number.isFinite(value)) return String(value);
  return fallback;
}

function formatTime(value: unknown): string {
  if (typeof value === "number" && Number.isFinite(value)) {
    const date = new Date(value);
    if (!Number.isNaN(date.getTime())) return date.toLocaleString();
  }
  if (typeof value === "string" && value.trim()) {
    const date = new Date(value);
    if (!Number.isNaN(date.getTime())) return date.toLocaleString();
    return value;
  }
  return "Time not recorded";
}

function statusTone(value: unknown): string {
  switch (String(value || "").toLowerCase()) {
    case "accepted":
    case "active":
    case "completed":
    case "canon":
      return "border-emerald-500/30 bg-emerald-500/10 text-emerald-300";
    case "candidate":
    case "planned":
    case "unknown":
      return "border-amber-500/30 bg-amber-500/10 text-amber-300";
    case "disputed":
    case "cancelled":
      return "border-rose-500/30 bg-rose-500/10 text-rose-300";
    case "rejected":
    case "archived":
    case "ended":
    case "superseded":
      return "border-gray-600/50 bg-gray-700/30 text-gray-400";
    default:
      return "border-[#56384a] bg-[#321e2b] text-gray-300";
  }
}

function StatusPill({ value }: { value: unknown }) {
  const label = displayValue(value, "Unclassified");
  return (
    <span className={"inline-flex items-center rounded-full border px-2 py-0.5 text-[10px] font-semibold tracking-wide " + statusTone(value)}>
      {label}
    </span>
  );
}

function Metric({ label, value, icon: Icon }: { label: string; value: unknown; icon: typeof Globe2 }) {
  return (
    <div className="rounded-xl border border-[#49303d] bg-[#21131b] p-3">
      <div className="flex items-center justify-between gap-2 text-gray-400">
        <span className="text-[10px] font-semibold uppercase tracking-wider">{label}</span>
        <Icon size={15} className="text-pink-400" />
      </div>
      <div className="mt-2 text-2xl font-semibold tabular-nums text-gray-100">{displayValue(value, "0")}</div>
    </div>
  );
}

function TagList({ values }: { values: unknown }) {
  const list = Array.isArray(values) ? values.filter((item) => typeof item === "string" && item.trim()) : [];
  if (list.length === 0) return <span className="text-xs text-gray-500">No entries recorded.</span>;
  return (
    <div className="flex flex-wrap gap-1.5">
      {list.slice(0, 10).map((item, index) => (
        <span key={String(item) + index} className="rounded-md border border-[#55364a] bg-[#321e2b] px-2 py-1 text-[11px] text-pink-100">
          {item}
        </span>
      ))}
      {list.length > 10 && <span className="px-1 py-1 text-[10px] text-gray-500">+{list.length - 10} more</span>}
    </div>
  );
}

function Card({ children, className = "" }: { children: ReactNode; className?: string }) {
  return <section className={"rounded-xl border border-[#49303d] bg-[#21131b] p-3.5 " + className}>{children}</section>;
}

function EmptyState({ title, detail }: { title: string; detail: string }) {
  return (
    <div className="flex min-h-40 flex-col items-center justify-center gap-2 rounded-xl border border-dashed border-[#513748] bg-[#1b1017] px-5 py-8 text-center">
      <CircleHelp size={22} className="text-gray-500" />
      <p className="text-sm font-semibold text-gray-300">{title}</p>
      <p className="max-w-md text-xs leading-relaxed text-gray-500">{detail}</p>
    </div>
  );
}

function searchText(item: AnyRecord): string {
  try {
    return JSON.stringify(item).toLocaleLowerCase();
  } catch {
    return "";
  }
}

export function CampaignAtlas({ open, sessionId, sessionName, onClose }: CampaignAtlasProps) {
  const [tab, setTab] = useState<AtlasTab>("overview");
  const [search, setSearch] = useState("");
  const [data, setData] = useState<AtlasData>(EMPTY_DATA);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const abortRef = useRef<AbortController | null>(null);

  const loadData = useCallback(async () => {
    if (!sessionId) return;
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    setLoading(true);
    setError("");

    const base = "/api/memory-v4/" + encodeURIComponent(sessionId);
    const getJson = async (path: string) => {
      const response = await fetch(base + path, { signal: controller.signal });
      const payload = await response.json();
      if (!response.ok || payload?.success === false) {
        throw new Error(payload?.error || ("Request failed (" + response.status + ")"));
      }
      return payload;
    };

    try {
      const [status, mode, profiles, relationships, entities, facts, memories, evolutions] = await Promise.all([
        getJson("/status"),
        getJson("/roleplay-mode"),
        getJson("/npc-profiles"),
        getJson("/npc-relationships"),
        getJson("/world/entities"),
        getJson("/world/facts?includePlanned=true&includeDisputed=true&includeCandidates=true"),
        getJson("/records"),
        getJson("/npc-evolutions"),
      ]);

      if (controller.signal.aborted) return;
      setData({
        status: status.status || null,
        mode: mode.profile || null,
        profiles: asArray(profiles.profiles),
        relationships: asArray(relationships.relationships),
        entities: asArray(entities.entities),
        facts: asArray(facts.facts),
        memories: asArray(memories.records),
        evolutions: asArray(evolutions.evolutions),
      });
    } catch (err: any) {
      if (err?.name !== "AbortError" && !controller.signal.aborted) {
        setError(err?.message || String(err));
      }
    } finally {
      if (!controller.signal.aborted) setLoading(false);
    }
  }, [sessionId]);

  useEffect(() => {
    if (open) {
      void loadData();
    } else {
      abortRef.current?.abort();
    }
    return () => abortRef.current?.abort();
  }, [open, loadData]);

  useEffect(() => {
    setSearch("");
    setTab("overview");
  }, [sessionId]);

  const query = search.trim().toLocaleLowerCase();
  const filteredProfiles = useMemo(
    () => data.profiles.filter((item) => !query || searchText(item).includes(query)),
    [data.profiles, query]
  );
  const filteredRelationships = useMemo(
    () => data.relationships.filter((item) => !query || searchText(item).includes(query)),
    [data.relationships, query]
  );
  const filteredEntities = useMemo(
    () => data.entities.filter((item) => !query || searchText(item).includes(query)),
    [data.entities, query]
  );
  const filteredFacts = useMemo(
    () => data.facts.filter((item) => !query || searchText(item).includes(query)),
    [data.facts, query]
  );
  const filteredMemories = useMemo(
    () => data.memories.filter((item) => !query || searchText(item).includes(query)),
    [data.memories, query]
  );

  const characterNames = useMemo(() => {
    const names = new Map<string, string>();
    for (const profile of data.profiles) {
      if (profile.characterId) names.set(profile.characterId, profile.displayName || profile.characterId);
    }
    for (const entity of data.entities) {
      if (entity.id && entity.name && !names.has(entity.id)) names.set(entity.id, entity.name);
    }
    return names;
  }, [data.profiles, data.entities]);

  const resolveName = (id: unknown) => {
    const key = displayValue(id, "");
    return characterNames.get(key) || key || "Unknown entity";
  };

  if (!open) return null;

  const status = data.status || {};
  const mode = data.mode;
  const title = sessionName || "Current campaign";

  return (
    <div className="fixed inset-0 z-[70] flex items-center justify-center bg-black/80 p-2 sm:p-4 animate-in fade-in duration-150">
      <div className="flex max-h-[96vh] w-full max-w-6xl flex-col overflow-hidden rounded-2xl border border-[#654357] bg-[#180e14] shadow-2xl">
        <div className="flex shrink-0 items-center justify-between gap-3 border-b border-[#49303d] bg-[#24141e] px-4 py-3 sm:px-5">
          <div className="flex min-w-0 items-center gap-3">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-pink-500/30 bg-pink-500/10 text-pink-300">
              <Globe2 size={21} />
            </div>
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <h2 className="truncate text-base font-semibold text-gray-100 sm:text-lg">Campaign Atlas</h2>
                <span className="hidden rounded-full border border-pink-500/30 bg-pink-500/10 px-2 py-0.5 text-[9px] font-bold uppercase tracking-wider text-pink-300 sm:inline-flex">Memory V4</span>
              </div>
              <p className="truncate text-xs text-gray-400">{title}</p>
            </div>
          </div>
          <div className="flex shrink-0 items-center gap-2">
            <button
              type="button"
              onClick={() => void loadData()}
              disabled={loading}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[#56394b] bg-[#321e2b] px-2.5 py-2 text-xs font-medium text-gray-200 transition-colors hover:bg-[#45283a] disabled:opacity-50"
              title="Refresh campaign data"
            >
              <RefreshCw size={13} className={loading ? "animate-spin" : ""} />
              <span className="hidden sm:inline">Refresh</span>
            </button>
            <button type="button" onClick={onClose} className="rounded-lg p-2 text-gray-400 transition-colors hover:bg-[#432638] hover:text-white" aria-label="Close Campaign Atlas">
              <X size={19} />
            </button>
          </div>
        </div>

        <div className="flex shrink-0 items-center gap-1 overflow-x-auto border-b border-[#49303d] bg-[#1e1119] px-3 py-2 custom-scrollbar">
          {TABS.map((item) => {
            const Icon = item.icon;
            const active = tab === item.id;
            return (
              <button
                type="button"
                key={item.id}
                onClick={() => setTab(item.id)}
                className={"inline-flex shrink-0 items-center gap-2 rounded-lg px-3 py-2 text-xs font-semibold transition-colors " + (active ? "border border-pink-500/30 bg-pink-500/10 text-pink-200" : "border border-transparent text-gray-400 hover:bg-[#321e2b] hover:text-gray-100")}
              >
                <Icon size={14} />
                {item.label}
              </button>
            );
          })}
          <div className="ml-auto hidden min-w-52 max-w-xs flex-1 items-center sm:flex">
            <div className="relative w-full">
              <Search size={13} className="absolute left-3 top-1/2 -translate-y-1/2 text-gray-500" />
              <input
                value={search}
                onChange={(event) => setSearch(event.target.value)}
                placeholder="Search this campaign..."
                className="w-full rounded-lg border border-[#49303d] bg-[#150b11] py-2 pl-8 pr-3 text-xs text-gray-200 outline-none placeholder:text-gray-600 focus:border-pink-500/60"
              />
            </div>
          </div>
        </div>

        <div className="shrink-0 px-3 pt-3 sm:hidden">
          <div className="relative">
            <Search size={13} className="absolute left-3 top-1/2 -translate-y-1/2 text-gray-500" />
            <input
              value={search}
              onChange={(event) => setSearch(event.target.value)}
              placeholder="Search this campaign..."
              className="w-full rounded-lg border border-[#49303d] bg-[#150b11] py-2.5 pl-8 pr-3 text-xs text-gray-200 outline-none placeholder:text-gray-600 focus:border-pink-500/60"
            />
          </div>
        </div>

        <div className="min-h-0 flex-1 overflow-y-auto p-3 sm:p-5 custom-scrollbar">
          {loading && !status.engineVersion ? (
            <div className="flex min-h-64 flex-col items-center justify-center gap-3 text-sm text-gray-400">
              <RefreshCw size={22} className="animate-spin text-pink-400" />
              Loading campaign records...
            </div>
          ) : error ? (
            <div className="mx-auto flex min-h-64 max-w-xl flex-col items-center justify-center gap-3 text-center">
              <AlertCircle size={26} className="text-rose-400" />
              <p className="text-sm font-semibold text-gray-200">Campaign data could not be loaded</p>
              <p className="text-xs leading-relaxed text-gray-400">{error}</p>
              <button type="button" onClick={() => void loadData()} className="rounded-lg border border-pink-500/30 bg-pink-500/10 px-3 py-2 text-xs font-semibold text-pink-200 hover:bg-pink-500/20">Try again</button>
            </div>
          ) : (
            <>
              {tab === "overview" && (
                <div className="space-y-4">
                  <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                    <Metric label="Memory records" value={status.recordsCount ?? data.memories.length} icon={Database} />
                    <Metric label="Characters" value={data.profiles.length} icon={Users} />
                    <Metric label="Relationships" value={data.relationships.length} icon={Network} />
                    <Metric label="World entities" value={status.worldEntities ?? data.entities.length} icon={Globe2} />
                  </div>

                  <div className="grid gap-3 lg:grid-cols-[1.2fr_0.8fr]">
                    <Card>
                      <div className="mb-3 flex items-center gap-2">
                        <Sparkles size={16} className="text-pink-400" />
                        <h3 className="text-sm font-semibold text-gray-100">Campaign profile</h3>
                      </div>
                      {mode ? (
                        <div className="space-y-3">
                          <div className="flex flex-wrap gap-2">
                            <StatusPill value={mode.genre} />
                            <StatusPill value={mode.purpose} />
                          </div>
                          <p className="text-sm text-gray-200">Presentation: <span className="font-mono text-pink-200">{displayValue(mode.formatId)}</span></p>
                          {mode.ruleset && <p className="text-xs text-gray-400">Ruleset: {mode.ruleset}</p>}
                          <p className="text-[11px] text-gray-500">Mode is stored per campaign and only changes through explicit mode selection.</p>
                        </div>
                      ) : (
                        <p className="text-xs leading-relaxed text-gray-400">No campaign mode has been set. The roleplay can continue using its existing character and system prompt.</p>
                      )}
                    </Card>

                    <Card>
                      <div className="mb-3 flex items-center gap-2">
                        <ShieldCheck size={16} className="text-emerald-400" />
                        <h3 className="text-sm font-semibold text-gray-100">Engine status</h3>
                      </div>
                      <div className="space-y-2 text-xs">
                        <div className="flex items-center justify-between gap-3"><span className="text-gray-400">Engine version</span><strong className="text-gray-100">v{displayValue(status.engineVersion, "?")}</strong></div>
                        <div className="flex items-center justify-between gap-3"><span className="text-gray-400">Snapshot schema</span><strong className="text-gray-100">v{displayValue(status.snapshotSchemaVersion, "?")}</strong></div>
                        <div className="flex items-center justify-between gap-3"><span className="text-gray-400">Retrieval</span><StatusPill value={status.retrievalMode} /></div>
                        <div className="flex items-center justify-between gap-3"><span className="text-gray-400">Episodes</span><strong className="text-gray-100">{displayValue(status.episodesCount, "0")}</strong></div>
                        <div className="flex items-center justify-between gap-3"><span className="text-gray-400">NPC knowledge grants</span><strong className="text-gray-100">{displayValue(status.npcKnowledgeGrants, "0")}</strong></div>
                      </div>
                    </Card>
                  </div>

                  <div className="grid gap-3 md:grid-cols-2">
                    <Card>
                      <div className="mb-2 flex items-center justify-between gap-2">
                        <h3 className="text-sm font-semibold text-gray-100">Recent character profiles</h3>
                        <button type="button" onClick={() => setTab("characters")} className="text-[11px] font-semibold text-pink-300 hover:text-white">View all</button>
                      </div>
                      {data.profiles.length ? (
                        <div className="space-y-2">
                          {data.profiles.slice(0, 4).map((profile) => (
                            <div key={profile.characterId} className="flex items-start justify-between gap-2 border-t border-[#49303d]/70 pt-2 first:border-0 first:pt-0">
                              <div className="min-w-0">
                                <p className="truncate text-xs font-semibold text-gray-100">{displayValue(profile.displayName, profile.characterId)}</p>
                                <p className="truncate text-[11px] text-gray-500">{displayValue(profile.role, "Role not recorded")}</p>
                              </div>
                              <StatusPill value={profile.reviewStatus} />
                            </div>
                          ))}
                        </div>
                      ) : <p className="text-xs text-gray-500">No NPC profiles recorded yet.</p>}
                    </Card>
                    <Card>
                      <div className="mb-2 flex items-center justify-between gap-2">
                        <h3 className="text-sm font-semibold text-gray-100">World state snapshot</h3>
                        <button type="button" onClick={() => setTab("world")} className="text-[11px] font-semibold text-pink-300 hover:text-white">Explore</button>
                      </div>
                      <div className="space-y-2 text-xs">
                        <div className="flex justify-between gap-2"><span className="text-gray-400">Tracked entities</span><strong className="text-gray-100">{data.entities.length}</strong></div>
                        <div className="flex justify-between gap-2"><span className="text-gray-400">World facts</span><strong className="text-gray-100">{data.facts.length}</strong></div>
                        <div className="flex justify-between gap-2"><span className="text-gray-400">NPC evolutions</span><strong className="text-gray-100">{data.evolutions.length}</strong></div>
                        <div className="flex justify-between gap-2"><span className="text-gray-400">Knowledge ledger</span><strong className="text-gray-100">{displayValue(status.npcKnowledgeGrants, "0")} grants</strong></div>
                      </div>
                    </Card>
                  </div>
                </div>
              )}

              {tab === "characters" && (
                <div className="space-y-3">
                  <div className="flex flex-wrap items-end justify-between gap-2">
                    <div><h3 className="text-sm font-semibold text-gray-100">Character directory</h3><p className="text-[11px] text-gray-500">Profiles remain separate from objective world facts. Candidate profiles are not automatically canon.</p></div>
                    <span className="text-[11px] text-gray-500">{filteredProfiles.length} of {data.profiles.length} profiles</span>
                  </div>
                  {filteredProfiles.length ? (
                    <div className="grid gap-3 md:grid-cols-2">
                      {filteredProfiles.map((profile) => {
                        const changes = data.evolutions.filter((item) => item.characterId === profile.characterId);
                        return (
                          <Card key={profile.characterId}>
                            <div className="mb-3 flex items-start justify-between gap-2">
                              <div className="min-w-0"><h4 className="truncate text-sm font-semibold text-gray-100">{displayValue(profile.displayName, profile.characterId)}</h4><p className="truncate font-mono text-[10px] text-gray-500">{profile.characterId}</p></div>
                              <StatusPill value={profile.reviewStatus} />
                            </div>
                            {profile.role && <p className="mb-2 text-xs text-gray-300">{profile.role}</p>}
                            <div className="space-y-2.5 text-xs">
                              <div><p className="mb-1 text-[10px] font-bold uppercase tracking-wider text-gray-500">Personality & traits</p><TagList values={[...(profile.personality || []), ...(profile.traits || [])]} /></div>
                              <div><p className="mb-1 text-[10px] font-bold uppercase tracking-wider text-gray-500">Motivations</p><TagList values={profile.motivations} /></div>
                              <div><p className="mb-1 text-[10px] font-bold uppercase tracking-wider text-gray-500">Fears & boundaries</p><TagList values={[...(profile.fears || []), ...(profile.boundaries || [])]} /></div>
                              {changes.length > 0 && <p className="border-t border-[#49303d] pt-2 text-[11px] text-pink-200">{changes.length} recorded character evolution{changes.length === 1 ? "" : "s"}</p>}
                              <p className="text-[10px] text-gray-600">Source: {displayValue(profile.source)} · Confidence: {typeof profile.confidence === "number" ? Math.round(profile.confidence * 100) + "%" : "Not recorded"}</p>
                            </div>
                          </Card>
                        );
                      })}
                    </div>
                  ) : <EmptyState title="No matching character profiles" detail="Profiles appear here when the memory engine has a source-backed NPC identity record. Try another search or sync the campaign lorebook from Settings." />}
                </div>
              )}

              {tab === "relationships" && (
                <div className="space-y-3">
                  <div><h3 className="text-sm font-semibold text-gray-100">Relationship graph records</h3><p className="text-[11px] text-gray-500">Directed, source-backed relations. The app does not assume that every relationship is reciprocal.</p></div>
                  {filteredRelationships.length ? (
                    <div className="space-y-2">
                      {filteredRelationships.map((edge) => (
                        <Card key={edge.id}>
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="rounded-lg border border-[#654357] bg-[#321e2b] px-2.5 py-1.5 text-xs font-semibold text-gray-100">{resolveName(edge.from)}</span>
                            <span className="text-[10px] font-mono text-pink-300">{displayValue(edge.relation)}</span>
                            <span className="rounded-lg border border-[#654357] bg-[#321e2b] px-2.5 py-1.5 text-xs font-semibold text-gray-100">{resolveName(edge.to)}</span>
                            <StatusPill value={edge.reviewStatus || edge.status} />
                          </div>
                          {edge.note && <p className="mt-2 text-xs text-gray-300">{edge.note}</p>}
                          <p className="mt-2 text-[10px] text-gray-500">Valid from: {formatTime(edge.validFrom)} · Confidence: {typeof edge.confidence === "number" ? Math.round(edge.confidence * 100) + "%" : "Not recorded"}</p>
                          <p className="mt-1 break-all text-[10px] text-gray-600">Source: {displayValue(edge.source)}</p>
                        </Card>
                      ))}
                    </div>
                  ) : <EmptyState title="No matching relationships" detail="Relationships are recorded as explicit directed edges. Add or evolve them through the memory engine's supported host workflows." />}
                </div>
              )}

              {tab === "world" && (
                <div className="space-y-4">
                  <div className="flex items-end justify-between gap-2"><div><h3 className="text-sm font-semibold text-gray-100">World state</h3><p className="text-[11px] text-gray-500">Entities and time-bounded facts, including plans and disputed information.</p></div><span className="text-[11px] text-gray-500">{filteredEntities.length} entities · {filteredFacts.length} facts</span></div>
                  <div className="grid gap-3 lg:grid-cols-2">
                    <div className="space-y-2">
                      <h4 className="text-xs font-bold uppercase tracking-wider text-gray-400">Entities</h4>
                      {filteredEntities.length ? filteredEntities.map((entity) => (
                        <Card key={entity.id}>
                          <div className="flex items-start justify-between gap-2"><div className="min-w-0"><p className="truncate text-sm font-semibold text-gray-100">{entity.name}</p><p className="font-mono text-[10px] text-gray-600">{entity.id}</p></div><StatusPill value={entity.reviewStatus} /></div>
                          <div className="mt-2 flex flex-wrap gap-1.5"><StatusPill value={entity.kind} />{Array.isArray(entity.tags) && entity.tags.slice(0, 4).map((tag: string) => <span key={tag} className="rounded-md bg-[#321e2b] px-2 py-0.5 text-[10px] text-gray-300">{tag}</span>)}</div>
                          {entity.description && <p className="mt-2 text-xs leading-relaxed text-gray-400">{entity.description}</p>}
                          <p className="mt-2 text-[10px] text-gray-600">Source: {displayValue(entity.source)}</p>
                        </Card>
                      )) : <EmptyState title="No world entities" detail="Entities are the durable identities of people, places, projects, organizations, assets, and other campaign objects." />}
                    </div>
                    <div className="space-y-2">
                      <h4 className="text-xs font-bold uppercase tracking-wider text-gray-400">Facts & plans</h4>
                      {filteredFacts.length ? filteredFacts.map((fact) => (
                        <Card key={fact.id}>
                          <div className="flex flex-wrap items-center gap-1.5"><StatusPill value={fact.status} /><StatusPill value={fact.assertion} /><StatusPill value={fact.reviewStatus} /></div>
                          <p className="mt-2 text-xs font-semibold text-gray-100">{resolveName(fact.subjectId)} <span className="font-mono text-pink-300">{fact.predicate}</span> {resolveName(fact.object)}</p>
                          <p className="mt-1 text-[10px] text-gray-500">{displayValue(fact.kind)} · Valid from {formatTime(fact.validFrom)}</p>
                          {fact.validTo !== undefined && <p className="text-[10px] text-gray-500">Valid until {formatTime(fact.validTo)}</p>}
                          {fact.note && <p className="mt-2 text-xs text-gray-400">{fact.note}</p>}
                          <p className="mt-2 break-all text-[10px] text-gray-600">Source: {displayValue(fact.source)}</p>
                        </Card>
                      )) : <EmptyState title="No world facts" detail="Facts describe changing states and relations. Planned facts remain plans until explicitly activated." />}
                    </div>
                  </div>
                </div>
              )}

              {tab === "memories" && (
                <div className="space-y-3">
                  <div className="flex items-end justify-between gap-2"><div><h3 className="text-sm font-semibold text-gray-100">Memory records</h3><p className="text-[11px] text-gray-500">Source-preserving records with evidence labels and review states.</p></div><span className="text-[11px] text-gray-500">{filteredMemories.length} of {data.memories.length}</span></div>
                  {filteredMemories.length ? (
                    <div className="space-y-2">
                      {filteredMemories.map((record) => (
                        <Card key={record.id}>
                          <div className="flex flex-wrap items-center gap-1.5">
                            <StatusPill value={record.kind} />
                            <StatusPill value={record.evidenceClass} />
                            <StatusPill value={record.reviewStatus} />
                          </div>
                          <h4 className="mt-2 text-xs font-semibold text-gray-100">{displayValue(record.title, record.id)}</h4>
                          <p className="mt-1 whitespace-pre-wrap break-words text-xs leading-relaxed text-gray-300">{displayValue(record.text, "No text stored.")}</p>
                          <div className="mt-2 flex flex-wrap gap-x-3 gap-y-1 border-t border-[#49303d] pt-2 text-[10px] text-gray-500">
                            <span>Source type: {displayValue(record.sourceType)}</span>
                            <span>Confidence: {typeof record.confidence === "number" ? Math.round(record.confidence * 100) + "%" : "Not recorded"}</span>
                            {record.storyTime !== undefined && <span>Story time: {formatTime(record.storyTime)}</span>}
                          </div>
                          <p className="mt-1 break-all text-[10px] text-gray-600">Source ID: {displayValue(record.sourceId)}</p>
                        </Card>
                      ))}
                    </div>
                  ) : <EmptyState title="No matching memories" detail="No source-backed records matched this search. Try clearing the search field or syncing the current lorebook." />}
                </div>
              )}
            </>
          )}
        </div>

        <div className="flex shrink-0 items-center justify-between gap-3 border-t border-[#49303d] bg-[#21131b] px-4 py-2.5">
          <div className="flex min-w-0 items-center gap-1.5 text-[10px] text-gray-500">
            <CalendarClock size={12} className="shrink-0" />
            <span className="truncate">Campaign data is read-only in this first Atlas release.</span>
          </div>
          <button type="button" onClick={onClose} className="shrink-0 rounded-lg bg-pink-600 px-4 py-2 text-xs font-semibold text-white transition-colors hover:bg-pink-500">Done</button>
        </div>
      </div>
    </div>
  );
}
