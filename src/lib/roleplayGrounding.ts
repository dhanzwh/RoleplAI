export interface GroundingSettingsInput {
  enableWebSearchGrounding?: boolean;
  enableMapsGrounding?: boolean;
  sceneContextLabel?: string;
}

export interface ChatTurnInput {
  role: "user" | "model";
  text: string;
}

export interface GeocodedPlace {
  query: string;
  name: string;
  displayName: string;
  category: string;
  lat: number;
  lon: number;
  city?: string;
  district?: string;
  country?: string;
  street?: string;
  source: "OpenStreetMap Nominatim" | "Photon OSM";
}

export interface RouteInfo {
  fromName: string;
  toName: string;
  distanceKm: number;
  durationMin: number;
  source: "OSRM OpenStreetMap";
}

export interface NearbyPlace {
  name: string;
  category: string;
  street?: string;
  district?: string;
  distanceKm?: number;
}

export interface WeatherInfo {
  locationName: string;
  temperatureC: number;
  humidityPct?: number;
  windKmh?: number;
  condition: string;
  timezone?: string;
}

export interface SearchSnippet {
  title: string;
  snippet: string;
  source: "DuckDuckGo" | "Wikipedia EN" | "Wikipedia ID" | "Wikivoyage" | "Wikidata" | "Bing News";
  url?: string;
}

export interface RoleplayGroundingResult {
  contextBlock: string;
  places: GeocodedPlace[];
  route?: RouteInfo;
  nearby: NearbyPlace[];
  weather?: WeatherInfo;
  searchResults: SearchSnippet[];
  durationMs: number;
}

const CACHE_TTL_MS = 15 * 60 * 1000;
const MAX_CACHE_SIZE = 200;

interface CacheEntry<T> {
  value: T;
  ts: number;
}

const geocodeCache = new Map<string, CacheEntry<GeocodedPlace | null>>();
const routeCache = new Map<string, CacheEntry<RouteInfo | null>>();
const weatherCache = new Map<string, CacheEntry<WeatherInfo | null>>();
const searchCache = new Map<string, CacheEntry<SearchSnippet[]>>();
const nearbyCache = new Map<string, CacheEntry<NearbyPlace[]>>();

function getCached<T>(map: Map<string, CacheEntry<T>>, key: string): T | undefined {
  const hit = map.get(key);
  if (!hit) return undefined;
  if (Date.now() - hit.ts > CACHE_TTL_MS) {
    map.delete(key);
    return undefined;
  }
  return hit.value;
}

function setCached<T>(map: Map<string, CacheEntry<T>>, key: string, value: T): void {
  if (map.size >= MAX_CACHE_SIZE) {
    const oldest = map.keys().next().value;
    if (oldest !== undefined) map.delete(oldest);
  }
  map.set(key, { value, ts: Date.now() });
}

const APP_USER_AGENT = "TavernRoleplayContext/1.0 (https://localhost; non-google-grounding)";

async function fetchJsonWithTimeout(url: string, timeoutMs: number = 2200, init?: RequestInit): Promise<any | null> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(url, {
      ...init,
      headers: {
        "User-Agent": APP_USER_AGENT,
        Accept: "application/json",
        ...(init?.headers || {}),
      },
      signal: controller.signal,
    });
    if (!res.ok) return null;
    return await res.json();
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

async function fetchTextWithTimeout(url: string, timeoutMs: number = 2200): Promise<string | null> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(url, {
      headers: {
        "User-Agent": APP_USER_AGENT,
        Accept: "application/rss+xml,application/xml,text/xml,*/*;q=0.8",
      },
      signal: controller.signal,
    });
    if (!res.ok) return null;
    return await res.text();
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

function stripHtmlAndEntities(raw: string): string {
  return (raw || "")
    .replace(/<!\[CDATA\[([\s\S]*?)\]\]>/g, "$1")
    .replace(/<[^>]+>/g, " ")
    .replace(/&quot;/g, '"')
    .replace(/&apos;|&#39;/g, "'")
    .replace(/&amp;/g, "&")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&nbsp;/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

const NOISE_WORDS = new Set([
  "aku", "saya", "kamu", "anda", "dia", "mereka", "kita", "kami", "iya", "tidak", "bukan", "jangan",
  "tolong", "mari", "ayo", "halo", "hai", "selamat", "pagi", "siang", "sore", "malam", "terima", "kasih",
  "hello", "hey", "hi", "please", "thank", "thanks", "yes", "no", "maybe", "good", "morning", "night",
  "afternoon", "evening", "okay", "sure", "well", "then", "now", "here", "there", "this", "that",
  "senin", "selasa", "rabu", "kamis", "jumat", "sabtu", "minggu",
  "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
  "januari", "februari", "maret", "april", "mei", "juni", "juli", "agustus", "september", "oktober", "november", "desember",
  "january", "february", "march", "may", "june", "july", "august", "october", "december",
  "kamar", "kamar mandi", "ruangan", "pintu", "jendela", "kasur", "meja", "kursi", "lobi", "lobby",
  "room", "bathroom", "bedroom", "door", "window", "bed", "table", "chair"
]);

function cleanCandidatePhrase(phrase: string): string {
  const trimmed = (phrase || "")
    .replace(/^[*_"'`(\[]+|[*_"'`),.!?;:\]]+$/g, "")
    .replace(/\s+/g, " ")
    .trim();
  if (!trimmed || trimmed.length < 3 || trimmed.length > 90) return "";
  const lower = trimmed.toLowerCase();
  if (NOISE_WORDS.has(lower)) return "";
  return trimmed;
}

function cleanSceneVenuePrefix(sceneLabel?: string): string {
  if (!sceneLabel) return "";
  // e.g. "JW Marriott Hotel Jakarta - Bathroom" -> "JW Marriott Hotel Jakarta"
  const parts = sceneLabel.split(/\s+[-–—|]\s+/);
  return cleanCandidatePhrase(parts[0] || sceneLabel);
}

interface ExtractedGroundingIntent {
  mapPlaces: string[];
  routeOrigin?: string;
  routeDestination?: string;
  nearbyAmenity?: string;
  searchQueries: string[];
  wantsWeather: boolean;
  wantsNews: boolean;
}

export function extractRoleplayGroundingQueries(
  latestUserMsg: string,
  priorHistory: ChatTurnInput[],
  sceneContextLabel?: string
): ExtractedGroundingIntent {
  const text = (latestUserMsg || "").trim();
  const lower = text.toLowerCase();

  const recentModelAndUser = (priorHistory || [])
    .slice(-4)
    .map(m => m.text || "")
    .join("\n");

  const mapPlaces: string[] = [];
  const searchQueries: string[] = [];
  const seenMap = new Set<string>();
  const seenSearch = new Set<string>();

  const addMapPlace = (raw: string) => {
    const cleaned = cleanCandidatePhrase(raw);
    if (!cleaned) return;
    const key = cleaned.toLowerCase();
    if (!seenMap.has(key)) {
      seenMap.add(key);
      mapPlaces.push(cleaned);
    }
  };

  const addSearchQuery = (raw: string) => {
    const cleaned = cleanCandidatePhrase(raw);
    if (!cleaned) return;
    const key = cleaned.toLowerCase();
    if (!seenSearch.has(key)) {
      seenSearch.add(key);
      searchQueries.push(cleaned);
    }
  };

  // 1. Explicit route detection ("dari X ke Y", "from X to Y")
  let routeOrigin: string | undefined;
  let routeDestination: string | undefined;
  const routeRegexes = [
    /\b(?:dari|from)\s+([A-Z0-9][A-Za-z0-9'&\.\-]*(?:\s+(?:[A-Z0-9][A-Za-z0-9'&\.\-]*|of|the|at|di|in)){0,5})\s+(?:ke|menuju|sampai|to|towards)\s+([A-Z0-9][A-Za-z0-9'&\.\-]*(?:\s+(?:[A-Z0-9][A-Za-z0-9'&\.\-]*|of|the|at|di|in)){0,5})/g,
    /\b(?:jarak|rute|distance|route|drive|berkendara|perjalanan)\s+(?:antara|between)?\s*([A-Z0-9][A-Za-z0-9'&\.\-]*(?:\s+(?:[A-Z0-9][A-Za-z0-9'&\.\-]*|of|the)){0,4})\s+(?:dan|ke|and|to)\s+([A-Z0-9][A-Za-z0-9'&\.\-]*(?:\s+(?:[A-Z0-9][A-Za-z0-9'&\.\-]*|of|the)){0,4})/g,
  ];
  for (const re of routeRegexes) {
    let m: RegExpExecArray | null;
    if ((m = re.exec(text)) !== null) {
      const orig = cleanCandidatePhrase(m[1]);
      const dest = cleanCandidatePhrase(m[2]);
      if (orig && dest && orig.toLowerCase() !== dest.toLowerCase()) {
        routeOrigin = orig;
        routeDestination = dest;
        addMapPlace(orig);
        addMapPlace(dest);
        break;
      }
    }
  }

  // 2. Preposition-anchored real-world places in user message
  const placeRegex = /\b(?:di|ke|dari|menuju|dekat|sekitar|alamat|jalan|bandara|hotel|stasiun|terminal|mall|restoran|kafe|cafe|rumah sakit|kampus|universitas|pantai|gunung|taman|museum|masjid|gereja|at|in|to|from|near|around|towards|arriving at|airport|hotel|station|mall|restaurant|street|avenue|road|park|beach)\s+([A-Z0-9][A-Za-z0-9'&\.\-]*(?:\s+(?:[A-Z0-9][A-Za-z0-9'&\.\-]*|of|the|at|in|di|&|-)){0,5})/g;
  let pm: RegExpExecArray | null;
  while ((pm = placeRegex.exec(text)) !== null) {
    addMapPlace(pm[1]);
  }

  // 3. Multi-word capitalized entity phrases (e.g. "JW Marriott Jakarta", "Soekarno-Hatta", "Tokyo Tower")
  const properPhraseRegex = /\b([A-Z][A-Za-z0-9'&.\-]+(?:\s+(?:of|the|in|at|&|-|[A-Z0-9][A-Za-z0-9'&.\-]+)){1,5})\b/g;
  let em: RegExpExecArray | null;
  while ((em = properPhraseRegex.exec(text)) !== null) {
    const cand = cleanCandidatePhrase(em[1]);
    if (!cand) continue;
    // Heuristic: if it contains venue/geo keywords, also consider as a map place
    if (/\b(hotel|resort|airport|bandara|mall|plaza|tower|center|centre|station|stasiun|street|jalan|jl\.|road|avenue|square|park|beach|pantai|kota|city|jakarta|bali|bandung|surabaya|yogyakarta|singapore|tokyo|seoul|london|paris|new york|bangkok|kuala lumpur|restaurant|cafe|hospital|museum|university|marriott|hilton|hyatt|kempinski|fairmont|ritz|terminal)\b/i.test(cand)) {
      addMapPlace(cand);
    }
    addSearchQuery(cand);
  }

  // Also grab single prominent capitalized words after location cues from priorHistory if user refers back ("hotel itu", "tempat ini", "ke sana")
  const sceneVenue = cleanSceneVenuePrefix(sceneContextLabel);
  const refersBackToCurrentPlace = /\b(hotel ini|tempat ini|lokasi ini|sekitar sini|dekat sini|bandara ini|kota ini|di sini|sekitarnya|nearby|near here|around here|close by|nearest|terdekat|this hotel|this place|this city)\b/i.test(text);

  if (!routeOrigin && mapPlaces.length === 1 && /\b(ke|menuju|pergi|berangkat|to|towards|go to|head to|drive to|taxi to|naik taksi ke|ojek ke)\b/i.test(text)) {
    // Check if there was a previous venue/scene to compute realistic travel time from previous place -> destination
    const prevVenueMatch = sceneVenue || (() => {
      const m = recentModelAndUser.match(/\b(?:di|at|in)\s+([A-Z][A-Za-z0-9'&\.\-]*(?:\s+(?:[A-Z][A-Za-z0-9'&\.\-]*|of|the)){1,4})/);
      return m ? cleanCandidatePhrase(m[1]) : "";
    })();
    if (prevVenueMatch && prevVenueMatch.toLowerCase() !== mapPlaces[0].toLowerCase()) {
      routeOrigin = prevVenueMatch;
      routeDestination = mapPlaces[0];
      addMapPlace(prevVenueMatch);
    }
  }

  if (mapPlaces.length === 0 && refersBackToCurrentPlace && sceneVenue) {
    addMapPlace(sceneVenue);
  }

  // 4. Nearby amenity detection
  let nearbyAmenity: string | undefined;
  const amenityRules: Array<[RegExp, string]> = [
    [/\b(restoran|rumah makan|makan|dinner|lunch|culinary|kuliner|restaurant|food)\b/i, "restaurant"],
    [/\b(kafe|kopi|coffee|cafe|nongkrong)\b/i, "cafe"],
    [/\b(bar|club|lounge|pub|nightlife|kelab)\b/i, "bar"],
    [/\b(rumah sakit|klinik|apotek|hospital|clinic|pharmacy)\b/i, "hospital"],
    [/\b(mall|plaza|belanja|shopping|supermarket|minimarket|toko)\b/i, "mall"],
    [/\b(atm|bank)\b/i, "bank"],
    [/\b(stasiun|halte|mrt|lrt|kereta|station|transit|bus)\b/i, "station"],
    [/\b(hotel|penginapan|resort)\b/i, "hotel"],
    [/\b(taman|park|museum|wisata|landmark)\b/i, "park"],
  ];
  if (refersBackToCurrentPlace || /\b(terdekat|dekat|sekitar|cari|rekomendasi|near|nearby|around|closest|recommend|where can we|dimana bisa)\b/i.test(text)) {
    for (const [re, amenity] of amenityRules) {
      if (re.test(text)) {
        nearbyAmenity = amenity;
        break;
      }
    }
  }

  // 5. Web search trigger detection (questions, real-world places, entities, factual cues)
  const hasQuestionOrFactualCue =
    text.includes("?") ||
    /\b(apa|siapa|berapa|bagaimana|gimana|kenapa|kapan|dimana|di mana|sejarah|fakta|info|informasi|harga|tarif|jam buka|buka jam|rekomendasi|menu|fasilitas|berita|kabar|cuaca|suhu|hujan|what|who|where|when|why|how|price|cost|history|facts|hours|open|menu|facilities|news|weather|forecast|temperature)\b/i.test(text);

  const wantsWeather = /\b(cuaca|suhu|hujan|panas|dingin|iklim|mendung|berangin|weather|forecast|temperature|rain|humid|climate)\b/i.test(text);
  const wantsNews = /\b(berita|kabar terbaru|hari ini|terkini|trending|viral|news|latest|today|recent|event|konser|festival)\b/i.test(text);

  if (hasQuestionOrFactualCue || mapPlaces.length > 0) {
    for (const mp of mapPlaces) {
      addSearchQuery(mp);
    }
  }

  // If user asked a general question with no proper entity extracted, build a concise clean search query from the core text
  if (hasQuestionOrFactualCue && searchQueries.length === 0 && text.length >= 6) {
    const stripped = text
      .replace(/\*[^*]+\*/g, " ")
      .replace(/\b(tolong|coba|aku mau tanya|kasih tahu|ceritain|please|tell me|can you)\b/gi, " ")
      .replace(/[?!.,]+/g, " ")
      .replace(/\s+/g, " ")
      .trim()
      .slice(0, 80);
    if (stripped.length >= 5) {
      if (refersBackToCurrentPlace && sceneVenue) {
        addSearchQuery(`${stripped} ${sceneVenue}`);
      } else {
        addSearchQuery(stripped);
      }
    }
  }

  return {
    mapPlaces: mapPlaces.slice(0, 2),
    routeOrigin,
    routeDestination,
    nearbyAmenity,
    searchQueries: searchQueries.slice(0, 2),
    wantsWeather,
    wantsNews,
  };
}

// =========================================================================
// FREE MAPS ENGINES (OpenStreetMap Nominatim, Photon Komoot, OSRM, Open-Meteo)
// =========================================================================

export async function geocodeFreeMapPlace(query: string): Promise<GeocodedPlace | null> {
  const cleanQ = (query || "").trim();
  if (!cleanQ) return null;
  const cacheKey = cleanQ.toLowerCase();
  const cached = getCached(geocodeCache, cacheKey);
  if (cached !== undefined) return cached;

  // Run OSM Nominatim and Photon Komoot concurrently and pick cleanest hit
  const [nominatimData, photonData] = await Promise.all([
    fetchJsonWithTimeout(
      `https://nominatim.openstreetmap.org/search?q=${encodeURIComponent(cleanQ)}&format=jsonv2&addressdetails=1&limit=2`,
      2200
    ),
    fetchJsonWithTimeout(
      `https://photon.komoot.io/api/?q=${encodeURIComponent(cleanQ)}&limit=2`,
      2200
    ),
  ]);

  let resolved: GeocodedPlace | null = null;

  if (Array.isArray(nominatimData) && nominatimData.length > 0) {
    const top = nominatimData[0];
    const lat = Number(top.lat);
    const lon = Number(top.lon);
    if (!Number.isNaN(lat) && !Number.isNaN(lon)) {
      const addr = top.address || {};
      resolved = {
        query: cleanQ,
        name: String(top.name || cleanQ),
        displayName: String(top.display_name || cleanQ),
        category: [top.category, top.type].filter(Boolean).join("/") || "place",
        lat,
        lon,
        street: addr.road || addr.pedestrian || undefined,
        district: addr.suburb || addr.city_district || addr.neighbourhood || undefined,
        city: addr.city || addr.town || addr.state_district || addr.state || undefined,
        country: addr.country || undefined,
        source: "OpenStreetMap Nominatim",
      };
    }
  }

  if (!resolved && Array.isArray(photonData?.features) && photonData.features.length > 0) {
    const feat = photonData.features[0];
    const coords = feat?.geometry?.coordinates;
    const props = feat?.properties || {};
    if (Array.isArray(coords) && coords.length >= 2) {
      const lon = Number(coords[0]);
      const lat = Number(coords[1]);
      if (!Number.isNaN(lat) && !Number.isNaN(lon)) {
        const displayParts = [props.name, props.street, props.district, props.city, props.country].filter(Boolean);
        resolved = {
          query: cleanQ,
          name: String(props.name || cleanQ),
          displayName: displayParts.join(", ") || cleanQ,
          category: [props.osm_key, props.osm_value].filter(Boolean).join("/") || "place",
          lat,
          lon,
          street: props.street || undefined,
          district: props.district || props.locality || undefined,
          city: props.city || props.state || undefined,
          country: props.country || undefined,
          source: "Photon OSM",
        };
      }
    }
  }

  setCached(geocodeCache, cacheKey, resolved);
  return resolved;
}

export async function fetchFreeOsrmRoute(origin: GeocodedPlace, destination: GeocodedPlace): Promise<RouteInfo | null> {
  const key = `${origin.lat.toFixed(4)},${origin.lon.toFixed(4)}->${destination.lat.toFixed(4)},${destination.lon.toFixed(4)}`;
  const cached = getCached(routeCache, key);
  if (cached !== undefined) return cached;

  const url = `https://router.project-osrm.org/route/v1/driving/${origin.lon},${origin.lat};${destination.lon},${destination.lat}?overview=false`;
  const data = await fetchJsonWithTimeout(url, 2000);
  let route: RouteInfo | null = null;
  if (data?.code === "Ok" && Array.isArray(data.routes) && data.routes[0]) {
    const r = data.routes[0];
    const distKm = Number((Number(r.distance || 0) / 1000).toFixed(1));
    const durMin = Math.max(1, Math.round(Number(r.duration || 0) / 60));
    if (distKm >= 0) {
      route = {
        fromName: origin.name,
        toName: destination.name,
        distanceKm: distKm,
        durationMin: durMin,
        source: "OSRM OpenStreetMap",
      };
    }
  }
  setCached(routeCache, key, route);
  return route;
}

function haversineKm(lat1: number, lon1: number, lat2: number, lon2: number): number {
  const toRad = (deg: number) => (deg * Math.PI) / 180;
  const R = 6371;
  const dLat = toRad(lat2 - lat1);
  const dLon = toRad(lon2 - lon1);
  const a =
    Math.sin(dLat / 2) * Math.sin(dLat / 2) +
    Math.cos(toRad(lat1)) * Math.cos(toRad(lat2)) * Math.sin(dLon / 2) * Math.sin(dLon / 2);
  return 2 * R * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
}

export async function fetchNearbyPhotonPlaces(place: GeocodedPlace, amenityQuery: string): Promise<NearbyPlace[]> {
  const key = `${place.lat.toFixed(3)},${place.lon.toFixed(3)}:${amenityQuery.toLowerCase()}`;
  const cached = getCached(nearbyCache, key);
  if (cached !== undefined) return cached;

  const url = `https://photon.komoot.io/api/?q=${encodeURIComponent(amenityQuery)}&lat=${place.lat}&lon=${place.lon}&limit=12`;
  const data = await fetchJsonWithTimeout(url, 2000);
  const features = Array.isArray(data?.features) ? data.features : [];
  const out: NearbyPlace[] = [];
  const seen = new Set<string>();

  for (const feat of features) {
    const p = feat?.properties || {};
    const coords = feat?.geometry?.coordinates;
    if (!Array.isArray(coords) || coords.length < 2) continue;
    const fLon = Number(coords[0]);
    const fLat = Number(coords[1]);
    if (Number.isNaN(fLat) || Number.isNaN(fLon)) continue;
    const dist = haversineKm(place.lat, place.lon, fLat, fLon);
    if (dist > 3.5) continue;

    const name = String(p.name || "").trim();
    if (!name || name.toLowerCase() === place.name.toLowerCase() || seen.has(name.toLowerCase())) continue;
    seen.add(name.toLowerCase());
    out.push({
      name,
      category: [p.osm_key, p.osm_value].filter(Boolean).join("/") || amenityQuery,
      street: p.street || undefined,
      district: p.district || p.city || undefined,
      distanceKm: Number(dist.toFixed(2)),
    });
  }

  out.sort((a, b) => (a.distanceKm ?? 99) - (b.distanceKm ?? 99));
  const topOut = out.slice(0, 4);
  setCached(nearbyCache, key, topOut);
  return topOut;
}

function decodeWmoWeatherCode(code: number): string {
  if (code === 0) return "Cerah (Clear sky)";
  if (code === 1 || code === 2) return "Cerah Berawan (Partly cloudy)";
  if (code === 3) return "Berawan (Overcast)";
  if (code === 45 || code === 48) return "Berkabut (Fog)";
  if (code >= 51 && code <= 57) return "Gerimis (Drizzle)";
  if (code >= 61 && code <= 67) return "Hujan (Rain)";
  if (code >= 71 && code <= 77) return "Salju (Snow)";
  if (code >= 80 && code <= 82) return "Hujan Lebat (Rain showers)";
  if (code >= 95) return "Badai Petir (Thunderstorm)";
  return "Bervariasi";
}

export async function fetchOpenMeteoWeather(place: GeocodedPlace): Promise<WeatherInfo | null> {
  const key = `${place.lat.toFixed(2)},${place.lon.toFixed(2)}`;
  const cached = getCached(weatherCache, key);
  if (cached !== undefined) return cached;

  const url = `https://api.open-meteo.com/v1/forecast?latitude=${place.lat}&longitude=${place.lon}&current=temperature_2m,relative_humidity_2m,weather_code,wind_speed_10m&timezone=auto`;
  const data = await fetchJsonWithTimeout(url, 1800);
  let info: WeatherInfo | null = null;
  if (data?.current && typeof data.current.temperature_2m === "number") {
    info = {
      locationName: place.city || place.name,
      temperatureC: Math.round(data.current.temperature_2m * 10) / 10,
      humidityPct: typeof data.current.relative_humidity_2m === "number" ? data.current.relative_humidity_2m : undefined,
      windKmh: typeof data.current.wind_speed_10m === "number" ? data.current.wind_speed_10m : undefined,
      condition: decodeWmoWeatherCode(Number(data.current.weather_code ?? -1)),
      timezone: typeof data.timezone === "string" ? data.timezone : undefined,
    };
  }
  setCached(weatherCache, key, info);
  return info;
}

// =========================================================================
// FREE SEARCH ENGINES (DuckDuckGo Instant, Wikipedia EN/ID, Wikivoyage, Wikidata, Bing News RSS)
// =========================================================================

async function searchDuckDuckGoInstant(query: string): Promise<SearchSnippet[]> {
  const url = `https://api.duckduckgo.com/?q=${encodeURIComponent(query)}&format=json&no_html=1&skip_disambig=1`;
  const data = await fetchJsonWithTimeout(url, 2000);
  if (!data) return [];
  const out: SearchSnippet[] = [];

  if (typeof data.AbstractText === "string" && data.AbstractText.trim().length > 20) {
    out.push({
      title: String(data.Heading || query),
      snippet: data.AbstractText.trim().slice(0, 420),
      source: "DuckDuckGo",
      url: data.AbstractURL ? String(data.AbstractURL) : undefined,
    });
  } else if (typeof data.Abstract === "string" && data.Abstract.trim().length > 20) {
    out.push({
      title: String(data.Heading || query),
      snippet: data.Abstract.trim().slice(0, 420),
      source: "DuckDuckGo",
      url: data.AbstractURL ? String(data.AbstractURL) : undefined,
    });
  }

  if (out.length === 0 && Array.isArray(data.RelatedTopics)) {
    for (const topic of data.RelatedTopics.slice(0, 2)) {
      if (topic?.Text && String(topic.Text).trim().length > 20) {
        out.push({
          title: String(data.Heading || query),
          snippet: String(topic.Text).trim().slice(0, 240),
          source: "DuckDuckGo",
          url: topic.FirstURL ? String(topic.FirstURL) : undefined,
        });
      }
    }
  }
  return out;
}

async function searchMediaWikiExtracts(
  baseUrl: string,
  sourceLabel: "Wikipedia EN" | "Wikipedia ID" | "Wikivoyage",
  query: string
): Promise<SearchSnippet[]> {
  const url = `${baseUrl}/w/api.php?action=query&generator=search&gsrsearch=${encodeURIComponent(query)}&gsrlimit=2&prop=extracts&exintro=1&explaintext=1&exchars=420&format=json`;
  const data = await fetchJsonWithTimeout(url, 2100);
  const pages = data?.query?.pages ? Object.values(data.query.pages) : [];
  const out: SearchSnippet[] = [];
  for (const p of pages as any[]) {
    const extract = stripHtmlAndEntities(String(p?.extract || ""));
    const title = String(p?.title || "").trim();
    if (!title || extract.length < 25) continue;
    out.push({
      title,
      snippet: extract.slice(0, 400),
      source: sourceLabel,
      url: `${baseUrl}/wiki/${encodeURIComponent(title.replace(/\s+/g, "_"))}`,
    });
  }
  return out;
}

async function searchWikidataEntities(query: string): Promise<SearchSnippet[]> {
  const url = `https://www.wikidata.org/w/api.php?action=wbsearchentities&search=${encodeURIComponent(query)}&language=en&format=json&limit=2`;
  const data = await fetchJsonWithTimeout(url, 1800);
  const list = Array.isArray(data?.search) ? data.search : [];
  const out: SearchSnippet[] = [];
  for (const item of list) {
    const label = String(item?.label || "").trim();
    const desc = String(item?.description || "").trim();
    if (label && desc) {
      out.push({
        title: label,
        snippet: desc,
        source: "Wikidata",
        url: item?.concepturi ? String(item.concepturi) : undefined,
      });
    }
  }
  return out;
}

async function searchBingNewsRss(query: string): Promise<SearchSnippet[]> {
  const url = `https://www.bing.com/news/search?q=${encodeURIComponent(query)}&format=rss&mkt=en-US`;
  const xml = await fetchTextWithTimeout(url, 2100);
  if (!xml) return [];
  const items = [...xml.matchAll(/<item>([\s\S]*?)<\/item>/g)];
  const out: SearchSnippet[] = [];
  for (const it of items.slice(0, 3)) {
    const title = stripHtmlAndEntities(it[1].match(/<title>([\s\S]*?)<\/title>/)?.[1] || "");
    const desc = stripHtmlAndEntities(it[1].match(/<description>([\s\S]*?)<\/description>/)?.[1] || "");
    const link = stripHtmlAndEntities(it[1].match(/<link>([\s\S]*?)<\/link>/)?.[1] || "");
    if (!title || desc.length < 15) continue;
    out.push({
      title,
      snippet: desc.slice(0, 260),
      source: "Bing News",
      url: link || undefined,
    });
  }
  return out;
}

export async function runFreeWebSearch(query: string, includeNews: boolean = false): Promise<SearchSnippet[]> {
  const cleanQ = (query || "").trim();
  if (!cleanQ) return [];
  const key = `${cleanQ.toLowerCase()}::${includeNews ? "news" : "std"}`;
  const cached = getCached(searchCache, key);
  if (cached !== undefined) return cached;

  const batches = await Promise.all([
    searchDuckDuckGoInstant(cleanQ),
    searchMediaWikiExtracts("https://en.wikipedia.org", "Wikipedia EN", cleanQ),
    searchMediaWikiExtracts("https://id.wikipedia.org", "Wikipedia ID", cleanQ),
    searchMediaWikiExtracts("https://en.wikivoyage.org", "Wikivoyage", cleanQ),
    searchWikidataEntities(cleanQ),
    includeNews ? searchBingNewsRss(cleanQ) : Promise.resolve([]),
  ]);

  const merged: SearchSnippet[] = [];
  const seenSnippet = new Set<string>();
  for (const list of batches) {
    for (const item of list) {
      const sig = `${item.title.toLowerCase()}::${item.snippet.slice(0, 60).toLowerCase()}`;
      if (!seenSnippet.has(sig)) {
        seenSnippet.add(sig);
        merged.push(item);
      }
    }
  }

  const finalResults = merged.slice(0, 5);
  setCached(searchCache, key, finalResults);
  return finalResults;
}

// =========================================================================
// MAIN ROLEPLAY CONTEXT GROUNDING ORCHESTRATOR
// =========================================================================

export async function gatherRoleplayGroundingContext(params: {
  latestUserMsg: string;
  priorHistory: ChatTurnInput[];
  settings: GroundingSettingsInput;
}): Promise<RoleplayGroundingResult> {
  const start = Date.now();
  const enableSearch = params.settings?.enableWebSearchGrounding !== false;
  const enableMaps = params.settings?.enableMapsGrounding !== false;

  if (!enableSearch && !enableMaps) {
    return { contextBlock: "", places: [], nearby: [], searchResults: [], durationMs: 0 };
  }

  const intent = extractRoleplayGroundingQueries(
    params.latestUserMsg,
    params.priorHistory,
    params.settings?.sceneContextLabel
  );

  if (
    (!enableMaps || intent.mapPlaces.length === 0) &&
    (!enableSearch || intent.searchQueries.length === 0)
  ) {
    return { contextBlock: "", places: [], nearby: [], searchResults: [], durationMs: Date.now() - start };
  }

  const executePipeline = async (): Promise<RoleplayGroundingResult> => {
    const places: GeocodedPlace[] = [];
    let route: RouteInfo | undefined;
    let nearby: NearbyPlace[] = [];
    let weather: WeatherInfo | undefined;
    const searchResults: SearchSnippet[] = [];

    const mapWork = async () => {
      if (!enableMaps || intent.mapPlaces.length === 0) return;

      const geocodedList = await Promise.all(intent.mapPlaces.map(q => geocodeFreeMapPlace(q)));
      for (const g of geocodedList) {
        if (g) places.push(g);
      }

      const secondaryTasks: Array<Promise<void>> = [];

      // Route between origin & destination via OSRM
      if (intent.routeOrigin && intent.routeDestination) {
        const originPlace = places.find(p => p.query.toLowerCase() === intent.routeOrigin!.toLowerCase());
        const destPlace = places.find(p => p.query.toLowerCase() === intent.routeDestination!.toLowerCase());
        if (originPlace && destPlace) {
          secondaryTasks.push(
            fetchFreeOsrmRoute(originPlace, destPlace).then(r => {
              if (r) route = r;
            })
          );
        }
      }

      const anchorPlace = places[places.length - 1] || places[0];
      if (anchorPlace) {
        // Nearby real POIs around anchor place
        if (intent.nearbyAmenity) {
          secondaryTasks.push(
            fetchNearbyPhotonPlaces(anchorPlace, intent.nearbyAmenity).then(list => {
              nearby = list;
            })
          );
        }
        // Real weather when user mentions weather/climate or arrives at a destination
        if (intent.wantsWeather || Boolean(route) || intent.mapPlaces.length > 0) {
          secondaryTasks.push(
            fetchOpenMeteoWeather(anchorPlace).then(w => {
              if (w) weather = w;
            })
          );
        }
      }

      if (secondaryTasks.length > 0) {
        await Promise.all(secondaryTasks);
      }
    };

    const searchWork = async () => {
      if (!enableSearch || intent.searchQueries.length === 0) return;
      const batches = await Promise.all(
        intent.searchQueries.map((q, idx) => runFreeWebSearch(q, intent.wantsNews && idx === 0))
      );
      const seen = new Set<string>();
      const maxRounds = Math.max(0, ...batches.map(b => b.length));
      for (let round = 0; round < maxRounds && searchResults.length < 4; round++) {
        for (const list of batches) {
          const item = list[round];
          if (!item) continue;
          const sig = `${item.title.toLowerCase()}::${item.snippet.slice(0, 60).toLowerCase()}`;
          if (!seen.has(sig)) {
            seen.add(sig);
            searchResults.push(item);
            if (searchResults.length >= 4) break;
          }
        }
      }
    };

    await Promise.all([mapWork(), searchWork()]);

    const lines: string[] = [];

    for (const p of places) {
      const addressSummary = [p.street, p.district, p.city, p.country].filter(Boolean).join(", ") || p.displayName;
      lines.push(
        `• [PETA NYATA • ${p.source}]: "${p.name}" (${p.category}) — Alamat/Area: ${addressSummary} | Koordinat: ${p.lat.toFixed(5)}, ${p.lon.toFixed(5)}`
      );
    }

    if (route) {
      const trafficEstMin = Math.max(route.durationMin, Math.round(route.durationMin * 1.35));
      lines.push(
        `• [RUTE & JARAK • ${route.source}]: Dari "${route.fromName}" ke "${route.toName}" berjarak ~${route.distanceKm} km (estimasi berkendara lancar ${route.durationMin} menit, kondisi lalu lintas padat ~${trafficEstMin} menit).`
      );
    }

    if (nearby.length > 0) {
      const nearbyText = nearby
        .map(n => `${n.name} (${n.category}${n.distanceKm !== undefined ? `, ~${n.distanceKm} km` : ""}${n.street ? `, ${n.street}` : ""})`)
        .join("; ");
      lines.push(`• [LOKASI SEKITAR NYATA • Photon OSM]: ${nearbyText}`);
    }

    if (weather) {
      lines.push(
        `• [CUACA LOKAL SAAT INI • Open-Meteo]: ${weather.locationName} — ${weather.condition}, suhu ${weather.temperatureC}°C${weather.humidityPct !== undefined ? `, kelembapan ${weather.humidityPct}%` : ""}${weather.windKmh !== undefined ? `, angin ${weather.windKmh} km/jam` : ""}${weather.timezone ? ` (${weather.timezone})` : ""}.`
      );
    }

    for (const sr of searchResults.slice(0, 4)) {
      lines.push(`• [INFO WEB • ${sr.source}] ${sr.title}: ${sr.snippet}`);
    }

    const contextBlock = lines.length > 0
      ? `[REAL-WORLD CONTEXT GROUNDING (FREE MAPS & FREE WEB SEARCH — NON-GOOGLE)]:\nGunakan data lokasi nyata, jarak rute, cuaca, dan fakta web di bawah ini untuk menjaga realisme geografis, durasi perjalanan, dan akurasi dunia nyata dalam roleplay Anda (selipkan secara alami ke narasi/dialog tanpa menampilkan URL mentah atau mematahkan imersi):\n${lines.join("\n")}`
      : "";

    return {
      contextBlock,
      places,
      route,
      nearby,
      weather,
      searchResults: searchResults.slice(0, 4),
      durationMs: Date.now() - start,
    };
  };

  try {
    return await Promise.race([
      executePipeline(),
      new Promise<RoleplayGroundingResult>((resolve) =>
        setTimeout(() => {
          resolve({
            contextBlock: "",
            places: [],
            nearby: [],
            searchResults: [],
            durationMs: Date.now() - start,
          });
        }, 2800)
      ),
    ]);
  } catch {
    return {
      contextBlock: "",
      places: [],
      nearby: [],
      searchResults: [],
      durationMs: Date.now() - start,
    };
  }
}
