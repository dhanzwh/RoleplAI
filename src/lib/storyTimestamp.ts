/**
 * Story Timestamp Extraction Engine for Roleplay & Narrative Summarization.
 *
 * Extracts in-story date and time directly from character/narrator responses
 * (e.g. "Sunday 12 August 2023 08:30 AM, Central Park, USA", "12/08/2023 08:30", etc.)
 * rather than relying on real-world local clock time.
 *
 * Formats summarized lorebook entries as:
 * - [Event DD/MM/YYYY HH:mm:ss]: <summary>
 */

export interface StoryTimestampResult {
  raw: string;
  day: string; // 2-digits, e.g. "12"
  month: string; // 2-digits, e.g. "08"
  year: string; // 4-digits, e.g. "2023"
  hours: string; // 2-digits, e.g. "08" (24-hour format)
  minutes: string; // 2-digits, e.g. "30"
  seconds: string; // 2-digits, e.g. "00"
  formatted: string; // e.g. "12/08/2023 08:30:00"
  source: "response_explicit" | "context_message" | "lorebook_continuity" | "fallback";
}

const MONTH_NAME_MAP: Record<string, number> = {
  // Indonesian
  januari: 1, jan: 1,
  februari: 2, feb: 2,
  maret: 3, mar: 3,
  april: 4, apr: 4,
  mei: 5,
  juni: 6, jun: 6,
  juli: 7, jul: 7,
  agustus: 8, agt: 8, aug: 8,
  september: 9, sep: 9, sept: 9,
  oktober: 10, okt: 10, oct: 10,
  november: 11, nov: 11,
  desember: 12, des: 12, dec: 12,
  // English
  january: 1,
  february: 2,
  march: 3,
  may: 5,
  june: 6,
  july: 7,
  august: 8,
  october: 10,
  december: 12,
};

const MONTH_NAMES_REGEX = "januari|februari|maret|april|mei|juni|juli|agustus|september|oktober|november|desember|january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|may|jun|jul|aug|agt|sep|sept|okt|oct|nov|des|dec";

// Compile named-month patterns once for repeated timestamp extraction.
const STORY_DATE_DMY_REGEX = new RegExp(
    `(?:(?:Sunday|Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Minggu|Senin|Selasa|Rabu|Kamis|Jum'?at|Sabtu)[,\\s]+)?` +
    `\\b(\\d{1,2})(?:st|nd|rd|th)?(?:\\s+of)?\\s+(${MONTH_NAMES_REGEX})[,\\s]+(\\d{2,4})` +
    `(?:[\\s,;\\|\\-]+(?:at|pukul|jam)?\\s*(\\d{1,2}):(\\d{2})(?::(\\d{2}))?\\s*(am|pm|wib|wita|wit)?)?`,
    "i"
  );
  
const STORY_DATE_MDY_REGEX = new RegExp(
    `(?:(?:Sunday|Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Minggu|Senin|Selasa|Rabu|Kamis|Jum'?at|Sabtu)[,\\s]+)?` +
    `\\b(${MONTH_NAMES_REGEX})\\s+(\\d{1,2})(?:st|nd|rd|th)?[,\\s]+(\\d{2,4})` +
    `(?:[\\s,;\\|\\-]+(?:at|pukul|jam)?\\s*(\\d{1,2}):(\\d{2})(?::(\\d{2}))?\\s*(am|pm|wib|wita|wit)?)?`,
    "i"
  );
  

function pad2(n: number | string): string {
  return String(n).padStart(2, "0");
}

function pad4(n: number | string): string {
  const num = typeof n === "number" ? n : parseInt(n, 10);
  if (isNaN(num)) return "2026";
  if (num < 100) return String(2000 + num);
  return String(num);
}

function parseHourWithAmPm(rawHour: number, rawMinute: number, rawSecond: number, ampm?: string): { h: number; m: number; s: number } {
  let h = rawHour;
  const m = Math.min(59, Math.max(0, rawMinute));
  const s = Math.min(59, Math.max(0, rawSecond));

  if (ampm) {
    const ap = ampm.toLowerCase();
    if (ap === "pm" && h < 12) {
      h += 12;
    } else if (ap === "am" && h === 12) {
      h = 0;
    }
  }
  h = Math.min(23, Math.max(0, h));
  return { h, m, s };
}

/**
 * Extracts explicit story timestamp from a block of text.
 */
export function extractStoryTimestampFromText(text: string): StoryTimestampResult | null {
  if (!text || typeof text !== "string") return null;

  // Search in the first 1200 characters where scene headers, dates, and settings are located
  const sample = text.slice(0, 1500);

  // Pattern A: Day Month Year (e.g. "Sunday 12 August 2023 08:30 AM", "12th August 2023, 08:30:00", "12 Agustus 2023")
  const matchDMY = sample.match(STORY_DATE_DMY_REGEX);
  if (matchDMY) {
    const day = parseInt(matchDMY[1], 10);
    const monthStr = matchDMY[2].toLowerCase();
    const month = MONTH_NAME_MAP[monthStr];
    const year = parseInt(matchDMY[3], 10);
    if (day >= 1 && day <= 31 && month) {
      let rawH = matchDMY[4] ? parseInt(matchDMY[4], 10) : 12;
      let rawM = matchDMY[5] ? parseInt(matchDMY[5], 10) : 0;
      let rawS = matchDMY[6] ? parseInt(matchDMY[6], 10) : 0;
      let ampm = matchDMY[7];

      // If time was not attached directly, look for a nearby time specification on the same line
      if (!matchDMY[4]) {
        const line = sample.slice(matchDMY.index || 0, (matchDMY.index || 0) + 120);
        const timeSub = line.match(/\b(\d{1,2}):(\d{2})(?::(\d{2}))?\s*(am|pm|wib|wita|wit)?\b/i);
        if (timeSub) {
          rawH = parseInt(timeSub[1], 10);
          rawM = parseInt(timeSub[2], 10);
          rawS = timeSub[3] ? parseInt(timeSub[3], 10) : 0;
          ampm = timeSub[4];
        }
      }

      const { h, m, s } = parseHourWithAmPm(rawH, rawM, rawS, ampm);
      const dStr = pad2(day);
      const mStr = pad2(month);
      const yStr = pad4(year);
      const hStr = pad2(h);
      const minStr = pad2(m);
      const sStr = pad2(s);

      return {
        raw: matchDMY[0],
        day: dStr,
        month: mStr,
        year: yStr,
        hours: hStr,
        minutes: minStr,
        seconds: sStr,
        formatted: `${dStr}/${mStr}/${yStr} ${hStr}:${minStr}:${sStr}`,
        source: "response_explicit",
      };
    }
  }

  // Pattern B: Month Day Year (e.g. "Sunday, August 12, 2023 08:30 AM", "August 12th, 2023 at 8:30 PM")
  const matchMDY = sample.match(STORY_DATE_MDY_REGEX);
  if (matchMDY) {
    const monthStr = matchMDY[1].toLowerCase();
    const month = MONTH_NAME_MAP[monthStr];
    const day = parseInt(matchMDY[2], 10);
    const year = parseInt(matchMDY[3], 10);
    if (day >= 1 && day <= 31 && month) {
      let rawH = matchMDY[4] ? parseInt(matchMDY[4], 10) : 12;
      let rawM = matchMDY[5] ? parseInt(matchMDY[5], 10) : 0;
      let rawS = matchMDY[6] ? parseInt(matchMDY[6], 10) : 0;
      let ampm = matchMDY[7];

      if (!matchMDY[4]) {
        const line = sample.slice(matchMDY.index || 0, (matchMDY.index || 0) + 120);
        const timeSub = line.match(/\b(\d{1,2}):(\d{2})(?::(\d{2}))?\s*(am|pm|wib|wita|wit)?\b/i);
        if (timeSub) {
          rawH = parseInt(timeSub[1], 10);
          rawM = parseInt(timeSub[2], 10);
          rawS = timeSub[3] ? parseInt(timeSub[3], 10) : 0;
          ampm = timeSub[4];
        }
      }

      const { h, m, s } = parseHourWithAmPm(rawH, rawM, rawS, ampm);
      const dStr = pad2(day);
      const mStr = pad2(month);
      const yStr = pad4(year);
      const hStr = pad2(h);
      const minStr = pad2(m);
      const sStr = pad2(s);

      return {
        raw: matchMDY[0],
        day: dStr,
        month: mStr,
        year: yStr,
        hours: hStr,
        minutes: minStr,
        seconds: sStr,
        formatted: `${dStr}/${mStr}/${yStr} ${hStr}:${minStr}:${sStr}`,
        source: "response_explicit",
      };
    }
  }

  // Pattern C: Numeric DD/MM/YYYY or DD-MM-YYYY with optional time (e.g. "12/08/2023 08:30:00", "[12/08/2023 08:30]")
  const regexNumericDMY = /\b(\d{1,2})[\/\-\.](\d{1,2})[\/\-\.](\d{2,4})(?:[\s,;\|]+(?:at|pukul|jam)?\s*(\d{1,2}):(\d{2})(?::(\d{2}))?\s*(am|pm|wib|wita|wit)?)?/i;
  const matchNumericDMY = sample.match(regexNumericDMY);
  if (matchNumericDMY) {
    const day = parseInt(matchNumericDMY[1], 10);
    const month = parseInt(matchNumericDMY[2], 10);
    const year = parseInt(matchNumericDMY[3], 10);
    if (day >= 1 && day <= 31 && month >= 1 && month <= 12) {
      const rawH = matchNumericDMY[4] ? parseInt(matchNumericDMY[4], 10) : 12;
      const rawM = matchNumericDMY[5] ? parseInt(matchNumericDMY[5], 10) : 0;
      const rawS = matchNumericDMY[6] ? parseInt(matchNumericDMY[6], 10) : 0;
      const ampm = matchNumericDMY[7];

      const { h, m, s } = parseHourWithAmPm(rawH, rawM, rawS, ampm);
      const dStr = pad2(day);
      const mStr = pad2(month);
      const yStr = pad4(year);
      const hStr = pad2(h);
      const minStr = pad2(m);
      const sStr = pad2(s);

      return {
        raw: matchNumericDMY[0],
        day: dStr,
        month: mStr,
        year: yStr,
        hours: hStr,
        minutes: minStr,
        seconds: sStr,
        formatted: `${dStr}/${mStr}/${yStr} ${hStr}:${minStr}:${sStr}`,
        source: "response_explicit",
      };
    }
  }

  // Pattern D: ISO format YYYY-MM-DD (e.g. "2023-08-12 08:30:00")
  const regexISO = /\b(\d{4})[\/\-\.](\d{1,2})[\/\-\.](\d{1,2})(?:[\s,;\|T]+(?:at|pukul|jam)?\s*(\d{1,2}):(\d{2})(?::(\d{2}))?\s*(am|pm|wib|wita|wit)?)?/i;
  const matchISO = sample.match(regexISO);
  if (matchISO) {
    const year = parseInt(matchISO[1], 10);
    const month = parseInt(matchISO[2], 10);
    const day = parseInt(matchISO[3], 10);
    if (day >= 1 && day <= 31 && month >= 1 && month <= 12) {
      const rawH = matchISO[4] ? parseInt(matchISO[4], 10) : 12;
      const rawM = matchISO[5] ? parseInt(matchISO[5], 10) : 0;
      const rawS = matchISO[6] ? parseInt(matchISO[6], 10) : 0;
      const ampm = matchISO[7];

      const { h, m, s } = parseHourWithAmPm(rawH, rawM, rawS, ampm);
      const dStr = pad2(day);
      const mStr = pad2(month);
      const yStr = pad4(year);
      const hStr = pad2(h);
      const minStr = pad2(m);
      const sStr = pad2(s);

      return {
        raw: matchISO[0],
        day: dStr,
        month: mStr,
        year: yStr,
        hours: hStr,
        minutes: minStr,
        seconds: sStr,
        formatted: `${dStr}/${mStr}/${yStr} ${hStr}:${minStr}:${sStr}`,
        source: "response_explicit",
      };
    }
  }

  return null;
}

/**
 * Extracts the latest story timestamp from Lorebook event entries
 * e.g. "- [Event 12/08/2023 08:30:00]: ..."
 */
export function extractLatestLorebookTimestamp(lorebook: string): StoryTimestampResult | null {
  if (!lorebook) return null;

  // Keep only the latest event match instead of allocating an array of every tag.
  const eventRegex = /\[Event\s+([^\]]+)\]/gi;
  let lastTag: string | null = null;
  let eventMatch: RegExpExecArray | null;
  while ((eventMatch = eventRegex.exec(lorebook)) !== null) {
    lastTag = eventMatch[1];
  }
  if (!lastTag) return null;

  const parsed = extractStoryTimestampFromText(lastTag);
  if (parsed) {
    // Increment minute by 2 for chronological narrative continuation
    let min = parseInt(parsed.minutes, 10) + 2;
    let hour = parseInt(parsed.hours, 10);
    if (min >= 60) {
      min -= 60;
      hour = (hour + 1) % 24;
    }
    const hStr = pad2(hour);
    const mStr = pad2(min);
    return {
      ...parsed,
      hours: hStr,
      minutes: mStr,
      formatted: `${parsed.day}/${parsed.month}/${parsed.year} ${hStr}:${mStr}:${parsed.seconds}`,
      source: "lorebook_continuity",
    };
  }

  return null;
}

/**
 * Primary Resolver:
 * Resolves the in-story timestamp for a summarized response:
 * 1. Checks current response text.
 * 2. If not found, checks preceding conversation messages in reverse.
 * 3. If not found, checks previous lorebook event entries to maintain story timeline.
 * 4. Fallbacks to real-time clock only if no in-story date is present anywhere.
 */
export function resolveStoryTimestamp(
  responseText: string,
  options?: {
    precedingMessages?: Array<{ role: string; text: string }>;
    existingLorebook?: string;
  }
): StoryTimestampResult {
  // 1. Check current response text first
  const fromResponse = extractStoryTimestampFromText(responseText);
  if (fromResponse) {
    return fromResponse;
  }

  // 2. Check preceding messages in reverse order (e.g. opening message that set the scene)
  if (options?.precedingMessages && options.precedingMessages.length > 0) {
    for (let i = options.precedingMessages.length - 1; i >= 0; i--) {
      const msg = options.precedingMessages[i];
      if (msg && msg.text) {
        const fromContext = extractStoryTimestampFromText(msg.text);
        if (fromContext) {
          return {
            ...fromContext,
            source: "context_message",
          };
        }
      }
    }
  }

  // 3. Check existing Lorebook for last event timestamp
  if (options?.existingLorebook) {
    const fromLorebook = extractLatestLorebookTimestamp(options.existingLorebook);
    if (fromLorebook) {
      return fromLorebook;
    }
  }

  // 4. Fallback: format current date as DD/MM/YYYY HH:mm:ss
  const now = new Date();
  const dStr = pad2(now.getDate());
  const mStr = pad2(now.getMonth() + 1);
  const yStr = pad4(now.getFullYear());
  const hStr = pad2(now.getHours());
  const minStr = pad2(now.getMinutes());
  const sStr = pad2(now.getSeconds());

  return {
    raw: "fallback_clock",
    day: dStr,
    month: mStr,
    year: yStr,
    hours: hStr,
    minutes: minStr,
    seconds: sStr,
    formatted: `${dStr}/${mStr}/${yStr} ${hStr}:${minStr}:${sStr}`,
    source: "fallback",
  };
}
