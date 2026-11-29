// Weekly session slots: parsing what people type, turning slots into concrete
// times, and finding clashes between campaigns. No dependencies: Node has no
// Temporal yet, so zone math is done with Intl.
//
// A slot is { weekday 0-6 (Sunday = 0), start_min 0-1439, duration_min
// 30-1440, tz }, kept in the zone it was entered in. Start and end are wall
// clock times in that zone: "Fri 8 PM to midnight" ends at midnight even on a
// night the clocks change. A wall time the clocks skip (2:30 AM on the spring
// change) means the moment they change (3:00 AM), so slots keep their order
// and slots that touch on the clock still touch; a slot that lies wholly in
// the skipped hour doesn't happen that night. A wall time that happens twice
// (1:30 AM on the autumn change) means the first one.
//
// Times handed in and out are UTC milliseconds.

const MINUTE = 60_000;
const DAY = 86_400_000;
const WEEK = 7 * DAY;

export const MIN_DURATION = 30;
export const MAX_DURATION = 1440;
export const CONFLICT_WEEKS = 53; // a year and a week: every daylight-saving mismatch week

export const WEEKDAY_NAMES = ['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday'];
const WEEKDAY_SHORT = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'];

// The Add slot form's dropdown, after the instance zone.
export const COMMON_ZONES = [
  { label: 'US Eastern', tz: 'America/New_York' },
  { label: 'US Central', tz: 'America/Chicago' },
  { label: 'US Mountain', tz: 'America/Denver' },
  { label: 'Arizona', tz: 'America/Phoenix' },
  { label: 'US Pacific', tz: 'America/Los_Angeles' },
  { label: 'Alaska', tz: 'America/Anchorage' },
  { label: 'Hawaii', tz: 'Pacific/Honolulu' },
  { label: 'UTC', tz: 'UTC' },
];

// ---------------------------------------------------------------------------
// Time zones

// Only Area/Location names are accepted (plus UTC). Shortcuts like EST never
// switch to daylight time, CST6CDT and US/Central are legacy aliases, and the
// signs of Etc/GMT+6 are inverted, so all of those are refused.
const AREAS = new Set([
  'Africa', 'America', 'Antarctica', 'Arctic', 'Asia', 'Atlantic', 'Australia', 'Europe', 'Indian', 'Pacific',
]);

let knownZones = null; // lower-case name -> name as Intl lists it

// Intl lists some zones only under their old names (Asia/Calcutta, Europe/Kiev),
// so the current spelling of a typed name is worked out word by word.
const LOWER_WORDS = new Set(['au', 'de', 'es', 'la', 'of', 'and']);

function properCase(name) {
  return name
    .split('/')
    .map((part) =>
      part
        .split('_')
        .map((w) =>
          w
            .split('-')
            .map((x, i) => (i > 0 && LOWER_WORDS.has(x.toLowerCase()) ? x.toLowerCase() : x.charAt(0).toUpperCase() + x.slice(1).toLowerCase()))
            .join('-'),
        )
        .join('_'),
    )
    .join('/');
}

/** The zone's canonical id, so aliases (Asia/Kolkata, Asia/Calcutta) compare equal. */
function canonicalZone(tz) {
  try {
    return new Intl.DateTimeFormat('en-US', { timeZone: tz }).resolvedOptions().timeZone;
  } catch {
    return tz;
  }
}

export function sameZone(a, b) {
  return a === b || canonicalZone(a) === canonicalZone(b);
}

/**
 * The Add slot dropdown: the instance zone first, then COMMON_ZONES without
 * it (Discord refuses two options with the same value). [{ label, tz }]
 */
export function zoneChoices(instanceZone) {
  const common = COMMON_ZONES.find((z) => sameZone(z.tz, instanceZone));
  return [
    { label: `${common ? `${common.label} (${instanceZone})` : instanceZone}, the instance zone`, tz: instanceZone },
    ...COMMON_ZONES.filter((z) => !sameZone(z.tz, instanceZone)).map((z) => ({
      label: z.tz === 'UTC' ? 'UTC' : `${z.label} (${z.tz})`,
      tz: z.tz,
    })),
  ];
}

/**
 * Checks a typed zone name and returns it spelled properly
 * ("america/chicago" -> "America/Chicago"). Throws an Error whose message can
 * be shown to the person who typed it.
 */
export function normalizeZone(input) {
  const raw = String(input ?? '').trim();
  if (!raw) throw new Error('Pick a time zone.');
  if (raw.toLowerCase() === 'utc') return 'UTC';
  const area = raw.split('/')[0];
  const areaOk = raw.includes('/') && [...AREAS].some((a) => a.toLowerCase() === area.toLowerCase());
  if (!areaOk) {
    throw new Error(
      `"${raw}" isn't a time zone name Cuckoo accepts. Use a name like America/Chicago or Europe/Berlin ` +
        '(abbreviations such as CST change meaning with daylight saving time).',
    );
  }
  try {
    new Intl.DateTimeFormat('en-US', { timeZone: raw });
  } catch {
    throw new Error(`"${raw}" isn't a known time zone. Use a name like America/Chicago or Europe/Berlin.`);
  }
  knownZones ??= new Map(Intl.supportedValuesOf('timeZone').map((z) => [z.toLowerCase(), z]));
  return knownZones.get(raw.toLowerCase()) ?? properCase(raw);
}

export function isValidZone(tz) {
  try {
    return normalizeZone(tz) === tz;
  } catch {
    return false;
  }
}

const partsFormatters = new Map();

function partsFormatter(tz) {
  let f = partsFormatters.get(tz);
  if (!f) {
    f = new Intl.DateTimeFormat('en-US', {
      timeZone: tz,
      hourCycle: 'h23',
      year: 'numeric',
      month: 'numeric',
      day: 'numeric',
      hour: 'numeric',
      minute: 'numeric',
      second: 'numeric',
    });
    partsFormatters.set(tz, f);
  }
  return f;
}

/** Wall clock in `tz` at instant `ms`: { year, month 1-12, day, hour, minute, second }. */
function wallParts(tz, ms) {
  const out = {};
  for (const p of partsFormatter(tz).formatToParts(ms)) {
    if (p.type !== 'literal') out[p.type] = Number(p.value);
  }
  if (out.hour === 24) out.hour = 0; // some engines print midnight as 24 even in h23
  return out;
}

/** Offset of `tz` from UTC at instant `ms`, straight from Intl (slow: one formatToParts). */
function rawOffset(tz, ms) {
  const p = wallParts(tz, ms);
  const asUtc = Date.UTC(p.year, p.month - 1, p.day, p.hour, p.minute, p.second);
  return asUtc - Math.floor(ms / 1000) * 1000;
}

// Each zone's offset changes over a UTC year, worked out once: sampled every
// 6 hours (zones change at most a few times a year, never twice in 6 hours),
// then each change found to the second. Turns ~8 Intl calls per occurrence
// into array lookups, which matters for the 53-week conflict check.
const SAMPLE_MS = 6 * 3_600_000;
const zoneYears = new Map(); // "tz|year" -> { base, changes: [{ at, offset }] }

function zoneYear(tz, year) {
  const key = `${tz}|${year}`;
  let table = zoneYears.get(key);
  if (table) return table;
  const from = Date.UTC(year, 0, 1) - DAY;
  const to = Date.UTC(year + 1, 0, 1) + DAY;
  const base = rawOffset(tz, from);
  const changes = [];
  let prev = base;
  for (let t = from + SAMPLE_MS; t <= to; t += SAMPLE_MS) {
    const o = rawOffset(tz, t);
    if (o === prev) continue;
    let lo = t - SAMPLE_MS; // still `prev` here
    let hi = t; // already `o`
    while (hi - lo > 1000) {
      const mid = lo + Math.floor((hi - lo) / 2000) * 1000;
      if (rawOffset(tz, mid) === prev) lo = mid;
      else hi = mid;
    }
    changes.push({ at: hi, offset: o });
    prev = o;
  }
  table = { base, changes };
  zoneYears.set(key, table);
  return table;
}

/** Offset of `tz` from UTC at instant `ms`, in milliseconds (Chicago in winter: -6 h). */
function zoneOffset(tz, ms) {
  const { base, changes } = zoneYear(tz, new Date(ms).getUTCFullYear());
  let offset = base;
  for (const c of changes) {
    if (c.at > ms) break;
    offset = c.offset;
  }
  return offset;
}

/** The first offset change in `tz` after instant `ms` (within a day or so). */
function nextChange(tz, ms) {
  for (const year of [new Date(ms).getUTCFullYear(), new Date(ms).getUTCFullYear() + 1]) {
    const c = zoneYear(tz, year).changes.find((x) => x.at > ms);
    if (c) return c.at;
  }
  return null;
}

/**
 * The instant at which the wall clock in `tz` shows `minutes` past midnight on
 * the given calendar date (minutes may run past 1440 into later days).
 * A skipped time means the moment the clocks change; a repeated time takes the first.
 */
export function wallToUtc(tz, year, month, day, minutes) {
  const local = Date.UTC(year, month - 1, day, 0, minutes); // the wall time, read as if it were UTC
  const before = zoneOffset(tz, local - DAY);
  const after = zoneOffset(tz, local + DAY);
  const candidates = [...new Set([local - before, local - after])]
    .filter((t) => t + zoneOffset(tz, t) === local)
    .sort((a, b) => a - b);
  if (candidates.length) return candidates[0];
  // In a gap: the clocks jump forward somewhere between reading the wall time
  // with the new offset and reading it with the old one.
  return nextChange(tz, Math.min(local - before, local - after)) ?? local - before;
}

/** Calendar date in `tz` at instant `ms`, as { year, month, day }. */
function wallDate(tz, ms) {
  const d = new Date(ms + zoneOffset(tz, ms));
  return { year: d.getUTCFullYear(), month: d.getUTCMonth() + 1, day: d.getUTCDate() };
}

// ---------------------------------------------------------------------------
// Occurrences

/**
 * Every occurrence of one slot that overlaps [from, to), including one that
 * started before `from` and is still running. Sorted by start.
 */
export function slotOccurrences(slot, from, to) {
  const out = [];
  // Walk calendar dates in the slot's zone from two days before `from`
  // (a 24-hour slot that began the day before is still running) to `to`.
  const first = wallDate(slot.tz, from - 2 * DAY);
  const last = wallDate(slot.tz, to + DAY);
  const firstDay = Date.UTC(first.year, first.month - 1, first.day);
  const lastDay = Date.UTC(last.year, last.month - 1, last.day);
  for (let d = firstDay; d <= lastDay; d += DAY) {
    const date = new Date(d);
    if (date.getUTCDay() !== slot.weekday) continue;
    const y = date.getUTCFullYear();
    const m = date.getUTCMonth() + 1;
    const day = date.getUTCDate();
    const start = wallToUtc(slot.tz, y, m, day, slot.start_min);
    const end = wallToUtc(slot.tz, y, m, day, slot.start_min + slot.duration_min);
    // end <= start only when the whole slot lies in the hour the clocks skip.
    if (end > start && end > from && start < to) out.push({ start, end });
  }
  return out;
}

/**
 * Occurrences of many campaigns' slots overlapping [from, to), sorted by start.
 * `campaigns` is [{ id, guildId, slots: [{ id, weekday, start_min, duration_min, tz }] }];
 * each result is { campaignId, guildId, slotId, start, end }.
 */
export function occurrences(campaigns, from, to) {
  const out = [];
  for (const c of campaigns) {
    for (const s of c.slots ?? []) {
      for (const o of slotOccurrences(s, from, to)) {
        out.push({ campaignId: c.id, guildId: c.guildId, slotId: s.id, ...o });
      }
    }
  }
  return out.sort((a, b) => a.start - b.start || a.end - b.end);
}

/**
 * The occurrence of `slots` whose join window is open at `now`: from `leadMs`
 * before its start until its end. The earliest-starting one if several are.
 */
export function activeOccurrence(slots, now, leadMs = 0) {
  let best = null;
  for (const s of slots) {
    for (const o of slotOccurrences(s, now - leadMs, now + leadMs + MINUTE)) {
      if (o.start - leadMs <= now && now < o.end && (!best || o.start < best.start)) {
        best = { slotId: s.id, ...o };
      }
    }
  }
  return best;
}

/** The running or next occurrence of `slots` at `now` (end after now), or null with no slots. */
export function nextOccurrence(slots, now) {
  let best = null;
  for (const s of slots) {
    // Two weeks: a week's occurrence can be skipped by a clock change.
    const o = slotOccurrences(s, now, now + 2 * WEEK + DAY)[0];
    if (o && (!best || o.start < best.start)) best = { slotId: s.id, ...o };
  }
  return best;
}

// ---------------------------------------------------------------------------
// Conflicts

/**
 * Checks proposed new slots for a campaign against every booked slot.
 *
 *   campaign:  { id, guildId, name }       the campaign getting the new slots
 *   newSlots:  [{ weekday, start_min, duration_min, tz }]
 *   campaigns: [{ id, guildId, name, guildName?, slots }]  every campaign on every
 *              server the bot is in, this one included (its existing slots count)
 *   maxSessions, now
 *
 * Rules: slots may touch but never overlap within one campaign or one server
 * (Discord allows one voice connection per server). Across servers, at most
 * `maxSessions` campaigns' slots may run at any moment.
 *
 * Returns null, or the first clash by date: { kind: 'own' | 'server' | 'limit',
 * campaign, slot, start, newSlot } where `campaign`/`slot` is the booking it
 * clashes with and `start` is when the clash begins.
 */
export function findConflict({ campaign, newSlots, campaigns, maxSessions = 1, now }) {
  const from = now;
  const to = now + CONFLICT_WEEKS * WEEK;
  const booked = []; // { campaign, slot, start, end }
  for (const c of campaigns) {
    for (const s of c.slots ?? []) {
      for (const o of slotOccurrences(s, from, to)) booked.push({ campaign: c, slot: s, ...o });
    }
  }
  // The new slots also have to clear each other: one form can add several
  // days, and two 24-hour slots on consecutive days touch, so this only
  // matters if a caller passes slots built another way.
  const proposed = [];
  newSlots.forEach((s, i) => {
    for (const o of slotOccurrences(s, from, to)) proposed.push({ newSlot: s, index: i, ...o });
  });
  proposed.sort((a, b) => a.start - b.start);

  const overlaps = (a, b) => a.start < b.end && b.start < a.end;
  const clashes = [];

  for (const p of proposed) {
    for (const q of proposed) {
      if (q.index !== p.index && q.start >= p.start && overlaps(p, q)) {
        clashes.push({ kind: 'own', campaign, slot: q.newSlot, start: q.start, newSlot: p.newSlot });
      }
    }
    const others = [];
    for (const b of booked) {
      if (!overlaps(p, b)) continue;
      if (b.campaign.id === campaign.id) {
        clashes.push({ kind: 'own', campaign: b.campaign, slot: b.slot, start: Math.max(p.start, b.start), newSlot: p.newSlot });
      } else if (b.campaign.guildId === campaign.guildId) {
        clashes.push({ kind: 'server', campaign: b.campaign, slot: b.slot, start: Math.max(p.start, b.start), newSlot: p.newSlot });
      } else {
        others.push(b);
      }
    }
    // Other servers: find the first moment within p when p plus the bookings
    // running then would exceed the limit. Proposed slots never overlap each
    // other (checked above), so only `others` add up.
    const peak = firstPeak(p, others, maxSessions - 1);
    if (peak) clashes.push({ kind: 'limit', campaign: peak.campaign, slot: peak.slot, start: peak.at, newSlot: p.newSlot });
  }
  clashes.sort((a, b) => a.start - b.start);
  return clashes[0] ?? null;
}

/**
 * First moment within `p` when more than `allowed` of `others` run at once.
 * Returns { at, campaign, slot } naming the booking that tipped it over, or null.
 */
function firstPeak(p, others, allowed) {
  if (others.length <= allowed) return null;
  const events = [];
  for (const o of others) {
    events.push({ t: Math.max(o.start, p.start), d: +1, o });
    events.push({ t: Math.min(o.end, p.end), d: -1, o });
  }
  // Ends before starts at the same moment, so touching bookings don't add up.
  events.sort((a, b) => a.t - b.t || a.d - b.d);
  let running = 0;
  for (const e of events) {
    running += e.d;
    if (e.d > 0 && running > allowed) return { at: e.t, campaign: e.o.campaign, slot: e.o.slot };
  }
  return null;
}

// ---------------------------------------------------------------------------
// What people type in the Add slot form

function oneDay(raw) {
  const w = raw.replace(/\.$/, '').replace(/(?<=..)s$/, ''); // "fri." / "fridays"
  const matches = WEEKDAY_NAMES.map((n, i) => [n.toLowerCase(), i]).filter(([n]) => n.startsWith(w));
  // Only as many letters as it takes to be unambiguous: "m", "w", "f", "tu", "th", "sa", "su".
  if (!w || matches.length !== 1) throw new Error(`"${raw}" isn't a day of the week.`);
  return matches[0][1];
}

/**
 * "fri", "mon thu", "Monday, Thursday", "tues & thurs", "mon-thu", "weekdays",
 * "weekends", "daily" -> sorted weekday numbers.
 */
export function parseDays(input) {
  const words = String(input ?? '')
    .toLowerCase()
    .replace(/\s*(?:-|–|—|\bto\b|\bthrough\b|\bthru\b)\s*/g, '-') // "mon - thu", "mon to thu"
    .split(/[\s,;/&+]+|\band\b/)
    .filter(Boolean);
  if (!words.length) throw new Error('Enter at least one day, like "fri" or "mon thu".');
  const days = new Set();
  for (const raw of words) {
    const w = raw.replace(/\.$/, '');
    if (['weekdays', 'weekday'].includes(w)) [1, 2, 3, 4, 5].forEach((d) => days.add(d));
    else if (['weekends', 'weekend'].includes(w)) [0, 6].forEach((d) => days.add(d));
    else if (['daily', 'everyday', 'all'].includes(w)) [0, 1, 2, 3, 4, 5, 6].forEach((d) => days.add(d));
    else if (w.includes('-')) {
      const [a, b, extra] = w.split('-');
      if (extra !== undefined || !a || !b) throw new Error(`"${raw}" isn't a day or a range of days like mon-thu.`);
      const first = oneDay(a);
      const last = oneDay(b);
      for (let d = first; ; d = (d + 1) % 7) {
        days.add(d);
        if (d === last) break; // fri-mon wraps over the weekend
      }
    } else days.add(oneDay(w));
  }
  return [...days].sort((a, b) => a - b);
}

/**
 * "20:00", "8pm", "8:30 PM", "0830", "noon", "midnight" -> minutes after
 * midnight (0-1439). "24:00" is midnight.
 */
export function parseTime(input) {
  const s = String(input ?? '')
    .trim()
    .toLowerCase()
    .replace(/\s+/g, ' ')
    .replace(/(?<!\b[ap]\.m)\.$/, ''); // "8pm." (but keep the dot of "p.m.")
  if (s === 'noon' || s === '12 noon') return 720;
  if (s === 'midnight' || s === '12 midnight') return 0;
  const m = /^(\d{1,2})(?:[:.h]?(\d{2}))? ?(a|p|am|pm|a\.m\.?|p\.m\.?)?$/.exec(s);
  if (!m) throw new Error(`"${input}" isn't a time. Use something like 20:00, 8pm or 8:30 PM.`);
  let hour = Number(m[1]);
  const minute = m[2] === undefined ? 0 : Number(m[2]);
  if (minute > 59) throw new Error(`"${input}" isn't a time: minutes go up to 59.`);
  if (m[3]) {
    if (hour < 1 || hour > 12) throw new Error(`"${input}" isn't a time: with AM/PM the hour is 1 to 12.`);
    const pm = m[3].startsWith('p');
    hour = (hour % 12) + (pm ? 12 : 0);
  } else if (hour === 24 && minute === 0) {
    hour = 0;
  } else if (hour > 23) {
    throw new Error(`"${input}" isn't a time: hours go up to 23.`);
  }
  return hour * 60 + minute;
}

/**
 * The Add slot form -> one slot per day. An end at or before the start means
 * the next day, so 20:00 to 20:00 is 24 hours.
 */
export function slotsFromForm({ days, start, end, tz }) {
  const weekdays = parseDays(days);
  const startMin = parseTime(start);
  const endMin = parseTime(end);
  const zone = normalizeZone(tz);
  const duration = (endMin - startMin + 1440) % 1440 || 1440;
  if (duration < MIN_DURATION) {
    throw new Error(`A slot has to be at least ${MIN_DURATION} minutes long.`);
  }
  return weekdays.map((weekday) => ({ weekday, start_min: startMin, duration_min: duration, tz: zone }));
}

/** Throws unless `slot` is a well-formed slot (as stored). */
export function checkSlot(slot) {
  const int = (v, lo, hi) => Number.isInteger(v) && v >= lo && v <= hi;
  if (!int(slot?.weekday, 0, 6)) throw new Error('slot weekday must be 0-6');
  if (!int(slot.start_min, 0, 1439)) throw new Error('slot start_min must be 0-1439');
  if (!int(slot.duration_min, MIN_DURATION, MAX_DURATION)) {
    throw new Error(`slot duration_min must be ${MIN_DURATION}-${MAX_DURATION}`);
  }
  if (!isValidZone(slot.tz)) throw new Error(`slot tz "${slot.tz}" is not an accepted zone name`);
  return slot;
}

// ---------------------------------------------------------------------------
// Showing times

const displayFormatters = new Map();

function displayFormatter(tz) {
  let f = displayFormatters.get(tz);
  if (!f) {
    f = new Intl.DateTimeFormat('en-US', { timeZone: tz, weekday: 'short', hour: 'numeric', minute: '2-digit' });
    displayFormatters.set(tz, f);
  }
  return f;
}

/** "8:00 PM" for 1200 minutes. */
export function formatMinutes(min) {
  const h = Math.floor(min / 60) % 24;
  const m = min % 60;
  return `${h % 12 || 12}:${String(m).padStart(2, '0')} ${h < 12 ? 'AM' : 'PM'}`;
}

/** "Fri 8:00 PM" at instant `ms` in `tz`. */
export function formatInstant(ms, tz) {
  const p = Object.fromEntries(displayFormatter(tz).formatToParts(ms).map((x) => [x.type, x.value]));
  return `${p.weekday} ${p.hour}:${p.minute} ${p.dayPeriod}`;
}

/**
 * A slot as the instance shows it: "Fri 8:00 PM – 12:00 AM (America/Chicago)",
 * converted at its next occurrence, plus how it was entered if that was in
 * another zone: "Fri 8:00 PM – 12:00 AM (America/Chicago), entered as
 * Sat 2:00 AM – 6:00 AM UTC". A 24-hour slot names the end day too
 * ("Fri 8:00 PM – Sat 8:00 PM"). `short` leaves out the zone and the
 * "entered as" part, for dropdown labels (Discord allows 100 characters).
 */
export function describeSlot(slot, instanceZone, now, { short = false } = {}) {
  const fullDay = slot.duration_min >= MAX_DURATION;
  const endDay = WEEKDAY_SHORT[(slot.weekday + 1) % 7];
  const entered =
    `${WEEKDAY_SHORT[slot.weekday]} ${formatMinutes(slot.start_min)} – ` +
    `${fullDay ? `${endDay} ` : ''}${formatMinutes(slot.start_min + slot.duration_min)}`;
  let shown = entered;
  if (!sameZone(slot.tz, instanceZone)) {
    const o = nextOccurrence([slot], now);
    const end = formatInstant(o.end, instanceZone);
    shown = `${formatInstant(o.start, instanceZone)} – ${fullDay ? end : end.replace(/^\w+ /, '')}`;
  }
  if (short) return shown;
  if (sameZone(slot.tz, instanceZone)) return `${shown} (${instanceZone})`;
  return `${shown} (${instanceZone}), entered as ${entered} ${slot.tz}`;
}

/** Discord timestamp markup; each reader sees it in their own time zone. */
export function discordTime(ms, style = 'F') {
  return `<t:${Math.floor(ms / 1000)}:${style}>`;
}

/** "2026-11-28": the calendar date in `tz` at instant `ms`. */
export function dateIn(ms, tz) {
  return new Intl.DateTimeFormat('en-CA', { timeZone: tz, year: 'numeric', month: '2-digit', day: '2-digit' }).format(ms);
}

/** The thread for an occurrence: "Session 2026-11-28", dated by its start in the instance zone. */
export function threadName(startMs, instanceZone) {
  return `Session ${dateIn(startMs, instanceZone)}`;
}
