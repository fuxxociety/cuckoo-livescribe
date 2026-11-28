import fs from 'node:fs';
import path from 'node:path';
import { log } from './log.js';

// Settings changed from Discord (e.g. /cuckoo sessionday), kept in the data
// volume so they survive restarts and rebuilds.
const DIR = process.env.CUCKOO_DATA_DIR || path.resolve('data');
const FILE = path.join(DIR, 'settings.json');

export const WEEKDAYS = ['sunday', 'monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday'];

export function loadSettings() {
  try {
    return JSON.parse(fs.readFileSync(FILE, 'utf8'));
  } catch (err) {
    if (err.code !== 'ENOENT') log.warn(`could not read ${FILE}: ${err.message}`);
    return {};
  }
}

export function saveSettings(settings) {
  fs.mkdirSync(DIR, { recursive: true });
  const tmp = `${FILE}.tmp`;
  fs.writeFileSync(tmp, JSON.stringify(settings, null, 2));
  fs.renameSync(tmp, FILE); // atomic: never a half-written file
}

/**
 * "Monday, Thursday" / "mon thu" / "Fri" -> ['monday', 'thursday'].
 * "none" / "off" -> []. Throws on anything unrecognised.
 */
export function parseDays(input) {
  const words = input.toLowerCase().split(/[\s,;/&]+|\band\b/).filter(Boolean);
  if (words.length === 1 && ['none', 'off', 'no', 'never'].includes(words[0])) return [];
  const days = new Set();
  for (const w of words) {
    const day = w.length >= 3 ? WEEKDAYS.find((d) => d.startsWith(w)) : undefined;
    if (!day) throw new Error(`"${w}" isn't a day of the week`);
    days.add(day);
  }
  return WEEKDAYS.filter((d) => days.has(d)); // week order, no duplicates
}

export function formatDays(days) {
  if (!days?.length) return 'no day set';
  return days.map((d) => d[0].toUpperCase() + d.slice(1)).join(', ');
}

/** Day of the week right now in the given IANA time zone, e.g. 'friday'. */
export function today(timeZone) {
  return new Intl.DateTimeFormat('en-US', { timeZone, weekday: 'long' }).format(new Date()).toLowerCase();
}
