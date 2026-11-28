import { applySettings, settingName } from './cuckoo-ini.js';

// Settings come from cuckoo.ini in the config folder (/config in Docker, the
// project's config/ folder otherwise); environment variables override it.
// Internally each setting is an environment variable (see cuckoo-ini.js), so
// the Python worker sees them too.
applySettings();

function required(name) {
  const value = process.env[name]?.trim();
  if (!value) throw new Error(`${settingName(name)} is missing from cuckoo.ini (see cuckoo.ini.example)`);
  return value;
}

function number(name, fallback) {
  const raw = process.env[name]?.trim();
  if (!raw) return fallback;
  const value = Number(raw);
  if (!Number.isFinite(value)) throw new Error(`${settingName(name)} must be a number, got "${raw}"`);
  return value;
}

function bool(name, fallback) {
  const raw = process.env[name]?.trim().toLowerCase();
  if (!raw) return fallback;
  if (['1', 'true', 'yes', 'on'].includes(raw)) return true;
  if (['0', 'false', 'no', 'off'].includes(raw)) return false;
  throw new Error(`${settingName(name)} must be true or false, got "${raw}"`);
}

const DISCORD_ID = /^\d{17,20}$/;

/** [group] dm: the DM's user ID (required: the DM can change the session day, etc.) */
function groupDm() {
  const id = required('GROUP_DM');
  if (!DISCORD_ID.test(id)) throw new Error(`[group] dm "${id}" should be a Discord user ID (17-20 digits)`);
  return id;
}

/**
 * [players]: one "Discord user ID = character name" per line:
 *
 *   [players]
 *   111111111111111111 = Thorin
 *   222222222222222222 = Elowen
 *
 * cuckoo-ini.js hands the section over as GROUP_PLAYERS, the same lines
 * joined with newlines (the Python worker reads it too).
 */
function groupPlayers(dmId) {
  const entries = (process.env.GROUP_PLAYERS ?? '')
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean)
    .map((l) => {
      const [id, ...rest] = l.split('=');
      return [id.trim(), rest.join('=').trim()];
    });

  const map = new Map();
  for (const [id, name] of entries) {
    if (!DISCORD_ID.test(id)) throw new Error(`[players]: "${id}" is not a Discord user ID (17-20 digits)`);
    if (!name) throw new Error(`[players]: ${id} needs a character name ("${id} = Name")`);
    if (id === dmId) throw new Error('[players]: the DM is set by [group] dm, not listed as a player');
    map.set(id, name);
  }
  return map;
}

/** IANA zone name (e.g. America/Chicago) used to date the daily thread. */
function timezone(name) {
  const value = process.env[name]?.trim() || 'UTC';
  try {
    new Intl.DateTimeFormat('en-US', { timeZone: value });
  } catch {
    throw new Error(`${settingName(name)} "${value}" is not a valid time zone (use a name like America/Chicago)`);
  }
  return value;
}

/**
 * [group] admins: Discord user IDs that may run admin commands (e.g. /cuckoo
 * sessionday) without being the DM. Comma or space separated.
 */
function botAdmins() {
  const ids = (process.env.BOT_ADMINS ?? '').split(/[\s,]+/).filter(Boolean);
  for (const id of ids) {
    if (!DISCORD_ID.test(id)) throw new Error(`[group] admins: "${id}" is not a Discord user ID (17-20 digits)`);
  }
  return new Set(ids);
}

const dmId = groupDm();
const players = groupPlayers(dmId);

export const config = {
  dmId,
  admins: botAdmins(), // Set<userId>
  players, // Map<userId, character name>
  // Transcript labels: the DM plus every player's character name.
  playerMap: new Map([[dmId, 'DM'], ...players]),

  token: required('DISCORD_TOKEN'),
  guildId: required('GUILD_ID'),
  voiceChannelId: required('VOICE_CHANNEL_ID'),
  scribeChannelId: required('SCRIBE_CHANNEL_ID'),

  autoJoin: bool('AUTO_JOIN', true),
  autoJoinMinUsers: number('AUTO_JOIN_MIN_USERS', 3),
  autoLeaveGraceSec: number('AUTO_LEAVE_GRACE_SEC', 60),
  timezone: timezone('SCRIBE_TIMEZONE'),

  silenceMs: number('SILENCE_MS', 700),
  maxUtteranceSec: number('MAX_UTTERANCE_SEC', 25),
  minUtteranceMs: number('MIN_UTTERANCE_MS', 350),

  // Passed through to the Python worker as environment variables.
  worker: {
    pythonExe: process.env.PYTHON_EXE?.trim() || null,
    env: {
      WHISPER_MODEL: process.env.WHISPER_MODEL?.trim() || 'medium.en',
      WHISPER_DEVICE: process.env.WHISPER_DEVICE?.trim() || 'cuda',
      WHISPER_COMPUTE_TYPE: process.env.WHISPER_COMPUTE_TYPE?.trim() || 'float16',
      WHISPER_LANGUAGE: process.env.WHISPER_LANGUAGE?.trim() || 'en',
      WHISPER_BEAM_SIZE: process.env.WHISPER_BEAM_SIZE?.trim() || '5',
    },
  },
  whisperPrompt: process.env.WHISPER_PROMPT?.trim() || '',
};
