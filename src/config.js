import { applySettings, settingName } from './cuckoo-ini.js';
import { normalizeZone } from './schedule.js';

// Settings come from cuckoo.ini in the config folder (/config in Docker, the
// project's config/ folder otherwise); environment variables override it.
// Internally each setting is an environment variable (see cuckoo-ini.js), so
// the Python worker sees them too.
//
// Servers, channels, people and session times aren't here: they're set in
// Discord with /cuckoo setup and kept in data/settings.db (see db.js).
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

function wholeNumber(name, fallback, min) {
  const value = number(name, fallback);
  if (!Number.isInteger(value) || value < min) {
    throw new Error(`${settingName(name)} must be a whole number of at least ${min}, got "${process.env[name]}"`);
  }
  return value;
}

/** The instance time zone: dates the session threads and shows slot times. */
function timezone(name) {
  const value = process.env[name]?.trim() || 'UTC';
  try {
    return normalizeZone(value);
  } catch (err) {
    throw new Error(`${settingName(name)}: ${err.message}`);
  }
}

export const config = {
  token: required('DISCORD_TOKEN'),

  defaultMinPeople: wholeNumber('AUTO_JOIN_MIN_USERS', 3, 1), // for new campaigns
  autoLeaveGraceSec: number('AUTO_LEAVE_GRACE_SEC', 60),
  timezone: timezone('SCRIBE_TIMEZONE'),
  maxSessions: wholeNumber('MAX_SESSIONS', 1, 1), // scheduled sessions at once, across all servers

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
};
