// Reads cuckoo.ini, the settings file (in /config in Docker, config/ otherwise).
//
// Format:
//   [section]            sections group the settings (see SCHEMA)
//   key = value          one setting per line
//   key =                a multi-line value: the indented lines after it
//     line one             continue it, one per line
//     line two
//   # comment, ; comment  whole-line comments
//
// Inside the bot and the Python worker every setting is still an environment
// variable (SCHEMA maps each one), so a variable set in the environment
// (e.g. docker run -e WHISPER_MODEL=small.en) overrides the file.
import fs from 'node:fs';
import path from 'node:path';

const PLAYERS = 'GROUP_PLAYERS';

export const SCHEMA = {
  discord: {
    token: 'DISCORD_TOKEN',
    server: 'GUILD_ID',
    voice_channel: 'VOICE_CHANNEL_ID',
    scribe_channel: 'SCRIBE_CHANNEL_ID',
  },
  group: {
    dm: 'GROUP_DM',
    admins: 'BOT_ADMINS',
  },
  // [players] is free-form: each line is "Discord user ID = character name".
  // It's handed over as GROUP_PLAYERS, those lines joined with newlines.
  players: PLAYERS,
  activation: {
    auto_join: 'AUTO_JOIN',
    min_users: 'AUTO_JOIN_MIN_USERS',
    leave_after_sec: 'AUTO_LEAVE_GRACE_SEC',
    timezone: 'SCRIBE_TIMEZONE',
  },
  audio: {
    silence_ms: 'SILENCE_MS',
    max_utterance_sec: 'MAX_UTTERANCE_SEC',
    min_utterance_ms: 'MIN_UTTERANCE_MS',
  },
  whisper: {
    model: 'WHISPER_MODEL',
    device: 'WHISPER_DEVICE',
    compute_type: 'WHISPER_COMPUTE_TYPE',
    language: 'WHISPER_LANGUAGE',
    beam_size: 'WHISPER_BEAM_SIZE',
    prompt: 'WHISPER_PROMPT',
    python_exe: 'PYTHON_EXE',
  },
  amd: {
    gfx_override: 'HSA_OVERRIDE_GFX_VERSION',
  },
  learning: {
    enabled: 'LEARNING',
    triggers_ooc: 'TRIGGERS_OOC',
    triggers_ic: 'TRIGGERS_IC',
    triggers_ooc_prefix: 'TRIGGERS_OOC_PREFIX',
    mode_continue_sec: 'MODE_CONTINUE_SEC',
    tag_confidence: 'TAG_CONFIDENCE',
    intent_min_labels: 'INTENT_MIN_LABELS',
    voice_min_sessions: 'VOICE_MIN_SESSIONS',
    voice_min_lines: 'VOICE_MIN_LINES',
    voice_cluster_dist: 'VOICE_CLUSTER_DIST',
    voice_min_separation: 'VOICE_MIN_SEPARATION',
  },
};

const ENV_TO_SETTING = new Map([
  [PLAYERS, '[players]'],
  ...Object.entries(SCHEMA).flatMap(([section, keys]) =>
    typeof keys === 'string' ? [] : Object.entries(keys).map(([key, env]) => [env, `[${section}] ${key}`]),
  ),
]);

/** "WHISPER_MODEL" -> "[whisper] model", for messages. */
export function settingName(env) {
  return ENV_TO_SETTING.get(env) ?? env;
}

export const SETTINGS_FILE = path.join(process.env.CUCKOO_CONFIG_DIR || path.resolve('config'), 'cuckoo.ini');

/** Parses INI text into { ENV_NAME: value }. Throws with file:line on mistakes. */
export function parseIni(text, file = 'cuckoo.ini') {
  const out = {};
  const seen = new Set();
  let section = null;
  let current = null; // the env name a continuation line extends
  const fail = (n, msg) => {
    throw new Error(`${path.basename(file)} line ${n}: ${msg}`);
  };

  text.replace(/^﻿/, '').split(/\r?\n/).forEach((line, i) => {
    const n = i + 1;
    const trimmed = line.trim();
    if (!trimmed) {
      current = null; // a blank line ends a multi-line value
      return;
    }
    if (/^[#;]/.test(trimmed)) return;

    if (/^\s/.test(line)) {
      if (!current) fail(n, `indented line "${trimmed}" doesn't continue a setting (only the lines right after "key =" may be indented)`);
      out[current] = out[current] ? `${out[current]}\n${trimmed}` : trimmed;
      return;
    }

    const header = trimmed.match(/^\[([^\]]+)\]$/);
    if (header) {
      section = header[1].trim().toLowerCase();
      if (!SCHEMA[section]) fail(n, `unknown section [${section}]; sections are ${Object.keys(SCHEMA).map((s) => `[${s}]`).join(' ')}`);
      current = null;
      return;
    }

    const eq = trimmed.indexOf('=');
    if (eq < 1) fail(n, `"${trimmed}" isn't "key = value" or a [section]`);
    if (!section) fail(n, `"${trimmed}" comes before any [section]`);
    const key = trimmed.slice(0, eq).trim().toLowerCase();
    if (SCHEMA[section] === PLAYERS) {
      const name = trimmed.slice(eq + 1).trim();
      if (seen.has(`player:${key}`)) fail(n, `player ${key} is listed twice in [players]`);
      seen.add(`player:${key}`);
      out[PLAYERS] = out[PLAYERS] ? `${out[PLAYERS]}\n${key} = ${name}` : `${key} = ${name}`;
      current = null; // a player's name doesn't continue onto the next line
      return;
    }
    const env = SCHEMA[section][key];
    if (!env) fail(n, `unknown setting "${key}" in [${section}]; it has: ${Object.keys(SCHEMA[section]).join(', ')}`);
    if (seen.has(env)) fail(n, `[${section}] ${key} is set twice`);
    seen.add(env);

    let value = trimmed.slice(eq + 1).trim();
    const quoted = value.match(/^(["'])(.*)\1$/);
    if (quoted) value = quoted[2];
    out[env] = value;
    current = env;
  });
  return out;
}

/** Reads the file. Throws a plain message if it's missing or malformed. */
export function readSettings(file = SETTINGS_FILE) {
  if (!fs.statSync(file, { throwIfNoEntry: false })?.isFile()) {
    throw new Error(`${file} not found. Copy config/cuckoo.ini.example to config/cuckoo.ini and fill it in.`);
  }
  return parseIni(fs.readFileSync(file, 'utf8'), file);
}

/** Loads the file into process.env; variables already set win. */
export function applySettings(file = SETTINGS_FILE) {
  for (const [env, value] of Object.entries(readSettings(file))) {
    if (process.env[env] === undefined) process.env[env] = value;
  }
}
