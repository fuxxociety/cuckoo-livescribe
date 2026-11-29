// settings.db: everything set from Discord with /cuckoo setup (campaigns,
// their people, names and slots, appointed admins). Node is its only writer;
// the Python worker never reads it, because Node sends it each campaign's
// details instead.
import fs from 'node:fs';
import path from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { checkSlot } from './schedule.js';
import { aliases } from './names.js';
import { log } from './log.js';

export const LIMITS = {
  campaignName: 40,
  name: 32, // characters, and each alias of a persona or NPC
  entry: 100, // a persona or NPC with its aliases: "Percival/Percy"
  prompt: 300,
  personasPerPlayer: 10,
  npcs: 100,
  vocabulary: 200, // names learned from 📝 corrections, per campaign
  perDropdown: 25, // campaigns per server, slots per campaign, players per campaign
};

const SCHEMA_VERSION = 1;

function personasTable(name, ifNotExists = '') {
  return `CREATE TABLE ${ifNotExists} ${name} (
  id          INTEGER PRIMARY KEY,
  campaign_id INTEGER NOT NULL REFERENCES campaigns (id) ON DELETE CASCADE,
  owner_id    TEXT,             -- NULL: an NPC
  name        TEXT NOT NULL CHECK (length(name) BETWEEN 1 AND ${LIMITS.entry}) -- aliases joined by "/"
);`;
}

const SCHEMA = `
CREATE TABLE IF NOT EXISTS admins (
  guild_id   TEXT NOT NULL,
  user_id    TEXT NOT NULL,
  added_by   TEXT NOT NULL,
  added_at   INTEGER NOT NULL,
  PRIMARY KEY (guild_id, user_id)
);
CREATE TABLE IF NOT EXISTS campaigns (
  -- AUTOINCREMENT: a deleted campaign's id is never reused, so nothing the
  -- worker learned under it can attach to a new campaign.
  id                 INTEGER PRIMARY KEY AUTOINCREMENT,
  guild_id           TEXT NOT NULL,
  name               TEXT NOT NULL CHECK (length(name) BETWEEN 1 AND ${LIMITS.campaignName}),
  voice_channel_id   TEXT,
  scribe_channel_id  TEXT UNIQUE,
  -- a scribe channel waiting for the requester's ✅ (§4 of the design)
  pending_channel_id TEXT,
  pending_message_id TEXT,
  pending_by         TEXT,
  pending_at         INTEGER,
  min_people         INTEGER NOT NULL CHECK (min_people >= 1),
  prompt             TEXT NOT NULL DEFAULT '' CHECK (length(prompt) <= ${LIMITS.prompt}),
  created_at         INTEGER NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS campaigns_name ON campaigns (guild_id, name COLLATE NOCASE);
CREATE INDEX IF NOT EXISTS campaigns_guild ON campaigns (guild_id);
CREATE TABLE IF NOT EXISTS slots (
  id           INTEGER PRIMARY KEY,
  campaign_id  INTEGER NOT NULL REFERENCES campaigns (id) ON DELETE CASCADE,
  weekday      INTEGER NOT NULL CHECK (weekday BETWEEN 0 AND 6),
  start_min    INTEGER NOT NULL CHECK (start_min BETWEEN 0 AND 1439),
  duration_min INTEGER NOT NULL CHECK (duration_min BETWEEN 30 AND 1440),
  tz           TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS dms (
  campaign_id INTEGER NOT NULL REFERENCES campaigns (id) ON DELETE CASCADE,
  user_id     TEXT NOT NULL,
  PRIMARY KEY (campaign_id, user_id)
);
CREATE TABLE IF NOT EXISTS players (
  campaign_id INTEGER NOT NULL REFERENCES campaigns (id) ON DELETE CASCADE,
  user_id     TEXT NOT NULL,
  character   TEXT CHECK (character IS NULL OR length(character) BETWEEN 1 AND ${LIMITS.name}),
  added_at    INTEGER NOT NULL,   -- a returning character is only recognised from lines after this
  PRIMARY KEY (campaign_id, user_id)
);
${personasTable('personas', 'IF NOT EXISTS')}
CREATE UNIQUE INDEX IF NOT EXISTS personas_name ON personas (campaign_id, name COLLATE NOCASE);
-- Names of a player who was removed from the campaign. They aren't given back
-- when the player is re-added; they come back when the player sets the old
-- character again, or when the table's speech shows it's back (worker).
CREATE TABLE IF NOT EXISTS retired_names (
  campaign_id INTEGER NOT NULL REFERENCES campaigns (id) ON DELETE CASCADE,
  user_id     TEXT NOT NULL,
  kind        TEXT NOT NULL CHECK (kind IN ('character', 'persona')),
  name        TEXT NOT NULL,
  retired_at  INTEGER NOT NULL,
  PRIMARY KEY (campaign_id, user_id, kind, name)
);
-- Names learned from 📝 corrections of transcript lines: added to Whisper's
-- prompt like characters, without anyone keeping a list.
CREATE TABLE IF NOT EXISTS vocabulary (
  campaign_id INTEGER NOT NULL REFERENCES campaigns (id) ON DELETE CASCADE,
  word        TEXT NOT NULL COLLATE NOCASE,
  count       INTEGER NOT NULL DEFAULT 1,  -- how often it was corrected to
  last_at     INTEGER NOT NULL,
  PRIMARY KEY (campaign_id, word)
);
-- Servers the bot is in, and whether its host (the bot application's owner)
-- approved each one. Until then Cuckoo does nothing there.
CREATE TABLE IF NOT EXISTS servers (
  guild_id           TEXT PRIMARY KEY,
  status             TEXT NOT NULL CHECK (status IN ('pending', 'approved')),
  joined_at          INTEGER NOT NULL,
  requested_by       TEXT,             -- who added the bot, if known
  request_channel_id TEXT,             -- the approval DM sent to the host
  request_message_id TEXT
);
CREATE TABLE IF NOT EXISTS meta (
  key   TEXT PRIMARY KEY,
  value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS occurrence_threads (
  campaign_id          INTEGER NOT NULL REFERENCES campaigns (id) ON DELETE CASCADE,
  occurrence_start_utc INTEGER NOT NULL,
  thread_id            TEXT NOT NULL,
  PRIMARY KEY (campaign_id, occurrence_start_utc)
);
`;

/** A mistake the person in the panel can fix; its message is shown to them. */
export class SettingsError extends Error {}

const fail = (msg) => {
  throw new SettingsError(msg);
};

/** Trims a name and checks its length; returns it. */
export function cleanName(raw, what = 'Name', max = LIMITS.name) {
  const name = String(raw ?? '').replace(/\s+/g, ' ').trim();
  if (!name) fail(`${what} can't be empty.`);
  if (name.length > max) fail(`${what} "${name.slice(0, 20)}…" is longer than ${max} characters.`);
  return name;
}

const lower = (s) => s.toLocaleLowerCase('en-US');

/**
 * A persona or NPC with optional aliases, "Percival / Percy" -> "Percival/Percy":
 * each alias trimmed and length-checked, repeats dropped.
 */
export function cleanEntry(raw, what = 'Name') {
  const out = [];
  for (const part of String(raw ?? '').split('/')) {
    if (!part.trim()) continue;
    const n = cleanName(part, what);
    if (!out.some((x) => lower(x) === lower(n))) out.push(n);
  }
  if (!out.length) fail(`${what} can't be empty.`);
  const entry = out.join('/');
  if (entry.length > LIMITS.entry) fail(`${what} "${out[0]}…" with its aliases is longer than ${LIMITS.entry} characters.`);
  return entry;
}

export class SettingsDb {
  constructor(file = path.join(process.env.CUCKOO_DATA_DIR || path.resolve('data'), 'settings.db')) {
    fs.mkdirSync(path.dirname(file), { recursive: true });
    this.file = file;
    this.db = new DatabaseSync(file);
    this.db.exec('PRAGMA journal_mode = WAL; PRAGMA foreign_keys = ON; PRAGMA busy_timeout = 5000;');
    const existing = this.db.prepare("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'campaigns'").get();
    this.db.exec(SCHEMA);
    this.statements = new Map();
    if (existing) this.#migrate();
    this.db.exec(`PRAGMA user_version = ${SCHEMA_VERSION}`);
  }

  /** Brings a settings.db from an earlier 1.0 build up to date. */
  #migrate() {
    const version = this.db.prepare('PRAGMA user_version').get().user_version;
    if (version >= 1) return;
    const columns = this.db.prepare('PRAGMA table_info(campaigns)').all().map((c) => c.name);
    this.transaction(() => {
      // One DM per campaign -> any number, in their own table.
      if (columns.includes('dm_user_id')) {
        this.db.exec(`INSERT OR IGNORE INTO dms (campaign_id, user_id)
                        SELECT id, dm_user_id FROM campaigns WHERE dm_user_id IS NOT NULL;
                      ALTER TABLE campaigns DROP COLUMN dm_user_id;`);
      }
      // Longer persona and NPC names, for aliases.
      this.db.exec(`${personasTable('personas_new')}
                    INSERT INTO personas_new (id, campaign_id, owner_id, name) SELECT id, campaign_id, owner_id, name FROM personas;
                    DROP TABLE personas;
                    ALTER TABLE personas_new RENAME TO personas;
                    CREATE UNIQUE INDEX personas_name ON personas (campaign_id, name COLLATE NOCASE);`);
    });
    // "/" now separates aliases: names typed with one before are read that way from now on.
    const slashed = this.db
      .prepare("SELECT c.name AS campaign, p.name FROM personas p JOIN campaigns c ON c.id = p.campaign_id WHERE p.name LIKE '%/%'")
      .all();
    for (const r of slashed) {
      log.warn(`settings: "${r.name}" in campaign "${r.campaign}" now counts as the names ${aliases(r.name).map((a) => `"${a}"`).join(', ')}; rename it in /cuckoo setup if that's wrong`);
    }
  }

  close() {
    this.db.close();
  }

  #q(sql) {
    let s = this.statements.get(sql);
    if (!s) {
      s = this.db.prepare(sql);
      this.statements.set(sql, s);
    }
    return s;
  }

  /** Runs `fn` in one transaction; rolls back if it throws. */
  transaction(fn) {
    this.db.exec('BEGIN IMMEDIATE');
    try {
      const out = fn();
      this.db.exec('COMMIT');
      return out;
    } catch (err) {
      this.db.exec('ROLLBACK');
      throw err;
    }
  }

  // -------------------------------------------------------------------------
  // Servers and the host's approval of them

  meta(key) {
    return this.#q('SELECT value FROM meta WHERE key = ?').get(key)?.value ?? null;
  }

  setMeta(key, value) {
    this.#q('INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT (key) DO UPDATE SET value = excluded.value').run(key, String(value));
  }

  server(guildId) {
    const r = this.#q('SELECT * FROM servers WHERE guild_id = ?').get(guildId);
    return r
      ? {
          guildId: r.guild_id,
          status: r.status,
          joinedAt: r.joined_at,
          requestedBy: r.requested_by,
          request: r.request_message_id ? { channelId: r.request_channel_id, messageId: r.request_message_id } : null,
        }
      : null;
  }

  serverApproved(guildId) {
    return this.#q("SELECT 1 FROM servers WHERE guild_id = ? AND status = 'approved'").get(guildId) != null;
  }

  pendingServers() {
    return this.#q("SELECT guild_id FROM servers WHERE status = 'pending'").all().map((r) => this.server(r.guild_id));
  }

  /** A server the bot was just added to: waiting for the host. Keeps an existing row. */
  addPendingServer(guildId, requestedBy = null, now = Date.now()) {
    this.#q("INSERT OR IGNORE INTO servers (guild_id, status, joined_at, requested_by) VALUES (?, 'pending', ?, ?)").run(guildId, now, requestedBy);
  }

  approveServer(guildId, now = Date.now()) {
    this.#q(
      `INSERT INTO servers (guild_id, status, joined_at) VALUES (?, 'approved', ?)
       ON CONFLICT (guild_id) DO UPDATE SET status = 'approved'`,
    ).run(guildId, now);
  }

  setServerRequest(guildId, channelId, messageId) {
    this.#q('UPDATE servers SET request_channel_id = ?, request_message_id = ? WHERE guild_id = ?').run(channelId, messageId, guildId);
  }

  /** Records who asked, once; returns true if this is the first. */
  setServerRequester(guildId, userId) {
    return this.#q('UPDATE servers SET requested_by = ? WHERE guild_id = ? AND requested_by IS NULL').run(userId, guildId).changes === 1;
  }

  /** The bot left or was removed: a new invite has to be approved again. */
  forgetServer(guildId) {
    this.#q('DELETE FROM servers WHERE guild_id = ?').run(guildId);
  }

  // -------------------------------------------------------------------------
  // Admins (appointed ones; Manage Server holders are admins without a row)

  admins(guildId) {
    return this.#q('SELECT user_id FROM admins WHERE guild_id = ? ORDER BY added_at').all(guildId).map((r) => r.user_id);
  }

  isAppointedAdmin(guildId, userId) {
    return !!this.#q('SELECT 1 FROM admins WHERE guild_id = ? AND user_id = ?').get(guildId, userId);
  }

  /** Replaces the appointed admins of a server with `userIds`. */
  setAdmins(guildId, userIds, addedBy, now = Date.now()) {
    const keep = new Set(userIds);
    this.transaction(() => {
      for (const id of this.admins(guildId)) {
        if (!keep.has(id)) this.#q('DELETE FROM admins WHERE guild_id = ? AND user_id = ?').run(guildId, id);
      }
      for (const id of keep) {
        this.#q('INSERT OR IGNORE INTO admins (guild_id, user_id, added_by, added_at) VALUES (?, ?, ?, ?)').run(
          guildId,
          id,
          addedBy,
          now,
        );
      }
    });
  }

  // -------------------------------------------------------------------------
  // Campaigns

  /** Every campaign, or a server's, with slots, players and personas. */
  campaigns(guildId = null) {
    const rows = guildId
      ? this.#q('SELECT * FROM campaigns WHERE guild_id = ? ORDER BY name COLLATE NOCASE').all(guildId)
      : this.#q('SELECT * FROM campaigns ORDER BY guild_id, name COLLATE NOCASE').all();
    return rows.map((r) => this.#load(r));
  }

  campaign(id) {
    const row = this.#q('SELECT * FROM campaigns WHERE id = ?').get(id);
    return row ? this.#load(row) : null;
  }

  /** The campaign whose scribe channel (confirmed or pending) is `channelId`. */
  campaignByScribe(channelId) {
    const row = this.#q('SELECT * FROM campaigns WHERE scribe_channel_id = ? OR pending_channel_id = ?').get(
      channelId,
      channelId,
    );
    return row ? this.#load(row) : null;
  }

  #load(r) {
    const slots = this.#q('SELECT * FROM slots WHERE campaign_id = ? ORDER BY weekday, start_min, id').all(r.id);
    const dms = this.#q('SELECT user_id FROM dms WHERE campaign_id = ? ORDER BY rowid').all(r.id);
    const vocabulary = this.#q('SELECT word FROM vocabulary WHERE campaign_id = ? ORDER BY count DESC, last_at DESC').all(r.id);
    const players = this.#q('SELECT user_id, character, added_at FROM players WHERE campaign_id = ? ORDER BY rowid').all(
      r.id,
    );
    const personas = this.#q('SELECT id, owner_id, name FROM personas WHERE campaign_id = ? ORDER BY id').all(r.id);
    const retired = this.#q(
      'SELECT user_id, kind, name FROM retired_names WHERE campaign_id = ? ORDER BY retired_at, name',
    ).all(r.id);
    return {
      id: r.id,
      guildId: r.guild_id,
      name: r.name,
      voiceChannelId: r.voice_channel_id,
      scribeChannelId: r.scribe_channel_id,
      pending: r.pending_channel_id
        ? { channelId: r.pending_channel_id, messageId: r.pending_message_id, by: r.pending_by, at: r.pending_at }
        : null,
      dms: dms.map((d) => d.user_id),
      minPeople: r.min_people,
      prompt: r.prompt,
      createdAt: r.created_at,
      slots: slots.map((s) => ({
        id: s.id,
        weekday: s.weekday,
        start_min: s.start_min,
        duration_min: s.duration_min,
        tz: s.tz,
      })),
      players: players.map((p) => ({ userId: p.user_id, character: p.character, addedAt: p.added_at })),
      npcs: personas.filter((p) => p.owner_id === null).map((p) => p.name),
      personas: personas
        .filter((p) => p.owner_id !== null)
        .map((p) => ({ id: p.id, ownerId: p.owner_id, name: p.name })),
      retired: retired.map((x) => ({ userId: x.user_id, kind: x.kind, name: x.name })),
      vocabulary: vocabulary.map((v) => v.word),
    };
  }

  createCampaign({ guildId, name, minPeople }, now = Date.now()) {
    const clean = cleanName(name, 'Campaign name', LIMITS.campaignName);
    if (this.campaigns(guildId).length >= LIMITS.perDropdown) {
      fail(`A server can have at most ${LIMITS.perDropdown} campaigns.`);
    }
    this.#checkCampaignName(guildId, clean, null);
    const r = this.#q(
      'INSERT INTO campaigns (guild_id, name, min_people, created_at) VALUES (?, ?, ?, ?)',
    ).run(guildId, clean, minPeople, now);
    return Number(r.lastInsertRowid);
  }

  #checkCampaignName(guildId, name, exceptId) {
    const clash = this.#q('SELECT id, name FROM campaigns WHERE guild_id = ? AND name = ? COLLATE NOCASE').get(guildId, name);
    if (clash && clash.id !== exceptId) fail(`This server already has a campaign called "${clash.name}".`);
  }

  /** General screen: name, minimum people, free prompt. */
  updateGeneral(id, { name, minPeople, prompt }) {
    const c = this.campaign(id) ?? fail('That campaign no longer exists.');
    const clean = cleanName(name, 'Campaign name', LIMITS.campaignName);
    this.#checkCampaignName(c.guildId, clean, id);
    if (!Number.isInteger(minPeople) || minPeople < 1 || minPeople > 99) fail('Min people must be a whole number from 1 to 99.');
    const text = String(prompt ?? '').trim();
    if (text.length > LIMITS.prompt) fail(`The prompt is ${text.length} characters; the limit is ${LIMITS.prompt}.`);
    this.#q('UPDATE campaigns SET name = ?, min_people = ?, prompt = ? WHERE id = ?').run(clean, minPeople, text, id);
  }

  setVoiceChannel(id, channelId) {
    this.#q('UPDATE campaigns SET voice_channel_id = ? WHERE id = ?').run(channelId, id);
  }

  /** A new scribe channel waits for the requester's ✅; the old one is kept until then. */
  setPendingScribe(id, { channelId, messageId, by }, now = Date.now()) {
    const other = this.campaignByScribe(channelId);
    if (other && other.id !== id) fail(`<#${channelId}> is already the scribe channel of "${other.name}".`);
    this.#q(
      'UPDATE campaigns SET pending_channel_id = ?, pending_message_id = ?, pending_by = ?, pending_at = ? WHERE id = ?',
    ).run(channelId, messageId, by, now, id);
  }

  /** The ✅ arrived: the pending channel becomes the scribe channel. */
  confirmScribe(id) {
    this.#q(
      `UPDATE campaigns SET scribe_channel_id = pending_channel_id, pending_channel_id = NULL,
         pending_message_id = NULL, pending_by = NULL, pending_at = NULL
       WHERE id = ? AND pending_channel_id IS NOT NULL`,
    ).run(id);
  }

  /** Withdraws a pending scribe channel; with `messageId`, only if that is still the request pending. */
  clearPendingScribe(id, messageId = undefined) {
    const sql =
      'UPDATE campaigns SET pending_channel_id = NULL, pending_message_id = NULL, pending_by = NULL, pending_at = NULL WHERE id = ?';
    if (messageId === undefined) this.#q(sql).run(id);
    else this.#q(`${sql} AND pending_message_id IS ?`).run(id, messageId);
  }

  /** Requests older than `maxAgeMs`, for the 24-hour timeout. */
  expiredPending(now, maxAgeMs) {
    return this.#q('SELECT id FROM campaigns WHERE pending_channel_id IS NOT NULL AND pending_at <= ?')
      .all(now - maxAgeMs)
      .map((r) => this.campaign(r.id));
  }

  /** Forget a scribe channel that was deleted from Discord. */
  clearScribe(id) {
    this.#q('UPDATE campaigns SET scribe_channel_id = NULL WHERE id = ?').run(id);
  }

  deleteCampaign(id) {
    this.#q('DELETE FROM campaigns WHERE id = ?').run(id);
  }

  // -------------------------------------------------------------------------
  // People

  /**
   * Replaces the DMs and players. Nobody can be both. Players who stay keep
   * their character and personas. A dropped player's character and personas
   * are retired, not deleted, and aren't given back when they're re-added
   * (see restore below). Their learned voices stay with the worker either way.
   */
  setPeople(id, { dms, players }, now = Date.now()) {
    const c = this.campaign(id) ?? fail('That campaign no longer exists.');
    const wantDms = [...new Set(dms)];
    const want = [...new Set(players)];
    if (wantDms.length > LIMITS.perDropdown) fail(`A campaign can have at most ${LIMITS.perDropdown} DMs.`);
    if (want.length > LIMITS.perDropdown) fail(`A campaign can have at most ${LIMITS.perDropdown} players.`);
    const both = wantDms.find((u) => want.includes(u));
    if (both) fail(`<@${both}> can't be both a DM and a player.`);
    const keep = new Set(want);
    this.transaction(() => {
      this.#q('DELETE FROM dms WHERE campaign_id = ?').run(id);
      for (const uid of wantDms) this.#q('INSERT INTO dms (campaign_id, user_id) VALUES (?, ?)').run(id, uid);
      for (const p of c.players) {
        if (keep.has(p.userId)) continue;
        const retire = this.#q(
          'INSERT OR REPLACE INTO retired_names (campaign_id, user_id, kind, name, retired_at) VALUES (?, ?, ?, ?, ?)',
        );
        if (p.character) retire.run(id, p.userId, 'character', p.character, now);
        for (const x of c.personas) if (x.ownerId === p.userId) retire.run(id, p.userId, 'persona', x.name, now);
        this.#q('DELETE FROM players WHERE campaign_id = ? AND user_id = ?').run(id, p.userId);
        this.#q('DELETE FROM personas WHERE campaign_id = ? AND owner_id = ?').run(id, p.userId);
      }
      for (const uid of want) {
        this.#q('INSERT OR IGNORE INTO players (campaign_id, user_id, added_at) VALUES (?, ?, ?)').run(id, uid, now);
      }
    });
  }

  /**
   * Every name in the campaign, aliases included, except the personas of
   * `owner` (null: the NPCs) and the character of `character`.
   */
  #namesExcept(c, { owner = undefined, character = undefined } = {}) {
    const taken = new Map(); // lower-case name -> what it is
    for (const p of c.players) {
      if (p.character && p.userId !== character) taken.set(lower(p.character), `a character`);
    }
    for (const p of c.personas) {
      if (p.ownerId !== owner) for (const a of aliases(p.name)) taken.set(lower(a), 'a persona');
    }
    if (owner !== null) for (const n of c.npcs) for (const a of aliases(n)) taken.set(lower(a), 'an NPC');
    return taken;
  }

  /** Fails if any alias of `entries` is taken (`own`: this player's character). */
  #checkFree(entries, taken, own = null) {
    for (const entry of entries) {
      for (const a of aliases(entry)) {
        if (own && lower(a) === lower(own)) fail(`"${a}" is already this player's character.`);
        const what = taken.get(lower(a));
        if (what) fail(`"${a}" is already ${what} in this campaign.`);
      }
    }
  }

  /** Sets (or with null/'' clears) a player's character name. */
  setCharacter(id, userId, name) {
    const c = this.campaign(id) ?? fail('That campaign no longer exists.');
    if (!c.players.some((p) => p.userId === userId)) fail('That person isn\'t a player in this campaign.');
    const clean = name == null || String(name).trim() === '' ? null : cleanName(name, 'Character name');
    if (clean) {
      const what = this.#namesExcept(c, { character: userId }).get(lower(clean));
      if (what) fail(`"${clean}" is already ${what} in this campaign.`);
    }
    const old = clean && this.#retiredCharacter(c, userId, clean);
    if (old) return this.#restore(c, userId, old);
    this.#q('UPDATE players SET character = ? WHERE campaign_id = ? AND user_id = ?').run(clean, id, userId);
    return null;
  }

  #retiredCharacter(c, userId, name) {
    return c.retired.find((x) => x.userId === userId && x.kind === 'character' && lower(x.name) === lower(name))?.name;
  }

  /**
   * The worker heard the table use a returning player's old character name
   * for them. Restores it only if they still have no character and it's one
   * they had in this campaign. Returns what was restored, or null.
   */
  restoreFromSpeech(id, userId, name) {
    const c = this.campaign(id);
    const p = c?.players.find((x) => x.userId === userId);
    if (!p || p.character) return null;
    const old = this.#retiredCharacter(c, userId, name);
    if (!old || this.#namesExcept(c, { character: userId }).has(lower(old))) return null;
    return this.#restore(c, userId, old);
  }

  /**
   * Gives a returning player their old character back, with the personas
   * they had then, except any name someone else has taken since.
   * Returns { character, personas, skipped }.
   */
  #restore(c, userId, character) {
    const taken = this.#namesExcept(c, { owner: userId, character: userId });
    const current = c.personas.filter((p) => p.ownerId === userId);
    const mine = new Set(current.flatMap((p) => aliases(p.name).map(lower)));
    const personas = [];
    const skipped = [];
    for (const x of c.retired) {
      if (x.userId !== userId || x.kind !== 'persona') continue;
      const names = aliases(x.name).map(lower);
      if (names.some((n) => mine.has(n))) continue;
      if (names.some((n) => taken.has(n) || n === lower(character))) skipped.push(x.name);
      else if (current.length + personas.length < LIMITS.personasPerPlayer) {
        personas.push(x.name);
        for (const n of names) mine.add(n);
      } else skipped.push(x.name);
    }
    this.transaction(() => {
      this.#q('UPDATE players SET character = ? WHERE campaign_id = ? AND user_id = ?').run(character, c.id, userId);
      for (const n of personas) {
        this.#q('INSERT INTO personas (campaign_id, owner_id, name) VALUES (?, ?, ?)').run(c.id, userId, n);
      }
      const unretire = this.#q('DELETE FROM retired_names WHERE campaign_id = ? AND user_id = ? AND kind = ? AND name = ?');
      unretire.run(c.id, userId, 'character', character);
      for (const n of personas) unretire.run(c.id, userId, 'persona', n);
    });
    return { character, personas, skipped };
  }

  /** Replaces a player's personas. */
  setPersonas(id, ownerId, names) {
    const c = this.campaign(id) ?? fail('That campaign no longer exists.');
    if (!c.players.some((p) => p.userId === ownerId)) fail('That person isn\'t a player in this campaign.');
    const clean = this.#cleanList(names, 'Persona');
    if (clean.length > LIMITS.personasPerPlayer) fail(`A player can have at most ${LIMITS.personasPerPlayer} personas.`);
    const own = c.players.find((p) => p.userId === ownerId)?.character;
    this.#checkFree(clean, this.#namesExcept(c, { owner: ownerId }), own);
    this.#replaceNames(id, ownerId, clean);
  }

  /** Adds one persona (a voice renamed to a new name). Returns false if it's already theirs. */
  addPersona(id, ownerId, name) {
    const c = this.campaign(id) ?? fail('That campaign no longer exists.');
    const mine = c.personas.filter((p) => p.ownerId === ownerId).map((p) => p.name);
    if (mine.some((n) => aliases(n).some((a) => lower(a) === lower(name)))) return false;
    this.setPersonas(id, ownerId, [...mine, name]);
    return true;
  }

  /** Replaces the NPC list (DM and admins only). */
  setNpcs(id, names) {
    const c = this.campaign(id) ?? fail('That campaign no longer exists.');
    const clean = this.#cleanList(names, 'NPC name');
    if (clean.length > LIMITS.npcs) fail(`A campaign can have at most ${LIMITS.npcs} NPC names.`);
    this.#checkFree(clean, this.#namesExcept(c, { owner: null }));
    this.#replaceNames(id, null, clean);
  }

  #cleanList(names, what) {
    const out = [];
    const seen = new Map(); // lower-case alias -> its entry
    for (const raw of names) {
      if (!String(raw ?? '').trim()) continue;
      const entry = cleanEntry(raw, what);
      if (out.some((x) => lower(x) === lower(entry))) continue; // a repeat in the same list
      for (const a of aliases(entry)) {
        const other = seen.get(lower(a));
        if (other) fail(`"${a}" is in both "${other}" and "${entry}".`);
        seen.set(lower(a), entry);
      }
      out.push(entry);
    }
    return out;
  }

  #replaceNames(id, ownerId, names) {
    this.transaction(() => {
      if (ownerId === null) this.#q('DELETE FROM personas WHERE campaign_id = ? AND owner_id IS NULL').run(id);
      else this.#q('DELETE FROM personas WHERE campaign_id = ? AND owner_id = ?').run(id, ownerId);
      for (const n of names) {
        this.#q('INSERT INTO personas (campaign_id, owner_id, name) VALUES (?, ?, ?)').run(id, ownerId, n);
      }
    });
  }

  /**
   * Remembers names a 📝 correction taught (see names.correctedNames), except
   * any the campaign already has as a character, persona or NPC. Keeps the
   * most corrected (then most recent) LIMITS.vocabulary. Returns how many it
   * added or counted again.
   */
  learnWords(id, words, now = Date.now()) {
    const c = this.campaign(id);
    if (!c || !words.length) return 0;
    const taken = this.#namesExcept(c);
    const fresh = words.filter((w) => !taken.has(lower(w)) && w.length <= LIMITS.name);
    if (!fresh.length) return 0;
    this.transaction(() => {
      for (const w of fresh) {
        // A later spelling wins ("Vallacki" corrected to "Vallaki" is another row; "vallaki" to "Vallaki" the same).
        this.#q(
          `INSERT INTO vocabulary (campaign_id, word, count, last_at) VALUES (?, ?, 1, ?)
           ON CONFLICT (campaign_id, word) DO UPDATE SET word = excluded.word, count = count + 1, last_at = excluded.last_at`,
        ).run(id, w, now);
      }
      this.#q(
        `DELETE FROM vocabulary WHERE campaign_id = ? AND word NOT IN (
           SELECT word FROM vocabulary WHERE campaign_id = ? ORDER BY count DESC, last_at DESC LIMIT ?)`,
      ).run(id, id, LIMITS.vocabulary);
    });
    return fresh.length;
  }

  // -------------------------------------------------------------------------
  // Slots (conflicts are checked by the caller with schedule.findConflict)

  addSlots(id, slots) {
    const c = this.campaign(id) ?? fail('That campaign no longer exists.');
    if (c.slots.length + slots.length > LIMITS.perDropdown) {
      fail(`A campaign can have at most ${LIMITS.perDropdown} slots.`);
    }
    this.transaction(() => {
      for (const s of slots) {
        checkSlot(s);
        this.#q('INSERT INTO slots (campaign_id, weekday, start_min, duration_min, tz) VALUES (?, ?, ?, ?, ?)').run(
          id,
          s.weekday,
          s.start_min,
          s.duration_min,
          s.tz,
        );
      }
    });
  }

  removeSlot(id, slotId) {
    this.#q('DELETE FROM slots WHERE id = ? AND campaign_id = ?').run(slotId, id);
  }

  // -------------------------------------------------------------------------
  // The thread of each slot occurrence, so a rejoin or restart continues it

  occurrenceThread(campaignId, startUtc) {
    return (
      this.#q('SELECT thread_id FROM occurrence_threads WHERE campaign_id = ? AND occurrence_start_utc = ?').get(
        campaignId,
        startUtc,
      )?.thread_id ?? null
    );
  }

  setOccurrenceThread(campaignId, startUtc, threadId, now = Date.now()) {
    // Old occurrences are never looked up again.
    this.#q('DELETE FROM occurrence_threads WHERE occurrence_start_utc < ?').run(now - 14 * 86_400_000);
    this.#q(
      'INSERT OR REPLACE INTO occurrence_threads (campaign_id, occurrence_start_utc, thread_id) VALUES (?, ?, ?)',
    ).run(campaignId, startUtc, threadId);
  }
}
