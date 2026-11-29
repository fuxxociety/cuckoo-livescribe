// settings.db: everything set from Discord with /cuckoo setup (campaigns,
// their people, names and slots, appointed admins). Node is its only writer;
// the Python worker never reads it, because Node sends it each campaign's
// details instead.
import fs from 'node:fs';
import path from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { checkSlot } from './schedule.js';

export const LIMITS = {
  campaignName: 40,
  name: 32, // characters, personas, NPCs
  prompt: 300,
  personasPerPlayer: 10,
  npcs: 100,
  perDropdown: 25, // campaigns per server, slots per campaign, players per campaign
};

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
  dm_user_id         TEXT,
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
CREATE TABLE IF NOT EXISTS players (
  campaign_id INTEGER NOT NULL REFERENCES campaigns (id) ON DELETE CASCADE,
  user_id     TEXT NOT NULL,
  character   TEXT CHECK (character IS NULL OR length(character) BETWEEN 1 AND ${LIMITS.name}),
  added_at    INTEGER NOT NULL,   -- a returning character is only recognised from lines after this
  PRIMARY KEY (campaign_id, user_id)
);
CREATE TABLE IF NOT EXISTS personas (
  id          INTEGER PRIMARY KEY,
  campaign_id INTEGER NOT NULL REFERENCES campaigns (id) ON DELETE CASCADE,
  owner_id    TEXT,             -- NULL: an NPC
  name        TEXT NOT NULL CHECK (length(name) BETWEEN 1 AND ${LIMITS.name})
);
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

export class SettingsDb {
  constructor(file = path.join(process.env.CUCKOO_DATA_DIR || path.resolve('data'), 'settings.db')) {
    fs.mkdirSync(path.dirname(file), { recursive: true });
    this.file = file;
    this.db = new DatabaseSync(file);
    this.db.exec('PRAGMA journal_mode = WAL; PRAGMA foreign_keys = ON; PRAGMA busy_timeout = 5000;');
    this.db.exec(SCHEMA);
    this.statements = new Map();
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
      dmUserId: r.dm_user_id,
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

  /** Sets the DM (or null). The DM can't also be a player. */
  setDm(id, userId) {
    if (userId && this.#q('SELECT 1 FROM players WHERE campaign_id = ? AND user_id = ?').get(id, userId)) {
      fail('That person is a player in this campaign. Remove them as a player first.');
    }
    this.#q('UPDATE campaigns SET dm_user_id = ? WHERE id = ?').run(userId, id);
  }

  /**
   * Replaces the player list. Players who stay keep their character and
   * personas. A dropped player's character and personas are retired, not
   * deleted, and aren't given back when they're re-added (see restore below).
   * Their learned voices stay with the worker either way.
   */
  setPlayers(id, userIds, now = Date.now()) {
    const c = this.campaign(id) ?? fail('That campaign no longer exists.');
    const want = [...new Set(userIds)];
    if (want.length > LIMITS.perDropdown) fail(`A campaign can have at most ${LIMITS.perDropdown} players.`);
    if (c.dmUserId && want.includes(c.dmUserId)) fail('The DM can\'t also be a player.');
    const keep = new Set(want);
    this.transaction(() => {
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

  /** Every name in the campaign except those owned by `exceptOwner` ('npc' for the NPC list). */
  #namesExcept(c, { owner = undefined, character = undefined } = {}) {
    const taken = new Map(); // lower-case name -> what it is
    for (const p of c.players) {
      if (p.character && p.userId !== character) taken.set(lower(p.character), `a character`);
    }
    for (const p of c.personas) {
      if (p.ownerId !== owner) taken.set(lower(p.name), 'a persona');
    }
    if (owner !== null) for (const n of c.npcs) taken.set(lower(n), 'an NPC');
    return taken;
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
    const mine = new Set(c.personas.filter((p) => p.ownerId === userId).map((p) => lower(p.name)));
    const personas = [];
    const skipped = [];
    for (const x of c.retired) {
      if (x.userId !== userId || x.kind !== 'persona' || mine.has(lower(x.name))) continue;
      if (taken.has(lower(x.name)) || lower(x.name) === lower(character)) skipped.push(x.name);
      else if (mine.size + personas.length < LIMITS.personasPerPlayer) personas.push(x.name);
      else skipped.push(x.name);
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
    const taken = this.#namesExcept(c, { owner: ownerId });
    for (const n of clean) {
      if (own && lower(n) === lower(own)) fail(`"${n}" is already this player's character.`);
      const what = taken.get(lower(n));
      if (what) fail(`"${n}" is already ${what} in this campaign.`);
    }
    this.#replaceNames(id, ownerId, clean);
  }

  /** Adds one persona (a voice renamed to a new name). Returns false if it's already theirs. */
  addPersona(id, ownerId, name) {
    const c = this.campaign(id) ?? fail('That campaign no longer exists.');
    const mine = c.personas.filter((p) => p.ownerId === ownerId).map((p) => p.name);
    if (mine.some((n) => lower(n) === lower(name))) return false;
    this.setPersonas(id, ownerId, [...mine, name]);
    return true;
  }

  /** Replaces the NPC list (DM and admins only). */
  setNpcs(id, names) {
    const c = this.campaign(id) ?? fail('That campaign no longer exists.');
    const clean = this.#cleanList(names, 'NPC name');
    if (clean.length > LIMITS.npcs) fail(`A campaign can have at most ${LIMITS.npcs} NPC names.`);
    const taken = this.#namesExcept(c, { owner: null });
    for (const n of clean) {
      const what = taken.get(lower(n));
      if (what) fail(`"${n}" is already ${what} in this campaign.`);
    }
    this.#replaceNames(id, null, clean);
  }

  #cleanList(names, what) {
    const out = [];
    const seen = new Set();
    for (const raw of names) {
      if (!String(raw ?? '').trim()) continue;
      const n = cleanName(raw, what);
      if (seen.has(lower(n))) continue; // a repeat in the same list
      seen.add(lower(n));
      out.push(n);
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
