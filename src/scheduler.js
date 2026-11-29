// Decides when the bot joins and leaves each campaign's voice channel, across
// every server it's in. One GPU, so sessions are scheduled like bookings:
//
// Join:  from 5 minutes before one of a campaign's slots until its end, once
//        at least the campaign's minimum number of its DM and players are in
//        its voice channel (everyone counts if it lists nobody yet), unless
//        /cuckoo stop paused it.
// Stop:  the channel stays empty for leave_after_sec; or, once a scheduled
//        session is past its own slot's end, 5 minutes after another
//        campaign's booked slot starts (only once that makes more than
//        max_sessions bookings at once). With nothing booked next it runs
//        until the channel empties.
// One server, one voice connection (Discord's rule): at the slot boundary
//        the running session ends and the booked campaign's begins, without
//        the 5 early minutes or the 5 extra ones.
// Manual /cuckoo start outside the campaign's slots doesn't count toward
//        max_sessions and isn't stopped for bookings on other servers; only a
//        booking on its own server takes over. Once it runs into one of its
//        own campaign's slots, it's that slot's scheduled session.
import { activeOccurrence, formatInstant, occurrences } from './schedule.js';
import { ScribeSession } from './session.js';
import { log } from './log.js';
import { missing, SCRIBE_NEEDS, VOICE_NEEDS } from './permissions.js';

const LEAD_MS = 5 * 60_000; // early join, and the late stop after another booking starts
const TICK_MS = 30_000;
const RETRAIN_CLEAR_MS = 15 * 60_000; // no retraining when a slot window opens this soon
const FAILED_RETRY_MS = 10 * 60_000;
const PENDING_SCRIBE_MS = 24 * 3_600_000;
const SHUTDOWN_WAIT_MS = 20_000;
const DROP_WAIT_MS = 60_000; // after an unrequested end: 1, 2, 4… minutes before rejoining
const DROP_WAIT_MAX_MS = 15 * 60_000;
const STABLE_MS = 10 * 60_000; // a session that lasted this long resets the back-off

export class Scheduler {
  constructor({ client, db, config, transcriber, onCharacterBack }) {
    this.client = client;
    this.db = db;
    this.config = config;
    this.transcriber = transcriber;
    this.onCharacterBack = onCharacterBack;
    this.sessions = new Map(); // guildId -> the server's current ScribeSession
    this.all = new Set(); // every session not yet fully ended, including ones still finishing after a handover
    this.locks = new Map(); // guildId -> Promise, so a join or handover never runs twice
    this.paused = new Map(); // campaignId -> { until: ms | null } after /cuckoo stop
    this.failed = new Map(); // campaignId -> ms: a start failed (or it dropped out); don't retry until then
    this.drops = new Map(); // campaignId -> how many times in a row it dropped out of voice
    this.leaveTimers = new Map(); // guildId -> { session, timer }
    this.pendingRetrain = new Set(); // campaign ids whose retraining was held back
    this.joining = false; // joins only once Discord is connected and the worker has its campaigns
    this.stopped = false;
    this.ticking = null;
    this.again = false;
    // Running sessions are looked after (empty channels, bookings) from the
    // start, even a manual one started while the worker is still loading.
    this.timer = setInterval(() => this.tick(), TICK_MS);
    this.timer.unref?.();
  }

  /** Allows joins: once Discord is connected and the worker has its campaigns. */
  start() {
    if (this.joining) return;
    this.joining = true;
    this.tick();
  }

  /** Re-evaluates soon (voice changes, settings edits). Coalesces bursts. */
  tick() {
    if (this.stopped) return;
    if (this.ticking) {
      this.again = true;
      return;
    }
    this.ticking = this.#tick()
      .catch((err) => log.error('scheduler:', err.message))
      .finally(() => {
        this.ticking = null;
        if (this.again) {
          this.again = false;
          this.tick();
        }
      });
  }

  /** A campaign's settings changed: forget a failed start, so a fix is tried at once. */
  changed(campaignId) {
    this.failed.delete(campaignId);
    this.drops.delete(campaignId);
    this.tick();
  }

  /** Campaigns on servers the bot is in. */
  #campaigns() {
    // Only servers the bot's host approved (see approvals.js).
    return this.db.campaigns().filter((c) => this.client.guilds.cache.has(c.guildId) && this.db.serverApproved(c.guildId));
  }

  /** Has both channels (the scribe channel confirmed with ✅). */
  static usable(c) {
    return !!(c.voiceChannelId && c.scribeChannelId);
  }

  #isPaused(c, now) {
    const p = c && this.paused.get(c.id);
    if (!p) return false;
    if (p.until !== null && now >= p.until) {
      this.paused.delete(c.id);
      return false;
    }
    return true;
  }

  /** The people in a campaign's voice channel who count toward its minimum. */
  presentCount(guild, c) {
    const ch = guild.channels.cache.get(c.voiceChannelId);
    if (!ch?.isVoiceBased()) return 0;
    const humans = ch.members.filter((m) => !m.user.bot);
    const listed = new Set([...c.dms, ...c.players.map((p) => p.userId)]);
    return listed.size ? humans.filter((m) => listed.has(m.id)).size : humans.size;
  }

  #humansIn(guild, channelId) {
    const ch = guild.channels.cache.get(channelId);
    return ch?.isVoiceBased() ? ch.members.filter((m) => !m.user.bot).size : 0;
  }

  #clearLeaveTimer(guildId) {
    const t = this.leaveTimers.get(guildId);
    if (t) clearTimeout(t.timer);
    this.leaveTimers.delete(guildId);
  }

  /** Another campaign on this server whose slot (no lead) is running now. */
  #bookedHere(guildId, exceptId, now) {
    for (const other of this.db.campaigns(guildId)) {
      if (other.id === exceptId || !Scheduler.usable(other)) continue;
      const occ = activeOccurrence(other.slots, now, 0);
      if (occ) return { campaign: other, occ };
    }
    return null;
  }

  async #tick() {
    const now = Date.now();
    const campaigns = this.#campaigns();
    const byId = new Map(campaigns.map((c) => [c.id, c]));
    // Bookings: scheduled occurrences of usable campaigns.
    const window = occurrences(
      campaigns.filter((c) => Scheduler.usable(c)),
      now - 2 * 86_400_000,
      now + LEAD_MS + 60_000,
    );

    // 1. Running sessions: deleted campaigns, their own slots, empty channels, bookings.
    for (const [guildId, s] of this.sessions) {
      if (s.ended) continue;
      const guild = this.client.guilds.cache.get(guildId);
      const c = byId.get(s.campaignId);
      if (!guild || !c) {
        this.#stop(guildId, s, 'campaign deleted');
        continue;
      }
      // A manual session that has run into one of its own slots, or a session
      // past its slot's end that has run into the campaign's next one: it is
      // that slot's session now.
      if (s.manual || !s.occurrence || now >= s.occurrence.end) {
        const occ = activeOccurrence(c.slots, now, LEAD_MS);
        if (occ && (!s.occurrence || occ.start !== s.occurrence.start)) {
          s.manual = false;
          s.occurrence = occ;
          if (s.target) this.db.setOccurrenceThread(c.id, occ.start, s.target.id);
        }
      }
      // Empty channel: leave after the grace period.
      if (this.#humansIn(guild, s.voiceChannel.id) === 0) {
        if (this.leaveTimers.get(guildId)?.session !== s) {
          this.#clearLeaveTimer(guildId);
          const timer = setTimeout(() => {
            this.leaveTimers.delete(guildId);
            if (!s.ended && this.#humansIn(guild, s.voiceChannel.id) === 0) {
              this.paused.delete(s.campaignId);
              this.#stop(guildId, s, 'voice channel empty');
            }
          }, this.config.autoLeaveGraceSec * 1000);
          this.leaveTimers.set(guildId, { session: s, timer });
        }
      } else {
        this.#clearLeaveTimer(guildId);
      }
      // Another server's booking: only scheduled sessions past their own end yield.
      if (s.manual || !s.occurrence || now < s.occurrence.end) continue;
      const others = window.filter(
        (o) => o.guildId !== guildId && o.campaignId !== s.campaignId && o.start <= now && now < o.end &&
          !this.#isPaused(byId.get(o.campaignId), now),
      );
      const starts = [...new Set(others.map((o) => o.campaignId))]
        .map((id) => Math.min(...others.filter((o) => o.campaignId === id).map((o) => o.start)))
        .sort((a, b) => a - b);
      if (starts.length >= this.config.maxSessions) {
        const tipping = starts[this.config.maxSessions - 1];
        if (now >= tipping + LEAD_MS) {
          const next = byId.get(others.find((o) => o.start === tipping)?.campaignId);
          this.#stop(guildId, s, `stopped: ${next?.name ?? 'another campaign'} is booked now`);
        }
      }
    }

    // 2. Pauses end when the slot ends or the channel empties.
    for (const [id, p] of this.paused) {
      const c = byId.get(id);
      const guild = c && this.client.guilds.cache.get(c.guildId);
      if (!c || !guild || (p.until !== null && now >= p.until) || this.#humansIn(guild, c.voiceChannelId) === 0) {
        if (!this.#liveCampaign(id)) this.paused.delete(id);
      }
    }

    if (!this.joining) return;

    // 3. Joins and same-server handovers.
    for (const c of campaigns) {
      if (!Scheduler.usable(c) || this.#liveCampaign(c.id) || this.#isPaused(c, now)) continue;
      if ((this.failed.get(c.id) ?? 0) > now) continue;
      const occ = activeOccurrence(c.slots, now, LEAD_MS);
      if (!occ) continue;
      const guild = this.client.guilds.cache.get(c.guildId);
      if (this.presentCount(guild, c) < c.minPeople) continue;
      // Same server: no early join while another campaign's slot is still running there.
      if (now < occ.start && this.#bookedHere(c.guildId, c.id, now)) continue;
      const live = this.sessions.get(c.guildId);
      if (live && !live.ended) {
        if (now < occ.start) continue;
        this.#withLock(c.guildId, () => this.#handover(guild, live, c, occ));
      } else if (!this.locks.has(c.guildId)) {
        this.#withLock(c.guildId, () => this.#start(guild, c, { occurrence: occ }));
      }
    }

    // 4. Idle: run the retraining that was held back.
    if (this.pendingRetrain.size && this.#idle(now, null)) {
      const ids = [...this.pendingRetrain];
      this.pendingRetrain.clear();
      this.transcriber.request({ type: 'retrain', campaign_ids: ids }).catch(() => {});
    }

    // 5. Scribe channels nobody confirmed with ✅ within 24 hours.
    for (const c of this.db.expiredPending(now, PENDING_SCRIBE_MS)) {
      const { channelId, messageId } = c.pending;
      const ch = await this.client.channels.fetch(channelId).catch(() => null);
      if (messageId) await ch?.messages?.delete(messageId).catch(() => {});
      this.db.clearPendingScribe(c.id, messageId);
      log.info(`scribe channel request for "${c.name}" expired (no ✅ within 24 hours)`);
    }
  }

  #liveCampaign(campaignId) {
    for (const s of this.sessions.values()) if (s.campaignId === campaignId && !s.ended) return s;
    return null;
  }

  /** No other session live (besides `except`), and no slot window opens within 15 minutes. */
  #idle(now, except) {
    for (const s of this.sessions.values()) if (s !== except && !s.ended) return false;
    const soon = occurrences(
      this.#campaigns().filter((c) => Scheduler.usable(c)),
      now,
      now + RETRAIN_CLEAR_MS + LEAD_MS,
    ).filter((o) => o.start - LEAD_MS > now); // windows not open yet; a slot nobody came to doesn't count
    return soon.length === 0;
  }

  /** For a session that's ending: may the worker retrain right away? Else it's held for when Cuckoo is idle. */
  retrainNow(session) {
    const ok = this.#idle(Date.now(), session);
    if (!ok) this.pendingRetrain.add(session.campaignId);
    return ok;
  }

  #withLock(guildId, fn) {
    if (this.locks.has(guildId)) return this.locks.get(guildId);
    const p = Promise.resolve()
      .then(fn)
      .catch((err) => log.error('session start failed:', err.message))
      .finally(() => this.locks.delete(guildId));
    this.locks.set(guildId, p);
    return p;
  }

  async #handover(guild, live, c, occ) {
    log.info(`handing ${guild.name} over to "${c.name}"`);
    await new Promise((resolve) => this.#stop(guild.id, live, `stopped: ${c.name} is booked now`, resolve));
    await this.#start(guild, c, { occurrence: occ });
  }

  /** Stops a session; `onVoiceClosed` fires once the server's voice connection is free. */
  #stop(guildId, s, reason, onVoiceClosed, maxWaitMs = Infinity) {
    if (this.leaveTimers.get(guildId)?.session === s) this.#clearLeaveTimer(guildId);
    return s.stop(reason, { maxWaitMs, onVoiceClosed });
  }

  #retryAt(occurrence) {
    const soon = Date.now() + FAILED_RETRY_MS;
    return occurrence ? Math.min(occurrence.end, soon) : soon;
  }

  async #start(guild, c, { occurrence = null, manual = false } = {}) {
    const voiceChannel = await guild.channels.fetch(c.voiceChannelId).catch(() => null);
    const scribeChannel = await guild.channels.fetch(c.scribeChannelId).catch(() => null);
    const me = guild.members.me;
    let problem = '';
    if (!voiceChannel?.isVoiceBased()) problem = 'its voice channel is gone';
    else if (!scribeChannel?.isTextBased() || scribeChannel.isVoiceBased()) problem = 'its scribe channel is gone';
    else {
      const lacks = [
        ...missing(voiceChannel, me, VOICE_NEEDS).map((p) => `${p} in #${voiceChannel.name}`),
        ...missing(scribeChannel, me, SCRIBE_NEEDS).map((p) => `${p} in #${scribeChannel.name}`),
      ];
      if (lacks.length) problem = `the bot lacks ${lacks.join(', ')}`;
    }
    if (problem) {
      this.failed.set(c.id, this.#retryAt(occurrence));
      throw new Error(`can't start "${c.name}" on ${guild.name}: ${problem}`);
    }
    const s = new ScribeSession({
      guild,
      voiceChannel,
      scribeChannel,
      transcriber: this.transcriber,
      config: this.config,
      db: this.db,
      campaignId: c.id,
      occurrence,
      manual,
      onCharacterBack: (userId, name) => this.onCharacterBack(c.id, userId, name),
      retrainNow: (ended) => this.retrainNow(ended),
      onEnded: (ended) => {
        this.all.delete(ended);
        // Dropped out of voice (or a moderator disconnected it, or the thread
        // became unusable): wait before rejoining, longer each time it repeats.
        if (ended.dropped) {
          const lasted = ended.startedAt ? Date.now() - ended.startedAt : 0;
          const n = lasted > STABLE_MS ? 1 : (this.drops.get(c.id) ?? 0) + 1;
          this.drops.set(c.id, n);
          const wait = Math.min(DROP_WAIT_MS * 2 ** (n - 1), DROP_WAIT_MAX_MS);
          this.failed.set(c.id, Date.now() + wait);
          log.info(`"${c.name}" dropped out (${n}x); Cuckoo rejoins in ${Math.round(wait / 60_000)} min at the earliest`);
        }
        if (this.leaveTimers.get(guild.id)?.session === ended) this.#clearLeaveTimer(guild.id);
        if (this.sessions.get(guild.id) === ended) this.sessions.delete(guild.id);
        this.tick();
      },
    });
    this.sessions.set(guild.id, s);
    this.all.add(s);
    try {
      await s.start();
    } catch (err) {
      this.all.delete(s);
      if (this.sessions.get(guild.id) === s) this.sessions.delete(guild.id);
      if (!s.ended) this.failed.set(c.id, this.#retryAt(occurrence)); // not just stopped while joining
      throw err;
    }
    log.info(
      `"${c.name}" on ${guild.name}: ${manual ? 'manual session' : `slot until ${formatInstant(occurrence.end, this.config.timezone)}`}`,
    );
    return s;
  }

  // -------------------------------------------------------------------------
  // Commands

  /** The live session on a server, if any. */
  live(guildId) {
    const s = this.sessions.get(guildId);
    return s && !s.ended ? s : null;
  }

  /**
   * /cuckoo start for campaign `c`. Inside one of its slots (or its 5-minute
   * lead) it's the scheduled session; outside, a manual one. Resolves { ok, message }.
   */
  async startManual(guild, c) {
    const now = Date.now();
    if (!Scheduler.usable(c)) {
      return { ok: false, message: `"${c.name}" needs a voice channel and a confirmed scribe channel first (/cuckoo setup).` };
    }
    const live = this.live(guild.id);
    if (live?.campaignId === c.id) return { ok: false, message: `Already transcribing "${c.name}".` };
    const booked = this.#bookedHere(guild.id, c.id, now);
    if (booked) {
      return {
        ok: false,
        message: `"${booked.campaign.name}" is booked here until ${formatInstant(booked.occ.end, this.config.timezone)} (<t:${Math.floor(booked.occ.end / 1000)}:t>).`,
      };
    }
    if (live) {
      return { ok: false, message: `Cuckoo is transcribing "${this.db.campaign(live.campaignId)?.name}" here. \`/cuckoo stop\` it first.` };
    }
    if (this.locks.has(guild.id)) return { ok: false, message: 'Cuckoo is joining a voice channel here right now; try again in a moment.' };
    this.paused.delete(c.id);
    this.failed.delete(c.id);
    this.drops.delete(c.id);
    const occurrence = activeOccurrence(c.slots, now, LEAD_MS);
    await this.#withLock(guild.id, () => this.#start(guild, c, { occurrence, manual: !occurrence }));
    const s = this.live(guild.id);
    if (!s || s.campaignId !== c.id) {
      return { ok: false, message: `Couldn't start "${c.name}". The bot's log says why; check its channel permissions.` };
    }
    return { ok: true, message: `Transcribing <#${c.voiceChannelId}> into <#${c.scribeChannelId}>.` };
  }

  /** /cuckoo stop: stops this server's session and pauses its campaign until the slot ends or the channel empties. */
  async stopCommand(guildId, by) {
    const s = this.live(guildId);
    if (!s) return false;
    const now = Date.now();
    const c = this.db.campaign(s.campaignId);
    let until = (c && activeOccurrence(c.slots, now, 0)?.end) ?? s.occurrence?.end ?? null;
    if (until !== null && until <= now) until = null; // past its slot: paused until the channel empties
    this.paused.set(s.campaignId, { until });
    await this.#stop(guildId, s, `stopped by ${by}`);
    return true;
  }

  /** Shutdown: closes every session, waiting at most 20 seconds in all for queued lines. */
  async stopAll(reason) {
    this.stopped = true;
    clearInterval(this.timer);
    const ends = [...this.all].map((s) => s.stop(reason, { maxWaitMs: SHUTDOWN_WAIT_MS }));
    await Promise.race([Promise.all(ends), new Promise((r) => setTimeout(r, SHUTDOWN_WAIT_MS))]);
  }
}
