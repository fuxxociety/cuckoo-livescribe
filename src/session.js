import {
  joinVoiceChannel,
  entersState,
  VoiceConnectionStatus,
} from '@discordjs/voice';
import { escapeMarkdown, ThreadAutoArchiveDuration } from 'discord.js';
import { UserCapture } from './userCapture.js';
import { ChannelPoster } from './poster.js';
import { buildPrompt, PROMPT_CONTEXT_CHARS, speakerLabel } from './names.js';
import { threadName } from './schedule.js';
import { log } from './log.js';

const TICK_MS = 100;
let lastSessionId = 0;

/**
 * One recording session of one campaign: the bot sits in the campaign's voice
 * channel, captures every speaker separately, and posts "**Name:** text" lines
 * to a "Session YYYY-MM-DD" thread in the campaign's scribe channel.
 *
 *   occurrence: the slot occurrence it belongs to ({ start, end }), or null
 *               for a manual session outside the campaign's slots
 *   manual:     started with /cuckoo start (outside the scheduler)
 *   onCharacterBack(userId, name): the worker heard a returning player's old
 *               character; resolves true if it was restored
 *   retrainNow(): whether the worker may retrain right after this session
 */
export class ScribeSession {
  constructor({
    guild, voiceChannel, scribeChannel, transcriber, config, db, campaignId, occurrence = null, manual = false,
    onEnded, onCharacterBack, retrainNow,
  }) {
    this.guild = guild;
    this.voiceChannel = voiceChannel;
    this.scribeChannel = scribeChannel;
    this.transcriber = transcriber;
    this.config = config;
    this.db = db;
    this.campaignId = campaignId;
    this.occurrence = occurrence;
    this.manual = manual;
    this.onEnded = onEnded;
    this.onCharacterBack = onCharacterBack;
    this.retrainNow = retrainNow;

    this.connection = null;
    this.captures = new Map(); // userId -> UserCapture
    this.ignored = new Set(); // bot accounts heard in voice: never captured
    this.checking = new Set(); // userIds being looked up
    this.names = new Map(); // userId -> Promise<string>, Discord display names
    this.speakers = new Set(); // userIds heard, for the footer
    this.lastText = new Map(); // userId -> recent text, used as Whisper context (kept people only)
    this.campaignCache = null;
    this.postChain = Promise.resolve();
    this.poster = null;
    this.target = null;
    this.ticker = null;
    this.startedAt = 0;
    this.utterances = 0;
    this.failures = 0;
    this.ended = false;
    this.endPromise = null;
  }

  async start() {
    // Open the transcript thread before joining voice, so a permission problem
    // never leaves the bot sitting in voice without recording.
    const { thread, resumed } = await this.#openThread();
    this.target = thread;
    this.#checkNotStopped(null);

    const connection = joinVoiceChannel({
      channelId: this.voiceChannel.id,
      guildId: this.guild.id,
      adapterCreator: this.guild.voiceAdapterCreator,
      selfDeaf: false, // must be undeafened to receive audio
      selfMute: true,
    });
    this.connection = connection;

    try {
      await entersState(connection, VoiceConnectionStatus.Ready, 30_000);
    } catch (err) {
      connection.destroy();
      throw new Error(`could not connect to voice channel ${this.voiceChannel.name}: ${err.message}`);
    }
    this.#checkNotStopped(connection);

    this.startedAt = Date.now();
    // Shared with the worker's learning store; unique even if two servers start in the same millisecond.
    this.sessionId = lastSessionId = Math.max(this.startedAt, lastSessionId + 1);
    const unix = Math.floor(this.startedAt / 1000);
    try {
      await thread.send({
        content:
          `📜 **Session ${resumed ? 'resumed' : 'started'}** <t:${unix}:t> in <#${this.voiceChannel.id}>\n` +
          '-# 🎭 in character · 💬 out of character · 🗣️ putting on a voice, shown as the character once Cuckoo learns who it is. ' +
          'React 🎭 or 💬 on a line to teach Cuckoo.',
        allowedMentions: { parse: [] },
      });
    } catch (err) {
      connection.destroy();
      throw err;
    }
    this.#checkNotStopped(connection);
    this.transcriber
      .request({ type: 'session_start', session_id: this.sessionId, campaign_id: this.campaignId })
      .catch(() => {});
    this.poster = new ChannelPoster(thread, {
      onLost: (reason) => {
        this.dropped = true;
        this.stop(reason);
      },
      onSent: (messageId, utteranceIds) => {
        // Every line is linked to its message, packed ones too: ❌/📝 work per
        // line there, while 🎭/💬 and 🏷️ refuse a message with several lines.
        for (const id of utteranceIds) {
          this.transcriber.request({ type: 'link', utterance_id: id, message_id: messageId }).catch(() => {});
        }
      },
    });

    connection.receiver.speaking.on('start', (userId) => this.#ensureCapture(userId));

    // DAVE (E2EE) handshake messages, rate-limited: these show whether
    // decryption is set up when packets arrive still encrypted.
    let daveLogBudget = 0;
    let daveLogWindow = 0;
    connection.on('debug', (msg) => {
      if (!/dave|transition|decrypt|epoch|mls/i.test(msg)) return;
      const now = Date.now();
      if (now - daveLogWindow > 60_000) {
        daveLogWindow = now;
        daveLogBudget = 20;
      }
      if (daveLogBudget-- > 0) log.info(`[voice] ${msg}`);
    });

    this.reporter = setInterval(() => this.#report(), 60_000);
    this.ticker = setInterval(() => {
      const now = Date.now();
      for (const [userId, capture] of this.captures) {
        capture.tick(now);
        if (capture.closed) this.captures.delete(userId); // re-subscribed on next speech
      }
    }, TICK_MS);

    connection.on(VoiceConnectionStatus.Disconnected, async () => {
      try {
        // Moved between channels or a brief network drop: Discord reconnects us.
        await Promise.race([
          entersState(connection, VoiceConnectionStatus.Signalling, 5_000),
          entersState(connection, VoiceConnectionStatus.Connecting, 5_000),
        ]);
      } catch {
        this.dropped = true; // not asked for: the scheduler waits a while before rejoining
        this.stop('voice connection lost');
      }
    });
    connection.on(VoiceConnectionStatus.Ready, () => {
      // After a reconnect, drop old receive streams so speakers re-subscribe.
      if (this.ended) return;
      for (const capture of this.captures.values()) capture.destroy();
      this.captures.clear();
    });
    connection.on(VoiceConnectionStatus.Destroyed, () => {
      if (this.ended) return; // stop() itself destroys it: not a second stop
      this.dropped = true;
      this.stop('disconnected from voice');
    });

    log.info(`session started: ${this.campaign.name} in #${this.voiceChannel.name}${this.manual ? ' (manual)' : ''}`);
  }

  /** Stopped (e.g. /cuckoo stop) while still joining: leave voice instead of carrying on. */
  #checkNotStopped(connection) {
    if (!this.ended) return;
    if (connection && connection.state.status !== VoiceConnectionStatus.Destroyed) connection.destroy();
    throw new Error('stopped while joining');
  }

  /** The campaign as it is now (it can be edited mid-session); the last known copy if it was deleted. */
  get campaign() {
    const c = this.db.campaign(this.campaignId);
    if (c) this.campaignCache = c;
    return this.campaignCache;
  }

  /**
   * The thread for this session: the one this slot occurrence already used
   * (after the channel emptied, or a restart), else the "Session YYYY-MM-DD"
   * thread of that date (the occurrence's start, or today, in the instance
   * zone), reopened if Discord archived it, else a new one.
   */
  async #openThread() {
    const occ = this.occurrence;
    const threads = this.scribeChannel.threads;
    if (occ) {
      const id = this.db.occurrenceThread(this.campaignId, occ.start);
      const known = id && (await threads.fetch(id).catch(() => null));
      if (known && known.parentId === this.scribeChannel.id && !known.locked) {
        if (known.archived) await known.setArchived(false, 'Cuckoo session resumed').catch(() => {});
        log.info(`continuing in this slot's thread "${known.name}"`);
        return { thread: known, resumed: true };
      }
    }
    const result = await this.#dayThread(threadName(occ ? occ.start : Date.now(), this.config.timezone));
    if (occ) this.db.setOccurrenceThread(this.campaignId, occ.start, result.thread.id);
    return result;
  }

  /** Finds the scribe channel's thread called `name`, reopening it if archived, or creates it. */
  async #dayThread(name) {
    const threads = this.scribeChannel.threads;
    const usable = (t) => t.parentId === this.scribeChannel.id && t.name === name && !t.locked;

    let thread = (await threads.fetchActive()).threads.find(usable);
    if (!thread) {
      thread = (await threads.fetchArchived({ type: 'public', limit: 100 })).threads.find(usable);
      if (thread) {
        try {
          await thread.setArchived(false, 'Cuckoo session resumed');
        } catch (err) {
          // Not fatal: posting into an unlocked archived thread also reopens it.
          log.warn(`could not unarchive thread "${name}":`, err.message);
        }
      }
    }
    if (thread) {
      log.info(`continuing in existing thread "${name}"`);
      return { thread, resumed: true };
    }

    thread = await threads.create({
      name,
      autoArchiveDuration: ThreadAutoArchiveDuration.OneDay,
      reason: 'Cuckoo session transcript',
    });
    log.info(`created thread "${name}"`);
    return { thread, resumed: false };
  }

  /**
   * Starts capturing a speaker, unless they're a bot account (music,
   * soundboard, other recorders): only real users are transcribed or learned
   * from. Discord flags every bot account, so no ignore list is needed.
   */
  #ensureCapture(userId) {
    if (this.ended || this.captures.has(userId) || this.ignored.has(userId) || this.checking.has(userId)) return;
    if (userId === this.guild.client.user.id) return;

    const known = this.guild.members.cache.get(userId)?.user ?? this.guild.client.users.cache.get(userId);
    if (known) {
      if (known.bot) this.#ignore(known);
      else this.#startCapture(userId);
      return;
    }
    // Not cached yet (rare: voice members are normally cached): look it up once.
    this.checking.add(userId);
    this.guild.client.users
      .fetch(userId)
      .then((user) => (user.bot ? this.#ignore(user) : this.#startCapture(userId)))
      .catch(() => this.#startCapture(userId)) // can't tell: treat as a person
      .finally(() => this.checking.delete(userId));
  }

  #ignore(user) {
    this.ignored.add(user.id);
    log.info(`ignoring bot account ${user.username} in voice (bots are never transcribed)`);
  }

  #startCapture(userId) {
    if (this.ended || this.captures.has(userId)) return;
    this.captures.set(
      userId,
      new UserCapture({
        userId,
        receiver: this.connection.receiver,
        silenceMs: this.config.silenceMs,
        maxUtteranceSec: this.config.maxUtteranceSec,
        minUtteranceMs: this.config.minUtteranceMs,
        onUtterance: (u) => this.#onUtterance(u),
      }),
    );
  }

  /** Logs one line per speaker heard in the last minute, then resets counters. */
  async #report() {
    const parts = [];
    for (const [userId, capture] of this.captures) {
      const s = capture.stats;
      if (s.packets === 0) continue;
      const extra = [s.encrypted && `${s.encrypted} still-encrypted`, s.decodeErrors && `${s.decodeErrors} bad`]
        .filter(Boolean)
        .join(', ');
      const { label, retain } = await this.#speaker(userId);
      parts.push(`${retain ? label : 'guest'} ${s.packets} pkts/${s.utterances} utt${extra ? ` (${extra})` : ''}`);
      capture.stats = { packets: 0, encrypted: 0, decodeErrors: 0, utterances: 0 };
    }
    if (parts.length) log.info(`audio last 60s: ${parts.join('; ')}; transcriber queue ${this.transcriber.queueLength}`);
  }

  #displayName(userId) {
    if (!this.names.has(userId)) {
      this.names.set(
        userId,
        this.guild.members
          .fetch(userId)
          .then((m) => m.displayName)
          .catch(() => `User ${userId}`),
      );
    }
    return this.names.get(userId);
  }

  /**
   * How a speaker shows in this campaign's transcript, worked out per line so
   * someone added as a player (or given a character) mid-session counts from
   * their next line: { label, retain }. Guests aren't stored or learned from.
   */
  async #speaker(userId) {
    const display = await this.#displayName(userId);
    const campaign = this.campaign;
    return speakerLabel(campaign, userId, display, this.db.isAppointedAdmin(this.guild.id, userId));
  }

  #onUtterance({ userId, pcm, startedAt, endedAt }) {
    const audioSec = ((endedAt - startedAt) / 1000).toFixed(1);
    const campaign = this.campaign;
    const speaker = this.#speaker(userId);
    const job = speaker.then(({ retain }) =>
      this.transcriber.transcribe(pcm, {
        prompt: buildPrompt(campaign, retain ? this.lastText.get(userId) : ''),
        user_id: userId,
        campaign_id: this.campaignId,
        retain,
        session_id: this.sessionId,
        started_at: startedAt,
        ended_at: endedAt,
      }),
    );
    this.speakers.add(userId);

    // Chain posts so lines appear in the order utterances ended.
    this.postChain = this.postChain.then(async () => {
      let result;
      try {
        result = await job;
      } catch (err) {
        if (++this.failures <= 5) log.error('transcription failed:', err.message);
        return;
      }
      const text = result.text?.trim();
      const { label: who, retain } = await speaker;
      const logName = retain ? who : 'guest';
      if (!text) {
        log.info(`[line] ${logName}: ${audioSec}s audio -> (no speech)`);
        return;
      }
      this.utterances++;
      if (retain) this.lastText.set(userId, text.slice(-PROMPT_CONTEXT_CHARS));
      const tags = [
        result.intent && `${result.intent}/${result.intent_source}`,
        result.voice && (result.voice_name ? `voice:${result.voice_name}` : 'voice'),
      ]
        .filter(Boolean)
        .join(' ');
      log.info(
        `[line] ${logName}: ${audioSec}s audio -> ${text.length} chars in ${result.seconds}s` +
          ` (+${result.learn_seconds ?? 0}s learning)${tags ? ` [${tags}]` : ''}`,
      );
      const icon = (result.intent === 'ic' ? '🎭 ' : result.intent === 'ooc' ? '💬 ' : '') + (result.voice ? '🗣️ ' : '');
      // A learned character voice: who's speaking it first, then the character.
      const label = result.voice_name
        ? `*(${escapeMarkdown(who)})* **${escapeMarkdown(result.voice_name)}:**`
        : `**${escapeMarkdown(who)}:**`;
      this.poster.add(`${icon}${label} ${escapeMarkdown(text)}`, result.utterance_id ?? null);

      // The table keeps calling a returning player by their old character.
      if (result.character_back && this.onCharacterBack) {
        const back = result.character_back;
        const display = await this.#displayName(userId);
        const restored = await Promise.resolve()
          .then(() => this.onCharacterBack(userId, back))
          .catch(() => false);
        if (restored) {
          this.poster.add(
            `-# ${escapeMarkdown(back)} is back: ${escapeMarkdown(display)}'s lines show as ` +
              `${escapeMarkdown(back)} from now on. Change it in /cuckoo setup.`,
            null,
          );
        }
      }
    }).catch((err) => {
      // One line going wrong must never hold up the lines after it.
      log.error('posting a line failed:', err.message);
    });
  }

  get speakerCount() {
    return this.speakers.size;
  }

  /**
   * Leaves voice at once, then waits for pending transcriptions (at most
   * `maxWaitMs`, e.g. on shutdown) and posts a footer. `onVoiceClosed` fires
   * as soon as the voice connection is gone, so the server can be handed to
   * the next campaign while this one's last lines are still finishing.
   */
  stop(reason = 'stopped', { maxWaitMs = Infinity, onVoiceClosed } = {}) {
    if (this.endPromise) {
      onVoiceClosed?.();
      return this.endPromise;
    }
    this.ended = true;
    // Assigned before anything below runs: destroying the connection fires
    // its listeners synchronously, and they must find this stop in progress.
    let finish;
    this.endPromise = new Promise((resolve) => (finish = resolve));
    const body = async () => {
      clearInterval(this.ticker);
      clearInterval(this.reporter);
      for (const capture of this.captures.values()) capture.destroy();
      this.captures.clear();
      if (this.connection && this.connection.state.status !== VoiceConnectionStatus.Destroyed) {
        this.connection.destroy();
      }
      this.voiceClosed = true;
      onVoiceClosed?.();

      await (Number.isFinite(maxWaitMs)
        ? Promise.race([this.postChain, new Promise((r) => setTimeout(r, maxWaitMs))])
        : this.postChain);
      if (this.sessionId) {
        // Retrains intent + re-clusters voices with this session's data.
        this.transcriber
          .request({
            type: 'session_end',
            session_id: this.sessionId,
            campaign_id: this.campaignId,
            retrain_now: this.retrainNow ? this.retrainNow(this) : true,
          })
          .catch(() => {});
      }
      if (this.poster) {
        await this.poster.close();
        const minutes = Math.round((Date.now() - this.startedAt) / 60000);
        try {
          await this.target.send({
            content: `🛑 **Session ended** (${reason}) after ${minutes} min, ${this.utterances} lines from ${this.speakerCount} speakers.`,
            allowedMentions: { parse: [] },
          });
        } catch (err) {
          log.error('failed to post session footer:', err.message);
        }
      }
      log.info(`session ended: ${reason}`);
    };
    body()
      .catch((err) => log.error('error while ending the session:', err.message))
      .finally(() => {
        this.onEnded?.(this);
        finish();
      });
    return this.endPromise;
  }
}
