import {
  joinVoiceChannel,
  entersState,
  VoiceConnectionStatus,
} from '@discordjs/voice';
import { escapeMarkdown, ThreadAutoArchiveDuration } from 'discord.js';
import { UserCapture } from './userCapture.js';
import { ChannelPoster } from './poster.js';
import { log } from './log.js';

const TICK_MS = 100;
const PROMPT_CONTEXT_CHARS = 200;

/**
 * One recording session: the bot sits in a voice channel, captures every
 * speaker separately, and posts "**Name:** text" lines to the scribe channel
 * (or a per-session thread under a header message).
 */
export class ScribeSession {
  constructor({ guild, voiceChannel, scribeChannel, transcriber, config, onEnded }) {
    this.guild = guild;
    this.voiceChannel = voiceChannel;
    this.scribeChannel = scribeChannel;
    this.transcriber = transcriber;
    this.config = config;
    this.onEnded = onEnded;

    this.connection = null;
    this.captures = new Map(); // userId -> UserCapture
    this.ignored = new Set(); // bot accounts heard in voice: never captured
    this.checking = new Set(); // userIds being looked up
    this.names = new Map(); // userId -> Promise<string>
    this.lastText = new Map(); // userId -> recent text, used as Whisper context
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
    const { thread, resumed } = await this.#openDayThread();
    this.target = thread;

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

    this.startedAt = Date.now();
    this.sessionId = this.startedAt; // shared with the worker's learning store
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
    this.transcriber.request({ type: 'session_start', session_id: this.sessionId }).catch(() => {});
    this.poster = new ChannelPoster(thread, {
      onSent: (messageId, utteranceIds) => {
        // Only single-line messages are linked, so a reaction always means one line.
        if (utteranceIds.length !== 1) return;
        this.transcriber
          .request({ type: 'link', utterance_id: utteranceIds[0], message_id: messageId })
          .catch(() => {});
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
        this.stop('voice connection lost');
      }
    });
    connection.on(VoiceConnectionStatus.Ready, () => {
      // After a reconnect, drop old receive streams so speakers re-subscribe.
      if (this.ended) return;
      for (const capture of this.captures.values()) capture.destroy();
      this.captures.clear();
    });
    connection.on(VoiceConnectionStatus.Destroyed, () => this.stop('disconnected from voice'));

    log.info(`session started in #${this.voiceChannel.name}`);
  }

  /**
   * Finds today's "Session YYYY-MM-DD" thread in the scribe channel (date in
   * SCRIBE_TIMEZONE), reopening it if Discord has archived it, or creates it.
   * Leaving and rejoining on the same day continues in the same thread.
   */
  async #openDayThread() {
    const day = new Intl.DateTimeFormat('en-CA', {
      timeZone: this.config.timezone,
      year: 'numeric',
      month: '2-digit',
      day: '2-digit',
    }).format(new Date()); // en-CA formats as YYYY-MM-DD
    const name = `Session ${day}`;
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
      parts.push(`${await this.#displayName(userId)} ${s.packets} pkts/${s.utterances} utt${extra ? ` (${extra})` : ''}`);
      capture.stats = { packets: 0, encrypted: 0, decodeErrors: 0, utterances: 0 };
    }
    if (parts.length) log.info(`audio last 60s: ${parts.join('; ')}; transcriber queue ${this.transcriber.queueLength}`);
  }

  #displayName(userId) {
    if (!this.names.has(userId)) {
      const mapped = this.config.playerMap.get(userId);
      if (mapped) {
        this.names.set(userId, Promise.resolve(mapped));
        return this.names.get(userId);
      }
      // Not the DM or in [players] (e.g. a guest): fall back to their Discord name.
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

  #onUtterance({ userId, pcm, startedAt, endedAt }) {
    const audioSec = ((endedAt - startedAt) / 1000).toFixed(1);
    const prompt = [this.config.whisperPrompt, this.lastText.get(userId)].filter(Boolean).join(' ');
    const job = this.transcriber.transcribe(pcm, {
      prompt,
      user_id: userId,
      session_id: this.sessionId,
      started_at: startedAt,
      ended_at: endedAt,
    });
    const name = this.#displayName(userId);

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
      const who = await name;
      if (!text) {
        log.info(`[line] ${who}: ${audioSec}s audio -> (no speech)`);
        return;
      }
      this.utterances++;
      this.lastText.set(userId, text.slice(-PROMPT_CONTEXT_CHARS));
      const tags = [
        result.intent && `${result.intent}/${result.intent_source}`,
        result.voice && (result.voice_name ? `voice:${result.voice_name}` : 'voice'),
      ]
        .filter(Boolean)
        .join(' ');
      log.info(
        `[line] ${who}: ${audioSec}s audio -> ${text.length} chars in ${result.seconds}s` +
          ` (+${result.learn_seconds ?? 0}s learning)${tags ? ` [${tags}]` : ''}`,
      );
      const icon = (result.intent === 'ic' ? '🎭 ' : result.intent === 'ooc' ? '💬 ' : '') + (result.voice ? '🗣️ ' : '');
      // A learned character voice: who's speaking it first, then the character.
      const speaker = result.voice_name
        ? `*(${escapeMarkdown(who)})* **${escapeMarkdown(result.voice_name)}:**`
        : `**${escapeMarkdown(who)}:**`;
      this.poster.add(`${icon}${speaker} ${escapeMarkdown(text)}`, result.utterance_id ?? null);
    });
  }

  get speakerCount() {
    return this.names.size;
  }

  /** Flushes buffered speech, waits for pending transcriptions, posts a footer. */
  stop(reason = 'stopped') {
    if (this.endPromise) return this.endPromise;
    this.ended = true;
    this.endPromise = (async () => {
      clearInterval(this.ticker);
      clearInterval(this.reporter);
      for (const capture of this.captures.values()) capture.destroy();
      this.captures.clear();
      if (this.connection && this.connection.state.status !== VoiceConnectionStatus.Destroyed) {
        this.connection.destroy();
      }

      await this.postChain;
      if (this.sessionId) {
        // Retrains intent + re-clusters voices with this session's data.
        this.transcriber.request({ type: 'session_end', session_id: this.sessionId }).catch(() => {});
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
      this.onEnded?.(this);
    })();
    return this.endPromise;
  }
}
