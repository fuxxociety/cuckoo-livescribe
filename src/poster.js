import { log } from './log.js';

const MAX_MESSAGE = 1900; // Discord's limit is 2000; leave headroom
const TICK_MS = 300;
const WINDOW_MS = 5000;
const MAX_PER_WINDOW = 4; // Discord allows ~5 messages / 5 s per channel; keep one spare
const BURST = 4; // this many queued lines at once -> pack them into one message
// Errors that mean the thread can't be posted to any more: Unknown Channel,
// Missing Access, Missing Permissions, thread archived, thread locked.
const FATAL_CODES = new Set([10003, 50001, 50013, 50083, 160005]);

/**
 * Posts transcript lines to a thread, normally one line per message so 🎭/💬
 * reactions refer to exactly one line. Only during a real burst (backlog
 * building up against the rate limit) are queued lines packed into a single
 * message. 🎭/💬 and 🏷️ on packed messages are ignored, not guessed at;
 * ❌/📝 act on the reacting person's own lines in them.
 */
export class ChannelPoster {
  constructor(channel, { onSent, onLost } = {}) {
    this.channel = channel;
    this.onSent = onSent; // (messageId, utteranceIds[]) => void
    this.onLost = onLost; // (reason) => void: the thread can't be posted to any more
    this.lost = false;
    this.queue = []; // { line, utteranceId }
    this.sentAt = [];
    this.busy = false;
    this.timer = setInterval(() => this.#tick(), TICK_MS);
  }

  add(line, utteranceId = null) {
    if (this.lost) return;
    const text = line.length > MAX_MESSAGE ? line.slice(0, MAX_MESSAGE - 1) + '…' : line;
    this.queue.push({ line: text, utteranceId });
  }

  async #tick() {
    if (this.busy || this.queue.length === 0) return;
    const now = Date.now();
    this.sentAt = this.sentAt.filter((t) => now - t < WINDOW_MS);
    if (this.sentAt.length >= MAX_PER_WINDOW) return;

    this.busy = true;
    try {
      const batch = this.queue.length >= BURST ? this.#takePacked() : [this.queue.shift()];
      await this.#send(batch);
    } finally {
      this.busy = false;
    }
  }

  #takePacked() {
    const batch = [];
    let length = 0;
    while (this.queue.length && length + this.queue[0].line.length + 1 <= MAX_MESSAGE) {
      const item = this.queue.shift();
      length += item.line.length + 1;
      batch.push(item);
    }
    return batch.length ? batch : [this.queue.shift()];
  }

  async #send(batch) {
    this.sentAt.push(Date.now());
    try {
      // allowedMentions: a transcribed "@everyone" must never ping anyone.
      const message = await this.channel.send({
        content: batch.map((b) => b.line).join('\n'),
        allowedMentions: { parse: [] },
      });
      const ids = batch.map((b) => b.utteranceId).filter((id) => id != null);
      if (ids.length) this.onSent?.(message.id, ids);
    } catch (err) {
      log.error('failed to post transcript message:', err.message);
      // Don't keep sending requests Discord will refuse (they count toward its ban on invalid requests).
      if (FATAL_CODES.has(err.code) && !this.lost) {
        this.lost = true;
        this.queue = [];
        this.onLost?.(`lost access to the transcript thread: ${err.message}`);
      }
    }
  }

  /** Sends everything still queued (used when a session ends). */
  async close() {
    clearInterval(this.timer);
    while (this.busy) await new Promise((r) => setTimeout(r, 50));
    while (this.queue.length && !this.lost) {
      const now = Date.now();
      this.sentAt = this.sentAt.filter((t) => now - t < WINDOW_MS);
      if (this.sentAt.length >= MAX_PER_WINDOW) {
        await new Promise((r) => setTimeout(r, TICK_MS));
        continue;
      }
      await this.#send(this.queue.length >= BURST ? this.#takePacked() : [this.queue.shift()]);
    }
  }
}
