import { log } from './log.js';

const MAX_MESSAGE = 1900; // Discord's limit is 2000; leave headroom
const TICK_MS = 300;
const WINDOW_MS = 5000;
const MAX_PER_WINDOW = 4; // Discord allows ~5 messages / 5 s per channel; keep one spare
const BURST = 4; // this many queued lines at once -> pack them into one message

/**
 * Posts transcript lines to a thread, normally one line per message so 🎭/💬
 * reactions refer to exactly one line. Only during a real burst (backlog
 * building up against the rate limit) are queued lines packed into a single
 * message. Reactions on packed messages are ignored, not guessed at.
 */
export class ChannelPoster {
  constructor(channel, { onSent } = {}) {
    this.channel = channel;
    this.onSent = onSent; // (messageId, utteranceIds[]) => void
    this.queue = []; // { line, utteranceId }
    this.sentAt = [];
    this.busy = false;
    this.timer = setInterval(() => this.#tick(), TICK_MS);
  }

  add(line, utteranceId = null) {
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
    }
  }

  /** Sends everything still queued (used when a session ends). */
  async close() {
    clearInterval(this.timer);
    while (this.busy) await new Promise((r) => setTimeout(r, 50));
    while (this.queue.length) {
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
