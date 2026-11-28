import { EndBehaviorType } from '@discordjs/voice';
import { createOpusDecoder, isDaveEncrypted } from './opus.js';
import { log } from './log.js';

// Discord voice: 48 kHz, stereo, s16le, 20 ms frames.
export const BYTES_PER_SECOND = 48000 * 2 * 2;
const FRAME_BYTES = BYTES_PER_SECOND / 50; // 20 ms = 3840 bytes
const QUIET_SEARCH_SEC = 4; // look this far back for a cut point on long utterances
const QUIET_WINDOW_FRAMES = 10; // 200 ms

/**
 * Captures one Discord user's audio and splits it into utterances.
 *
 * Discord only sends packets while a user is transmitting (their client runs
 * its own voice activity detection / push-to-talk), so a gap in packets is
 * silence. An utterance ends after `silenceMs` without packets. Monologues
 * longer than `maxUtteranceSec` are cut at the quietest 200 ms in their last
 * few seconds, and the remainder carries into the next utterance, so cuts land
 * between words rather than through them. Whisper's own VAD (Silero, in the
 * worker) then trims background noise inside each utterance.
 */
export class UserCapture {
  constructor({ userId, receiver, silenceMs, maxUtteranceSec, minUtteranceMs, onUtterance }) {
    this.userId = userId;
    this.silenceMs = silenceMs;
    this.maxBytes = Math.floor(maxUtteranceSec * BYTES_PER_SECOND);
    this.minBytes = Math.floor((minUtteranceMs / 1000) * BYTES_PER_SECOND);
    this.onUtterance = onUtterance;

    this.chunks = [];
    this.bytes = 0;
    this.startedAt = 0;
    this.lastPacketAt = 0;
    this.closed = false;
    // Counters for the session's periodic audio report (reset each report).
    this.stats = { packets: 0, encrypted: 0, decodeErrors: 0, utterances: 0 };
    this.decodeErrorsLogged = 0;

    this.decoder = createOpusDecoder();
    this.stream = receiver.subscribe(userId, { end: { behavior: EndBehaviorType.Manual } });
    this.stream.on('data', (packet) => this.#onPacket(packet));
    this.stream.on('error', (err) => log.warn(`audio stream error for ${userId}:`, err.message));
    this.stream.on('close', () => {
      this.closed = true;
    });
  }

  #onPacket(packet) {
    this.stats.packets++;
    if (isDaveEncrypted(packet)) {
      // Still end-to-end encrypted: not audio. Never hand it to the decoder.
      this.stats.encrypted++;
      return;
    }
    let pcm;
    try {
      pcm = this.decoder.decode(packet);
    } catch (err) {
      this.stats.decodeErrors++;
      // Occasional corrupt packets are normal; log the first few only.
      if (++this.decodeErrorsLogged <= 3) log.warn(`opus decode failed for ${this.userId}:`, err.message);
      return;
    }
    const now = Date.now();
    if (this.bytes === 0) this.startedAt = now;
    this.chunks.push(pcm);
    this.bytes += pcm.length;
    this.lastPacketAt = now;
    if (this.bytes >= this.maxBytes) this.#flush(true);
  }

  /** Called periodically by the session; ends the utterance after a silence gap. */
  tick(now = Date.now()) {
    if (this.bytes > 0 && now - this.lastPacketAt >= this.silenceMs) this.#flush(false);
  }

  #flush(isLongCut) {
    let pcm = Buffer.concat(this.chunks, this.bytes);
    let carry = null;
    if (isLongCut) [pcm, carry] = splitAtQuietPoint(pcm);

    const startedAt = this.startedAt;
    const endedAt = startedAt + Math.round((pcm.length / BYTES_PER_SECOND) * 1000);

    this.chunks = carry ? [carry] : [];
    this.bytes = carry ? carry.length : 0;
    this.startedAt = endedAt;

    if (pcm.length >= this.minBytes) {
      this.stats.utterances++;
      this.onUtterance({ userId: this.userId, pcm, startedAt, endedAt });
    }
  }

  /** Flushes whatever is buffered and releases the stream. */
  destroy() {
    if (this.bytes > 0) this.#flush(false);
    this.stream.destroy();
    this.decoder.destroy();
    this.closed = true;
  }
}

/**
 * Splits `pcm` at the middle of the quietest 200 ms window within its last few
 * seconds. Returns [head, tail]; tail may be empty-ish but is never null.
 */
function splitAtQuietPoint(pcm) {
  const totalFrames = Math.floor(pcm.length / FRAME_BYTES);
  const searchFrames = Math.min(totalFrames, QUIET_SEARCH_SEC * 50);
  if (searchFrames <= QUIET_WINDOW_FRAMES) return [pcm, null];

  const firstFrame = totalFrames - searchFrames;
  const energy = new Float64Array(searchFrames);
  for (let f = 0; f < searchFrames; f++) {
    const offset = (firstFrame + f) * FRAME_BYTES;
    let sum = 0;
    for (let i = 0; i < FRAME_BYTES; i += 2) {
      const s = pcm.readInt16LE(offset + i);
      sum += s * s;
    }
    energy[f] = sum;
  }

  let windowSum = 0;
  for (let f = 0; f < QUIET_WINDOW_FRAMES; f++) windowSum += energy[f];
  let best = windowSum;
  let bestStart = 0;
  for (let f = QUIET_WINDOW_FRAMES; f < searchFrames; f++) {
    windowSum += energy[f] - energy[f - QUIET_WINDOW_FRAMES];
    if (windowSum < best) {
      best = windowSum;
      bestStart = f - QUIET_WINDOW_FRAMES + 1;
    }
  }

  const cutFrame = firstFrame + bestStart + Math.floor(QUIET_WINDOW_FRAMES / 2);
  const cut = cutFrame * FRAME_BYTES;
  return [pcm.subarray(0, cut), Buffer.from(pcm.subarray(cut))];
}
