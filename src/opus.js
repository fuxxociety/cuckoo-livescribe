import { createRequire } from 'node:module';
import { log } from './log.js';

const require = createRequire(import.meta.url);

let warned = false;

/**
 * Creates a stateful Opus decoder producing 48 kHz stereo signed 16-bit PCM.
 *
 * Uses the native @discordjs/opus build (installed in the Docker image). A
 * corrupt packet there is just a thrown JS error. The opusscript (WASM)
 * fallback is only for running without native builds: an invalid packet can
 * abort its WASM module, which breaks every decoder in the process.
 */
export function createOpusDecoder() {
  try {
    const { OpusEncoder } = require('@discordjs/opus');
    const codec = new OpusEncoder(48000, 2);
    return { name: '@discordjs/opus', decode: (packet) => codec.decode(packet), destroy() {} };
  } catch {
    if (!warned) {
      warned = true;
      log.warn('native @discordjs/opus not available, using opusscript (WASM). Invalid packets can crash it.');
    }
    const OpusScript = require('opusscript');
    const codec = new OpusScript(48000, 2, OpusScript.Application.AUDIO);
    return {
      name: 'opusscript',
      decode: (packet) => Buffer.from(codec.decode(packet)),
      destroy: () => codec.delete(),
    };
  }
}

/**
 * True for a DAVE (end-to-end encrypted) frame that @discordjs/voice passed
 * through without decrypting. It does that while the DAVE session is still
 * being set up. Every DAVE frame ends with the magic marker 0xFAFA.
 */
export function isDaveEncrypted(packet) {
  const n = packet.length;
  return n >= 2 && packet[n - 2] === 0xfa && packet[n - 1] === 0xfa;
}
