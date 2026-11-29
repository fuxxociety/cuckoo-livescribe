import { spawn } from 'node:child_process';
import { EventEmitter } from 'node:events';
import readline from 'node:readline';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { log } from './log.js';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const WORKER_DIR = path.join(ROOT, 'worker');
const WORKER_SCRIPT = path.join(WORKER_DIR, 'transcribe_worker.py');
const RESTART_DELAY_MS = 5000;
const CONFIG_ERROR_EXIT = 2; // worker/transcribe_worker.py: a setting is wrong


/**
 * Owns the long-lived Python faster-whisper process. The model is loaded once
 * at bot startup and stays warm between sessions.
 *
 * Wire protocol (stdin, per request):
 *   u32le headerLength | header JSON | u32le pcmLength | pcm (s16le)
 * Replies on stdout are JSON lines: {type:"ready"|"result"|"error", ...}.
 * Requests are processed FIFO, so results come back in submission order.
 */
export class Transcriber extends EventEmitter {
  constructor({ pythonExe, env }) {
    super();
    this.pythonExe = pythonExe;
    this.env = env;
    this.child = null;
    this.state = 'stopped'; // stopped | loading | ready
    this.info = null;
    this.pending = new Map();
    this.nextId = 1;
    this.stopping = false;
    // Until the bot has described every campaign to a freshly started worker,
    // requests wait here (speech is held, not lost). See release().
    this.open = false;
    this.held = [];
  }

  /** Lets held and new requests through; called once the campaigns are sent. */
  release() {
    this.open = true;
    const held = this.held;
    this.held = [];
    for (const h of held) this.#send(h.fields, h.pcm).then(h.resolve, h.reject);
  }

  start() {
    this.stopping = false;
    const [cmd, args] = this.pythonExe
      ? [this.pythonExe, [WORKER_SCRIPT]]
      : ['uv', ['run', '--project', WORKER_DIR, 'python', WORKER_SCRIPT]];

    log.info(`starting transcription worker (${this.env.WHISPER_MODEL} on ${this.env.WHISPER_DEVICE})`);
    this.state = 'loading';
    const child = spawn(cmd, args, {
      cwd: ROOT,
      env: {
        ...process.env,
        ...this.env,
        PYTHONUNBUFFERED: '1',
        PYTHONIOENCODING: 'utf-8',
        HF_HUB_DISABLE_SYMLINKS_WARNING: '1',
      },
      stdio: ['pipe', 'pipe', 'pipe'],
      windowsHide: true,
    });
    this.child = child;

    readline.createInterface({ input: child.stdout }).on('line', (line) => this.#onLine(line));
    readline
      .createInterface({ input: child.stderr })
      .on('line', (line) => line.trim() && console.error(`  [worker] ${line}`));

    child.stdin.on('error', (err) => log.warn('worker stdin error:', err.message));
    child.on('error', (err) => log.error('could not start worker:', err.message));
    child.on('exit', (code, signal) => {
      if (this.child !== child) return;
      this.child = null;
      this.state = 'stopped';
      this.open = false; // the next worker needs the campaigns again first
      for (const { reject } of this.pending.values()) reject(new Error('transcription worker exited'));
      this.pending.clear();
      if (this.stopping) return;
      if (code === CONFIG_ERROR_EXIT) {
        // A setting the worker can't run with (e.g. an unknown WHISPER_MODEL):
        // restarting won't help. It already logged the reason.
        this.emit('fatal');
        return;
      }
      log.error(`transcription worker exited (code ${code}, signal ${signal}); restarting in ${RESTART_DELAY_MS / 1000}s`);
      this.emit('crashed');
      setTimeout(() => !this.stopping && this.start(), RESTART_DELAY_MS);
    });
  }

  #onLine(line) {
    let msg;
    try {
      msg = JSON.parse(line);
    } catch {
      log.warn('worker printed non-JSON to stdout:', line);
      return;
    }
    if (msg.type === 'ready') {
      this.state = 'ready';
      this.info = msg;
      log.info(
        msg.on_demand
          ? `transcription worker ready: ${msg.model} (${msg.compute_type}) goes onto ${msg.device} only while a session runs`
          : `transcription worker ready: ${msg.model} on ${msg.device} (${msg.compute_type})`,
      );
      if (msg.warning) log.warn(msg.warning);
      this.emit('ready', msg);
      return;
    }
    if (msg.type === 'whisper') {
      // Whisper loaded somewhere other than at startup (e.g. fell back to the CPU).
      this.info = { ...this.info, device: msg.device, compute_type: msg.compute_type };
      if (msg.warning) log.warn(msg.warning);
      else log.info(`Whisper is on ${msg.device} (${msg.compute_type}) again`);
      return;
    }
    const entry = this.pending.get(msg.id);
    if (!entry) return;
    this.pending.delete(msg.id);
    if (msg.type === 'error') entry.reject(new Error(msg.message || 'worker request failed'));
    else entry.resolve(msg);
  }

  /**
   * @param {Buffer} pcm 48 kHz stereo s16le
   * @param {{prompt?: string, user_id?: string, campaign_id?: number, retain?: boolean, session_id?: number,
   *   started_at?: number, ended_at?: number}} [meta]
   * @returns {Promise<{text: string, seconds: number, utterance_id?: number, intent?: 'ic'|'ooc'|null,
   *   intent_source?: 'trigger'|'model'|null, voice?: boolean, voice_name?: string|null,
   *   character_back?: string}>}
   */
  transcribe(pcm, meta = {}) {
    return this.request({ type: 'transcribe', sample_rate: 48000, channels: 2, ...meta }, pcm);
  }

  /**
   * Sends a request (control messages have no audio) and resolves with the
   * worker's reply. Held until release(), except with `{ now: true }` (the
   * campaign messages that release() waits for).
   */
  request(fields, pcm = Buffer.alloc(0), { now = false } = {}) {
    if (!this.open && !now) {
      return new Promise((resolve, reject) => this.held.push({ fields, pcm, resolve, reject }));
    }
    return this.#send(fields, pcm);
  }

  #send(fields, pcm) {
    if (!this.child) return Promise.reject(new Error('transcription worker is not running'));
    const id = this.nextId++;
    const header = Buffer.from(JSON.stringify({ id, ...fields }), 'utf8');
    const frame = Buffer.alloc(8 + header.length + pcm.length);
    frame.writeUInt32LE(header.length, 0);
    header.copy(frame, 4);
    frame.writeUInt32LE(pcm.length, 4 + header.length);
    pcm.copy(frame, 8 + header.length);

    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.child.stdin.write(frame);
    });
  }

  get queueLength() {
    return this.pending.size + this.held.length;
  }

  stop() {
    this.stopping = true;
    for (const h of this.held) h.reject(new Error('transcription worker stopped'));
    this.held = [];
    if (this.child) this.child.stdin.end();
  }
}
