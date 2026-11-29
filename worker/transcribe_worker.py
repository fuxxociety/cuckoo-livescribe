"""faster-whisper worker for the Cuckoo scribe bot.

Started by the Node bot (src/transcriber.js). Reads framed PCM utterances on
stdin and writes one JSON line per result on stdout. Everything else (logs,
library chatter) goes to stderr so it can't corrupt the protocol.

Frame:  u32le header_len | header JSON | u32le pcm_len | pcm (s16le)
Header: {"id": int, "sample_rate": 48000, "channels": 2, "prompt": str,
         "user_id", "campaign_id", "session_id", "started_at", "ended_at",
         "retain": bool (false for a guest: transcribed only, nothing stored)}
Reply:  {"type": "result", "id": ..., "text": ..., "seconds": ..., [learning fields],
         "character_back"?: a returning player's old character, heard back}
        {"type": "error", "id": ..., "message": ...}
Control requests have a "type" and no audio (see handle_control): campaign,
drop_campaign, session_start, session_end, retrain, link, label, status,
voices, rename_voice, line, name_line, message_lines, delete_lines, edit_line.
Each gets {"type": "ack", "id": ..., ...}.
On startup, once the model files are on disk and checked: {"type": "ready", "model": ..., ...}
If a later load ends up elsewhere (e.g. on the CPU): {"type": "whisper", "device", "compute_type", "warning"}

The GPU is used only while transcribing. Whisper runs in a process of its own
(WhisperHost), started when a session starts (or a line arrives) and ended
UNLOAD_AFTER_SEC after the last session ends, which frees all of its GPU
memory. At startup a throwaway process checks it once (about 2 s on the GPU).
Learning runs on the CPU in this process and is always available.

Run with --selftest to load the model, transcribe a second of silence, and exit.
"""

from __future__ import annotations

import glob
import json
import math
import os
import struct
import sys
import threading
import time

PROTOCOL_OUT = sys.stdout
sys.stdout = sys.stderr  # stray print() calls from libraries must not hit the protocol


def log(*args: object) -> None:
    print(*args, file=sys.stderr, flush=True)


def send(obj: dict) -> None:
    PROTOCOL_OUT.write(json.dumps(obj) + "\n")
    PROTOCOL_OUT.flush()


def add_cuda_dll_dirs() -> None:
    """Make pip-installed cuBLAS/cuDNN DLLs loadable by CTranslate2 on Windows."""
    if sys.platform != "win32":
        return
    import importlib.util

    spec = importlib.util.find_spec("nvidia")
    if spec is None or not spec.submodule_search_locations:
        return
    for base in spec.submodule_search_locations:
        for bin_dir in glob.glob(os.path.join(base, "*", "bin")):
            os.add_dll_directory(bin_dir)
            os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")


add_cuda_dll_dirs()

import numpy as np  # noqa: E402
from scipy.signal import resample_poly  # noqa: E402
from faster_whisper import WhisperModel  # noqa: E402
from faster_whisper.utils import download_model  # noqa: E402

MODEL = os.environ.get("WHISPER_MODEL", "medium.en")
DEVICE = os.environ.get("WHISPER_DEVICE", "cuda")
COMPUTE_TYPE = os.environ.get("WHISPER_COMPUTE_TYPE", "float16")
LANGUAGE = os.environ.get("WHISPER_LANGUAGE", "en") or None
BEAM_SIZE = int(os.environ.get("WHISPER_BEAM_SIZE", "5"))
TARGET_RATE = 16000
UNLOAD_AFTER_SEC = 30.0  # Whisper leaves the GPU this long after the last session ends

# Phrases Whisper invents on noise or near-silence. Dropped only when they are
# the entire utterance.
# Phrases Whisper invents on noise, near-silence or push-to-talk clicks. Dropped
# when they are the entire utterance. "Thank you" is on the list on purpose:
# at this table it was a false transcription of noise, and losing the rare real
# one is the better trade.
HALLUCINATIONS = {
    "thanks for watching", "thank you for watching", "please subscribe",
    "subtitles by the amara org community", "you", "thank you", "thank you so much",
    "thank you very much", "thanks", "thank you bye", "bye",
}
# Clips shorter than this are mostly accidental push-to-talk taps; a real one is
# nearly always a single word ("Yes." "Nice."), so only single words survive.
SHORT_CLIP_SEC = 0.5


def _bare(text: str) -> str:
    return " ".join("".join(c.lower() if c.isalnum() or c == "'" else " " for c in text).split())


class StartupError(Exception):
    """A problem with a plain-language headline; logged without a traceback.
    config=True: a setting is wrong, so restarting won't help (exit code 2
    tells the bot to stop instead of restarting the worker)."""

    def __init__(self, message: str, config: bool = False):
        super().__init__(message)
        self.config = config


PROGRESS_EVERY_SEC = 5  # how often download progress is logged while files are arriving


def _repo_id() -> str:
    """The Hugging Face repo faster-whisper downloads MODEL from."""
    from faster_whisper import utils

    return getattr(utils, "_MODELS", {}).get(MODEL, MODEL)


def _dir_bytes(path: str) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += os.lstat(os.path.join(root, name)).st_size
            except OSError:
                pass
    return total


def _repo_bytes(repo_id: str) -> int | None:
    """Total size of the model's files on Hugging Face, or None if unknown."""
    try:
        from huggingface_hub import HfApi

        info = HfApi().model_info(repo_id, files_metadata=True, timeout=10)
        sizes = [s.size for s in info.siblings or [] if s.size]
        return sum(sizes) or None
    except Exception:  # noqa: BLE001  only for the progress message
        return None


def _mb(n: int) -> str:
    return f"{n / 1e9:.1f} GB" if n >= 1e9 else f"{n / 1e6:.0f} MB"


def download_with_progress() -> str:
    """download_model(MODEL), logging progress while files are arriving. Silent
    when the model is already cached and only gets an update check."""
    import threading

    from huggingface_hub import constants

    repo_id = _repo_id()
    folder = os.path.join(constants.HF_HUB_CACHE, "models--" + repo_id.replace("/", "--"))
    result: dict = {}

    def run() -> None:
        try:
            result["path"] = download_model(MODEL)
        except BaseException as exc:  # noqa: BLE001  re-raised below
            result["error"] = exc

    started = time.monotonic()
    before = _dir_bytes(folder)
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    total = None
    announced = False
    while True:
        thread.join(PROGRESS_EVERY_SEC)
        got = _dir_bytes(folder) - before
        if not thread.is_alive():
            break
        if got <= 0:
            continue
        if not announced:
            announced = True
            total = _repo_bytes(repo_id)
            size = f" ({_mb(total)})" if total else ""
            log(f"Downloading the Whisper model {MODEL}{size}. This happens once; later starts reuse it.")
            first = (time.monotonic(), got)  # speed is measured from here, past the connection setup
            if total:
                log(f"  Whisper model: {_mb(got)} of {_mb(total)} ({got / total:.0%})")
            continue
        rate = (got - first[1]) / max(time.monotonic() - first[0], 1e-6)
        if total and total > got:
            left = ""
            if rate > 0:
                eta = (total - got) / rate
                left = ", under a minute left" if eta < 60 else f", about {eta / 60:.0f} min left"
            log(f"  Whisper model: {_mb(got)} of {_mb(total)} ({got / total:.0%}){left}")
        else:
            log(f"  Whisper model: {_mb(got)} downloaded so far")
    if "error" in result:
        raise result["error"]
    if announced:
        log(f"Whisper model {MODEL} downloaded in {(time.monotonic() - started) / 60:.1f} min.")
    return result["path"]


def model_path() -> str:
    """Fetch or update the Whisper model files, falling back to the cached
    copy when Hugging Face can't be reached."""
    if os.path.isdir(MODEL):
        return MODEL
    log(
        f"Checking Hugging Face for updates to the Whisper model ({MODEL}). "
        "Model version check only: no audio or transcript text is sent."
    )
    try:
        return download_with_progress()
    except ValueError as exc:  # not a known model name
        raise StartupError(
            f"Unknown Whisper model: [whisper] model = {MODEL} ({exc}). Fix it in cuckoo.ini.", config=True
        ) from None
    except Exception as exc:  # noqa: BLE001  network, DNS, Hugging Face outage
        try:
            path = download_model(MODEL, local_files_only=True)
        except Exception:  # noqa: BLE001
            raise StartupError(
                f"Model download failed: couldn't fetch {MODEL} from Hugging Face "
                f"({exc.__class__.__name__}: {exc}) and no copy is cached yet. "
                "Check the network connection; the worker retries on its own."
            ) from None
        log(f"Couldn't reach Hugging Face ({exc.__class__.__name__}); using the cached {MODEL}.")
        return path


def load_model(path: str | None = None, cpu: bool = False) -> tuple[WhisperModel, str, str, str | None]:
    """cpu: skip the GPU (the startup check found it unusable)."""
    path = path or model_path()
    if cpu:
        return WhisperModel(path, device="cpu", compute_type="int8"), "cpu", "int8", None
    compute_type = COMPUTE_TYPE
    if DEVICE == "cpu" and ("16" in compute_type):
        # float16/bfloat16 are GPU-only; cuckoo.ini defaults to float16 for the GPU.
        log(f"[whisper] device = cpu: using int8 instead of {compute_type} (CPUs can't run 16-bit floats efficiently).")
        compute_type = "int8"
    try:
        model = WhisperModel(path, device=DEVICE, compute_type=compute_type)
        return model, DEVICE, compute_type, None
    except Exception as exc:  # most often: CUDA / cuDNN libraries, or out of GPU memory
        if DEVICE == "cpu":
            raise StartupError(f"Whisper failed to load on the CPU: {exc}") from None
        reason = "GPU out of memory" if "out of memory" in str(exc).lower() else "GPU found, but Whisper can't use it"
        warning = (
            f"{reason}: loading {MODEL} on {DEVICE} failed ({exc}). Falling back to CPU int8; "
            "transcripts will lag behind a busy table."
        )
        log(warning)
        return WhisperModel(path, device="cpu", compute_type="int8"), "cpu", "int8", warning


def _whisper_process(conn, path: str, check: bool = False, cpu: bool = False) -> None:
    """The Whisper process: loads the model, then transcribes (audio, prompt)
    pairs until told to stop (None) or the pipe closes. With check, it only
    loads the model and decodes a second of noise (so cuBLAS/cuDNN really
    run), reports, and exits: the startup check, after which the GPU is free."""
    os.dup2(2, 1)  # nothing from this process may reach the bot's protocol pipe
    started = time.perf_counter()
    device = "cpu" if cpu else DEVICE
    try:
        model, device, compute_type, warning = load_model(path, cpu)
        if check:
            noise = (np.random.default_rng(0).standard_normal(TARGET_RATE) * 0.01).astype(np.float32)
            try:
                list(model.transcribe(noise, language=LANGUAGE, beam_size=1, vad_filter=False)[0])
            except Exception as exc:  # noqa: BLE001  loads on the GPU, but can't run there (e.g. cuBLAS missing)
                if device == "cpu":
                    raise
                warning = (
                    f"GPU found, but Whisper can't use it: {MODEL} loaded on {device} but failed to run ({exc}). "
                    "Falling back to CPU int8; transcripts will lag behind a busy table."
                )
                del model
                model, device, compute_type, _ = load_model(path, cpu=True)
                list(model.transcribe(noise, language=LANGUAGE, beam_size=1, vad_filter=False)[0])
    except StartupError as exc:
        conn.send(("fatal", str(exc), exc.config))
        return
    except Exception as exc:  # noqa: BLE001  e.g. cuBLAS missing: found by the check's decode
        conn.send(("fatal", f"Whisper failed on {device}: {exc}", False))
        return
    conn.send(("ready", device, compute_type, warning, round(time.perf_counter() - started, 1)))
    if check:
        return
    while True:
        try:
            job = conn.recv()
        except EOFError:
            return
        if job is None:
            return
        audio, prompt = job
        try:
            conn.send(("ok", transcribe(model, audio, prompt)))
        except Exception as exc:  # noqa: BLE001  reported for this line; the model stays loaded
            conn.send(("error", repr(exc)))


def check_whisper(path: str) -> tuple[str, str, str | None]:
    """Startup check: loads Whisper in a throwaway process and decodes a
    second of noise, so GPU problems show at startup, not when a session
    starts. The process exits right after, freeing the GPU. Returns (device,
    compute_type, warning); raises StartupError if Whisper can't run at all."""
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    conn, child = ctx.Pipe()
    proc = ctx.Process(target=_whisper_process, args=(child, path, True), daemon=True)
    proc.start()
    child.close()
    try:
        msg = conn.recv()
    except EOFError:
        raise StartupError(f"Whisper crashed while loading {MODEL} on {DEVICE} (exit code {proc.exitcode}).") from None
    finally:
        proc.join(30)
        if proc.is_alive():
            proc.terminate()
        conn.close()
    if msg[0] == "fatal":
        raise StartupError(msg[1], config=msg[2])
    _, device, compute_type, warning, _seconds = msg
    return device, compute_type, warning


class WhisperHost:
    """Whisper in a process of its own, so it holds the GPU only while needed.
    Started by a session starting (warm) or a line to transcribe; ended once
    no session is running and nothing was transcribed for UNLOAD_AFTER_SEC."""

    def __init__(self, path: str, device: str, compute_type: str) -> None:
        self.path = path
        self.reported = (device, compute_type, None)  # what the bot was last told
        self.proc = None
        self.conn = None
        self.ready = False
        self.sessions: set[int] = set()
        self.last_used = 0.0
        self.lock = threading.RLock()
        threading.Thread(target=self._idle_loop, daemon=True).start()

    def _start(self) -> None:
        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        conn, child = ctx.Pipe()
        # On the CPU from the start if the startup check found the GPU unusable.
        cpu = self.reported[0] == "cpu" and DEVICE != "cpu"
        proc = ctx.Process(target=_whisper_process, args=(child, self.path, False, cpu), daemon=True)
        try:
            proc.start()
        except Exception:
            conn.close()
            raise
        finally:
            child.close()
        self.proc, self.conn = proc, conn
        self.ready = False
        log(f"Loading Whisper ({MODEL}) onto {self.reported[0]} for a session.")

    def _alive(self) -> bool:
        return self.proc is not None and self.proc.is_alive()

    def _stop(self, why: str | None = None) -> None:
        if self.proc is None:
            return
        try:
            self.conn.send(None)
        except (OSError, ValueError):
            pass
        self.proc.join(10)
        if self.proc.is_alive():
            self.proc.terminate()
            self.proc.join(5)
        self.conn.close()
        self.proc = self.conn = None
        self.ready = False
        if why:
            log(f"Whisper unloaded ({why}); its GPU memory is free again.")

    def _await_ready(self) -> None:
        if self.ready:
            return
        msg = self.conn.recv()
        if msg[0] == "fatal":
            self._stop()
            raise RuntimeError(msg[1])
        _, device, compute_type, warning, seconds = msg
        if warning:
            log(warning)
        log(f"Whisper loaded on {device} ({compute_type}) in {seconds}s.")
        self.ready = True
        if (device, compute_type, warning) != self.reported:
            # E.g. the GPU stopped working since startup and this load fell back to the CPU.
            self.reported = (device, compute_type, warning)
            send({"type": "whisper", "device": device, "compute_type": compute_type, "warning": warning})

    def warm(self, session_id: int | None = None) -> None:
        """A session started: load Whisper now, while the bot joins voice."""
        with self.lock:
            if session_id is not None:
                self.sessions.add(session_id)
            self.last_used = time.monotonic()
            if not self._alive():
                if self.proc is not None:
                    self._stop()
                self._start()

    def session_ended(self, session_id: int) -> None:
        with self.lock:
            self.sessions.discard(session_id)
            self.last_used = time.monotonic()

    def transcribe(self, audio: np.ndarray, prompt: str) -> str:
        with self.lock:
            self.last_used = time.monotonic()
            for attempt in (1, 2):  # once more if the Whisper process had died
                if not self._alive():
                    if self.proc is not None:
                        self._stop()
                    self._start()
                try:
                    self._await_ready()
                    self.conn.send((audio, prompt))
                    kind, value = self.conn.recv()
                    break
                except (EOFError, OSError):
                    self._stop()
                    if attempt == 2:
                        raise RuntimeError("the Whisper process stopped unexpectedly") from None
                    log("The Whisper process stopped unexpectedly; starting it again.")
            self.last_used = time.monotonic()
            if kind == "error":
                raise RuntimeError(value)
            return value

    def _idle_loop(self) -> None:
        while True:
            time.sleep(5)
            try:
                with self.lock:
                    idle = time.monotonic() - self.last_used
                    if self.proc is not None and not self.sessions and idle >= UNLOAD_AFTER_SEC:
                        self._stop(f"no session for {UNLOAD_AFTER_SEC:.0f} s")
            except Exception as exc:  # noqa: BLE001  this thread must keep running, or Whisper never unloads
                log(f"unloading Whisper failed: {exc!r}")

    def close(self) -> None:
        with self.lock:
            self._stop()


def to_16k_mono(pcm: bytes, sample_rate: int, channels: int) -> np.ndarray:
    audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio[: len(audio) - len(audio) % channels].reshape(-1, channels).mean(axis=1)
    if sample_rate != TARGET_RATE:
        g = math.gcd(sample_rate, TARGET_RATE)
        audio = resample_poly(audio, TARGET_RATE // g, sample_rate // g).astype(np.float32)
    return audio


def transcribe(model: WhisperModel, audio: np.ndarray, prompt: str) -> str:
    segments, _info = model.transcribe(
        audio,
        language=LANGUAGE,
        beam_size=BEAM_SIZE,
        vad_filter=True,  # Silero VAD trims noise inside the utterance
        vad_parameters={"min_silence_duration_ms": 500},
        condition_on_previous_text=False,
        initial_prompt=prompt or None,
        without_timestamps=True,
    )
    parts = []
    for seg in segments:
        if seg.no_speech_prob > 0.6 and seg.avg_logprob < -1.0:
            continue
        text = seg.text.strip()
        if text:
            parts.append(text)
    text = " ".join(parts).strip()
    bare = _bare(text)
    if not bare or bare in HALLUCINATIONS:
        return ""
    if len(audio) / TARGET_RATE < SHORT_CLIP_SEC and len(bare.split()) > 1:
        return ""
    # On short or unclear clips Whisper tends to echo its prompt (campaign
    # vocabulary or the speaker's previous line). Short texts are exempt so a
    # genuine repeated "Yes." still gets through.
    norm = _normalize(text)
    if len(norm) >= 15 and norm in _normalize(prompt):
        return ""
    return text


def _normalize(s: str) -> str:
    return " ".join("".join(c.lower() if c.isalnum() else " " for c in s).split())


def read_exact(stream, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def load_learner():
    if os.environ.get("LEARNING", "on").lower() in ("0", "off", "false", "no"):
        return None, "disabled ([learning] enabled = off)"
    try:
        from learning import Learner

        return Learner(), None
    except Exception as exc:
        log(f"learning disabled, transcription continues: {exc!r}")
        return None, f"failed to start: {exc}"


CONTROL_TYPES = (
    "campaign", "drop_campaign", "session_start", "session_end", "retrain", "link", "label", "status", "voices",
    "rename_voice", "line", "name_line", "message_lines", "delete_lines", "edit_line",
)


def handle_control(learner, header: dict) -> dict:
    kind = header.get("type")
    if kind not in CONTROL_TYPES:
        raise ValueError(f"unknown request type {kind!r}")
    if learner is None:
        return {"learning": False}
    if kind == "campaign":
        learner.set_campaign(header)
        return {}
    if kind == "drop_campaign":
        learner.drop_campaign(int(header["campaign_id"]))
        return {}
    if kind == "session_start":
        learner.session(int(header["session_id"]), int(header["campaign_id"]))
        return {}
    if kind == "session_end":
        learner.session(
            int(header["session_id"]), int(header["campaign_id"]), ended=True,
            retrain_now=bool(header.get("retrain_now", True)),
        )
        return {}
    if kind == "retrain":
        learner.retrain([int(c) for c in header["campaign_ids"]] if header.get("campaign_ids") else None)
        return {}
    if kind == "link":
        learner.link(int(header["utterance_id"]), str(header["message_id"]))
        return {}
    if kind == "label":
        return {"updated": learner.label_message(str(header["message_id"]), str(header["label"]))}
    if kind == "status":
        return learner.status(int(header["campaign_id"]))
    if kind == "voices":
        return {"voices": learner.voices_of(int(header["campaign_id"]), str(header["user_id"]))}
    if kind == "line":
        return learner.line_info(str(header["message_id"]))
    if kind == "name_line":
        return learner.name_line(str(header["message_id"]), int(header["campaign_id"]), str(header["name"]))
    if kind == "message_lines":
        return {"lines": learner.message_lines(str(header["message_id"]))}
    if kind == "delete_lines":
        return {"deleted": learner.delete_lines(list(header["utterance_ids"]), int(header["campaign_id"]))}
    if kind == "edit_line":
        return {
            "updated": learner.edit_line(int(header["utterance_id"]), int(header["campaign_id"]), str(header["text"]))
        }
    # rename_voice
    return {
        "updated": learner.rename_voice(
            int(header["voice_id"]), header.get("name"), int(header["campaign_id"]), str(header["user_id"])
        )
    }


def serve(whisper: WhisperHost, learner, learner_error: str | None) -> None:
    stdin = sys.stdin.buffer
    while True:
        raw = read_exact(stdin, 4)
        if raw is None:
            return  # bot closed stdin: clean shutdown
        (header_len,) = struct.unpack("<I", raw)
        header = json.loads(read_exact(stdin, header_len) or b"{}")
        raw = read_exact(stdin, 4)
        if raw is None:
            return
        (pcm_len,) = struct.unpack("<I", raw)
        pcm = read_exact(stdin, pcm_len)
        if pcm is None:
            return

        req_id = header.get("id")
        started = time.perf_counter()
        try:
            kind = header.get("type", "transcribe")
            # Sessions decide when Whisper holds the GPU (with learning on or off).
            if kind == "session_start":
                whisper.warm(int(header["session_id"]))
            elif kind == "session_end":
                whisper.session_ended(int(header["session_id"]))
            if kind != "transcribe":
                if kind == "status" and learner is None:
                    send({"type": "ack", "id": req_id, "intent": f"learning {learner_error}", "voices": {}})
                    continue
                send({"type": "ack", "id": req_id, **handle_control(learner, header)})
                continue

            audio = to_16k_mono(pcm, int(header.get("sample_rate", 48000)), int(header.get("channels", 2)))
            text = whisper.transcribe(audio, header.get("prompt", ""))
            whisper_s = time.perf_counter() - started
            reply = {"type": "result", "id": req_id, "text": text}
            # Guests (retain false) are only transcribed: nothing stored, nothing learned.
            if text and learner is not None and header.get("user_id") and header.get("retain"):
                try:
                    reply.update(
                        learner.process(
                            audio=audio,
                            text=text,
                            user_id=str(header["user_id"]),
                            campaign_id=int(header["campaign_id"]),
                            session_id=int(header["session_id"]),
                            started_at=float(header["started_at"]) / 1000.0,
                            ended_at=float(header["ended_at"]) / 1000.0,
                        )
                    )
                except Exception as exc:  # learning must never cost a transcript line
                    log(f"learning error: {exc!r}")
            reply["seconds"] = round(whisper_s, 3)
            reply["learn_seconds"] = round(time.perf_counter() - started - whisper_s, 3)
            send(reply)
        except Exception as exc:
            log(f"transcription error: {exc!r}")
            send({"type": "error", "id": req_id, "message": str(exc)})


def main() -> None:
    started = time.perf_counter()
    if "--selftest" in sys.argv:
        try:
            model, device, compute_type, warning = load_model()
        except StartupError as exc:
            log(f"ERROR: {exc}")
            sys.exit(2 if exc.config else 1)
        log(json.dumps({"model": MODEL, "device": device, "compute_type": compute_type, "warning": warning}))
        # Low noise with VAD off, so the model (and cuBLAS/cuDNN) really runs.
        noise = (np.random.default_rng(0).standard_normal(TARGET_RATE * 2) * 0.01).astype(np.float32)
        t = time.perf_counter()
        segments, _ = model.transcribe(noise, language=LANGUAGE, beam_size=BEAM_SIZE, vad_filter=False)
        list(segments)
        log(f"selftest ok: decoded 2 s of audio in {time.perf_counter() - t:.2f}s on {device}")
        if warning:
            sys.exit(1)
        return

    # The model files are fetched (or updated) now, so a session can start
    # quickly, and checked once on the GPU by a throwaway process; after that
    # the model goes onto the GPU only while a session runs.
    try:
        path = model_path()
        device, compute_type, warning = check_whisper(path)
    except StartupError as exc:
        log(f"ERROR: {exc}")
        sys.exit(2 if exc.config else 1)
    ready = {
        "type": "ready",
        "model": MODEL,
        "device": device,
        "compute_type": compute_type,
        "on_demand": True,
        "load_seconds": round(time.perf_counter() - started, 1),
    }
    if warning:
        ready["warning"] = warning
    learner, learner_error = load_learner()
    ready["learning"] = learner is not None
    if learner_error:
        ready["warning"] = (ready.get("warning", "") + f" Learning {learner_error}.").strip()
    whisper = WhisperHost(path, device, compute_type)
    send(ready)
    try:
        serve(whisper, learner, learner_error)
    finally:
        whisper.close()


if __name__ == "__main__":
    main()
