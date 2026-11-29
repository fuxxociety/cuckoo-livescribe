"""Voice and intent learning for the Cuckoo scribe.

Everything is learned per campaign, from people the campaign lists (its DM,
its players and the server's appointed admins). Guests are only transcribed:
nothing about them reaches this module.

* Voice: per person, a speaker-embedding "fingerprint" plus pitch and voice
  quality (HNR, jitter, shimmer) for every utterance of 1.5 s or more. Each
  person's history is clustered once, across all their campaigns. The dominant
  cluster (or the one holding their out-of-character lines) is their natural
  voice. Other clusters that recur across many sessions *of one campaign* are
  that campaign's put-on voices, each with its own check of when to tag. Tags
  only appear once a recurring voice is established and a held-out check says
  the bot is right at least TAG_CONFIDENCE of the time. Each recurring voice
  keeps its own identity, and gets a character's name once the table's speech
  makes it clear (see VoiceNamer), unless someone named it by hand.

* Intent (in character vs out of character), one model per campaign: a
  classifier over a sentence embedding of the text, the voice-shift score, the
  speaker, and recent context. It learns from labels: emoji reactions
  (strongest), spoken trigger phrases, and confident voice tags (weak). It only
  tags once held-out precision reaches TAG_CONFIDENCE with enough labels.

* Returning characters: a player re-added to a campaign shows under their
  Discord name until their old character is back. When the table keeps using
  that old name for them, the worker says so (character_back) and the bot
  restores it.

Spoken triggers ("out of character", "above table", a line starting "DM, ...")
are explicit, so they tag immediately and also become training labels.

Campaign details (who's the DM, players, characters, personas, NPCs, the free
prompt) come from the bot in "campaign" messages. Everything learned is stored
in SQLite (cuckoo.db) under CUCKOO_DATA_DIR. Audio is never stored, only
features and text.
"""

from __future__ import annotations

import math
import os
import re
import sqlite3
import sys
import time
from collections import defaultdict

import numpy as np


def log(*args: object) -> None:
    print("[learning]", *args, file=sys.stderr, flush=True)


def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, "") or default)


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, "") or default)


DATA_DIR = os.environ.get("CUCKOO_DATA_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
CONFIDENCE = _env_float("TAG_CONFIDENCE", 0.95)
INTENT_MIN_LABELS = _env_int("INTENT_MIN_LABELS", 300)  # per class, before any learned intent tag
VOICE_MIN_SESSIONS = _env_int("VOICE_MIN_SESSIONS", 8)  # a put-on voice must recur across this many sessions
VOICE_MIN_LINES = _env_int("VOICE_MIN_LINES", 100)  # ...and this many lines
VOICE_CLUSTER_DIST = _env_float("VOICE_CLUSTER_DIST", 0.85)  # distance (fingerprint + pitch space) splitting voices
VOICE_MIN_SEPARATION = _env_float("VOICE_MIN_SEPARATION", 0.2)  # silhouette between natural and put-on voices
MODE_CONTINUE_SEC = _env_float("MODE_CONTINUE_SEC", 3.0)  # trigger carries to a continuation starting this soon
MIN_HOLDOUT_HITS = 30  # confident held-out predictions needed before trusting the precision estimate
MIN_VOICE_AUDIO_SEC = 1.5
MIN_VOICE_ROWS = 60
MAX_VOICE_ROWS = 3000
CONTEXT_SEC = 60.0
RETRAIN_EVERY = 25  # new strong labels between intent retrains
RECLUSTER_EVERY = 200  # new voiced lines per person between re-clusterings
WEAK_WEIGHT = 0.3  # weight of labels inferred from voice tags
STRONG_SOURCES = ("reaction", "trigger")  # only these are used to check accuracy

SPEAKER_MODEL = ("Wespeaker/wespeaker-voxceleb-resnet34-LM", "voxceleb_resnet34_LM.onnx")  # CC-BY-4.0
TEXT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # Apache-2.0
PROSODY_KEYS = ("f0_med", "f0_iqr", "hnr", "jitter", "shimmer")
# How much each prosody offset (from the person's own median) counts next to
# the unit-length fingerprint when grouping voices. The fingerprint identifies
# *who* is speaking and moves little when someone only shifts pitch, so pitch
# level carries real weight: 5 semitones up ~ 0.75, about the fingerprint
# distance between two different sentences.
PROSODY_WEIGHTS = np.array([0.15, 0.10, 0.05, 0.0, 0.0])  # semitones, semitones, dB, -, -


# --------------------------------------------------------------------------
# Spoken triggers


def _normalize(text: str) -> str:
    s = re.sub(r"[^a-z0-9']+", " ", text.lower())
    s = re.sub(r"\bd m\b", "dm", s)  # "D.M.," / "D M" -> "dm"
    return " ".join(s.split())


def _phrases(name: str, default: str) -> list[str]:
    raw = os.environ.get(name)
    items = (raw if raw is not None and raw.strip() else default).split(",")
    return [p for p in (_normalize(i) for i in items) if p]


class Triggers:
    def __init__(self) -> None:
        self.ooc = _phrases("TRIGGERS_OOC", "out of character,above table,ooc,table talk")
        self.ic = _phrases("TRIGGERS_IC", "in character,back in character,my character says")
        self.ooc_prefix = _phrases("TRIGGERS_OOC_PREFIX", "dm")

    def detect(self, text: str) -> str | None:
        """Label from the last trigger phrase in the text, else an OOC prefix."""
        padded = f" {_normalize(text)} "
        best: tuple[int, int, str] | None = None  # (position, length, label)
        for label, phrases in (("ooc", self.ooc), ("ic", self.ic)):
            for p in phrases:
                i = padded.rfind(f" {p} ")
                if i >= 0 and (best is None or (i, len(p)) > (best[0], best[1])):
                    best = (i, len(p), label)
        if best:
            return best[2]
        if any(padded.startswith(f" {p} ") for p in self.ooc_prefix):
            return "ooc"
        return None

    def strip(self, text: str) -> str:
        """The text with trigger phrases removed, for the intent model.

        Without this the model just learns the trigger words themselves (which
        are already handled explicitly) and its held-out check is inflated by
        the same words. It has to learn from what the rest of the line says.
        """
        out = text
        for p in sorted(self.ooc + self.ic, key=len, reverse=True):
            words = [re.escape(w) for w in p.split()]
            out = re.sub(r"\b" + r"[\W_]+".join(words) + r"\b", " ", out, flags=re.IGNORECASE)
        for p in self.ooc_prefix:
            letters = r"\W*".join(re.escape(c) for c in p.replace(" ", ""))
            out = re.sub(r"^\W*" + letters + r"\b\W*", "", out, flags=re.IGNORECASE)
        return " ".join(out.split()).strip(" ,.;:-—")


# --------------------------------------------------------------------------
# Table-talk cues: weak out-of-character labels from how the table really talks

ABILITIES = (
    "strength|dexterity|constitution|intelligence|wisdom|charisma|str|dex|con|int|wis|cha|"
    "acrobatics|animal handling|arcana|athletics|deception|history|insight|intimidation|investigation|"
    "medicine|nature|perception|performance|persuasion|religion|sleight of hand|stealth|survival|"
    "initiative|death|concentration|attack|damage|ability|skill|saving|save"
)
_A = rf"(?:{ABILITIES})"
CUE_PATTERNS = [
    rf"\broll(?:ing)?\s+(?:for\s+|a\s+|an\s+|your\s+|my\s+)?{_A}\b",          # roll arcana / roll for initiative
    rf"\b(?:give\s+me|make|do|try|take|need)\s+(?:a|an|me\s+a|me\s+an)\s+{_A}\b",  # give me a wisdom check
    rf"\b{_A}\s+(?:check|save|saving\s+throw|roll|modifier)s?\b",           # nature check / dex save
    rf"\b(?:i'll|we'll|i\s+will|we\s+will|let's|i'd\s+like\s+to|i\s+want\s+to)\s+(?:do|use|roll|go\s+with)\s+{_A}\b",
    r"\b(?:dis)?advantage\b", r"\bdc\s*\d+\b", r"\bnat(?:ural)?\s*(?:1|20|one|twenty)\b",
    r"\b(?:spell\s+slots?|bonus\s+action|hit\s+points|hp|armor\s+class|saving\s+throws?|short\s+rest|"
    r"long\s+rest|proficiency|modifier|d\s?20|d\s?\d{1,3}|cantrips?|reaction|level\s+up)\b",
    r"\bcan\s+i\s+(?:roll|use|cast|make|get|add|have)\b",
    r"\bi\s+would\s+allow\b",
    r"^\W*(?:so|that's|that\s+is|i\s+got|i\s+rolled|that's\s+a)?\s*(?:a\s+)?\d{1,2}\W*$",  # "So 25."
]
# Talking ABOUT a character (third person) rather than AS them.
_THIRD = r"(?:would|is|was|has|had|can|could|does|did|knows?|wants?|will|might|should|'s|thinks?|feels?)"
OWN_CHARACTER_WEIGHT = 0.5  # player talking about their own character: strong hint
CUE_WEIGHT = 0.3


class Cues:
    def __init__(self, character_of: dict[str, str]) -> None:
        self.patterns = [re.compile(p, re.IGNORECASE) for p in CUE_PATTERNS]
        self.character_of = character_of
        self.name_res = {
            name: re.compile(
                rf"(?:\b{re.escape(name)}(?:'s)?\s+{_THIRD}\b|\b{_THIRD}\s+{re.escape(name)}\b)", re.IGNORECASE
            )
            for name in set(character_of.values())
        }

    def detect(self, text: str, user_id: str) -> tuple[float, str] | None:
        """(weight, reason) if the line reads as table talk, else None."""
        own = self.character_of.get(user_id)
        if own and self.name_res[own].search(text):
            return OWN_CHARACTER_WEIGHT, f"talks about own character {own}"
        for name, rx in self.name_res.items():
            if name != own and rx.search(text):
                return CUE_WEIGHT, f"talks about {name}"
        for rx in self.patterns:
            if rx.search(text):
                return CUE_WEIGHT, "game mechanics"
        return None


# --------------------------------------------------------------------------
# Campaigns, as the bot describes them


def aliases(entry: str) -> list[str]:
    """The names of a persona or NPC entry: "Percival/Percy" -> ["Percival", "Percy"]."""
    return [a.strip() for a in entry.split("/") if a.strip()]


def full_name(entry: str) -> str:
    """The name an entry goes by in transcripts: its alias with the most letters (the first, on a tie)."""
    names = aliases(entry)
    return max(names, key=lambda a: sum(ch.isalpha() for ch in a)) if names else entry


class Campaign:
    """One campaign's people and names, from the bot's "campaign" message:

    {campaign_id, dms: [user ids], players: [user ids], characters: {user: name},
     personas: {user: [entries]}, npcs: [entries], vocabulary: [names learned from 📝 corrections],
     prompt, retired: {user: [old character names]}, added_at: {user: ms}}

    A persona or NPC entry may carry aliases, "Percival/Percy": any of them
    counts as the same name, and transcripts use the full one.
    """

    def __init__(self, msg: dict) -> None:
        self.id = int(msg["campaign_id"])
        self.dms = [str(u) for u in msg.get("dms") or []]
        self.players = [str(p) for p in msg.get("players") or []]
        self.character_of = {str(u): str(n) for u, n in (msg.get("characters") or {}).items() if n}
        self.personas = {str(u): [str(n) for n in v] for u, v in (msg.get("personas") or {}).items()}
        self.npcs = [str(n) for n in msg.get("npcs") or []]
        self.vocabulary = [str(w) for w in msg.get("vocabulary") or []]
        self.prompt = str(msg.get("prompt") or "")
        self.retired = {str(u): [str(n) for n in v] for u, v in (msg.get("retired") or {}).items() if v}
        self.added_at = {str(u): float(v) / 1000.0 for u, v in (msg.get("added_at") or {}).items()}
        self.cues = Cues(self.character_of)
        entries = self.npcs + [n for v in self.personas.values() for n in v]
        self.full = {a.lower(): full_name(e) for e in entries for a in aliases(e)}  # alias -> full name

    @property
    def members(self) -> list[str]:
        return self.dms + self.players

    def full_name(self, name: str | None) -> str | None:
        """A persona or NPC alias as its full name; any other name unchanged."""
        return self.full.get(name.lower(), name) if name else name

    def _listed(self) -> set[str]:
        names = set(self.character_of.values()) | {a for e in self.npcs for a in aliases(e)}
        for v in self.personas.values():
            names |= {a for e in v for a in aliases(e)}
        return names

    def known_names(self) -> set[str]:
        """Names the campaign itself lists (characters, personas and NPCs, with
        their aliases), names learned from 📝 corrections, and the capitalized
        words of the free prompt (the group's own vocabulary)."""
        names = self._listed() | set(self.vocabulary)
        names |= {_clean_name(w) for w in _TOKEN.findall(self.prompt)} - NAME_STOPWORDS
        return {n for n in names if n}

    def taken_names(self) -> set[str]:
        """Every current character, persona and NPC name and alias, lower-cased."""
        return {n.lower() for n in self._listed()}


# --------------------------------------------------------------------------
# Feature extractors (CPU, ONNX; no torch)


MODEL_PURPOSE = {
    SPEAKER_MODEL[0]: "voice fingerprint model",
    TEXT_MODEL: "text model",
}


def _model_file(repo: str, filename: str) -> str:
    """Path to a model file, after checking Hugging Face for a newer version
    (hf_hub_download falls back to the cached copy if offline)."""
    from huggingface_hub import hf_hub_download

    log(
        f"Checking Hugging Face for updates to the {MODEL_PURPOSE.get(repo, 'model')} ({repo}/{filename}). "
        "Model version check only: no audio or transcript text is sent."
    )
    return hf_hub_download(repo, filename)


def _ort_session(path: str):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


class SpeakerEmbedder:
    """WeSpeaker ResNet34: 80-bin Kaldi fbank -> 256-d L2-normalised embedding."""

    def __init__(self) -> None:
        import kaldi_native_fbank as knf
        self.knf = knf
        self.sess = _ort_session(_model_file(*SPEAKER_MODEL))
        opts = knf.FbankOptions()
        opts.frame_opts.samp_freq = 16000
        opts.frame_opts.frame_length_ms = 25
        opts.frame_opts.frame_shift_ms = 10
        opts.frame_opts.dither = 0.0
        opts.frame_opts.window_type = "hamming"
        opts.mel_opts.num_bins = 80
        self.opts = opts

    def __call__(self, audio: np.ndarray) -> np.ndarray | None:
        fb = self.knf.OnlineFbank(self.opts)
        fb.accept_waveform(16000, (audio * 32768.0).astype(np.float32).tolist())
        fb.input_finished()
        n = fb.num_frames_ready
        if n < 100:
            return None
        feats = np.stack([fb.get_frame(i) for i in range(n)]).astype(np.float32)
        feats -= feats.mean(axis=0, keepdims=True)  # per-utterance CMN: removes mic/channel colouring
        emb = self.sess.run(None, {"feats": feats[None]})[0][0]
        return (emb / (np.linalg.norm(emb) + 1e-9)).astype(np.float32)


class TextEmbedder:
    """MiniLM-L6 sentence embedding (mean-pooled, L2-normalised, 384-d)."""

    def __init__(self) -> None:
        from tokenizers import Tokenizer

        self.tok = Tokenizer.from_file(_model_file(TEXT_MODEL, "tokenizer.json"))
        self.tok.enable_truncation(max_length=128)
        self.tok.no_padding()
        self.sess = _ort_session(_model_file(TEXT_MODEL, "onnx/model.onnx"))

    def __call__(self, text: str) -> np.ndarray:
        enc = self.tok.encode(text)
        ids = np.array([enc.ids], dtype=np.int64)
        mask = np.array([enc.attention_mask], dtype=np.int64)
        types = np.zeros_like(ids)
        hidden = self.sess.run(None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": types})[0][0]
        vec = (hidden * mask[0][:, None]).sum(axis=0) / max(mask.sum(), 1)
        return (vec / (np.linalg.norm(vec) + 1e-9)).astype(np.float32)


_prosody_warned = False


def prosody(audio: np.ndarray) -> dict[str, float | None]:
    """Pitch level/range in semitones plus voice quality. All gain-independent."""
    global _prosody_warned
    out: dict[str, float | None] = dict.fromkeys(PROSODY_KEYS)
    try:
        import parselmouth
        from parselmouth.praat import call

        snd = parselmouth.Sound(audio.astype(np.float64), sampling_frequency=16000)
        f0 = snd.to_pitch(time_step=0.01, pitch_floor=60.0, pitch_ceiling=700.0).selected_array["frequency"]
        f0 = f0[f0 > 0]
        if f0.size < 20:
            return out
        st = 12.0 * np.log2(f0 / 100.0)
        out["f0_med"] = float(np.median(st))
        out["f0_iqr"] = float(np.percentile(st, 75) - np.percentile(st, 25))
        harm = snd.to_harmonicity_cc(time_step=0.01, minimum_pitch=60.0).values
        harm = harm[harm > -199]
        out["hnr"] = float(harm.mean()) if harm.size else None
        points = call(snd, "To PointProcess (periodic, cc)", 60.0, 700.0)
        out["jitter"] = call(points, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
        out["shimmer"] = call([snd, points], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
    except Exception as exc:
        if not _prosody_warned:
            _prosody_warned = True
            log(f"prosody analysis failed (further failures silent): {exc!r}")
    return {k: (None if v is None or not math.isfinite(v) else float(v)) for k, v in out.items()}


# --------------------------------------------------------------------------
# Storage

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY,          -- session start, ms since epoch (from the bot)
    campaign_id INTEGER NOT NULL,
    ended_at REAL
);
CREATE TABLE IF NOT EXISTS utterances (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id INTEGER NOT NULL,
    session_id INTEGER NOT NULL,
    user_id TEXT NOT NULL,
    started_at REAL NOT NULL,        -- seconds since epoch
    duration REAL NOT NULL,
    text TEXT NOT NULL,
    spk BLOB,                        -- speaker embedding (float32[256]) or NULL if too short
    txt BLOB NOT NULL,               -- text embedding (float32[384])
    f0_med REAL, f0_iqr REAL, hnr REAL, jitter REAL, shimmer REAL,
    voice_shift REAL,                -- 1 - cosine similarity to natural voice, at the time
    ctx_self TEXT, ctx_table TEXT,   -- recent intent of this speaker / the table: ic|ooc|none
    label TEXT,                      -- ic|ooc (training label) or NULL
    label_source TEXT,               -- reaction|trigger|voice|cue
    label_weight REAL,
    tag_intent TEXT, tag_source TEXT, tag_voice INTEGER,  -- what was shown in Discord
    message_id TEXT,
    voice_name TEXT,                 -- the name someone picked for this line in Discord ("Name this voice")
    voice_named_at REAL
);
CREATE INDEX IF NOT EXISTS utterances_user ON utterances(user_id);
CREATE INDEX IF NOT EXISTS utterances_message ON utterances(message_id);
CREATE INDEX IF NOT EXISTS utterances_session ON utterances(session_id, started_at);
CREATE INDEX IF NOT EXISTS utterances_campaign_user ON utterances(campaign_id, user_id);
CREATE INDEX IF NOT EXISTS utterances_campaign_label ON utterances(campaign_id, label);
CREATE TABLE IF NOT EXISTS voices (  -- a person's recurring put-on voices in a campaign, kept across re-clusterings
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    campaign_id INTEGER NOT NULL,
    centroid BLOB NOT NULL,          -- centre of the voice in fingerprint + pitch space
    name TEXT,                       -- the character, once learned or set by hand
    name_source TEXT,                -- learned|manual (a manual name is never replaced by a learned one)
    named_at REAL,                   -- when a manual name was set (the newest of it and picked lines wins)
    updated_at REAL
);
CREATE INDEX IF NOT EXISTS voices_owner ON voices(user_id, campaign_id);
"""


def _blob(v: np.ndarray | None) -> bytes | None:
    return None if v is None else np.asarray(v, dtype=np.float32).tobytes()


def _vec(b: bytes | None) -> np.ndarray | None:
    return None if b is None else np.frombuffer(b, dtype=np.float32)


class Store:
    def __init__(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.db = sqlite3.connect(path, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        cols = [r[1] for r in self.db.execute("PRAGMA table_info(utterances)")]
        if cols and "campaign_id" not in cols:
            self.db.close()
            raise RuntimeError(
                f"{path} is from Cuckoo 0.x (no campaigns). Convert it, or move it away to start learning afresh"
            )
        # Columns added after 1.0.0.
        for table, col, kind in (
            ("utterances", "voice_name", "TEXT"), ("utterances", "voice_named_at", "REAL"), ("voices", "named_at", "REAL"),
        ):
            have = [r[1] for r in self.db.execute(f"PRAGMA table_info({table})")]
            if have and col not in have:
                self.db.execute(f"ALTER TABLE {table} ADD COLUMN {col} {kind}")
        self.db.executescript(SCHEMA)

    def insert(self, **cols) -> int:
        keys = ",".join(cols)
        marks = ",".join("?" for _ in cols)
        return self.db.execute(f"INSERT INTO utterances ({keys}) VALUES ({marks})", tuple(cols.values())).lastrowid

    def users(self, campaign_ids: list[int] | None = None) -> list[str]:
        if campaign_ids is None:
            return [r[0] for r in self.db.execute("SELECT DISTINCT user_id FROM utterances")]
        marks = ",".join("?" for _ in campaign_ids) or "NULL"
        return [
            r[0]
            for r in self.db.execute(
                f"SELECT DISTINCT user_id FROM utterances WHERE campaign_id IN ({marks})", tuple(campaign_ids)
            )
        ]

    def campaign_ids(self) -> list[int]:
        return [r[0] for r in self.db.execute("SELECT DISTINCT campaign_id FROM utterances")]

    def voice_rows(self, user_id: str) -> list[sqlite3.Row]:
        rows = self.db.execute(
            "SELECT id, campaign_id, session_id, started_at, text, spk, f0_med, f0_iqr, hnr, jitter, shimmer, label, "
            "voice_name, voice_named_at FROM utterances WHERE user_id = ? AND spk IS NOT NULL ORDER BY id DESC LIMIT ?",
            (user_id, MAX_VOICE_ROWS),
        ).fetchall()
        return rows[::-1]

    def session_lines(self, session_ids: list[int]) -> list[sqlite3.Row]:
        """Every stored line of these sessions, all speakers, in time order."""
        if not session_ids:
            return []
        marks = ",".join("?" for _ in session_ids)
        return self.db.execute(
            f"SELECT id, session_id, user_id, started_at, text FROM utterances WHERE session_id IN ({marks}) "
            "ORDER BY session_id, started_at",
            tuple(session_ids),
        ).fetchall()

    def user_lines(self, campaign_id: int, user_id: str, since: float, limit: int = 2000) -> list[sqlite3.Row]:
        rows = self.db.execute(
            "SELECT id, session_id, user_id, started_at, text FROM utterances "
            "WHERE campaign_id = ? AND user_id = ? AND started_at >= ? ORDER BY started_at DESC LIMIT ?",
            (campaign_id, user_id, since, limit),
        ).fetchall()
        return rows[::-1]

    def voices(self, user_id: str, campaign_id: int) -> list[sqlite3.Row]:
        return self.db.execute(
            "SELECT id, centroid, name, name_source, named_at FROM voices WHERE user_id = ? AND campaign_id = ?",
            (user_id, campaign_id),
        ).fetchall()

    def voice(self, voice_id: int) -> sqlite3.Row | None:
        return self.db.execute(
            "SELECT id, user_id, campaign_id, name, name_source FROM voices WHERE id = ?", (voice_id,)
        ).fetchone()

    def save_voice(
        self, voice_id: int | None, user_id: str, campaign_id: int, centroid: np.ndarray, name: str | None,
        source: str | None, named_at: float | None = None,
    ) -> int:
        if voice_id is None:
            return self.db.execute(
                "INSERT INTO voices (user_id, campaign_id, centroid, name, name_source, named_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (user_id, campaign_id, _blob(centroid), name, source, named_at, time.time()),
            ).lastrowid
        self.db.execute(
            "UPDATE voices SET centroid = ?, name = ?, name_source = ?, named_at = ?, updated_at = ? WHERE id = ?",
            (_blob(centroid), name, source, named_at, time.time(), voice_id),
        )
        return voice_id

    def rename_voice(self, voice_id: int, name: str | None, at: float | None = None) -> None:
        now = time.time()
        # Kept when clearing too: picks made before a clear don't bring the name back.
        self.db.execute(
            "UPDATE voices SET name = ?, name_source = ?, named_at = ?, updated_at = ? WHERE id = ?",
            (name, "manual" if name else None, at or now, now, voice_id),
        )

    def message_lines(self, message_id: str) -> list[sqlite3.Row]:
        """The stored lines a Discord message carries (several, if it was packed during a burst)."""
        return self.db.execute(
            "SELECT id, campaign_id, user_id, spk, f0_med, f0_iqr, hnr, jitter, shimmer, voice_name "
            "FROM utterances WHERE message_id = ?",
            (message_id,),
        ).fetchall()

    def message_texts(self, message_id: str) -> list[sqlite3.Row]:
        """Every stored line a Discord message carries, in the order they were posted."""
        return self.db.execute(
            "SELECT id, campaign_id, user_id, text FROM utterances WHERE message_id = ? ORDER BY id", (message_id,)
        ).fetchall()

    def delete_lines(self, ids: list[int], campaign_id: int) -> int:
        if not ids:
            return 0
        marks = ",".join("?" for _ in ids)
        return self.db.execute(
            f"DELETE FROM utterances WHERE campaign_id = ? AND id IN ({marks})", (campaign_id, *ids)
        ).rowcount

    def utterance(self, utterance_id: int, campaign_id: int) -> sqlite3.Row | None:
        return self.db.execute(
            "SELECT id, user_id, text, label, label_source, label_weight, tag_voice FROM utterances "
            "WHERE id = ? AND campaign_id = ?",
            (utterance_id, campaign_id),
        ).fetchone()

    def edit_line(
        self, utterance_id: int, campaign_id: int, text: str, txt: np.ndarray, label: tuple,
    ) -> bool:
        return (
            self.db.execute(
                "UPDATE utterances SET text = ?, txt = ?, label = ?, label_source = ?, label_weight = ? "
                "WHERE id = ? AND campaign_id = ?",
                (text, _blob(txt), *label, utterance_id, campaign_id),
            ).rowcount
            == 1
        )

    def name_line(self, utterance_id: int, name: str, at: float) -> None:
        self.db.execute(
            "UPDATE utterances SET voice_name = ?, voice_named_at = ? WHERE id = ?", (name, at, utterance_id)
        )

    def labelled(self, campaign_id: int) -> list[sqlite3.Row]:
        return self.db.execute(
            "SELECT id, session_id, user_id, txt, voice_shift, ctx_self, ctx_table, label, label_source, label_weight "
            "FROM utterances WHERE campaign_id = ? AND label IS NOT NULL",
            (campaign_id,),
        ).fetchall()

    def drop_campaign(self, campaign_id: int) -> list[str]:
        """Deletes everything learned in a campaign; returns whose lines went."""
        users = self.users([campaign_id])
        self.db.execute("BEGIN")
        for table in ("utterances", "sessions", "voices"):
            self.db.execute(f"DELETE FROM {table} WHERE campaign_id = ?", (campaign_id,))
        self.db.execute("COMMIT")
        return users


# --------------------------------------------------------------------------
# Learners


HOLDOUT_FRACTION = 0.2


def _session_holdout(sessions: np.ndarray, eligible: np.ndarray) -> np.ndarray | None:
    """Hold out the most recent sessions (>= 20% of eligible rows) for checking.

    Testing on later sessions than the model trained on measures what matters:
    whether it carries over to a new night of play. A random split would test
    on near-copies of training lines (tables repeat themselves) and overstate
    accuracy. Returns None until there are at least two sessions.
    """
    order = sorted(set(sessions[eligible].tolist()), reverse=True)
    if len(order) < 2:
        return None
    need = HOLDOUT_FRACTION * eligible.sum()
    hold = np.zeros(len(sessions), dtype=bool)
    for sid in order[:-1]:  # always leave at least one session to train on
        hold |= eligible & (sessions == sid)
        if hold.sum() >= need:
            break
    return hold


def _precision_gate(p_pos: np.ndarray, truth_pos: np.ndarray) -> tuple[bool, int, float]:
    """Among held-out rows predicted positive at >= CONFIDENCE, how many are right?"""
    hit = p_pos >= CONFIDENCE
    n = int(hit.sum())
    precision = float((truth_pos & hit).sum() / n) if n else 0.0
    return (n >= MIN_HOLDOUT_HITS and precision >= CONFIDENCE), n, precision


def _logreg():
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000)


# --------------------------------------------------------------------------
# Naming put-on voices from what the table says

NAME_WINDOW_SEC = 30.0  # lines this soon before a voiced line count as evidence
NAME_DECAY_SEC = 15.0  # ...weighted down the further back they are
NAME_MIN_SESSIONS = 3  # a name must go with the voice in this many sessions
NAME_MIN_WEIGHT = 3.0  # ...with at least this much evidence in total
NAME_MIN_LIFT = 1.5  # ...said this much more around the voice than around the person's other lines
NAME_MARGIN = 2.0  # ...and beat the next candidate by this factor
SELF_INTRO_WEIGHT = 3.0  # "I am Borin", said in the voice itself
STRONG_WEIGHT = 2.0  # addressed ("Borin, ...", "I ask Borin") or introduced ("a dwarf named Borin")
COMEBACK_MIN_SPEAKERS = 2  # a returning character's name, from at least this many others (or a self-introduction)

_WORD = r"[A-Z][a-z]+(?:['’-][A-Za-z]+)?"
_TOKEN = re.compile(rf"\b{_WORD}\b")
# Single capitalized words used to address or introduce someone: how proper
# nouns are mined from the table's speech (see VoiceNamer._proper_nouns).
_STRONG = [
    re.compile(rf"(?i:\b(?:named|called|name is|name's|known as)\s+)({_WORD})"),  # introduced
    re.compile(rf"^\W*({_WORD})\s*[,!?]"),  # "Borin, what do you know?"
    re.compile(rf",\s*({_WORD})\W*$"),  # "..., Borin?"
    re.compile(
        rf"(?i:\b(?:hey|hi|hello|greetings|thanks|thank you|excuse me|ask|asks|tell|tells|"
        rf"talk to|talks to|speak to|speak with|talk with|turn to|turns to|approach|approaches)\s+)({_WORD})"
    ),
]
_INTRODUCED = r"(?:named|called|name is|name's|known as)"
_ADDRESSED = (
    r"(?:hey|hi|hello|greetings|thanks|thank you|excuse me|ask|asks|tell|tells|talk to|talks to|speak to|"
    r"speak with|talk with|turn to|turns to|approach|approaches)"
)
_SELF = r"(?:i am|i'm|my name is|my name's|the name's|they call me|you may call me|call me)"
# Capitalized words that are never a character's name.
NAME_STOPWORDS = set(
    "I I'm I'll I'd I've Im Ill Id Ive DM GM OK Okay Ok Yeah Yes Yep No Nope Oh Ah Uh Um Hmm Hey Hi Hello Well "
    "So And But Or Then Now Wait What Who Why How Where When Which This That These Those There Here It It's "
    "You You're We We're They They're He She His Her Him Them Our Your My Mine The A An Is Are Was Were Do Does "
    "Did Can Could Would Should Will Shall May Might Must Let Let's Please Thanks Sure Right Alright Actually "
    "Mr Mrs Ms Miss Sir Madam Lord Lady King Queen Master Mister Captain God Gods Dungeon Dragons D&D "
    "Monday Tuesday Wednesday Thursday Friday Saturday Sunday January February March April June July August "
    "September October November December Discord Roll Rolling Natural Nat Advantage Disadvantage".split()
)


def _clean_name(word: str) -> str:
    return re.sub(r"['’]s$", "", word)


class NameMatcher:
    """Finds candidate names in a line, whole names only, so multi-word
    personas and NPCs ("Rex the dog") work too.

    Names the campaign lists (`known`) match in any case; names mined from
    speech match only when written with a capital, as Whisper writes names.
    An alias is reported as its full name (`full`: lower-case alias -> name).
    """

    def __init__(self, names: set[str], known: set[str], full: dict[str, str] | None = None) -> None:
        full = full or {}
        self.by_lower = {n.lower(): full.get(n.lower(), n) for n in names}
        self.known = {n.lower() for n in known}
        self.ok = bool(names)
        if not self.ok:
            return
        alt = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
        name = rf"(?<![\w'’])({alt})(?:['’]s)?(?![\w])"
        self.mention = re.compile(name, re.IGNORECASE)
        self.strong = [
            re.compile(rf"\b{_INTRODUCED}\s+{name}", re.IGNORECASE),
            re.compile(rf"^\W*{name}\s*[,!?]", re.IGNORECASE),
            re.compile(rf",\s*{name}\W*$", re.IGNORECASE),
            re.compile(rf"\b{_ADDRESSED}\s+{name}", re.IGNORECASE),
        ]
        self.intro = re.compile(rf"\b{_SELF}\s+{name}", re.IGNORECASE)

    def _name(self, matched: str) -> str | None:
        key = matched.lower()
        found = self.by_lower.get(key)
        if found is None or (key not in self.known and not matched[:1].isupper()):
            return None
        return found

    def evidence(self, text: str) -> dict[str, float]:
        """{name: weight} for the names said in this line."""
        if not self.ok:
            return {}
        found: dict[str, float] = {}
        for m in self.mention.finditer(text):
            n = self._name(m.group(1))
            if n:
                found[n] = max(found.get(n, 0.0), 1.0)
        for rx in self.strong:
            for m in rx.finditer(text):
                n = self._name(m.group(1))
                if n:
                    found[n] = STRONG_WEIGHT
        return found

    def self_intros(self, text: str) -> set[str]:
        if not self.ok:
            return set()
        return {n for n in (self._name(m.group(1)) for m in self.intro.finditer(text)) if n}


class VoiceNamer:
    """Learns which character each recurring put-on voice in a campaign belongs to.

    A character's voice tends to follow its name: the DM introduces "a dwarf
    named Borin", a player asks "Borin, what do you know?", and Borin answers
    in his own voice. So every name said in the 30 s before a voiced line
    counts towards that voice, and more when it's an address, an introduction,
    or the voice introducing itself. A name is only accepted once it goes with
    the voice far more than with the person's other lines, across several
    sessions, and clearly beats every other candidate.

    Candidates: any name the campaign lists (characters, personas, NPCs, the
    free prompt) and proper nouns picked up from the table's speech. Other
    players' characters are left out.
    """

    def __init__(self, store: Store, campaign: Campaign) -> None:
        self.store = store
        self.campaign = campaign
        self.known = campaign.known_names()

    def _proper_nouns(self, lines: list[sqlite3.Row]) -> set[str]:
        """Words written capitalized mid-sentence, or used to address or introduce
        someone, at least as often as they're written in lower case. (A name used
        to address someone, "Borin, ...", is usually at the start of a sentence.)"""
        capital: dict[str, int] = defaultdict(int)
        lower: dict[str, int] = defaultdict(int)
        for line in lines:
            for rx in _STRONG:
                for w in rx.findall(line["text"]):
                    capital[_clean_name(w)] += 1
            for sentence in re.split(r"(?<=[.!?…])\s+", line["text"]):
                for i, word in enumerate(re.findall(r"[A-Za-z][A-Za-z'’-]*", sentence)):
                    word = _clean_name(word)
                    if word[0].islower():
                        lower[word] += 1
                    elif i > 0:
                        capital[word] += 1
        return {w for w, n in capital.items() if n >= 2 and lower[w.lower()] <= n}

    def names(self, user_id: str, rows: list[sqlite3.Row], clusters: np.ndarray, voices: list) -> dict:
        """{cluster: name} for the put-on voices whose name is clear. `rows` are
        this person's voiced lines in this campaign, `clusters` their clusters."""
        import bisect

        sessions = sorted({r["session_id"] for r in rows})
        lines = self.store.session_lines(sessions)
        own = self.campaign.character_of.get(user_id)
        others = {c.lower() for u, c in self.campaign.character_of.items() if u != user_id}
        names = {n for n in ((self._proper_nouns(lines) | self.known) - NAME_STOPWORDS) if n.lower() not in others}
        if not names:
            return {}
        matcher = NameMatcher(names, self.known, self.campaign.full)

        by_session: dict[int, list[sqlite3.Row]] = defaultdict(list)
        for line in lines:
            by_session[line["session_id"]].append(line)
        starts = {s: [line["started_at"] for line in ls] for s, ls in by_session.items()}
        cache: dict[int, dict[str, float]] = {}

        weight: dict = defaultdict(lambda: defaultdict(float))  # cluster -> name -> evidence
        seen_in: dict = defaultdict(lambda: defaultdict(set))  # cluster -> name -> sessions
        total: dict[str, float] = defaultdict(float)
        size: dict = defaultdict(int)
        for row, cluster in zip(rows, clusters):
            size[cluster] += 1
            t, sid = row["started_at"], row["session_id"]
            ev: dict[str, float] = {}
            ls, st = by_session[sid], starts[sid]
            for k in range(bisect.bisect_left(st, t - NAME_WINDOW_SEC), bisect.bisect_left(st, t)):
                line = ls[k]
                if line["id"] not in cache:
                    cache[line["id"]] = matcher.evidence(line["text"])
                decay = math.exp(-(t - line["started_at"]) / NAME_DECAY_SEC)
                for w, v in cache[line["id"]].items():
                    ev[w] = max(ev.get(w, 0.0), v * decay)
            for w in matcher.self_intros(row["text"]):
                ev[w] = max(ev.get(w, 0.0), SELF_INTRO_WEIGHT)
            for w, v in ev.items():
                weight[cluster][w] += v
                seen_in[cluster][w].add(sid)
                total[w] += v

        n_rows = len(rows)
        picks = []
        for cluster in voices:
            scored = []
            for w, v in weight[cluster].items():
                lift = (v / size[cluster]) / (total[w] / n_rows)
                if v >= NAME_MIN_WEIGHT and lift >= NAME_MIN_LIFT and len(seen_in[cluster][w]) >= NAME_MIN_SESSIONS:
                    scored.append((v, w))
            scored.sort(reverse=True)
            if scored and (len(scored) == 1 or scored[0][0] >= NAME_MARGIN * scored[1][0]):
                picks.append((scored[0][0], cluster, scored[0][1]))
        out, taken = {}, set()
        for _, cluster, w in sorted(picks, reverse=True):  # one voice per name; the best-supported wins
            if w not in taken or w == own:
                out[cluster] = w
                taken.add(w)
        return out


def comeback(store: Store, campaign: Campaign, user_id: str) -> str | None:
    """A re-added player's old character, once the table's speech shows it's
    back: their old name said just before they speak, by at least two other
    people with total weight NAME_MIN_WEIGHT, or the player introducing
    themselves by it. Only lines since they were re-added count. None until then."""
    import bisect

    if campaign.character_of.get(user_id):
        return None
    taken = campaign.taken_names()
    candidates = {n for n in campaign.retired.get(user_id, []) if n.lower() not in taken}
    if not candidates:
        return None
    matcher = NameMatcher(candidates, candidates)
    rows = store.user_lines(campaign.id, user_id, campaign.added_at.get(user_id, 0.0))
    if not rows:
        return None
    lines = store.session_lines(sorted({r["session_id"] for r in rows}))
    by_session: dict[int, list[sqlite3.Row]] = defaultdict(list)
    for line in lines:
        by_session[line["session_id"]].append(line)
    starts = {s: [line["started_at"] for line in ls] for s, ls in by_session.items()}

    weight: dict[str, float] = defaultdict(float)
    speakers: dict[str, set] = defaultdict(set)
    for row in rows:
        if matcher.self_intros(row["text"]):
            return next(iter(matcher.self_intros(row["text"])))
        t, ls, st = row["started_at"], by_session[row["session_id"]], starts[row["session_id"]]
        ev: dict[str, float] = {}
        for k in range(bisect.bisect_left(st, t - NAME_WINDOW_SEC), bisect.bisect_left(st, t)):
            line = ls[k]
            if line["user_id"] == user_id:
                continue
            decay = math.exp(-(t - line["started_at"]) / NAME_DECAY_SEC)
            for w, v in matcher.evidence(line["text"]).items():
                ev[w] = max(ev.get(w, 0.0), v * decay)
                speakers[w].add(line["user_id"])
        for w, v in ev.items():
            weight[w] += v
    for w in sorted(candidates, key=lambda n: -weight[n]):
        if weight[w] >= NAME_MIN_WEIGHT and len(speakers[w]) >= COMEBACK_MIN_SPEAKERS:
            return w
    return None


class CampaignVoices:
    """One person's recurring put-on voices in one campaign."""

    def __init__(self) -> None:
        self.clf = None
        self.centroids: np.ndarray | None = None
        self.ids: list[int | None] = []
        self.names: list[str | None] = []
        self.sources: list[str | None] = []
        self.lines: list[int] = []
        self.sessions: list[int] = []
        self.status = ""
        self.names_note = ""


class VoiceModel:
    """One person's natural voice (from all their campaigns) and their
    established put-on voices in each campaign."""

    def __init__(
        self, user_id: str, rows: list[sqlite3.Row], store: Store | None = None,
        namers: dict[int, VoiceNamer] | None = None,
    ) -> None:
        self.user_id = user_id
        self.natural: np.ndarray | None = None
        self.by_campaign: dict[int, CampaignVoices] = {}
        self.status = f"{len(rows)} voiced lines (needs {MIN_VOICE_ROWS} to learn a natural voice)"
        if len(rows) < MIN_VOICE_ROWS:
            return

        from sklearn.cluster import AgglomerativeClustering

        emb = np.stack([_vec(r["spk"]) for r in rows])
        pros = np.array([[np.nan if r[k] is None else r[k] for k in PROSODY_KEYS] for r in rows], dtype=np.float64)
        sessions = np.array([r["session_id"] for r in rows])
        campaigns = np.array([r["campaign_id"] for r in rows])
        ooc = np.array([r["label"] == "ooc" for r in rows])

        self.p_median = np.nan_to_num(np.nanmedian(pros, axis=0), nan=0.0)
        space = self._space(emb, pros)
        clusters = AgglomerativeClustering(
            n_clusters=None, metric="euclidean", linkage="average", distance_threshold=VOICE_CLUSTER_DIST
        ).fit_predict(space)
        labels, sizes = np.unique(clusters, return_counts=True)
        ooc_counts = np.array([ooc[clusters == c].sum() for c in labels])
        # Out-of-character lines are the cleanest sample of someone's natural voice.
        nat = labels[np.argmax(ooc_counts)] if ooc_counts.sum() >= 10 else labels[np.argmax(sizes)]
        is_nat = clusters == nat
        self.natural = space[is_nat].mean(axis=0)
        self.p_mean = np.nanmean(pros[is_nat], axis=0)
        self.p_std = np.nanstd(pros[is_nat], axis=0) + 1e-6
        self.status = f"natural voice learned from {is_nat.sum()} lines"

        for cid in sorted(set(campaigns.tolist())):
            self.by_campaign[cid] = self._campaign(
                cid, campaigns == cid, rows, emb, pros, space, clusters, labels, is_nat, sessions, store,
                (namers or {}).get(cid) if namers is not None else None,
            )

    def _campaign(self, cid, in_c, rows, emb, pros, space, clusters, labels, is_nat, sessions, store, namer):
        from sklearn.metrics import silhouette_score

        cv = CampaignVoices()
        nat = clusters[is_nat][0]
        established = [
            c
            for c in labels
            if c != nat
            and ((clusters == c) & in_c).sum() >= VOICE_MIN_LINES
            and len(set(sessions[(clusters == c) & in_c].tolist())) >= VOICE_MIN_SESSIONS
        ]
        candidates = len({c for c in clusters[in_c].tolist() if c != nat})
        if not established:
            cv.status = (
                f"{candidates} other voice cluster(s) here, "
                f"none yet seen in {VOICE_MIN_SESSIONS}+ sessions with {VOICE_MIN_LINES}+ lines"
            )
            return cv
        if store is not None:
            self._identify(cv, cid, in_c, space, clusters, established, rows, sessions, store, namer)

        use = is_nat | (np.isin(clusters, established) & in_c)
        y = ~is_nat[use]
        sample = np.flatnonzero(use)
        if sample.size > 1500:
            sample = np.random.default_rng(0).choice(sample, 1500, replace=False)
        separation = float(silhouette_score(space[sample], ~is_nat[sample], metric="euclidean"))
        if separation < VOICE_MIN_SEPARATION:
            cv.status = (
                f"{len(established)} recurring voice(s) found but not distinct enough yet "
                f"(separation {separation:.2f} < {VOICE_MIN_SEPARATION})"
            )
            return cv

        x = self._features(emb[use], pros[use])
        hold = _session_holdout(sessions[use], np.ones(int(use.sum()), dtype=bool))
        if hold is None or len(set(y[~hold].tolist())) < 2 or not hold.any():
            cv.status = f"{len(established)} recurring voice(s); waiting for more sessions to check against"
            return cv
        clf = _logreg().fit(x[~hold], y[~hold])
        ok, hits, precision = _precision_gate(clf.predict_proba(x[hold])[:, 1], y[hold])
        if not ok:
            cv.status = (
                f"{len(established)} recurring voice(s); held-out precision {precision:.0%} on {hits} confident "
                f"lines (needs {CONFIDENCE:.0%} on {MIN_HOLDOUT_HITS}+)"
            )
            return cv
        cv.clf = _logreg().fit(x, y)
        cv.status = (
            f"TAGGING: {len(established)} recurring voice(s), separation {separation:.2f}, "
            f"held-out precision {precision:.0%} on {hits} lines"
        )
        return cv

    def _identify(self, cv, cid, in_c, space, clusters, established, rows, sessions, store: Store, namer) -> None:
        """Match this clustering's put-on voices to the stored ones (clusters are
        renumbered on every re-clustering; the stored voice keeps its name), then
        name them. A name picked for one of the voice's lines in Discord, or set
        by hand in the panel, comes first, the newest of them winning; otherwise
        the character the table's speech makes clear."""
        centroids = np.stack([space[(clusters == c) & in_c].mean(axis=0) for c in established])
        stored = [
            (s["id"], _vec(s["centroid"]), s["name"], s["name_source"], s["named_at"])
            for s in store.voices(self.user_id, cid)
        ]
        used: set[int] = set()
        ids: list[int | None] = []
        names: list[str | None] = []
        sources: list[str | None] = []
        named_at: list[float | None] = []
        for centroid in centroids:
            near = [
                (float(np.linalg.norm(v - centroid)), vid, name, source, at)
                for vid, v, name, source, at in stored
                if vid not in used and v.shape == centroid.shape
            ]
            near = [n for n in near if n[0] < VOICE_CLUSTER_DIST]
            if near:
                _, vid, name, source, at = min(near)
                used.add(vid)
                ids.append(vid)
                names.append(name)
                sources.append(source)
                named_at.append(at)
            else:
                ids.append(None)
                names.append(None)
                sources.append(None)
                named_at.append(None)
        if namer is not None:
            idx = np.flatnonzero(in_c)
            learned = namer.names(self.user_id, [rows[i] for i in idx], clusters[idx], established)
        else:
            learned = {}
        for k, c in enumerate(established):
            picked = [
                (rows[i]["voice_named_at"] or 0.0, rows[i]["voice_name"])
                for i in np.flatnonzero((clusters == c) & in_c)
                if rows[i]["voice_name"]
            ]
            if picked:
                at, name = max(picked)
                if (named_at[k] or 0.0) <= at:  # newer than the last naming or clearing by hand
                    names[k], sources[k], named_at[k] = name, "manual", at
            if sources[k] != "manual" and c in learned:
                names[k], sources[k] = learned[c], "learned"
            ids[k] = store.save_voice(ids[k], self.user_id, cid, centroids[k], names[k], sources[k], named_at[k])
        cv.centroids = centroids
        cv.ids = ids
        cv.names = names
        cv.sources = sources
        cv.lines = [int(((clusters == c) & in_c).sum()) for c in established]
        cv.sessions = [len(set(sessions[(clusters == c) & in_c].tolist())) for c in established]
        own = namer.campaign.character_of.get(self.user_id) if namer else None
        named = [f"{n} (own character)" if n == own else n for n in names if n]
        unnamed = len(names) - len(named)
        parts = ([", ".join(named)] if named else []) + ([f"{unnamed} not named yet"] if unnamed else [])
        cv.names_note = f". Voices: {'; '.join(parts)}"

    def campaign_status(self, cid: int) -> str:
        cv = self.by_campaign.get(cid)
        if cv is None:
            return self.status
        return f"{self.status}; {cv.status}{cv.names_note}"

    def voice_of(self, spk: np.ndarray, pros: dict, cid: int) -> int | None:
        """Which of this campaign's established put-on voices a line is in
        (its index), or None: nearer the natural voice, or none close enough."""
        cv = self.by_campaign.get(cid)
        if self.natural is None or cv is None or cv.centroids is None or not len(cv.centroids):
            return None
        point = self._space(spk[None], self._row(pros))[0]
        dist = np.linalg.norm(cv.centroids - point, axis=1)
        k = int(np.argmin(dist))
        if dist[k] >= VOICE_CLUSTER_DIST or dist[k] >= np.linalg.norm(point - self.natural):
            return None
        return k

    def rename(self, voice_id: int, name: str | None) -> None:
        for cv in self.by_campaign.values():
            for k, vid in enumerate(cv.ids):
                if vid == voice_id:
                    cv.names[k] = name
                    cv.sources[k] = "manual" if name else None

    def _space(self, emb: np.ndarray, pros: np.ndarray) -> np.ndarray:
        """Fingerprint plus weighted prosody offsets from this person's median."""
        offsets = np.nan_to_num(pros - self.p_median, nan=0.0) * PROSODY_WEIGHTS
        return np.hstack([emb, offsets])

    def _features(self, emb: np.ndarray, pros: np.ndarray) -> np.ndarray:
        z = np.nan_to_num((pros - self.p_mean) / self.p_std, nan=0.0)
        return np.hstack([emb, np.clip(z, -5, 5)])

    @staticmethod
    def _row(pros: dict) -> np.ndarray:
        return np.array([[np.nan if pros.get(k) is None else pros[k] for k in PROSODY_KEYS]], dtype=np.float64)

    def shift(self, spk: np.ndarray, pros: dict) -> float | None:
        """Distance from this person's natural voice (fingerprint + pitch)."""
        if self.natural is None:
            return None
        return float(np.linalg.norm(self._space(spk[None], self._row(pros))[0] - self.natural))

    def predict(self, spk: np.ndarray, pros: dict, cid: int) -> tuple[bool, float | None, str | None]:
        """(putting on one of this campaign's voices?, confidence, the character's name if known)."""
        cv = self.by_campaign.get(cid)
        if cv is None or cv.clf is None:
            return False, None, None
        p = float(cv.clf.predict_proba(self._features(spk[None], self._row(pros)))[0, 1])
        if p < CONFIDENCE:
            return False, p, None
        name = None
        if cv.centroids is not None:
            point = self._space(spk[None], self._row(pros))[0]
            name = cv.names[int(np.argmin(np.linalg.norm(cv.centroids - point, axis=1)))]
        return True, p, name


CTX_VALUES = ("ic", "ooc", "none")


class IntentModel:
    """In character (ic) vs out of character (ooc), for one campaign."""

    def __init__(self) -> None:
        self.clf = None
        self.users: list[str] = []
        self.enabled = {"ic": False, "ooc": False}
        self.status = "not trained yet"

    def _features(self, txt, shift, ctx_self, ctx_table, user_id) -> np.ndarray:
        extra = [0.0 if shift is None else shift, 0.0 if shift is None else 1.0]
        extra += [float(ctx_self == v) for v in CTX_VALUES] + [float(ctx_table == v) for v in CTX_VALUES]
        extra += [float(user_id == u) for u in self.users]
        return np.concatenate([txt, np.array(extra, dtype=np.float32)])

    def train(self, rows: list[sqlite3.Row]) -> None:
        counts = {lab: sum(1 for r in rows if r["label"] == lab) for lab in ("ic", "ooc")}
        if min(counts.values()) < INTENT_MIN_LABELS:
            self.clf = None
            self.status = (
                f"learning: {counts['ic']} in-character / {counts['ooc']} out-of-character labels "
                f"(needs {INTENT_MIN_LABELS} of each)"
            )
            return
        self.users = sorted({r["user_id"] for r in rows})
        x = np.stack(
            [self._features(_vec(r["txt"]), r["voice_shift"], r["ctx_self"], r["ctx_table"], r["user_id"]) for r in rows]
        )
        y = np.array([r["label"] == "ooc" for r in rows])
        w = np.array([r["label_weight"] or 1.0 for r in rows])
        strong = np.array([r["label_source"] in STRONG_SOURCES for r in rows])
        hold = _session_holdout(np.array([r["session_id"] for r in rows]), strong)
        if hold is None or len(set(y[~hold].tolist())) < 2:
            self.clf = None
            self.status = f"learning: {counts['ic']} IC / {counts['ooc']} OOC labels (needs labels from 2+ sessions)"
            return

        clf = _logreg().fit(x[~hold], y[~hold], sample_weight=w[~hold])
        p = clf.predict_proba(x[hold])[:, 1]
        ok_ooc, n_ooc, prec_ooc = _precision_gate(p, y[hold])
        ok_ic, n_ic, prec_ic = _precision_gate(1.0 - p, ~y[hold])
        self.enabled = {"ooc": ok_ooc, "ic": ok_ic}
        self.clf = _logreg().fit(x, y, sample_weight=w)
        accuracy = float(np.mean((p >= 0.5) == y[hold]))
        state = "TAGGING" if (ok_ooc or ok_ic) else "learning"
        self.status = (
            f"{state}: {counts['ic']} IC / {counts['ooc']} OOC labels; on newer sessions it gets {accuracy:.0%} right "
            f"overall. Confident calls: IC {n_ic} at {prec_ic:.0%}{' ok' if ok_ic else ''}, "
            f"OOC {n_ooc} at {prec_ooc:.0%}{' ok' if ok_ooc else ''} (tags need {CONFIDENCE:.0%} on {MIN_HOLDOUT_HITS}+)"
        )

    def predict(self, txt, shift, ctx_self, ctx_table, user_id) -> tuple[str | None, float | None]:
        if self.clf is None:
            return None, None
        p = float(self.clf.predict_proba(self._features(txt, shift, ctx_self, ctx_table, user_id)[None])[0, 1])
        if p >= CONFIDENCE and self.enabled["ooc"]:
            return "ooc", p
        if 1.0 - p >= CONFIDENCE and self.enabled["ic"]:
            return "ic", 1.0 - p
        return None, None


class Learner:
    def __init__(self) -> None:
        started = time.perf_counter()
        self.store = Store(os.path.join(DATA_DIR, "cuckoo.db"))
        self.triggers = Triggers()
        self.campaigns: dict[int, Campaign] = {}
        self.speaker = SpeakerEmbedder()
        self.text = TextEmbedder()
        self.intents: dict[int, IntentModel] = {}
        self.voices: dict[str, VoiceModel] = {}
        # Per live session, so two sessions at once never mix.
        self.mode: dict[tuple[int, str], tuple[str, float]] = {}  # (session, user) -> (label, end) for carry-over
        self.recent: dict[int, list[tuple[float, str, str]]] = defaultdict(list)  # session -> (end, user, intent)
        self.new_labels: dict[int, int] = defaultdict(int)
        self.new_voiced: dict[str, int] = defaultdict(int)
        self.pending_retrain: set[int] = set()
        for cid in self.store.campaign_ids():
            self._train_intent(cid)
        # Names come with the campaign messages, after startup: until then
        # voices keep the names they already had.
        for user_id in self.store.users():
            self._recluster(user_id, naming=False)
        log(f"ready in {time.perf_counter() - started:.1f}s; {len(self.intents)} campaign(s), {len(self.voices)} people")

    def campaign(self, cid: int) -> Campaign:
        c = self.campaigns.get(cid)
        if c is None:  # lines before the bot described it: no names known yet
            c = self.campaigns[cid] = Campaign({"campaign_id": cid})
        return c

    def set_campaign(self, msg: dict) -> None:
        c = Campaign(msg)
        self.campaigns[c.id] = c

    def drop_campaign(self, cid: int) -> None:
        users = self.store.drop_campaign(cid)
        self.campaigns.pop(cid, None)
        self.intents.pop(cid, None)
        self.pending_retrain.discard(cid)
        for user_id in users:
            self._recluster(user_id)
        log(f"campaign {cid} forgotten ({len(users)} people's lines)")

    def _train_intent(self, cid: int) -> None:
        self.intents.setdefault(cid, IntentModel()).train(self.store.labelled(cid))
        self.new_labels[cid] = 0

    def _recluster(self, user_id: str, naming: bool = True) -> None:
        namers = None
        if naming:
            cids = {r["campaign_id"] for r in self.store.voice_rows(user_id)}
            namers = {cid: VoiceNamer(self.store, self.campaign(cid)) for cid in cids if cid in self.campaigns}
        self.voices[user_id] = VoiceModel(user_id, self.store.voice_rows(user_id), self.store, namers)
        self.new_voiced[user_id] = 0

    def _context(self, session_id: int, user_id: str, at: float) -> tuple[str, str]:
        recent = self.recent[session_id] = [r for r in self.recent[session_id] if at - r[0] <= CONTEXT_SEC]
        mine = [r[2] for r in recent if r[1] == user_id]
        table = [r[2] for r in recent if r[1] != user_id]
        return (mine[-1] if mine else "none"), (table[-1] if table else "none")

    def session(self, session_id: int, cid: int, ended: bool = False, retrain_now: bool = True) -> None:
        self.store.db.execute("INSERT OR IGNORE INTO sessions (id, campaign_id) VALUES (?, ?)", (session_id, cid))
        if not ended:
            return
        self.store.db.execute("UPDATE sessions SET ended_at = ? WHERE id = ?", (time.time(), session_id))
        self.recent.pop(session_id, None)
        for key in [k for k in self.mode if k[0] == session_id]:
            del self.mode[key]
        if retrain_now:
            self.retrain([cid])
        else:
            self.pending_retrain.add(cid)  # the bot asks for it once it's idle

    def retrain(self, cids: list[int] | None = None) -> None:
        """Retrains these campaigns (default: any held back), and re-clusters
        their people. Clustering is per person, across their campaigns."""
        if cids is None:
            cids = sorted(self.pending_retrain)
        if not cids:
            return
        t = time.perf_counter()
        for cid in cids:
            self._train_intent(cid)
            self.pending_retrain.discard(cid)
        users = self.store.users(cids)
        for user_id in users:
            self._recluster(user_id)
        log(f"retrained {len(cids)} campaign(s), {len(users)} people in {time.perf_counter() - t:.1f}s")

    def process(
        self, *, audio: np.ndarray, text: str, user_id: str, campaign_id: int, session_id: int,
        started_at: float, ended_at: float,
    ) -> dict:
        cid = campaign_id
        camp = self.campaign(cid)
        self.session(session_id, cid)
        duration = len(audio) / 16000.0
        spk = self.speaker(audio) if duration >= MIN_VOICE_AUDIO_SEC else None
        pros = prosody(audio) if spk is not None else dict.fromkeys(PROSODY_KEYS)
        txt = self.text(self.triggers.strip(text) or text)
        ctx_self, ctx_table = self._context(session_id, user_id, started_at)

        # 1. Explicit: a trigger phrase, or a continuation of the previous triggered utterance.
        key = (session_id, user_id)
        label = self.triggers.detect(text)
        if label is None:
            carried = self.mode.get(key)
            if carried and started_at - carried[1] <= MODE_CONTINUE_SEC:
                label = carried[0]
        if label:
            self.mode[key] = (label, ended_at)
        else:
            self.mode.pop(key, None)

        # 2. Learned voice, this campaign's.
        vm = self.voices.get(user_id)
        shift = vm.shift(spk, pros) if (vm and spk is not None) else None
        is_voice, _, voice_name = vm.predict(spk, pros, cid) if (vm and spk is not None) else (False, None, None)
        voice_name = camp.full_name(voice_name)  # "Percy", named by hand -> "Percival"
        if voice_name and voice_name == camp.character_of.get(user_id):
            voice_name = None  # their own character's voice: the line already carries that name

        # 3. Learned intent (only shown when no explicit trigger).
        intent = self.intents.setdefault(cid, IntentModel())
        pred, conf = intent.predict(txt, shift, ctx_self, ctx_table, user_id)
        tag, source = (label, "trigger") if label else (pred, "model" if pred else None)

        cue = None if label else camp.cues.detect(text, user_id)
        if label:
            train = (label, "trigger", 1.0)
        elif cue and not is_voice:
            train = ("ooc", "cue", cue[0])  # table talk: mechanics, talking about a character
        elif is_voice and not cue:
            train = ("ic", "voice", WEAK_WEIGHT)  # putting on a voice suggests in character
        else:
            train = (None, None, None)

        utterance_id = self.store.insert(
            campaign_id=cid, session_id=session_id, user_id=user_id, started_at=started_at, duration=duration,
            text=text, spk=_blob(spk), txt=_blob(txt), **pros, voice_shift=shift, ctx_self=ctx_self,
            ctx_table=ctx_table, label=train[0], label_source=train[1], label_weight=train[2],
            tag_intent=tag, tag_source=source, tag_voice=int(is_voice),
        )
        if tag:
            self.recent[session_id].append((ended_at, user_id, tag))

        if label:
            self.new_labels[cid] += 1
            if self.new_labels[cid] >= RETRAIN_EVERY:
                self._train_intent(cid)
        if spk is not None:
            self.new_voiced[user_id] += 1
            if self.new_voiced[user_id] >= RECLUSTER_EVERY:
                self._recluster(user_id)

        out = {
            "utterance_id": utterance_id,
            "intent": tag,
            "intent_source": source,
            "intent_conf": None if conf is None else round(conf, 3),
            "voice": bool(is_voice),
            "voice_name": voice_name,
        }
        if user_id in camp.players and camp.retired.get(user_id) and not camp.character_of.get(user_id):
            back = comeback(self.store, camp, user_id)
            if back:
                out["character_back"] = back
        return out

    def link(self, utterance_id: int, message_id: str) -> None:
        self.store.db.execute("UPDATE utterances SET message_id = ? WHERE id = ?", (message_id, utterance_id))

    def label_message(self, message_id: str, label: str) -> bool:
        """A 🎭/💬 reaction: the strongest label. Last reaction wins."""
        if label not in ("ic", "ooc"):
            return False
        rows = self.store.db.execute("SELECT id, campaign_id FROM utterances WHERE message_id = ?", (message_id,)).fetchall()
        if len(rows) != 1:
            return False
        self.store.db.execute(
            "UPDATE utterances SET label = ?, label_source = 'reaction', label_weight = 1.0 WHERE id = ?",
            (label, rows[0]["id"]),
        )
        cid = rows[0]["campaign_id"]
        self.new_labels[cid] += 1
        if self.new_labels[cid] >= RETRAIN_EVERY:
            self._train_intent(cid)
        return True

    def voices_of(self, cid: int, user_id: str) -> list[dict]:
        """A person's recurring voices in a campaign, for the panel's Voices screen."""
        vm = self.voices.get(user_id)
        cv = vm.by_campaign.get(cid) if vm else None
        if cv is None:
            return []
        return [
            {"voice_id": vid, "name": name, "name_source": source, "lines": lines, "sessions": sessions}
            for vid, name, source, lines, sessions in zip(cv.ids, cv.names, cv.sources, cv.lines, cv.sessions)
            if vid is not None
        ]

    def _line(self, message_id: str, campaign_id: int | None = None) -> tuple[str, sqlite3.Row | None]:
        rows = self.store.message_lines(message_id)
        if campaign_id is not None:
            rows = [r for r in rows if r["campaign_id"] == campaign_id]
        if not rows:
            return "unknown", None
        if len(rows) > 1:
            return "several", None
        if rows[0]["spk"] is None:
            return "short", rows[0]
        return "ok", rows[0]

    def line_info(self, message_id: str) -> dict:
        """Whose line a Discord message is, for "Name this voice": status ok |
        unknown (not a stored line) | several (packed) | short (too short to
        fingerprint)."""
        status, row = self._line(message_id)
        out = {"status": status}
        if row is not None:
            out.update(campaign_id=row["campaign_id"], user_id=row["user_id"], name=row["voice_name"])
        return out

    def name_line(self, message_id: str, campaign_id: int, name: str) -> dict:
        """Names the voice of one line: kept on the line, and given at once to
        the learned voice it belongs to, if any. Returns {status, voice: bool,
        lines: how many of that voice's lines}."""
        status, row = self._line(message_id, campaign_id)
        if status != "ok":
            return {"status": status}
        name = name.strip()
        if not name:
            return {"status": "unknown"}
        now = time.time()
        self.store.name_line(row["id"], name, now)
        vm = self.voices.get(row["user_id"])
        pros = {k: row[k] for k in PROSODY_KEYS}
        k = vm.voice_of(_vec(row["spk"]), pros, campaign_id) if vm else None
        if k is None:
            return {"status": "ok", "voice": False}
        cv = vm.by_campaign[campaign_id]
        if cv.ids[k] is not None:
            self.store.rename_voice(cv.ids[k], name, now)
        cv.names[k], cv.sources[k] = name, "manual"
        return {
            "status": "ok", "voice": True, "tagging": cv.clf is not None,
            "lines": cv.lines[k] if k < len(cv.lines) else None,
        }

    def message_lines(self, message_id: str) -> list[dict]:
        """The stored lines of a Discord message, for deleting or editing them from Discord."""
        return [
            {"utterance_id": r["id"], "campaign_id": r["campaign_id"], "user_id": r["user_id"], "text": r["text"]}
            for r in self.store.message_texts(message_id)
        ]

    def delete_lines(self, utterance_ids: list[int], campaign_id: int) -> int:
        """Forgets lines deleted in Discord (❌). Their voices drop out at the next re-clustering."""
        return self.store.delete_lines([int(i) for i in utterance_ids], campaign_id)

    def edit_line(self, utterance_id: int, campaign_id: int, text: str) -> bool:
        """A line corrected in Discord (📝): its text, and what's learned from
        it. A label read from the old text (a trigger phrase, table talk) is
        worked out again from the new one, as process() would; a 🎭/💬 reaction
        and a trigger carried over from the line before are kept."""
        text = text.strip()
        row = self.store.utterance(utterance_id, campaign_id)
        if not text or row is None:
            return False
        label = (row["label"], row["label_source"], row["label_weight"])
        trigger = self.triggers.detect(text)
        carried = row["label_source"] == "trigger" and self.triggers.detect(row["text"]) is None
        if row["label_source"] == "reaction" or (carried and trigger is None):
            pass
        elif trigger:
            label = (trigger, "trigger", 1.0)
        else:
            cue = self.campaign(campaign_id).cues.detect(text, row["user_id"])
            voiced = bool(row["tag_voice"])
            if cue and not voiced:
                label = ("ooc", "cue", cue[0])
            elif voiced and not cue:
                label = ("ic", "voice", WEAK_WEIGHT)
            else:
                label = (None, None, None)
        txt = self.text(self.triggers.strip(text) or text)
        return self.store.edit_line(utterance_id, campaign_id, text, txt, label)

    def rename_voice(self, voice_id: int, name: str | None, campaign_id: int, user_id: str) -> bool:
        """Renames one of `user_id`'s voices in `campaign_id` (refused for anyone else's)."""
        row = self.store.voice(voice_id)
        if row is None or row["campaign_id"] != campaign_id or row["user_id"] != user_id:
            return False
        name = (name or "").strip() or None
        self.store.rename_voice(voice_id, name)
        vm = self.voices.get(row["user_id"])
        if vm:
            vm.rename(voice_id, name)
        return True

    def status(self, cid: int) -> dict:
        camp = self.campaign(cid)
        intent = self.intents.get(cid)
        return {
            "intent": intent.status if intent else "not trained yet",
            "voices": {u: self.voices[u].campaign_status(cid) for u in camp.members if u in self.voices},
        }
