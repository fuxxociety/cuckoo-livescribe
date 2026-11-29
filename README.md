# Cuckoo: live D&D scribe for Discord

Cuckoo sits in your voice channel and transcribes each player separately, posting one line per
utterance (`**Name:** what they said`) about 1–3 s after the speaker stops.

One Cuckoo serves several servers, each with any number of campaigns, set up in Discord with
`/cuckoo setup`. It runs on one GPU, so sessions are booked like a schedule.

```
Discord voice (one encrypted stream per user)
  └─ Node bot (discord.js + @discordjs/voice, handles DAVE)
       ├─ bot accounts in voice are ignored
       ├─ per-user Opus decode → split into utterances on silence
       ├─ Python worker (faster-whisper on the GPU, Silero VAD, prompt-echo filter)
       └─ batched posts to a per-session thread in the campaign's scribe channel
```

## Requirements

- **12 GB free disk space** for the Python packages, GPU runtime and models (see [Volumes](#volumes)).
  Models download at startup, and a quick test run (a few seconds) catches GPU problems then.
  After that, Whisper uses the GPU (about 2–3 GB of its memory) only while a session runs: it loads
  in a second or two when one starts and leaves 30 s after the last one ends.
- **GPU** with its drivers installed:
  * NVIDIA: GeForce RTX 2060 or newer (CUDA Compute Capability 7.5+), driver 525+.
  * AMD: Radeon RX 7600 or newer (RDNA 3 / ROCm).
- **Docker:**
  * NVIDIA: Docker Desktop with the WSL2 backend on Windows, or Docker Engine plus the NVIDIA
    Container Toolkit on Linux.
  * AMD (Linux only): Docker Engine with the `amdgpu` kernel driver. Docker Desktop on Windows
    can't pass AMD GPUs into containers.

## Setup

1. **Create the bot** at <https://discord.com/developers/applications>: **Bot** → *Reset Token*,
   and copy the token. No privileged intents are needed.
2. **Configure:** copy `config/cuckoo.ini.example` to `config/cuckoo.ini` and put the token in it.
   Rename the compose file for your GPU to `docker-compose.yml`: `docker-compose.cuda.yml`
   (NVIDIA) or `docker-compose.amd.yml` (AMD).
3. **Run:** `docker compose up -d`; watch it with `docker compose logs -f`. After editing
   `cuckoo.ini`, run `docker compose up -d --force-recreate`.
   Docker restarts it only after crashes and network errors; a `FATAL:` error stays stopped (see
   [Troubleshooting](#troubleshooting)). After a reboot, run `docker compose up -d` again.

**Updating:** `docker compose pull`, then `docker compose up -d`. From 0.x: start from a fresh copy
of `cuckoo.ini.example` (only the token carries over) and move `data/cuckoo.db` away; 0.x learning
isn't converted.

Without Docker (NVIDIA only): Node 24.15+ and uv, then `npm install`, `npm run setup:worker`,
`npm start`.

## Quick start

With the bot configured and running with its API key:

1. **Invite it:** Have one of the admins on your discord server visit the link the bot logs at startup to invite the bot to the server. Or use this link with YOUR_APP_ID from discord's bot API portal and pick the server.
2. **Create the campaign:** `/cuckoo setup` → **New campaign**: a name, and how many the group must be in voice before Cuckoo will auto-join.
3. **Channels** (in the campaign's **Change…** menu): pick the voice channel, then the scribe channel, or use **Create scribe channel**. Verify to confirm: React ✅ to Cuckoo's post in the channel.
4. **People:** **Edit DMs and players**. Give each player a character with **Set character for…** → **Edit**, or let players use **My character** on the campaign screen.
5. **Schedule:** pick the time zone, then **Add slot**: days (`fri`), start (`8pm`), end (`midnight`).

Done: Cuckoo will watch the voice channel from 5 minutes before each timeslot, and will join once enough of the campaign's people are in the voice channel. It will post lines as `DM` (`<name>-DM` with several DMs) and the characters' names. To start manually without waiting, join the voice channel and run `/cuckoo start`.

## Using it

**`/cuckoo setup`** opens a private panel. Everyone sees each campaign's channels, DM, characters
and session times.

Discord admins can change everything, including creating and deleting campaigns
A campaign's DMs can change everything in their campaign, including recognized NPC names
A campaign's registered player can change their own character, personas (companions, pets, items) and voice names

- **Scribe channel:** one per campaign. Only the ✅ of whoever picked it counts, within 24 hours;
  until then nothing else is posted there.
- **Session times** are weekly slots, entered in any time zone.
  From 5 minutes before a slot, once the campaign's minimum number of its DMs and players are in
  its voice channel, Cuckoo joins. Each slot gets one `Session YYYY-MM-DD` thread, dated by the
  slot's start; rejoining during the slot continues it. Cuckoo leaves `[activation] leave_after_sec`
  (60 s) after the channel empties. Past the slot's end it keeps going until the channel empties or
  another campaign's slot starts (5 minutes into it, if that's on another server).
- **Slots can't overlap** another campaign's anywhere on the instance (with `max_sessions = 1`),
  and never overlap on the same server. They may touch: one ending at 8 PM, the next starting at
  8 PM. A refused slot will display the campaign, server and time it clashes with.
- **Personas and NPCs** can have several names, `Percival/Percy`: any of them is recognized.
- **Guests:** anyone in voice who isn't one of the campaign's DMs or players, or an appointed admin
  is transcribed under their Discord name. Nothing about them is stored. Bot accounts are never
  transcribed.
- `/cuckoo start` (DMs and admins): starts the campaign whose voice channel you're in. Outside
  the campaign's slots it doesn't count toward `max_sessions` or stop for other servers' bookings;
  a slot on its own server takes over.
- `/cuckoo stop` (For privacy, anyone in that voice channel can issue): The bot leaves voice and stops listening. Auto-join stays paused until the slot ends or the channel empties.
- `/cuckoo status`: what's recording, the transcriber and the next sessions; DMs and admins
  also see learning progress.
- **Fixing lines:** react ❌ to delete a line, or 📝 to edit it: Cuckoo sends you the line privately,
  and your reply there (within 10 minutes; `cancel` to leave it) replaces its text; then the line's
  📝 reactions are cleared (needs Manage Messages). Players can fix
  their own lines, the campaign's DMs and admins any line. Cuckoo's learning drops deleted lines and
  uses edited text. Players need `[learning] enabled` for this (it's how Cuckoo knows whose line it
  is) and DMs from server members allowed.
- **A removed player's** character and personas are kept aside. If they're re-added, they show
  under their Discord name until the old character is set again or the table keeps calling them by
  it, which Cuckoo notes in the thread.

Tell your players the session is transcribed. The bot doesn't hide: if it's not in voice, it's not
listening.

### Sharing your bot with other servers

Turn **Public Bot** on (Developer Portal → Bot) and give their server's admin the invite link. When
Cuckoo is added to a server, it DMs you (the bot application's owner) with the server and, if it can
tell, who asked, plus **Approve** and **Deny**. Until you approve, it does nothing there; unanswered,
it leaves after 3 days. Servers you own, and servers it was in before this, need no approval. You
must share a server with the bot to get its DMs.

Once approved, on your instance:

- their slots compete with yours (see **Slots can't overlap**), so each side can see the other's
  campaign names;
- what Cuckoo learns about their players' voices is stored in your `data/` folder;
- you have no rights on their server, and they depend on your machine being up.

## Learning: in character vs out of character, and put-on voices

Learned per campaign, except each person's natural voice, which is shared across their campaigns.

- **Put-on voices:** a voice that recurs is marked 🗣️. It gets a character's name once the table
  keeps saying that name just before the voice speaks ("Borin, what do you know?"), in 3+ sessions:
  `🗣️ *(DM)* **Borin:** Welcome, travellers.` Characters, personas, NPCs and the campaign prompt
  always count as names.
- **Naming a voice yourself:** on one of its lines, react 🏷️ or use the line's **Apps → Name this
  voice** (right-click; long-press on mobile), and pick a name: the speaker's character or personas,
  or an NPC for a DM's line. The speaker, the campaign's DMs and admins can. The name goes to every
  line in that voice once Cuckoo has learned it, and a learned name never replaces it; the newest
  pick wins. A line posted together with others during a burst can't be named.
- **Spoken triggers** tag a line at once: "out of character", "above table", "OOC", "table talk",
  a line starting "DM, …", "in character", "back in character", "my character says". The lists
  are under `[learning]`.
- **Table talk** (mechanics like "roll Arcana" or "DC 15", talking *about* a character) trains the
  model as out of character without being tagged.
- **Reactions** teach it fastest: react 🎭 (in character: speaking *as* a character) or 💬 (out of
  character) on a line. Only lines in active threads count.
- **Learned tags appear only after a strict check:** a tag type turns on once it's right
  `tag_confidence` (95%) of the time on held-back recent sessions, after `intent_min_labels` (300)
  labels of each kind; put-on voices must recur in `voice_min_sessions` (8). Expect many sessions
  first.

## Volumes

- `/config`: `cuckoo.ini` (read-only)
- `/data`: campaign settings (`settings.db`) and what's been learned, including voice prints
  (`cuckoo.db`). No audio is ever stored.
- `/deps`: Python 3.12, transcription packages and the GPU runtime (3–5 GB)
- `/models`: Whisper and learning models (1.5–2 GB)

## Tuning (`config/cuckoo.ini`)

- `[whisper] model`: `medium.en` by default; `large-v3-turbo` is more accurate and still fast on a
  12 GB card.
- `[whisper] max_sessions`: scheduled sessions at once across all servers (default 1). Higher lets
  that many campaigns' slots overlap.
- `[audio] silence_ms`: lower posts sooner but splits more sentences.
- `[audio] max_utterance_sec`: longer speech is cut at the quietest point.
- `[activation] timezone`: shows session times and dates the threads.
- `[learning] enabled`: `off` turns voice fingerprinting and learning off.
- Names you correct with 📝 (capitalized words the correction adds) go into Whisper's prompt for
  that campaign on their own, after the names set in the panel.
- Place names Whisper misspells go in the campaign's prompt (panel → General); characters,
  personas and NPCs are added on their own.

## Troubleshooting

- **Nobody gets transcribed:** the bot must not be server-deafened, and the player must actually
  transmit (their speaking ring lights up).
- **Words cut off at the start:** Cuckoo hears what you hear; the speaker should lower their Discord
  input sensitivity.
- **Cuckoo doesn't join at session time:** the panel marks what's missing with ⚠ (a channel, a
  scribe channel waiting for ✅, a bot permission).
- **"Create scribe channel" refused:** the bot needs Manage Channels in the voice channel's category
  (or on the server, if it has none).
- **Can't register /cuckoo:** re-invite with the link from the log.
- **No GPU passed into the container:** NVIDIA: check `docker run --rm --gpus all ubuntu
  nvidia-smi`. Otherwise see [Requirements](#requirements).
- **GPU found, but the container isn't allowed to use it:** AMD: the device files' permissions
  don't let their group in (normally 0660, group `render`), or the container runs with `--user`.
- **AMD GPU not supported by Whisper's runtime:** `[amd] gfx_override` may help.
- **GPU driver not responding:** NVIDIA: reinstall or update the driver, then restart Docker. AMD:
  update the kernel.
- **GPU found, but Whisper can't use it:** CUDA or ROCm failed, or the GPU doesn't support
  `[whisper] compute_type`.
- **GPU out of memory / GPU memory too small for *model*:** if loading fails, it falls back to the
  CPU. Pick a smaller `[whisper] model`, or close other apps using the GPU.
- **Unknown Whisper model:** `[whisper] model` isn't a name faster-whisper knows.
- **Data folder not mounted:** with `docker run`, add `-v <cuckoo folder>/data:/data`.

## Planned Features (Wishlist)

- Post-session LLM recap (NPCs, locations, loot) to a recap channel
- Give players ability to 'opt-out' - resulting in a generic "<playername> spoke" instead of transcribed text.

## License

GPL-3.0-or-later (see [LICENSE](LICENSE)). The voice-learning features use
[Parselmouth](https://github.com/YannickJadoul/Parselmouth) (Praat), which is GPLv3.
