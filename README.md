# Cuckoo: live D&D scribe for Discord

Cuckoo sits in your voice channel and transcribes speech to text for each player separately. As
the session runs, it posts one line per utterance (`**Name:** what they said`)
to a text channel in the same server, each one about 1–3 s after the speaker stops speaking.

```
Discord voice (one encrypted stream per user)
  └─ Node bot (discord.js + @discordjs/voice, handles DAVE)
       ├─ Bot voice streams are ignored completely
       ├─ per-user Opus decode → utterance splits stream when silence detected
       │    (long monologues are cut at the quietest point, max 25 s)
       ├─ Python worker (faster-whisper on the GPU, Silero VAD, prompt-echo filter)
       └─ batched posts to a per-session thread in the scribe channel
```

Transcribed speaker names come from Discord itself: each user's audio arrives as its own
stream.

## Requirements

- **12 GB free disk space** for storing the Whisper voice fingerprint model:
  Wespeaker/wespeaker-voxceleb-resnet34-LM/voxceleb_resnet34_LM.onnx
- **Compute-Capable GPU with selected compute platform drivers installed**
  (required for Whisper transcription acceleration):
  * NVIDIA: GeForce RTX 2060 or newer (CUDA Compute Capability 7.5+).
  * AMD: Radeon RX 7600 or newer (RDNA 3 / ROCm).
- **Docker:**
  * NVIDIA: Docker Desktop with the WSL2 backend on Windows, or Docker Engine
    plus the NVIDIA Container Toolkit on Linux.
  * AMD (Linux-only): Docker Engine on Linux, with the `amdgpu` kernel driver (any recent
    kernel). Docker Desktop on Windows can't pass AMD GPUs into containers.

## Setup

1. **Create the bot.** Go to <https://discord.com/developers/applications>,
   open your app, then **Bot** → *Reset Token*, and copy the token. It's
   about 70 characters, with two dots. No privileged intents are
   needed.
2. **Invite it** with the permissions it needs (view channels, send
   messages, read message history, create public threads, send messages in
   threads, connect to voice):
   `https://discord.com/oauth2/authorize?client_id=YOUR_APP_ID&scope=bot+applications.commands&permissions=309238762496`
   (use the Application ID from the Developer Portal's General Information page).
   If the bot ever starts without being in the server, it logs this link with
   your ID already filled in.

3. **Configure.**
    Copy config/cuckoo.ini.example to config/cuckoo.ini
    Fill in the lines in cuckoo.ini marked (required)

    Utilize the correct docker-compose for your hardware, renamed to
    docker-compose.yml before running:
    NVidia GPUS should use docker-compose.cuda.yml
    AMD GPUs should use docker-compose.amd.yml

4. **Run:**
   ```
   docker compose up -d        # starts now, and again after reboots
   docker compose logs -f      # watch it log in and transcribe
   docker compose down         # stop it
   ```
   After editing `cuckoo.ini`, run `docker compose up -d --force-recreate`; after
   changing the code, add `--build`. Without
   `--force-recreate`, a container stuck restarting can keep running the old
   code.

   **Restart behavior:** Docker restarts the bot after crashes and network
   problems only. Problems that retrying can't fix log a `FATAL:` headline
   and stay stopped. See [Troubleshooting](#troubleshooting) for each one.

   The trade-off: after a reboot or Docker Desktop restart, run
   `docker compose up -d` again.

**Updating:** each GitHub release publishes both images. Run
`docker compose pull`, then `docker compose up -d`.

**Without Compose**, plain `docker run` works too. Run it from the Cuckoo
folder, so its `config` and `data` folders are found; they're mounted the
same way Compose mounts them. The volume names match Compose's, so the two
can be mixed.

Running without Docker also works (NVIDIA only), using Node 22.12+ and uv:
`npm install`, `npm run setup:worker`, `npm start`.

## Using it

- **Auto-join, on session days only:** `/cuckoo sessionday days:Friday` sets
  the day. Several days work too (`Monday, Thursday`), and short names are fine
  (`mon thu`). `none` turns auto-join off completely, and leaving the option
  empty shows the current setting. Only a bot admin (`[group] admins`), the DM
  (`[group] dm`), or someone with Manage Server can change it. The setting
  survives restarts. Until a day is set, Cuckoo never auto-joins.
  On those days, when `min_users` people (`[activation]`, default 3, bots
  excluded) are in the voice channel, Cuckoo joins and posts into that day's
  `Session YYYY-MM-DD` thread, creating it if needed. Leaving and rejoining the
  same day continues in the same thread. It leaves 60s after the channel
  empties. A session already running continues as long as users are in the channel,
  even past midnight.
- `/cuckoo start [channel]` joins on request, any day: in the channel you name,
  otherwise the one you're in.
- `/cuckoo stop` makes the bot leave the voice channel and therefore stop listening.
  Auto-join then stays paused and won't be re-enabled until everyone has left the voice channel.
- `/cuckoo status` shows what it's recording, the model, the device and the queue length.

Make sure you inform your players the session is being transcribed. To prevent privacy concerns, the bot makes no effort to hide its presence. If it's not in voice, it's not listening.

## Learning: in character vs out of character, and put-on voices

- **Voices are learned per player:** a voice fingerprint plus pitch and voice
  quality. The bot attempts to learn each player's natural voice and any character
  voices that recur. A line in a put-on voice is marked 🗣️.
- **Put-on voices get the character's name by themselves:** a character's voice
  usually follows its name. The DM introduces "a dwarf named Borin", a player
  asks "Borin, what do you know?", and Borin answers in his own voice. Once a
  name goes with one voice far more than with anything else that player says,
  across 3+ sessions, that voice's lines show the player in brackets, then the
  character: `🗣️ *(DM)* **Borin:** Welcome, travellers.` Until then they show a
  generic 🗣️ with the player's usual name. A player's own character voice keeps their
  usual name. Names in `[whisper] prompt` always count as names; other words
  only once Whisper has written them capitalized mid-sentence a few times.
- **Table talk trains it without anyone doing anything:** mechanics phrasing
  ("roll Arcana", "give me a wisdom check", "nature check", "DC 15", "So 25")
  and talking about a character ("Would Atraxis know about…", "Gygax is sweating")
  become weak out-of-character labels. A player talking about their own
  character counts extra. These lines train the model but aren't tagged by
  themselves.
- **Spoken triggers auto-tagged immediately:** "out of character", "above table",
  "OOC", "table talk", a line starting "DM, ..", "in character",
  "back in character", "my character would". A trigger also covers its
  continuation if the next utterance starts within `mode_continue_sec`. The
  lists are under `[learning]` in `cuckoo.ini`.
- **Reactions can teach the bot faster:** react 🎭 (in character) or 💬 (out of
  character) on a transcribed line. The bot shows the same icons on lines it
  tags itself. "In character" means speaking **as** a character. Questions to
  the DM, rolls, rulings, scene description and talking **about** a character 
  are all out of character. These reactions are considered the strongest training
  label.
- **Learned tags appear only after a strict check:** the bot holds back the
  most recent sessions, and a tag type turns on only once it's right
  `tag_confidence` (95%) of the time on those sessions, with enough examples.
  Put-on voices must also recur in `voice_min_sessions` (8) sessions. Expect
  many sessions before learned tags start showing up.
  `/cuckoo status` shows the learning progress.

### Volume Mappings

- /config - configuration files
- /data - database containing learning data and voice prints of your players
No audio is stored. Ever.
- /deps - Python 3.12, transcription packages, and the GPU runtime (3-5 GB)
- /models - Whisper and learning models (1.5-2 GB)

## Tuning (`config/cuckoo.ini`)

`[whisper] model` - `medium.en` is default. `large-v3-turbo` is more accurate and still fast on a 12GB card
`[whisper] prompt`- Put customized NPC and location  names here so they're spelled correctly
`[audio] silence_ms` - Lower will post text sooner but splits more sentences
`[audio] max_utterance_sec` - Longer speech is cut at the quietest point.
`[activation] timezone` - Localizes dates. Used in `Session YYYY-MM-DD` thread names.
`[learning] enabled` - `off` will disable voice fingerprinting, and turn learning off.

## Troubleshooting

- Nobody gets transcribed - make sure the bot is not server-deafened, and that the player is actually 
  transmitting (their Discord speaking ring lights up).
- Words get cut off at the start - Cuckoo only hears what you can hear as well. If a user audibly has the
  beginning of their speech clipped, they should lower their Discord input sensitivity in their Voice settings.
- No GPU passed into the container
  NVIDIA: check `docker run --rm --gpus all ubuntu nvidia-smi`; Linux needs the NVIDIA Container       Toolkit. 
  AMD: use `docker-compose.amd.yml` (renamed to `docker-compose.yml`) on a Linux host.
- GPU found, but the container isn't allowed to use it
  AMD: the device files' permissions on the host don't let their group in (normally 0660, group `render`), or the container was started with `--user`.
- AMD GPU not supported by Whisper's runtime
  The card's architecture isn't one Whisper's ROCm runtime has code for; `[amd] gfx_override` may help.
- GPU driver not responding
  NVIDIA: `nvidia-smi` failed; reinstall or update the driver, then restart Docker.
  AMD: the `amdgpu` driver didn't report the card; update the kernel.
- GPU driver too old
  NVIDIA: CUDA 12 needs driver 525 or newer.
- GPU found, but Whisper can't use it
  CUDA or ROCm didn't work for Whisper's runtime, or the GPU doesn't support `[whisper] compute_type`.
- GPU out of memory | GPU memory too small for *model*
  The model didn't fit in GPU memory; it falls back to the CPU. Pick a smaller `[whisper] model`, or close other apps using the GPU.
- Unknown Whisper model
  `[whisper] model` isn't a model name faster-whisper knows.
- Data folder not mounted (in standalone mode)
  /data does not exist, learning would be lost. Create /data folder (see *Without Compose*).
- Can't register /cuckoo
  Re-invite bot with the `applications.commands` scope (the log prints the link).

## Planned Features (Wishlist)

- Post-session LLM recap (NPCs, locations, loot) to a recap channel

## License

GPL-3.0-or-later (see [LICENSE](LICENSE)). The voice-learning features use
[Parselmouth](https://github.com/YannickJadoul/Parselmouth) (Praat), which is
GPLv3.
