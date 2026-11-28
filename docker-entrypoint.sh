#!/bin/sh
# Installs or updates the Python worker's packages (into the /deps volume),
# then starts the bot, or runs the command given instead (e.g. the self-test).
#
# CUCKOO_GPU (set by the image) picks the GPU runtime:
#   cuda  NVIDIA: CUDA 12 / cuDNN 9 from PyPI (the "cuda" extra in pyproject.toml)
#   rocm  AMD: AMD's ROCm runtime wheels for this GPU's architecture, plus
#         CTranslate2's ROCm build (shipped in the image under /app/wheels)
#
# Deployment failsafe: on the first install only, it first checks that the
# system can run Cuckoo at all (a usable GPU, enough disk, writable volumes),
# so a machine that can't stops with a plain explanation instead of
# downloading several GB first. Passing writes /deps/.preflight-ok; later
# starts skip the checks.
#
# Every problem is logged as one headline plus what to do about it:
#   [setup] FATAL: <headline>   stops for good (exit 0: no restart loop)
#   [setup] ERROR: <headline>   exits 1, so Docker retries (e.g. no network)
#   [setup] WARNING: <headline> carries on
set -e

MARKER=/deps/.preflight-ok
GPU="${CUCKOO_GPU:-cuda}"
PY=/deps/venv/bin/python
SP=/deps/venv/lib/python3.12/site-packages

# AMD's ROCm runtime wheels (https://repo.amd.com/rocm/whl/<family>/).
ROCM_VERSION=7.13.0
ROCM_INDEX=https://repo.amd.com/rocm/whl

if [ "$GPU" = "rocm" ]; then
  DEPS_VOLUME=cuckoo_cuckoo-deps-amd
else
  DEPS_VOLUME=cuckoo_cuckoo-deps
fi
COMPOSE_HINT="docker compose up -d"

detail() { for line in "$@"; do echo "[setup]   $line" >&2; done; }

fatal() {
  echo "[setup] FATAL: $1" >&2
  shift
  detail "$@"
  exit 0
}

error() {
  echo "[setup] ERROR: $1" >&2
  shift
  detail "$@"
  exit 1
}

warning() {
  echo "[setup] WARNING: $1" >&2
  shift
  detail "$@"
}

# --- Start: drop root, load settings ----------------------------------------

# The container starts as root for two things only, then runs everything else
# as the unprivileged 'node' user (UID 1000):
#  - joining the group that owns the GPU device files (AMD: /dev/kfd and
#    /dev/dri/renderD*, usually the host's 'render' group, whose ID differs
#    between hosts)
#  - handing a fresh, empty data folder to 'node': when ./data doesn't exist
#    yet, Docker creates it owned by root on Linux hosts
if [ "$(id -u)" = 0 ]; then
  if [ -d /data ] && [ "$(stat -c %u /data)" = 0 ] && [ -z "$(ls -A /data)" ]; then
    chown node:node /data 2>/dev/null || true
  fi
  groups=""
  for dev in /dev/kfd /dev/dri/renderD*; do
    [ -e "$dev" ] || continue
    gid=$(stat -c %g "$dev")
    [ "$gid" = 0 ] || case ",$groups," in *",$gid,"*) ;; *) groups="$groups,$gid" ;; esac
  done
  groups=${groups#,}
  export HOME=/home/node
  if [ -n "$groups" ]; then
    exec setpriv --reuid=node --regid=node --groups="$groups" --no-new-privs -- sh /app/docker-entrypoint.sh "$@"
  fi
  exec setpriv --reuid=node --regid=node --clear-groups --no-new-privs -- sh /app/docker-entrypoint.sh "$@"
fi

# Settings come from cuckoo.ini in the config folder, mounted at /config.
# They're loaded here with the bot's own parser (multi-line values work), so
# these checks see what the bot will see.
SETTINGS=/config/cuckoo.ini
if [ ! -f "$SETTINGS" ]; then
  fatal "Settings file missing" \
    "There's no cuckoo.ini in the config folder mounted at /config." \
    "Copy config/cuckoo.ini.example to config/cuckoo.ini, fill it in, and start again." \
    "(Compose mounts ./config for you; with docker run, add -v <cuckoo folder>/config:/config:ro.)"
fi
if ! exports=$(node /app/src/ini-export.js "$SETTINGS" 2>&1); then
  fatal "Setting missing or invalid" "$exports"
fi
eval "$exports"
DEVICE="${WHISPER_DEVICE:-cuda}"
MODEL="${WHISPER_MODEL:-medium.en}"

# What the bot learns must land in a host folder, not inside the container,
# where it would be lost when the container is removed.
if ! mountpoint -q /data; then
  fatal "Data folder not mounted" \
    "Nothing is mounted at /data, so what the bot learns would be lost with the container." \
    "Compose mounts ./data for you; with docker run, add -v <cuckoo folder>/data:/data."
fi

# Rough download size of a Whisper model in MB (0 = a local path, nothing to fetch).
model_mb() {
  case "$1" in
    /*|./*) echo 0 ;;
    tiny|tiny.en) echo 100 ;;
    base|base.en) echo 200 ;;
    small|small.en) echo 500 ;;
    distil-small.en) echo 400 ;;
    distil-medium.en) echo 800 ;;
    medium|medium.en) echo 1600 ;;
    distil-large-v2|distil-large-v3|distil-large-v3.5) echo 1600 ;;
    turbo|large-v3-turbo) echo 1700 ;;
    *) echo 3200 ;; # large-v1/v2/v3, or unknown: assume the largest
  esac
}

# Free MB on the filesystem holding $1.
free_mb() { df -Pk "$1" | awk 'NR==2 { print int($4 / 1024) }'; }

is_wsl() { uname -r | grep -qi microsoft; }

# --- AMD helpers -------------------------------------------------------------

# The GPU's architecture, e.g. gfx1100, from the amdgpu driver (or from
# [amd] gfx_override, e.g. 11.0.0, which is HSA_OVERRIDE_GFX_VERSION for ROCm).
amd_gfx() {
  if [ -n "$HSA_OVERRIDE_GFX_VERSION" ]; then
    echo "$HSA_OVERRIDE_GFX_VERSION" | awk -F. '{ printf "gfx%d%x%x\n", $1, $2, $3 }'
    return
  fi
  for props in /sys/class/kfd/kfd/topology/nodes/*/properties; do
    [ -r "$props" ] || continue
    v=$(awk '$1 == "gfx_target_version" { print $2 }' "$props")
    case "$v" in ''|0|*[!0-9]*) continue ;; esac
    printf 'gfx%d%x%x\n' $((v / 10000)) $((v / 100 % 100)) $((v % 100))
    return
  done
}

# AMD's wheel index for an architecture that CTranslate2's ROCm build has code
# for (its CMAKE_HIP_ARCHITECTURES). Nothing for anything else.
amd_family() {
  case "$1" in
    gfx1030|gfx1031|gfx1032|gfx1035) echo gfx103X-all ;;
    gfx1100|gfx1101|gfx1102|gfx1103) echo gfx110X-all ;;
    gfx1150) echo gfx1150 ;;
    gfx1151) echo gfx1151 ;;
    gfx1200|gfx1201) echo gfx120X-all ;;
  esac
}

amd_vram_mb() {
  max=0
  for f in /sys/class/drm/card*/device/mem_info_vram_total; do
    [ -r "$f" ] || continue
    mb=$(( $(cat "$f") / 1048576 ))
    [ "$mb" -gt "$max" ] && max=$mb
  done
  echo "$max"
}

# --- Checks ------------------------------------------------------------------

check_volumes() {
  for dir in /deps /models /data; do
    if ! touch "$dir/.write-test" 2>/dev/null; then
      fatal "Volume not writable: $dir" \
        "The bot runs as user 'node' (UID 1000) and must be able to write to $dir." \
        "If the compose file mounts a host folder there, make it writable by UID 1000" \
        "(e.g. sudo chown -R 1000:1000 <folder>), or use the named volume from the stock compose file."
    fi
    rm -f "$dir/.write-test"
  done
}

vram_warning() { # $1 = VRAM in MB (0 = unknown)
  need=$(( $(model_mb "$MODEL") * 3 / 2 )) # roughly 1.5x the file size while transcribing
  if [ "$1" -gt 0 ] && [ "$1" -lt "$need" ]; then
    warning "GPU memory too small for $MODEL" \
      "It needs about $need MB of VRAM; this GPU has $1 MB." \
      "If it fails to load, pick a smaller model under [whisper] in cuckoo.ini (e.g. small.en)."
  fi
}

check_gpu_nvidia() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    if [ -e /dev/kfd ]; then
      fatal "AMD GPU found, but this is the NVIDIA build" \
        "Use the AMD build instead (Linux hosts only): rename docker-compose.amd.yml to docker-compose.yml"
    fi
    fatal "No GPU passed into the container" \
      "This build needs an NVIDIA GPU with CUDA. Check that:" \
      " - the host has an NVIDIA GPU and its current driver installed" \
      " - Docker can pass the GPU in: Docker Desktop with the WSL2 backend on Windows," \
      "   or the NVIDIA Container Toolkit on Linux" \
      " - docker-compose.yml still has the 'deploy: ... capabilities: [gpu]' section" \
      "Test with: docker run --rm --gpus all ubuntu nvidia-smi" \
      "For an AMD GPU, use the AMD build: rename docker-compose.amd.yml to docker-compose.yml" \
      "To run without a GPU anyway (much slower), set device = cpu under [whisper] in cuckoo.ini."
  fi
  if ! info=$(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader,nounits 2>&1); then
    fatal "GPU driver not responding" \
      "nvidia-smi said: $(echo "$info" | head -n 1)" \
      "Update or reinstall the NVIDIA driver on the host, then restart Docker."
  fi
  info=$(echo "$info" | head -n 1)
  name=$(echo "$info" | cut -d, -f1 | sed 's/^ *//')
  driver=$(echo "$info" | cut -d, -f2 | tr -d ' ')
  vram=$(echo "$info" | cut -d, -f3 | tr -d ' ')
  case "$vram" in ''|*[!0-9]*) vram=0 ;; esac
  echo "[setup] GPU: $name, driver $driver, ${vram} MB VRAM"

  # CUDA 12 (what the Whisper runtime uses) needs driver 525 or newer.
  major=${driver%%.*}
  case "$major" in ''|*[!0-9]*) major=0 ;; esac
  if [ "$major" -lt 525 ]; then
    fatal "GPU driver too old" \
      "Driver $driver can't run CUDA 12; it needs 525 or newer." \
      "Update the NVIDIA driver on the host, then start again."
  fi
  vram_warning "$vram"
}

check_gpu_amd() {
  if [ ! -e /dev/kfd ]; then
    if command -v nvidia-smi >/dev/null 2>&1; then
      fatal "NVIDIA GPU found, but this is the AMD build" \
        "Use the NVIDIA build instead: rename docker-compose.cuda.yml to docker-compose.yml"
    fi
    if is_wsl; then
      fatal "No GPU passed into the container" \
        "Docker Desktop on Windows can pass only NVIDIA GPUs into containers." \
        "The AMD build needs a Linux host running Docker Engine."
    fi
    fatal "No GPU passed into the container" \
      "This build needs an AMD GPU through ROCm. Check that:" \
      " - the host runs Linux with the amdgpu driver loaded (ls /dev/kfd on the host)" \
      " - docker-compose.yml is the renamed docker-compose.amd.yml, which passes /dev/kfd and /dev/dri in" \
      "For an NVIDIA GPU, use the NVIDIA build: rename docker-compose.cuda.yml to docker-compose.yml" \
      "To run without a GPU anyway (much slower), set device = cpu under [whisper] in cuckoo.ini."
  fi
  if [ ! -r /dev/kfd ] || [ ! -w /dev/kfd ]; then
    fatal "GPU found, but the container isn't allowed to use it" \
      "The bot couldn't open /dev/kfd, even after joining the group that owns it." \
      "Check its permissions on the host (normally 0660, group render), and don't start" \
      "the container with --user (it switches to its own user after joining that group)."
  fi
  gfx=$(amd_gfx)
  if [ -z "$gfx" ]; then
    fatal "GPU driver not responding" \
      "The amdgpu driver didn't report the GPU's architecture." \
      "Update the host's kernel / amdgpu driver, then start again."
  fi
  vram=$(amd_vram_mb)
  if [ "$vram" -gt 0 ]; then echo "[setup] GPU: AMD $gfx, ${vram} MB VRAM"; else echo "[setup] GPU: AMD $gfx"; fi
  if [ -z "$(amd_family "$gfx")" ]; then
    fatal "AMD GPU not supported by Whisper's runtime" \
      "This GPU is $gfx. Whisper's ROCm runtime has code for:" \
      " RX 6000 (gfx1030, gfx1031, gfx1032, gfx1035), RX 7000 / Radeon 780M (gfx1100-gfx1103)," \
      " Ryzen AI 300 / Max (gfx1150, gfx1151), RX 9000 (gfx1200, gfx1201)." \
      "A close relative can sometimes run as a supported one: set gfx_override under [amd]" \
      "in cuckoo.ini (e.g. 10.3.0 for other RX 6000 cards, 11.0.0 for other RX 7000 cards)." \
      "To run without a GPU anyway (much slower), set device = cpu under [whisper] in cuckoo.ini."
  fi
  vram_warning "$vram"
}

check_disk() {
  if [ "$GPU" = "rocm" ]; then
    deps_mb=6500 # Python + packages + ROCm runtime (~5 GB measured) + headroom
  else
    deps_mb=3500 # Python + packages + CUDA (2.9 GB measured) + headroom
  fi
  [ ! -x "$PY" ] || deps_mb=0 # already installed (a rerun after a failed check)
  models_mb=$(model_mb "$MODEL")
  [ "${LEARNING:-on}" = "off" ] || models_mb=$((models_mb + 150)) # voice + text models
  data_mb=200
  total=$((deps_mb + models_mb + data_mb))

  # The volumes usually share one disk; add up the needs per filesystem.
  if [ "$(stat -c %d /deps)" = "$(stat -c %d /models)" ]; then
    checks="/deps:$total"
  else
    checks="/deps:$((deps_mb + data_mb)) /models:$models_mb"
  fi
  for c in $checks; do
    path=${c%%:*}; need=${c#*:}; have=$(free_mb "$path")
    if [ "$have" -lt "$need" ]; then
      fatal "Disk too small" \
        "The first install needs about $((need / 1024 + 1)) GB; $((have / 1024)) GB is free." \
        "Free up space on the disk Docker stores its data on, then start again."
    fi
  done
  echo "[setup] Disk: about $((total / 1024 + 1)) GB needed for packages and models, $(( $(free_mb /deps) / 1024 )) GB free."

  # Docker Desktop keeps volumes in a virtual disk that grows on demand, so the
  # container sees that disk's size limit, not the free space on the drive it
  # lives on. That can't be checked from in here; say so.
  if is_wsl; then
    echo "[setup] Note: on Docker Desktop the container can't see your real drive's free space." \
      "Make sure the drive holding Docker's data has at least $((total / 1024 + 1)) GB free."
  fi
}

# --- Install -----------------------------------------------------------------

install_failed() { # $1 = what was being installed, $2 = its output
  if echo "$2" | grep -qi "no space left"; then
    fatal "Disk too small" \
      "The disk filled up while installing $1." \
      "Free up space on the disk Docker stores its data on, then start again."
  fi
  error "Package download failed" \
    "Installing $1 failed: $(echo "$2" | grep -v '^ *$' | tail -n 3 | tr '\n' ' ' | sed 's/  */ /g')" \
    "Check the network connection; Docker retries on its own."
}

# AMD: the ROCm runtime for this GPU's architecture, and CTranslate2's ROCm
# build in place of the CUDA one from PyPI. Each is redone only when what's
# wanted changes (a new image, or a different GPU).
install_rocm() {
  gfx=$(amd_gfx)
  family=$(amd_family "$gfx")
  if [ -n "$family" ] && [ "$(cat /deps/.rocm-runtime 2>/dev/null)" != "$ROCM_VERSION $family" ]; then
    echo "[setup] Installing AMD's ROCm $ROCM_VERSION runtime for $gfx ($family; about 4 GB)."
    lib_pkg="rocm-sdk-libraries-$(echo "$family" | tr 'A-Z' 'a-z')"
    if ! out=$(uv pip install --python "$PY" --quiet --no-deps --reinstall \
        --index-url "$ROCM_INDEX/$family/" \
        "rocm-sdk-core==$ROCM_VERSION" "$lib_pkg==$ROCM_VERSION" 2>&1); then
      install_failed "the ROCm runtime" "$out"
    fi
    echo "$ROCM_VERSION $family" > /deps/.rocm-runtime
  fi
  wheel=$(ls /app/wheels/ctranslate2-*.whl)
  if [ "$(cat /deps/.ctranslate2-rocm 2>/dev/null)" != "$(basename "$wheel")" ]; then
    if ! out=$(uv pip install --python "$PY" --quiet --no-deps --reinstall "$wheel" 2>&1); then
      install_failed "CTranslate2's ROCm build" "$out"
    fi
    basename "$wheel" > /deps/.ctranslate2-rocm
  fi
}

set_library_path() {
  if [ "$GPU" = "rocm" ]; then
    dirs="$SP/_rocm_sdk_core/lib"
    for d in "$SP"/_rocm_sdk_libraries_*/lib; do [ -d "$d" ] && dirs="$dirs:$d"; done
  else
    dirs="$SP/nvidia/cublas/lib:$SP/nvidia/cudnn/lib"
  fi
  export LD_LIBRARY_PATH="$dirs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
}

# --- Main --------------------------------------------------------------------

if [ ! -e "$MARKER" ]; then
  echo "[setup] First start: checking this system before installing."
  check_volumes
  if [ "$DEVICE" = "cpu" ]; then
    echo "[setup] [whisper] device = cpu: skipping the GPU checks."
  elif [ "$GPU" = "rocm" ]; then
    check_gpu_amd
  else
    check_gpu_nvidia
  fi
  check_disk
fi

if [ ! -x "$PY" ]; then
  echo "[setup] Installing Python 3.12 and the transcription packages."
  echo "[setup] This happens once and takes a few minutes. Later starts skip it."
  if ! out=$(uv venv --quiet --python 3.12 /deps/venv 2>&1); then
    install_failed "Python 3.12" "$out"
  fi
fi

# AMD: the ROCm runtime and CTranslate2's ROCm build go in first, so the
# packages below find CTranslate2 already there instead of fetching the CUDA
# build from PyPI.
if [ "$GPU" = "rocm" ] && [ "$DEVICE" != "cpu" ]; then
  install_rocm
fi

# The packages worker/pyproject.toml lists, installed again only when that
# file (or the GPU mode) changed since the last install: an update that adds
# or bumps a dependency gets it, and an ordinary restart stays offline.
wanted="$GPU $DEVICE $(sha256sum /app/worker/pyproject.toml | cut -c1-16)"
if [ "$(cat /deps/.packages 2>/dev/null)" != "$wanted" ]; then
  extra=""
  constraint=/tmp/cuckoo-constraints.txt
  : > "$constraint"
  if [ "$GPU" = "cuda" ]; then
    extra="--extra cuda"
  elif [ "$DEVICE" != "cpu" ]; then
    # Hold CTranslate2 at the ROCm build's version.
    basename /app/wheels/ctranslate2-*.whl | sed -E 's/^ctranslate2-([^-]+)-.*/ctranslate2==\1/' > "$constraint"
  elif [ -e /deps/.ctranslate2-rocm ]; then
    # AMD build switched to CPU: the ROCm build can't load without AMD's
    # libraries, so swap in the regular one from PyPI.
    extra="--reinstall-package ctranslate2"
    rm -f /deps/.ctranslate2-rocm
  fi
  # shellcheck disable=SC2086
  if ! out=$(uv pip install --python "$PY" --quiet -r /app/worker/pyproject.toml $extra -c "$constraint" 2>&1); then
    install_failed "the Python packages" "$out"
  fi
  echo "$wanted" > /deps/.packages
fi

if [ "$GPU" = "cuda" ]; then
  for lib in nvidia/cublas/lib/libcublas.so.12 nvidia/cudnn/lib/libcudnn.so.9; do
    if [ ! -e "$SP/$lib" ]; then
      fatal "Packages incomplete" \
        "$lib is missing after the install." \
        "Delete the packages volume (docker volume rm $DEPS_VOLUME) and start again."
    fi
  done
fi

set_library_path

if [ ! -e "$MARKER" ]; then
  # One real test of the GPU through Whisper's own runtime. It prints its own
  # FATAL headline and exits 3 when the GPU can't be used.
  if [ "$DEVICE" != "cpu" ]; then
    DEPS_VOLUME=$DEPS_VOLUME "$PY" /app/worker/gpu_check.py || {
      detail "After fixing it, start again ($COMPOSE_HINT): the packages are kept, only the checks rerun."
      exit 0
    }
  fi
  date -u +%Y-%m-%dT%H:%M:%SZ > "$MARKER"
  echo "[setup] System checks passed; later starts skip them."
fi

if [ "$#" -gt 0 ]; then
  exec "$@"
fi
exec node src/index.js
