# syntax=docker/dockerfile:1
#
# Cuckoo scribe: Node bot (discord.js voice) + Python faster-whisper worker.
#
# Two builds from one file, chosen with --target:
#   cuda  NVIDIA GPUs (the default: the last stage)
#   amd   AMD GPUs through ROCm (Linux hosts only)
#
# The images are deliberately small: Node, the bot's code and uv. The large
# parts are fetched at runtime into named volumes:
#   /deps    Python 3.12 + the packages in worker/pyproject.toml, incl. the GPU
#            runtime libraries (CUDA 12 / cuDNN 9, ~3 GB, or AMD ROCm, ~5 GB),
#            installed by docker-entrypoint.sh on first start, and again after
#            an update that changes pyproject.toml.
#   /models  Whisper and learning models, checked for updates on each start.
# Two host folders are mounted too (Compose does it; see the README for
# docker run):
#   /config  cuckoo.ini, the settings (read-only)
#   /data    What the bot has learned, and settings changed from Discord

# --- Node dependencies, with build tools for the native Opus decoder
FROM node:24-bookworm-slim AS node-deps
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 make g++ ca-certificates \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY package.json ./
RUN npm install --omit=dev --no-package-lock --no-audit --no-fund \
 && node -e "const {OpusEncoder}=require('@discordjs/opus'); new OpusEncoder(48000,2); console.log('native opus ok')"

# --- CTranslate2's ROCm build (AMD only). Published as a zip of wheels on
# CTranslate2's GitHub releases, not on PyPI, so it's pinned here by version
# and checksum. The entrypoint holds CTranslate2 at this version.
FROM node:24-bookworm-slim AS ct2-rocm
ARG CT2_VERSION=4.9.1
ARG CT2_ROCM_SHA256=283c6800475961a13120f8ad2761a00ebe645aac3c155a6794f6d784b1111593
RUN apt-get update \
 && apt-get install -y --no-install-recommends unzip \
 && rm -rf /var/lib/apt/lists/*
ADD --checksum=sha256:${CT2_ROCM_SHA256} \
    https://github.com/OpenNMT/CTranslate2/releases/download/v${CT2_VERSION}/rocm-python-wheels-Linux.zip /tmp/ct2.zip
RUN mkdir /wheels \
 && unzip -j /tmp/ct2.zip "temp-linux/ctranslate2-${CT2_VERSION}-cp312-cp312-*.whl" -d /wheels \
 && ls /wheels

# --- Shared runtime
FROM node:24-bookworm-slim AS base

RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates \
 && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /uvx /usr/local/bin/

# Everything uv installs lives in the /deps volume. Cache, interpreter and venv
# share that volume, so packages are hard-linked from the cache, not copied:
# the download is stored once.
ENV UV_PYTHON_INSTALL_DIR=/deps/python \
    UV_PROJECT_ENVIRONMENT=/deps/venv \
    UV_CACHE_DIR=/deps/cache \
    UV_LINK_MODE=hardlink \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_PREFERENCE=only-managed

WORKDIR /app

COPY package.json ./
COPY --from=node-deps /app/node_modules ./node_modules
COPY worker/pyproject.toml worker/transcribe_worker.py worker/learning.py worker/gpu_check.py worker/
COPY src ./src
COPY docker-entrypoint.sh ./

# A Windows checkout may have given the script CRLF line endings, which sh
# can't run; strip them. Named volumes start out with the ownership set here,
# so the bot can write to them.
RUN sed -i 's/\r$//' /app/docker-entrypoint.sh \
 && mkdir -p /deps /models /data /config && chown node:node /deps /models /data

# LD_LIBRARY_PATH for the GPU libraries is set by docker-entrypoint.sh.
ENV NODE_ENV=production \
    PYTHON_EXE=/deps/venv/bin/python \
    HF_HOME=/models \
    CUCKOO_DATA_DIR=/data \
    CUCKOO_CONFIG_DIR=/config

# Starts as root only to join the GPU devices' group; docker-entrypoint.sh
# then switches to the unprivileged 'node' user for everything else.
# /config and /data aren't volumes: they must be host folders, and the
# entrypoint stops with an explanation if they aren't mounted.
VOLUME /deps /models
ENTRYPOINT ["/bin/sh", "/app/docker-entrypoint.sh"]

# --- AMD build: ROCm. The GPU comes in as /dev/kfd + /dev/dri (see
# docker-compose.amd.yml); the host needs only the amdgpu kernel driver.
FROM base AS amd
# The ROCm CTranslate2 build links against libatomic.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libatomic1 \
 && rm -rf /var/lib/apt/lists/*
COPY --from=ct2-rocm /wheels/ /app/wheels/
ENV CUCKOO_GPU=rocm

# --- NVIDIA build (default): CUDA. The GPU comes from the host via the NVIDIA
# container runtime (Docker Desktop + WSL2 on Windows, or the NVIDIA Container
# Toolkit on Linux); the host needs only its NVIDIA driver.
FROM base AS cuda
ENV CUCKOO_GPU=cuda \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
