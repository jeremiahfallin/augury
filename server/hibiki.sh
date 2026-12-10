#!/bin/sh
# Build and run `HibikiDev/openVGCengine` (v0.3.0 / ckpt_61000) on tower,
# pinned to CPUs 0-9,12-19 (never CPUs 10-11, reserved for the engine supervisor):
#   server/hibiki.sh build            clone or update to upstream main, download v0.3.0 weights,
#                                     build vgc_engine venv (the only command that moves Hibiki)
#   server/hibiki.sh start [args...]  start container ppk-hibiki accepting Bo1 challenges
#                                     (builds first only if it was never built)
#   server/hibiki.sh stop             stop and remove container ppk-hibiki
#   server/hibiki.sh status
#   server/hibiki.sh logs
# Paired benchmarks: start it with the same team pool as ppk-showdown's --teams (e.g. --team-pool
# /hibiki/data/format_buckets/gen9championsvgc2026regmd.json with --teams runs/hibiki_pool_regmd.json,
# made by run_bo1.py --export-ppk-pool). ppk-showdown's `ppk-pair <seed>` PM sets the seed and
# restarts the schedule for each benchmark, so one running container serves any number of them.
set -e
ROOT=/mnt/nvme/appdata/ppokemon-rl
SRC=$ROOT/hibiki-src
VENV=$ROOT/hibiki-venv
# Written by a finished build: the openVGCengine commit it built. (Don't test $VENV/bin/python:
# it links to the container's interpreter, which doesn't exist on the host.)
STAMP=$VENV/.ppk-built
RUNNER=$ROOT/ppokemon-rl/server/hibiki/run_bo1.py
TEAMS=$ROOT/ppokemon-engine/pools/teams_meta.json
UV_CACHE=$ROOT/uv-cache
IMAGE=ppk-rl
NAME=ppk-hibiki
MODEL_URL="https://github.com/HibikiDev/openVGCengine/releases/download/v0.3.0/openVGCengine-0.3.0-models-ckpt_61000.zip"

build() {
  rm -f "$STAMP"   # until this build finishes, nothing counts as built
  mkdir -p "$SRC" "$UV_CACHE"
  if [ -d "$SRC/.git" ]; then
    git -C "$SRC" fetch --depth 1 origin main
    git -C "$SRC" reset --hard origin/main
  else
    git clone --depth 1 https://github.com/HibikiDev/openVGCengine.git "$SRC"
  fi
  if [ ! -f "$SRC/models/ckpt_61000.pt" ]; then
    echo "Downloading Hibiki v0.3.0 model weights..."
    curl -fSL "$MODEL_URL" -o "$ROOT/hibiki_models.zip"
    docker run --rm --cpuset-cpus=0-9,12-19 -v "$ROOT:/mnt/r" "$IMAGE" \
      python3 -c 'import zipfile; zipfile.ZipFile("/mnt/r/hibiki_models.zip").extractall("/mnt/r/hibiki-src")'
    rm -f "$ROOT/hibiki_models.zip"
  fi
  echo "Building openVGCengine Python venv + Rust vgc_engine binding..."
  docker run --rm --cpuset-cpus=0-9,12-19 \
    -e UV_CACHE_DIR=/cache \
    -v "$SRC:/hibiki" \
    -v "$VENV:/venv" \
    -v "$UV_CACHE:/cache" \
    "$IMAGE" sh -c '
      set -e
      rustup toolchain install 1.99.0 --profile minimal >/dev/null 2>&1 || true
      rustup default 1.99.0 >/dev/null 2>&1 || true
      uv venv --allow-existing /venv
      uv pip install --python /venv/bin/python --index-url https://download.pytorch.org/whl/cu130 torch==2.14.1+cu130 || \
        uv pip install --python /venv/bin/python torch
      uv pip install --python /venv/bin/python numpy websockets jinja2 maturin
      cd /hibiki/crates/engine-py
      VIRTUAL_ENV=/venv /venv/bin/maturin develop --release
      /venv/bin/python -c "import torch, vgc_engine; print(\"vgc_engine OK, cuda:\", torch.cuda.is_available())"
    '
  git -C "$SRC" rev-parse HEAD > "$STAMP"
  echo "Built Hibiki openVGCengine ($(git -C "$SRC" rev-parse --short HEAD)) in $VENV"
}

start() {
  [ -f "$STAMP" ] || build
  echo "Hibiki openVGCengine $(cut -c1-7 "$STAMP")"
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  docker run -d --name "$NAME" --gpus all --cpuset-cpus=0-9,12-19 --memory 8g \
    -v "$SRC:/hibiki:ro" \
    -v "$VENV:/venv:ro" \
    -v "$RUNNER:/run_bo1.py:ro" \
    -v "$TEAMS:/teams/teams_meta.json:ro" \
    "$IMAGE" /venv/bin/python /run_bo1.py "$@" >/dev/null
  sleep 4
  docker logs "$NAME" 2>&1 | tail -n 15
}

cmd=${1:-status}
shift 2>/dev/null || true
case "$cmd" in
  build) build ;;
  start) start "$@" ;;
  stop) docker rm -f "$NAME" >/dev/null 2>&1 && echo "stopped" || echo "not running" ;;
  status) docker ps --filter "name=^$NAME\$" --format '{{.Names}} {{.Status}}' ;;
  logs) docker logs --tail 40 "$NAME" 2>&1 ;;
  *) echo "usage: $0 build|start [args...]|stop|status|logs" >&2; exit 2 ;;
esac
