#!/bin/sh
# Build and run `HibikiDev/openVGCengine` (v0.3.0 / ckpt_61000) on tower,
# pinned to CPUs 0-9,12-19 (never CPUs 10-11, reserved for the engine supervisor):
#   server/hibiki.sh build            clone or update to upstream main, download v0.3.0 weights,
#                                     build vgc_engine venv (the only command that moves Hibiki)
#   server/hibiki.sh start [--workers N] [args...]
#                                     start N containers ppk-hibiki-1..N (default N=4, usernames
#                                     hibiki1..hibikiN) accepting Bo1 challenges in parallel
#                                     (builds first only if it was never built)
#   server/hibiki.sh stop             stop and remove all ppk-hibiki* containers
#   server/hibiki.sh status
#   server/hibiki.sh logs [N|all]
# Paired benchmarks: start it with the same team pool as ppk-showdown's --teams (e.g. --team-pool
# /hibiki/data/format_buckets/gen9championsvgc2026regmd.json with --teams runs/hibiki_pool_regmd.json,
# made by run_bo1.py --export-ppk-pool), then run `ppk-showdown ... --challenge hibiki` (which
# auto-shards 1,000 paired games across hibiki1..hibiki4). ppk-showdown's `ppk-pair <seed>` PM sets
# the seed and restarts the schedule for each benchmark, so one running pool serves any number of them.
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
WORKERS=${PPK_HIBIKI_WORKERS:-4}
MEM_PER_WORKER=${PPK_HIBIKI_MEM:-4g}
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
  docker run --rm --gpus all --cpuset-cpus=0-9,12-19 \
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
      /venv/bin/python -c "import torch, vgc_engine; print(\"vgc_engine OK, cuda:\", torch.cuda.is_available(), \"ver:\", torch.version.cuda); assert torch.version.cuda is not None and torch.cuda.is_available(), \"CUDA PyTorch build and GPU required\""
    '
  git -C "$SRC" rev-parse HEAD > "$STAMP"
  echo "Built Hibiki openVGCengine ($(git -C "$SRC" rev-parse --short HEAD)) in $VENV"
}

stop_all() {
  ids=$(docker ps -aq --filter "name=^/${NAME}\$" --filter "name=^/${NAME}-")
  if [ -n "$ids" ]; then
    docker rm -f $ids >/dev/null 2>&1 || true
    echo "stopped"
  else
    echo "not running"
  fi
}

start() {
  [ -f "$STAMP" ] || build
  n="$WORKERS"
  argc=$#
  idx=0
  while [ "$idx" -lt "$argc" ]; do
    a=$1
    shift
    idx=$((idx + 1))
    case "$a" in
      --workers)
        [ "$idx" -lt "$argc" ] || { echo "error: --workers requires a value" >&2; exit 2; }
        n=$1
        shift
        idx=$((idx + 1))
        ;;
      --workers=*)
        n=${a#--workers=}
        ;;
      *)
        set -- "$@" "$a"
        ;;
    esac
  done
  case "$n" in
    ''|*[!0-9]*) echo "error: --workers must be a positive integer (got '$n')" >&2; exit 2 ;;
  esac
  if [ "$n" -lt 1 ]; then
    echo "error: --workers must be a positive integer (got '$n')" >&2; exit 2
  fi
  has_user=0
  for a in "$@"; do
    case "$a" in
      --ps-username|--ps-username=*) has_user=1 ;;
    esac
  done
  if [ "$has_user" -eq 1 ]; then
    n=1
  fi
  echo "Hibiki openVGCengine $(cut -c1-7 "$STAMP") (starting $n worker(s))"
  stop_all >/dev/null
  i=1
  while [ "$i" -le "$n" ]; do
    cname="${NAME}-${i}"
    if [ "$has_user" -eq 1 ]; then
      docker run -d --name "$cname" --gpus all --cpuset-cpus=0-9,12-19 --memory "$MEM_PER_WORKER" \
        -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        -v "$SRC:/hibiki:ro" \
        -v "$VENV:/venv:ro" \
        -v "$RUNNER:/run_bo1.py:ro" \
        -v "$TEAMS:/teams/teams_meta.json:ro" \
        -v "$ROOT/ppokemon-rl/runs:/runs:ro" \
        "$IMAGE" /venv/bin/python /run_bo1.py "$@" >/dev/null
    else
      docker run -d --name "$cname" --gpus all --cpuset-cpus=0-9,12-19 --memory "$MEM_PER_WORKER" \
        -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        -v "$SRC:/hibiki:ro" \
        -v "$VENV:/venv:ro" \
        -v "$RUNNER:/run_bo1.py:ro" \
        -v "$TEAMS:/teams/teams_meta.json:ro" \
        -v "$ROOT/ppokemon-rl/runs:/runs:ro" \
        "$IMAGE" /venv/bin/python /run_bo1.py --ps-username "hibiki${i}" --seed "$i" "$@" >/dev/null
    fi
    i=$((i + 1))
  done
  sleep 4
  docker ps --filter "name=^/${NAME}-" --format '{{.Names}} {{.Status}}' | sort
  docker logs "${NAME}-1" 2>&1 | tail -n 10
}

logs() {
  target=${1:-1}
  if [ "$target" = "all" ]; then
    for c in $(docker ps -a --filter "name=^/${NAME}-" --format '{{.Names}}' | sort); do
      echo "=== $c ==="
      docker logs --tail 20 "$c" 2>&1
    done
  elif docker ps -a --filter "name=^/${NAME}-${target}\$" --format '{{.Names}}' | grep -q .; then
    docker logs --tail 40 "${NAME}-${target}" 2>&1
  else
    docker logs --tail 40 "$NAME" 2>&1
  fi
}

cmd=${1:-status}
shift 2>/dev/null || true
case "$cmd" in
  build) build ;;
  start) start "$@" ;;
  stop) stop_all ;;
  status) docker ps --filter "name=^/${NAME}\$" --filter "name=^/${NAME}-" --format '{{.Names}} {{.Status}}' | sort ;;
  logs) logs "$@" ;;
  *) echo "usage: $0 build|start [--workers N] [args...]|stop|status|logs [N|all]" >&2; exit 2 ;;
esac
