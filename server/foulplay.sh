#!/bin/sh
# Build and run `pmariglia/foul-play-doubles` (champions branch, Mega feature) on tower,
# pinned to CPUs 0-9,12-19 (never CPUs 10-11, reserved for the engine supervisor):
#   server/foulplay.sh build          clone/update repo & build Docker image ppk-foul-play
#   server/foulplay.sh start [args]   start container ppk-foulplay accepting Bo1 challenges
#   server/foulplay.sh stop           stop and remove the container
#   server/foulplay.sh status
#   server/foulplay.sh logs
set -e
ROOT=/mnt/nvme/appdata/ppokemon-rl
BUILD_CTX=$ROOT/foulplay-src
FP_SRC=$BUILD_CTX/foul-play-doubles
PE_SRC=$BUILD_CTX/poke-engine-doubles
DOCKERFILE=$ROOT/ppokemon-rl/server/foulplay/Dockerfile
RUNNER=$ROOT/ppokemon-rl/server/foulplay/run_bo1.py
TEAMS=$ROOT/ppokemon-engine/pools/teams_meta.json
IMAGE=ppk-foul-play
NAME=ppk-foulplay

build() {
  mkdir -p "$BUILD_CTX"
  if [ -d "$FP_SRC/.git" ]; then
    git -C "$FP_SRC" fetch origin champions
    git -C "$FP_SRC" checkout -B champions origin/champions
  else
    git clone --branch champions --single-branch https://github.com/pmariglia/foul-play-doubles.git "$FP_SRC"
  fi
  if [ -d "$PE_SRC/.git" ]; then
    git -C "$PE_SRC" fetch origin main
    git -C "$PE_SRC" checkout -B main origin/main
  else
    git clone --branch main --single-branch https://github.com/pmariglia/poke-engine-doubles.git "$PE_SRC"
  fi
  docker build --cpuset-cpus=0-9,12-19 --build-arg GEN=mega -f "$DOCKERFILE" -t "$IMAGE" "$BUILD_CTX"
  echo "Built $IMAGE (foul-play-doubles $(git -C "$FP_SRC" rev-parse --short HEAD), poke-engine-doubles $(git -C "$PE_SRC" rev-parse --short HEAD), GEN=mega)"
}

start() {
  docker image inspect "$IMAGE" >/dev/null 2>&1 || build
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  docker run -d --name "$NAME" --cpuset-cpus=0-9,12-19 --memory 4g \
    -v "$RUNNER:/foul-play/run_bo1.py:ro" \
    -v "$TEAMS:/teams/teams_meta.json:ro" \
    -v "$ROOT/ppokemon-rl/pools:/pools:ro" \
    -v "$ROOT/ppokemon-rl/runs:/runs:ro" \
    "$IMAGE" python3 /foul-play/run_bo1.py "$@" >/dev/null
  sleep 2
  docker logs "$NAME" 2>&1 | tail -n 10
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
