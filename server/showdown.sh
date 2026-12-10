#!/bin/sh
# The local Pokémon Showdown server that `ppk-showdown` benchmarks play on (showdown_bench.py),
# on tower:
#   server/showdown.sh start     build it if needed, then start container ppk-showdown
#   server/showdown.sh stop      stop and remove the container
#   server/showdown.sh rebuild   copy Showdown from the image again, patch and build it, restart
#   server/showdown.sh status
#
# It is the Showdown the engine is pinned to (/opt/showdown in the engine's ppk-agent image)
# plus showdown/ppk-mirror.patch, which sends players named ppk* the seed, both teams and every
# committed choice, so the engine can mirror the battle, and lets --no-security users PM each
# other (Showdown only lets registered users PM; the `ppk-pair <seed>` team-swap sync needs it).
# It runs with --no-security (any name, no passwords): keep it on the LAN. Port $PPK_SHOWDOWN_PORT (default 8018). CPUs 0-9 and 12-19
# only, like training: the engine supervisor benchmarks on CPU 11.
set -e
ROOT=/mnt/nvme/appdata/ppokemon-rl
DIR=$ROOT/showdown-bench
PATCH=${PPK_MIRROR_PATCH:-$ROOT/ppokemon-rl/showdown/ppk-mirror.patch}
PORT=${PPK_SHOWDOWN_PORT:-8018}
NAME=ppk-showdown
IMAGE=ppk-agent

as_user() { docker run --rm --network none -u 1000:1000 --cpuset-cpus=0-9,12-19 -v "$DIR:/w" -w /w/showdown "$IMAGE" "$@"; }

build() {
  mkdir -p "$DIR"
  rm -rf "$DIR/showdown"
  # As root: a few of the image's .git files aren't readable by uid 1000.
  docker run --rm --network none -u 0 -v "$DIR:/w" "$IMAGE" \
    sh -c 'cp -a /opt/showdown /w/showdown && chown -R 1000:1000 /w/showdown && chmod -R u+w /w/showdown'
  cp "$PATCH" "$DIR/ppk-mirror.patch"
  chown 1000:1000 "$DIR" "$DIR/ppk-mirror.patch"
  as_user sh -c 'git -c safe.directory="*" apply /w/ppk-mirror.patch && node build >/dev/null'
  as_user grep -q ppkMirror dist/sim/battle.js
  have=$(as_user git -c safe.directory="*" rev-parse HEAD)
  pin=$(cat "$ROOT/ppokemon-engine/SHOWDOWN_PIN" 2>/dev/null || echo "")
  echo "Built Showdown $have with the mirror patch."
  if [ -n "$pin" ] && [ "$pin" != "$have" ]; then
    echo "WARNING: the training engine (../ppokemon-engine) is pinned to Showdown $pin."
    echo "The mirror only holds when both are the same: rebuild the ppk-agent image at that pin."
  fi
}

start() {
  [ -f "$DIR/showdown/dist/sim/battle.js" ] && grep -q ppkMirror "$DIR/showdown/dist/sim/battle.js" || build
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  docker run -d --name "$NAME" -u 1000:1000 --cpuset-cpus=0-9,12-19 --memory 2g -p "$PORT:$PORT" \
    -v "$DIR:/w" -w /w/showdown "$IMAGE" node pokemon-showdown start --skip-build --no-security "$PORT" >/dev/null
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    docker logs "$NAME" 2>&1 | grep -q "listening" && break
    sleep 1
  done
  docker logs "$NAME" 2>&1 | grep "listening" || { docker logs "$NAME" 2>&1 | tail -20; exit 1; }
  echo "Players connect to ws://192.168.1.49:$PORT/showdown/websocket"
}

case "$1" in
  start) start ;;
  stop) docker rm -f "$NAME" >/dev/null 2>&1 && echo "stopped" || echo "not running" ;;
  rebuild) build && start ;;
  status) docker ps --filter "name=^$NAME\$" --format '{{.Names}} {{.Status}} {{.Ports}}' ;;
  *) echo "usage: $0 start|stop|rebuild|status" >&2; exit 2 ;;
esac
