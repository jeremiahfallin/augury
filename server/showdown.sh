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

patch_hash() {
  sha256sum "$PATCH" 2>/dev/null | awk '{print $1}'
}

image_id() {
  docker image inspect -f '{{.Id}}' "$IMAGE" 2>/dev/null || echo ""
}

engine_pin() {
  tr -d '[:space:]' < "$ROOT/ppokemon-engine/SHOWDOWN_PIN" 2>/dev/null || echo ""
}

build() {
  mkdir -p "$DIR"
  rm -rf "$DIR/showdown.tmp"
  # As root: a few of the image's .git files aren't readable by uid 1000.
  docker run --rm --network none -u 0 --cpuset-cpus=0-9,12-19 -v "$DIR:/w" "$IMAGE" \
    sh -c 'cp -a /opt/showdown /w/showdown.tmp && chown -R 1000:1000 /w/showdown.tmp && chmod -R u+w /w/showdown.tmp'
  cp "$PATCH" "$DIR/ppk-mirror.patch"
  chown 1000:1000 "$DIR" "$DIR/ppk-mirror.patch"
  docker run --rm --network none -u 1000:1000 --cpuset-cpus=0-9,12-19 -v "$DIR:/w" -w /w/showdown.tmp "$IMAGE" \
    sh -c 'git -c safe.directory="*" apply /w/ppk-mirror.patch && node build >/dev/null && grep -q ppkMirror dist/sim/battle.js'
  have=$(docker run --rm --network none -u 1000:1000 --cpuset-cpus=0-9,12-19 -v "$DIR:/w" -w /w/showdown.tmp "$IMAGE" \
    git -c safe.directory="*" rev-parse HEAD)
  pin=$(engine_pin)
  ph=$(patch_hash)
  img=$(image_id)
  printf '%s %s %s\n' "$ph" "$have" "$img" > "$DIR/showdown.tmp/.ppk-stamp"
  chown 1000:1000 "$DIR/showdown.tmp/.ppk-stamp"
  rm -rf "$DIR/showdown.old"
  if [ -d "$DIR/showdown" ]; then
    mv "$DIR/showdown" "$DIR/showdown.old"
  fi
  mv "$DIR/showdown.tmp" "$DIR/showdown"
  rm -rf "$DIR/showdown.old"
  echo "Built Showdown $have with the mirror patch."
  if [ -n "$pin" ] && [ "$pin" != "$have" ]; then
    echo "WARNING: the training engine (../ppokemon-engine) is pinned to Showdown $pin."
    echo "The mirror only holds when both are the same: rebuild the ppk-agent image at that pin."
  fi
}

needs_build() {
  [ -f "$DIR/showdown/dist/sim/battle.js" ] || return 0
  grep -q ppkMirror "$DIR/showdown/dist/sim/battle.js" || return 0
  [ -f "$DIR/showdown/.ppk-stamp" ] || return 0
  want_ph=$(patch_hash)
  have_ph=$(awk '{print $1}' "$DIR/showdown/.ppk-stamp" 2>/dev/null || echo "")
  [ -n "$want_ph" ] && [ "$want_ph" = "$have_ph" ] || return 0
  want_img=$(image_id)
  have_img=$(awk '{print $3}' "$DIR/showdown/.ppk-stamp" 2>/dev/null || echo "")
  if [ -n "$want_img" ] && [ "$want_img" != "$have_img" ]; then
    return 0
  fi
  return 1
}

start() {
  if needs_build; then build; fi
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
