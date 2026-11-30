#!/bin/sh
# Lightweight read-only training dashboard (`dashboard.py`) on tower:
#   sh server/dashboard.sh start      start container ppk-dash (port 8019, LAN only)
#   sh server/dashboard.sh stop       stop and remove the container
#   sh server/dashboard.sh restart    recreate the container (e.g. after git pull)
#   sh server/dashboard.sh status
#
# Mounts /mnt/nvme/appdata/ppokemon-rl read-only (:ro), stays off CPUs 10-11 (supervisor
# benchmark core), and enables NVIDIA utility capability so nvidia-smi telemetry works with
# zero GPU memory usage.
set -e
ROOT=/mnt/nvme/appdata/ppokemon-rl
PORT=${PPK_DASH_PORT:-8019}
NAME=ppk-dash
IMAGE=ppk-rl

start() {
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  docker run -d --name "$NAME" --restart unless-stopped \
    --user 1000:1000 --cpuset-cpus=0-9,12-19 --memory 512m \
    --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=utility \
    -p "$PORT:$PORT" \
    -v "$ROOT:/work:ro" \
    -e PYTHONPATH=/work/ppokemon-rl/src \
    -w /work/ppokemon-rl \
    "$IMAGE" \
    python3 -m ppokemon_rl.dashboard --host 0.0.0.0 --port "$PORT" --runs /work/ppokemon-rl/runs >/dev/null
  sleep 1
  docker ps --filter "name=^/$NAME\$" --format '{{.Names}} {{.Status}} {{.Ports}}'
  echo "Dashboard ready at http://192.168.1.49:$PORT"
}

case "$1" in
  start|restart) start ;;
  stop) docker rm -f "$NAME" >/dev/null 2>&1 && echo "stopped" || echo "not running" ;;
  status) docker ps --filter "name=^/$NAME\$" --format '{{.Names}} {{.Status}} {{.Ports}}' ;;
  *) echo "usage: $0 start|stop|restart|status" >&2; exit 2 ;;
esac
