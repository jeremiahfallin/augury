#!/bin/sh
# Set up training on the server (tower), as root, from the server's working copy. Safe to rerun
# (also after changing server/Dockerfile).
#
#   /mnt/nvme/appdata/ppokemon-rl/
#     ppokemon-rl.git    this project's shared repository (the PC pushes here)
#     ppokemon-rl/       the server's working copy
#     ppokemon-engine/   engine checkout, cloned from the engine supervisor's repository
#     cache/             uv, cargo and Python caches for the container
#
# First time (README.md): create ppokemon-rl.git, push from the PC, clone it to ppokemon-rl/,
# then: sh /mnt/nvme/appdata/ppokemon-rl/ppokemon-rl/server/setup.sh
set -e
ROOT=/mnt/nvme/appdata/ppokemon-rl
ENGINE_REPO=/mnt/nvme/appdata/ppokemon/repo
mkdir -p "$ROOT/cache/home"
# Git runs in the container (server/run.sh git pull), which sees the shared repository under /work.
git -c safe.directory="$ROOT/ppokemon-rl" -C "$ROOT/ppokemon-rl" remote set-url origin /work/ppokemon-rl.git
if [ ! -d "$ROOT/ppokemon-engine/.git" ]; then
  git -c safe.directory='*' clone -q "$ENGINE_REPO" "$ROOT/ppokemon-engine"
  if git -c safe.directory='*' -C "$ROOT/ppokemon-engine" rev-parse -q --verify origin/rl-stable >/dev/null 2>&1; then
    git -c safe.directory='*' -C "$ROOT/ppokemon-engine" checkout -q --detach origin/rl-stable
  else
    git -c safe.directory='*' -C "$ROOT/ppokemon-engine" checkout -q --detach origin/agent-accepted
  fi
fi
chown -R 1000:1000 "$ROOT"
# The PC pushes as root over ssh, and git only works in repositories owned by its own user:
# the shared repository stays root's, and the container's git (uid 1000) trusts it.
chown -R root:root "$ROOT/ppokemon-rl.git"
GITCONFIG="$ROOT/cache/home/.gitconfig"
git config --file "$GITCONFIG" --get-all safe.directory 2>/dev/null | grep -qx /work/ppokemon-rl.git ||
  git config --file "$GITCONFIG" --add safe.directory /work/ppokemon-rl.git
chown 1000:1000 "$GITCONFIG"
docker build --cpuset-cpus=0-9,12-19 -q -t ppk-rl "$ROOT/ppokemon-rl/server"
echo "Ready. Try: $ROOT/ppokemon-rl/server/run.sh uv run ppk-example"
