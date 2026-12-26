#!/bin/sh
# Run a command in the training container on the server, from anywhere:
#   /mnt/nvme/appdata/ppokemon-rl/ppokemon-rl/server/run.sh uv run ppk-example
#   .../server/run.sh uv run --no-project upgrade_engine.py
#   .../server/run.sh bash
#
# - CPUs 0-9 and 12-19 only: the engine supervisor's gate times engines on CPU 11, which
#   shares a core with CPU 10; load there gets good engine work rejected as slower.
# - The GPU, through the NVIDIA runtime.
# - Samples for the fuzz campaign go to /mnt/user/transfer/ppk-samples ($PPK_SAMPLES_DIR).
# - Runs as uid 1000, like the engine's own containers, so it can read the engine repository.
set -e
ROOT=/mnt/nvme/appdata/ppokemon-rl
ENGINE_REPO=/mnt/nvme/appdata/ppokemon/repo
TTY=""
[ -t 0 ] && [ -t 1 ] && TTY="-it"
exec docker run --rm --init --shm-size=1g $TTY --user 1000:1000 --hostname tower-rl \
  --cpuset-cpus=0-9,12-19 \
  --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -v "$ROOT:/work" -v "$ENGINE_REPO:$ENGINE_REPO:ro" \
  -v /mnt/user/transfer/ppk-samples:/samples -e PPK_SAMPLES_DIR=/samples \
  -e HOME=/work/cache/home -e UV_CACHE_DIR=/work/cache/uv -e CARGO_HOME=/work/cache/cargo \
  -e UV_PYTHON_INSTALL_DIR=/work/cache/python \
  -e TORCHINDUCTOR_CACHE_DIR=/work/cache/inductor -e TORCHINDUCTOR_FX_GRAPH_CACHE=1 \
  -e TRITON_CACHE_DIR=/work/cache/triton \
  -w /work/ppokemon-rl ppk-rl "$@"
