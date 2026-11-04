# ppokemon-rl

Reinforcement learning on the ppokemon battle engine: a Rust engine for Pokémon Champions
doubles (Regulation M-C) that matches Pokémon Showdown bug-for-bug, written by an unattended
coding agent on the server (tower) and checked against Showdown around the clock.

## Layout

```
dev/projects/
  ppokemon-engine/   the engine: a clone of the server's engine repository, read-only here
  ppokemon-rl/       this project
```

The engine's Python bindings (`ppk_py`) are built from `../ppokemon-engine/crates/py`
(`[tool.uv.sources]` in `pyproject.toml`). The server has the same layout under
`/mnt/nvme/appdata/ppokemon-rl/`.

## Use

```
uv run ppk-example                          # a short tour of the engine API (src/ppokemon_rl/example.py)
uv run --no-project upgrade_engine.py       # move to the newest stable engine and rebuild
uv run --no-project upgrade_engine.py --status
```

- Which engine: branch `rl-stable` of the engine repository, which the supervisor moves to an
  engine once the fuzz campaign has run 1,000,000 battles on it without a divergence from
  Showdown. Until the first one, `upgrade_engine.py` takes the latest accepted engine
  (`--latest` does that on purpose; a commit argument pins one). Upgrade between training
  runs, never during one, and log `ppokemon_rl.engine.engine_commit()` with every run.
- Samples: give training a `SampleWriter` (`src/ppokemon_rl/samples.py`) and call
  `maybe_save(env)` per finished battle. It saves about 1 in 1,000 to the folder in
  `$PPK_SAMPLES_DIR` (PC: `\\tower\transfer\ppk-samples`), and the server's fuzz campaign
  replays them against Showdown; a disagreement becomes an engine fix task. It needs
  `Env.record()` (engine task R03) and stays off until an upgrade brings it.
- Engine API: see `example.py`, and in the engine repository `crates/py/src/lib.rs`,
  `crates/py/tests/test_env.py`, `docs/OBSERVATION.md` and `docs/RL_TRAINING.md`.

## On the server

Training runs in a container (the host has no Python): `server/run.sh <command>` runs a
command in it with the GPU, the samples folder, and CPUs 0-9 and 12-19 only (the engine
supervisor benchmarks on CPU 11; never take CPUs 10-11).

```
ssh root@tower
cd /mnt/nvme/appdata/ppokemon-rl/ppokemon-rl
server/run.sh git pull                                   # after pushing from the PC
server/run.sh uv run ppk-example
server/run.sh uv run --no-project upgrade_engine.py
```

First-time setup (done on 2026-11-04):

```
ssh root@tower git init -q --bare -b main /mnt/nvme/appdata/ppokemon-rl/ppokemon-rl.git
git remote add origin ssh://root@tower/mnt/nvme/appdata/ppokemon-rl/ppokemon-rl.git    # on the PC
git push -u origin main
ssh root@tower git clone -q /mnt/nvme/appdata/ppokemon-rl/ppokemon-rl.git /mnt/nvme/appdata/ppokemon-rl/ppokemon-rl
ssh root@tower sh /mnt/nvme/appdata/ppokemon-rl/ppokemon-rl/server/setup.sh
```

On a new PC: clone the engine next to this project
(`git clone ssh://root@tower/mnt/nvme/appdata/ppokemon/repo ppokemon-engine`), then
`uv run --no-project upgrade_engine.py`. Building the bindings needs a Rust toolchain.
