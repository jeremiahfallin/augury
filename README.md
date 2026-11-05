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
uv run ppk-train                            # train the PPO agent by self-play (see below)
uv run ppk-eval runs/<run>/latest.pt        # play a checkpoint against a random player
uv run pytest                               # tests, including the observation layout check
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

## The PPO agent

A starter: PPO with self-play, a small network (about 2M parameters), and the reward only
at the end of a battle (+1 win, -1 loss). `uv run ppk-train --help` lists the settings.
`uv run ppk-train --updates 20` is a one-minute check that it learns: on the PC it goes
from 50% to about 80% against a random player.

- `features.py`: the engine's observation vector (`observation_array`, laid out as in the
  engine's `docs/OBSERVATION.md`) as network inputs: dex ids become learned embeddings,
  other values symlog'd, split into a global row and one row per Pokémon. The layout is
  pinned to the engine's `OBSERVATION_LEN`; training refuses to start when it changes, and
  `_layout()` needs updating from the new OBSERVATION.md (`tests/test_features.py` checks
  it against the dict observation).
- `actions.py`: a legal choice string ("move rockslide -1 mega, switch 3", "team 3, 5, 1, 2")
  is scored as a sum of logits from one 119-wide vector, one per active slot (or per picked
  Pokémon at team preview), and the policy is a softmax over exactly the legal choices.
- `agent.py`: the network. One MLP per row kind, shared across the six team slots, then a
  trunk with policy and value heads (and any auxiliary heads).
- `arena.py`: many battles at once, each side played by a batched player (the policy, or
  random), with one network forward per decision round.
- `ppo.py`: the training loop (`ppk-train`). Every 10 updates it plays 400 battles against
  a random player and against its own snapshot from the previous evaluation. The learning
  rate falls linearly from `--lr` to `--lr-end` (3e-4 to 3e-5).
- `league.py`: with `--opponent league`, half the training battles are against frozen
  snapshots of the learner (one every 10 updates), picked mostly from those it still
  struggles against (prioritized fictitious self-play). All snapshots share one batched
  forward per round (`torch.vmap`), which still costs about 0.85 s per update. Over 300
  updates neither it nor the learning-rate decay beat plain self-play (results in
  `docs/DIRECTIONS.md`), so self-play stays the default.
- `auxiliary.py`: extra heads on the trunk predict the opponent's choice in the same round,
  each Pokémon's HP change and whether it faints by the next decision, the turns left, and
  the next weather and terrain. The targets come from the rollout, and their losses join
  PPO's at `--aux-coef` (0.1). On by default (`--aux all`; `--aux opp` picks heads, `--aux ""`
  turns them off): over 300 updates they beat the same run without them 53.6% of the time,
  for about 10% more training time (results in `docs/DIRECTIONS.md`).
- `evaluate.py`: `ppk-eval`, a checkpoint against a random player or another checkpoint.

A run writes `runs/<run>/`: `config.json` with the engine commit, `train.log`, `metrics.jsonl`,
checkpoints (`latest.pt`, `update_NNNN.pt`), and `panics.jsonl` if the engine panicked (a
battle record plus the choices that panicked it, for an engine bug report). Battles go to
the fuzz campaign through `SampleWriter` when `$PPK_SAMPLES_DIR` is set.

Where to take it next: a stronger fixed opponent than random to measure
against (a simple damage heuristic), a policy head that scores a move by its embedding
rather than its slot (so what it learns about a move carries over between Pokémon), and
rollout throughput (one Python process plays about 7,500 decisions/s in self-play, mostly
spent reading choice strings and stepping; worker processes would multiply it).
`docs/DIRECTIONS.md` compares this agent with two bots that topped the Reg M-C ladder
(mikumiku37 and Nessie123) and ranks what to take from them.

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
nohup server/run.sh uv run ppk-train --run NAME > /tmp/ppk-train-NAME.out 2>&1 &   # detached; progress in runs/NAME/train.log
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
