# Augur (`ppokemon-rl`)

Jeremiah's RL training project for Augur on the ppokemon battle engine. `README.md` has the layout,
commands and server setup.

- The engine is `../ppokemon-engine` (a clone of the engine supervisor's repository on tower),
  used through its Python bindings `ppk_py`. Don't edit it: an unattended agent writes the
  engine and a supervisor judges every change (operator workspace: `../ppokemon-ops`). Move it
  only with `upgrade_engine.py`, between training runs.
- Log `engine_commit()` with every training run.
- On tower, training runs only through `server/run.sh`, which keeps it off CPUs 10-11 (the
  supervisor's speed benchmark runs on CPU 11).
- Samples for the fuzz campaign go through `SampleWriter` (about 1 in 1,000 battles, written
  under a temporary name, then renamed); see `docs/RL_TRAINING.md` in the engine.
- Evals default to ≥ 1,000 paired games run in parallel (`ppk-eval` uses 128 `VecEnv` envs or
  `--workers 4` for `--search`; `ppk-showdown` defaults to `--battles 1000` with parallel
  `--workers`, e.g. `server/hibiki.sh start` launches 4 workers `hibiki1..hibiki4` and
  `ppk-showdown ... --challenge hibiki` auto-shards across them and merges into one `summary.json`).
- Python: use `uv`.
