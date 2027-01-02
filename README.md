# Augur

Reinforcement learning bot (`ppokemon-rl`) trained on the ppokemon battle engine: a Rust engine for Pokémon Champions
doubles (Regulation M-C / M-D) that matches Pokémon Showdown bug-for-bug, written by an unattended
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
uv run ppk-train                            # train the PPO agent by self-play on VecEnv (see below)
uv run ppk-train --teams meta --mutate-frac 0.5   # Reg M-C/M-D tournament pool + Nessie mutations
uv run ppk-specialist --help                # train archetype specialists (e.g. Perish Trap, Hard TR)
uv run ppk-distill --help                   # policy/value distillation from a teacher checkpoint
uv run ppk-exit --help                      # Expert Iteration (ExIt) distillation from search trajectories
uv run ppk-value-ft --help                  # value-head / search-critic calibration fine-tuning
uv run ppk-belief --help                    # train autoregressive CTSBeliefTransformer
uv run ppk-bring --help                     # train dedicated CTS BringValueTransformer (Team Preview)
uv run ppk-eval runs/<run>/latest.pt        # evaluate against Rust random, maxbp and heuristic bots
uv run ppk-tourney --run-dir runs/<run>     # round-robin Bradley-Terry Elo tournament + heatmap
uv run ppk-panel runs/<run>/latest.pt       # rate a generation against the fixed panel (see below)
uv run ppk-species runs/<run>/latest.pt     # per-species win rate and model valuation report
uv run ppk-lying-test runs/<run>/latest.pt  # species-ID perturbation / generalization probe
uv run ppk-limitless --help                 # scrape Limitless Reg M-D OTS tournament team pools
uv run --group showdown ppk-showdown --help # benchmark on local Showdown vs poke-env / Hibiki / Foul Play
uv run ppk-dash                             # live read-only training dashboard (http://127.0.0.1:8019)
uv run pytest                               # tests, including the observation v2 & action parity checks
uv run --no-project upgrade_engine.py       # move to the newest stable engine and rebuild
uv run --no-project upgrade_engine.py --status
```

- Which engine: branch `rl-stable` of the engine repository, which the supervisor moves to an
  engine once the fuzz campaign has run 1,000,000 battles on it without a divergence from
  Showdown. Upgrade between training runs, never during one, and log
  `ppokemon_rl.engine.engine_commit()` with every run.
- Samples: `SampleWriter` (`src/ppokemon_rl/samples.py`) saves about 1 in 1,000 finished
  replayable battles to `$PPK_SAMPLES_DIR` (PC: `\\tower\transfer\ppk-samples`), and the server's
  fuzz campaign replays them against Showdown; a disagreement becomes an engine fix task.
  Unrecordable battles (`fast_rng`, `species_overrides`, reseeded) are skipped automatically,
  while periodic evaluation battles run on unmutated `sodium` seeds so samples still flow when
  `$PPK_SAMPLES_DIR` is set.
- Engine API: see `example.py`, and in the engine repository `crates/py/src/lib.rs`,
  `crates/py/tests/`, `docs/OBSERVATION.md` and `docs/RL_TRAINING.md`.

## The PPO agent

PPO with self-play on `ppk_py.VecEnv`, a ~2.5M-parameter network with a state-conditioned
pairwise action head and 6 auxiliary heads, and end-of-battle rewards (+1 win, -1 loss).
`uv run ppk-train --help` lists all settings (`--teams`, `--mutate-frac`, `--opponent`,
`--pair-dim`, `--threads`, `--fast-rng`).

- `features.py`: encodes the engine's v2 observation vector (`OBSERVATION_LEN = 1735`,
  `OBSERVATION_VERSION = 2` in `docs/OBSERVATION.md`): P09 core state, R05 battle-scoped own
  and foe base stats + live foe types, and R07 foe visibility (`known` mask, announced
  `lastMove`/`currentAbility`/`currentSpecies`, active foe announced volatiles). Unseen foe
  slots encode to all zeros. `check_engine()` pins both length and version.
- `actions.py`: converts the engine's R06 `int16` legal action rows (`legal_actions`,
  `VecEnv.legal_actions_into` / `step_round`) directly into 4 indices per choice into 119
  component slots in one vectorized numpy pass (zero choice-string parsing).
- `agent.py`: legacy flat-MLP policy (`--arch mlp`): per-Pokémon-row shared MLPs + global MLP
  + trunk, policy logits, value head, state-conditioned pairwise action interaction
  (`--pair-dim 32`, Direction 4: coordinates active slots 1 & 2 and team-preview picks), and
  auxiliary heads.
- `structured.py`, `transformer.py`: **Looped Entity Transformer** (`--arch transformer`, ~3.7M
  params): consumes the engine's R17 structured observations (`observe_structured_into`: field +
  12 Pokémon + 16-event public history ring) grounded by static `dex_tables()` physics, runs a
  weight-tied Pre-RMSNorm + QK-Norm + SwiGLU recurrent core (`--prelude-layers 1 --core-layers 2
  --loops 3`, 7 effective layers) with input injection & test-time loop scaling (`--eval-loops`
  / `--loops`), and scores actions with entity-conditioned permutation-equivariant heads. Fully
  interoperable with legacy MLP checkpoints in `Arena`, `--anchor`, and `ppk-eval`.
- `arena.py`: `VecEnv`-backed parallel battle runner using pre-bound zero-copy buffers (`bind` +
  `step_bound`), R15 fused `same_step` autoresets, R13 per-slot panic isolation, R12 fast PRNG,
  and R16 built-in Rust baseline opponents (`random`, `max_base_power`, `simple_heuristics`).
- `teams.py`: loads team pools (`--teams random|meta|mix|<path.json>`, with `meta` reading the
  engine's `pools/teams_meta.json` Reg M-C Regional Championships OTS pool) and applies
  Nessie-style set mutations plus R05 battle-scoped `species_overrides` (`--mutate-frac`).
- `ppo.py`: the training loop (`ppk-train`). Uses BF16 mixed precision + TF32 on CUDA (`--amp`),
  supports periodic mutation/pool refresh (`--refresh-every`, `--meta-frac`, `--pool-size`),
  checkpoint resume (`--resume`), and fixed anchor evaluation (`--anchor`). Every `--eval-every`
  updates it benchmarks against the built-in Rust `random`, `max_base_power`, and
  `simple_heuristics` baselines plus its previous evaluation snapshot (and random-team
  generalization `vs_heuristic_random` when training on meta/mix pools). The learning rate falls
  linearly from `--lr` to `--lr-end` (3e-4 to 3e-5).
- `midgame.py`: with `--midgame-frac 0.15` (off by default), 15% of the learner's training games
  restart at turn 4-9 of a full game their slot played, by replaying its choices, then go on with
  new luck. They don't count towards league win rates or `train_win_rate`. Replays take rounds
  without decisions: with gen 8, 0.15 moves turns 4-9 from 38% to 41% of an update's decisions
  and leaves about 11% fewer of them (0.5: 48%, 31% fewer).
- `league.py`, `exploiter.py`: with `--opponent league`, half the training battles are against
  frozen snapshots of the learner, picked by PFSP (`(1 - p)²`) and evaluated in one `torch.vmap`
  pass (including per-snapshot pairwise embeddings). Adding `--exploiter-frac 0.25` enables a
  time-sliced **Main Exploiter (`ME`)** that climbs an automatic **Victim Curriculum** from older
  `main` snapshots up to live `M`, archives frozen exploiters into `League` (`role="exploiter"`)
  and `runs/<run>/exploiters/` whenever it exploits `M` (≥55%), and resets for a fresh cycle.
- `tournament.py`: `ppk-tourney` (and `--tourney-every N` during training) runs an incremental
  mirrored round-robin across milestones, archived exploiters, fixed anchors, and built-in Rust
  baselines, solving Bradley-Terry Elo ratings (±95% CIs) and writing `tournament.json` for the
  dashboard's **Tournament & Elo** tab.
- `panel.py`: `ppk-panel`, rates a checkpoint against the pinned panel in `panels/regmd.json`
  (see "Rating a generation").
- `auxiliary.py`: six trunk heads predict the opponent's choice in the same round, each visible
  Pokémon's HP change and faint by the next decision (masking unseen R07 foes and Illusion
  ambiguities), turns left, and next weather and terrain (`--aux all` by default, `--aux-coef 0.1`).
- `search.py`: neural-guided 1-turn **Bayesian Nash matrix search** (`MatrixSearcher`, enabled via
  `--search` on `ppk-eval` and `ppk-showdown`): samples `W` honest OTS determinized worlds (re-sampling
  which unrevealed opponent OTS mons were brought via `Env.from_state` plus hidden EV spreads via
  `Env.set_spreads`, and reseeding every branch with independent `fast,<hex>` PRNG streams / CRN),
  evaluates each `K_me × K_opp` payoff matrix in parallel on one persistent `ppk_py.VecEnv` + batched
  GPU value pass (with optional mid-turn `forceSwitch` resolution, zero-sum symmetrization, PiKL
  log-prior regularization, and decoupled `--search-value-ckpt`), and solves the incomplete-information
  game $\max_p \frac{1}{W} \sum_w \min_{q_w} p^\top M_w q_w$ via Regret Matching+.
- `value_ft.py`: `ppk-value-ft`, calibrates a Transformer's value head (or dedicated search critic
  via `--mode head|trunk-kl|critic-only`) on three streams: fast off-policy `VecEnv` battles
  (exploiters, heuristics, cross-arch checkpoints, exploratory perturbations), full `MatrixSearcher`
  trajectories (`z` + `v_search` + `v_td(λ)`), and unbiased multi-rollout MC-R labels on exact search
  `(a_i, b_j)` child states, with paired zero-sum antisymmetry loss.
- `evaluate.py`: `ppk-eval`, benchmarks a checkpoint against `all` (or one of `random`,
  `maxbp`/`max_base_power`, `heuristic`/`simple_heuristics`) or another checkpoint, on
  `--teams random|meta|mix|<path>`, with optional `--search` (`--search-k`, `--search-seeds`,
  `--search-worlds`, `--search-opp-prior`, `--search-opp-source`, and for endgame depth 2
  `--search-depth2-alive`, `--search-depth2-children`; see `docs/DEPTH2_CHILDREN.md`).
- `dashboard.py`, `dashboard.html`: `ppk-dash`, a zero-dependency read-only web dashboard
  (`runs/*/metrics.jsonl`, `config.json`, `train.log`, Showdown benchmarks, and `nvidia-smi`
  GPU telemetry). On `tower`, `sh server/dashboard.sh start` serves it at `http://192.168.1.49:8019`.
- `showdown.py`, `showdown_bench.py`: `ppk-showdown`, a checkpoint against poke-env Showdown
  bots or external challengers (`--challenge`, e.g. Foul Play Doubles) on a local server (supports
  `--teams` and `--search`).
- `turn_edge.py`: `python -m ppokemon_rl.turn_edge <replays> --checkpoint <ckpt>` shows at which turns
  games saved with `ppk-showdown --save-replays all` are won and lost: on reaching a turn, our win
  chance if both sides played like us from there, against the actual score. What it showed against
  Hibiki is in `docs/HIBIKI_FINDINGS.md`.

A run writes `runs/<run>/`: `config.json` with the engine commit, `train.log`, `metrics.jsonl`,
checkpoints (`latest.pt`, `update_NNNN.pt`), and `panics.jsonl` if any `VecEnv` slot panicked.
See `docs/DIRECTIONS.md` for how this design compares with top Reg M-C ladder bots
(mikumiku37 and Nessie123) and remaining directions (search, transformer/structured obs).

## Rating a generation

Generations beat each other in circles, so a win over the last one doesn't show progress.
`ppk-panel` plays a checkpoint against the same opponents every time: generations 003 to 008-r2 and
the heuristic bot, 2,000 paired battles each, without search, on five team pools. `random` is the
only pool that isn't in training; `hibiki20` is the Hibiki benchmark's 20 teams.

```
uv run ppk-panel runs/<run>/latest.pt                       # all pools, compared with 004 and 008-r2
uv run ppk-panel runs/<run>/latest.pt --pools random        # random teams only
uv run ppk-panel runs/<distill>/best.pt --pools random --compare-to 004 --max-drop 5
```

- Read the panel average (the mean win rate over the panel's checkpoints) and its change from a
  reference, which counts only opponents both have played.
- `--max-drop N` exits 1 if the panel average or the win rate against the bot is more than N points
  below a reference's, so a script with `set -e` stops there. Use it on random teams between
  distilling and PPO, and compare with 004: the later generations already lost that strength.
- The panel file pins its members by SHA-256, and a missing or changed file is an error. Copy them
  from the server to the same paths under `runs/`. Add a generation as a new member; don't replace one.
- Matches are saved in `runs/panel-regmd/` and reused until a checkpoint, the teams, a setting or
  the engine changes. Reports go there too, as JSON.

## Benchmarks against Showdown bots

`ppk-showdown` plays a checkpoint on a local Pokémon Showdown server against poke-env's
baselines (`random`, `maxbp`, `heuristic`) or external bots via `--challenge` (e.g. `hibiki`
via `server/hibiki.sh start`, or `foulplay` via `server/foulplay.sh start`). It defaults to
1,000 paired team-swapped battles (`--battles 1000 --paired`), supports `--teams`
(`random`, `meta`, `meta_mc`, `meta_md`, `limitless`, or a JSON pool), `--search`, `--cts`
(auto-enabled for CTS checkpoints), and parallel `--workers` (auto-sharding `--challenge hibiki`
across `hibiki1..hibiki4` and merging into one `battles.jsonl` and `summary.json`).

```
ssh root@tower /mnt/nvme/appdata/ppokemon-rl/ppokemon-rl/server/showdown.sh start   # once; stays up
uv run --group showdown ppk-showdown runs/<run>/latest.pt --opponent heuristic
uv run --group showdown ppk-showdown runs/<run>/latest.pt --challenge hibiki --teams runs/hibiki_pool_regmd.json --search
uv run --group showdown ppk-showdown random --opponent maxbp --battles 50           # the bridge alone
```

How the agent sees the battle: the engine matches Showdown exactly, so a `ppk_py.Env` given a
battle's seed, both teams and every committed choice is in the server battle's exact state.
The server is Showdown at the engine's pin plus `showdown/ppk-mirror.patch`, which sends
exactly that, privately, to players whose name starts with `ppk`. The agent then decides from
the same observations as in training. Before each decision the server's request is checked
against the engine's (the fuzz harness's canonical form), and at the end the winner. A battle
that fails a check is an engine bug: it's forfeited, left out of the win rate, and written to
`<out>/desync-*.json` with its input log (`node harness/replay.mjs` in the engine replays it).
Results go to `runs/showdown-<run>-<opponent>-<time>/` (`battles.jsonl`, `summary.json`).

First results (2026-11-05, 500 battles each, sampling from the policy; ±95% intervals):

| checkpoint | vs random | vs maxbp | vs heuristic |
|---|---|---|---|
| `selfplay-001` | 95.4% ± 1.8% | 55.6% ± 4.4% | 42.6% ± 4.3% |
| `aux-001` | 94.4% ± 2.0% | 62.2% ± 4.3% | 46.4% ± 4.4% |

No battle in those 3,000 lost the mirror. 500 battles take about a minute (8 at a time).

- poke-env's baselines don't quite fit Champions: their data says Outrage takes no target
  (here it does), and when they find no valid order (next to a locked move) they send
  Showdown's `default`, which the engine doesn't take and Showdown's own input log can't
  replay. In both cases the bench has the baseline play a random legal choice instead;
  `summary.json` counts these (`opponent_defaults_replaced`).
- Under Regulation M-C, teams with Battle Bond Greninja are drawn again: the engine's generator
  makes them, but Showdown's M-C validator refuses them (it turns them into Greninja-Bond), which
  would stall a run. Under Regulation M-D, Greninja-Bond is legal and allowed automatically.
- The server runs with `--no-security` (any name, no passwords) on port 8018: LAN only.
- It must be at the same Showdown commit as the training engine (`../ppokemon-engine/SHOWDOWN_PIN`);
  `server/showdown.sh rebuild` warns when they differ.
- The public ladder can't be mirrored this way (its seed and the opponent's choices are
  hidden); that needs an engine `Env` built from a position.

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
