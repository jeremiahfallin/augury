# Unimplemented Bot Ideas Backlog (from pkmn.ai Discord Logs)

A prioritized backlog of **unimplemented** ideas from the pkmn.ai Discord archive (`Oct 2020 – Dec 2026`, detailed period notes in [discord/](discord/) and original Dec 7 summary in [DISCORD_IDEAS.md](DISCORD_IDEAS.md)), audited against our current codebase as of `2026-12-18`.

## Already Implemented (for reference — skip re-implementing)

| Idea | Where it lives |
|---|---|
| Autoregressive CTS belief model + label smoothing + multi-pool rotation + World-0 MAP | `cts_belief.py`, `search.py` |
| Dedicated Team Preview value & Nash solver (`ppk-bring`) | `bring_value.py`, `search.py` |
| BCE & HL-Gauss distributional value heads + static `val_bce` logging | `value_loss.py`, `ppo.py`, `value_ft.py`, `exit_distill.py`, `distill.py` |
| Asymmetric omniscient CTS critic (`--omniscient-critic`) | `arena.py`, `ppo.py` |
| Zero-species-memorization legal movepool / ability / Mega bag (`--species-mode movepool`) + lying test (`ppk-lying-test`) | `structured.py`, `transformer.py`, `lying_test.py`, `ppo.py`, `distill.py` |
| Hidden sleep & confusion counter resampling + `world_weights` in Bayesian Nash & closer | `search.py` |
| Risk-averse endgame closer (`--search-closer`) & capped multi-world ply-2 deepening (Search v5) | `search.py` |
| Ataraxos PPO dynamic damping (`--magnet-coef`) & MIRAS Huber loss (`--huber-delta`) | `ppo.py`, `value_ft.py` |
| Floor under every legal move (`--floor-coef`, MewsTruck uses 0.001) & higher upper PPO clip (`--clip-high`, MewsTruck uses 0.28), off by default ([V10 guide](https://gist.github.com/pkmnbotguy/0fab9f6127cadce3fdd7310567206f04)) | `ppo.py` |
| Mid-game starts from our own games (`--midgame-frac`, MewsTruck uses 0.15), off by default | `midgame.py`, `arena.py`, `ppo.py` |
| Gen-5 archetype specialists (Perish Trap + Hard TR) + RAM-backed multi-gen League (`--seed-league`) | `specialist.py`, `league.py`, `ppo.py` |
| Expanded & engine-validated 520-team Reg M-D pool (96 species, 24 Perish Trap, 19 Hard TR) | `pools/teams_regmd.json` |
| Paired 1,000-game parallel team-swapped evals (`ppk-eval`, `ppk-showdown`, Hibiki runner) | `arena.py`, `evaluate.py`, `showdown_bench.py` |

---

## Tier 1 — Highest ROI Next Experiments (Training, Architecture, Search Core)

### 1. Separate policy-play vs. search-play value calibration
- **Sources:** MildThings (`10-05`), nessiedev (`10-26`), Shao, sauce.
- **Idea:** Policy-play games are weaker than search-play games, causing a ~`1:1.17` logit compression on value estimates (`95-5` under search looks like `92-8` under policy play). Fine-tuning one value head on policy games can actually *hurt* search.
- **Where it lands:** `transformer.py`, `value_ft.py`, `exit_distill.py`, `search.py`.
- **Action:**
  - Plot value calibration separately on policy-vs-policy and search-vs-search games to measure the compression.
  - Add either a `play_mode` input flag or a second `search_value_head` trained on search-played trajectories, and query that head at search leaves.
  - Log `KL(static value → depth-1 search value)` per checkpoint to monitor how much search still adds.
- **Impact / Effort:** High / Low–Medium.

### 2. KataGo-style terminal auxiliary heads + trunk gradient budgeting
- **Sources:** Shao (`chunk_14`), nessiedev (`chunk_13–15`), MissingNoZero (`11-27`).
- **Idea:** Predict each Pokémon's final end-of-battle status (fainted/alive, final HP), final HP margin, and cumulative future pairwise damage (who ever damages whom — extends horizon). Shao cut games-to-parity from `800M → 60M` and stopped late-game "trolling" at ≥99% win rate. Both nessiedev and MissingNoZero warn that unbudgeted value/aux losses can swamp the shared trunk.
- **Where it lands:** `auxiliary.py` (currently next-turn only except `turns`), `transformer.py`, `ppo.py`.
- **Action:** Add terminal per-mon survival/HP + final HP-margin heads (and optionally pairwise cumulative damage); log per-head gradient norms into the shared trunk and cap/budget them.
- **Impact / Effort:** Medium–High / Low.

### 3. PPO plateau breakers: advantage winsorizing, high-LR SWA, Nash weight merging, Muon
- **Sources:** cryolite (`11-25` to `11-29`), batista (`11-04`, `11-27`), Dogs (`11-07`), MildThings (`10-06`, Fusion-PSRO arXiv `2405.21027`).
- **Where it lands:** `ppo.py`, `league.py`.
- **Action:**
  - **Winsorized advantages:** percentile-clip extreme advantages before the PG loss (cryolite broke a plateau the same day).
  - **Advantage filtering** (Ataraxos, arXiv `2511.07312`): drop lowest-|advantage| decisions from PG only (keep all for value loss); keep an off-switch since cryolite/MNZ saw mixed A/Bs.
  - **High constant LR + SWA / EMA checkpoint evaluation:** keep LR high and average checkpoints across the second half of training (evaluate the averaged model as an extra league member).
  - **Nash-weighted checkpoint merging (Fusion-PSRO):** solve Nash over cycling same-lineage league checkpoints using our existing RM+ solver and average their *weights* in the Nash proportions.
  - **Muon optimizer** on hidden matrices (batista & Dogs both found Muon strictly better than AdamW at high LR).
- **Impact / Effort:** Medium–High / Low.

### 4. Architecture & feature A/Bs for the Looped Entity Transformer
- **Sources:** sauce (`11-26`), nessiedev (`11-04`, `11-19`), heyo392 (`11-19`), xTimeCrystal (`11-14`), cryolite (`11-20`), wildfire (`12-02`).
- **Where it lands:** `transformer.py`, `structured.py`.
- **Action:**
  - **Equal-FLOPs ablation: wider vs. looped depth:** late-Nov VGC devs (`sauce` 11-26) specifically reported wider beat deeper and looped transformers didn't help in VGC. Benchmark `loops=1` + wider `d_model` vs. `loops=3` at matched FLOPs/wall-time before scaling further.
  - **2–4 register tokens:** blank global scratchpad tokens (`nessiedev` expects synergy with depth/looping).
  - **Dedicated learned switch action tokens** instead of overloading Pokémon entity tokens (`heyo392`).
  - **`ln(stat)` channels:** makes Tailwind/paralysis/boost speed comparisons additive (`nessiedev`).
  - **Min/max damage-calc & KO% features** (my moves vs. foe active/bench and vice versa — watch multi-hit moves; `xTimeCrystal`, `cryolite`, `wildfire`).
- **Impact / Effort:** Medium–High / Low–Medium.

### 5. Search speedups, trap-triggered ply-2, and anti-overconfidence
- **Sources:** nessiedev (`11-24`), pmariglia (`2025-07`), Ostro (`11-08`), Spreek (`11-20`), Shao (`11-07`), open-cover (`11-09`, `11-25`), ilikenoms (`11-11`), Shieldpoke (`11-14`).
- **Where it lands:** `search.py`.
- **Action:**
  - **Ally-target pruning with exception list:** skip ally-targeted moves outside 2v2 except pivots (with live bench), stat drops into Contrary, hit-triggered abilities (Stamina, Flash Fire + Fire, Rage Fist, Beat Up-Justified), TR self-para, healing/support (Pollen Puff, Decorate), and anti-sleep self-status.
  - **Two-sided lazy double oracle:** seed both sides with top 3 candidates and score each new candidate only against the opponent's active Nash support (our `opp_screen_k` currently screens opponent side only).
  - **Net-eval transposition cache:** canonicalize PP ≥ 4 as equal, ignore irrelevant `lastMove`, and fold left/right mirror states (~40% hit rate for Nessie).
  - **Trap-triggered ply-2 deepening:** trigger selective depth-2 not just on `alive <= 2`, but on tactical traps (Choice-lock after KO, Encore/Disable, forced switch-ins) and generalize to reach² × Bernoulli-entropy priority deepening across depths.
  - **Opponent-model shrinkage & equilibrium-in-support:** penalize overconfidence in opponent-reply modeling (Spreek's major win); optionally exploit predicted opponent policy *only within the ε-regret Nash support* (Shao, open-cover).
  - **Adaptive per-turn search budget:** stop early when `KL(p_t, p_{t-1})` drops below threshold or win prob is >92% / <8% / pure >5% margin; use more worlds + shallower early, fewer worlds + deeper late.
  - **MMD-style magnet search vs. raw Nash:** sweep PiKL `prior_bonus` / MMD magnet and ensure every top-k joint action is covered.
- **Impact / Effort:** High / Low → Medium.

---

## Tier 2 — CTS Belief, World Sampling & Live Ladder Play

### 6. Action-likelihood world weighting (`P(observed move | world)`)
- **Sources:** basket (`2024`), obi & open-cover (`2025-09`, `11-16`, `11-25`), sirpopiel (`11-16`), sauce (`11-25`).
- **Idea:** Multiply each determinized world's prior weight by how likely the opponent's *actual observed choices* were under our policy playing from that world (e.g., someone who didn't Protect a lethal hit probably doesn't have Protect). Optionally amortize with a small log-policy history predictor to avoid re-running past turns.
- **Where it lands:** `belief.py`, `search.py` (feeds directly into our new `world_weights` parameter in `solve_bayesian_nash_rm_plus`).
- **Caveat:** LordNimnim saw no gain in CTS VGC; always benchmark against teams *outside* the prior (`pmariglia`).
- **Impact / Effort:** Medium–High (CTS) / Medium.

### 7. Frequency- & `BringValueTransformer`-weighted unrevealed back-mon sampling + known-paste matching
- **Sources:** wildfire (`12-02`), Maxouille, batista (`11-10`), pmariglia (`2024-02`).
- **Where it lands:** `search.py` (`all_combos` at line ~854 currently samples unrevealed back-2 combinations uniformly), `belief.py`, `cts.py`.
- **Action:**
  - Weight unrevealed back-2 bring combinations by `BringValueTransformer` / pool frequency instead of uniform `itertools.combinations`.
  - Match revealed CTS opponent Pokémon/moves/items against our 520-team Reg M-D pool and public pastes (with a non-zero floor for unseen/rare sets).
- **Impact / Effort:** Medium–High (CTS) / Low–Medium.

### 8. Live Belief-Model soft embeddings inside the Battle Net (Option 2 upgrade)
- **Sources:** freezai (`11-19`).
- **Idea:** Upgrade `--species-mode movepool` (which pools uniformly/salience-weighted over the Pokédex legal learnset) so at inference/search/fine-tune it can optionally take live posterior probabilities from `CTSBeliefTransformer` as soft weighted `item_emb` / `ability_emb` / `move_enc` embeddings on unrevealed foe slots.
- **Where it lands:** `transformer.py`, `cts_belief.py`, `search.py`.
- **Impact / Effort:** Medium–High (CTS) / Medium.

### 9. Belief realizability, consistency, and train/deploy parity audit suite
- **Sources:** sauce (`11-10`), batista (`11-10`), pmariglia (`2024-08`), baskuit (`2024–2025`), heyo392 (`11-05`), Azathoth (`11-10`), Shieldpoke (`11-10`).
- **Where it lands:** `tests/`, `belief.py`, `search.py`, `showdown.py`.
- **Action:**
  - Assert `0%` of determinized worlds contradict observed speed order, damage rolls, or revealed moves/items/abilities.
  - In self-play where true sets are known, assert the belief tracker never assigns `0` mass to the true world.
  - Add hard negative action constraints (two distinct moves rules out Choice item; status move rules out Assault Vest; Leftovers / fixed-fraction HP ticks pin max HP) and a doubles speed-inference LP (`kman`, also detects Choice Scarf); treat observed speed ties as 50/50 (`pre`).
  - Feed one battle through both the training encoder and the live Showdown encoder (`showdown.py`) and assert identical tensors + zero leakage of hidden fields (especially important for public ladder without `|ppkmirror|`).
- **Impact / Effort:** High / Low–Medium.

### 10. Best-of-3 (Bo3) information carry-over & venue-aware determinism
- **Sources:** Ostro (`12-04`), HSahovic (`11-28`), batista (`12-03`), sauce (`12-06`), heyo392 (`12-06`).
- **Where it lands:** `belief.py`, `cts.py`, `showdown_bench.py`, `search.py`.
- **Action:**
  - Persist revealed items, abilities, moves, and inferred spreads from Game 1 into Games 2–3 of a Bo3 set.
  - Make deterministic vs. mixed sampling configurable by venue: deterministic/greedy on memoryless arenas (like Olympus Mons), mixed Nash on persistent ladders and Bo3 sets where opponents adapt.
  - Optionally fit a lightweight online per-match opponent temperature by maximum likelihood (`sirpopiel`); avoid per-opponent "brain jar" nets (`batista` found they didn't help).
- **Impact / Effort:** Medium (Bo3/ladders) / Low–Medium.

### 11. Fast exact Nash solver micro-benchmark for small pruned matrices
- **Sources:** open-cover (`11-23`, `lrsnash` rewrite: ~2.4 µs for 9×9 constant-sum).
- **Where it lands:** `search.py`.
- **Action:** Benchmark an exact LP / vertex solver against iterative RM+ on the pruned 5×5–12×12 matrices our search actually solves, and dispatch by matrix size if faster/more exact.
- **Impact / Effort:** Low–Medium / Low.

---

## Tier 3 — Team Pools, Distillation, Specialists & Meta-Solving

### 12. Mutation recipe fixes & team-pool hygiene
- **Sources:** nessiedev (`11-04`, `10-03`), MildThings (`10-08`), Shieldpoke (`11-14`), pelle (`12-03`), batista (`12-03`).
- **Where it lands:** `teams.py`.
- **Action:**
  - Add ~2–5% **deliberately degenerate sets** (Protect + Detect, 2–3 move sets, physical boosts with special moves) so any future team search doesn't hill-climb into evaluator blind spots.
  - Add **team chopping / recombination** (keep ~3 mons from a real team + substitute 3 role-matched mons) and explicit mixture ratios (e.g. 60% real / 30% perturbed / 10% near-random) plus a **species coverage guarantee** so every legal Reg M-D mon appears at least once.
  - Draw far more than 32 R05 species-override tables per refresh (currently capped at 32 in `teams.py`), keep illegal set swaps OFF under CTS, and never pass R05-mutated battles into belief tracker training.
  - Role-bucketed random-team generation (`pelle`, `LordNimnim`).
- **Impact / Effort:** Medium–High / Low–Medium.

### 13. Fast light-search ExIt, SARSA Q-head, and large-to-small search critic distillation
- **Sources:** batista (`11-18` to `11-22`), Dogs (`11-17`), open-cover (`11-26`), sauce (`11-15`), cryolite (`11-20`), nessiedev (`11-06`).
- **Where it lands:** `exit_distill.py`, `distill.py`, `transformer.py`, `search.py`.
- **Action:**
  - **Light-search ExIt:** prune ExIt collection to top-5 own × top-3 opponent (from `opp` aux head) with opponent switches forced in, so labels run near self-play speed; gate ExIt on search beating the bare policy first, and follow `ExIt/distill → PPO` order (`LordNimnim`, `HSahovic`).
  - **Large → small fast search evaluator:** distill a wide/large model into a 1–2M fast leaf evaluator for search while keeping the larger net as policy prior (`sauce` got 7× faster CPU leaf evals; `cryolite` lost only ~10 Elo distilling to 1M).
  - **Student expected-SARSA Q-head:** distill Q-values from a teacher for sim-free 1-ply payoffs (`open-cover`).
  - **Cross-lineage value ensembling:** average leaf values across two distinct lineages (e.g. different arch/training runs) inside `MatrixSearcher` (`nessiedev`).
- **Impact / Effort:** Medium–High / Medium.

### 14. Automated team building, Nash team mixtures & Thompson sampling
- **Sources:** batista (`12-03`, `12-06`, gist `a8b354f36b5d060e3091d2c43ac8cf38`), Dogs (`11-08`, `11-20`), heyo392 (`12-06`), sauce (`12-06`), HSahovic (`12-06`), Scotteh (`12-06`).
- **Where it lands:** new script (e.g. `teambuild.py`) built on `evaluate.py` + `search.py`'s RM+ solver.
- **Action:**
  - **Staged-elimination (successive-halving) team search** weighted by the actual opponent field: policy-only early rounds (watch for HO bias, `router`), search-on finals.
  - **Solve Nash / CFR over the team-vs-team matchup matrix** using our existing RM+ solver; validate against external bots (Foul Play, Hibiki, ladder) — never trust self-play rankings alone (`Ostro`).
  - **Thompson sampling over a 5–6 team portfolio** at ladder play time (`HSahovic`).
  - **Damage-calc survival threshold EV tuner** for finalist teams (`batista`, `Scotteh`), and per-team win-rate telemetry in league evals to prune weak teams (`open-cover`).
- **Impact / Effort:** Medium–High (BYOT/ladder) / Medium.

### 15. Rival imitation "jars", team-specialist cycling, and cross-regulation tokens
- **Sources:** batista (`11-12`, `11-30`), LordNimnim (`11-15`), Shieldpoke (`11-10`, `11-15`), HSahovic (`11-10`), open-cover (`11-10`).
- **Where it lands:** `league.py`, `specialist.py`, `distill.py`, `transformer.py`.
- **Action:**
  - Train lightweight imitation nets ("brains in jars") on public `vgc.bot` / `pkmn.bot/api/archives` logs (filtering out weak/stale bots) as a small slice of league opponents for style diversity.
  - **Team-specialist fine-tuning + cycling:** for BYOT play, fine-tune 100% on one target team (batista jumped `63% → 80%`) while keeping the generalist separate; periodically distill specialists back into the generalist (`LordNimnim`, `Shieldpoke`).
  - **Regulation / format token:** add a regulation ID token and keep a small off-regulation slice so quarterly shifts (Reg M-D → M-E) warm-start cleanly in hours.
- **Impact / Effort:** Medium / Medium.

### 16. Mid-game, bad-lead & lost-game start-state curriculum
- **Sources:** nessiedev (`chunk_14`), LordNimnim (`11-05`, `11-11`), Spreek (`11-06`).
- **Where it lands:** `arena.py`, `ppo.py` (needs fast state-restore / custom start states in `VecEnv` — see Engine Requests below).
- **Action:** Seed a fraction of training episodes from 3v3 / 3v2 / 2v2 states, forced bad leads, Perish counter = 1–2 states, and random turns from lost games played from both sides (`LordNimnim` gained +5–6% self-play).
- **Impact / Effort:** Medium / Medium (engine-gated).

---

## Tier 4 — Evaluation, Rating & Diagnostics

### 17. Position puzzle suite & search-vs-search eval harness
- **Sources:** Shieldpoke (`12-03`), sirpopiel (`12-03`), Scotteh (`11-30`).
- **Where it lands:** `evaluate.py` / new `puzzles.py`.
- **Action:** Mine a fixed suite of tactical positions where deep search and shallow search (or checkpoints) disagree so search/belief tweaks evaluate in minutes rather than hours. Always benchmark search changes in **search-vs-search** or vs. external bots (Hibiki, Foul Play), never only search-vs-own-policy.
- **Impact / Effort:** High / Low–Medium.

### 18. SPRT stopping, matchup-vs-RNG variance decomposition & luck decomposition
- **Sources:** pre (`11-23`, `12-04`), pmariglia, Shieldpoke (`12-05`), MildThings (`10-03` to `10-06`), nessiedev (`11-07`).
- **Where it lands:** `evaluate.py`, `arena.py`, `analyze_replays.py`.
- **Action:**
  - Add SPRT sequential stopping bounds to paired evals.
  - Run fixed-matchup × fixed-seed decomposition to quantify matchup variance vs. RNG variance in Reg M-D.
  - Implement MildThings' luck decomposition (preview, opponent blunder, our deviation, eval slippage, cell/intrinsic luck) for low-variance gating (keep out of multi-epoch CE training targets).
- **Impact / Effort:** Medium–High / Low–Medium.

### 19. Random-effects Davidson Elo, exploitativeness metric & exploitability probe
- **Sources:** pre (`12-04`, Olympus Mons model), dogs (`11-30`), nessiedev (`11-09`).
- **Where it lands:** `tournament.py`.
- **Action:**
  - Upgrade Bradley-Terry to pre's 5-category Davidson model with ties + match-level matchup random effect (`σ_τ`) refit by batch MAP.
  - Add `dogs`' **exploitativeness metric** (residual win rate vs. lower-rated opponents) and `nessiedev`'s **exploitability probe** (reveal action distributions on ~1/5 turns to an exploiter).
  - Include the Kowtow Cleave / 8-PP Sucker Punch endgame as an exact solver unit test.
- **Impact / Effort:** Medium / Low.

### 20. Game-state leak stats, dead-input probes & automated LLM loss review
- **Sources:** batista (`11-06`, `11-13`, `12-04`), MNZ (`11-11` to `11-20`).
- **Where it lands:** `analyze_replays.py`, `move_style.py`.
- **Action:**
  - Bucket action rates (% Protect, % double-Protect, % switch, % Fake Out) by mons-left differential (`4v4`, `3v4`, `3v3`, `2v3`) against strong opponents to expose leaks (batista caught a 3v3/3v4 over-switching leak) and oversample those states.
  - Add automated per-input ablation probes to catch dead/silently-broken features (`MNZ`).
  - Run periodic automated LLM loss reviews on benchmark losses (capped at ≤2 review rounds to avoid hallucinated bugs, `pelle` arXiv `2505.19184`).
  - Experimental: test single-direction activation steering toward Protect/switch on raw policy (`batista` saw a gain; don't stack two edits).
- **Impact / Effort:** Medium / Low.

---

## Engine Supervisor Requests (`../ppokemon-engine` is Read-Only Here)

1. **Exact chance-branching hook:** force misses, secondary effects, KO vs. median non-KO damage roll, and >20–30% HP crits (Nessie achieved ~0.3% RMS vs. full enumeration without random seeds).
2. **Speed-comparison & activation-order events:** emit an event at every site the engine compares/reads speed or ability activation order so the Python belief tracker can be fuzzed for 100% coverage (`nessiedev` 11-07).
3. **Load a position into one `VecEnv` slot** (`fork_from` fills every slot with the same one): for made-up starts such as 3v2 or a Perish Song about to go off, and to skip the replays of `--midgame-frac`, which already restarts our own games without it.
4. **Nasty mechanic torture tests to forward:** Metal Burst / Comeuppance non-integer damage into Substitute; Mega Absol Curse vs. Good as Gold on same turn; Normal Gem boosting landing Future Sight; Flash Fire partner accuracy check vs. spread Fire moves; Perish Song + Eject Button + Dondozo interactions; `partiallytrapped` / `lockedmove` `from_state` counter resampling without losing packed move/source metadata.

---

## Negative Results & Pitfalls to Avoid

- **MCTS in doubles/VGC:** repeatedly lost to 1-ply / selective-2-ply matrix Nash at equal compute (`nessiedev`, `batista`, `MNZ`, `Dogs`).
- **Naive full depth-2+ VGC search:** >2 plies adds noise or tiny gains (`batista`, `HSahovic`, `pelle`, `Dogs`); deepen selectively only.
- **Multi-epoch CE on luck-adjusted labels outside `[0, 1]`:** has no stationary point and diverges (`nessiedev`).
- **PPO → ExIt order:** often stalls; prefer `ExIt/distill → PPO` (`LordNimnim`, `HSahovic`).
- **Fine-tuning OTS on a CTS model (or vice versa):** keep OTS and CTS as separate branches (`batista`, `HSahovic`).
- **Tuning against a single benchmark:** best responses collapse to pure strategies (`nessiedev`).
- **Monotonicity losses:** raised BCE and doubled compute; use degenerate sets in data instead (`nessiedev`).
- **NNUE-style ultra-fast weak evaluators:** 20× speed buys only ~0.5 ply in fast-branching chance games (`nessiedev`).
- **Silent replay contamination:** ~36% of scraped Showdown replays are bot games (`Braindean`).
