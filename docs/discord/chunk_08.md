# Chunk 8: 2024-02-28 to 2024-08-02

The channel split its time between pkmn.ai housekeeping and serious search engineering. On the housekeeping side, pre wrote project summaries, planned a bot leaderboard (first open event likely gen4 randbats) and argued about data-grant and privacy policy. On the search side, basket ("Deleted User" in the logs) built simultaneous-move alpha-beta with exact Nash solving (pinyon/oak + lrsnash on libpkmn RBY) and generated 2M self-play games. pmariglia rewrote his bot's engine in Rust, reached a top-100 / ~75% GXE gen4 randbats ladder rating, switched from expectiminimax to MCTS, added reverse damage calcs, and named the bot Foul Play (2024-07-16). Other threads: the Wang MIT thesis (AlphaZero-style gen4 randbats bot), kman's VGC/doubles work (LP speed inference, CFR reading, reuniclusVGC postmortem) and obi's Technical Machine action-prediction benchmark. MildThings and nessiedev do not appear in this chunk.

## Ideas

### 1. Decoupled-UCT MCTS with a tuned sigmoid eval at leaves beats expectiminimax. Never use random rollouts.
- **Who / when:** pmariglia 2024-07-04, 07-15, 07-31, 08-01; basket and pre replying 07-04
- **Idea:** Replace depth-limited expectiminimax with decoupled UCT (each side runs its own bandit over its own moves at a simultaneous node). Chance nodes are *sampled* by their probability instead of fully enumerated, and leaves are scored with the hand eval passed through a tuned sigmoid, not random rollouts. Time is spent where probability mass is and is not wasted on low-chance branches. The exploration constant needs tuning. MCTS is anytime, whereas iterative-deepening AB has a discontinuity between depth n and n+1 (pre).
- **Evidence:** At 100 ms/decision over 2,000 self-play games, MCTS beat expectiminimax 55% in randbats and up to 65% in standard formats. For comparison, depth 3 vs depth 2 expectiminimax was only 54%. MCTS is weaker when many opposing mons are unrevealed (start of non-preview battles). It runs about 2M iterations per 10 s, and the ladder uses 10 s/move. Memory: 2.2M iterations peaked near 3.3 GB. That is ~17M stored instructions (avg 7.7 per move pair, 12 bytes each, ~200 MB); nodes are ~200 bytes, three HashMaps are removable, and expansion builds instructions for up to 81 move pairs. basket: decoupled UCT does not converge to Nash in theory, and his own MCTS played worse than his AB.
- **Fit for ppokemon-rl:** extends neural-guided search; impact H, effort M. A sampled, anytime search with value-net leaves could beat a fixed 1-turn K×K matrix when the time budget is large. Sampling chance outcomes by probability matches how CRN determinization works. Benchmark it against the current RM+ matrix search before adopting it.
- **Links:** none (pmariglia/showdown repo discussed generally)

### 2. Reverse-damage-calc elimination of opponent spreads/items, plus CI fuzzing of the belief tracker
- **Who / when:** pmariglia 2024-07-22; pre, kman, Shellnut replying same day; earlier mentions 03-22 and 05-18
- **Idea:** At team preview, list each opposing mon's nature/EV/item/ability candidates by likelihood. Cap at 20 nature/EV combos or 95% cumulative usage, and bucket EVs that differ by less than 24 with the same nature. After every hit dealt or taken, recompute damage for each candidate and drop those whose min–max roll range excludes the observed number (ignore the lower bound when the hit KOs). Search uses the most likely survivor. pre's refinements: track ranges and item classes (observable vs unobservable) instead of full enumeration. Store (damage, state) pairs and recompute at the end of each protocol chunk, not per line. Also consider ranges that ignore the 510 EV cap, which is more conservative. Most important, **fuzz the set predictor in CI**: generate random true sets and assert the true set is never eliminated. kman: test against ground truth and aim for 99% range accuracy.
- **Evidence:** Better spread guessing alone won 55% in self-play. It is very fragile to small bugs. pmariglia's list:
  - Analytic vs turns where the mon couldn't move
  - Pursuit doubling on switch
  - Struggle vs choice-lock inference
  - the Roost volatile
  - Custap / Quick Claw / Quick Draw breaking speed bounds
  - paralysis 0.25x vs 0.5x depending on gen
  - Encore after Roar making a slower mon look faster

  Speed checks are skipped when anyone switched, a mon didn't move, priorities differ, or Prankster is possible. kman added more doubles exceptions: Quash, Gale Wings, Triage, Quick Claw, Mycelium Might, Custap, Dancer, After You, Grassy Glide.
- **Fit for ppokemon-rl:** extends the Bayesian spread/item belief tracker; impact H, effort L-M. The CI fuzz test (random true sets in ppokemon, assert the posterior never zeroes the truth) is cheap and catches exactly the bug class listed. The exception list is a ready-made checklist for doubles.
- **Links:** pmariglia/showdown battle_modifier.py speed checks (referenced)

### 3. Doubles speed inference via linear programming and event-order cues
- **Who / when:** kman 2024-06-12, 07-03, 07-22; pmariglia and Shellnut 07-22
- **Idea:** Treat each observed ordering as a linear inequality between (boosted, modified) speed stats, and solve an LP to bound each opposing mon's speed and hence its EVs/nature/Scarf. In doubles there are many free cues beyond move order:
  - the order abilities trigger at battle start (weather setters)
  - onPreStart abilities (Neutralizing Gas, As One, Tera Shift, Unnerve) firing before onStart ones
  - end-of-turn residual order (PS's onResidualOrder / SubOrder). Residuals resolve in blocks, e.g. all sand damage before all Leftovers, so order within a block reveals speed
  - the faster mon switching first
  - the order of Quick Claw activations
- **Evidence:** EliteFurretAI's speed_inference.py was getting ~80% correct ranges, still a work in progress.
- **Fit for ppokemon-rl:** extends the speed-order belief tracker; impact H, effort M. These are doubles-specific constraints the tracker may not use yet, especially residual-order and switch-order inequalities. The engine's event history should expose them.
- **Links:** caymansimpson/EliteFurretAI speed_inference.py (kman 07-22)

### 4. Data quality for set/team prediction is worth ~+100 Elo. Use joint full-set priors.
- **Who / when:** pmariglia 03-22, 03-25, 04-14, 05-18; Maxouille 02-28; pre 03-25, 04-14
- **Idea:** The prior over opponent sets matters as much as search. Concretely:
  - Store randbats sets as joint (item + ability + 4 moves) frequencies instead of independent marginals. That avoids impossible combos like Swords Dance on a Choice Band set. pre suggested a separate full-set endpoint because of size.
  - Infer Hidden Power type from effectiveness messages.
  - Maxouille predicted a team from the n revealed mons using a replay DB, ~20k scraped Smogon teams and reverse calcs, then filled incomplete sets with the best-matching known set.
  - pre: report "revealed X" rather than "has X".
- **Evidence:** gen8ou with good usage stats reached ~1550 Elo / 65% GXE vs ~1450 / 60% without (pmariglia). Maxouille found team-dataset tuning was his single biggest factor. pre estimated a smart client alone is worth ~+100 Elo. pmariglia said gen5OU support needs a team DB first.
- **Fit for ppokemon-rl:** extends CTS priors and belief heads; impact H, effort M. CTS priors should be joint over full sets, from tournament pastes, so determinized worlds are never illegal or incoherent.
- **Links:** pmariglia/showdown team_datasets.json, random_battle_sets.json

### 5. Elite-weighted usage stats for priors
- **Who / when:** obi 2024-05-20/21; who replying
- **Idea:** Count only winning teams. Weight each by the loser's rating expressed as r/(1−r), where r is the loser's Glicko win probability against a random player. Keep only battles where that probability is at least 75%, which is roughly the top 25%. This produces sharper "what good players bring" stats, including teammate co-occurrence. who suggested weighting tournament games higher or using an Elo cutoff.
- **Evidence:** In Gen1 OU, Tauros came out at 94.5% and Chansey at 81.4% under this weighting. No playing-strength A/B was reported.
- **Fit for ppokemon-rl:** extends CTS / team-preview priors; impact M, effort L. A cheap reweighting for any usage-based prior, e.g. Reg M-C priors from rated ladder logs.
- **Links:** davidstone/pokemon-usage-stats; Smogon "A new kind of usage stats" thread (obi 05-20)

### 6. Brier score on human logs as a benchmark for opponent-action prediction
- **Who / when:** obi 2024-05-14/15, 05-21
- **Idea:** Score a model's predicted distribution over the human's next action with a Brier score on a large held-out set of real logs. This gives a dense, cheap metric for opponent models, separate from win rate. Technical Machine predicts the team from usage stats, assigns probabilities to foe actions and runs expectiminimax over them.
- **Evidence:** On 17,195 Gen1 OU logs:
  - random with switches (16.4% switch): 0.7956
  - uniform: 0.8332
  - depth-1 expectiminimax: 0.7644
  - depth (1,1): 0.9. It plays better but is less humanlike.
  - depth 2: 0.776

  Some bad plays came from assuming a switch to Tauros. TM played well against its creator but badly at the bottom of the ladder.
- **Fit for ppokemon-rl:** extends the opponent same-round action aux head; impact M, effort L. Report Brier/log-loss of that head on human doubles replays to check it models humans, not only self-play agents.
- **Links:** none

### 7. Wang MIT thesis: AlphaZero-style PPO self-play + MCTS reaching 8th in gen4 randbats
- **Who / when:** pre, basket, kman, pmariglia 2024-03-25/26; repo made private ~04-05
- **Idea:**
  - Training: PPO self-play on both perspectives, 150M steps (~3M battles, avg 25 steps), in 4 days on one A6000 48 GB plus 80 CPU workers (≤1 GB each). 39 games ran across 78 async workers with separate rollout buffers; an update ran when half full, for 7 epochs.
  - Search: MCTS with 1,000–2,000 rollouts per 10 s, assuming the opponent plays the NN policy.
  - Hidden info: determinization by rejection-sampling team-generator seeds consistent with what has been revealed.
  - Model: HP/PP bucketed; one shared embedding per entity type feeding a small MLP tower.
  - Tuning: hyperparameters were tuned on a smaller version of the game. PPO loss rising during training was normal.
- **Evidence:** The bot (ihtfp_abra) reached #8 overall on the gen4 randbats ladder. NN alone vs NN+MCTS was 0.191, but that is inflated because MCTS best-responds to the exact policy it plays. Humans said it keeps its win condition but becomes predictable when behind. basket: you should sample a mixed strategy from MCTS, because best-responding to a Nash model can return any strategy (RPS example). pre: offline stats + Bayes beat rejection sampling, and many determinizations average out inside MCTS.
- **Fit for ppokemon-rl:** mostly already has (PPO + search + distillation); impact M, effort L. Two takeaways: tune hyperparameters on a reduced format (e.g. 2v2 from a fixed small pool), and measure search gain against held-out opponents, never against the policy the search assumes.
- **Links:** Wang MIT thesis on dspace (pre 03-25); quadraticmuffin/pkmn (later privatized)

### 8. Chance pruning by reach probability and damage-roll bucketing
- **Who / when:** basket 2024-04-29, 06-27, 07-14, 07-15; pmariglia 07-15; kman 07-15
- **Idea:** When the chance-only reach probability of a node is negligible, return a value estimate instead of recursing. Clamp damage rolls to a few representatives (basket used 3 of 39). Increase chance "tries" iteratively, and tune tries so alpha ≈ beta, which bounds exploitability. Swapping AB subtrees for value calls doesn't help alone; leaf depth must shrink conditionally on probability.
- **Evidence:** basket called it a "big success": depth 4 usually fits for full 6v6 (<32 GB) and depth 3 becomes trivial. pmariglia prunes chance nodes under 20% each half-turn and uses average damage, with no significant loss over 10k self-play games. kman noted the exploitability cost of bucketing hasn't been measured.
- **Fit for ppokemon-rl:** extends determinized search (world sampling and selective depth-2 endgames); impact M, effort M. Prune low-probability worlds or outcomes in depth-2 endgames to afford more joint actions.
- **Links:** none

### 9. Better leaf evaluation cuts AB nodes sharply. Zero-knowledge eval is bad.
- **Who / when:** basket 2024-04-13, 06-26; pmariglia logistic eval copied
- **Idea:** Prune with a strong static or learned eval, not Monte-Carlo rollouts at leaves. Tighter leaf values yield more cutoffs.
- **Evidence:** Compared with MC rollouts, a search-based eval used ~½ the nodes at depth 2, ⅓ fewer at depth 3 and ⅕ at depth 4. 3v3 depth 3 took 39 s with MC eval vs ~12 s with a fast static eval. One MC rollout costs <1 ms. After copying pmariglia's logistic eval, inference cost became negligible. Zero-knowledge value estimation was poor.
- **Fit for ppokemon-rl:** already has value-net leaves; impact L, effort L. Confirms the design, so calibrate the value net (already done via MC rollouts).
- **Links:** none

### 10. Search-generated self-play data with a deeper-search validation set
- **Who / when:** basket 2024-03-09 to 03-24, 04-01; pre advice 03-10, 03-22
- **Idea:** Generate millions of games with a cheap search policy and train on them. basket's setup: RBY, depth-1 AB with MC-averaged leaves (8 tries), and one shared search for both players. Build a separate validation set from depth-3/4 AB on positions with few mons left. pre's storage advice:
  - store only the initial state + inputs and replay to reconstruct
  - compress with zstd in N chunks for multicore and a better ratio
  - run one process per core
  - sanity-check games, which was skipped
- **Evidence:** 2M games, ~76 KB per log, ~100 GB raw, 7 GB tarball. basket forgot to store legal-action masks, so the parse script regenerates them.
- **Fit for ppokemon-rl:** already has search distillation; impact M, effort L. A deep-search endgame validation set (depth-2+ on ≤2v2) is a cheap check of value-net accuracy where it matters most.
- **Links:** baskuit/oak parse-self-play.cc

### 11. Endgame and win-condition handling
- **Who / when:** Maxouille, pmariglia, pre 2024-02-28
- **Idea:** Bots throw endgames. With fewer options, 4–5 ply is feasible. Maxouille: check whether a mon can sweep within n turns and override search when it can. pmariglia: identify win conditions at team preview and add an eval bonus for keeping them alive. pre: precompute 1v1 solutions and store only the strategy inflection points (the RBY Tauros-vs-Tauros solve).
- **Evidence:** anecdotal; the Tauros mirror has been solved.
- **Fit for ppokemon-rl:** extends selective depth-2 endgames; impact M, effort M. Detect "sweep in n" lines in 2v2/1v2 doubles endgames and search them deeper.
- **Links:** Smogon RBY Tauros-vs-Tauros solve thread

### 12. Team-preview search against a meta distribution; teambuilding as a single-agent phase
- **Who / when:** kman, basket 2024-03-29
- **Idea:** Once the battle value function is good, enumerate the joint team-preview actions (36 in singles, 8,100 in VGC bring-4 with leads), evaluate each against common meta teams, and weight by meta frequency. basket: treat teambuilding as a single-player phase solved by UCT with a value oracle (the value net on candidate teams), run RL on battles, and iterate, since the net depends on the team distribution. For CFR, restrict to a pool of complete teams.
- **Evidence:** speculative
- **Fit for ppokemon-rl:** extends the pairwise team-preview head; impact M, effort M. Score the bring/lead matrix with the value net against a meta-weighted opponent sample, then use it as a search target or prior.
- **Links:** none

### 13. VGC baselines must coordinate two slots, or they are meaningless
- **Who / when:** kman, pre, Sir Skaro 2024-03-09
- **Idea:** Naive doubles baselines are degenerate. Random-move bots hit their own ally on ~1/3 of damaging moves, and MaxDamage wastes hits on targets already being KO'd. Define stable, blessed baselines. A VGC "final boss" heuristic should double into one target or use a support partner. Note that "max damage" has 4–5 different definitions.
- **Evidence:** Tse's bot: 96.6% vs Random, 78.2% vs MaxDamage, ~1350 VGC Elo. In singles, RandomMove beats full Random 85%. SmarterRandomPlayer exists in reuniclusVGC.
- **Fit for ppokemon-rl:** extends benchmarks; impact M, effort L. Add a doubles-aware heuristic baseline (focus fire, no overkill, never hit the ally) so ladder numbers mean something.
- **Links:** caymansimpson/reuniclusVGC smarter_random_player.py

### 14. Randbats replay JSON includes seed + input log, so full teams can be reconstructed
- **Who / when:** pre, jet 2024-03-08; basket 03-22; michaelderbeste, who, will, lighthouse64 various
- **Idea:** Public random-battle replays expose the seed and input log. Re-simulating recovers both full teams, giving perfect-info supervised data, including random doubles. Other notes:
  - Public non-random replays have little value for imperfect-info training (basket).
  - Human logs are good for teambuilding and prediction, not for learning play (who).
  - Expert data is thin: ~200 replays at 2000+ Elo (michaelderbeste).
  - ~30% of old logs are rated, and rating errors reached ~99% around Dec 2022 (lighthouse64).
  - VGC Worlds players prep off-Showdown (will).
  - gen9vgc2024 stats were missing until a regex fix (07-02).
- **Evidence:** example replay given; no training results
- **Fit for ppokemon-rl:** new data source; impact M, effort M. Random-doubles replays with known teams could pretrain the belief and opp-action heads on human play, though the format differs from Reg M-C.
- **Links:** replay.pokemonshowdown.com/gen9randomdoublesbattle-2076508864.json (jet 03-08)

### 15. Exp3 vs UCB vs MatrixUCB in simultaneous-move MCTS
- **Who / when:** basket 2024-03-30 to 04-05; kman 03-27
- **Idea:** For per-node bandits in simultaneous-move MCTS, Exp3 is more robust than MatrixUCB. UCB is ~3x faster per iteration. Node count dominates, so a cheap bandit with more iterations often wins. Consider switching bandits mid-search. kman: Lanctot et al. show regret-matching MCTS converging faster than UCT/Exp3.
- **Evidence:** Exp3 beat MatrixUCB at 500 ms and 15 s. UCB vs Exp3 showed no difference with an MC model in 6v6 (UCB 0.65 at 500 ms). ~12k nodes per 500 ms. Exp3 reached <0.10 exploitability on random trees after a bug fix, but needs thousands of iterations even at depth 1. MatrixUCB had a bug fixed 03-30.
- **Fit for ppokemon-rl:** already uses RM+; impact L, effort L. Supports keeping regret matching over UCB-type bandits if search becomes sampled.
- **Links:** MatrixUCB arXiv 2006.05145; Lanctot aij-2psimmove

### 16. Exact Nash solving cost and incremental matrix growth
- **Who / when:** basket 2024-03 to 04
- **Idea:** Quantize payoffs (e.g. x/100) to make exact solvers fast. The exploitability of the quantized solution is bounded by the maximum entry change. Grow the matrix from 1x1 as actions prove relevant, which is essentially double oracle. Use int128 arithmetic, since int64 overflows on 9x9 and GMP is ~2x slower. AB tolerates sporadic solver failures at depth ≥2.
- **Evidence:**
  - lrsnash: ~10 ms per 9x9; 1M 9x9 ≈ 1 h, 10k ≈ 30 s. gambit float enummixed takes ~1 s per 9x9.
  - A data-oriented refactor was ≥2x faster.
  - Iterative deepening used 0.77 of the nodes at depth 4 with 4 actions, and 0.62 of nodes / 0.55 of time at depth 5 on random trees.
  - Node counts: 213 at depth 1, 35,963 at depth 2, 6,048,897 at depth 3.
  - 3v3 depth 3 with 2^7 tries took 5 s–2 min at 500 MB; depth 4 took 30 s.
- **Fit for ppokemon-rl:** already has RM+ and double oracle; impact L, effort L. Confirms that approximate RM+ with incremental growth is the right trade-off. Exact solvers are too slow at K×K in doubles.
- **Links:** baskuit/pinyon; lrslib

### 17. pmariglia's Rust engine and fast self-play A/B testing
- **Who / when:** pmariglia 2024-04-14, 05-14, 06-08
- **Idea:** A fast engine lets every change be tested with thousands of 100 ms/move self-play games per hour. Rarely used mechanics that slow the hot path (Counter / Mirror Coat / Focus Punch, 12% slower) went behind a compile-time feature as a separate binary. Each decision point is treated as a turn.
- **Evidence:** Full 9x9 expectiminimax + AB + ID: d1 0.29 ms, d2 2.7 ms, d3 78 ms, d4 4.8 s. Nodes: 2,382 / 139,063 / 9,005,840 (~2M nodes/s). AB cut depth-3 nodes from 417,071 to 34,283. Gen4 randbats went from 67% GXE (05-14) to 75% GXE, ~1600 Elo, top 100 (06-08). This lineage is the Foul Play benchmark.
- **Fit for ppokemon-rl:** methodology already present (league Elo); impact L, effort L. Useful context for interpreting Foul Play benchmark results.
- **Links:** pmariglia/showdown (ENGINE.md, evaluate.py)

### 18. Feed past payoff matrices or search outputs to the network
- **Who / when:** pre 2024-03-03 (citing the Athena paper §4.1.2)
- **Idea:** Give the net the previous turns' payoff matrices or search policies as input. It can then approximate Nash fuzzily while doing implicit opponent modeling and hidden-info inference. Athena itself used "median luck" deep in the tree and 800 GB RAM / 200 cores. Another bot (FSAI) treats ≥90% events as certain.
- **Evidence:** speculative
- **Fit for ppokemon-rl:** new obs feature; impact M, effort M. The event history could include last turn's search policy or root values.
- **Links:** Athena paper (referenced, no URL)

### 19. Chance-tree enumeration with incremental (NNUE-like) eval
- **Who / when:** basket 2024-07-27/29
- **Idea:**
  1. Treat the engine's control flow as a tree of atomic chance outcomes, explored with make/unmake.
  2. Maintain additive eval features incrementally, like NNUE.
  3. Emit (outcome, probability, value) triples, sort them, and recurse AB only on most of the probability mass.
  4. Give the tail a crude estimate.
- **Evidence:** Chance "forcing" (brute-forcing RNG seeds) took ~half the time at the deepest iteration, while Nash solving took much less. Mostly a design idea.
- **Fit for ppokemon-rl:** new; impact M, effort H; speculative. Would need engine support for enumerating outcomes per joint action, and the engine isn't editable from this repo.
- **Links:** none

### 20. Transposition caching and Zobrist hashing
- **Who / when:** pmariglia, pre, basket 2024-07-15/16
- **Idea:** pmariglia estimated Zobrist needs ≥100k–1M random keys for Pokémon. pre:
  - Roll species/moves/item/stats into one "piece" and only distinguish active vs benched.
  - On a hit, verify the true state or store a second universal hash (CityHash/CLHASH).
  - Quantize states.

  pmariglia caches (state, m1, m2) → instructions, ignoring reserves when neither side switches. basket: keep separate tables for matrix and chance nodes; RBY Zobrist is "trivial".
- **Evidence:** PP tracking kills the hit rate. Exact transpositions are rare with EBC.
- **Fit for ppokemon-rl:** extends search; impact L-M, effort M. Cache value-net evals across determinized worlds that share the active state.
- **Links:** none

### 21. Per-game localization: adapt the net to the specific opponent team
- **Who / when:** pre 2024-07-15; kman reply
- **Idea:** Fine-tune or adapt the net online for the opponent's team during a battle or a best-of-3. kman: one-shot learning on top of a base model.
- **Evidence:** speculative
- **Fit for ppokemon-rl:** new; impact L-M, effort H. Possible fit for OTS best-of-3, where the full opposing team is known before game 1.
- **Links:** none

### 22. Don't feed bit-packed engine bytes to the network
- **Who / when:** pre 2024-03-10/11; basket reply
- **Idea:** Encode one float per logical field (pre's gist is ~360 floats for RBY). Packed volatiles and boosts are hostile to learning. basket: Dolly showed that fretting over encoding gives small returns.
- **Evidence:** opinion plus Dolly's experience
- **Fit for ppokemon-rl:** already structured obs; impact L, effort L.
- **Links:** scheibo gist f299051612bf9350cf36b522cc9e0cf6

### 23. Imperfect-info algorithm landscape and RNaD-style alternatives
- **Who / when:** kman, basket 2024-03-27 to 03-29, 04-01; Aaron/Mingu 03-27
- **Idea:** The surveyed options were MCCFR variants (including average-sampling and VR-MCCFR), DREAM, Deep CFR, ESCHER, Student of Games / ReBeL and RNaD (DeepNash). basket: CFR is pointless without a good meta team distribution, and RNaD (policy gradient) on replay data could move toward a mixed Nash. The DeepNash authors told kman that on-policy sampling worked in practice despite theory. kman: start with toy formats, then prune unlikely world states with a ranker trained on Showdown data, as aed3 did.
- **Evidence:** literature only
- **Fit for ppokemon-rl:** PiKL/RM+ already present; impact L-M, effort M. RNaD-style reward regularization toward a reference policy is a possible alternative to plain PPO in the league.
- **Links:** MCCFR NeurIPS 2009; average-sampling MCCFR 2012; VR-MCCFR AAAI19; arXiv 2304.13138; ESCHER.jl

### 24. Evaluation methodology: average Elo over peak, team swaps and pool size
- **Who / when:** pmariglia 03-08; pre 03-09; leaderboard planning throughout
- **Idea:** Peak Elo is a terrible metric: scrape the bot's Elo over time and use the average, or GXE, which stabilizes. Win rate against the ladder is meaningless. Controlled competitions swap teams between sides to cancel matchup variance, and Zoroark was banned for clients. pre: tiny team pools inflate RL results because the net memorizes the opponent's team, which is effectively perfect information.
- **Evidence:** About 40–50 straight wins reach the top, and near the top a win is worth only +10–15. 40 wins in SV ≈ 1800 ≈ top 200.
- **Fit for ppokemon-rl:** already has Bradley-Terry Elo; impact M, effort L. Add mirrored team-swap pairs to round-robins and check that held-out team pools don't drop sharply.
- **Links:** pkmn.ai/concepts/baselines

### 25. Failed or overfit VGC RL attempts as cautionary data points
- **Who / when:** kman 2024-03-08/09; Peru paper 06-03
- **Idea:** reuniclusVGC trained a DQN on one team for 3 days. It learned max-damage play, bad-position switches and instant Dynamax, and did not generalize; kman called it a failure. The action space was 418 vs 432. A Peru VGC2022 paper used DDQN/NEAT against 8 Worlds teams and reached 1028 Elo.
- **Evidence:** 98% vs random, 90% vs max-damage, but poor ladder play.
- **Fit for ppokemon-rl:** already avoids this through league training and a team pool; impact L, effort L. Confirms beating random/max baselines says little.
- **Links:** caymansimpson/reuniclusVGC; Springer 10.1007/978-3-031-60692-2_19

### 26. Last-used-move tracking for Encore / Fake Out
- **Who / when:** pmariglia 2024-05-18/21; Marty 05-21
- **Idea:** The state must track each mon's last used action. Without it the bot walked into obvious Encores, for example setting up with Swords Dance. Gen4 has a U-turn/Encore quirk.
- **Evidence:** observed ladder blunders
- **Fit for ppokemon-rl:** check that obs/history exposes last move per mon and first-turn-out status (Fake Out); impact L, effort L.
- **Links:** PS PR 4519 (gen4 last-move fix)

### 27. Item/ability embeddings and architecture evidence
- **Who / when:** kman 05-31, 03-12; who, mathy, pre 05-31/06-01; basket
- **Idea:** Options for entity embeddings: learned in-layer (who), self-supervised (mathy), or pretrained like spktrm/pokemb (pre). Nobody had FC vs transformer ablations (basket). The MOBA (Ye 2020) lessons kman cited: pure RL with huge compute, multiple value heads, simple-to-complex distillation, and APM didn't matter.
- **Evidence:** no Pokémon ablations reported
- **Fit for ppokemon-rl:** pretrained entity embeddings could help CTS generalization to rare species/items; impact L-M, effort M.
- **Links:** spktrm/pokemb

### 28. Draft/OTS-style formats favor search
- **Who / when:** basket 2024-05-23; pre
- **Idea:** Public team info reduces variance and suits search. pre suggested a perfect-info leaderboard track in which the opponent's team is sent. shallow-red assumed both team sheets.
- **Evidence:** opinion
- **Fit for ppokemon-rl:** OTS already supported; impact L, effort L.
- **Links:** samhippie/shallow-red

### 29. Spread equivalence classes shrink the determinization space
- **Who / when:** pre 2024-03-19; who
- **Idea:** EVs matter only in steps of 4 (0–63 effective), and many spreads give identical stats. Pruning sets under 1% usage makes the space sparse. Determinize over stat-equivalence classes, not raw spreads.
- **Evidence:** combinatorics only (who's (n choose 6)(m choose 4)^6 estimate)
- **Fit for ppokemon-rl:** extends world sampling; impact L, effort L. Deduplicate worlds whose final stat lines match.
- **Links:** none

### 30. Debug UI that renders search policies inline in replays
- **Who / when:** basket, pre 2024-03-07, 07-26; pmariglia
- **Idea:** Overlay the bot's search policy, values and beliefs on each turn of a replay viewer, to help rationalize bad plays.
- **Evidence:** tooling
- **Fit for ppokemon-rl:** new tooling; impact L, effort M.
- **Links:** none

## Negative results and pitfalls

- **Random rollouts as leaf eval** were worse than a tuned eval (pmariglia 07-04; basket 04-13, where zero-knowledge value estimates were poor). Rollout policy order was RandomPlayer < RandomAttack < MaxDamage (03-04). A no-switch `choices` hack gave +10% playouts but was later superseded by eval.
- **Decoupled UCT** has no Nash convergence guarantee, and basket's own MCTS played worse than his AB (07-04). pmariglia's results contradict this.
- **MCTS that assumes the opponent's exact policy** inflates self-measured gains, as in the Wang thesis's 0.191 NN vs NN+MCTS (03-25/26).
- **Reverse damage calcs** are extremely fragile to mechanics edge cases; see the list in Idea 2 (pmariglia 07-22).
- **reuniclusVGC DQN** overfit one team and played max-damage with instant Dynamax (Idea 25).
- **PokéLLMon** (arXiv 2402.01118) was evaluated on win/loss only, estimated at ~1200 Elo, and relied on prompt hacks (Sir Skaro and others 03-08).
- **Battle Master / CLARION** won ~30% vs the poke-env heuristic, made unnecessary switches and was called a dead end (05-03).
- **Technical Machine** played well against its creator but badly at the bottom of the ladder (obi 05-21). The depth (1,1) model was stronger but less humanlike.
- **Raw byte encoding** of engine state is hostile to learning (pre 03-10).
- **Bugs masquerading as results:** MatrixUCB, Exp3 on random trees, and iterative-deepening AB that first looked "worse" until fixed (basket, March–April).
- **Tiny team pools** let RL memorize the opponent team, inflating results (pre 03-09).
- **Peak Elo** as a reported metric is misleading (pmariglia 03-08).
- **Zoroark** breaks client-side tracking, so it was banned for bot competitions.
- **pre's overall view (02-28):** search and heuristics have so far beaten learning, and the best nets were supervised.

## Debates and disagreements

- **Search vs learning:** pre said search/heuristics dominate so far. kman pointed to MOBA-style pure RL at scale.
- **Is sound Nash search needed?** pre was originally skeptical, and the Wang thesis showed an unsound approach can do well. basket and kman want sound or exploitability-bounded methods. The DeepNash authors told kman unsound on-policy sampling works in practice.
- **Rejection sampling vs offline stats + Bayes for determinization:** basket vs pre.
- **MCTS vs alpha-beta:** pmariglia's data favored MCTS; basket's experience favored AB.
- **Randbats as a research target:** pre called it a moving target and said gen1/gen2 are easier to make progress on.
- **Team/replay privacy:** Sir Skaro wanted it, while pre, who and will had other views. jet and mia were fine with scraping.
- **Engine fork options** such as -Drolls and -Dfix255: pre accepted fix255 as a hidden option on 07-25.
- **Data grants:** discontinued in favor of pre's proof-of-work policy.
- **Transformers vs MLPs** for Pokémon: unproven, with no ablations.
- **Zobrist feasibility** for Pokémon states.

## Resources mentioned

- pkmn/ai DESIGN.md: pre, 02-28
- pmariglia/showdown (team_datasets.json, random_battle_sets.json, ENGINE.md, evaluate.py, battle_modifier.py): pmariglia, throughout
- pkmn.ai/projects and pkmn.ai/concepts/baselines: pre, March
- Smogon RBY Tauros-vs-Tauros solve thread: pre, 02-28
- pkmn/engine + DESIGN.md, PyKMN: pre, throughout
- Handles-vs-pointers article and "Practical DOD" talk: pre, 03-04
- SirSkaro/poke-engine: Sir Skaro, March
- baskuit/pinyon, baskuit/oak (parse-self-play.cc), lrslib C++ wrapper: basket, March–April
- IJCAI 2013 simultaneous-move alpha-beta (SMAB) paper: basket, 03-09
- PokéLLMon, arXiv 2402.01118: Sir Skaro, 03-08
- kman's VGC rundown (Google doc): kman, 03-08
- caymansimpson/reuniclusVGC (+ smarter_random_player.py): kman, 03-08/09
- poke-env discussion 268: March
- samhippie/shallow-red, rust_mc_cfr: various
- Wang MIT thesis (dspace): pre, 03-25. Repo quadraticmuffin/pkmn, later privatized.
- Lanctot aij-2psimmove; MCCFR NeurIPS 2009; average-sampling MCCFR 2012; VR-MCCFR AAAI19: kman, 03-27
- MatrixUCB, arXiv 2006.05145: basket, March
- Sokota tweet and arXiv 2304.13138: Aaron/Mingu, 03-27
- ESCHER.jl: basket, 03-29
- arXiv 2310.16236 (exact Nash): mathy, 05-14
- spktrm/pokemb (Pokémon embeddings): pre, 06-01
- caymansimpson/EliteFurretAI speed_inference.py: kman, 07-22
- davidstone/pokemon-usage-stats and the Smogon "A new kind of usage stats" thread: obi, 05-20
- learning-at-home/hivemind (distributed training): Scotteh, 03-13
- pkmn.cc/data-grant-proposal: pre
- Springer 10.1007/978-3-031-60692-2_19 (Peru VGC RL paper): 06-03
- SirSkaro/battle-master wiki (CLARION): 05-03
- scheibo encoding gist f299051612bf9350cf36b522cc9e0cf6: pre, 03-10
- PS event-order gist c9ef943ef6e01e350940c8429c378e3b and simulator-doc.txt: pre, 07-13
- Smogon SwSh battle mechanics research thread: kman
- PS PR 4519 (gen4 last-move fix): Marty, 05-21
- Smogon dex API by-ps-name (sample teams): jet, 08-02
- pucko pokestats site: mid-period
- replay.pokemonshowdown.com/gen9randomdoublesbattle-2076508864.json (seed + input log example): jet, 03-08
- Multi-hit damage calc post: jet, 06-06
- SnowballSH/Avalanche (chess engine, as reference): basket, 07-17
- pmariglia's gen4 randbats replay vs rank 10: pmariglia, 05-20
