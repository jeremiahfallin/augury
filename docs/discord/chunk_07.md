# Chunk 7: 2024-01-15 to 2024-02-27
Two threads dominated. pre built pkmn.ai: write-ups of about 40 past bot projects, a glossary with exact baseline definitions (RandomPlayer variants, MaxDamagePlayer), rating-system simulations, and the design of the pkmn.ai leaderboard. Ryan Keathley (shown as "Deleted User"; author of pinyon) benchmarked search on the Gen 1 pkmn engine: simultaneous-move alpha-beta with forced chance nodes against Exp3 MCTS, leaf evaluators, iterative deepening, exploitability and the cost of chance branching. Smaller threads: obi's (Technical Machine) action-prediction Brier scores and minimal eval, who's random-agent switch-rate tests, pmariglia's report on which of his agents is strongest, and critiques of LLM and RL papers. All discussion is singles (mostly Gen 1 and randbats). **MildThings and nessiedev do not appear in this chunk.**

## Ideas

### 1. Metagame team datasets as opponent-set priors (about +100 Elo)
- **Who / when:** pmariglia 2024-02-27. Related: Maxouille 02-09; obi and pre 02-06; obi 02-01; pre 02-12 (Bill's PC).
- **Idea:**
  - pmariglia's strongest agent ("team-datasets") is his deterministic expectiminimax ("safest") plus a JSON of expected sets for the metagame.
  - The JSON is built from teams scraped from Smogon threads. A Raspberry Pi scraped once a day and the file was regenerated.
  - Better guesses of unrevealed sets were his biggest strength lever.
  - Maxouille: weight set predictions by the whole revealed team, not per-species marginals or move-pair graphs. Similar six-Pokémon teams tend to run similar sets, and pokepast.es and other sharing sites make such data abundant.
  - obi's Technical Machine already predicts teams this way: "predict the next token of the team" from usage stats, using P(species | species) and P(move | species).
  - Bill's PC and pre both settled on sampling at least 100k generated teams for stable random-battle stats.
- **Evidence:**
  - gen8ou, averaged over about 200 games: about 1550 Elo and 65% GXE with good usage data, versus about 1450 Elo and 60% GXE without.
  - He deliberately reported averages, not peaks, because luck inflates peaks.
- **Fit for ppokemon-rl:** Extends the Bayesian spread/item belief tracker and the CTS priors; impact H; effort L–M. Closed Team Sheet play depends on exactly this prior, and the Regional Championship pool can supply a joint team-conditioned prior. It transfers directly to doubles, where VGC sets are even more standardized.
- **Links:** https://github.com/pmariglia/showdown/blob/master/data/team_datasets.json, https://github.com/vasumv/pokemon_ai/blob/0adbf47d/data/graph_poke3.json, https://pkmn.ai/projects/#vasumv/pokemon_ai

### 2. Exactly defined baselines with target win rates
- **Who / when:** pre 02-25 and 02-27; who 02-06.
- **Idea:** pre's glossary distinguishes two RandomPlayer variants.
  - RP(N%) switches N% of the time when it can; otherwise it picks a uniform random move.
  - RP(~N%) adds switches to the candidate set only N% of the time. RP(~100%) is uniform over all legal actions; RP(0%) is random-move-only.
  - MaxDamagePlayer must be a true maximum-damage agent, not max base power, and not base power times STAB and type effectiveness.

  His proposed bars:
  - At least 99.5% versus pure random, RP(~100%).
  - The 90s, ideally mid to high 90s, versus RP(0%).
  - About 75–85% versus a true MaxDamagePlayer, for a strong bot.
  - Always test against the previous version of the same bot.
  - Control for team matchup, because results mix piloting skill, matchup and hax.
- **Evidence:**
  - who, Gen 1 with real RBY teams, 49k games per pairing:
    - 100%-move beat 50%-move 96.2% to 3.0%.
    - 100%-move beat 75%-move 78.4% to 18.8%.
    - 100%-move beat 90%-move 60.8% to 35.1%.
  - pre, Challenge Cup, 1M battles in Zig: random-move-only beat uniform random about 85% to 15% (147,597 to 848,599 wins, 3,804 ties). Results were stable from 10k to 1M games.
  - Win rate falls off between linear and log as switch consideration rises.
  - The same 1M battles would take about 10 hours on Showdown.
  - Published baselines are often weak or wrong:
    - metagrok's "MaxDamage" is not a true max-damage agent.
    - In one 2024 paper, the "MaxDamagePlayer" was really max base power, and the agent still lost to it 90% of the time.
    - Tse reports 96.6% and 78.6% against unspecified RP and MDP baselines.
    - leolellisr/poke_RL's 99.5% versus random is in a deterministic Pokémon variant.
- **Fit for ppokemon-rl:** Extends the benchmark suite; impact M; effort L. Pin down whether the built-in random bot is RP(~100%) or RP(0%), add RP(0%), and make sure "max-base-power" is not reported as max damage. In doubles, define the random variants over joint (move, target) actions per slot.
- **Links:** https://pkmn.ai/glossary/#RandomPlayer, https://github.com/pkmn/ai/blob/main/src/example/random-player.ts#L37, https://gist.github.com/scheibo/17f9ef51d1aae2ce419bb9ba10c274c5, https://github.com/yuzeh/metagrok/blob/master/metagrok/pkmn/engine/baselines.py

### 3. Team-swapped paired matches; leaderboard pool of latest plus best versions
- **Who / when:** pre 02-01, 02-12, 02-26, 02-27; Ryan Keathley 02-12; jet 01-22.
- **Idea:**
  - Each pkmn.ai leaderboard match is 2 battles on teams sampled from the top N human teams, with the teams swapped between battles.
  - Keep both the latest and the best historical version of each agent in the pool. The best version guards against regressions, and old agents anchor the ratings against drift.
  - Schedule round-robins by fewest games played first, then highest rating.
  - Agents are reproducible Docker images that record the build commit and config. The image limit will be about 500 MB uncompressed; pmariglia's bot shrinks to 141–158 MB without pandas, scipy and gambit.
- **Evidence:**
  - pre tested swapping with random agents:
    - Showdown teams: swapped 9,829 vs 9,735 wins, raw 4,882 vs 4,900.
    - Challenge Cup: swapped 99,647 vs 99,947 (406 ties), raw 49,898 vs 49,903 (199 ties).
  - Matchup variance was negligible for agents that ignore their team. pre expects a larger effect for structured teams or team-aware agents.
- **Fit for ppokemon-rl:** Extends the Bradley-Terry round-robins and the league; impact M; effort L. VGC matchups across a Regional Championship pool are far less balanced than random-agent tests, so mirrored pairs are cheap variance reduction. Keeping the best historical snapshot as an anchor fits PFSP.
- **Links:** https://pkmn.ai/leaderboard

### 4. Chance-node budgeting: probability-mass stopping, likely-first ordering, more tries with depth, coarse damage rolls
- **Who / when:** Ryan Keathley and pre 02-02, 02-12, 02-27; Ryan Keathley 01-31.
- **Idea:**
  - Sample chance outcomes at each joint-action node with three settings: `min_tries`, `max_tries` and `max_unexplored`. Stop once the unexplored probability mass falls below the threshold.
  - Generate the most probable outcomes first ("move ordering for the chance player"). pre: loose ordering is cheap, but a strict order would slow the transition function. Sampling may be the fastest way to find the main chance branches.
  - Raise the number of chance tries as iterative deepening goes deeper, so compute isn't spent on accurate RNG estimates before the principal variations are known. Depth-exponential decay of chance forcing is untested.
  - Clamp damage rolls to about 3 values during search. Both agreed crude clamping is fine for AI, while exact rolls matter for damage-calc tools.
- **Evidence:**
  - Accidentally disabling root clamping took the alpha-beta leaf count from 5k to 231k (02-02).
  - Random-tree tests: the alpha-beta bounds converge quickly as unexplored mass goes to 0, and strategies reach low exploitability even sooner (01-31).
- **Fit for ppokemon-rl:** Extends the determinized-world and common-random-number sampling in the 1-turn matrix search and the depth-2 endgames; impact M; effort M. Doubles has far more chance branches (two actors per side, per-target spread rolls and crits), so mass-based stopping and roll clamping matter even more there.
- **Links:** https://github.com/pkmn/engine/blob/main/src/lib/gen1/chance.zig#L498

### 5. Simultaneous-move alpha-beta with forced chance nodes beat Exp3 MCTS
- **Who / when:** Ryan Keathley 02-05 to 02-09.
- **Idea:** Treat each turn as a matrix game and solve it with alpha-beta bounds, sampling chance outcomes as described in idea 4. Exp3 bandit MCTS (pinyon's TreeBandit) converges too slowly to give usable policies within a turn budget.
- **Evidence:**
  - From the first runs, even low leaf-iteration alpha-beta "was destroying" MCTS.
  - Example pairing: MCTS-1000 against depth-1 alpha-beta with a 16-iteration MCTS leaf and 128 chance tries. Game logs are at ryankeathley.com/pokemon/logs.
  - Exp3 with 1024 iterations still produced an almost uniform policy (02-09).
- **Fit for ppokemon-rl:** Already has: RM+ matrix search; impact M as confirmation; effort L. It supports staying with matrix solving rather than switching to bandit MCTS. The win in doubles should be at least as large, since joint actions make the matrices bigger.
- **Links:** http://ryankeathley.com/pokemon/logs/, http://rkea.net/pokemon/logs

### 6. A better leaf value pays twice: strength and pruning
- **Who / when:** Ryan Keathley 01-30, 02-12, 02-13.
- **Idea:**
  - A more accurate leaf estimate makes alpha-beta stronger and also lets it prune more.
  - The trade-off is cost. A full MCTS at every leaf of a depth-1 search means about 9×9×(chance branches) leaves times 4000 rollouts, on the order of 1M rollouts per turn.
  - He expects a fast evaluator such as Monte Carlo averaging to still prune a lot under iterative deepening, since Pokémon has more dominated actions than random trees.
- **Evidence:**
  - Depth-1, 128-try alpha-beta. Leaves: MCTS-1000 (0), MCTS-4000 (1), Monte Carlo average of 8 rollouts (2), Monte Carlo average of 32 rollouts (3).
  - Pairwise scores: 0v1 0.41, 0v2 0.94, 0v3 0.74, 1v2 0.91, 1v3 0.81, 2v3 0.39, over 36–86 games each. That is roughly 1200, 1260, 860 and 940 Elo.
  - Timing: the MCTS-4000 leaf takes about 20 s per turn; Monte Carlo averaging takes 50–100 ms.
  - Better leaf estimates cut a search from 500k to 200k nodes (01-30).
  - A Tauros 1v1 depth-2 solve took 28 s in a debug build and 3 s in release-fast; it took 90 s with an MCTS leaf.
- **Fit for ppokemon-rl:** Extends the value head and the Monte Carlo value calibration; impact M; effort L. This is evidence that value-net accuracy improves search pruning as well as play, so keep investing in calibration. The cost and accuracy trade-off applies directly to choosing K and the number of worlds.
- **Links:** http://rkea.net/pokemon/logs

### 7. No-switch rollouts for leaf and value estimates
- **Who / when:** Ryan Keathley 02-06 to 02-08.
- **Idea:**
  - Run leaf rollouts, or the leaf MCTS, in a version of the battle where voluntary switches are disabled.
  - Alternatively, average several no-switch Monte Carlo rollouts.
  - Random switching wastes turns, makes rollouts very long and biases value estimates.
- **Evidence:** Two alpha-beta agents with MCTS leaves: the one whose leaf allowed switching scored 0.462 over 559 game pairs (about +25 Elo for no-switch). This matches the random-agent results in idea 2.
- **Fit for ppokemon-rl:** Extends the Monte Carlo rollout value calibration; impact M; effort L. If any calibration or leaf rollouts use a random or weak policy, disable voluntary switching (an RP(0%)-like policy) to cut variance and length. In doubles, also consider disabling Protect spam in rollouts.
- **Links:** none.

### 8. Exploitability as the measure of search quality, checked on real positions and puzzles
- **Who / when:** Ryan Keathley 01-31, 02-26; pre 02-26.
- **Idea:**
  - Measure a search policy by its exploitability against a deep reference solve of the same position, not only by win rate.
  - Verify solvers on the target domain, not just on random trees.
  - Build generated tactical puzzles, positions with a known best answer, as a regression suite.
- **Evidence:**
  - Reference q-value matrix for one position: 218k nodes, each with a depth-2 alpha-beta using 256 chance forces and a Monte Carlo average leaf, about 4 hours.
  - Payoff differences there were tiny: a plainly wrong pure Blizzard had exploitability of only about 0.01, and pure Earthquake about 0.1.
  - Exp3 struggled to get exploitability below 0.05 on some matrix games.
- **Fit for ppokemon-rl:** Extends the RM+ matrix search; impact M; effort L–M. Log the exploitability of the RM+ solution per decision, and build a VGC endgame puzzle set solved offline at high depth. Small exploitability gaps also suggest that matrix precision matters less than value accuracy.
- **Links:** none.

### 9. Best response to the predicted opponent distribution (instead of sequentializing)
- **Who / when:** obi (Technical Machine) 02-01, 02-02.
- **Idea:**
  - TM replaced its old expectiminimax, which sequentialized turns as if the foe saw TM's choice, with a new approach. It first estimates a probability for each foe action, then best-responds to that distribution.
  - His evaluation function is being minimized to 5 fields: Spikes, Stealth Rock, Toxic Spikes, HP% and whether a Pokémon is revealed. Gen 1 needs just 2.
  - The plan is to turn weighted eval terms into subproblems solved by search. The "revealed" term would become maximizing the foe's prediction error.
- **Evidence:** Speculative, with no strength numbers.
- **Fit for ppokemon-rl:** Extends the opponent-action aux head plus the matrix search; impact M; effort L. Add a mode that best-responds to the aux head's predicted opponent policy, or blends that with the Nash solution PiKL-style, to exploit weak or deterministic benchmarks (heuristic, max-base-power, Foul Play). Nash is safe but leaves points on the table against weak bots.
- **Links:** https://github.com/davidstone/technical-machine/blob/main/documentation/battling.md, https://github.com/davidstone/technical-machine/blob/1bfde3843329248d45086ca726ae84d6719facc7/source/tm/evaluate/evaluate.cpp, https://pkmn.ai/glossary#sequentialization

### 10. Score action prediction with multi-class Brier against trivial baselines
- **Who / when:** obi 01-26.
- **Idea:** Score per-turn opponent-action predictions with the multi-class Brier score (range 0–2, lower is better). Always compare against two baselines: uniform over legal actions, and a constant switch rate where switching isn't forced.
- **Evidence:**
  - One 65-turn battle, players rated 1250 and 1450:
    - Uniform scored 0.845.
    - obi's old prediction algorithm scored 0.870, worse than uniform.
    - "Switch 11.5% unless forced" scored 0.795, and 11.5% was the best constant rate for that battle.
  - Related: arXiv 2303.14857's match-outcome models barely beat chance log loss (0.66 vs 0.693), so outcome prediction is dominated by luck (pre 01-20).
- **Fit for ppokemon-rl:** Extends the opponent-action aux head; impact M; effort L. Report its Brier score per slot against uniform and constant-rate baselines (constant Protect rate or switch rate in doubles) to verify it carries real signal before search or belief code relies on it.
- **Links:** https://arxiv.org/pdf/2303.14857.pdf

### 11. Compare search variants at equal wall-clock time, not equal iterations
- **Who / when:** pre 02-21; Ryan Keathley 02-06, 02-12.
- **Idea:**
  - The Ihara paper found information-set MCTS (ISMCTS) beat determinized MCTS at a fixed iteration count. pre notes determinized MCTS is cheaper per iteration and might deserve 2–3× more iterations at equal time.
  - Real play has a clock, so fix time or CPU per move.
  - Ryan Keathley's arena and evolutionary selection needs every agent bounded by time; otherwise depth and iteration settings blow up. His slowest models ran slightly over the Showdown timer.
- **Evidence:**
  - One run maxed an i7 for 2 days and yielded only about 200 games, with agents tuned for data generation rather than strength.
  - Otherwise speculative.
- **Fit for ppokemon-rl:** Extends search evaluation; impact M; effort L. Compare K, the number of worlds, depth-2 selection and double-oracle at matched time per decision, and gate promotions on that basis.
- **Links:** none.

### 12. Rating method: win counts rank best, Elo and GXE predict matches best
- **Who / when:** pre 01-22; jet and obi 01-22.
- **Idea:**
  - pre simulated round-robins where the stronger player wins with a set probability. For final ranking, raw win counts in a full round-robin had the lowest L1 rank error; GXE came next and Elo was worst.
  - For per-match prediction, Elo and GXE beat win-count-based predictions.
  - The Showdown Elo floor loses information.
  - jet: win rates only work when everyone plays everyone at similar skill.
- **Evidence:** At 50% determinism: L1 rank error was wins 5,881, GXE 30,284, Elo 93,136; Brier was wins 0.260, Elo 0.216, GXE 0.206.
- **Fit for ppokemon-rl:** Already has Bradley-Terry round-robins; impact L; effort L. Also publish the raw win-count matrix (it is a complete round-robin) and per-match Brier for the Bradley-Terry fit.
- **Links:** https://gist.github.com/scheibo/5e22b3bcace96f6f04e348cc90eab32f, https://github.com/thealexcowan/blatmmr/blob/main/rating.py

### 13. Switch rate as a diagnostic: over-switching is the AI signature
- **Who / when:** pre 02-06, 02-20, 02-25; who 02-06; kelrocks 02-26.
- **Idea:**
  - Shallow agents gain nothing from switching, which needs long-term planning, and a high switch rate is the typical tell of a bot.
  - pre planned to measure human switch rates from logs as a reference.
  - kelrocks estimates that about 15% of random battles are unwinnable for each side between equally skilled players, which caps achievable win rates.
- **Evidence:**
  - pre: some published RL bots win only about 60% against pure random.
  - Otherwise see idea 2.
- **Fit for ppokemon-rl:** New diagnostic; impact L–M; effort L. Track switch, Protect and Tera rates per snapshot against human VGC rates from Regional Championship logs, to catch degenerate PPO habits early.
- **Links:** none.

### 14. Iterative deepening and anytime alpha-beta, keeping more than the best move
- **Who / when:** Ryan Keathley 02-12, 02-27; pre 02-27.
- **Idea:**
  - Iterative deepening alpha-beta gives the same answers with fewer nodes and makes search anytime, so it can stop when the clock runs out.
  - Grow chance tries with depth.
  - Reuse more prior-iteration data than just the first actions, such as move ordering and bounds.
  - pre points to the Chess Programming Wiki for selectivity ideas.
- **Evidence:**
  - Depth-4 random tree: a one-shot solve took 0.53 s and 27,580 nodes. Iterative deepening used 0.61× the time and 16,877 nodes (0.61× as many).
  - Sometimes it was slightly worse.
- **Fit for ppokemon-rl:** Extends the selective depth-2 endgames; impact L–M; effort M. Make depth-2 anytime under a per-move budget.
- **Links:** none.

### 15. Arena: evolutionary, FishTest-style agent selection
- **Who / when:** Ryan Keathley 02-06.
- **Idea:**
  - Treat agent selection as a one-state game whose "actions" are agents; search on it spawns threads that play full games.
  - Add a loop that drops underperformers and adds mutated variants, which amounts to evolutionary tuning of search hyperparameters.
  - It needs time-bounded (anytime) agents, and it parallelizes easily (VPS or cloud workers).
- **Evidence:** Speculative.
- **Fit for ppokemon-rl:** Extends the league; impact L–M; effort M. Use league infrastructure to tune search hyperparameters (K, worlds, PiKL λ, depth-2 triggers) at fixed time.
- **Links:** none.

### 16. Warm-start AlphaZero data generation that saturates the GPU; CFR later
- **Who / when:** Ryan Keathley 02-06, 02-07, 02-13.
- **Idea:**
  - The CPU plays training games with alpha-beta or MCTS, and CUDA converts battle bytes to tensors.
  - The goal is the best no-knowledge agent per unit of GPU-limited throughput, then one warm-started AlphaZero iteration. After that, CFR with a belief-factoring workaround for hidden information.
  - He reconsidered RNaD (DeepNash) now that a faster simulator exists, but called it data hungry. Pokémon is more tactical than Stratego, and DeepNash is weak without search-based policy improvement.
- **Evidence:** Speculative.
- **Fit for ppokemon-rl:** Already has expert iteration and search distillation; impact L; effort M. Batch observation encoding on GPU is a possible throughput win if encoding is CPU-bound. The RNaD caveat supports keeping search in the loop.
- **Links:** https://www.frontiersin.org/articles/10.3389/frai.2023.1014561/full (AlphaZe**)

### 17. Environment (dynamics) head for credit assignment
- **Who / when:** Ryan Keathley 02-20.
- **Idea:** The network outputs an encoding of the environment and is trained to predict how actions change it, MuZero-style, to address the credit assignment problem.
- **Evidence:** Speculative.
- **Fit for ppokemon-rl:** Extends the auxiliary heads, which already predict HP, faints, weather and terrain; impact L–M; effort H. A next-state latent prediction head is the general version of those heads.
- **Links:** none.

### 18. Quantize payoffs before exact matrix solving
- **Who / when:** Ryan Keathley 02-15.
- **Idea:**
  - Quantize leaf values and solve the matrix exactly; he called this about 1000× faster and "provably very precise".
  - Gambit's float equilibrium-enumeration solver took about 20k pivots, several seconds, on a 9×9 matrix.
  - The same idea may apply inside alpha-beta.
  - pmariglia's bot shells out to gambit-enummixed.
- **Evidence:** About 1000× speedup claimed; the 9×9 Gambit timing is anecdotal.
- **Fit for ppokemon-rl:** Already has iterative RM+, so impact L; effort L. Relevant only if exact solving of small endgame matrices is wanted. Never call a float exact solver per decision.
- **Links:** none.

### 19. Joint move and target selection in doubles
- **Who / when:** pre 02-20.
- **Idea:** Reviewing a VGC paper, pre found it odd that the paper selected moves separately from their targets. In doubles the target is part of the action, and factoring it out loses the dependence between them.
- **Evidence:** Opinion.
- **Fit for ppokemon-rl:** Already has entity-conditioned action heads and a pairwise head; impact L; effort L. This confirms the design choice.
- **Links:** none.

### 20. Team building as search, or as usage-based next-token prediction
- **Who / when:** obi 02-01; who 02-27; KittyGirlRed 02-26, 02-27; jet 02-27; pre 02-12.
- **Idea:**
  - obi's TM builds and predicts teams by next-token prediction over usage statistics.
  - who's planned "buildasaur" runs tree search with pruning over a user-defined search space ("anything from OU", or fixed Pokémon and moves). Pluggable executors score candidates by type-composition heuristics or usage stats.
  - KittyGirlRed's generator chooses coverage by type effectiveness, then EVs. It struggled to compare an inaccurate strong move with an accurate weaker one and to decide when mixed attackers make sense, so usage stats were being added.
  - pre called team building important but "cart before the horse" for AI work.
  - jet: standalone teambuilder tools fail because players won't leave Showdown.
- **Evidence:** Speculative.
- **Fit for ppokemon-rl:** Extends the Regional Championship pool and the Nessie-style mutations; impact L–M; effort M. A next-token model over the RC pool could propose plausible new teams or mutations, and it doubles as the CTS opponent-team prior.
- **Links:** https://github.com/davidstone/technical-machine/blob/main/documentation/team_building.md

## Negative results and pitfalls
- **Exp3 at realistic budgets:** 1024 iterations still gave an almost uniform policy, and on some matrix games Exp3 got stuck above 0.05 exploitability (Ryan Keathley 02-09, 02-26).
- **pmariglia's Nash bot was by far his worst agent** and his only non-deterministic one; his deterministic expectiminimax with good set data was best (02-27). This is a warning to benchmark Nash search against a safe deterministic search plus good priors.
- **Heuristic eval that rewards hidden information:** pmariglia's evaluate.py subtracts points only for the opponent's revealed Pokémon, which seems to reward knowing less, with no visible normalization; pre flagged it as a possible bug (02-27). Score unrevealed slots with prior-weighted values.
- **obi's old opponent predictor was worse than uniform** (Brier 0.870 vs 0.845), and a constant switch rate beat both (01-26).
- **Team swapping had almost no effect with random agents** (pre 02-26, 02-27). Don't rely on random-agent tests to size matchup variance.
- **Forgetting damage-roll clamping at the root** inflated leaves from 5k to 231k (02-02).
- **Switching in rollouts:** random rollouts that allow switching run long and estimate worse (0.462 score for the switching-allowed leaf; 02-08).
- **Weak published baselines and agents:**
  - Q-learning bots that lose to MaxDamage and score only 60–70% against random (pre 02-25).
  - A reward-shaping LLM paper whose agent loses to MaxDamagePlayer (02-20).
  - PokéLLMon at a 48.76% ladder win rate (02-25).
  - vasumv's bot ignores accuracy and damage rolls entirely (02-07).
- **RNaD/DeepNash** is data hungry and weak without search; Pokémon is more tactical than Stratego (Ryan Keathley 02-13).
- **Spectator replays** lack hidden information, which limits supervised learning (pre 01-31). pre's battle logs have full teams and are being canonicalized and de-duplicated for a results database (01-22).
- **Experiments on Showdown are slow:** 1M battles take about 10 hours, versus minutes on the Zig engine (02-27). pre's tiers: 10× from good JS, 100× from low-level-style JS, 1000×+ native; the engine is about 3500× Showdown (01-20).
- **Gambit's float exact solver:** about 20k pivots on a 9×9 matrix (02-15).
- **Docker bloat:** pandas, scipy and gambit made up most of pmariglia's image; it is 158 MB without pandas/scipy and 141 MB without gambit (02-27).

## Debates and disagreements
- **Roll coalescing:** Ryan Keathley finds exact roll coalescing not worth the effort and crude clamping good enough for search. pre agrees for AI, but exact ranges matter for damage calcs, so different uses need different transition functions (02-27).
- **RandomPlayer definitions:** who and pre disagreed over what RP(N%) vs RP(~N%) means. who's agent differed from both, and pre's own Zig experiment code turned out to be yet another variant (uniform N% of the time, otherwise moves only). The takeaway: specify random baselines with code (02-27).
- **ISMCTS vs determinized MCTS:** the Ihara paper compares them at equal iterations; pre says only equal wall-clock comparisons are meaningful (02-21).
- **Is search still required?** pre linked 2402.04494 (grandmaster chess without search) as a challenge to Noam Brown's thesis that search is still needed (02-08). The rest of the chunk's evidence (ideas 5–8) favors search for Pokémon.
- **Win rate vs Elo vs GXE:** jet says win rates fail unless everyone plays everyone at similar skill; pre's simulation favors counts for ranking and Elo/GXE for prediction; obi folds the rest into "luck" (01-22).
- **Agent versioning:** Ryan Keathley prefers commit plus constructor parameters; pre prefers Docker images per build that record what, how and when (02-21).
- **Is Pokémon hard?** pre suspects published bots are just poor and that proper simultaneous-move search with chess-style pruning would be strong (02-20). Ryan Keathley agrees modern CPUs plus the right methods should suffice (02-12).
- **Team building as an AI target:** pre calls it premature; who and obi pursue it (02-12, 02-27).

## Resources mentioned
- pkmn.ai projects survey, terms and glossary: https://pkmn.ai/projects, https://pkmn.ai/glossary (pre, 01–02).
- pkmn.cc SOTU 2024: https://posts.pkmn.cc/SOTU-2024/ (pre and jet, 01-26).
- Set-inclusion post: https://posts.pkmn.cc/set-inclusion (pre, 01-20, 02-08).
- pkmn/engine Gen 1 engine (`-Dchance`, `-Dcalc`, `-Dshowdown`), https://github.com/pkmn/engine, plus chance.zig (pre, 01-22 to 02-27).
- pkmn/smogon and pkmn/randbats data, including https://pkmn.github.io/smogon/data/teams/gen9ou.json (pre, 01-31).
- poke-env: https://github.com/hsahovic/poke-env (pre, 01-31).
- pinyon test harness: https://github.com/baskuit/pkmn-pinyon-test; logs at http://rkea.net/pokemon/logs (Ryan Keathley, 01–02).
- Technical Machine battling and team-building docs and the old evaluate.cpp (obi, 02-02, 02-06).
- pmariglia/showdown evaluate.py and team_datasets.json (pre and pmariglia, 02-27).
- vasumv/pokemon_ai move and species correlation graph (pre and Maxouille, 02-06, 02-09).
- Bill's PC randbats stats and engine: https://github.com/sobolews/BillsPC/blob/master/battle/battleengine.py#L307 (pre, 02-06, 02-13).
- metagrok baselines.py (pre, 02-25).
- leolellisr/poke_RL (pre, 02-25).
- hiimvincent/poke-battle-sim (02-24).
- DracoStriker simplified-pokemon-environment (02-26).
- utilForever/PokeMaster, anthonykrivonos/pokemon-ai, MatteoH2O1999/alphaPoke (project survey, 01-18).
- pykmn Python bindings for the engine: https://github.com/AnnikaCodes/pykmn (pre, 02-27).
- blatmmr rating code and pre's rating-simulation gist (pre, 01-22).
- Duersch et al. 2020 chess rating paper: https://gwern.net/doc/psychology/chess/2020-duersch.pdf (01-22).
- arXiv 2303.14857, match-outcome prediction (pre, 01-20).
- arXiv 2402.04494, chess without search (pre, 02-08).
- arXiv 2402.01118, PokéLLMon (pre, 02-25).
- arXiv 2305.16291, Voyager LLM agent (Luxaplexx, 02-06).
- OpenReview L1p3uQ8pzl (02-06).
- Reward-shaping LLM PDF: https://alexzhang13.github.io/assets/pdfs/Reward_Shaping_LLM.pdf (02-20).
- AlphaZe**, AlphaZero-like baselines for imperfect-information games: https://www.frontiersin.org/articles/10.3389/frai.2023.1014561/full (Ryan Keathley, 02-09).
- Ihara paper, ISMCTS vs determinized MCTS (pre, 02-21).
- Fibonacci hashing: https://probablydance.com/2018/06/16/fibonacci-hashing-the-optimization-that-the-world-forgot-or-a-better-alternative-to-integer-modulo/ (01-24).
- Showdown client WEB-API.md and pokepast.es `/json` endpoint (pre, 01-23, 01-25, 02-18).
- Converting engine logs to the Showdown protocol via `@pkmn/protocol` display.ts; Showdown side.ts bypasses `split` (pre and Ryan Keathley, 02-26, 02-27).
- Chess Programming Wiki selectivity ideas (pre, 02-27).
- Smogon strategy articles: long_term_thinking, situational_analysis (01-18).
