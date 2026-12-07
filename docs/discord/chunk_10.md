# Chunk 10: 2024-10-04 to 2025-09-21

This chunk is the pkmn.ai dev channel over almost a year. Two threads dominate it:
- **baskuit's "oak".** baskuit appears in the log as "Deleted User" and from 2025-09 as "open-cover". oak is a gen 1 simultaneous-move MCTS (Exp3/UCB) on pre's libpkmn, with NNUE-style value nets, a self-play data pipeline and an RL team builder.
- **pmariglia's Foul Play / poke-engine.** It goes from randbats (80-85% GXE), to Gen 9 Battle Factory rank 1, to the Gen 9 OU suspect requirements, and at the end to a VGC doubles fork that plays the Reg H/I Bo3 ladders at low-70s GXE.

Mingu adds determinized root parallelization (PC-PIMC) and starts a doubles refactor. obi (the TM expectimax bot) and pre (engine, PS protocol/RNG changes) contribute engineering threads. **MildThings and nessiedev do not appear anywhere in this chunk.**

## Ideas

### 1. Doubles/VGC MCTS in practice: prune hard, buy depth, OTS only
- **Who / when:** pmariglia, 2025-07-05/06, 07-14, 09-20. Mingu and kman comment (07-05, 07-15).
- **Idea:** pmariglia forked poke-engine for doubles. Going from at most 13 actions to "hundreds" made pruning mandatory. Single-target moves into your own ally are dropped, with hard-coded exceptions (Pollen Puff, Decorate, multi-hit into Stamina, Rage Fist). Mingu suggests whitelisting ally hits through precomputed conditions such as Weakness Policy. pmariglia also cut memory by more than 60% and raised MC iterations by about 50%, and back-ported the gains to singles. Even so, his laptop can search only 4 battles (determinizations) at once. Within the 45 s VGC timer, the deepest parts of the tree reach only 4-5 turns. So he ladders Bo3 **open** team sheets only, because closed sheets would need far more determinized battles. He believes 6-7 turns would be "so much better", and kman agrees that about 6 turns is the VGC horizon (weather, screens and Trick Room durations). His verdict on team preview: it is really hard.
- **Evidence:**
  - Pruning ally-targeting gave an "insane" self-play win rate, from the extra depth.
  - Doubles tree depth is about 1-3 turns, vs 3-14 decision points in singles (07-14).
  - Results on Reg I (pre-Worlds) and Reg H Bo3, July-August 2025: low-70s GXE, peaks in the top 50, usually inside the top 500.
- **Fit for ppokemon-rl:** extends the joint-action pruning in matrix search and the doubles action space. Impact H, effort L. This is the only real data point on doubles search strength in the logs. It says that cheap rule-based pruning of absurd joint actions (ally-targeting) buys a lot, and that CTS determinization is the expensive part.
- **Links:** Smogon thread https://www.smogon.com/forums/threads/re-introducing-foul-play-a-competitive-pokemon-battle-bot.3767378/ ; write-up https://pmariglia.github.io/posts/foul-play/

### 2. Combining determinized worlds: average normalized visit shares; mix when the top options are close
- **Who / when:** pmariglia, 2025-09-20, building on Mingu's PC-PIMC (2024-12-26).
- **Idea:** Foul Play's final action is a weighted average of each determinized search's visit **percentages**, not raw counts. Some worlds search much deeper and would otherwise dominate. The weights are uniform (1/N) because worlds are already sampled by likelihood. A recent addition plays a mixed strategy when several options are close to the top, which he says is "much more important in doubles".
- **Evidence:**
  - Mingu's version: 16 sampled opponent teams at the start, shrinking as information is revealed, with independent trees whose policies are averaged by likelihood. It went 39-11 at 1 s/move and 85-53 (61.6%) at 4 s/move vs base Foul Play.
  - Foul Play then reached 80-85% GXE in gen 2/3/4/5/9 randbats.
- **Fit for ppokemon-rl:** already has determinized worlds with Bayesian Nash solving. Impact M, effort L. Two cheap checks: (a) normalize per-world contributions so that worlds that are easy to search don't dominate; (b) keep mixing near-ties rather than taking the argmax, especially in doubles.
- **Links:** https://github.com/pmariglia/foul-play/blob/1773260459ab78206db9bf00cddc13c5f817439d/fp/search/main.py#L24-L52 ; root parallelization https://github.com/pmariglia/foul-play/blob/main/fp/battle_bots/mcts_parallel/main.py#L140

### 3. "Playing for outs": robust, max-min aggregation across worlds instead of averaging
- **Who / when:** open-cover (baskuit), 2025-09-21. pmariglia, 2025-06-20 and 09-21. Mingu, 2025-06-20.
- **Idea:** Suppose 80-95% of determinizations are lost, so every action looks the same in them and contributes a uniform policy. The rare winning worlds then add only a weak signal, so averaging never picks the hail-mary move. pmariglia confirms that low-percentage outs are systematically under-played.
  - **open-cover's alternative:** store each world's empirical payoff matrix. Pick one P1 strategy that maximizes the weighted sum, over worlds, of its value against a per-world best-responding opponent ("alpha"). Solve it by gradient on logits (P1 shared, P2 per world) with NeuRD updates.
  - **Mingu's simpler idea:** if every determinization's average value is below 0.1, rerun with a random or high-exploration opponent.
  - **pmariglia's pseudocode:** near the endgame, if the world values diverge, use only the policies near the highest value.
- **Evidence:** In open-cover's toy (a 95% losing world plus a 5% world with one winning move), alpha converges to 0.05 and the hail-mary move is chosen. There is no live test yet; he planned a PR to Foul Play / poke-engine. pmariglia's failure examples: a 10% Choice Scarf set that wins on the spot, and an endgame where Swords Dance wins faster in 80% of worlds but loses to the 20% Ice Beam.
- **Fit for ppokemon-rl:** extends the Bayesian Nash matrix search; this is mainly an aggregation change. Impact M, effort L-M. ppokemon already solves a matrix over worlds, and the change is to solve against a per-world best response rather than the expected matrix. It is especially relevant to CTS, where unseen spreads and items create outs.
- **Links:** https://github.com/open-cover/alpha

### 4. Solve the root matrix for the final move; don't use the empirical visit policy
- **Who / when:** baskuit, 2024-12-16 and 2025-06-22. pmariglia, 2024-12-16.
- **Idea:** In simultaneous-move MCTS, take the final action from a Nash solve of the root matrix of average joint-action values (with LRS). Neither the visit distribution nor the last Exp3 iterate should be used. A solve costs about one rollout, so do it only at the root. pmariglia uses a minimum-percentage threshold on the final sample to avoid bad moves.
- **Evidence:**
  - baskuit's NN-eval MCTS went from roughly break-even to about 0.85 vs MC once the Nash root solve was used ("Nash >>>> empirical").
  - UCT is "sharper" and makes mistakes in simultaneous games, fixed by adding 10% random sampling.
  - Exp3 reached 2.51M iterations vs UCT's 3.41M in the same time.
- **Fit for ppokemon-rl:** already has the RM+ Nash solve over determinized worlds. Impact M (confirmation), effort L. This is independent evidence that the design choice is right. It argues against ever distilling from raw visit counts.
- **Links:** https://dke.maastrichtuniversity.nl/m.winands/documents/wcg13-smmcts.pdf ; lrslib https://www-cgrl.cs.mcgill.ca/~avis/C/lrs.html

### 5. Bayesian reweighting of opponent sets from their observed actions
- **Who / when:** baskuit, 2024-12-21/23; kman.
- **Idea:** Keep a weight per sampled opponent set or team. After each turn, multiply it by the probability that the set's (determinized-search) policy would have chosen the action actually observed. Then sample worlds from these posteriors, e.g. "if it were Scarf it would have attacked". kman likens this to ReBeL.
- **Limits:**
  - Averaging perfect-information policies can't model bluffing or lures.
  - The cost of revealing your own information is unaddressed. kman notes that this cost depends on whether the opponent runs a belief model.
  - pmariglia adds that Foul Play doesn't model the opponent's uncertainty about the bot's own sets.
- **Fit for ppokemon-rl:** extends the Bayesian spread/item belief tracker. It adds action likelihoods on top of damage-based evidence, using the policy or pairwise head as the likelihood model. Impact M-H, effort M. This is cheap given the existing per-world policies, and it matters most for CTS item and move inference (Protect, Fake Out, Choice locks).
- **Links:** none

### 6. Set prediction is the real bottleneck in non-random formats
- **Who / when:** pmariglia, 2025-01-26, 03-04, 03-16, 03-26, 03-31, 06-20; obi, 2025-01-28; sradjoker, 2025-01-28.
- **Idea:**
  - **Evidence that prediction is the limit:** Foul Play hit rank 1 in Gen 9 Battle Factory (76% GXE), where sets are known. In OU, sets come from about 1000 scraped Smogon teams, plus replay movesets, plus Smogon stats for gaps. That reached a 1856 peak / 75% GXE and, after eval fixes, the Gen 9 OU suspect requirements (1750 and 80% GXE) on 2025-03-31.
  - **Main failure:** extremely low-usage sets (e.g. a low-usage Scarf) that win at once unless the bot hedges. Low ladder is harder than mid ladder because odd sets make the bot "lose its mind".
  - **What's needed:** conditional usage statistics P(X|Y) (obi's "new kind of usage stats"), team-structure rules (two Stealth Rock setters are unlikely), and teammate-conditioned items (if one mon is the Scarfer, the others are less likely to be).
  - **sradjoker:** score team similarity against the previous month's teams. For VGC, filter replays to Open Team Sheet games.
  - **baskuit's band-aid:** fall back to max-damage play when too many sets surprise the bot.
- **Fit for ppokemon-rl:** extends the CTS priors and belief heads. Impact H, effort M. CTS strength depends on the priors. Joint (teammate-conditioned) item and spread priors, plus a floor on the probability of rare devastating sets, are the concrete upgrades.
- **Links:** https://www.smogon.com/forums/threads/a-new-kind-of-usage-stats.3694691/ ; smogon.com/stats (chaos JSON)

### 7. Audit every hidden counter in determinization and self-play
- **Who / when:** baskuit, 2024-10 (sleep fixed at the MCTS root), 2025-06-25 (confusion, thrash, binding, disable and bide not re-randomized), 2025-08-13 (sleep randomized only when self-inflicted, a missing `!`).
- **Idea:** Each MCTS iteration must re-sample every hidden duration from its posterior given what has been observed. Otherwise search, and self-play data, "knows" hidden information. baskuit estimated P(remaining | observed elapsed) by brute-force rollout frequencies.
- **Evidence:** The last bug was in place for his entire 50M-sample self-play set: both players effectively knew the sleep counters, and Rest lasted about 8 turns.
- **Fit for ppokemon-rl:** extends world sampling and CTS masking. Impact H if a leak exists, effort L. Write a test that each determinized world re-samples sleep/confusion counters (and any other hidden engine counters), and that observations and masks don't leak true values into the policy or value inputs.
- **Links:** none

### 8. Measure at the deployment time control; fast self-play misleads
- **Who / when:** pmariglia, 2024-11-22, 2024-12-18, 2025-03-26, 2025-08-04; baskuit, 2024-11-27.
- **Idea:** Changes that help at 100 ms can hurt at 10 s. MCTS C=0.5 beats C=2.0 at 100 ms but loses at 10 s. baskuit's 1v1-table eval scored 0.75 vs MC at 100 ms but 0/16 at 15 s. Some changes only show a benefit with deeper search and look even in shallow self-play. At high levels self-play stopped tracking ladder improvement, and a few hundred ladder games are noisy.
- **Evidence:** Self-play think-time scaling with identical code:
  - 100 vs 500 ms: 56.7% for 500 ms (300 games)
  - 500 vs 1000 ms: 51.8% for 500 ms
  - 2 vs 4 s: 51.1% for 4 s

  Choice distributions stabilize after about 1.5-2M iterations.
- **Fit for ppokemon-rl:** extends the benchmark and Elo methodology. Impact M-H, effort L. Gate search and eval changes at the real per-turn budget (or two budgets), not only in fast self-play.
- **Links:** none

### 9. Early-stopped paired evaluation oversamples blowouts
- **Who / when:** baskuit, 2025-07-26; pmariglia replied.
- **Idea:** Threads ran paired games with swapped teams and stopped on a kill signal. Short (blowout) games finish more often, so stopping early skews toward them. This produced a phantom P1 bias and scores of about 0.9 that vanished after a few thousand games. The fix is a fixed game count per pair, decided in advance.
- **Fit for ppokemon-rl:** extends the evaluation harness. Impact M, effort L. Check any time-boxed parallel eval or Elo job for the same bias.
- **Links:** none

### 10. Train/inference parity bugs silently ruin learned evals
- **Who / when:** baskuit, 2025-07-31.
- **Idea:** The Python trainer and C++ inference read the net parameter files differently, and encoded battles differently. The C++ nets were "garbage", and months of "net can't beat MC" results were "staring at tea leaves". After the fix, the first trained net beat MC up to 2^12 iterations.
- **Fit for ppokemon-rl:** extends the search distillation and eval paths. Impact M, effort L. Add a parity test: the same battle gives the same features and the same net output in the search-time path and the training path. This matters wherever the search uses a separately exported or batched model.
- **Links:** none

### 11. KO-aware damage-roll and crit branching only at shallow nodes
- **Who / when:** pmariglia, 2024-11-19 to 2024-12-26; pre, kman.
- **Idea:** Branch on damage rolls only where they matter:
  - If any roll KOs, split into "average non-KO damage" vs "KO" with roll-count probabilities.
  - Fold crits in as P(KO) = (1-c)·p + c.
  - With no KO possible, branch on average vs crit damage.
  - Apply this at the root plus one layer only, since deeper it costs 8-10% of speed for noise.
  - First check whether the roll range even crosses a KO threshold.
- **Evidence:**
  - Root plus first layer: 51.5% over more than 2000 games.
  - With the crit version: 54% over more than 1000 games at 300 ms.
  - Rolls straddle the target's HP at about 17% of decision points (Gen 4 randbats).
  - An endgame was lost because the average roll didn't KO while above-average rolls did (40% of the win chance given away).
  - pre and kman: in VGC, spreads are built to survive specific hits, so rolls matter less, but near those benchmarks they decide games.
- **Fit for ppokemon-rl:** extends chance handling in the 1-turn matrix search and depth-2 endgames. Impact M, effort M. KO thresholds in doubles (spread moves at 0.75x, crits, multiple attackers into one target) are where this pays off.
- **Links:** poke-engine commit 4cc71a17 (referenced)

### 12. Selection efficiency with hundreds of joint actions: initial sweeps, move ordering, factored actions
- **Who / when:** pmariglia, 2025-07-26, 08-04, 09-20; baskuit, 2025-08-04.
- **Idea:** GameAIPro 3, chapter 28 (section 28.6):
  - Select each option N times before UCB takes over, and order the unvisited options sensibly (attacks before switches, or by policy).
  - Optionally factor a joint action into sub-decisions, e.g. "Follow Me" / which move / which target, each with its own statistics, at a memory cost.
  - pmariglia: "a bigger deal in doubles", where there are hundreds of options.
- **Evidence:** Implemented "properly" after a few failed attempts: about 6% more MCTS iterations in doubles (09-20). baskuit's UCB initialized visits to 1 and collapsed onto the first action, with 2k iterations spent on one move.
- **Fit for ppokemon-rl:** extends the search's joint-action enumeration and pairwise head. Impact L-M, effort L-M. Factoring per slot fits the existing pairwise head, and policy-ordered candidate generation reduces the matrix size.
- **Links:** https://www.gameaipro.com/GameAIPro3/GameAIPro3_Chapter28_Pitfalls_and_Solutions_When_Using_Monte_Carlo_Tree_Search_for_Strategy_and_Tactical_Games.pdf

### 13. Weak policy priors hurt search (PUCT and policy-noise Exp3 lost)
- **Who / when:** baskuit, 2024-11-27, 2025-08-03/04, 2025-08-08; pmariglia.
- **Idea:** baskuit's argument for priors: in simultaneous-move MCTS, uniform exploration rewards bad actions when the opponent explores, so priors near equilibrium should help. In practice he found the opposite:
  - Exp3 with policy-weighted noise "got destroyed".
  - PUCT consistently underperformed plain UCB, at a fixed iteration count, whether the policy was trained on empirical or 50/50 Nash/empirical targets.
  - Cause: with MC-eval search, the empirical policy targets are nearly uniform, so the learned prior is weak.
  - Cost: 31 s for UCB vs 43 s for PUCT per 1M NN-eval iterations.
  - He concluded that "policy inference... always does worse", blaming too little data.
  - pmariglia: the first ~10k iterations matter most, so a prior must more than pay for lost iterations. Weight the prior heavily at low visit counts.
- **Fit for ppokemon-rl:** relevant to PiKL and policy-guided candidate pruning. Impact M, effort L. Before trusting a prior (or PiKL's λ), measure the policy's quality against the search targets. The prior is only as good as its targets, so use sharp Nash or distilled targets, not near-uniform ones.
- **Links:** none

### 14. Iterations vs eval quality: where a learned value beats raw speed
- **Who / when:** baskuit, 2025-06-21 to 09-16; Mingu, 2025-06-19; pmariglia.
- **Idea:** Mingu: "5-10x more iterations beat better state evaluation". baskuit's measurements:
  - **NN at equal iterations:** about 0.47 vs MC.
  - **NN at equal time:** 0.6 at 100 ms, 0.89 at 1 s (the faster eval buys more iterations).
  - **After the parity fix:** every net trained on 40M MC-labelled positions beat MC at 2^12 iterations.
  - **Speed:** full-precision Eigen nets turned net search from 50% slower than MC into 50% faster. 1M 6v6 iterations take 12 s with the NN vs 20 s with MC.
  - **As iterations grow:** beating MC gets harder.
  - **Small battles:** in 2v2, MC eval is very strong, so nets trained on NvN don't help at (N+1)v(N+1).
- **Fit for ppokemon-rl:** extends value calibration and search distillation. Impact M, effort L. A value net earns its place mainly by being cheaper than rollouts at the same accuracy, and with limited doubles depth (about 1-3 turns) a good leaf value matters more than in singles.
- **Links:** https://github.com/baskuit/oak/blob/main/src/train.py ; https://github.com/lab-oak/oak/tree/0.1.0

### 15. Value targets: mix Q and Z; score-trained nets converge to the search eval; NE targets for mixed play
- **Who / when:** baskuit vs Mingu, 2025-01-05; baskuit, 2025-06-07/09.
- **Idea:**
  - **Q/Z mixing:** interpolate the search value Q with the game result Z, sliding toward Z as the game ends. Z is unbiased but has maximum variance. Mingu: Z teaches risk avoidance, e.g. not losing a won game to a crit.
  - **Self-play action choice:** sample from empirical or NE strategies, not argmax. Cross-entropy on argmax targets can't learn 50/50 mixes.
  - **Exploration noise:** solve the root NE to remove it from the targets.
  - **Score-trained nets:** a value net trained only on final scores (130M samples) ended up matching the MCTS eval closely (validation MSE vs score 0.212, vs the eval 0.021).
- **Fit for ppokemon-rl:** extends value calibration from MC rollouts and distillation targets. Impact M, effort L. It supports blending rollout or search values with outcomes and using Nash, not visit, targets.
- **Links:** none

### 16. Luck-adjusted evaluation (AIVAT-style variance reduction)
- **Who / when:** baskuit, 2025-01-05; pre, 2025-01-06; Intenzi, littlequakes, kman.
- **Idea:** Define luck per chance event as the value after the realized outcome minus the expected value over all outcomes of the committed joint action, using a value estimator. Summing luck and subtracting it from results reduces variance in rating, training and comparisons, as in poker AIs. pre notes that the engine can't report luck to players without leaking hidden information, but offline evaluation can use it.
- **Fit for ppokemon-rl:** new for the Elo and benchmark harness. Impact M-H (Pokémon results are noisy), effort M. The engine already enumerates chance outcomes and there is a calibrated value head, so luck-corrected win rates could cut the games needed per comparison.
- **Links:** none

### 17. Team building as a game: PPO over (species, move) tokens
- **Who / when:**
  - baskuit: idea 2025-06-23; open-cover: 2025-08-05 to 09-13.
  - HSahovic: 2025-08-19 and 09-01.
- **Idea:** Build a team as a sequence of (species, move-or-None) actions. A None move adds the mon or moves it to lead. Train the net by entropy-regularized policy gradient or PPO. The reward mixes the game score against another generated team with the turn-1 search eval. baskuit: team building is a symmetric matrix game over matchup values, and its Nash is a distribution of teams that no team beats in expectation.
- **Evidence and pitfalls:**
  - About 500-1000 build trajectories per second with turn-1 search only.
  - 10 h gave only about 10k steps; the state has about 3500 dimensions.
  - Self-generated opponents don't punish bad sets. Fix: mix in some real OU sets as opponents.
  - Adversarial rewards cycle (a "Tauros bubble").
  - A turn-1 eval can't recognize long-term win conditions (Rest vs mono-Seismic Toss), so full battles are needed.
  - The earlier team data was "garbage" (Machop won games).
  - HSahovic: team building is mostly a derivative of matchup estimation (a special case of position evaluation), and regression or statistics are cheaper than RL. His agents were too weak, so the resulting rankings diverged from the human OU tiers.
- **Fit for ppokemon-rl:** extends the RC team pool and Nessie-style mutations, toward a learned builder or a PSRO-like Nash over teams. Impact M, effort H. The "mix in real teams" and "Nash over teams" points carry over to the pool and mutation loop. Use the league's matchup matrix as the reward model.
- **Links:** https://sahovic.fr/algorithmic-pokemon-teambuilding.html

### 18. Curriculum over battle size, and the value of short games
- **Who / when:** baskuit (open-cover), 2025-07-15, 08-18, 09-13, 09-16.
- **Idea:** Train on 1v1, then 2v2, and so on up to 6v6, so the first data generation and training take a few hours on a PC. Short games give efficient value labels, because the score is ground truth with fewer turns per label.
- **Caveat:** NvN nets didn't help at (N+1)v(N+1), and MC dominates in 2v2. His hybrid: use MC until a mon faints, then switch to the NvN net.
- **Fit for ppokemon-rl:** relevant to bootstrapping in a new format. Impact L-M, effort M. VGC 4v4 bring games are already short. Small-battle curricula may help warm-start, but don't expect them to transfer directly.
- **Links:** none

### 19. VGC horizon: about 6 turns of field effects vs 1-3 turns of search depth
- **Who / when:** kman, Mingu, baskuit, 2025-07-15; pmariglia, 2025-07-14 and 09-20.
- **Idea:** VGC games are short, and the critical point may come by turn 3. Weather, terrain, screens and Trick Room run on 5-turn clocks, so roughly 6 turns is the meaningful horizon. Search reaches only about 1-3 turns (4-5 at best with 45 s). The leaf value must therefore understand field timers and win conditions.
- **Fit for ppokemon-rl:** extends value features and the aux heads, and the selective depth-2 endgames. Impact M, effort L-M. Make sure field-timer features are explicit and that the value is calibrated on Trick Room and weather turns.
- **Links:** none

### 20. Input encoding tips from oak's nets
- **Who / when:** baskuit, 2025-05-30 to 08-02.
- **Idea:**
  - Scale every input to [0,1] (stats/999, HP / Chansey's HP, toxic counter/16, substitute HP scaled). This is needed for quantized or Stockfish-style affine layers, which assume unsigned inputs.
  - Encode boosts as one normalized multiplier per stat, not 13 one-hots.
  - Drop intra-turn volatiles (multi-hit, flinch).
  - Encode observed sleep turns as a 13-way status one-hot.
  - Feed both stored and modified stats for active mons.
  - Zero out a disabled move rather than flag it.
  - Optionally drop species and use stats + types + moves.
  - Concatenate per-mon features (about 32 dims bench, about 60 active) into an accumulator.
  - Cache per-mon embeddings: a fixed set mon has only 15x16 (status x PP-available) states, so an array works and no map is needed.
- **Fit for ppokemon-rl:** extends the MLP and Looped Entity Transformer features. Impact L-M, effort L. Mainly normalization hygiene, and caching per-entity embeddings across search nodes.
- **Links:** https://github.com/baskuit/oak

### 21. Compact, net-agnostic training data: store the initial state plus the choice sequence
- **Who / when:** baskuit, 2025-06-22, 07-24/26, 07-27.
- **Idea:** Store each game as its initial battle state plus the sequence of choices, and replay it with the engine to regenerate frames. Use one disk format shared by C++ and Python, with a raw-bytes path for custom encodings.
- **Evidence:**
  - 80 GB for 136M frames dropped to a 0.07 compression ratio.
  - 40M samples take 3 GB.
  - The loader reads, decompresses and encodes 43k tensors/s; 100k positions fit in 8 MB.
  - Stockfish and Leela curate shared data and avoid game-correlated frames.
- **Fit for ppokemon-rl:** extends self-play and distillation data storage. Impact L-M, effort M. This works because the engine is deterministic given its seed, so it enables large replay buffers and re-encoding after feature changes.
- **Links:** https://github.com/baskuit/oak/blob/main/src/mcts-self-play.cc

### 22. Bandit and search engineering: measured speedups
- **Who / when:** baskuit, 2025-06-12, 07-01/02, 08-07; pmariglia, 2024-10/11.
- **Idea:** Measured gains (and non-gains) from bandit and search implementation details:
  - **Exp3 convergence:** below 0.05 exploitability on random 9x9 matrix games after 10k iterations. MMD did not beat it.
  - **Exp3 weights:** storing weights instead of logits needs one exp per iteration, not k, and is 4-5x faster (quantized u32 weights; u16 was unstable).
  - **SIMD softmax:** 9x faster.
  - **PRNG:** using the battle's own PRNG instead of Mersenne Twister cut MCTS runtime by 93%.
  - **Engine share:** more than half of the runtime is engine calls.
  - **Hyperparameters:** runtime values cost nothing compared with compile-time templates.
  - **Power saver:** benchmarks run in power-saver mode were badly off (1M iterations 36 s → 22 s).
  - **pmariglia:** tracking last-move and damage state costs 15-20% of iterations; compiling out ability checks gave +15%.
- **Fit for ppokemon-rl:** extends the RM+ solver and search loop. Impact L-M, effort L. Profile how much RNG and allocation cost, and pin the CPU power mode for benchmarks (cf. the tower CPU-pinning rules).
- **Links:** none

### 23. Opponent modeling of humans: switch propensity and the statistical-foe assumption
- **Who / when:** obi, 2024-10-31 and 2024-11-12.
- **Idea:** obi's human-prediction player gives each switch weight w and each move 1-w.
  - The best value is w = 0.185-0.19 (Gen 1), with Brier 0.8196 vs 0.8211 for the old fixed 16% switch scheme. Humans switch more when they have more switch options.
  - TM's expectimax plays best when it assumes a statistical (replay-based, matchup-conditioned) foe, even though max-damage and net-HP models predict foes better.
- **Fit for ppokemon-rl:** new for opponent modeling in Nash or PiKL anchors against humans. Impact L-M, effort M. An exploitative anchor (human switch rates) is useful for ladder play against humans, not self-play.
- **Links:** none

### 24. Value for one-time gimmicks
- **Who / when:** pmariglia, 2024-11-13.
- **Idea:** Foul Play's heuristic eval subtracts 50 points (about half a full-HP mon) for **not** having Tera still available. This stops the search from burning Tera for nothing and makes it "get value" from it.
- **Fit for ppokemon-rl:** relevant to Mega Evolution or the format's one-time gimmick in value features and reward shaping. Impact L, effort L. A learned value should capture this already, but check that the gimmick-availability flag is an input and is calibrated.
- **Links:** none

### 25. Replay review and analysis tooling
- **Who / when:** pmariglia, 2025-03-04 and 04-26; baskuit, 2024-12-07.
- **Idea:**
  - **pmariglia's replay review:** reconstruct a battle from a replay plus your own team export, then ask the search at each decision what it would do. Replays lack some information, such as reveals from failed moves.
  - **baskuit's analysis shell:** create a game from sides, roll out to turn N, search nodes, and compare warm and cold trees.
  - **poke-engine:** prints the average score and visit % for both sides.
- **Fit for ppokemon-rl:** new as a debugging tool. Impact M, effort M. Post-mortems of ladder or Foul Play losses through the Nash search would quickly surface belief and pruning mistakes.
- **Links:** none

### 26. Stop the search early when one option dominates
- **Who / when:** pre, 2025-06-02; baskuit.
- **Idea:** If, after N playouts, one option consistently dominates, abort early, as with a killer move. This saves clock under time controls. baskuit: don't do it during RL exploration.
- **Fit for ppokemon-rl:** extends search time management. Impact L, effort L. It frees budget for hard turns in 45 s VGC turns.
- **Links:** none

### 27. Adaptive depth by branching factor
- **Who / when:** obi, 2024-10-31; pmariglia.
- **Idea:** TM decrements the remaining depth by the number of possible selections at each decision point, plus 3 per end of turn, rather than by 1 per turn. This gives roughly constant time per turn and deeper endgames (more than 20 plies), and avoids timeouts with U-turn and Baton Pass teams. pmariglia suggests iterative deepening with move ordering from the previous iteration and a warm transposition table. Separately, growing the TT from 2^13 to 2^19 entries made TM 3.5x faster.
- **Fit for ppokemon-rl:** extends the selective depth-2 endgames. Impact L-M, effort L. Spend depth in proportion to how small the joint action space is (late-game 1v1 and 2v1 boards).
- **Links:** https://replay.pokemonshowdown.com/gen1ou-2234539590

## Negative results and pitfalls
- **1v1-matchup evals failed repeatedly:**
  - baskuit's 1v1-table eval: 0.75 vs MC at 100 ms but 0/16 at 15 s, so it got worse with more time (2024-11-27).
  - pmariglia's 0-2 matchup multipliers: no gain (2024-12-18).
  - Mingu's 1v1 cache cut iterations to about 20% and was worse; ML on millions of 1v1 datapoints was "terrible" (2025-06-19).
  - Smogon checks/counters in the eval: untested or no gain.
  - Exception: obi's leaf 1v1 searches (quiescence-like) improved TM's long-term play.
- **MC rollouts depend on engine speed:** pmariglia's 30-turn capped rollouts lost 80-90% to an immediate eval, because poke-engine generates all outcomes and is slow for rollouts. On baskuit's fast libpkmn, MC rollouts were the eval to beat.
- **Root-ISMCTS across information states:** sampling a new determinization every iteration fixed a specific endgame but made per-world search shallower, and couldn't be made to work (pmariglia, 2025-06-20). Info-set sampling in randbats also didn't help (2024-12).
- **Determinization biases:** MCTS biases toward faster wins, and averaging under-plays low-probability outs (pmariglia).
- **Bandit variants that didn't pay off:** MMD didn't beat Exp3, and an adversary-aware Exp3 tweak failed. MMD-style data generation is impractical (n·l inferences per sample vs n for AlphaZero).
- **Policy and quantization:** Exp3 with policy-weighted noise was "destroyed", and PUCT was below plain UCB with a weak policy (2025-08). Quantized nets were abandoned because precision loss is painful and full precision is fast enough (2025-08-08).
- **Training-run problems:** the best checkpoint was the earliest one (step 500), fixed with a lower LR (1e-5) and batch 8k; nets were likely too deep. The NN's turn-1 policy has far lower entropy than MCTS (0.81/0.15).
- **Hidden-information and data bugs:**
  - The hidden-duration leaks in self-play data (idea 7).
  - The Python/C++ parameter and encoding mismatch (idea 10).
  - The early-stop eval bias (idea 9).
  - Benchmarks run in power-saver mode.
  - A UCB init of visits=1 collapsed onto the first action.
- **Endless games:** data generation froze in a Ghost vs Normal-only Struggle loop that ran to turn 999. Add an endless-battle check and drop overlong games, which otherwise dominate the sample count (2025-09-13).
- **Team-builder data:** "garbage" early on (Machop wins). Self-made opponents don't punish bad sets, and turn-1 search rewards miss long-term win conditions.
- **PS determinism and protocol pitfalls:**
  - Gender is assigned with Math.random, so a fixed seed doesn't reproduce games.
  - PS changed its RNG on 2025-01-12.
  - PR 11105 changed `|request|` ordering, so buffer whole chunks and never parse line by line.
  - PS now rewrites input logs for partial-trapping move choice.
  - @pkmn/client's battle.update doesn't fill in teraType.
  - Exact rational transition probabilities overflow u128 even in Gen 1, so use floats.
- **Diminishing returns:** deeper search gave suspiciously small gains (51% at 2 s vs 4 s). Shared-tree multithreading is unnecessary in singles, because the tree stabilizes; "maybe in doubles".

## Debates and disagreements
- **Exp3 vs UCB:**
  - pmariglia: UCT gives more iterations (3.41M vs 2.51M) and is fixed with 10% random sampling.
  - baskuit, at first: UCB is slower (sqrt/log), and Exp3 has the guarantees.
  - baskuit, later (2025-08-03): "UCB is empirically stronger than Exp3".
- **Iterations vs eval quality:** Mingu says iterations win. baskuit shows that NN evals win at equal time, once they're cheap and bug-free.
- **MCTS vs minimax and hybrid endgames:** Mingu proposes switching to minimax in low-branching endgames. pmariglia's MCTS wins about 65% vs his minimax.
- **Q vs Z value targets, and sampling vs argmax in self-play:**
  - baskuit: blend Q with Z, and self-play should sample NE strategies.
  - Mingu: Z teaches risk avoidance, and sampling hurt.
- **Aggregating determinizations:** pmariglia's normalized visit averaging (simple and effective) vs open-cover's max-min "alpha" (plays for outs, unvalidated).
- **Team building:** RL policy gradient over build actions (open-cover) vs statistics and regression on matchup estimation (HSahovic).
- **Data fairness:** pre would disallow exact set lookup from PS server logs (unfair vs humans) but accepts opening books, tablebases and compressed learning.
- **Credibility of PokéChamp's claim** of a 3M-game, 500k "high-Elo" dataset: pre doubts it, since public replays are scraped and "high Elo" means over 1000.
- **Stockfish Discord's advice to baskuit:** skip RL and train once on more than 500M curated positions labelled by the previous net. baskuit continued with an AlphaZero-style loop.
- **Compile-time team specialization:** baskuit and obi are for it; pre is against, since opponents vary.

## Resources mentioned
- Simultaneous-move MCTS paper (Tak/Lanctot/Winands): https://dke.maastrichtuniversity.nl/m.winands/documents/wcg13-smmcts.pdf (pmariglia and baskuit, 2024-12-16)
- GameAIPro 3, chapter 28, "Pitfalls and Solutions When Using MCTS for Strategy and Tactical Games": https://www.gameaipro.com/GameAIPro3/GameAIPro3_Chapter28_Pitfalls_and_Solutions_When_Using_Monte_Carlo_Tree_Search_for_Strategy_and_Tactical_Games.pdf (pmariglia, 2025-07-26)
- Foul Play write-up: https://pmariglia.github.io/posts/foul-play/ (pmariglia, 2025-07-05)
- Foul Play Smogon thread: https://www.smogon.com/forums/threads/re-introducing-foul-play-a-competitive-pokemon-battle-bot.3767378/ (pmariglia, 2025-07-05)
- Foul Play search aggregation code: https://github.com/pmariglia/foul-play/blob/1773260459ab78206db9bf00cddc13c5f817439d/fp/search/main.py#L24-L52 (pmariglia, 2025-09-20)
- open-cover "alpha" robust aggregation: https://github.com/open-cover/alpha (open-cover, 2025-09-21)
- oak (gen 1 MCTS/NNUE, self-play, train.py, team builder): https://github.com/baskuit/oak (baskuit, 2024-12); release 0.1.0: https://github.com/lab-oak/oak/tree/0.1.0 (open-cover, 2025-09-10)
- Algorithmic Pokémon teambuilding: https://sahovic.fr/algorithmic-pokemon-teambuilding.html (HSahovic, 2025-08-19)
- Metamon (offline RL from replays; MetamonII about 76% GXE in Gen 1 OU): arXiv 2504.04395, https://metamon.tech (2025-04; pmariglia, 2025-09-10)
- PokéAgent Challenge, NeurIPS (track 1 battling): https://pokeagent.github.io/ (pmariglia, 2025-09-10); Jake Grigsby talk at the hackathon: https://www.youtube.com/live/CaXM2hr_n2A (Ansel, 2025-09-12)
- PokéChamp (LLM agent): arXiv 2503.04094 (2025-03)
- arXiv 2502.08938 (baskuit, 2025-02-23)
- CEUR papers using pkmn engine work: https://ceur-ws.org/Vol-3926/paper2.pdf and https://ceur-ws.org/Vol-3926/paper3.pdf (2025-03)
- Lee & Togelius 2017, Showdown AI competition: http://julian.togelius.com/Lee2017Showdown.pdf (2025-01)
- Stockfish NNUE / bullet trainer docs: https://github.com/jw1912/bullet/blob/main/docs/1-basics.md#stockfish-network-architectures (baskuit, 2025-06-10)
- lrslib (exact matrix-game solver): https://www-cgrl.cs.mcgill.ca/~avis/C/lrs.html (baskuit, 2025-07-01)
- EliteFurretAI battle_iterator (doubles Eject Button / Red Card / Eject Pack ordering; fuzz testing): https://github.com/caymansimpson/EliteFurretAI/blob/main/src/elitefurretai/model_utils/battle_iterator.py (kman, 2025-07-03)
- "A new kind of usage stats" (conditional usage stats): https://www.smogon.com/forums/threads/a-new-kind-of-usage-stats.3694691/ (pmariglia/obi, 2025-01-28)
- Smogon stats (chaos JSON) and @pkmn/stats; per-regulation VGC stats need the raw files via the `smogon` package (stalruth, Tbolt, pre, 2025-07-28 and 08-05)
- pkmn/randbats (set data for sampling): via Mingu, 2024-12-26
- PS protocol verifier: https://github.com/pkmn/ps/blob/main/protocol/src/verifier/index.ts (pre, 2025-05)
- pkmn engine design notes (why PS is slow for search): https://github.com/pkmn/engine/blob/main/docs/DESIGN.md (pre, 2025-06)
- pkmn calc/chance transition enumeration pseudocode: https://gist.github.com/scheibo/68dabaac2f0e866c5302e5be69e20678 (pre, 2024-12)
- battler (Rust PS-port engine, gens 1-3): https://github.com/jackson-nestelroad/battler (2025-05)
- optimal-pkmn-battler (Zig gen 1 beam search): https://github.com/Siddapa/optimal-pkmn-battler (siddappa, 2024-12)
- taylorhansen/pokemonshowdown-ai (pre, 2025-01); Mingu says it beats max-damage less than half the time
- PS RNG change thread: https://www.smogon.com/forums/threads/on-rng.3758023/ (2025-01)
- pkmn.ai glossary: https://pkmn.ai/terms (pre, 2024-12)
