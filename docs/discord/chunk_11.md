# Chunk 11: 2025-09-22 to 2026-06-09

The channel was dominated by search under hidden information: open-cover (Oak, RBY) and pmariglia (Foul Play / poke-engine) argued for months over argmax-of-averaged-visits versus Nash / Bayes-Nash selection over determinizations, and ran many SPRT experiments on both. Alongside that there was a lot of engine and search-speed work (multithreaded MCTS with virtual loss, progressive widening for doubles, transposition tables), Oak's RL pipeline (playout-cap randomization, early resignation, EMA weights, replay-ratio limits), Costa's Metamon-based RBY league RL with Ataraxos-style KL damping, and team and set prediction from usage stats. Toward the end, open-cover put Oak on the PokeAgent (PAC) ladder and hit protocol-parsing desyncs. Searching the whole chunk finds no messages from MildThings or nessiedev.

## Ideas

### 1. Solve the true Bayes-Nash game in which each opponent world gets its own strategy, rather than one strategy against the world-averaged matrix
- **Who / when:** open-cover (2025-09-22; 2026-01-02; 2026-01-15 to 01-20; a 2×2 Bayes-game demo on 2026-05-27); pmariglia's tests on 2026-01-17/18; Mingu (2025-09-25).
- **Idea:** Averaging visits or matrices across determinizations implicitly gives the opponent no knowledge of its own set. A move that is catastrophic in only some worlds can therefore win the average. The opponent knows its own type and best-responds per world. The right concept is Bayesian Nash equilibrium.
  - The exact Harsanyi matrix is 9^(m+n) and too big (gambit failed).
  - open-cover instead keeps one logit vector per type and runs NeuRD/Hedge updates. Each update's advantage is computed from the 9×9 matrix of each type pair.
  - Settings: no learning-rate decay, return the *average* policy, 1k–10k iterations.
- **Evidence:**
  - Exploitability below 0.01 for 1×8 types with 9 actions. 100 games of 4×4 types with 13 actions solved in 7.5 s (numba gave 8x).
  - On toy games, mean exploitability was 0.003 versus 0.054 for UCB-weighted argmax. The gain is a tail effect: rare, but large when it matters.
  - Mingu's alternatives: joint move-pair stats, minimax over the joint matrix, and aggregating only the worst-case worlds.
- **Fit for ppokemon-rl:** probably already has; check the details. Confirm that the RM+ solve gives the opponent a strategy per world and conditions ours only on what we know, rather than solving one K×K matrix averaged over worlds. Impact H if it doesn't; effort L–M. This is the main way OTS spread uncertainty and CTS set uncertainty should affect move choice.
- **Links:** github.com/open-cover/alpha (neurd.py), github.com/open-cover/bayes-nash; poke-engine/foul-play `matrices` and bayes-nash branches.

### 2. Nash selection pays off only with calibrated win-probability values and well-estimated entries; don't sample low-probability actions
- **Who / when:** pmariglia (2026-01-17/18); open-cover's diagnosis (2026-01-31); MatrixUCB work (2026-01-02 to 01-31).
- **Idea:**
  - pmariglia's Bayes-Nash Foul Play lost its SPRTs, and the losses came from sampling low-probability actions.
  - open-cover's diagnosis: poke-engine leaf scores are sigmoid(leaf−root) heuristics, not win probabilities, so matrices built from them have little strategic meaning.
  - Matrix entries must also be explored enough. Leaving an entry unvisited or filling in a default breaks the solve. open-cover forced every joint pair to get n visits (256–1024), or spent the last 5–20% of the budget on uniform pair coverage.
- **Evidence:**
  - Foul Play BN went 21-39 (Mac) and 22-29 (laptop), using 8 worlds at 2 s, a 5% minimum action probability and 10k iterations.
  - With nets, Nash beat argmax about 2:1 at 1–4 s and scored about 7/8 against Foul Play at 8 s.
  - Results were mixed at first, and bug fixes mattered.
- **Fit for ppokemon-rl:** already has value calibration from MC rollouts, and its K×K matrices are fully evaluated. Extends this with a check that calibration holds on the K×K entries the solver actually sees, and with purification or a probability floor before sampling. Impact M–H; effort L.
- **Links:** foul-play `compare/main...matrices`; MatrixUCB paper (mentioned).

### 3. Exploitability-gated selection and a built-in search-quality metric
- **Who / when:** open-cover (2026-01-20 compromise; `--search-again-prob`, 2026-01-31).
- **Idea:**
  - Use the cheap argmax/pure strategy by default. Switch to the mixed Bayes-Nash strategy only when the argmax strategy's worst-case exploitability across type pairs exceeds a threshold.
  - To measure search quality without full games: on a random fraction of positions, re-search 4–8x deeper. Then compute how exploitable the fast search's strategy is on the deeper matrix.
- **Evidence:** Design proposals backed by toy-game numbers; no ladder result.
- **Fit for ppokemon-rl:** new. A cheap way to tune K, the number of worlds, RM+ iterations and depth-2 triggers against a ground truth. Impact M; effort L.
- **Links:** github.com/lab-oak/oak.

### 4. A regression suite of "catastrophic in some worlds" positions
- **Who / when:** Mingu (2025-09-25: Kingambit Swords Dance versus a possible Low Kick); pmariglia (2026-01-02: Diancie Spikes versus a possible Iron Head, where 7 of 12 sampled states had it and argmax still chose Spikes); the 80/20 endgame (2026-05-06: Parasect Swords Dance versus a possible Ice Beam).
- **Idea:** Keep hand-built positions where the right move depends on guarding against a minority world. Assert that the search avoids the blunder. pmariglia found visit counts in the 80/20 case weren't even close, even after raising exploration.
- **Evidence:** These were the recurring examples that motivated ideas 1 and 2.
- **Fit for ppokemon-rl:** new. Doubles analogues include a possible Sucker Punch or priority move, a Wide Guard read, a Focus Sash, a possible Tailwind, and a possible Trick Room under CTS. Impact M; effort L.
- **Links:** none.

### 5. Update set beliefs with how likely each world makes the opponent's observed action
- **Who / when:** obi and open-cover (2025-09-24); pmariglia agreed it is easy given per-world policies.
- **Idea:**
  - Multiply each world's weight by the probability that the opponent, holding that set, would have made the observed choice. For example: if they had Earthquake, they would have used it.
  - obi proposed two levels: infer the opponent's strategy, which updates the team estimate, which updates the strategy again.
  - obi also wanted predicted opponent actions to be distributions, not a single most-likely move.
- **Evidence:** Proposal. Damage-roll likelihood for set inference, by contrast, was judged of limited value (see pitfalls).
- **Fit for ppokemon-rl:** extends the Bayesian spread/item belief tracker and the CTS belief heads. Run the policy net once per hypothesis (batched) and use P(observed joint action | world) as the likelihood. Impact M–H; effort M.
- **Links:** Smogon thread "a new kind of usage stats" (obi).

### 6. RL-loop hygiene from Oak: playout-cap randomization, early resignation, EMA weights, a replay-ratio cap, plateau checks
- **Who / when:** open-cover (2025-12-17 to 2026-06-04).
- **Idea:**
  - **Playout-cap randomization:** run a full search (2k–8k iterations) on about 1/8 of moves and a fast search on the rest (probability .875–.935). Only full-search moves become policy targets.
  - **Early resignation** (`--resign-value`): without it, training frames are dominated by blowout endgames.
  - **EMA weights:** the EMA of the net was much stronger than the live net.
  - **Replay ratio:** about 30 is the practical ceiling. A net trained at 1.5–2x that ratio produced extreme values (near 0 or 1), apparently from memorization. Halving search iterations to raise worker throughput improved learning.
  - **Plateau:** a 500-step net beat 1000–4000-step nets at short time controls.
- **Evidence:** RL rose from 1064 to 1272 Elo on the ladder within 1000 steps (under an hour) and beat the nets trained on MC data. Batch 2048–8192, lr 1e-4 to 1e-2.
- **Fit for ppokemon-rl:** extends expert iteration and PPO self-play. Playout-cap randomization plus resignation are cheap wins for search distillation. Track samples consumed per sample generated, and evaluate the EMA weights. Calibrate the resignation threshold with a no-resign holdout so value calibration isn't biased. Impact H; effort L.
- **Links:** github.com/lab-oak/oak (`oak-lab` on PyPI), `rl` and `generate` flags.

### 7. Paired mirror-match evaluation with SPRT, small team pools and decision-diff review
- **Who / when:** pmariglia and open-cover (2025-12-26 to 2026-01-30).
- **Idea:**
  - Play every matchup twice with the teams swapped, and count each pair as one game for SPRT, as chess engine testing does. Bounds ±2.944 (stop at 95% for +15 Elo versus ≤0).
  - Use a small team pool to cut matchup variance, and build feature-specific team banks (5 teams that use a feature, 5 that don't).
  - Watch value trends over mirror games instead of waiting for results.
  - Re-run search on logged ladder states and diff the decisions by hand.
- **Evidence:**
  - Before paired evaluation, self-play went 450-450 → 677-623 → 845-829: the lead kept moving with no clear winner. With mirror matches, both saw variance drop sharply, though open-cover still found them volatile.
  - A threaded-search change that tied in self-play differed on fewer than 10% of decisions when reviewed by hand.
- **Fit for ppokemon-rl:** extends the benchmark suite (random, max-base-power, heuristic, poke-env, Foul Play). Impact H; effort L.
- **Links:** OpenBench (mentioned by pmariglia).

### 8. Progressive widening and policy priors against the doubles branching factor
- **Who / when:** pmariglia (2025-09-30; 2026-05-22); open-cover (2025-09-30).
- **Idea:** In singles, misplays caused by search depth had become rare. In doubles they happened all the time because of branching. Progressive widening, which admits joint actions gradually by prior or heuristic order, gave about 60% self-play wins at 2–5 s. open-cover argued that, as in Go, the policy prior (PUCB) is the key to tame branching.
- **Evidence:** 60% self-play winrate. Doubles is "starving for iterations".
- **Fit for ppokemon-rl:** extends double oracle, which already grows the support, and the selective depth-2 endgames. Use the policy head to order and admit actions at depth 2, and to seed the K candidates. Impact M; effort M.
- **Links:** poke-engine doubles fork.

### 9. Team and set prediction from usage stats, conditioned on what was observed at lead
- **Who / when:** pre, pmariglia, open-cover (2026-06-04); open-cover's team-pool predictor (2026-01-18, 2026-05-23); obi (2025-10-28).
- **Idea:**
  - **Set lookups:** sample unrevealed sets from usage and teammate stats. pmariglia matches full sets per Pokémon, not whole teams, because ladder players tweak copied teams.
  - **Lead conditioning:** obi's insight was to use lead statistics to adjust beliefs once a Pokémon is seen *not* leading. Many Pokémon are used mostly as leads, so seeing a different lead sharply lowers their odds in the back.
  - **Joint constraints:** add rules such as certain moves never appearing with a Choice item, with exceptions for Trick or Switcheroo.
  - **Team pool:** open-cover bitset-matched a team pool sorted by Elo, with a softmax weighting in which the last team was about 0.01x as likely as the top one.
  - **Usage weighting:** obi weights usage by player strength.
- **Evidence:** pmariglia says Smogon stats alone get 80% of the way. open-cover's 1.5k-team pool missed off-meta sets and crashed, and he moved to 205k teams.
- **Fit for ppokemon-rl:** extends the CTS priors and belief heads. In VGC, team preview shows all six species, so the analogue is inferring the back two from the lead pair and bring-4 statistics, plus item and move joint constraints under CTS. Impact M–H; effort M.
- **Links:** smogon.com/stats/…/chaos/*.json; github.com/pkmn/smogon `data/stats/*.json` (merges the 5 reports, including leads); pkmn/stats `display.ts`.

### 10. Test client-state reconstruction against the engine's true state
- **Who / when:** open-cover, pre, pmariglia (2026-06-04 to 06-09).
- **Idea:**
  - Roll out random battles with protocol logs enabled. After each message, compare the public state rebuilt from the logs with the true engine state on every field that is known, and tally the reasons for each mismatch.
  - pre and pmariglia: you need two representations, a client state with unknowns and the server state.
  - Counters are the hard part: toxic counter, sleep turns, binding, charging and rage. The cartridge and Showdown count some of these differently, so match whatever the search engine uses.
- **Evidence:** open-cover found his ladder MCTS had been searching "garbage states". Only 40% of random battles ran to the end without a desync. The toxic counter was the top failure (20 cases).
- **Fit for ppokemon-rl:** new if any benchmark or ladder play goes through the Showdown protocol (poke-env, Foul Play). Because ppokemon matches Showdown, the engine can serve as the oracle for a property test. Impact H for benchmark validity; effort M.
- **Links:** foul-play `fp/battle.py`.

### 11. Fine-tuning that preserves plasticity, and per-team specialization
- **Who / when:** Jake Grigsby and Costa (2026-05-28/29).
- **Idea:**
  - Start fine-tuning from the earliest checkpoint where performance plateaus against the strongest baselines. Later checkpoints drift and lose plasticity (dead or ignored activations).
  - Move gradually from the original data to the new data.
  - Use conservative advantage weighting, which acts as an implicit KL penalty toward the dataset, and EMA weights with periodic resets.
  - Costa wants an adapter-like quick tune per team on a strong base model, run in the conservative Ataraxos regime.
- **Evidence:** Jake reports mixed results, and expects fine-tuning to one team to give a nice boost. Costa's baseline mixes 100k synthetic games.
- **Fit for ppokemon-rl:** new. Specialize the base policy to Jeremiah's tournament team or teams before an event. Impact M–H; effort M.
- **Links:** Metamon fine-tuning gin (UT-Austin-RPL/metamon).

### 12. KL-damped league self-play (Ataraxos-style) to prevent collapse
- **Who / when:** Costa (2025-12-17/21; 2026-01-07).
- **Idea:** Run a Nash-style league of past iterations plus exploiters, and add a KL penalty toward the previous iterate. Costa runs about 200k self-play battles per iteration.
- **Evidence:** Costa's first self-play runs without the KL penalty collapsed. With it, training was stable. His "epoch 0 collapse" later turned out to be an evaluation bug.
- **Fit for ppokemon-rl:** extends the PFSP/exploiter league. Add a magnet or previous-iterate KL term to PPO. Impact M; effort L.
- **Links:** arXiv 2511.07312 (Ataraxos); arXiv 2504.04395 / metamon.tech.

### 13. "Mirror searches": model the opponent's uncertainty about *our* sets, which makes bluffing possible
- **Who / when:** open-cover (2026-01-02, 2026-05-21, 2026-06-04).
- **Idea:** Foul Play's search assumes the opponent knows our sets, so it never bluffs. When building the opponent's side, sample our hidden info from what the opponent can infer from public signals. open-cover says his Bayes-Nash bot "can bluff" because of this.
- **Evidence:** Conceptual, plus open-cover's anecdotes from the RBY ladder.
- **Fit for ppokemon-rl:** extends CTS masking. Under CTS, give the opponent's side of each world a belief over our items and moves rather than the truth. Impact M; effort M–H.
- **Links:** github.com/open-cover/bayes-nash.

### 14. Cheaper chance handling for depth-2 lines
- **Who / when:** pmariglia (2026-01; 2026-06-04); open-cover (2026-06-04); xh (2026-05-08).
- **Idea:**
  - **Damage rolls:** use the average roll unless a knockout is possible, then branch on kill versus no kill (Foul Play). Alternatively, clamp rolls to low, mid and high at the root and use only mid deeper (Oak).
  - **Secondary effects:** prune those that cannot matter, such as a Sp. Atk drop on a pure physical attacker. Keep them when Defiant or Competitive could trigger.
  - **Endgames:** don't truncate to average damage blindly. That truncation missed an 18% survival line, so give endgames compute dynamically.
- **Evidence:** pmariglia: doubles needs "a very long list" of cuts. xh's endgame example.
- **Fit for ppokemon-rl:** extends the selective depth-2 endgames and common random numbers. Impact M; effort M.
- **Links:** poke-engine.

### 15. Train the policy toward low exploitability, not just toward the search policy
- **Who / when:** open-cover (2026-05-11; imperfect-information RL ideas from 2026-01).
- **Idea:** Store the root's empirical matrix with each training sample. Train the policy to reduce its exploitability on that matrix (for example with replicator dynamics or NeuRD) instead of cross-entropy toward visit counts. More broadly: imperfect-information RL at about 4x the cost of perfect-information RL, via depth-1 GT-CFR, meaning Bayes-Nash over matrices filled by perfect-information search.
- **Evidence:** Proposal only.
- **Fit for ppokemon-rl:** extends search-policy distillation, since the K×K matrices already exist. Impact M; effort M.
- **Links:** arXiv 2506.01242 (search in imperfect-information games); Update Equivalence Framework paper.

### 16. Tune search hyperparameters at tiny time controls with an evolutionary Elo pool
- **Who / when:** open-cover (`evo`, 2026-04-13 to 04-30); PUCB and UCB findings (2026-01-02, 2026-06-04); pmariglia's UCB c tests (2026-01-11).
- **Idea:**
  - Take the top agents in an Elo pool, perturb one feature at a time, and keep the winners. Rankings at 32 ms matched rankings at 1000 ms.
  - **Winners:** PUCB, a low c, and argmax or Nash selection.
  - **Initialization tweak:** start unvisited children at value 0.5 with one virtual visit instead of forcing a visit to each. This went 7-0 at 10 s and tied at 3 s.
  - **UCB versus Exp3:** (P)UCB was stronger than (P)Exp3 even with nets and many iterations, because UCB is greedier. Exp3 with an advantage baseline still lowered exploitability (.06 → .029, +25 Elo).
  - **pmariglia:** cutting c from 2.0 to 0.5 won its SPRT at 250 ms (1160-1044), but he worries it makes search erratic.
- **Evidence:** As listed.
- **Fit for ppokemon-rl:** new as a tuning method for K, the number of worlds, RM+ iterations, PiKL λ and double-oracle limits. Impact M; effort L.
- **Links:** github.com/open-cover/exp3; github.com/lab-oak/oak.

### 17. Network tricks: cached per-entity embeddings, permutation invariance, more HP signal
- **Who / when:** open-cover (2026-01-05 to 2026-05-04).
- **Idea:**
  - **Caching:** per-slot embeddings for active and bench Pokémon are cached and reused across search, feeding a small trunk.
  - **Bench pooling:** sum the bench embeddings for permutation invariance, or use shuffle plus side-swap augmentation with the score flipped.
  - **Shared side layers:** about 40% fewer FLOPs.
  - **Removing the ReLU after the embeddings** helped (13-0-4).
  - **HP was underweighted** at 12 of 784 dimensions. Scaling embeddings by HP failed, so the plan became a small "fat HP embedding" net.
  - **Sparse inputs** in column-major layout cut runtime by 25%.
- **Evidence:** As listed. The bugs found along the way (party HP always 0, Python/C++ encoding mismatch, a double sigmoid) are worth checking for in any pipeline.
- **Fit for ppokemon-rl:** extends the LET. Cache entity embeddings across worlds and joint actions, recomputing only entities that changed. Check how much HP features drive the output. Impact M; effort M.
- **Links:** github.com/lab-oak/oak.

### 18. A live search debugger: color-coded value matrix, per-world strategies, manual override
- **Who / when:** open-cover (2026-05-30 to 06-03); Costa (2026-05-28); pmariglia (2026-06-03/04).
- **Idea:**
  - **open-cover:** a live view of the empirical joint-action value matrix with color coding, so pure equilibria are visible from the indifference pattern. It also shows the different policy types, has turn-history navigation and a manual-action override, and lets you change search settings mid-game.
  - **Costa:** a Gradio viewer synced to evaluation steps for comparing policies.
  - **pmariglia:** a static-site replay reviewer with poke-engine compiled to WASM.
- **Evidence:** open-cover used it to spot that his RL net was too deterministic, always spamming one move in the mirror.
- **Fit for ppokemon-rl:** new tooling for debugging the K×K solve, the beliefs and the CTS masking. Impact M; effort L–M.
- **Links:** none public.

### 19. Shared-tree multithreaded search with virtual loss
- **Who / when:** xh (2026-05-07); pmariglia merged it with dashmap.
- **Idea:** This is the KataGo approach. Memory grew 2.3x and was cut back to 1.3–1.4x. A global child hashmap instead of per-node maps saved 20% memory, and `Arc<[Node]>` saved 10% or more. In doubles the gain is much larger because it is short on iterations. Threads versus extra determinizations is a trade-off (see debates).
- **Evidence:** 2.9x, 4.6x and 6.23x speedups at 4, 8 and 16 threads. A 25 s, 4-thread doubles search used about 12 GB.
- **Fit for ppokemon-rl:** relevant only to CPU-bound parts such as depth-2 endgames and MC rollouts for calibration. Must stay off CPUs 10-11 on tower. Impact L–M; effort M–H.
- **Links:** KataGo GraphSearch.md and its MCTS code; poke-engine threaded-search branch.

### 20. Teambuilding by RL or by usage-weighted simulation
- **Who / when:** open-cover (2025-12-21/22, 2026-01-18, 2026-02-28); SpeedySebas (2026-01-20); pmariglia (2025-09-22, team preview).
- **Idea:**
  - **open-cover's team-choice learning:**
    - NeuRD with DeepNash logit clipping learned sensible species choices.
    - Plain policy gradient could not even learn to prefer fully evolved Pokémon.
    - Also suggested: Hedge over the team pool instead of uniform sampling, and Q-learning on sub-teams.
  - **SpeedySebas** simulated millions of battles weighted by ladder usage and reached #1 on a niche ladder. The search found non-obvious tweaks, such as minimum attacking stats on Chansey to reduce confusion damage.
  - **pmariglia:** search helps at team preview, but the 90 s limit needs something faster.
- **Evidence:** As listed.
- **Fit for ppokemon-rl:** extends the RC team pool and the Nessie-style mutations. Score mutations against a usage-weighted opponent field, and treat bring-4 selection as a learned or searched choice. Impact M; effort M.
- **Links:** none.

### 21. Ensembles, curated teams and data scale
- **Who / when:** Costa (2025-12-18, 2026-01-07, 2026-05-27/28); Jake Grigsby.
- **Idea:**
  - A Metamon ensemble reached #1 on the Gen 1 OU ladder.
  - About 500 teams curated by top players beat Metamon's own team sets.
  - Costa's "bitter lesson": Metamon's simple training on 7M replays beat his more elaborate approach on about 1M.
  - A 200M-parameter model trained on PAC data beat the public models.
- **Evidence:** As listed.
- **Fit for ppokemon-rl:** low to medium. Try an ensemble of league checkpoints for the value used in search. Impact L–M; effort L.
- **Links:** metamon.tech.

### 22. Time management and latency budgets
- **Who / when:** pmariglia and open-cover (2026-01-13 to 02-04, 2026-06-04).
- **Idea:**
  - Shared-root threaded search makes it possible to stop early when one move dominates.
  - Budget for belief and team-prediction latency, not just search time. open-cover timed out on a 3 s-per-turn ladder because team prediction in Python was slow.
  - Randomize think time; bot detectors use move timing.
- **Evidence:** PAC ladder timeouts.
- **Fit for ppokemon-rl:** new, for Champions-style turn timers. Impact L–M; effort L.
- **Links:** battling.pokeagentchallenge.com/ladder.

### 23. Features for modeling human opponents
- **Who / when:** obi (2025-10-28/30); vjeux and lighthouse64 (2026-04-28).
- **Idea:**
  - obi predicted human choices from logs using available actions, matchups and HP buckets. Accuracy kept improving up to 9 buckets. Net HP was the single best predictor, but it almost never predicts switches.
  - The new Showdown client's HP-bar rounding and animation can leak exact HP at some thresholds.
- **Evidence:** As listed.
- **Fit for ppokemon-rl:** low. HP-bucket features for an opponent model of humans, and any display-rounding information for the spread-belief tracker. Impact L; effort L.
- **Links:** obi's Technical Machine.

## Negative results and pitfalls
- **Bayes-Nash on heuristic values lost:** Foul Play BN went 21-39 and 22-29, and throws came from sampling low-probability actions. Uncalibrated values make Nash worse than argmax.
- **Weighting worlds didn't help:** weighting by the opponent's average score ("killer move" worlds) was slightly weaker by SPRT (278-334). Weighting by a move's variance across worlds was bad head-to-head.
- **Shared-root threaded search** tied self-play (484-459), changed fewer than 10% of decisions, and converges to visit-combining; pmariglia called it "trash". It is still useful for time management.
- **Transposition tables:** open-cover's Zobrist table with HP buckets lost about 2:1 despite twice the depth, with mixed results later. pmariglia found that more than 50% of visits were duplicates once PP is ignored.
- **Other search failures:**
  - Beta-sampled matrices were worse (2026-03-08).
  - lrsnash is very slow on near-uniform matrices.
  - Scoring losing terminals as "unresolved" picked wrong actions.
  - Truncating rolls to average damage at depth missed an 18% survival line.
  - Damage-roll likelihood (Irwin-Hall sums) for set inference: consensus was limited value.
- **Search value scale:** MCTS with sigmoid(leaf−root) values is biased toward faster wins under time limits.
- **Training failures:**
  - Scaling embeddings by HP was a bust.
  - Plain policy gradient failed at teambuilding.
  - Critic-uncertainty advantage weighting helped only marginally (Costa).
  - Replay ratio above about 30 gave extreme, memorized values.
  - Late checkpoints lose plasticity for fine-tuning.
- **Apparent results that were really bugs:**
  - Costa's "epoch 0 collapse" was an evaluation-script bug.
  - UCB beating PUCB with the same net signaled a bug.
  - Oak's bugs: party HP 0, Python/C++ encoding mismatch, double sigmoid.
- **Unfair baselines:** a search bot's margin over a baseline depends on the baseline's UCB variant (4:1 versus 1.5:1). Tune baselines fairly.
- **Contaminated self-play:** Foul Play's "remember team comps" makes self-play meaningless (over 70%) because it effectively knows the opponent's team.
- **Deterministic play is exploitable:** open-cover's RL net with Bayes-Nash selection always spammed the same move in the mirror, and a human could read it.
- **Unreliable ladders:** results vary week to week. PAC uses Elo-based matchmaking, so early win rates are inflated by heuristic bots; get about 500 games for a rating, then iterate on a new username.
- **Protocol-parsing desyncs** silently corrupt search input; only 40% of random battles parsed cleanly. Sleep and toxic counter conventions differ between the cartridge and Showdown.
- **Champions is a ground-up engine rewrite** with small mechanic differences, for example Own Tempo curing confusion on switch-in. Showdown's Champions mod may lag or differ from the cartridge, so "bug-for-bug with Showdown" is not the same as "matches Champions".
- **VGC usage stats were lost** in pkmn/stats for some regulations (Reg F, G and H) because of format renaming.
- **Precomputed 1v1 tables** were considered weak by open-cover; pre thought 1vN is already close to a leaf.
- **Replay-based policies:** open-cover argued that replays (move chosen only) are too little data to learn a search policy.

## Debates and disagreements
- **Argmax over averaged visits versus Nash / Bayes-Nash:**
  - open-cover: you need the matrix structure, otherwise nothing models the opponent's best response.
  - pmariglia: argmax wins in practice, and his SPRTs back him so far.
  - Resolution offered: Nash needs calibrated values and full matrix coverage, and the gains are tail events. "Agent non-linearity": net+argmax beats Foul Play 2:1 and ties net+Nash, yet net+Nash beats Foul Play about 7/8.
- **UCB versus Exp3:** theory favors Exp3 for simultaneous moves (FullCrimp cited the SM-MCTS Goofspiel paper). open-cover found (P)UCB stronger in practice, even though Exp3 gives lower exploitability.
- **Threads for more determinizations versus more iterations per tree:** open-cover favored more worlds. pmariglia said doubles is limited by iterations.
- **Team lookups versus a statistical predictor:**
  - pre: unknowns and prediction are where the fun is, randbats and full team pools are an artificial simplification, and usage stats (possibly obi's joint-distribution stats) are the way.
  - pmariglia: per-Pokémon set lookups plus usage stats; full-team lookups are bad on a ladder of tweaked copies.
  - open-cover: big team lists are easier but cost compute.
- **One battle struct or two:** pre and pmariglia say you need separate client and server representations. open-cover uses libpkmn's struct for both in Gen 1. pre: that won't scale to EVs, items and abilities.
- **Is randbats the right testbed?** pmariglia says yes because there are fewer unknowns. pre disagrees.
- **GPU agents on 24/7 ladders:** pre says GPU cost favors time-limited tournaments over continuous ladders. Jake (PokeAgent) agrees a scheduled event may be better.

## Resources mentioned
- **Papers:**
  - arXiv 2511.07312 (Ataraxos, Stratego).
  - arXiv 2506.01242 (search in imperfect-information games; GT-CFR).
  - arXiv 2103.04931 (MCTS survey).
  - arXiv 2603.15563 (PokeAgent).
  - arXiv 2504.04395 / metamon.tech.
  - arXiv 2603.12145 (PokeJAX, GPU Showdown; code unreleased, met with skepticism).
  - SM-MCTS Goofspiel paper (dke.maastrichtuniversity.nl/m.winands/documents/wcg13-smmcts.pdf).
  - MatrixUCB.
  - The Update Equivalence Framework.
  - Work re-evaluating policy gradient for imperfect-information games (tuned PPO competitive).
  - ReBeL.
  - DeepNash logit clipping.
- **Code:**
  - Search and RL: github.com/open-cover/alpha, /exp3 and /bayes-nash; github.com/lab-oak/oak (`oak-lab`); pmariglia/foul-play (`matrices` and bayes-nash branches, `fp/battle.py`); pmariglia/poke-engine (threaded search, Zobrist and doubles branches); github.com/Nebraskinator/ps-ppo (transformer PPO, about 1900 Elo); UT-Austin-RPL/metamon.
  - Engines and references: vjeux/pokemon-showdown-rs (Rust port, about 3x faster); pkmn/engine (libpkmn); KataGo GraphSearch.md; sethkarten/awesome-pokemon-papers; sethkarten/pokepy-engine; pkmn.ai/projects.
- **Data:**
  - smogon.com/stats `moveset/*.txt` and `chaos/*.json`.
  - github.com/pkmn/smogon `data/stats/*.json` (all reports merged, including leads).
  - Smogon thread "a new kind of usage stats" (obi).
  - data.foulplay.cc teams.json; pkmn randbats sets; pokemonshowdownuserstats.com.
- **Ladders and events:**
  - PokeAgent ladder (battling.pokeagentchallenge.com/ladder): Gen 1, 2, 3, 4 and 9 OU by request, plus a Gen 1 long-timer ladder. VGC is not hosted, and Jake is open to someone else running a VGC ladder.
  - Showdown supports Bo3 and OTS; the Bo1 VGC ladder has OTS opt-in.
  - The Japanese National Championships broadcast used an on-stream move predictor (youtu.be/u-aSYWCrajE).
  - Terastal Crescendo two-Pokémon doubles online competition.
- **Reference points:**
  - Foul Play peaks: about 92% GXE in Gen 9 randbats and 83% in Gen 9 OU. pmariglia won the PokeAgent tournament.
  - Metamon reaches about 80%+ GXE in Gen 1.
  - Ataraxos was evaluated against paid human experts.
