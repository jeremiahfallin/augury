# Chunk 4: 2023-05-13 to 2023-09-25
The channel was mostly two people building infrastructure. pre built the pkmn engine (Gen 1 chance/"transitions" enumeration with damage-roll coalescing, then Gen 2), and designed EPOké, a layered set/stat inference system. Deleted User (GitHub baskuit) built Surskit, renamed Pinyon: a C++ simultaneous-move search library with Exp3/MatrixUCB, exact Nash solvers, stochastic alpha-beta, batched GPU leaf evaluation, an "arena" for evaluating agents, and at the very end a one-file AlphaZero for RBY. Side threads covered usage-stat weighting flaws on Showdown, imperfect-info search (PIMC vs ISMCTS), PS protocol and throughput pitfalls, and team databases. Almost all of it is singles (RBY/GSC). Neither MildThings nor nessiedev appears in this chunk.

## Ideas

### 1. Use the value net at low-probability chance branches in stochastic simultaneous-move alpha-beta
- **Who / when:** Deleted User, 2023-07-14 to 07-21 (doubles solving done and doubles alpha-beta begun 07-21)
- **Idea:** Pokémon chance distributions are lopsided: hit vs miss, no crit vs crit, and so on. A few branches carry most of the probability mass. The rare branches (a lucky crit, a freeze) usually lead to lopsided positions, where a value-net estimate has low variance. So the search expands only the high-mass outcomes and plugs the model's estimate into the rest, while still keeping valid alpha/beta bounds on the parent. The bound expression in the published SMAB paper was wrong; the corrected one prunes more. Iterative deepening, used only to order principal moves, adds further savings.
- **Evidence:** Matrix nodes expanded came to ~0.9× those of vanilla stochastic SMAB, and iterative deepening gave another ~0.9×. No playing-strength numbers were given.
- **Fit for ppokemon-rl:** Extends the selective depth-2 endgames. Impact M, effort M. Depth-2 search in doubles explodes on chance outcomes; expanding only high-mass outcomes and value-netting the tail is a principled way to bound the cost.
- **Links:** none (refers to the SMAB/stochastic alpha-beta paper; no URL given)

### 2. Approximate Nash is enough: leaf noise is attenuated at the root, and coarse payoffs still give near-NE
- **Who / when:** Deleted User, 2023-06-22 to 06-23 (earlier noise experiment in June); pre discussing
- **Idea:** Exact matrix-game solvers are only needed up to a precision of about 1/N. If payoffs are normalised to [0,1] and floored to multiples of 1/N, the NE of the rounded matrix has exploitability under ~1/N on the true matrix. Separately, the NE value of a matrix with noisy entries has a smaller error than the per-entry noise, so value-net error shrinks on the way to the root. The practical upshot is that value-net precision beyond ~0.01–0.02 barely changes the 1-turn equilibrium, and cheap iterative solvers are fine.
- **Evidence:**
  - Rounded payoffs, measured on the original matrix: mean exploitability 0.007 (9×9, N=50), 0.015 (5×5, N=20), 0.026 (4×4, N=10).
  - lrsnash+GMP timings: 4×4 0.2–1 ms; 6×6 2–10 ms; 9×9 10–20 ms.
  - lrsnash vs gambit (µs): 2×2 760 vs 47; 6×6 539 vs 1003; 9×9 14674 vs 46314. lrsnash run time varied with the branch-miss rate.
  - 128-bit arithmetic stayed stable to 9×9 with 100 discretisation levels.
- **Fit for ppokemon-rl:** Already has RM+ matrix solving. Impact M, effort L. This supports cutting RM+ iterations, or spending compute on more determinized worlds or wider K rather than value precision. Exact LP solvers are too slow per node for this use.
- **Links:** none

### 3. Compare search algorithms at equal wall-clock time, not equal iterations (Exp3 vs MatrixUCB)
- **Who / when:** Deleted User, 2023-05-18 to 05-20; pre's critique 05-18; time-budget API 2023-09-10
- **Idea:** MatrixUCB (solves a matrix at every node) reaches much lower exploitability per iteration than Exp3, but each iteration costs ~20× more. Benchmarks must fix the time budget. In actual trajectory play on large random trees, the cheaper bandit won. Pinyon's `run` therefore takes a time budget, and `run_for_iterations` is kept as a secondary method.
- **Evidence:**
  - Exploitability: 0.034 vs 0.249 at 256 iterations and 0.027 vs 0.130 at 4096 (MatrixUCB vs Exp3). Run time ~68 vs ~3.3 units.
  - At comparable time, Exp3 0.13 vs MatrixUCB 0.034.
  - Head-to-head on large trees: Exp3 (gamma 0.1) beat MatrixUCB (c=1) about 60/40.
  - With 1/5 of nodes made alternating (serialized), the two were equal. On fully alternating games MatrixUCB won about 60%.
- **Fit for ppokemon-rl:** Extends the search benchmarks. Impact M, effort L. When tuning K, the number of worlds, RM+ iterations or depth-2 use, compare variants at a fixed ms per decision and measure win rate, not exploitability per iteration.
- **Links:** none

### 4. Arena evaluation: treat agents as actions in a meta-game and let a bandit allocate games; Nash play does not crush weak opponents
- **Who / when:** Deleted User, 2023-06-09 (Fishtest-like goal), 2023-08-14 (results); Elo discussion through August
- **Idea:** Put the agents (search configurations, nets) as actions in a symmetric meta-game. A multithreaded Exp3 search picks pairings, so clearly weak agents stop getting games, and the evaluation can run unattended for weeks like Fishtest. Search hyperparameters can come from "factories" that sample, e.g., Exp3 gamma from a distribution updated by results. Elo is just logistic regression fitted by SGD. Cyclic (rock-paper-scissors) strength breaks one-dimensional Elo.
- **Evidence:** On random trees, three agents: uniform random, an Exp3 Monte Carlo searcher, and a "cheater" playing the exact Nash policy.
  - Random scored .368 vs Monte Carlo and .42 vs Nash; Nash scored .579 vs Monte Carlo.
  - So the Nash agent beats random by less (.58) than the MC searcher does (.63), even though it beats MC directly.
  - That is about 370 Elo from best to worst, and the Elo differences added up consistently.
- **Fit for ppokemon-rl:** Extends the Bradley-Terry round-robin and PFSP. Impact M, effort L–M. Bandit-allocated games save evaluation compute. The Nash-vs-random gap warns that an equilibrium search may underperform an exploitative policy against the random, max-BP and heuristic benchmarks. That is a reason to keep PiKL/opponent modelling and to report results against strong opponents separately.
- **Links:** none

### 5. Nested beliefs for bluffing and information hiding: track what the opponent can infer about you
- **Who / when:** pre, 2023-06-08 to 06-11; Deleted User and lighthouse64 discussing
- **Idea:** Keep separate belief structures for:
  - P1's own view;
  - P2's view of P1;
  - P1's model of P2's view of P1, i.e. what the opponent can deduce about my set from what I have shown.

  The defender knows its own exact stats, so from a damage roll it gets tighter bounds on the attacker's stat than a spectator does. Perfect-information determinized search never values hiding information (e.g. keeping a Pokémon or move unrevealed). An agent that reasons about its own revealed footprint could. Stat truncation means feasible ranges have holes, not just min/max.
- **Evidence:** Speculative design for EPOké. pre's rough skill tiers: MCTS+NN might beat ~1850–2000 humans; explicit Nash reasoning is needed for 2000–2400; beyond that, PoG/DeepNash-style methods. FSAI had reached about top 500; beating existing bots ≈ 1500 Elo.
- **Fit for ppokemon-rl:** Extends the CTS belief heads and spread tracker. Impact M–H for Closed Team Sheets, effort H. Under CTS, a P2(P1) model of which of our moves, items and spreads are revealed could feed a reward or search term for concealment, and could flag predictable lines.
- **Links:** https://arxiv.org/pdf/1705.02955.pdf (safe and nested subgame solving, Deleted User 06-08)

### 6. PIMC vs ISMCTS: determinize at the root early, accept PIMC in endgames
- **Who / when:** pre vs Deleted User, 2023-06-08
- **Idea:** There are two options: PIMC (sample worlds at the root and search each with perfect information, "ensemble PIMC") or ISMCTS (resample a world every iteration over information-set nodes). pre: PIMC suffers strategy fusion and never values hiding, so ISMCTS-like methods matter in the early and mid game. Deleted User: Pokémon is only loosely imperfect-information, so PIMC is very useful, especially in endgames when most of both teams is revealed.
- **Evidence:** Argument only.
- **Fit for ppokemon-rl:** Already has root determinization (K worlds into one Bayesian matrix). Impact M, effort M. This suggests weighting determinization effort by game phase and treating early-game CTS turns as where a world-averaged (ISMCTS-like) payoff matrix matters most.
- **Links:** none

### 7. Streamed tree reuse, pondering, and splitting belief updates into fast and slow parts
- **Who / when:** pre, 2023-06-08
- **Idea:**
  - Prune and reuse the search tree in stages: after your own choice is locked in, after the opponent's choice is seen, and once the new perceived state arrives.
  - Keep searching (pondering) during the network delay between choosing and seeing the result.
  - Statistics computed under a slightly wrong belief (e.g. Atk 320–340 instead of 325–335) are still mostly valid, so they need not be discarded.
  - Split belief updates into a fast part (a newly revealed move, item or ability) and a slow part (reverse damage calcs) so search can restart sooner.
- **Evidence:** Speculative.
- **Fit for ppokemon-rl:** New. Impact L–M, effort M. In ladder or Showdown play under a timer, carrying sampled worlds and RM+ warm starts across turns and pondering during animations would give more search per turn.
- **Links:** https://www.chessprogramming.org/Pondering

### 8. Stat inference: maximum likelihood can't discriminate within the feasible range, so the prior dominates
- **Who / when:** Deleted User and pre, 2023-06-11
- **Idea:** Every stat value consistent with an observed damage number gives that roll likelihood exactly 1/16, so ML cannot prefer the stat whose average roll matches; all consistent stats tie. pre's approach: track only feasible min/max ranges (from speed order and damage), use them to filter usage-stat spread candidates, then sample from the filtered prior. Stats are not independent across EVs/natures in Gen 3+, so filter whole spreads, not per-stat marginals.
- **Evidence:** Reasoned argument with a worked example.
- **Fit for ppokemon-rl:** Already has the spread/item tracker (speed order and damage filtering). Impact M, effort L. This confirms the design: the quality of the spread prior matters more than the likelihood model, and filtering should be done over whole spreads.
- **Links:** none

### 9. EPOké layered set inference: revealed facts, then inference, then usage priors; item classes and conditional usage
- **Who / when:** pre, 2023-06-08 to 06-28; who, Scotteh discussing
- **Idea:** There are three layers:
  1. surface-revealed information;
  2. inference: choice-item detection from move locking, stat ranges from speed order and damage, and so on;
  3. filling the remaining unknowns by sampling from usage stats.

  Restrict candidate moves and items to ones with non-trivial usage, and merge qualitatively equivalent items into one "item class". Use conditional usage (e.g. P(move B | move A seen)) to down-weight redundant sets. Store distributions quantised to u8 at rest; sample with sequential conditionals plus renormalisation. In early gens, ~15 useful moves per species suffice "WLOG" (pre, 09-21). A self-play bot could start from uniform learnset priors.
- **Evidence:** Design only.
- **Fit for ppokemon-rl:** Extends the CTS priors and belief heads. Impact M, effort M. Item classes and conditional co-occurrence priors (from the RC team pool) would sharpen world sampling. u8 storage is useful if per-species priors become large.
- **Links:** https://cs.stackexchange.com/questions/53669/optimal-quantization-of-histogram (pre, 07-24, on quantising distributions)

### 10. Usage-stat priors are skewed by low-rated, high-deviation players; use high cutoffs or rating buckets
- **Who / when:** lighthouse64, 2023-06-21, 08-04, 08-26 to 09-05; pre, obi, Scotteh discussing
- **Idea:** Smogon's usage weighting puts too much weight on many weak accounts. A player at 1450 Glicko with deviation 100 gets weight ~0.036, against ~0.5–0.75 for good players, so about 50 bad players equal one good one. Pokémon with high raw usage but low weighted usage disappear at high cutoffs. Proposed fix: bucket weights by rating tier. Two related PS ladder bugs: the Glicko implementation treated each game as its own rating period (a missing truncation), and rating decay only applies to the top 500.
- **Evidence:** Worked numbers. pre said PS win-rate stats are unreliable.
- **Fit for ppokemon-rl:** Extends the CTS priors and team pool. Impact M, effort L. If Champions/VGC usage data feeds the priors, prefer the highest cutoff, or weight by tournament placement (the RC pool already does this) over raw ladder usage.
- **Links:** https://github.com/pkmn/stats/blob/main/stats/src/stats.ts#L255 ; https://github.com/smogon/pokemon-showdown-loginserver/pull/17 ; https://www.smogon.com/forums/threads/addressing-smogons-10-year-old-usage-stat-problems.3726832/ ; https://www.smogon.com/forums/threads/a-new-kind-of-usage-stats.3694691/ ; https://www.youtube.com/watch?v=3aFUVTmJHQs

### 11. Model the opponent as the same search run one ply shallower, and best-respond to it
- **Who / when:** obi (Technical Machine), 2023-05-13
- **Idea:** To predict the opponent, run your own algorithm from their side at one less depth. Weight their candidate actions by expected score to get a mixed strategy, then best-respond to it, rather than solving for the equilibrium. obi planned to replace this with an NN opponent predictor and to auto-tune evaluation constants by self-play.
- **Evidence:** Used in TM, with no numbers. Tuning anecdote: overvaluing Stealth Rock made TM lead with a suicide lead every game, and fixing that weight was one of its main improvements.
- **Fit for ppokemon-rl:** Extends the opponent-action aux head and PiKL. Impact M, effort M. This is a level-k exploitation mode: against bots or humans with predictable play, best-responding to a predicted mix (e.g. the aux head's opponent-action prediction, used as a prior inside RM+) can beat pure Nash. See idea 4's evidence.
- **Links:** https://github.com/davidstone/technical-machine/blob/main/source/tm/evaluate/transposition.cpp

### 12. Alpha-beta over a shallow tree with a short bandit search or cheap eval at the leaves
- **Who / when:** Deleted User, 2023-05-13 and 05-25; obi, 05-13; who, 05-13
- **Idea:** Deleted User argued that alpha-beta pairs best with a fast, weaker eval (Stockfish NNUE beat Leela's slow big net): look deeper with a simpler eval. Hybrid: alpha-beta over the top plies, with a short MCTS/bandit search as the leaf "model". Iterative deepening keeps move ordering. Lazily solving chance branches tightens bounds. TM's second-level search plays out every 1v1 matchup of the remaining Pokémon, then applies a simple eval (Pokémon count, HP, revealed info, hazards). who: a good eval is worth more than an extra ply; his RBY eval compares physical/special offense against defense.
- **Evidence:** Chess analogies; TM in production; no Pokémon numbers.
- **Fit for ppokemon-rl:** Extends the depth-2 endgames and value net. Impact L–M, effort M. A small distilled value net used only at depth-2 leaves could make wider depth-2 search affordable. TM-style 1v1 matchup features could serve as value-net inputs or aux targets for 2v2 endgames.
- **Links:** none

### 13. Chance-outcome enumeration with damage-roll coalescing for exact expectations
- **Who / when:** pre, 2023-05-31 to 07-12; Deleted User discussing
- **Idea:** Enumerate all RNG outcomes of a turn ("transitions"). Order the loops by dependency (no crit or damage roll after a miss) and by frequency. Ignore pathological randomness such as Metronome and Psywave in practice. Coalesce damage rolls that lead to the same state, e.g. both rolls KO, or the same HP bucket. Deleted User's alternative: merge outcomes with similar value or tree shape (pre: "similar" is hard to define). Transpositions within a battle are rare, essentially switch-and-switch-back; pre suspected a hash lookup may cost more than copy plus update. Sampling instead of enumerating needs ~588 samples to see a 1/256 event with 90% confidence, ~1177 for 99%.
- **Evidence:**
  - Level-5 rival battle: 6241 transitions for one move pair, ~0.5M nodes per turn over 81 action combinations.
  - Coalescing cut `update` calls from 6561 to 49 for the same 6241 states.
  - A fuller test went from ~12–15k updates to 5854, against a minimum of 5737 (about 1.02× optimal); with damage capping, 3049.
  - Coalescing removes 47% of rolls over the damage range 2–255 (77% over 2–100).
- **Fit for ppokemon-rl:** Extends common random numbers and the depth-2 endgames. Impact M, effort H. The ppokemon engine must not be edited, so this only applies if `ppk_py` exposes RNG control. Even then, enumerating the high-mass outcomes (hit/miss × crit × a few roll buckets) for the top payoff-matrix cells could replace noisy sampled payoffs in endgames.
- **Links:** https://pkmn.cc/chance ; https://github.com/pkmn/engine/blob/main/docs/TESTING.md

### 14. Batched GPU leaf evaluation in multithreaded tree search, and its pitfalls
- **Who / when:** Deleted User, 2023-05-22 to 09-10; pre, 06-01 to 06-19
- **Idea:**
  - Select n leaves blind, batch-infer them, then backpropagate n times. Correct the blind selections as off-policy samples with importance weights pi/mu; bandits then need a learning rate. Alternatives are virtual loss, virtual visits, and WU-UCT (update visit counts on the way down).
  - lc0's setup: batch 256 from 8 threads × 32 samples, each thread running 4 trees.
  - Exp3's policy is continuous in its statistics, so lock-free reads are fine. UCB is deterministic and needs virtual loss.
  - Other engineering: hash maps from observation to chance child; don't store the battle or actions in nodes (replay from a root copy); separate mutexes for tree and statistics; u8-quantised strategies.
- **Evidence:**
  - Throughput: 468k inferences/s raw, 237k threaded, 150–180k inside the tree for a 2-layer MLP. A 386×512×1 MLP: 119k/s in search vs 233k raw.
  - Removing read locks: 1.6× (MoldState) and 1.2× (random trees) on 8 threads. Early bandit unlock: 80% faster. Stack-allocated root chance nodes: +10%.
  - Pinyon FlatNodes: 560k iterations/s single-threaded, ~980k on 4 threads.
  - **Negative:** off-policy batching left exploitability "pretty high" at 8 iterations per actor, about what is needed to saturate a GPU (09-08).
- **Fit for ppokemon-rl:** Relevant only if ppokemon moves to deeper tree search. Impact L–M, effort H. The current K×K matrix fill is already naturally batched; the main takeaway is that blind batched selection hurts the quality of bandit-style search.
- **Links:** http://starai.cs.ucla.edu/papers/LiuICLR20.pdf (WU-UCT) ; https://github.com/facebook/folly ; https://github.com/baskuit/pinyon ; https://github.com/google-deepmind/mctx

### 15. Evolutionary/PBT loop over search hyperparameters with a continuously trained net
- **Who / when:** Deleted User, 2023-06-14/15 and 2023-09-10
- **Idea:** Run the arena (idea 4) on a pool of actors, drop the worst, add new ones by perturbing search hyperparameters (bandit gamma, c, iterations), and repeat, while a base MLP trains the whole time on games from the strongest actors. This maps the "hyperparameter manifold" and yields something playable. pre recommended real teams (PS random-battle sets or tournament teams) over purely random teams.
- **Evidence:** Plan only.
- **Fit for ppokemon-rl:** Extends the league and hyperparameter tuning. Impact M, effort M. Search settings (K, world count, PiKL lambda, RM+ iterations) could evolve inside the league's Bradley-Terry evaluation instead of being hand-set.
- **Links:** none

### 16. Bootstrap expert iteration from a Monte Carlo searcher; one-script AlphaZero design
- **Who / when:** Deleted User, 2023-06-15 and 2023-09-21 to 09-25
- **Idea:**
  - First milestone: generate games with a plain Monte Carlo-rollout searcher, train a net offline, and check that net-guided search beats MC. That is one AlphaZero step.
  - The alpha-zero-RBY design is a few hundred lines. Actor threads run search and push samples into a mutex-protected pool; a learner thread trains; there are periodic new-vs-old and new-vs-MC evaluations (Elo/log-odds), and the new net is used anyway.
  - It uses 23 fixed, precomputed teams.
  - The policy output is n_species + n_moves logits rather than 9 slot logits, mapped from engine choices through the side's order array.
- **Evidence:**
  - Training throughput (3-layer value net, GTX 1060): libtorch 378.6k samples/s vs PyTorch 355.8k; sampling from the locked pool gave 289k.
  - A second 1060 serves inference at ~150k/s.
  - MCTS on the engine from the 6v6 opening ran at only 36k iterations/s, because rollouts drag on with endless switching.
- **Fit for ppokemon-rl:** Already has ExIt. Impact L, effort L. The MC-searcher sanity baseline is cheap: checking that net-guided search beats rollout search at equal time would validate the value-net calibration.
- **Links:** https://github.com/baskuit/alpha-zero-RBY/blob/main/main.cc

### 17. Team building as a matrix game (double oracle over teams), and why in-game drafting was dropped
- **Who / when:** Deleted User, 2023-05-26 and 2023-09-21 to 09-24; pre and who discussing
- **Idea:** Treat team choice as a two-player matrix game. Keep a restricted set of teams, find best-response teams via tree/DAG search over a lattice of Pokémon subsets, score them by search-powered battles (or a learned NN/Bayesian fitness model), add them and repeat, double-oracle style. pre called it "cool and costly" and suggested starting from tournament teams. Deleted User's later plan made drafting part of the game, with each pick as an action. Problems: each player sees the other's picks as they draft, and the action count goes above 9, which broke his node layout. He fell back to fixed teams. who suggested genetic algorithms plus self-play Elo to handle meta shifts.
- **Evidence:** Design only, plus the practical reason for abandoning drafting.
- **Fit for ppokemon-rl:** Extends the RC pool and Nessie-style mutations. Impact M, effort H. A double-oracle loop (mutate team → league Elo of the policy with that team vs the current pool → keep best responses) is a principled way to grow the team pool.
- **Links:** none

### 18. Team databases mined from high-rated logs, with a meta-shift caveat
- **Who / when:** pre, who, 2023-09-10; pre on log archives May–June
- **Idea:** pre keeps a `teams.db` of the top ~1000 (maybe 10k) highest-rated unique RBY teams since 2017, mined from his PS log mirror (2017 onward, ~0.5 TB compressed; logs compress ~20×; usage stats ~100 GB). who has ~4k ADV teams from dumps, but many are unfinished test teams, so quality filtering matters. Problem: a peak-rated team from 2019 may be outdated in a shifted meta. For a CCRL-style bot competition, pre would give every bot the same team pool.
- **Evidence:** Datasets exist; no training results.
- **Fit for ppokemon-rl:** Already has the RC team pool. Impact L–M, effort L. Weight pool teams by recency as well as placement, and use a shared fixed pool for any external bot benchmark.
- **Links:** none

### 19. Feature representation vs the bitter lesson; tokens per Pokémon with permutation-invariant attention
- **Who / when:** pre vs Deleted User, 2023-05-25
- **Idea:** pre: data and representation are king. Species and moves need embeddings, not ordinal IDs, and people optimise training while neglecting features. taylorhansen's pokemonshowdown-ai only beats random ~95% of the time. Deleted User: the bitter lesson favours fully connected ResNets on flat battle bytes (his first attempt was a 370-float input). Better still, treat Pokémon as tokens with permutation-invariant attention. Policy heads: 9 slot logits vs move-and-Pokémon logits.
- **Evidence:** Opinion; HalfKP/NNUE was cited as a deliberate human-designed input encoding.
- **Fit for ppokemon-rl:** Already has an entity transformer with entity-conditioned heads. Impact L, effort L. This confirms the current direction; nothing new to add.
- **Links:** http://www.incompleteideas.net/IncIdeas/BitterLesson.html ; https://github.com/glinscott/nnue-pytorch/blob/master/docs/nnue.md#halfkp ; https://stats.stackexchange.com/questions/442726/deep-learning-removes-the-need-for-feature-engineering ; https://github.com/taylorhansen/pokemonshowdown-ai

### 20. Turn-counter hazard probabilities as belief features (sleep, confusion, multi-hit)
- **Who / when:** pre and Deleted User, 2023-06-09 to 06-14
- **Idea:** For a uniformly distributed duration, the chance the effect ends this turn, given it lasted so far, rises over time. For Gen 1 sleep (up to 7 turns, always at least 1), pre's turn-by-turn figures were 1 (the always-asleep first turn), then wake chances of 1/6, 1/5, 1/4, 1/3, 1/2 and 1. For Wrap {2,2,2,3,3,3,4,5}: 3/8, then 3/5, then 1/2, with an off-by-one because the first turn is already counted. For multi-hit moves that were cut short (faint, Substitute broken), give the observed hit count the mass of all longer rolls. Effects driven by unknown move slots need perfect information. Deleted User's workaround for sampling was to treat the unknown event as probability 1.
- **Evidence:** Derivations only.
- **Fit for ppokemon-rl:** Extends the observation features. Impact L–M, effort L. Gen 9 has short counters (sleep, confusion, Encore, Taunt, Tailwind/Trick Room turns left). Feeding the exact end-this-turn probability, not just a raw turn count, gives the value net calibrated hazard inputs.
- **Links:** https://github.com/pkmn/dmg/blob/main/src/conditions.ts (pre, 07-23)

### 21. Showdown-side throughput and protocol pitfalls for benchmarks
- **Who / when:** pre, 2023-05-24 and 07-21; spktrm, 07-24 and 07-31; obi
- **Idea:**
  - PS runs at ~10 battles/s. Talking to it over stdout, websockets or PyMiniRacer is 1000–10000× slower than a native engine, and PS's async API is 25% faster than the sync one.
  - spktrm's stripped-down worker-thread PS sent a small state array buffer to Python and reached 104 games/s on 16 cores (~10k env steps/s).
  - Protocol: PS sends logs in chunks and `|request|` can race them (PS issue 8546). Wait until you have both the request and the log chunk before acting, and clear tracking state after acting. obi used a state machine.
- **Evidence:** Measured numbers as above. pre's Gen 1 engine `DirectBattle` ran ~16 battles/s per thread through the PS-compatible path.
- **Fit for ppokemon-rl:** Extends the Showdown/Foul Play benchmarks. Impact L–M, effort L. The request/log race is a likely source of flaky local-Showdown evaluations; gate actions on both messages.
- **Links:** https://github.com/smogon/pokemon-showdown/issues/8546 ; https://github.com/smogon/pokemon-showdown/issues/9567

### 22. Better random baseline: don't spend 5/9 of choices on switches
- **Who / when:** pre, 2023-05-17 and 07-31
- **Idea:** A uniform-random player picks switches most of the time when it has 4 moves and 5 switches, which makes it artificially weak. PS's `RandomPlayerAI` fixes the move-vs-switch ratio and would beat a pure random player. Use it as the random baseline.
- **Evidence:** Assertion.
- **Fit for ppokemon-rl:** Extends the built-in random bot. Impact L, effort L. In doubles (more targets, Tera, two slots), a uniform-over-legal-actions bot is even more skewed. A move-biased random bot gives a more meaningful floor and makes "beats random 95%" comparable with other projects.
- **Links:** none

### 23. Abstract input log for history features and MAST
- **Who / when:** pre, 2023-05-18
- **Idea:** Record history as abstract tuples (actor, action type, what was used, against whom) instead of raw slot indices like "move 3". Then the same move maps to the same key across states. That serves information sets and MAST-style playout statistics (move-average sampling: keep the average value of each move across the search, independent of state).
- **Evidence:** pre experimented with a cheap MAST; no result given.
- **Fit for ppokemon-rl:** Extends the public event history. Impact L, effort L. Make sure the event tokens are species/move IDs, not slot indices.
- **Links:** https://gist.github.com/scheibo/7c624196570ba1288aca4fac996b2087 ; https://github.com/pkmn/0-ERROR/blob/main/docs/papers/icarus-epic.pdf

### 24. Diagnostic: show the best-response value vector to a mixed strategy
- **Who / when:** Deleted User, 2023-06-10
- **Idea:** For a "tactics trainer", given a player's mixed strategy, show the opponent's best-response value for each pure action, not just "right or wrong". Near-equilibria can have quite different supports, so the vector shows which actions are exploitable.
- **Evidence:** Speculative.
- **Fit for ppokemon-rl:** New debugging tool. Impact L, effort L. Logging per-turn exploitability of the RM+ strategy and the opponent's best-response vector would show when search output is unstable across seeds or worlds.
- **Links:** none

### 25. Distributed volunteer training and evaluation (Leela/Fishtest style)
- **Who / when:** pre and Deleted User, 2023-05-19 and 06-09
- **Idea:** Build a client that lets volunteers contribute self-play or evaluation games, as Leela and Fishtest do. WebGPU-backed torch could let people contribute just by opening a web page.
- **Evidence:** Speculative.
- **Fit for ppokemon-rl:** New. Impact L, effort H. Not needed for a single-user project.
- **Links:** https://praeclarum.org/2023/05/19/webgpu-torch.html

## Negative results and pitfalls
- **Batched blind leaf selection hurts search quality.** Off-policy batched search left exploitability "pretty high" at 8 iterations per actor, the level needed to saturate a GPU (Deleted User, 2023-09-08).
- **MatrixUCB loses at equal time.** Its per-iteration exploitability advantage did not translate to play: Exp3 won ~60% on large simultaneous trees (Deleted User, 2023-05-18 to 05-20).
- **Nash play does not exploit weak opponents.** On random trees an exact-Nash agent scored only ~.58 vs uniform random, while an Exp3 MC searcher scored ~.63 (Deleted User, 2023-08-14).
- **Bots get exploited once identified.** minimax_ai reached the 1800s on the Gen 8 Sword/Shield ladder, then was beaten by a human who double-switched every turn after recognising it as a bot (jet, 2023-06-22).
- **Eval weights can cause degenerate habits.** Overvaluing Stealth Rock made Technical Machine lead with a suicide lead every game (obi, 2023-05-13).
- **ML stat inference doesn't work.** Every consistent stat gives the same 1/16 roll likelihood (Deleted User, 2023-06-11).
- **Usage stats are biased.** Weighting lets ~50 weak, high-deviation accounts equal one good player. PS Glicko had a rating-period bug, and decay only applies to the top 500 (lighthouse64, 2023-08-04 and 08-26).
- **Exact solvers are expensive and fragile.** lrsnash had memory leaks, a GMP bug and unstable run times (branch misses), and gave nonsense when called from several threads. gambit performed badly on larger matrices (Deleted User, 2023-06-22 to 08-26).
- **xorshift vs MT19937.** Replacing the Mersenne Twister with xorshift made MCTS on the engine 5× slower. The cause was not established; rollout length may depend on RNG quality (Deleted User, 2023-09-25).
- **Rollouts from the opening are slow.** Pure MC rollouts from a 6v6 start run only 36k iterations/s because of endless switching (Deleted User, 2023-09-25).
- **In-game team drafting broke the design.** Drafting as in-game actions let each player see the other's draft and pushed the action count over 9 (Deleted User, 2023-09-21 to 09-24).
- **Old top teams may be outdated.** Teams from high-rated old logs may no longer fit a shifted meta; many dumped teams are unfinished test teams (pre and who, 2023-09-10).
- **Hash-table transpositions may not pay off.** A lookup may cost more than battle copy plus update, and real transpositions are rare (pre, May–June).

## Debates and disagreements
- **Feature engineering vs the bitter lesson** (pre vs Deleted User, 2023-05-25). pre: representation and embeddings matter most. Deleted User: generic ResNets and attention over tokens, with search doing the heavy lifting.
- **PIMC vs ISMCTS** (pre vs Deleted User, 2023-06-08). pre: hiding information matters early, so perfect-info determinization is insufficient. Deleted User: Pokémon is only loosely imperfect-information, and PIMC is fine, especially in endgames.
- **Usage priors vs no-knowledge** (Scotteh vs who and pre, June). Scotteh preferred bots without usage data. who and pre: a day or two of stats suffices, and self-play can start from uniform learnset priors. Deleted User later avoided usage stats and used static teams (09-24); pre asked why.
- **Exp3 vs MatrixUCB evaluation** (pre vs Deleted User, 2023-05-18). Equal iterations vs equal wall time; it was resolved in favour of time budgets.
- **LLMs playing games** (2023-09-21/22). pre, who and RETIRE were impressed by reports of GPT-3.5-turbo-instruct playing chess at ~1800 Elo (vs Stockfish levels), and pre mused about teaching it Pokémon: replays lack the narrative of old written "warstories". Deleted User was dismissive: weak for a computer, probably good only in openings, and a student's alpha-beta would beat it far more cheaply.
- **Rating-weighted usage stats** (lighthouse64 vs pre, August). They debated whether 1450 Glicko is a realistic "bad player" example and how to bucket the weights.

## Resources mentioned
- https://github.com/pkmn/0-ERROR/blob/main/docs/papers/mcts-hearthstone.pdf: MCTS in Hearthstone paper (pre, 2023-05-17)
- https://arxiv.org/pdf/2012.11045.pdf: paper suggested for pre's 0-ERROR collection (Deleted User, 2023-05-17)
- PoG (Player of Games) and the DeepNash Stratego papers: pre had read PoG three times (pre, 2023-05-17)
- https://github.com/davidstone/technical-machine/blob/main/source/tm/evaluate/transposition.cpp: TM transposition table (pre, 2023-05-17)
- https://gist.github.com/scheibo/7c624196570ba1288aca4fac996b2087: abstract input-log example (pre, 2023-05-18)
- https://github.com/pkmn/0-ERROR/blob/main/docs/papers/icarus-epic.pdf: MAST playouts paper (pre, 2023-05-18)
- https://praeclarum.org/2023/05/19/webgpu-torch.html: torch on WebGPU (pre, 2023-05-19)
- https://github.com/smogon/pokemon-showdown/issues/9567: PS performance question (spktrm via pre, 2023-05-24)
- https://github.com/taylorhansen/pokemonshowdown-ai: RL bot, ~95% vs random (pre, 2023-05-25)
- http://www.incompleteideas.net/IncIdeas/BitterLesson.html: the bitter lesson (Deleted User, 2023-05-25)
- https://github.com/glinscott/nnue-pytorch/blob/master/docs/nnue.md#halfkp: NNUE input design (pre, 2023-05-25)
- https://stats.stackexchange.com/questions/442726/deep-learning-removes-the-need-for-feature-engineering (Deleted User, 2023-05-25)
- http://www.aifactory.co.uk/newsletter/2013_01_reduce_burden.htm: game-AI search article (pre, 2023-06-01)
- http://starai.cs.ucla.edu/papers/LiuICLR20.pdf: WU-UCT parallel MCTS (Deleted User, 2023-06-01)
- https://arxiv.org/pdf/1705.02955.pdf: safe and nested subgame solving (Deleted User, 2023-06-08)
- https://www.chessprogramming.org/Pondering (pre, June)
- https://pkmn.cc/chance: pkmn engine chance/RNG docs (pre, June)
- https://github.com/facebook/folly: thread-safe hash map (Deleted User, 2023-06-19)
- https://github.com/pkmn/engine/blob/main/docs/TESTING.md: engine testing approach (pre, 2023-06-19)
- https://github.com/pkmn/stats/blob/main/stats/src/stats.ts#L255: usage-stat weighting code (pre, 2023-06-21)
- https://arxiv.org/pdf/2212.13338.pdf: Pokémon random-battle bot paper, uses a single damage roll; pre found its MAST-related point interesting (pre, 2023-06-21)
- https://lincoln-lm.github.io/notes/published-notes/linalg-fixed-seeds: notes on reversing RNG (pre, 2023-07-13)
- https://github.com/smogon/pokemon-showdown/issues/8546: PS request/log race (pre, 2023-07-21; spktrm, 07-31)
- https://github.com/pkmn/dmg/blob/main/src/conditions.ts: duration/condition handling (pre, 2023-07-23)
- https://cs.stackexchange.com/questions/53669/optimal-quantization-of-histogram (pre, 2023-07-24)
- https://www.youtube.com/watch?v=3vO45gcEbRs: video about a search paper (Deleted User, 2023-07-28)
- https://www.smogon.com/forums/threads/a-new-kind-of-usage-stats.3694691/ (Scotteh, 2023-08-25)
- https://www.smogon.com/forums/threads/addressing-smogons-10-year-old-usage-stat-problems.3726832/ (2023-08-31); https://www.youtube.com/watch?v=3aFUVTmJHQs (usage-stats discussion, obi)
- https://github.com/smogon/pokemon-showdown-loginserver/pull/17: Glicko fix (pre, August)
- https://github.com/baskuit/pinyon: Pinyon simultaneous-move search library, formerly Surskit (Deleted User, 2023-09-02/09-10)
- https://github.com/aed3/poke-sim: engine for modern gens (pre, 2023-09-13)
- https://github.com/google-deepmind/mctx: JAX GPU MCTS (Deleted User, 2023-09-14)
- https://github.com/baskuit/alpha-zero-RBY/blob/main/main.cc: one-file AlphaZero for RBY on Pinyon and libtorch (Deleted User, 2023-09-22)
- https://github.com/0hq/chessgpt: GPT chess repo (Deleted User, 2023-09-22)
- Gen 9 Random Doubles sets merged into PS, and Gen 7 random battles moved to role-based sets (kelrocks, 2023-06-16 and 08-10). The @pkmn/randoms package was updated.
- Team sources: pre's `teams.db` of top RBY teams; who's ~4k ADV teams; Kurt (PKHeX dev) archives VGC teams; finch has a large team database (pre and who, 2023-09-10 and 09-14).
