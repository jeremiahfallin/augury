# Chunk 6: 2023-11-15 to 2024-01-14

Most of the technical talk in this period comes from "Deleted User" (from context, baskuit, author of the
pinyon search library). He spent weeks building an exact solution ("tablebase") for the RBY Tauros-vs-Tauros 1v1,
and used it to validate simultaneous-move alpha-beta and Monte Carlo search on libpkmn. pre worked on the pkmn.ai
leaderboard design (rating systems, team-swapped matches, scheduling), wrote docs, and argued that a damage calc
should report true probabilities and needs an engine. obi (Technical Machine, "TM") built a Brier-score evaluator for
opponent-action prediction on server logs, made TM multithreaded, and proposed an evaluation term for information
hiding based on team-prediction confidence. Off-topic material includes the PS replay-database loss (2023-11-30) and
a lot of chit-chat. **MildThings and nessiedev do not appear in this chunk.** Doubles/VGC comes up only in passing.

## Ideas

### 1. Validate the search against an exactly solved small subgame
- **Who / when:** baskuit (Deleted User) 11-26 to 01-13; pre 11-29, 12-26; spktrm 11-15; obi 12-28
- **Idea:** Solve a tiny subgame exactly and use it as a test oracle for the real search. baskuit's subgame was
  Tauros vs Tauros with fixed moves. The state is (HP1, HP2, recharge1, recharge2, burn, freeze-clause), solved by
  backward induction from 1/1 HP upward, with exact rational values and an LP/lrsnash solve at every state. He then
  compared search payoff matrices against the table. spktrm wanted a "Kuhn poker of Pokémon": a game small enough to
  compute the Nash equilibrium (NE) by hand, so different algorithms can be compared on NashConv (exploitability).
  pre: optimize only after a slow brute-force tree has given you ground truth, and don't trust a number until it has
  been reproduced independently. Visualize the regions where the policy changes, and report how much expected value
  each wrong move gives up.
- **Evidence:** At full HP the solver says Blizzard 100% for both sides, value 0.5. Body Slam scores 0.40 against
  Blizzard and Stomp scores 0.325. The channel's guesses were 55–61% Body Slam. The pure-NE assumption turned out to
  be false: some states need mixed strategies, e.g. about 2% Hyper Beam at (225, 172) HP. The oracle and simple
  sanity checks caught several bugs:
  - The diagonal scored 0.44 instead of 0.5.
  - A 1-HP side kept clicking Body Slam instead of fishing for a freeze.
  - Hyper Beam accuracy was entered as 255/256.
  - Freeze priority was handled wrongly.
  - A loop used a persistent HP variable.

  A full solve takes about 15 minutes. With exact fractions the Fire Blast variant ran for days, and outputs were
  177–450 MB (25 MB after xz).
- **Fit for ppokemon-rl:** extends the matrix-search tests. Build a tiny doubles endgame (for example 2v1 or 2v2
  with known sets and no hidden information), solve it exactly, and assert that RM+ with common random numbers (CRN)
  and the selective depth-2 search reproduce its values and policies. Impact H; effort M. It is the cheapest way to
  find silent bugs in the solver and in chance handling.
- **Links:** http://ryankeathley.com/pokemon/bull-vs-bull/ ;
  https://github.com/baskuit/pkmn-pinyon-test/blob/main/bull.cc ;
  https://gist.github.com/baskuit/237d327eba574cd0ae7665ae1377b03d ; https://pkmn.ai/concepts/variants (Shanai Cup)

### 2. Rating methodology: team-swapped pairs, batch regression on raw results, bandit scheduling, Brier score
- **Who / when:** pre, baskuit, obi, 12-02 to 12-06; also 11-30 and 12-16
- **Idea:**
  - Play every pairing twice with the teams swapped and average the two scores into one measurement (pkmn.ai
    "Controlled" mode, like chess colours in CCRL).
  - Agents are frozen, so keep the raw win/draw/loss record for each pair and fit ratings by one batch regression
    (Elo-Davidson / Bradley-Terry) rather than with online Elo updates. A bias in which pairs get scheduled does not
    bias the fit.
  - Treat scheduling as a bandit problem: spend games on informative pairs and fewer on clearly weaker agents. pinyon
    already does this.
  - obi: judge a rating system's predictions with the Brier score, not accuracy.
- **Evidence:** WHR is about 500× slower than Glicko/TrueSkill for 0.7% better prediction (55.8% vs 55.5%). CCRL
  plays about 30 games per pairing, up to 60 for top engines. pre estimates 20–30 minutes per game under a tournament
  clock, so 5–10 games per hour. On variance: who says "matchup > skill > rng"; baskuit says even 5-game sets don't
  filter out matchup luck; pre wonders whether Bo11 or Bo99 would be enough to separate players.
- **Fit for ppokemon-rl:** extends the Bradley-Terry round-robin and PFSP. Pair games with swapped teams, have the
  tournament scheduler sample pairs by uncertainty (bandit), and report Brier score or log-loss of the rating model.
  Impact M-H, because team matchup variance is large with the Regional Championship (RC) pool. Effort L.
- **Links:** https://www.remi-coulom.fr/WHR/WHR.pdf ; https://stmorse.github.io/journal/Elo.html ;
  https://gist.github.com/scheibo/0cb7249337dab0af7ffa3a2db42cdf72 ;
  https://jmlr.csail.mit.edu/papers/volume12/weng11a/weng11a.pdf

### 3. Which Nash equilibrium to play: avoid extreme equilibria, mix several equilibria, prefer one that exploits realistic opponents
- **Who / when:** baskuit 11-15, 11-16, 12-23, 12-25
- **Idea:** Every NE scores the same against perfect play, but they differ against weak play. Extreme equilibria
  (lrsnash returns the first one it finds) do worst. Remedy: enumerate several extreme equilibria and play a convex
  combination of them. In two-player zero-sum games all NE halves lie in one clique, so the halves need not be
  matched. More generally, choose the NE that also maximizes payoff against realistic opponents.
- **Evidence:** Random m×n matrices, 10k trials per size. Each strategy's payoff against a uniform column player was
  summed. The extreme equilibrium (left) is compared with a search-generated low-exploitability strategy (right):

  | Size | Extreme equilibrium | Search strategy |
  |---|---|---|
  | 2×2 | 5785 | 5759 |
  | 2×4 | 5277 | 5346 |
  | 2×7 | 5105 | 5216 |

  The extreme equilibrium is clearly worse when m ≠ n. In the Tauros tablebase, dominated moves (Earthquake, Fire
  Blast) appeared with probability 1 only because the first extreme equilibrium found happened to tie.
- **Fit for ppokemon-rl:** extends the RM+ matrix solver. RM+ averages are usually interior, but after PiKL there can
  still be many equilibria. Break ties toward the opponent model by adding a small regularizer toward the best
  response to the opponent-action head, or toward the PiKL prior. Impact M; effort L.
- **Links:** https://pkmn.ai/research/#Avis:2010 (the extreme-equilibrium enumeration (EEE) algorithm behind lrsnash)

### 4. Abstract chance nodes: clamp damage rolls, coalesce irrelevant RNG, merge identical outcomes
- **Who / when:** baskuit 11-28, 12-20, 12-27; pre 11-29, 12-26, 01-10
- **Idea:**
  - Clamp the 39 damage rolls to min/max at 50/50 (or a few buckets) and rescale the probabilities by 39/2.
  - Don't branch on RNG that later events make irrelevant: hit vs miss when the target is immune, or rolls when the
    move then misses. libpkmn's `transitions` coalesces these.
  - Merge branches that lead to the same next state. Speed-tie branches with identical results can be keyed by the
    resulting battle bytes.
  - Prune large regions a priori: if the opponent is within guaranteed KO range, your own HP doesn't matter.
- **Evidence:** baskuit stopped his GPU AlphaZero-style project because, without roll clamping, "the branch factor
  was so high that search was doing nothing". Depth 2 with 3,000 chance tries gave about 100k leaves, which
  alpha-beta pruned to 47k searches. After the clamping bug was fixed this grew to about 300–360k leaves. Measured
  chance-branch probabilities matched libpkmn's analytic values over 2^20 samples. A "Player 2 is favoured by the
  RNG" scare at 3,000 trials disappeared at 100k: it was sampling noise plus a clamping bug.
- **Fit for ppokemon-rl:** extends the determinized-world sampling and CRN in the matrix search. Use stratified
  roll buckets (for example low/median/high), merge duplicate next states before value-net calls, and skip branching
  on RNG that cannot change the outcome. This cuts value-net calls and variance in the K×K payoff estimates.
  Impact M-H; effort M.
- **Links:** https://github.com/pkmn/engine/blob/main/src/lib/gen1/chance.zig (lines 277–292: the commit/coalescing
  logic)

### 5. Layered simultaneous-move search: full traversal at the root, alpha-beta below, bandit plus Monte Carlo at the leaves
- **Who / when:** baskuit 11-26 to 11-29, 12-28, 12-29
- **Idea:** A three-layer search:
  - Depth 1: full traversal with no pruning, to get the whole root Q/payoff matrix.
  - Depth 2: simultaneous-move alpha-beta with pruning, since only the NE value is needed there.
  - Leaves: Exp3 bandit search plus Monte Carlo rollouts.

  Evaluate payoffs lazily (`get_payoff()`) so alpha-beta can skip joint actions. Add iterative deepening: reuse the
  previous iteration's strategies as principal actions so bad actions are pruned earlier, and keep the chance
  branches already explored while sampling more as depth grows. A cheaper variant (trading compute for programming
  effort) is to brute-force a shared depth-n tree once, run the leaf search, then solve with alpha-beta.
- **Evidence:** In the Tauros test only 2 of 4 actions (Body Slam, Blizzard) needed full exploration. Earthquake and
  Hyper Beam were proven not to be best responses and were skipped. Depth 1 with 64k searches chose Blizzard. A
  mutex on each matrix node made multithreading nearly contention-free.
- **Fit for ppokemon-rl:** extends the double-oracle screening and selective depth-2 endgames. Simultaneous-move
  alpha-beta bounds could prune depth-2 joint actions before the value net is called. Impact M; effort M-H.
- **Links:** https://github.com/baskuit/pinyon

### 6. Score information hiding with the opponent's team-prediction confidence
- **Who / when:** obi 2024-01-11; pre replied
- **Idea:** Replace the hand-tuned "Pokémon still hidden" bonus. The less confident my prediction of the foe's team,
  the better the foe's score. Run the team predictor in reverse, on my own team from the opponent's point of view,
  and give myself a bonus when my real team is unlikely given what they have seen. Revealing obvious things then
  costs almost nothing and revealing surprising things costs more. Measure team-prediction quality with a Brier score.
  pre: calibrate how much the asymmetry (you know your own sets exactly) matters through self-play with a
  perfect-information cheat. Even better, but much harder, would be a counterfactual: would they act differently if
  they knew?
- **Evidence:** Speculative. Obi intended to reuse the Brier code from his action-prediction evaluator.
- **Fit for ppokemon-rl:** extends the Closed Team Sheet (CTS) belief heads and the Bayesian spread/item tracker. Add
  a value feature or auxiliary reward from the opponent's belief entropy over my hidden picks, sets and spreads, or
  check whether the value head already prices it in. This matters most in CTS. Impact M; effort M.
- **Links:** none

### 7. Evaluate the opponent-action predictor on logs, and pitfalls when doing so
- **Who / when:** obi 11-15, 11-18, 12-04, 12-23, 01-03, 01-11
- **Idea:** Score the predicted distribution over the opponent's next action against the action actually taken, at
  every decision point, from both sides of each server log, using a Brier score. Server logs are omniscient, so
  transform them to the player's view first: opponent HP as /100 (or /48), hidden sets removed. Otherwise the
  predictor is evaluated with information it would never have in play. Decision points can be recovered from `|t:|`
  timestamps (logged since about 2019–20) or from the chunk structure of the protocol.
- **Evidence:** The run covered 17,194 gen 1 battles: 32 cores at about 98% utilization, 7+ CPU-hours in a debug
  build. The predictor was clearly miscalibrated: it gave a 59% chance the opponent would switch to Tauros, and
  viewers said it "predicted a switch every turn". As a result TM kept hitting the predicted switch-in and spammed
  switches late in games. TM's team prediction updated as Pokémon were revealed (for example, after Kangaskhan
  appeared it predicted Snorlax, Kangaskhan, Chansey, Tauros, Starmie and Alakazam) but never guessed Persian.
- **Fit for ppokemon-rl:** extends the opponent same-round-action auxiliary head. Add Brier/log-loss and
  calibration plots on held-out self-play and on public VGC replays converted to the player's view. Over-confident
  opponent models also bias the search's opponent screening. Impact M; effort L.
- **Links:** https://github.com/davidstone/technical-machine ;
  https://www.smogon.com/forums/threads/a-new-kind-of-usage-stats.3694691/ ;
  https://www.smogon.com/forums/threads/hello-fellow-humans-for-i-am-a-human-like-you.3732163/#post-9881179

### 8. Probability-aware features: "true" KO chances that fold in accuracy, crits, secondary effects and multi-hit distributions
- **Who / when:** pepsipu 12-11; jet and pre 12-03, 12-09, 12-15; baskuit 12-10
- **Idea:** pepsipu: give the agent expected damage, expected accuracy (including paralysis and sleep) and full
  damage distributions as inputs, rather than making it learn what "0.8 accuracy" means. jet/pre: build a damage
  "result tree" that branches on crits, misses and stat drops and reports the true N-hit-KO probability. Example:
  Stone Edge with 80% to OHKO on hit is really 64% after accuracy, about 74% with crits. Branch on individual rolls
  only when multi-turn rounding requires it. baskuit: convolve multi-hit rolls while tracking multiplicities: sum the
  damages, multiply the counts. By the central limit theorem multi-hit totals are nearly normal. Turn order matters
  over several turns: in gen 1 it is attack, burn, attack, burn.
- **Evidence:** Design discussion only. Multi-hit branching blows up (16^5 for 5 hits), and multiplicities collapse
  most of it except at level 100.
- **Fit for ppokemon-rl:** extends the observation features and the belief tracker's damage filtering. Add
  per-(move, target) KO probabilities and expected damage, computed from engine damage ranges and accuracy, as
  entity-pair features. Impact M; effort M.
- **Links:** https://github.com/pkmn/dmg#chaining ; https://github.com/Corvimae/relicalc

### 9. Reduce outcome variance in value targets with search values and bigger batches, not by changing mechanics
- **Who / when:** pepsipu 12-11 (asked); baskuit 12-12; obi and who 12-11
- **Idea:** Luck makes reward signals noisy. Don't "equalize luck", which teaches an unrealistic correlation. Instead
  use larger batches, or use the search-estimated value as the value target instead of the final game outcome. obi:
  playing well partly means steering into positions where bad luck can't cost you the game and where the opponent
  can't afford bad luck. who: "forcing luck" by attacking harder.
- **Evidence:** Advice only.
- **Fit for ppokemon-rl:** already has this: search distillation, `--value-key v_search`, and Monte Carlo value
  calibration. It supports keeping search-value targets as the default. Impact L-M; effort L.
- **Links:** none

### 10. Represent hidden spreads as per-stat ranges or buckets; transpositions; ignore PP unless it is low
- **Who / when:** baskuit 12-08; pre 12-08, 12-19; also baskuit 11-15 (bucketing paper)
- **Idea:** Pokémon-specific search savings:
  - Search a DAG with transpositions instead of a tree.
  - Ignore PP unless it is low.
  - Bucket EVs in 16-point steps.

  pre: reason in stat ranges per stat, not whole EV spreads, which abstracts away the spread constraints. For HP,
  bucket dynamically per matchup at the thresholds where the policy changes (KO ranges), not at fixed intervals.
  Lanctot et al. 2012 show that this kind of bucketing (imperfect-recall abstraction) is well founded for CFR.
- **Evidence:** Speculative, though the tablebase supports it: strategies were constant over large HP regions.
- **Fit for ppokemon-rl:** extends the Bayesian spread/item tracker. Track a posterior over (Speed range, bulk
  range, attack range) buckets instead of over full spreads, so world sampling in the matrix search covers
  meaningfully different worlds with fewer samples. Impact M; effort M.
- **Links:** https://arxiv.org/pdf/1205.0622.pdf

### 11. Class-respecting attention: an equivariant entity encoder (BasketNet)
- **Who / when:** baskuit 12-10; zestar75 and who 12-09
- **Idea:** Self-attention that is invariant only to permutations within a class. Tokens are split into p1-active,
  p1-bench, p2-active and p2-bench, and only within-group permutations are symmetries (for example S2×S2 for two
  pairs). Shared embeddings (for instance one move-ID embedding used everywhere) and an AlphaZero-style body with
  value and policy heads, trained with R-NaD. who: permutation invariance is essential for a team builder or team
  predictor.
- **Evidence:** No clear improvement over non-equivariant models, judged by eye from a few runs. Runs were limited
  because they used Showdown as the simulator. Layer norm converged badly (policies collapsed to uniform or exploded);
  group norm fixed it. The run used 100% CPU/GPU and a 20 GB replay buffer.
- **Fit for ppokemon-rl:** already has the Looped Entity Transformer with entity-conditioned heads. Worth checking
  for policy collapse tied to the norm layer, and possibly a slot-class bias in attention. Impact L-M; effort L.
- **Links:** https://github.com/baskuit/Dolly/blob/main/neural/basket.py ; https://imgur.com/a/W9d4uOB

### 12. Generalizing across teams: Metagrok's team-specific overfitting; mixed-format training; learning online from revealed information
- **Who / when:** pre and baskuit 11-30
- **Idea:** Metagrok (yuzeh) could train an agent to play one team well but not arbitrary teams. baskuit blames
  network capacity and the slowness of Showdown. Train one network on a mixture of formats and teams. Its output
  head can be parameterized to build any legal set, so drafts and lower tiers come for free. pre: a network that
  covers all of Pokémon may be intractably large. Suggests adapting during a match from revealed information, the way
  Brown's poker AIs updated between days.
- **Evidence:** Metagrok's budget was a few hundred dollars.
- **Fit for ppokemon-rl:** largely already has this: the RC team pool plus Nessie-style mutations. Add an explicit
  held-out-team evaluation to measure generalization. Impact M; effort L.
- **Links:** https://arxiv.org/pdf/2009.04374.pdf (AlphaZero chess variants, mentioned as related)

### 13. Team inference from a database of real teams, not raw usage statistics
- **Who / when:** Maxouille 11-30, 12-06; obi 11-30; Bee 11-30
- **Idea:** Index replays and teams so a partially revealed team can be completed with the most similar full team.
  Weight teams by usage and win rate, filtered by Elo, tournament and time window. Maxouille argues this is better
  input for simulation-based bots than independent per-Pokémon usage stats. obi parses full logs for statistics such
  as the Speed of each Pokémon's opponents by moveset, to choose Speed EVs. Bee: track an Elo-like rating per species
  rather than win% or use%.
- **Evidence:** Speculative. PS lost its replay DB on 2023-11-30. Only about 2% of battles were ever saved as
  replays, challenge battles are not logged, and about 85% of battles are rated.
- **Fit for ppokemon-rl:** extends the CTS belief/prior and the team-sheet sampler. Use nearest-neighbour completion
  from the RC pool and other known VGC pastes as a prior for unrevealed members and picks, instead of independent
  marginals. Impact M; effort M.
- **Links:** https://github.com/pkmn/stats/blob/main/stats/OUTPUT.md ; https://pkmn.cc/ps-battles-db

### 14. Rate team builders and pilots separately; derive the team pool from self-play
- **Who / when:** obi 11-30; pre and baskuit 11-30
- **Idea:** Give pilots teams generated by team-building AIs. A team earns points when it wins across many pilots, and
  pilots and builders get separate ratings. obi's plan: TM plays itself with many teams, computes weighted usage
  statistics from those games to make its own tier list, and generates teams from that. baskuit proposes a
  draft-with-reveal format; any format reduces to "build, then play, with some amount of public information".
- **Evidence:** Speculative.
- **Fit for ppokemon-rl:** extends team generation. Track per-team win rates across league snapshots, then reweight
  and mutate the pool toward strong but diverse teams (PFSP at the team level). Impact M; effort M.
- **Links:** none

### 15. Exact 1v1 endgame tablebases, used as a lookup inside search
- **Who / when:** baskuit 11-16, 12-01, 12-14, 12-18, 12-22; pre 11-30, 12-18
- **Idea:** Small 1v1s can be solved by backward induction over (HP1, HP2, statuses). Two-turn loops come from
  misses and recharge: in "x = a + p·x" the state reaches itself when both sides miss. Handle them by splitting
  ("ramifying") states by forced-recharge status, solving the small linear system (Eigen), or capping PP and
  counting running out as a loss so the graph is acyclic. baskuit proposed solving the OU/BL 1v1s with fixed sets and
  all statuses through libpkmn's calc, and checking the tablebase from any model (Monte Carlo or network). pre asked
  what an endgame database or opening book means for an imperfect-information game.
- **Evidence:** Tracking real PP gives 13.8 billion states, about 55 GB of floats. Capping PP at 5 per move gives
  49.8 MB. pre considers a general endgame tablebase (EGTB) intractable even with u8-quantized policies. At about 15
  minutes per solve, online endgame solving would need to be roughly 60× faster.
- **Fit for ppokemon-rl:** new and niche. In doubles, endgames with one Pokémon per side and fully revealed CTS sets
  could be solved exactly and override the value net. Impact L-M; effort M.
- **Links:** https://pkmn.ai/terms#endgame

### 16. Benchmark bots: randomized max-damage beats deterministic max-damage; cartridge AIs and rule-based heuristics
- **Who / when:** pre 11-17, 12-04; obi and who 12-04
- **Idea:** pre's example bots: RandomPlayer, MostDamagePlayer, and RandomMostDamagePlayer. He expects the
  randomized one to beat many existing AIs, since deterministic max-damage is easy to exploit. Port the best
  cartridge AI of each generation as a benchmark. Rule-based heuristics are worth mining for hand-crafted evaluation
  terms.
- **Evidence:** A YouTube tournament of in-game AIs needed 292k battles, "days on 25 computers"; libpkmn does that in
  under 4 s. The best community AI so far is about 33rd on an old-gen random-battles ladder.
- **Fit for ppokemon-rl:** extends the built-in benchmark bots. Add a softmax-over-damage variant as an
  exploitation-resistant baseline. Impact L; effort L.
- **Links:** https://github.com/pkmn/ai/tree/main/src/example ; https://www.youtube.com/watch?v=Q6E6OaWb7LQ ;
  https://github.com/CS4100-PokeAI/doom-desire-ai

### 17. Fuzzing invariants for chance and transitions code
- **Who / when:** pre 12-18, 01-03, 01-10; baskuit 01-01 to 01-10
- **Idea:** Assert that the probabilities of all transitions sum to 1 in every visited state, in unit tests and in
  the fuzz harness over billions of games. Typical bugs are a missing "commit" of a cached RNG outcome on an early
  exit; for example, accuracy was not applied to Stun Spore against an already-statused target, so the total
  probability exceeded 1.
- **Evidence:** pkmn/engine CI fuzzes about 500 million battles a day, roughly 100 billion in total, and found rare
  bugs such as the Toxic counter reaching 31. libpkmn's `-Dchance`/`-Dcalc` duration handling is unfinished and
  confused users.
- **Fit for ppokemon-rl:** extends the SampleWriter fuzz campaign and the search's chance sampling. If ppk_py
  exposes outcome probabilities, check that they sum to 1 on the samples. The engine itself stays off limits.
  Impact L-M; effort L.
- **Links:** https://github.com/pkmn/engine/blob/main/docs/TESTING.md ;
  https://github.com/pkmn/engine/blob/main/src/test/fuzz.zig

### 18. Expectiminimax (TM) vs simultaneous-move NE: soundness and costs
- **Who / when:** obi 12-04, 12-24, 12-28, 01-03; baskuit 12-26
- **Idea:** TM is deterministic: it assumes the most likely foe team and best-responds to the predicted action
  distribution, never mixing. baskuit: expectiminimax is sound only if every subgame has a pure NE, which the Tauros
  1v1 already violates. obi detects this when a symmetric position does not evaluate to 0. TM's evaluation uses only
  win/loss, HP%, revealed Pokémon and hazards.
- **Evidence:** TM's timings:
  - depth (1, 0): 0.03–0.1 s per move.
  - depth (2, 1): 188 s for the first move.
  - Naive multithreading cut a test turn from 575 s to 164 s (3.5× on 32 cores), about 45 s per turn.

  TM lost to baskuit and went 2-2 against who. Maxouille lost to TM and pmariglia's bot while playing carefully.
- **Fit for ppokemon-rl:** already has NE matrix search. This is a reminder that mixed strategies are necessary.
  Impact L; effort -.
- **Links:** https://replay.pokemonshowdown.com/gen1ou-2004354280

### 19. Cheap self-play policy refined by search at play time (RNaD plus eval-time search)
- **Who / when:** baskuit 11-17; pre 11-14 thread
- **Idea:** Train the network cheaply with regularized self-play and no lookahead (R-NaD / Magnetic Mirror Descent
  (MMD)), then improve the policy with search at evaluation time.
- **Evidence:** baskuit finds the MMD paper's tabular results unconvincing (hyperparameters tuned only for MMD) and
  its deep-learning trials more promising.
- **Fit for ppokemon-rl:** already has this (PPO plus RM+ search plus distillation). MMD-style magnetic
  regularization toward a prior is close to PiKL. Impact L; effort L.
- **Links:** https://arxiv.org/pdf/2206.05825.pdf

### 20. Search compute: GPU batching and parallelism
- **Who / when:** baskuit 12-20, 01-03; obi 12-24, 01-03
- **Idea:** baskuit's cuda-pinyon-demo converts battles to tensors on the GPU and trains offline models on live
  search data. Batched GPU inference was the bottleneck. Parallelism lessons:
  - A mutex per matrix node in a depth-first solver gives little contention.
  - When sharding work, use a single shared queue or work-stealing; round-robin sharding left one thread working
    alone for 10 minutes.
- **Evidence:** Throughput figures only.
- **Fit for ppokemon-rl:** relevant to batching value-net calls across the determinized worlds and joint actions in
  one search. Impact L-M; effort M.
- **Links:** none

### 21. Contextual action encoding
- **Who / when:** pre 11-30; obi 11-30, 01-07
- **Idea:** pre separates three ways to encode a switch:
  - raw input: "switch 0"
  - logical input: "switch Starmie"
  - contextual input: "switch Zapdos → Starmie vs Rhydon"

  The contextual form suits move-average sampling (MAST) or learning action values. obi split Action from MoveName
  (variant<Move, Switch>). Confusion self-hit is an outcome, not a selectable move.
- **Evidence:** Design only.
- **Fit for ppokemon-rl:** largely already has this: the entity-conditioned heads are contextual by construction.
  Impact L.
- **Links:** https://pkmn.ai/terms

### 22. Is it superhuman? Human-facing evaluation
- **Who / when:** baskuit, pre, zxc, who, berry 12-01; Scotteh 01-08
- **Idea:** Laddering alone is weak evidence, because top ladder spots are partly grinding (baskuit). Better
  criteria: about 2400 on the OU ladder (no bot has done it; OLT peaks are about 2150–2300), winning OLT, or paid
  matches against top players with 100+ games per opponent to beat the variance. berry: players who dominated the
  ladder played to minimize risk ("+1/−30" rating swings) with hyper-consistent archetypes.
- **Evidence:** Opinions.
- **Fit for ppokemon-rl:** relevant only for later human-facing evaluation on a VGC ladder. Prefer many games and
  risk-aware play. Impact L.
- **Links:** none

## Negative results and pitfalls
- **Damage rolls not clamped means useless search:** baskuit found search "doing nothing" because of the chance
  branching factor (12-20).
- **Assuming a pure NE was wrong:** Tauros 1v1 needs mixed strategies. Expectiminimax is unsound there
  (12-18, 12-26).
- **Exact rational arithmetic is very slow:** "monster fractions"; the Fire Blast solve ran for days. A
  dense-array-with-PP formulation ran out of memory.
- **Long runs are psychologically and financially expensive:** a 12-hour run was ruined by an observation bug. Test
  small, cache partial results to disk, print progress (baskuit, pre, 12-31).
- **Over-predicting opponent switches:** TM kept "hitting the switch-in" and spammed switches late in games (12-04).
- **Leaking hidden information when evaluating on server logs:** exact HP and full teams are visible there (obi,
  11-18, 12-23).
- **RNG "bias" seen at 3,000 trials was noise:** it disappeared at 100k (11-28).
- **Equivariant architecture brought no visible gain:** layer norm caused collapse; group norm fixed it (12-10).
- **Metagrok overfit to a single team** (11-30).
- **Fictitious play only beats alternatives with more than 2 players** (baskuit, 11-27).
- **UCT does not converge to a NE in simultaneous-move games and can be exploited** (baskuit, 11-15).
- **pre is bearish on training from human games:** the data is poor, and "data grants" are not a silver bullet
  (12-09). Forum users over-trust raw win rates (12-27).
- **Naive multithreading gave only 3.5× on 32 cores:** most of the gain came from parallelism across files
  (obi, 01-03).
- **libpkmn `-Dchance` is unfinished:** durations and missing commits make probabilities sum to more than 1 (01-01 to
  01-10). Not relevant to ppokemon's engine, but a warning that chance APIs need invariant tests.

## Debates and disagreements
- **ML vs search:** pre thinks most ML Pokémon projects are naive, because the network needed for superhuman play
  would be prohibitively large, and prefers search with learning as an optimization (12-09). zestar75 and baskuit
  argue for structured networks; baskuit thinks one expressive network could cover many formats (12-01).
- **Body Slam or Blizzard at full HP in Tauros vs Tauros:** guesses were who 61% Body Slam, pre 55% Body Slam,
  obi 54% Blizzard. After bug fixes the solver says Blizzard 100% (12-26), and pre won't trust it until it is
  reproduced independently.
- **Ratings:** online Elo vs batch regression over raw W/L/D; full round robin vs bandit scheduling; scoring per game
  vs per two-game match (12-02).
- **Damage calc design:** jet's binary result tree vs pre's branching on individual rolls for exact N-hit-KO
  probabilities; how much engine a calc needs (12-09, 12-15).
- **Luck:** pepsipu wants to equalize luck between agents. obi, who and baskuit say rely on volume, risk management
  and search value targets (12-11, 12-12).
- **Formats:** baskuit wants building with partial reveals and drafts (a more "general game playing" view). pre
  wants to start with stable OU formats and test piloting only (11-30).
- **Proof of superhuman play:** ladder or OLT vs paid long series against top humans (12-01).

## Resources mentioned
- Sokota et al. 2023, on abstracting away hidden information (the public-belief-game "non-correspondence" problem).
  baskuit thinks the issue disappears with simultaneous or private-policy formulations; he emailed the author and got
  a reply. https://proceedings.mlr.press/v202/sokota23a/sokota23a.pdf (baskuit, pre; 11-15, 11-16, 11-21)
- Lanctot et al. 2012, *No-Regret Learning in Extensive-Form Games with Imperfect Recall* (bucketing).
  https://arxiv.org/pdf/1205.0622.pdf (baskuit, 11-15)
- A UCT simultaneous-move paper, subsumed by the MCTS-SM paper (baskuit, 11-15).
- Avis 2010, the EEE algorithm behind lrsnash. https://pkmn.ai/research/#Avis:2010 (pre, 11-16)
- Science Advances, a rebranded Student of Games (PoG). https://www.science.org/doi/10.1126/sciadv.adg3256
  (pre, 11-16)
- The Magnetic Mirror Descent (MMD) paper, with Lanctot as co-author. https://arxiv.org/pdf/2206.05825.pdf
  (baskuit, 11-17)
- pinyon "Intro to Pokemon" (the Sucker Punch PP example as matching pennies).
  https://github.com/baskuit/pinyon/blob/master/docs/references/Intro%20to%20Pokemon.pdf (baskuit, 11-15)
- pkmn.ai variants page (Shanai Cup, 1v1 test games). https://pkmn.ai/concepts/variants (pre, 11-15)
- Category theory of games: https://www.mathstat.dal.ca/mfps2018/preproc/paper_16.pdf ;
  https://arxiv.org/pdf/1711.07059.pdf (baskuit, 11-18, 12-09)
- The Bayesian Action Decoder (BAD) paper, Hanabi state of the art (baskuit, 11-22)
- The "Fictitious Play Outperforms…" paper (baskuit and pre, 11-27)
- AlphaZero on chess variants. https://arxiv.org/pdf/2009.04374.pdf (baskuit, 12-01)
- A tournament of in-game Crystal trainers (292k battles). https://www.youtube.com/watch?v=Q6E6OaWb7LQ
  (pre and obi, 11-17, 12-04)
- Rating systems:
  - WHR: https://www.remi-coulom.fr/WHR/WHR.pdf
  - Elo as stochastic gradient descent / regression: https://stmorse.github.io/journal/Elo.html
  - Weng & Lin 2011: https://jmlr.csail.mit.edu/papers/volume12/weng11a/weng11a.pdf
  - pkmn.ai rating gist: https://gist.github.com/scheibo/0cb7249337dab0af7ffa3a2db42cdf72

  (pre and baskuit, 12-02 to 12-06)
- pkmn/ai example bots. https://github.com/pkmn/ai/tree/main/src/example (pre, 12-04)
- BasketNet / Dolly. https://github.com/baskuit/Dolly/blob/main/neural/basket.py (baskuit, 12-10)
- Tauros tablebase and solver. http://ryankeathley.com/pokemon/bull-vs-bull/ ;
  https://github.com/baskuit/pkmn-pinyon-test (baskuit, 12-22 to 12-31)
- Technical Machine (build docs, and the concurrent-queue fix). https://github.com/davidstone/technical-machine
  (obi, 12-22)
- pkmn/engine docs: TESTING.md, PROTOCOL.md (gen 1 maximum message sizes), gen1 chance.zig (pre, 12-14 to 01-12)
- pkmn/stats (lead stats, 1500/1630 cutoffs), data.pkmn.cc, https://pkmn.cc/ps-battles-db, https://pkmn.cc/bans
  (pre, 11-17 to 12-12)
- obi's "A new kind of usage stats". https://www.smogon.com/forums/threads/a-new-kind-of-usage-stats.3694691/
  (obi, 11-30)
- poke-env discussion #268: the VGC action space is about 418 options per turn, about 175K turn action
  combinations. https://github.com/hsahovic/poke-env/discussions/268 (pre and zxc, 01-13). pre: doubles has
  "insane branching with comparable time limit" (12-16).
- Smogon thread "there is no way to outplay Sucker Punch" (someone solved the subgame's NE).
  https://www.smogon.com/forums/threads/there-is-no-way-to-outplay-sucker-punch.3733939/ (who and baskuit, 01-10)
- relicalc and Showdex (damage calc UIs); pkmn/dmg chaining docs (pre and jet, 12-03, 12-09)
- A Lua battle AI for Pokémon Prism. https://rainbowdevs.com/title/crystal/ (Yak Attack, 12-16)
- A Battle Factory–style 3v3 with fixed sets, suggested as AI-solvable.
  https://www.youtube.com/watch?v=dMpH9sNv7TI (pre, 12-18)
- pkmn/stats `compress` tool (parallel per-day/per-format compression of logs).
  https://github.com/pkmn/stats/blob/main/tools/compress (pre, 01-07)
