# Chunk 3: 2023-03-02 to 2023-05-12

Most of the channel in this period is pre's Gen 1 engine work: Node/Python bindings, lockstep integration tests against
Showdown that turned up many PS and engine bugs, benchmarks and releases, and later the design of the `-Dchance`
"transitions" API. The AI discussion comes mainly from "Deleted User" (from context, baskuit, author of the Surskit
search library) talking with pre. Topics: simultaneous-move MCTS, Nash equilibrium (NE) solvers, chance-outcome
enumeration and simultaneous-move alpha-beta. Others: obi on Technical Machine (TM) search, hidden information and laddering; aed3/who/RETIRE on
inferring stats from damage; RETIRE's Gen 4 Battle Tower AI; a few LLM experiments. **MildThings and nessiedev do
not appear in this chunk.** Doubles/VGC comes up only in passing: choice encoding and whether Tera should be revealed
as in VGC.

## Ideas

### 1. Determinized worlds: solve over the mixture, never prune on one sampled world
- **Who / when:** pre and baskuit, 04-07 and 05-04; RETIRE disagreed on 04-07
- **Idea:** pre's plan: narrow the opponent's possible sets to ranges, weight what remains with usage stats, sample
  several complete states and play from *many* samples rather than the single most likely one. He raised a failure
  mode. Suppose the opponent's Bronzong is 90% Levitate and 10% Heatproof. A search on a Levitate sample sees that
  Earthquake does 0 and stops exploring it. When a Heatproof sample comes along, EQ is already written off, even though
  it KOs. Pruning on a perfect-information assumption can't be undone. baskuit's answer: keep a separate tree per
  sample and take a weighted average of the final strategies (e.g. EQ about 10%, fire move 90%). He admitted this is
  not sound.
- **Evidence:** Design discussion only. pre also argued that more playouts over statistically likely states beat
  solving the exact state.
- **Fit for ppokemon-rl:** extends determinized-world matrix search and double-oracle screening. Impact M, effort L.
  Check that action screening and pruning use the payoff matrix averaged over worlds, not any single world. Prefer
  "average the payoffs, then solve" over "solve each world, then average the strategies" (strategy fusion).
- **Links:** github.com/pkmn/EPOke (predictor/DESIGN.md)

### 2. Enumerate chance outcomes exactly and merge equivalent damage rolls
- **Who / when:** baskuit and pre, 04-10 to 05-05
- **Idea:** Have the engine return every chance outcome of a turn with its probability, instead of sampling. Merge
  outcomes that are effectively the same:
  - The 39 damage rolls usually produce far fewer distinct damage values.
  - A KO or a Substitute break is the same outcome whatever the roll.
  - Rolls can be grouped by min/max damage equivalence classes, or crudely into low/med/high buckets weighted 1/4,
    1/2, 1/4.

  Check coverage by confirming the probabilities sum to about 1 (pre suggested an f64 threshold near 0.999999).
  Sub-cases need care. Metronome chains differ only in intermediate log lines. Move durations are awkward to key.
  Using the full protocol log as the "observation" separates outcomes that should be merged.
- **Evidence:** At L100, Body Slam's 39 rolls give 18 distinct values and Blizzard's give 17. A raw turn has about
  25,600 branches (40·40·2·2·2·2); merged, it has fewer than about 20. If rolls are ignored entirely the tree can
  "desync", and stored legal actions become invalid.
- **Fit for ppokemon-rl:** extends the matrix search and selective depth-2 endgames. Impact M-H, effort M. Exact
  expectations over merged chance outcomes cut noise in the K×K entries compared with sampling. In doubles
  (two attackers, spread moves, crits) merging matters even more. The engine can't be changed, so enumeration would
  have to sit on top of ppk_py (e.g. forced-roll hooks) or go to the engine supervisor as a request.
- **Links:** pkmn.cc/chance (gist, incl. transitions.zig); github.com/pkmn/engine/compare/main...options

### 3. Use the matrix structure; adversarial bandits keep playing dominated moves
- **Who / when:** baskuit and pre, 04-11 to 05-04
- **Idea:** Exp3/Exp3p bandits assume nothing about rewards, so they keep exploring clearly bad moves. baskuit's
  first PS search, "Stunfisk", couldn't rule out obviously bad actions. A method that sees the whole expected-payoff
  matrix (MatrixUCB, or solving the matrix) notices dominated actions right away. A "best of both worlds" bandit
  starts adversarial and explores less once rewards look stochastic. A depth-1 MatrixUCB knows the NE once every entry
  has been seen; sampling methods such as Online Outcome Sampling only converge empirically. pre's caveat: dominance is
  hard to prove when rewards are stochastic, unless chance is handled explicitly.
- **Evidence:** A 1v1 example: even after thousands of iterations, Exp3p still explored the losing move (Golem
  Explosion vs Gengar) about 10% of the time. NE convergence with Exp3p took about 10k iterations, and baskuit called
  it terrible on small trees. A later grid search over 20 games gave a difference he judged not significant.
- **Fit for ppokemon-rl:** already has this (full K×K matrix with RM+). Optional: remove strictly dominated rows and
  columns before RM+, and report the exploitability of the averaged strategy. Impact L-M, effort L.
- **Links:** mlanctot.info/files/papers/cig14-smmctsggp.pdf ("Monte Carlo Tree Search Variants for Simultaneous Move
  Games"); the MatrixUCB paper (not linked)

### 4. NE solver engineering for small matrices
- **Who / when:** baskuit, 04-11 to 04-29; pre's comments
- **Idea:** Practical lessons from wiring exact solvers into tree search:
  - Exact LP solvers (lrsnash, Gambit) are fine for small matrices; up to about 9×9 was discussed.
  - Floating point badly slows exact pivoting solvers; rational approximations of the payoffs fix it.
  - Keep the previous strategy and re-solve only when its exploitability passes a threshold.
  - Fall back to a bandit when the solver fails.
  - Early MatrixUCB matrices are degenerate: use uniform, or a convex combination of extreme equilibria.
  - Random zero-sum matrices almost surely have a unique NE.
  - The empirical (average) policy converges while the current policy cycles.
  - For parallel search, choose between a mutex per node and a pool of mutexes.
- **Evidence:** Gambit with floats needed about 20k pivots against fewer than 100 with rationals. Gambit is not
  thread-safe (gambit issue 334). GPL licensing of the solvers was a concern.
- **Fit for ppokemon-rl:** extends RM+/PiKL. Impact L-M, effort L. Warm-start RM+ from the last solve or the policy
  prior, and stop on an exploitability bound rather than a fixed iteration count. Always act from the *averaged* RM+
  strategy.
- **Links:** github.com/baskuit/lrslib; baskuit/gambit; github.com/rahulsavani/bimatrix_solver; ARSvS.pdf (von Stengel,
  maths.lse.ac.uk); gambit issue 334

### 5. Simultaneous-move alpha-beta for shallow endgame subtrees
- **Who / when:** baskuit, 04-10, 05-04 and 05-12; pre, 05-12
- **Idea:** Like Stockfish or expectiminimax, but with an NE solve at each simultaneous node. Expand to depth n,
  evaluate the leaves, solve the matrices recursively, and use alpha-beta bounds to skip subgames. baskuit planned to
  estimate leaf values with a quick Exp3p search. pre's position: Pokémon is much deeper than depth 4, and only about
  3–5 turns can be solved online from the root. So use the exact solver MCTS-Solver style near terminal states, with
  "tree bandit + NN" as the end state. baskuit's estimate: about 6 candidate moves per turn (3–4 in ADV), and
  maybe under 8 chance edges after merging.
- **Evidence:** On 10 random 5×5 trees of depth 4 (one chance outcome per joint action), alpha-beta visited 0.37 of
  the nodes on average. Floating-point error caused infinite loops until fuzzy equality was added. The source paper
  notes alpha-beta can be slower than full traversal because of the extra subgame solves. On a static subtree,
  sampling search needed huge playout counts: in the Tauros mirror, Blizzard and Body Slam were still neck and neck
  after 50M rollouts.
- **Fit for ppokemon-rl:** extends selective depth-2 endgames. Impact M, effort M. Alpha-beta bounds could prune
  depth-2 doubles subgames, whose joint actions are far more numerous than in singles. Use rational or tolerance-aware
  comparisons.
- **Links:** github.com/baskuit/Surskit (random.hh, random-trees example)

### 6. Use a learned value instead of random rollouts, and teach it slow threats
- **Who / when:** baskuit, 03-31, 04-30 and 05-12; Scotteh and pre, 03-30; pre, 05-12
- **Idea:** Heuristic or value-net leaf evaluation beats random rollouts. Monte Carlo estimates depend on how far the
  position is from the end. Because a fast simulator exists, AlphaZero is the right model rather than MuZero. Even
  rollouts driven by a policy net are too expensive. pre said playouts get cheaper and MCTS stronger toward the
  endgame, and he wants a learned policy+value that removes playouts. On 05-12 he noted that Pokémon "traps" are deep: a setup
  sweep may only show up about 7 turns ahead unless the evaluation accounts for boosts. baskuit said a sweep
  costs mons and is often a forced line that search catches. He agreed some "inevitabilities" are hard for any
  evaluation: a spinner gets in once the Ghost dies, or a mon runs out of PP.
- **Evidence:** Expert opinion. pre's numbers: rollouts are costly early and cheap late.
- **Fit for ppokemon-rl:** already has a value head with MC-rollout calibration. Extension: probe calibration on boosted-sweeper
  and "win condition unlocked" positions (in doubles: Trick Room or Tailwind turns left, a setup partner protected by
  Follow Me). Consider an aux head for "threat of a setup sweep". Impact M, effort M.
- **Links:** none

### 7. Infer stats and spreads from damage rolls; weight evidence by reliability
- **Who / when:** baskuit, aed3, who and RETIRE, 04-07
- **Idea:** Damage rolls are *reliable* evidence; actions such as an apparent Choice lock are *unreliable*. A few
  damage observations pin down a spread. Speed only gives bounds, but bounds are enough for most decisions (switch
  order, item activation). The space of stat combinations is large, so make it coarser. aed3 said damage-based
  inference was the only part of his AI that worked consistently. A damage calc also exposes Illusion/Zoroark.
- **Evidence:** aed3's experience; the stat-combination counts cited (309, 319 and 296 combinations).
- **Fit for ppokemon-rl:** already has a Bayesian spread/item belief tracker. This confirms the reliability weighting
  (damage evidence is hard; behaviour is soft). Impact L, effort L.
- **Links:** github.com/pkmn/EPOke

### 8. Narrow the information set with constraints, including retroactive updates
- **Who / when:** pre, 05-04
- **Idea:** pre reversed a cartridge RNG seed with the Z3 solver, using observed events as constraints, in about 3 s.
  He considers seed reversal against the spirit of the game; the target is "truly random Pokémon". The same
  constraint style still applies to the information set. Some evidence only becomes usable later: when confusion ends
  you learn how long it lasted, which constrains an earlier roll. A belief tracker should be able to add constraints to
  past turns. PS's RNG is impractical to reverse anyway: many unobservable "ghost" RNG calls, and event-order
  speed ties that shift between versions.
- **Evidence:** Z3 seed reversal for `MAX_LOGS` took about 3 s. RNG abuse tools in the community use SAT solvers.
- **Fit for ppokemon-rl:** extends the belief tracker. Impact L-M, effort L-M. Apply evidence retroactively: a later
  speed order or damage roll should rescore spread hypotheses from earlier turns, and the whole history should be
  rescored when a new hypothesis is added.
- **Links:** en.wikipedia.org/wiki/Z3_Theorem_Prover; github.com/pkmn/engine/tree/main/src/lib/gen1#rng

### 9. Opponent modeling by yomi layer, or by a response matrix
- **Who / when:** obi, 03-14; Yak Attack quoting fiq (Polished Crystal dev), 05-08
- **Idea:** TM assumes the opponent plays minimax and best-responds on average. obi's model: estimate the opponent's
  yomi layer (how many levels of second-guessing) from their rating. Update it by which layer would have predicted
  their past actions, weighting recent turns more. fiq's simpler version: store a matchup × AI-action table of the
  player's observed responses. If the player answered an action badly for the AI before, assume they will repeat it
  and counter.
- **Evidence:** Speculative or design-level; no numbers.
- **Fit for ppokemon-rl:** new opponent model on top of PiKL. Impact M, effort M. A per-opponent "exploitation"
  temperature learned online could shift the regularization: equilibrium against strong players, more exploitative
  against predictable ones.
- **Links:** github.com/davidstone/technical-machine

### 10. Evaluation methodology: shared rating lists and a comparison harness first
- **Who / when:** pre and baskuit, 03-14, 04-27 and 05-04
- **Idea:** pre wants a CCRL-style rating list for Pokémon bots. Bots would play many games with teams drawn at
  random from a shared pool (e.g. top-K OU teams), so team strength cancels out. He warned that nobody reports
  comparable numbers, and that Showdown ladder Elo is weak: small samples, a high 1000 floor, different formats and
  periods. He also said most people should build protocol parsing, client state and a comparison harness before
  iterating on search ("1100 Elo" is a demoralizing surprise). baskuit compared bandits by win rate from random start
  positions. His 20-game hyperparameter grid search was not significant. Ladder issues raised: bots farmed during
  suspect tests, usage stats skewed by bot games, matchmaking across several formats.
- **Evidence:** Discussion; one small inconclusive grid search.
- **Fit for ppokemon-rl:** already has Bradley-Terry round robins against fixed baselines. Extensions: always swap teams
  between seats (mirror pairs), report confidence intervals, and size hyperparameter sweeps for significance. Impact M,
  effort L.
- **Links:** ccrl.chessdom.com/ccrl/4040; Smogon threads on bots in suspect tests and multi-format matchmaking

### 11. Keep the search loop native; turn off logging during playouts
- **Who / when:** pre, 03-07 to 05-02
- **Idea:** Crossing a language boundary on every step costs a lot, so run the whole playout or search inside the
  native engine and cross FFI once per decision. Turn off protocol logging and tracing in playouts. Build optimized
  binaries. Small abstraction layers have a measurable cost. An iterative transitions design is easy to parallelize;
  the "return every scenario" design is not.
- **Evidence:**
  - Node FFI is about 6x slower than native: 100k battles/s falls to 17k.
  - libpkmn is 13.5–15x faster than its Node bindings and roughly 2000–4000x faster than PS.
  - Tracing tripled the generated assembly; a specialized log writer gained 1.2x.
  - ReleaseFast vs Debug: 10x. Removing asserts: about 0.6%. One "advance" optimization: +50%.
  - 85k battles/s (RBY invested mons), 75k with all moves.
  - A refactor that added indirection cost 2.5–5% and was reverted. An M1 was 1.66x faster than the best GCE CPU.
- **Fit for ppokemon-rl:** extends the search's use of ppk_py. Impact M, effort M. Batch K×K payoff evaluation and
  rollouts into single Rust calls, disable logs for search clones, and measure Python overhead per matrix cell.
- **Links:** pkmn engine docs/TESTING.md#results; PyKMN (github.com/AnnikaCodes/PyKMN); lemire's runtime asserts blog post

### 12. Compact action encoding; remove equivalent team-preview orderings
- **Who / when:** pre, 03-19
- **Idea:** Encode a choice in one byte (2-bit type plus 6-bit data). A doubles move fits in 4 bits of slot plus
  gimmick and 2 bits of target, and a doubles result needs 2 bytes for the two active slots. Team preview needs its
  own function. pre's point for singles: only the lead matters (plus the last slot when Illusion is in play), so about
  30 preview options are equivalent to 720 orderings.
- **Evidence:** Design reasoning; gen 7 doubles (two gimmicks) is the worst case.
- **Fit for ppokemon-rl:** extends the team-preview pairwise head. Impact M, effort L. In VGC's bring-4, only the
  {lead pair, back pair} split matters: C(6,2)·C(4,2) = 90 outcomes instead of ordered sequences. Check the head and
  its targets don't spread probability over equivalent orderings, and that targets/visit counts are merged per class.
- **Links:** pkmn.cc/dev

### 13. Transition keys and how to store the search tree
- **Who / when:** pre and baskuit, 04-12, 04-13, 05-04 and 05-05
- **Idea:** Key a chance transition by the RNG calls that produced it (pre's "Guide"). Perturb the guide step by step
  to list the distinct outcomes, rather than producing every scenario up front. Only the first bytes of the protocol
  log matter for removing duplicates. baskuit's trace key was about 60 bytes (bound 128); hashing is fine. A chance
  node may lead to another chance node (RNG calls decomposed in sequence). The tree can hold the full state at each
  node, or only the root state plus actions and chance keys to replay. A fast transitions function can't be generic:
  it depends on how the tree is stored. Other details: aligning node records to 64-byte cache lines; generic rational
  types.
- **Evidence:** Design work; pre found the iterative approach parallelizes easily.
- **Fit for ppokemon-rl:** extends the depth-2 search. Impact L-M, effort M. For CRN and determinized worlds, storing
  (root state, joint action, chance key) and replaying could cut memory and copying. Common random numbers already
  amount to a sampled version of this.
- **Links:** pkmn.cc/chance; github.com/aed3/poke-sim DESIGN_SPEC.md (Simulate Turn API)

### 14. Cheap pruning of chance and action sequences
- **Who / when:** who, pre, aed3 and baskuit, 04-27
- **Idea:** Keep only the "typical set" of chance sequences. Prune symmetric lines such as both players switching out
  and back. Use aed3's action consolidation options. Pruning outcomes at 1/256 probability gains little. Probabilities
  multiplied over many turns become tiny, so exact chance handling matters mostly near the leaves and in endgames.
- **Evidence:** Discussion.
- **Fit for ppokemon-rl:** extends double-oracle screening and determinized worlds. Impact L-M, effort L. Spend
  chance-branch budget unevenly: exact near the end of the game, sampled early.
- **Links:** github.com/aed3/poke-sim designs/EXTRA_OPTIMIIZATIONS.md

### 15. Where superhuman play is likely to come from
- **Who / when:** baskuit, pre and who, 04-27
- **Idea:** Two sources were suggested. First, searching deeper in forcing lines, as opposed to refining mixed
  strategies. Second, hidden-information deduction (exact damage-based inference and set tracking), which humans do
  poorly. This was compared with StarCraft APM limits as an "unfair" computer edge. Humans could narrow the gap with
  tools such as EPOké.
- **Evidence:** Opinion.
- **Fit for ppokemon-rl:** already has belief tracking and CTS belief heads. Supports investing in inference quality for
  Closed Team Sheets, where it should matter most. Impact M, effort L-M.
- **Links:** github.com/pkmn/EPOke

### 16. Technical Machine: search depth, damage assumptions and team prediction
- **Who / when:** obi, 03-14 and 04-10
- **Idea:** At depth "2,1", TM's search is near-instant. Depth "2,2" took 180 s on the first move (down from about
  10 min) and 20 s afterwards. Assuming maximum damage made TM reckless: it treated 3HKOs as safe. Its Bayesian
  usage-stats team prediction was strong. Team generation was poor without weighting by rating. obi proposed a
  "centaur" spectator assistant that predicts opponents' teams.
- **Evidence:** In Gen 2, the full team was predicted after 3–4 mons and 2 moves were seen, with 1 move wrong. 1v1
  tests of 7 turns run fast.
- **Fit for ppokemon-rl:** already has. Lessons: never use max-damage or average damage alone in eval (use the
  distribution), and weight usage priors by player rating. Impact L-M, effort L.
- **Links:** github.com/davidstone/technical-machine (client_impl.cpp); replays gen2ou-1821775196,
  gen1ou-1821867751/1821870760

### 17. Bootstrap loop: MC search data, train in Python, deploy natively
- **Who / when:** baskuit, 04-25; spktrm, 03-22; pre, 03-26
- **Idea:** baskuit planned to generate training data from Monte Carlo search, train the net in Python, deploy it with
  libtorch inside the native search, and repeat: AlphaZero-style expert iteration, aiming at expert human level
  through RL. spktrm (meloetta) also wanted a learned value. pre first wanted a near-omniscient agent playing huge
  numbers of battles across 48 cores before real search. He planned random battles as the first testbed and a
  heuristic-free SM-MCTS before learned components.
- **Evidence:** Plans only.
- **Fit for ppokemon-rl:** already has search-policy distillation. If inference cost becomes the bottleneck,
  consider native inference (libtorch, ONNX) inside the search loop. Impact L, effort M.
- **Links:** github.com/spktrm/meloetta; github.com/baskuit/ps

### 18. PS team sheets and omniscient debugging hooks
- **Who / when:** pre, 05-04
- **Idea:** For omniscient or debug views in PS: the exact-HP mod, the omniscient channel `-1`, the `activeRequest`
  of both sides, and dumping `battle.toJSON` from `emitRequest`. Some "Unavailable choice" cases still need extra
  handling. The PS client does not fully support Open Team Sheets. The OTS rule just dumps the sheet as HTML, and the
  client does not feed it into its battle state, so a bot has to parse it.
- **Evidence:** pre's reading of PS source (data/rulesets.ts, around line 1680).
- **Fit for ppokemon-rl:** extends the showdown.py OTS/CTS path. Impact L-M, effort L. Make sure the OTS HTML sheet is
  parsed into the belief state (known moves, items, abilities, Tera types) and not left as display text.
- **Links:** github.com/smogon/pokemon-showdown/blob/master/data/rulesets.ts

### 19. Lockstep differential testing against Showdown
- **Who / when:** pre, March–April
- **Idea:** Run the engine and PS in lockstep from the same inputs and compare outputs, and save failing input logs
  as regression tests. Use synchronous `makeChoices` rather than PS's async BattleStream, which has races. The
  ExhaustiveRunner and a debug UI also helped. This found many bugs on both sides.
- **Evidence:** Many PS/engine discrepancies fixed during this period.
- **Fit for ppokemon-rl:** mostly already handled, since the engine matches Showdown and has a fuzz campaign via
  SampleWriter. For the bot, the same lockstep idea can check the showdown.py state tracker against engine ground truth.
  Impact L, effort L.
- **Links:** pkmn engine docs/TESTING.md; src/test/showdown.ts

### 20. Data sources: PS logs and team corpora
- **Who / when:** pre, March–April
- **Idea:** pre holds every PS battle log since 2017 (200–300 GB a month uncompressed) and offered an anonymized
  "best teams of the last 5 years" set. His @pkmn/logs workflows processed 6 years of RBY OU in minutes. He also
  suggested GPT-4 to fill in incomplete PS sets.
- **Evidence:** Throughput claim above.
- **Fit for ppokemon-rl:** new data source if VGC logs or teams are available. Impact L-M, effort M. Mainly useful for
  realistic set priors and an opponent-policy prior.
- **Links:** @pkmn/logs; pkmn.cc/dev

### 21. Emulator and in-game AI hookups
- **Who / when:** RETIRE, 03-26, 04-20, 05-04 and 05-11; Scotteh and Yak Attack, 05-08 and 05-11
- **Idea:** RETIRE's Gen 4 Battle Tower AI is a DQN mixed with a brute-force search (MCTS-like) on a weaker Python sim. It
  is fine for the tower but exploitable by competitive players. His second AI is built on parts of pmariglia's sim and
  works with that bot. He hooks emulators through a BizHawk Lua socket server driven from Python, and is starting a
  computer-vision AI for DS hardware. Scotteh thinks a tiny neural net gives a serviceable AI (from his own past
  tests).
- **Evidence:** Self-reported; no numbers.
- **Fit for ppokemon-rl:** not relevant beyond the reminder that simulator gaps get exploited. Impact L.
- **Links:** github.com/pmariglia/showdown

## Negative results and pitfalls
- Random rollouts make poor leaf evaluations; MC estimates depend heavily on distance to the end of the game (baskuit, 03-31).
- Exp3/Exp3p keep exploring dominated moves (about 10% after thousands of iterations) and need about 10k iterations
  to converge; baskuit said they did badly on small trees (05-04).
- Sampling search on a fixed subtree converges very slowly: the Tauros mirror was still undecided after 50M rollouts.
- Exact solvers on floats: Gambit pivot counts blew up (about 20k vs under 100 with rationals). Gambit is not
  thread-safe, and the solvers are GPL.
- Floating-point ties in simultaneous-move alpha-beta caused infinite loops until fuzzy equality was added (05-12).
- Ignoring damage rolls leaves the search tree inconsistent with the real game (stored legal actions become invalid).
- Probabilities multiplied through deep trees become meaninglessly small; chance precision only matters near the leaves.
- Pruning on one sampled world (Levitate) cannot be undone when another world (Heatproof) is sampled (05-04).
- TM's maximum-damage assumption made it reckless (treated 3HKOs as safe). Team generation without rating weighting
  was poor.
- PS's async BattleStream is nondeterministic in tests. PS's RNG has unobservable calls and event-order speed ties, so
  reversing it is futile.
- LLMs: ChatGPT suggested illegal Gen 1 teams and odd sets (fixed only when told). LLaMA 7B at 4-bit was poor. LLMs
  wrote bad Zig. Bing refused one coding question.
- A debugging wrapper changed RNG behaviour because constructor arguments shadowed members. Make random-tree
  generation deterministic from one seed. Use unbiased bounded random numbers (pcg-random's bounded-rands post).
- RETIRE's tower AI is exploitable by competitive players because of sim gaps.
- Indirection-heavy refactors cost the engine 2.5–5% and were reverted. Debug builds are 10x slower.

## Debates and disagreements
- **Mixed strategies vs serializing the turn (05-04).** pre doubts being theoretically exploitable matters against
  humans. If plain MCTS on a serialized tree (SUCT) ends up choosing A about 70% of the time, that is enough. baskuit
  said serialization can never produce true mixed strategies, so it is exploitable (especially by another engine), and
  that refining mixed strategies matters. pre's broader point: Pokémon's complexity will force less "pure" methods
  than toy games allow (he called matching pennies irrelevant). He still said the matrix approach would probably win
  if it can be made to work.
- **Depth vs evaluation (05-12).** pre: Pokémon traps such as setup sweeps sit about 7 turns deep, unlike chess's
  shallow tactics, so shallow solving can't be the whole answer. baskuit: sweeps are forcing and cost mons, so any
  decent evaluation plus alpha-beta finds them. Both agreed that "inevitabilities" (a spinner after the Ghost dies,
  PP running out) are hard for an evaluation. They broadly agreed on NN-guided tree bandit as the end state.
- **Branching factor (05-12).** baskuit: per turn, Pokémon branches less than chess (about 6 candidate moves, under 8
  chance edges after merging). pre: not once chance and hidden information are counted; those simplifications
  are insufficient.
- **Exact state inference vs more playouts (04-07).** RETIRE wanted exact stat solving. pre preferred sampling many
  likely states. EPOke was meant to serve both a rough AI use and a precise UI use.
- **Rationals vs doubles (04-11 onward).** baskuit wants rationals for exact coverage and solver stability. pre asked
  why doubles aren't good enough, noting JS/PS only has doubles.
- **Risk-dominant vs payoff-dominant equilibria; MCTS to the end of the game vs shallow search plus heuristic**
  (Scotteh vs baskuit, 03-30).
- **Bots on the ladder (03-14).** pre wants bots on the PS ladder; who worried about skewed usage stats and suspect
  tests.
- **Tera hidden information (April).** Should Tera types be revealed as in VGC? Should only one mon per team be able
  to Tera? pre preferred one mon per team without revealing it (like Megas or Z-moves).
- **Seed reversal (05-04).** It is feasible, but pre and baskuit agreed it is "hollow" and not the target.
- **Simple vs generic engine APIs (05-05 to 05-08).** pre: a fast transitions function can't be generic; users should
  write their own. sugar suggested generators/coroutines; pre declined because they block optimizations and fit the C
  API badly.

## Resources mentioned
- pkmn engine: pkmn.cc/engine-roadmap; pkmn.cc/dev; pkmn.cc/chance (gist with transitions.zig); engine
  docs/TESTING.md#results; src/test/showdown.ts; src/lib/gen1#rng; compare main...options
- github.com/pkmn/0-ERROR (docs/RESEARCH.md, DESIGN.md); pre's planned survey of Pokémon AI work (05-08)
- github.com/pkmn/EPOke (predictor/DESIGN.md)
- github.com/aed3/poke-sim (DESIGN_SPEC.md, designs/EXTRA_OPTIMIIZATIONS.md)
- baskuit: github.com/baskuit/Surskit (random.hh), github.com/baskuit/ps (fork, commit 55de15a…), baskuit/lrslib,
  baskuit/gambit
- NE solvers: github.com/rahulsavani/bimatrix_solver; ARSvS.pdf (von Stengel, maths.lse.ac.uk); Gambit issue 334; lrslib
- Papers: Lanctot et al., "Monte Carlo Tree Search Variants for Simultaneous Move Games" (CIG 2014,
  mlanctot.info/files/papers/cig14-smmctsggp.pdf); the MatrixUCB paper; the simultaneous-move alpha-beta paper
  (unnamed); Online Outcome Sampling (mentioned)
- Bindings and wrappers: PyKMN (github.com/AnnikaCodes/PyKMN, pykmn.pkmn.cc/latest); github.com/pasyg/engine-wrapper;
  who's wrapsire; pypi pokesim
- Bots: github.com/davidstone/technical-machine (client_impl.cpp); github.com/spktrm/meloetta; poke-env (hsahovic);
  pmariglia's showdown bot
- Eval: CCRL (ccrl.chessdom.com/ccrl/4040); Smogon threads on removing bots from the ladder during suspect tests and on
  matchmaking across formats; PO Shanai Cup archive
- Misc: Z3 theorem prover; pcg-random.org/posts/bounded-rands.html; lemire's blog post on runtime asserts; gbdev.io pandocs (audio);
  github.com/dannye/crystal-tracker; mGBA Lua scripting (since 0.10) vs BizHawk; Discord randbats bot app
  847595833347801118; replays gen2ou-1821775196, gen1ou-1821867751, gen1ou-1821870760
