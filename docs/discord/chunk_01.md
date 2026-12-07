# Chunk 1: 2020-10-08 to 2022-08-17

**2020–2021.** The channel is mostly support for pre's `@pkmn` TypeScript libraries: sim, dex/data, protocol/client/view, sets, and smogon/stats usage data.

**2022.** It turns into a devlog for pre's Zig `pkmn/engine`, a Gen 1 port of pokered with a Pokémon Showdown (PS) compatibility mode. Two side threads run alongside it:
- lighthouse64's work on PS RBY bug fixes and HP-bar research.
- Scaevolus's brute-force 1v1 matchup simulations (July 2022).

**Bot content.** Discussion of bots is thin. It covers:
- pre's MCTS / 0 ERROR plans.
- EPOké-style hidden-info inference.
- Reverse damage calculation.
- How to interpret usage stats.

Everything here is singles or 1v1, so each entry notes whether it transfers to doubles. **MildThings and nessiedev do not appear anywhere in this chunk.**

## Ideas

### 1. Ablate belief inference against extra search at equal compute
- **Who / when:** pre, 2022-08-04. Related comments on playout speed: 2021-01-29 and 2022-05-13.
- **Idea:** pre's EPOké aims to compute the tightest weighted *information set*: spread/EV ranges, possible moves, items and abilities, and probabilistic pruning (a mon that has shown Surf is unlikely to also carry Water Gun). That set would then seed MCTS playouts. pre openly doubts it pays off: he isn't sure the time spent tightening ranges beats spending it on more playouts, and calls it about 50/50 for the AI. He considers it worth building anyway as a display for human players. The practical takeaway is to measure it: compare the agent with the belief tracker on vs off (or coarse vs tight) at a fixed wall-clock budget, giving the saved time to search.
- **Evidence:** Opinion only. EPOké was unfinished; only the spread-range display existed.
- **Fit for ppokemon-rl:**
  - Component: extends the Bayesian spread/item belief tracker and the matrix search.
  - Impact: H. Effort: L.
  - Why: both pieces already exist, so a matched-compute ablation shows where future effort should go. Under CTS in doubles, more of the game is hidden, so the answer may differ from pre's singles intuition.
- **Links:** https://github.com/pkmn/EPOke/tree/legacy/spreads ; https://en.wikipedia.org/wiki/Information_set_(game_theory)

### 2. Don't score team or moveset mutations with a weak policy
- **Who / when:** Scaevolus and pre, 2022-07-07 to 2022-07-25.
- **Idea:** Scaevolus ranked movesets by win rate under PS's RandomPlayerAI.
  - The optimizer drifted toward single, mostly Normal-type attacking sets.
  - Status, setup and tactical mons (Wobbuffet, Snorlax) looked worse than they are.
  - He concluded that generating viable OU teams would need a much smarter AI.

  pre argued the other way: use more playouts with the naive random AI rather than a hand-made expected-damage heuristic, which he called too artificial. He also suggested Scaevolus just implement MCTS. For ppokemon, Nessie-style mutation fitness should be measured with the current trained policy, ideally with search, not with the random or max-BP baselines. Otherwise team search will slide toward brute-force sets that only beat weak opponents.
- **Evidence:** Qualitative. The optimizer favoured mono-attack sets under RandomAI. About 2 billion battles were run in total by 2022-07-25.
- **Fit for ppokemon-rl:**
  - Component: extends the RC team pool and Nessie-style mutations.
  - Impact: M-H. Effort: L.
  - Why: a cheap guard against a silent bias in team search. It transfers directly to doubles, where a weak evaluator would undervalue support moves such as Fake Out, Follow Me and Tailwind.
- **Links:** https://github.com/rmmh/pokeca/blob/master/battle/opt.ts

### 3. Two-stage screening for large set/team searches, and choosing a small portfolio by coverage
- **Who / when:** Scaevolus, 2022-07-10 to 2022-07-25.
- **Idea:** Some mons have 1,000–20,000 possible level-up movesets.
  - **Screening:** Scaevolus played every moveset against 1/32 of the opponents, then evaluated only the top 100 against everyone. This is successive-halving style screening.
  - **Portfolio:** he also chose 4 movesets per mon and assigned the best one to each matchup, maximizing total wins. He dropped per-matchup optimization when its results database reached 40 GB.

  For ppokemon:
  - Screen mutated teams against a small random slice of the pool or league first, and promote only the leaders to full evaluation.
  - When keeping K team variants, pick them for coverage (maximize the wins of the best variant against each opponent), not as the K individually best teams.
- **Evidence:**
  - 69M battles by 2022-07-11; about 2B by 2022-07-25.
  - Screening is what let the search finish in reasonable time.
  - Per-matchup storage blew up to 40 GB.
- **Fit for ppokemon-rl:**
  - Component: extends Nessie-style mutations and the team pool.
  - Impact: M. Effort: L-M.
  - Why: cuts the cost of evaluating mutations and gives a principled diversity objective. It transfers to doubles, where a portfolio resembles keeping several builds of one core.
- **Links:** https://github.com/rmmh/pokeca ; https://gist.github.com/rmmh/3039fc66486b8d22e193f8f17563c211

### 4. Hard negative constraints from observed actions
- **Who / when:** pre, 2022-05-13 (EPOké code) and 2022-01-17.
- **Idea:** EPOké's per-Pokémon tracker had hooks to rule items out from what the mon did:
  - Using more than one distinct move while active rules out a Choice item and Gorilla Tactics.
  - Using a status move rules out Assault Vest.

  pre said most of the practical value of inference comes from cheap rule-outs like these (for example, "not Choice Band"), not from exact spreads. For doubles, add rules such as: using Protect or Detect rules out both Choice items and Assault Vest.
- **Evidence:** These were design TODOs; nothing was measured.
- **Fit for ppokemon-rl:**
  - Component: extends the Bayesian spread/item belief tracker. Check whether it already applies hard zeros.
  - Impact: M. Effort: L.
  - Why: hard constraints are free and stop the tracker spending probability on impossible items. This matters most under CTS.
- **Links:** https://github.com/pkmn/EPOke/blob/main/epoke/src/pokemon.ts

### 5. Reverse damage calc by bracketing binary search, not by inverting the formula
- **Who / when:** pre and lighthouse64, 2022-01-17. pre also pointed stalruth to the same spreads code on 2021-12-09.
- **Idea:** To infer stats from an observed damage percentage, pre recommends:
  1. Fix the extreme cases: highest roll, boosting item, weakest opposing stats; then the opposite.
  2. Binary search the unknown stat until the observed damage is bracketed.
  3. Group items and abilities into multiplier buckets rather than trying each one.
  4. Map the resulting stat ranges to EV/nature ranges with `@pkmn/spreads`.

  lighthouse64 had already inverted the formula analytically, including its floor operations. pre's view is that this saves little, because you still need the search. The result is a range or a rule-out, never an exact spread.
- **Evidence:** lighthouse64 had a working analytic reverse calc in his Chinchow Battle Analyzer. No accuracy numbers were given.
- **Fit for ppokemon-rl:**
  - Component: extends the Bayesian spread/item belief tracker.
  - Impact: M. Effort: L-M.
  - Why: bucketed multipliers make the likelihood cheap enough to compute every turn. Doubles adds more buckets: the 0.75× spread-move modifier, Helping Hand, Friend Guard, and so on.
- **Links:** https://github.com/pkmn/EPOke/tree/master/spreads ; https://github.com/gigalh128/Chinchow-Battle-Analyzer ; https://github.com/Stalruth/set-reverser

### 6. Infer max HP from fixed-fraction HP changes
- **Who / when:** lighthouse64, 2022-01-17.
- **Idea:** Effects that change HP by a fixed fraction expose how the opponent's max HP rounds. Examples are Stealth Rock chip showing as 49% rather than 50%, or Leftovers healing 7% rather than 6%. lighthouse64 found these were often the most useful inputs to his reverse calcs: they narrow the HP stat and therefore the HP EVs. VGC equivalents include Leftovers, Sitrus and other berries, Life Orb recoil, weather and terrain chip, and Rocky Helmet.
- **Evidence:** lighthouse64's experience; no numbers.
- **Fit for ppokemon-rl:**
  - Component: extends the Bayesian spread/item belief tracker.
  - Impact: M. Effort: L.
  - Why: a cheap, deterministic likelihood term that applies directly to doubles, provided opponent HP is shown as a percentage as on PS.
- **Links:** none.

### 7. Engine throughput is the main lever for search, so measure strength against budget
- **Who / when:** pre, 2021-01-29, 2022-05-13, 2022-06-09 and 2022-07-08.
- **Idea:** pre's omniscient MCTS prototype on PS worked, but playouts were too slow, so he started a from-scratch engine. His reasoning:
  - MCTS does no pruning, so its strength comes from the raw number of games played.
  - For expectiminimax (Technical Machine), speed buys depth instead.
  - In his words, "speed = more data".
  - His roadmap was a fast engine, then benchmarks, then a heavily parallel MCTS.
  - MCTS is easy offline with no time budget; the hard part is making it real-time.

  ppokemon already has a fast Rust engine. The actionable step is to plot Elo against search budget (iterations or rollouts per decision). That shows whether search is limited by speed. An unlimited-budget offline search can also generate distillation targets.
- **Evidence:**
  - PS baseline: Scaevolus ran 1.1M 1v1 battles in about 90 minutes on one thread (roughly 200 per second), and in 4 minutes multi-threaded (2022-07-05).
  - pkmn/engine's target: 10k full battles per second per thread, perhaps 100k per second for 1v1.
- **Fit for ppokemon-rl:**
  - Component: already has a fast engine and search distillation; this extends search evaluation.
  - Impact: M. Effort: L.
  - Why: shows whether to invest in speed or in smarter search.
- **Links:** https://github.com/pkmn/0-ERROR ; https://github.com/pkmn/engine

### 8. A rollout-mode engine without PS's no-op RNG advances, logs or text protocol (proposal for the supervisor)
- **Who / when:** pre, 2022-05-13 to 2022-06-06.
- **Idea:** Matching PS exactly forces many RNG advances that do nothing.
  - Speed ties alone cost about 13 advances per turn, from internal events.
  - Some moves run hit checks twice.
  - The number of advances depends on arbitrary implementation details, such as whether PS gives a move a before-turn callback.

  pre put these behind a compile option so his MCTS bot builds without them. That cut RNG advances by 25–60% and let the compiler strip the code. His AI build also:
  - turns logging off;
  - uses a binary protocol (4 bytes vs 172 for a typical text line);
  - keeps a battle state of about 384 bytes.

  My own inference for ppokemon, not from the chat: when RNG consumption depends on irrelevant details of the chosen actions, random streams drift apart across joint actions. That weakens common-random-numbers (CRN) variance reduction in matrix search. A rollout mode that keys randomness per event would help. The engine belongs to the supervisor, so this is a proposal to send them, not a change to make here.
- **Evidence:**
  - pre measured the 25–60% reduction.
  - His chi-square test showed PS's biased sampling is statistically harmless (2022-05-20).
  - Recommended first step: measure CRN variance on the current engine.
- **Fit for ppokemon-rl:**
  - Component: extends CRN matrix search and engine speed, via the supervisor.
  - Impact: M. Effort: M.
  - Why: gains both speed and better CRN alignment.
- **Links:** https://github.com/pkmn/engine/blob/main/docs/PROTOCOL.md

### 9. Usage-stat priors are rating-weighted, not raw probabilities
- **Who / when:** pre and lighthouse64, 2021-12-09, 2021-12-13 and 2021-12-19.
- **Idea:** Smogon usage numbers weight each player by their Glicko rating (rpr/rprd) against a cutoff (1500, 1630, 1695, 1760 or 1825). A usage percentage is therefore not the probability of facing that mon. lighthouse64 showed with a two-mon toy metagame how far apart the two can be. pre added:
  - You mostly face players near your own rating.
  - Stats are not broken out for every rating band.
  - Pilot skill confounds team quality.
  - The "viability ceiling" and metagame reports are close to useless.
  - data.pkmn.cc uses the most representative recent month.

  For CTS priors:
  - Pick the cutoff closest to the target opponents' rating.
  - Treat usage as a smoothed prior.
  - Update it from your own match logs.
- **Evidence:** Discussion only; no numbers.
- **Fit for ppokemon-rl:**
  - Component: extends the pluggable CTS priors and zero-prior sampling.
  - Impact: M. Effort: L.
  - Why: these priors drive CTS belief and opponent team sampling. VGC usage data is weighted the same way.
- **Links:** https://github.com/pkmn/smogon/tree/master/pkmn#details ; https://data.pkmn.cc ; https://github.com/pkmn/stats

### 10. A precomputed matchup matrix as a team-preview prior
- **Who / when:** Scaevolus and pre, 2022-07-05 to 2022-07-08.
- **Idea:** Scaevolus needed far more evaluations than any engine could deliver live, so he precomputed a mon-vs-mon win matrix (100 seeded games per pair) and looked results up. pre noted that 1v1's team preview adds a decision layer that reduces pure rock-paper-scissors: each player brings 3, sees the opponent's, then picks 1. For ppokemon's bring-4-of-6 choice, a precomputed set-vs-set or pair-vs-pair win matrix from self-play could serve two roles:
  - an input feature or prior for the team-preview head;
  - a cheap baseline to compare that head against.
- **Evidence:** The full matrix through Gen 6 took about 90 minutes multi-threaded (2022-07-07).
- **Fit for ppokemon-rl:**
  - Component: extends team preview (the pairwise head).
  - Impact: M. Effort: M.
  - Why: a cheap, structured prior for a decision whose RL signal is sparse. In doubles, pairs and leads matter more than single matchups, so the matrix should be over pairs.
- **Links:** https://rmmh.github.io/pokeca/ ; https://github.com/rmmh/pokeca/blob/master/battle/sim.ts

### 11. Mid-game starting positions from replays
- **Who / when:** Bene and pre, 2022-08-04.
- **Idea:** Bene built a tool to replay a battle up to some turn and try a different move from there. It worked badly because the client-side state differs from the server state. pre's notes:
  - PS recreates battles from the starting seed plus the input log.
  - Serializing the Battle object (about 30 KB) also works.
  - For short games, replaying from the start can be faster than parsing a snapshot.
  - From a replay you only know an information set, so the hidden parts must be sampled before a battle can be instantiated.

  For ppokemon: build training and evaluation start positions from human VGC replays. Sample the hidden information from the belief tracker, then replay the public action log. Also compare the cost of cloning engine state against the cost of replaying.
- **Evidence:** Bene's prototype was very unreliable. No numbers beyond the 30 KB size.
- **Fit for ppokemon-rl:**
  - Component: new (replay-derived start states); also extends determinization for search.
  - Impact: M. Effort: M.
  - Why: exposes the agent to realistic human mid-game positions that self-play rarely reaches.
- **Links:** none public for the replay tool.

### 12. Audit observations for side channels and missing events
- **Who / when:** pre and lighthouse64, 2022-05-13 to 2022-05-24.
- **Idea:** Several kinds of leak or gap came up:
  - **Nicknames** can leak species information. pre wanted a Nickname Clause mod so the sim never leaks it.
  - **Illusion** forces every earlier event to be re-attributed to the real mon once it is revealed. That is why lighthouse64 stores every event with its context.
  - **`-hint` lines** in PS help humans but not machines.
  - **`cant` actions** are not recorded by the PS client. They are needed, for example, to know whether Stomping Tantrum gets its boost.

  pre's principle: the engine should emit true information, and each consumer decides what to drop. For ppokemon's CTS masking:
  - Test that no observation feature (nickname, slot order, request fields) carries hidden information.
  - Check that the tracker records failed and blocked actions.
- **Evidence:** Anecdotes; nothing measured.
- **Fit for ppokemon-rl:**
  - Component: extends CTS masking and the belief tracker.
  - Impact: M. Effort: L.
  - Why: leaks silently inflate evaluation against honest opponents.
- **Links:** https://github.com/pkmn/ps/tree/master/client ; https://github.com/gigalh128/Chinchow-Battle-Analyzer/blob/847466d70436f93f6e87cd4d040574f8c044c10b/analyzer-js/parser.js#L1901

### 13. Win-matrix anomalies as a bug detector
- **Who / when:** Scaevolus, 2022-07-18; lighthouse64, 2022-07-05.
- **Idea:** Rendering the full matchup matrix made bugs obvious at a glance, such as a Mewtwo losing to an Ivysaur. lighthouse64 also spotted odd cells:
  - Caterpie vs Metapod looked asymmetric, but that was only the colour palette.
  - Bulbasaur vs Charmeleon was explained by Counter in Charmeleon's set.

  For ppokemon: periodically render species and set win matrices, plus per-matchup changes between checkpoints. Outliers flag bugs in the engine, the environment wrapper or the policy, and complement the fuzz campaign.
- **Evidence:** Qualitative.
- **Fit for ppokemon-rl:**
  - Component: extends evaluation tooling.
  - Impact: L-M. Effort: L.
  - Why: a cheap visual check that catches bugs other tests miss.
- **Links:** https://gist.github.com/f318deeb153227e2412760a83dbf669b

### 14. Roll-scripted tests with a fixed RNG
- **Who / when:** pre, 2022-05-20 to 2022-06-09.
- **Idea:** pre writes tests that script exact RNG outcomes (FixedRNG) to force rare procs:
  1. Run them against PS first, to learn which rolls PS makes.
  2. Port them to his engine and run them in both PS-compatible and cartridge modes. Example: on PS, Whirlwind advances the RNG twice and can miss; on the cartridge it does neither.
  3. Compare runners exhaustively to find where they diverge.

  The engine is off-limits for ppokemon, but the same trick fits the RL-side code. Scripted-roll battles can unit-test the belief tracker, aux-head labels and CTS reveal tracking on rare events: crits, misses, multi-hit moves and item procs.
- **Evidence:** pre's practice; no numbers.
- **Fit for ppokemon-rl:**
  - Component: extends the test suite, not the engine.
  - Impact: L-M. Effort: L.
  - Why: catches rare-event bugs in RL-side code. Only possible if `ppk_py` exposes seed or roll control.
- **Links:** https://github.com/pkmn/engine

### 15. Heuristic team-generation baselines
- **Who / when:** pre, 2021-12-13; Maxouille and an anonymous user, 2022-07-25; Bene, 2022-08-04.
- **Idea:** Several simple generators were mentioned:
  - `@pkmn/predictor`, planned and based on usage stats.
  - Doublewise's team-building tool.
  - Maxouille's method: repeatedly add the mon that walls most of the team's current weaknesses.
  - Sampling from published sample teams, with movesets weighted by usage stats.
  - Bene's draft-league composer, which ranks candidates by role counts such as hazard setters.

  These could seed or diversify the RC pool, or provide cheap varied opponents for team-preview robustness.
- **Evidence:** None.
- **Fit for ppokemon-rl:**
  - Component: extends the RC team pool.
  - Impact: L. Effort: L.
  - Why: cheap sources of diversity.
- **Links:** http://doublewise.net/pokemon/team_building/ ; https://github.com/FullLifeGames/team-composer ; https://fulllifegames.com/Tools/TeamComposer/

### 16. A frozen benchmark gauntlet (no bot leaderboard exists)
- **Who / when:** Chris, 2021-06-18; pre, 2021-06-19.
- **Idea:** Chris asked for an ACME-style Python environment with a ready-made state representation, action space and distributed training. pre's reply:
  - He pointed to poke-env and leftovers-again.
  - The most successful bots he knew used neither.
  - No good ranked leaderboard of bots exists.

  For ppokemon: keep a frozen gauntlet so results stay comparable across runs, and consider publishing it. It would contain:
  - random, max-BP and heuristic bots;
  - poke-env and Foul Play;
  - past checkpoints;
  - fixed seeds and fixed teams.
- **Evidence:** None.
- **Fit for ppokemon-rl:**
  - Component: already has these benchmarks; extends evaluation methodology.
  - Impact: L. Effort: L.
  - Why: fixed opponents, seeds and teams make results comparable over time.
- **Links:** https://github.com/hsahovic/poke-env ; https://github.com/dramamine/leftovers-again ; https://github.com/deepmind/acme

## Negative results and pitfalls
- **Slow sim:** omniscient MCTS on top of PS worked but ran too slowly, which prompted a from-scratch engine. (pre, 2021-01-29)
- **Noisy matchups:** 100 random-AI games per pair are noisy. Bulbasaur scored 14% vs Charizard and 13% vs Charmander, which was put down to noise; matchup estimates need confidence intervals. (Scaevolus and lighthouse64, 2022-07-05)
- **Speed ties:** PS advances the RNG about 13 times per turn during a speed tie, purely from internal events. (pre, 2022-05-19)
- **Biased RNG doesn't matter:** a chi-square test found PS's biased Metronome and damage-roll sampling is statistically good enough. (pre, 2022-05-20)
- **Storage blow-up:** per-matchup moveset optimization was abandoned when its database reached 40 GB. (Scaevolus, 2022-07-24)
- **Replay what-if tool failed:** client and server battle states differ too much to resume from a client replay. (Bene, 2022-08-04)
- **PS protocol race:** a `|request|` can arrive before the battle information, and PS is racy in general. A harness that runs benchmarks over PS must cope with this; see PS issue 8546. (Scaevolus and pre, 2022-07-08)
- **Damage calc lacks accuracy:** `@smogon/calc` ignores accuracy, so expected damage must be multiplied by accuracy and crit rate by hand. (pre, 2022-07-08)
- **Seeds aren't recoverable:** PS passes the seed down only in testing, and team generation leaks only a few `Math.random` advances. lighthouse64 could replicate RNG advances from his own logs, but nothing useful could be inferred in real play. (pre and lighthouse64, 2022-05-27)
- **Coarse HP bars:** the Gen 4 in-game HP bar has 48 pixels and behaves oddly at 0–2 pixels. Blissey shows the same bar at 1/651 and 21/651 HP. An agent reading the real in-game bar gets a much coarser observation than PS's percentage. (lighthouse64, 2022-08-01 to 2022-08-07)
- **Unfinished projects:** EPOké, `@pkmn/predictor` and 0 ERROR were all unfinished in this window. pre said ML work was at least two years away. (pre, 2022-05-23)
- **PS inaccuracy:** a random-battles analysis tool stalled because PS's mechanics were inaccurate. (lighthouse64, 2022-08-04)
- **Moving target:** the random-battle set generators change often, so tools built on them are hard to keep current. (pre, 2022-05-27)

## Debates and disagreements
- **Smarter heuristic AI vs more random playouts for matchup evaluation.** Scaevolus wanted a heuristic AI to evaluate movesets. pre preferred more random playouts, or MCTS. (Scaevolus vs pre, 2022-07-07 to 2022-07-08)
- **Inference vs playouts.** pre argued with himself whether tighter inference beats more playouts and called it 50/50 for AI use. (pre, 2022-08-04)
- **Correct mechanics vs PS mechanics.** pre's bot will decide using correct cartridge mechanics, so its play will diverge on PS. He judged most divergences to be rare niche situations (about 1%) and would rather replace PS than imitate it. The ppokemon engine matches PS bug-for-bug, so if the eventual target is the Champions game itself, the same issue applies in reverse. (pre, 2022-05-24)
- **Level normalization.** Scaevolus level-normalized mons to balance matchups. pre warned this pushes results toward 50/50 and goes against player expectations; he noted that the random-battles team tunes levels from win rates. (Scaevolus vs pre, 2022-07-05)
- **Abilities vs natures.** pre and Scaevolus agreed that natures (±10%) are marginal while abilities such as Huge Power or Drizzle can make a set work. lighthouse64 added that stat-lowering moves and Intimidate matter more in formats without switching. Confidence for VGC is low, since natures set speed tiers there. (2022-07-10)
- **How to reverse the damage formula.** lighthouse64 inverted the formula analytically; pre preferred bracketed binary search. (lighthouse64 vs pre, 2022-01-17)
- **What the engine should emit.** pre was torn between the engine emitting true information for consumers to filter, and the protocol hiding it to prevent leaks. (pre, 2022-05-24)

## Resources mentioned
- pkmn/0-ERROR `docs/RESEARCH.md`, a list of Pokémon AI sources. (pre, 2022-05-23 and 2022-07-07)
- pkmn/engine: the Zig Gen 1 engine with its `-Dshowdown` mode, `PROTOCOL.md`, and a `RESEARCH.md` list of simulators. (pre, 2022)
- EPOké `spreads`, which turns stats into spread ranges. (pre, 2021-01-29, 2021-12-09 and 2022-08-04)
- `@pkmn/smogon` sets and stats JSON (e.g. `gen1.json`, `gen1ou.json`, `gen11v1.json`) and data.pkmn.cc. (pre, 2021-12-13 and 2022-07-05)
- `@pkmn/stats`, pre's rewrite of the Smogon usage-stats processor, which he expected to be about 100× faster. (pre, 2021-12-09)
- `@pkmn/dmg` `PARSING.md`, an exhaustively tested text language for specifying damage calcs. (pre, 2021-01-29)
- `@pkmn/protocol`, which documents the whole PS protocol, plus `@pkmn/client` and `@pkmn/view` (ChoiceBuilder, LogFormatter). (pre, 2021-05-30)
- pkmn-archive/test-ps-sim, an example of driving PS streams and replaying turns. (pre, 2021-10-05)
- poke-env, leftovers-again and DeepMind ACME. (Chris and pre, 2021-06-18 to 2021-06-19)
- Chinchow Battle Analyzer: a protocol parser, stat calculator and Illusion handling. (lighthouse64, 2022-02-02 and 2022-05-13)
- Stalruth's set-reverser stat calculator. (pre, 2021-12-09)
- rmmh/pokeca: `sim.ts`, `opt.ts`, and win matrices for every generation. (Scaevolus, 2022-07-05 to 2022-07-25)
- Smogon thread "Pokemon rankings: Wobbuffet is #503", an older proof-style 1v1 ranking. (pre, 2022-07-05)
- pokeemerald `battle_factory.c`: the Battle Factory AI is smarter than a random-move AI. (Scaevolus, 2022-07-25)
- An ML reading list shared as an HTML attachment. (anonymous user, 2022-07-25)
- Random-battles Gen 1 level scaling in `pkmn/ps` `randoms/src/gen1.ts`. (lighthouse64 and pre, 2022-07-05)
- Doublewise team building and `@pkmn/predictor`. (pre, 2021-12-13)
- Bene's team-composer. (Bene, 2022-08-04)
- Technical Machine, an expectiminimax bot, cited as the depth-search counterpoint to MCTS. (pre, 2022-05-13)
