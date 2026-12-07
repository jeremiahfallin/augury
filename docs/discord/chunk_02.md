# Chunk 2: 2022-08-18 to 2023-03-01
The channel was dominated by pre building the pkmn Zig engine: the gen 1 to gen 2 implementation, fuzzing, PS-compatibility work (speed ties, RNG), and C/Node/WASM bindings. Most of the bot-relevant material comes from that thread. It covers engine throughput, controlling chance outcomes, MCTS parallelism, and Technical Machine's search and evaluation (obi). A second large thread covered randbats set statistics (roles, sampling the generator) and the flaws in PS/Smogon usage stats (lighthouse64, Madamadam, pre). Team building and team prediction came up briefly (Maxouille). Neither MildThings nor nessiedev appears anywhere in this chunk. There was very little ML: nobody reported a trained bot or a win rate.

## Ideas

### 1. Opponent sets as a mixture over discrete roles, filtered by what is revealed
- **Who / when:** pre, kelrocks, yoissy, lighthouse64; 2022-12-13/14, 2023-01-05 to 01-07
- **Idea:** Don't keep one aggregated per-species distribution. Model each opponent Pokémon as a mixture over roles (archetype sets), each with its own move/item/ability/tera/spread statistics and a prior weight. While little is known, show the mixture-weighted aggregate. As moves, tera or items are revealed, drop the roles that are inconsistent and renormalize, so the remaining slots sharpen quickly. Estimate role and set statistics by sampling the actual generator many times (pre used about 100k teams) rather than trusting published set lists. pre also planned to fold inference into the client state tracker, so that inferred and observed state live in one place.
- **Evidence:** Shipped in pkmn/randbats and the tooltip extension (v1.4.0, Jan 2023). In the gen 9 generator every role is equally likely except the rarer Tera Blast role (only one per team). pre found 100 samples untrustworthy and needed about 100k. A community poll on showing per-role breakdowns came out about 65% in favour.
- **Fit for ppokemon-rl:** extends CTS priors / belief heads / Bayesian set tracker. Impact H, effort M. Under Closed Team Sheets a role mixture (e.g. clusters of RC-pool sets per species) with hard elimination on reveals is a cheap, well-calibrated prior for determinized search worlds. It also suits doubles, where 2 to 4 reveals per turn come in.
- **Links:** https://github.com/pkmn/randbats ; https://github.com/pkmn/randbats/releases/tag/v1.4.0 ; https://www.smogon.com/forums/threads/pok%C3%A9mon-showdown-randbats-tooltip.3686306/post-9434733

### 2. Joint and conditional set priors, not independent marginals
- **Who / when:** Maxouille 2022-10-04; Yak Attack 2022-12; pre and kelrocks 2022-12-13 to 12-20; lighthouse64 2022-12
- **Idea:** Set components are correlated within a Pokémon (e.g. P(Stealth Rock on Landorus | Leftovers)) and across the team (teammates, leads, checks). Generators also apply team-level constraints and rejection, such as one Tera Blast user per team, so per-species marginals computed in isolation are biased. Maxouille's plan: collect many (replay, team paste) pairs, improve the reverse damage calc with them, then mine correlations between in-game plays and the true sets. Yak Attack wanted correlations among mons, moves, spreads, teammates, leads and items from logs. Full conditionals cost about n² space, so condition only on the variables that matter.
- **Evidence:** Mostly plans. pre notes the randbats generator now relies heavily on team-level rejection. lighthouse64 suggested on-the-fly rejection sampling conditioned on reveals; pre rejected it for the browser as too slow (100k samples) and too heavy a dependency (@pkmn/sim).
- **Fit for ppokemon-rl:** extends the Bayesian spread/item tracker and CTS priors. Impact M-H, effort M. For VGC the item clause and teammate synergy make joint sampling (whole-team rejection or conditioning on seen teammates) more accurate than independent per-slot draws. Behaviour-conditioned updates (what an opponent's actions imply about its set) are also a natural target for the belief heads.
- **Links:** https://github.com/Petuuuhhh/ADV-Better-Usage-Stats ; https://github.com/Petuuuhhh/Gen-3-OU/tree/main/Battle-Log-Statistics

### 3. Technical Machine's search: expected value over a predicted opponent distribution, with a two-layer evaluation
- **Who / when:** obi (Technical Machine), pre, Scotteh; 2023-02-27, 2023-02-28
- **Idea:** TM gives each opponent action a probability, scores each of its own responses with a full, exact expansion of chance outcomes (no Monte Carlo), and plays the best expected response. Its one recent change was to predict the opponent instead of assuming the opponent knows its move (paranoid minimax). Its evaluation has two layers. The lower layer is deliberately tiny: entry hazards, whether each Pokémon is still hidden (gens without team preview), and HP. The upper layer simulates a 1v1 battle for every pairing of Pokémon across the two teams to some depth, then applies the lower layer. TM also keeps a sizeable transposition table and planned to go multi-threaded on 32 cores, plus a server for TM self-play.
- **Evidence:** Long-running bot, no numbers given in this chunk. obi said it is not the approach he thinks is best, only the one he had.
- **Fit for ppokemon-rl:** extends value-net inputs and team preview. Impact M, effort M. The move from paranoid minimax to prediction is already covered by the Nash matrix search. The pairwise matchup-simulation layer is new: a precomputed my-6 × their-6 matchup matrix (damage, speed, KO turns) as entity-pair features could help team preview and the value net, as could 2v2 pairings for doubles.
- **Links:** https://github.com/davidstone/technical-machine

### 4. Speed-tie-aware speed-order inference, tested by fuzzing with all speeds equal
- **Who / when:** pre; 2023-01-10 to 01-20
- **Idea:** Speed ties are where simulators quietly differ: the order of residuals and events, and where the RNG is consumed. pre stopped trying to match PS's speed-tie RNG. He patched PS (about 6 lines) to match cartridge ordering, then stress-tested by fuzzing with every Pokémon set to the same speed. His view is that a bot needs the end behaviour of ties, not RNG-advance fidelity.
- **Evidence:** The equal-speed fuzzing exposed several ordering differences (speedSort in eachEvent/residualEvent, handler priorities); these were fixed in the engine tests.
- **Fit for ppokemon-rl:** extends the Bayesian spread tracker (speed-order filtering). Impact M, effort L. In doubles (Tailwind and Trick Room mirrors, common speed tiers) treat observed ties as 50/50 rather than a hard constraint so the speed filter cannot rule out the true spread. An equal-speed scenario set is a cheap regression test for the tracker.
- **Links:** https://pkmn.cc/ps-speed

### 5. Use the engine itself as the damage calculator, and find which inputs matter by toggling them
- **Who / when:** pre 2022-11-09; Maxouille and lighthouse64 (reverse calc) 2022-10-04 and 2023-01-30
- **Idea:** Run 1v1 engine battles with the damage roll fixed to get exact damage, so the calc always agrees with the simulator. To learn which hidden inputs affected a result ("relevance"), rerun with each input dropped or changed (e.g. with and without Choice Band) and see whether the output changes. Reverse damage calc (from observed damage to the attacker or defender's spread and item) was the basis of Maxouille's usage and team work.
- **Evidence:** Design idea from pre for @pkmn/dmg. Maxouille used lighthouse64's reverse calc for the team that qualified for OLT (see idea 9).
- **Fit for ppokemon-rl:** extends the belief tracker's damage filtering. Impact M, effort L-M. Using ppk_py for the calc guarantees bug-for-bug agreement with the battles. Relevance checks show which hidden variables an observation actually constrains, so only those posteriors get updated.
- **Links:** https://github.com/Corvimae/relicalc (another reverse-calc tool, 2022-12-25)

### 6. Control chance outcomes in search with a scripted RNG, rather than removing randomness
- **Who / when:** pre and aed3; 2022-12-23
- **Idea:** Give the search engine a "FixedRNG" that chooses each chance outcome (hit or miss, crit, roll, secondary effect) at chance nodes, instead of an engine with the RNG stripped out. Propagating every roll through a turn is far too expensive. Propagating only the minimum and maximum damage rolls is not enough, because of integer overflow and threshold effects between them.
- **Evidence:** pre's engine design; aed3's engine instead aimed to remove RNG for modern gens. No measured search results.
- **Fit for ppokemon-rl:** extends CRN and determinized worlds. Impact M, effort M. If ppk_py can seed or force outcomes, the matrix search could enumerate a few high-impact chance branches (crit/no-crit, miss, a few roll buckets) per joint action with exact weights instead of sampling. Any engine-side hook is a request to the engine's maintainers.
- **Links:** https://github.com/pkmn/engine/blob/main/docs/DESIGN.md

### 7. Engine throughput is the budget for search: measure it, and use "fast but slightly off" modes
- **Who / when:** pre; 2022-09-20/21, 2022-10-04/05, 2022-12-23, 2023-02-28
- **Idea:** pre's gen 1 engine played 60-70k random battles per second single-threaded (14-15 µs each) against about 43 per second for PS (23 ms), a ratio of about 1454x. Turning off spurious RNG advances and an expensive check took it from 17 to 12.8 µs per battle, and an M1 machine reached about 110k per second. The whole gen 1 battle state is 384 bytes (exactly 6 cache lines); gen 2 is expected to be about 8. For AI use he argued speed beats perfect accuracy ("80% correct" still helps, since more samples win). His tips: hard-code niche handlers or only look them up when the relevant Pokémon are present, and follow data-oriented design. For doubles he and obi would first waste the second active slot in singles, then template it later. pre's caveat for benchmarks: compare the exact same seeds and decisions, otherwise you compare different battles.
- **Evidence:** Numbers as above. pre concluded a strong MCTS agent "will be possible" and compared this with a chess MCTS paper's 27,356 playouts per second.
- **Fit for ppokemon-rl:** extends search budget and evaluation. Impact M, effort L to measure. Benchmark ppk_py clone and step cost per joint action in doubles to size K and the number of worlds. Any lighter "search mode" (no protocol or log output) would have to be requested from the engine maintainers.
- **Links:** https://pkmn.cc/debug.html ; https://media.handmade-seattle.com/practical-data-oriented-design/

### 8. Parallelize at the root: independent searches per core, merged at the end
- **Who / when:** pre, obi, Scotteh; 2023-02-27, 2023-02-28
- **Idea:** Root parallelism means each worker runs its own search (own seeds or worlds) and only the root statistics are combined. pre called it relatively easy and planned to use it. Leaf or tree parallelism needs shared memory: it is impossible across browser Workers, and SharedArrayBuffer synchronization looked too costly, though WASM threads might change that. obi planned multithreading TM on 32 cores.
- **Evidence:** Plans only.
- **Fit for ppokemon-rl:** extends the matrix search. Impact M, effort L. Determinized worlds are naturally independent, so solve the per-world K×K games on separate cores and average them. On tower, keep it within server/run.sh's CPU set.
- **Links:** none

### 9. Team building as team prediction: greedy n+1 teammate selection by simulation
- **Who / when:** Maxouille 2023-01-30; pre 2023-01-30, 2023-02-24
- **Idea:** Maxouille qualified for OLT with a team built by an algorithm (made by uphase / "Nico de vang"). His own version started by choosing the best (n+1)-th Pokémon for a given set of n partners using simulations; he then moved to scraping tournament replays. pre: team building "is just team prediction" and a required step for his 0 ERROR bot. He would seed sample teams and use AI assistance, and said LLMs are not the answer for team building.
- **Evidence:** An OLT qualification with an algorithmic team; no numbers.
- **Fit for ppokemon-rl:** extends the RC team pool and Nessie-style mutations. Impact M, effort H. Grow or repair teams greedily by simulated win rate against the league. For doubles, score pairs and cores (lead pairs) rather than single slots.
- **Links:** none

### 10. Lead statistics for team-preview prediction
- **Who / when:** Madamadam and pre; 2023-01-27
- **Idea:** @pkmn/stats computes a Pokémon's lead share as its lead count over all leads. That differs from "how often it leads given it is on the team". pre said Technical Machine uses these lead statistics to refine its team prediction, and that serving AI team prediction is one of @pkmn/stats's two goals.
- **Evidence:** Definition debate only.
- **Fit for ppokemon-rl:** extends the team-preview pairwise head and the CTS beliefs. Impact M, effort L-M. VGC preview means predicting which 4 the opponent brings and which 2 lead. Empirical P(bring) and P(lead | brought), conditioned on the opponent's six, from RC replays or self-play, could be an auxiliary target or a prior for the preview head.
- **Links:** https://www.smogon.com/stats/2021-05/leads/gen1ubers-1500.txt

### 11. Scout known opponents from their replays, with fallbacks
- **Who / when:** Maxouille and pre; 2022-12-21/22
- **Idea:** Find the opponent's earlier replays that used the same six Pokémon and pre-fill their sets from them. When a reveal contradicts that, fall back to common Smogon sets, then to usage statistics.
- **Evidence:** Proposed for a battle-assistant extension; not built in this chunk.
- **Fit for ppokemon-rl:** new and optional. Impact M for ladder or tournament play against repeat opponents, effort M. It is a per-opponent CTS prior layered above the generic role mixture (idea 1).
- **Links:** none

### 12. Shallow search plus a good leaf evaluation, rather than deep exhaustive expansion
- **Who / when:** pre, aed3, Scotteh, obi; 2023-02-27
- **Idea:** pre argued that expanding every probability (expectimax) fails because the tree is too deep. His plan is "lots of playouts", with AlphaZero-style value and policy networks as the fallback or improvement. aed3 called full expansion terrible for doubles but possibly workable for singles. Scotteh: you don't need to search deep with a good enough static evaluation at the leaves.
- **Evidence:** Opinions; no experiments.
- **Fit for ppokemon-rl:** already has it (a 1-turn matrix search plus value net, with selective depth 2). Impact L, effort none. This supports the current design for doubles, where the branching factor is much larger.
- **Links:** https://www.smogon.com/forums/threads/implementing-mcts-for-ps.3707267/post-9323858

### 13. Paired-seed evaluation for comparisons
- **Who / when:** pre; 2022-09-21
- **Idea:** When comparing two engines or two agents, play the same battles: same seeds, and the same decisions where possible. Otherwise variance from different battles hides the difference.
- **Evidence:** pre's caveat on his first speed numbers; his benchmark harness fixes it.
- **Fit for ppokemon-rl:** extends the Bradley-Terry tournaments and benchmarks. Impact M, effort L. Use paired seeds with sides swapped (A vs B on seed s, then B vs A on seed s) in round-robins and in benchmarks against Foul Play to cut the games needed for a given Elo confidence.
- **Links:** none

### 14. A fixed, diverse position set sampled from battles, for training and regression tests
- **Who / when:** Scotteh; 2023-02-26
- **Idea:** To get varied training states, Scotteh patched PS's Battle.nextTurn to dump about 20% of turns at random, always including the first and last turn, then ran the random-battle script.
- **Evidence:** It worked as his data source; no model results reported.
- **Fit for ppokemon-rl:** extends value calibration and search tests. Impact L-M, effort L. Freeze a few thousand sampled mid-battle doubles positions, with Monte Carlo value labels, as a fixed benchmark for value-head calibration and search-policy drift between runs.
- **Links:** none

### 15. Model the exact HP information the observation gives
- **Who / when:** lighthouse64 and pre; 2022-08-18
- **Idea:** lighthouse64 researched how the in-game HP bar (its pixels, and the length of its drain animation in older gens) leaks more exact HP than players realise, and argued simulators should account for it; he also pushed reverse damage calculation. pre's position: the PS HP-percentage display is a policy choice, and the leak matters only if it can be shown to work on real replays.
- **Evidence:** lighthouse64's research video and post; a policy debate, no bot numbers.
- **Fit for ppokemon-rl:** extends the belief tracker's damage filtering. Impact M, effort L. (Reviewer inference:) the opponent's HP in PS-style observations is rounded, so the damage filter should model the exact rounding interval. Treating the rounded value as exact can wrongly eliminate true spreads, and treating it too loosely discards information.
- **Links:** https://www.smogon.com/forums/threads/past-gens-research-thread.3506992/#post-5878612

### 16. Build usage priors carefully: rating coverage and weighting are flawed
- **Who / when:** lighthouse64, pre, Madamadam, Antar's method as discussed; 2023-01-04/05
- **Idea:** If usage statistics are used as priors, know how they are made. Only about 25-30% of PS ladder battles carry ratings; 69-74% had a ladder error on the sampled days. Smogon weights each team by `(erf((rating-cutoff)/deviation/sqrt2)+1)/2` on provisional Glicko, with weight 0 if deviation > 100 and cutoff > 1500, which favours high-deviation players. lighthouse64 (12-page PDF) argued for GXE-based weighting and showed exploits, such as alts inflating a niche Pokémon. pre's idea: reconstruct the missing ratings by replaying Glicko over all logs. The 1500-cutoff stats are the most useful. pre's @pkmn/logs pipeline produced all reports for a month in under 20 minutes, against 48 hours for Smogon-Usage-Stats.
- **Evidence:** Analyses of 2021/2022 stats files (e.g. a gen1ubers month with one battle, a gen 3 UU anomaly).
- **Fit for ppokemon-rl:** relevant if PS or Champions ladder stats feed the CTS priors. Impact L-M, effort L. Prefer tournament (RC) data or your own weighting over raw weighted usage.
- **Links:** https://www.smogon.com/forums/threads/weighted-stats-faq.3478570/ ; https://github.com/pkmn/stats/blob/main/FAQ.md#what-could-be-changed-to-make-pkmnstats-more-efficient-for-large-customers ; lighthouse64's ps-usage-notes.pdf (Discord attachment, 2023-01-07)

### 17. Rank pool members by mirror-excluded win rate
- **Who / when:** Madamadam, pre; 2023-01
- **Idea:** Madamadam proposed win rate excluding mirror matches as a tiering signal. pre preferred weighted usage for non-random metas.
- **Evidence:** Discussion only.
- **Fit for ppokemon-rl:** extends team-pool sampling and PFSP. Impact L, effort L. When weighting RC pool teams or species for training or mutation, win rate with mirrors excluded avoids the 50% pull of mirror matches.
- **Links:** none

### 18. Exhaustive-coverage scenario runner, and legality from the perceived state
- **Who / when:** pre; 2023-02-26
- **Idea:** pre's integration tests use PS's ExhaustiveRunner, which cycles through many moves, items and abilities and explores interactions far better than random fuzzing, and feeds its inputs to the engine. One problem: RandomPlayerAI only sees the perceived state, so it sometimes makes "unavailable" choices. pre's fix was to drop inputs that are not in the engine's `choices`.
- **Evidence:** Working approach in the engine's test suite.
- **Fit for ppokemon-rl:** new for the testing layer. Impact L-M, effort L. Run coverage scenarios (every move, item and ability in the format) through the observation encoder, CTS masking and belief tracker, so leaks or crashes on rare effects surface. Bots acting from a perceived state need a fallback for rejected choices in Showdown benchmarks.
- **Links:** https://github.com/pkmn/engine/blob/main/src/test/showdown/helpers.ts#L53-L185

### 19. Validate generated sets for legality
- **Who / when:** pre; 2023-03-01
- **Idea:** pre floated an API that takes a PS set (JSON), runs it through AutoLegalityMod and validates it with PKHeX, for strict legality (PS does not fully validate, e.g. PIDs and Poké Balls in old gens). He noted the PS export format cannot represent some states.
- **Evidence:** Idea only.
- **Fit for ppokemon-rl:** extends Nessie-style mutations and the Pokédex-legal CTS sampling. Impact L, effort M. Useful only if mutated sets drift outside what Champions allows.
- **Links:** https://github.com/kwsch/PKHeX ; https://github.com/smogon/pokemon-showdown/blob/a0d8dd36580a564f4b0bada7452fadec593d6222/sim/TEAMS.md

## Negative results and pitfalls
- Published randbats set lists are wrong ("lie"), because generator heuristics hard-code or cull moves; 100 samples are not trustworthy and pre used about 100k generated teams (pre, 2022-12).
- Generators apply team-level constraints and rejection (one Tera Blast user per team), so per-species marginals computed alone are biased (pre and kelrocks, 2022-12-13 and 12-20).
- Only about 25-30% of PS ladder battles carry ratings, and the Smogon weighting favours high-deviation players and is exploitable with alts (lighthouse64 and pre, 2023-01-04/05).
- Wikis (Bulbapedia, Smogon dex) are often wrong on mechanics; the disassembly and cartridge tests are the truth, e.g. Transform vs Fly/Dig (pre, 2022-11).
- PS damage rolls depend on its event architecture, and tracking PS seeds is not worth it (pre, 2022).
- pre gave up matching PS's speed-tie RNG and patched PS instead; equal-speed fuzzing found several ordering bugs (pre, 2023-01-10 to 01-20).
- Deviating from the cartridge's control flow kept causing bugs (e.g. a missing check in IncrementMovePP, pre 2022-12-28); type-effectiveness check order matters in gen 1 (pre, 2023-01-17).
- Propagating only min and max damage rolls through a turn is insufficient, because of overflow and threshold effects (pre, 2022-12-23).
- PS's RandomPlayerAI picks unavailable choices because it only sees the perceived state (pre, 2023-02-26).
- PS's Revival Blessing implementation broke protocol output and the pkmn releases (pre, 2022-12).
- The S/V Battle Stadium was reported to use the same RNG seed for every battle (pre, 2022-11-27).
- PS has bugs in basic mechanics, e.g. a missed Explosion did not faint the user in gen 1 (pre, 2022-09-21).
- Leaf-parallel MCTS is impossible in the browser without shared memory, and SharedArrayBuffer synchronization looked too expensive (pre, 2023-02-27).
- Running 100k generator samples in a browser extension is too slow and @pkmn/sim is too heavy a dependency (pre, 2022-12).
- PS has too many formats to sustain ladders; about 10k battles a month are needed per format (pre, 2022-11-28), and randbats is over 50% of games (pre, 2023-02).

## Debates and disagreements
- Accuracy vs speed: pre says that for an AI, speed beats perfect fidelity ("80% correct" is fine). He also says foundational simulators must be accurate because everyone downstream inherits their errors. lighthouse64: inaccuracy ruins analysis (2022-12-23, 2023-02-27).
- Search style: pre favours MCTS with many playouts, then networks; obi's TM uses exact expectimax-style scoring; aed3 says full expansion fails in doubles but may work in singles; Scotteh says a good static leaf evaluation makes depth unnecessary (2023-02-27).
- Showing randbats roles separately or aggregated (yoissy and pre; a poll came out about 65% for roles, 2023-01).
- Precomputed set statistics vs on-the-fly rejection sampling conditioned on reveals (pre vs lighthouse64, 2022-12).
- Usage-stat weighting: GXE-based weighting (lighthouse64) vs the current Glicko/erf method; win rate excluding mirrors (Madamadam) vs weighted usage (pre) (2023-01).
- Lead statistic definition: share of all leads vs lead rate given the Pokémon is on the team (Madamadam vs pre, 2023-01-27).
- HP-bar information leakage and whether simulators should model it (lighthouse64 vs pre, 2022-08-18).
- Doubles data structures: template separate singles and doubles layouts, or always waste the second slot as the cartridge does (pre and obi, 2023-02-28).
- Zig vs Rust for engines: pre says Zig fits porting assembly and C, and that the borrow checker fights game engines (2022).

## Resources mentioned
- pkmn engine docs: DESIGN.md, RESEARCH.md, PROTOCOL.md (pre, 2022-09-09, 2022-12-23): https://github.com/pkmn/engine
- pkmn engine debug UI for binary battle states (pre, 2022-09-20): https://pkmn.cc/debug.html
- pkmn vs PS write-up and the PS speed notes (pre, 2023-02-28, 2023-01-06): https://pkmn.cc/pkmn-vs-ps ; https://pkmn.cc/ps-speed
- 0 ERROR research list of prior Pokémon bots (pre, 2023-02-27): https://github.com/pkmn/0-ERROR/blob/main/docs/RESEARCH.md
- Smogon thread "Implementing MCTS for PS" (lighthouse64 citing pre, 2022-10-04): https://www.smogon.com/forums/threads/implementing-mcts-for-ps.3707267/post-9323858
- Technical Machine (obi, 2023-02): https://github.com/davidstone/technical-machine
- pkmn/randbats set statistics and tooltip extension (pre, 2023-01): https://github.com/pkmn/randbats
- @pkmn/stats (BINARY.md, FAQ.md, OUTPUT.md) and @pkmn/logs for usage and team-prediction statistics (pre, 2023-01): https://github.com/pkmn/stats
- Smogon weighted-stats FAQ (2023-01-05): https://www.smogon.com/forums/threads/weighted-stats-faq.3478570/
- lighthouse64's usage-stats critique PDF (2023-01-07, Discord attachment ps-usage-notes.pdf)
- Yak Attack's (Petuuuhhh) ADV-Better-Usage-Stats and Gen-3-OU Battle-Log-Statistics (2022-12-07, 12-16)
- Showdex damage-calc extension (2022-09-03): https://www.smogon.com/forums/threads/showdex-an-auto-updating-damage-calculator-built-into-showdown.3707265/
- relicalc reverse damage calculator (2022-12-25): https://github.com/Corvimae/relicalc
- jsettlem's elo_world Pokémon Red battle scripts (2022-09-12): https://github.com/jsettlem/elo_world_pokemon_red/blob/master/battle_x_as_y.py
- binji's pokegb, a Game Boy emulator in under 500 lines (2022-09-13): https://binji.github.io/posts/pokegb/
- SAT/SMT by Example (Z3) (pre, 2022-09-25): https://sat-smt.codes/SAT_SMT_by_example.pdf
- Handmade Seattle, practical data-oriented design (pre, 2022-12-24): https://media.handmade-seattle.com/practical-data-oriented-design/
- pret disassemblies (pokered, pokecrystal, pokeemerald) as mechanics ground truth (pre, 2022-11 to 2023-01)
- PKHeX / AutoLegalityMod for set legality (pre, 2023-03-01): https://github.com/kwsch/PKHeX
- PS team formats doc TEAMS.md and SIM-PROTOCOL.md (pre, 2023-03-01): https://github.com/smogon/pokemon-showdown/blob/a0d8dd36580a564f4b0bada7452fadec593d6222/sim/TEAMS.md
- pre's PS log corpus, 2017-10 to 2022 (gen 1: 219,723 unique teams, 3,302 used by players above 1500), offered for reviewed k-anonymous aggregate jobs (pre, 2022-11/12)
- Old simulator logs: obi has about 1000 Shoddy Battle, 500 PO and 182 NetBattle logs; pre's NetBattle-to-PS converter (2023-03-01): https://github.com/pkmn-archive/converter/blob/main/converter.js
- poke-env, for running AI-vs-AI games easily (pre, 2022-12-19)
