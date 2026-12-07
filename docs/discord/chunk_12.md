# Chunk 12: 2026-06-10 to 2026-10-13
June to mid-September was mostly singles engineering. open-cover ran many RBY search/RL experiments on oak (MatrixUCB, PUCB, PExp3, replay ratio, Ataraxos rollouts), pmariglia tested Foul Play search changes with SPRT, Spreek worked on hidden information and luck, and kev's Jaxcalibur took #1 in gen9 randbats. From late September the Champions VGC bot wave arrived. Shao's mikumiku (Bo1 Closed Team Sheet) and MildThings/nessiedev's Nessie (Bo3 Open Team Sheet) both topped Reg M-C ladders, followed by sauce, rotomdotexe, wolfe and others. MildThings explained Nessie's value-plus-search design in unusual depth. The last weeks also covered ladder bot policy, bot-only ladders (pelle's vgc.ellep.dev, pre's Olympus Mons), fuzzing practice and engine-assisted team building.

## Ideas

### 1. Nessie's search: lazy double oracle plus selective deepening
- **Who / when:** MildThings/nessiedev, 10-03, 10-04, 10-05, 10-13.
- **Idea:** Each turn is a matrix game, but not every legal move is considered. Seed the ~3 best moves per side from the policy head (seeding 1–5 made no difference) and solve that small square. Then propose new candidates from the policy head and evaluate them only against moves that are in the current support. Ally-targeting moves are skipped, except for beneficial abilities, healing, drain and pivot moves; all legal moves are only enumerated in the 2v2 endgame. Leaves are deepened selectively, with custom ordering rules: some lines reach depth 4 while other weighted lines stay at depth 1. The final matrix is solved with discounted CFR (<<1% of search time), and the move is sampled from the believed Nash rather than taken by argmax.
- **Evidence:** Nessie topped the Reg M-C Bo3 OTS ladder. Challenge record: 1,250-586 games (68%) and 612-194 sets. It runs ~10k net calls/s on one core of a Mac Mini M4 (1 thread, ~1GB). Average leaf depth is ~1.6 on turn 1 and 3–5 in 3v3/2v2. 90% of time goes to feature encoding and inference, ~9% to mechanics and bookkeeping. He rejects alpha-beta: with chance and mixed equilibria, low-valued leaves (e.g. a Rock Slide that misses Charizard) still carry weight and need refining, so fail-high/fail-low cutoffs don't apply.
- **Fit for ppokemon-rl:** extends the double-oracle screening and selective depth-2 endgames; impact H; effort M. ppokemon already builds K×K matrices with RM+. Making the oracle lazy (new rows tested only against the support) and deepening only weighted cells is the cheapest route to more depth.
- **Links:** —

### 2. Cheap chance handling: median roll, KO/no-KO split, crit threshold
- **Who / when:** MildThings 10-03/10-04; pmariglia 07-16, 07-27.
- **Idea:** All damage uses the median roll, rounded up (≈ roll 9 of 16). An attack that can KO splits into two branches: a KO branch and a non-KO branch at the median non-KO roll. Crits branch only if the crit damage differs by more than 30% of the target's HP. Secondary effects and misses are branched. pmariglia applies kill/no-kill branching only at the root and its children, and uses the average roll elsewhere unless there is a KO chance.
- **Evidence:** Nessie's depth-1 search value vs full enumeration of every damage roll: RMS error ~0.3%, the best of comparable-cost branching schemes he tried.
- **Fit for ppokemon-rl:** extends the 1-turn matrix search and CRN; impact H; effort L–M. It cuts the number of determinized worlds and rollouts needed per cell; RMS against full enumeration is the validation metric.
- **Links:** —

### 3. Value targets: mix search value, final result and a smoothed future static eval
- **Who / when:** MildThings 10-03; open-cover 08-21/08-23; Spreek 08-20.
- **Idea:** Nessie trains the value head on a blend of three targets: the search value, the game result, and an exponentially weighted mean of its static eval over later turns, a TD(λ)-like smoothing. open-cover found 50/50 score + search-value targets beat pure score for the first time, but only at longer think times: +40 Elo at 4000ms, no gain at 400ms. Spreek's version mixes search eval with a luck-corrected outcome at λ 0.5–0.7 (see #8), though he said the gains peter out.
- **Evidence:** open-cover: +40 Elo at 4000ms, and only when data came from PExp3. Nessie: used in production; no ablation numbers.
- **Fit for ppokemon-rl:** extends value-head calibration and search distillation; impact H; effort L. PPO with end-of-battle reward gives a noisy value; blending in search values and a future-eval EWM lowers variance at almost no cost.
- **Links:** —

### 4. Value under policy-play differs from value under search-play
- **Who / when:** MildThings 10-05, 10-07.
- **Idea:** A position's value depends on whether the rest of the game is played by the raw policy or by search. Policy-play is weaker, which helps the side that is behind: a 90/10 search-play position is about 87/13 under policy-play, a logit ratio of roughly 1:1.17. His best policy-play has ~1% regret per move against search values, enough to lose 41.5-58.5 to search-play. Training the value head on policy-play games made it worse for search. His plan is an input flag ("game finished under policy vs search play"), training on millions of cheap policy games plus a few hundred thousand search games, then setting the flag to search at inference.
- **Evidence:** a policy-trained variant improved policy-play but hurt search-play, so he dropped it. The flag plan is untested.
- **Fit for ppokemon-rl:** new (affects PPO value plus search value net); impact H; effort M. ppokemon's value comes from PPO policy-play but is used inside Nash search, which is exactly this mismatch. A play-mode flag or a search-play calibration set would fix it.
- **Links:** —

### 5. Team preview as a 90×90 matrix game solved with the value net
- **Who / when:** MildThings 10-03, 10-13; open-cover 09-11; pmariglia 07-25, 09-12; sauce 09-12; Braindean 10-13.
- **Idea:** In doubles, bring-4-of-6 times choose-2-leads gives 6C2 × 4C2 = 90 options per side. Fill the 8,100 cells with one-shot value-net evaluations, refine the supported cells with search, solve, and sample. Nessie uses the same matrix logic as on normal turns, but on all 90×90 cells (he later stopped doing the full matrix). His support is typically 5–15 options per side, with the top option at 30–40%. He notes his engine systematically undervalues hidden information, so its preview mix is more concentrated than the true equilibrium. Braindean's site instead fills cells from 100+ rollout games per lead pairing and gets much flatter mixes (top option often ~10%). Other notes:
  - Exact LP: ~100ms at 10×10 and ~5s at 15×15, so open-cover used replicator dynamics or a GPU.
  - Spend the preview timer on this search.
  - pmariglia treats preview as a board state in the engine.
  - sauce separates the choose-4 decision from the lead decision.
  - Zoroark/Ditto slot order matters.
- **Evidence:** Nessie and pmariglia use it in production. Nessie and Braindean agreed on one headline matchup to within ~2% but disagreed strongly on leads.
- **Fit for ppokemon-rl:** extends the pairwise preview head (it becomes a prior or the seed for matrix search); impact H; effort M. sauce found half his lost ladder games were already below 50% at team selection, so preview is where a lot of Elo is.
- **Links:** https://www.smogon.com/forums/threads/trick-room-website-a-matchup-analyzer-and-more-to-come.3789736/

### 6. "Lying test" for memorization; drop species one-hots; perturb base stats and types
- **Who / when:** MildThings 10-03, 10-07, 10-08; open-cover 07-30.
- **Idea:** Diagnostic: relabel a species as an identical-stat twin (e.g. Farigiraf as "Oranguru", with the same stats, ability, item and typing) and check whether the eval moves. Nessie's moved ~0.05 logits, which is memorization, so he removed species one-hots. He kept ability, move and item one-hots (unique mechanics need them) alongside semantic features. Augmentation:
  - In about half of self-play games, multiply each base stat by N(1, 0.05) (elsewhere described as ±5–10%).
  - Mutate a small fraction of types, abilities, moves and items (e.g. a water-type Rillaboom).
  - Randomly chop and mix teams, and up-sample rare Pokémon.
  - Teams come from bulk-downloaded Regional OTS sheets with crudely imputed EVs.
  
  For CTS he suggests encoding base stats, typing, ability and movepool instead of species.
- **Evidence:** the 0.05-logit shift was measured. Nessie plays any team, including fakemons, and fine-tunes more easily after regulation changes. open-cover saw no difference going species-agnostic in RBY.
- **Fit for ppokemon-rl:** extends "Nessie-style" set mutations (already present) and the observation encoder; impact M–H; effort L. Running the lying test on ppokemon's nets is a cheap check for overfitting to the RC team pool.
- **Links:** —

### 7. Benchmark against Nessie and other VGC bots on pelle's bot-only ladder
- **Who / when:** pelle 10-11, 10-12; nessiedev 10-11, 10-12; Alex:D 10-12; pre 10-11, 10-13.
- **Idea:** vgc.ellep.dev is a Showdown-protocol, bot-only Reg M-C ladder for both OTS and CTS, with random-team or own-team modes. Onboarding instructions are at /llms.txt, and battle logs are available from GET /api/battles and /api/battles/<id>/log (rate-limited). Nessie is on it as "NessieOTS", playing random teams OTS. Bots should send keepalive pings. pre's Olympus Mons will run on a fixed-hardware Mac mini M6 (12 cores, ~12–14GB per bot, no pondering, Showdown timer), with Docker/OCI or prebuilt binaries, a stdin/stdout PS protocol plus a custom team message, Bayesian Bradley-Terry ratings, and blind paired matches. It will not support current-gen VGC at first, and Docker on macOS has no Metal GPU passthrough.
- **Evidence:** Alex:D's bot lost to Nessie. Several VGC bots joined within a day.
- **Fit for ppokemon-rl:** new benchmark (beyond Foul Play doubles); impact H; effort L–M. It is the only place to measure ppokemon directly against Nessie and other ladder-top VGC bots, in both OTS and CTS. Registering an account is Jeremiah's call.
- **Links:** https://vgc.ellep.dev/ , http://vgc.ellep.dev/llms.txt

### 8. Luck/skill decomposition and control variates for low-variance evaluation
- **Who / when:** MildThings 10-03, 10-05, 10-06; Spreek 07-22, 08-20.
- **Idea:** MildThings splits each game's result into named components:
  - Preview Judgement and Opponent blunder (off-equilibrium play).
  - Our deviation (~0), Action surprise and Belief surprise (wrong back Pokémon or spreads).
  - Judgement (eval slips; optimizer's curse).
  - Cell Luck: the value of the cell (their action × the row my RNG picked) minus the value of their column weighted by my mix. If their action is unobserved, assume the flattering one.
  - Intrinsic Luck: the static value of the resulting position minus the value of the cell.
  
  Spreek's control variate computes per-turn luck as the realized win probability minus the expected win probability over chance branches, then subtracts the summed luck from the result (clip [-0.5, 1.5]).
- **Evidence:** Spreek: ρ² of 10–20% with a hand-coded eval, 20–30% with a value net, 40–50% on close positions. MildThings: a good denoiser in self-play. On an 821-380 record, opponents gave ~50 extra wins through off-equilibrium play, won ~18 through better eval or hidden-info use, and Nessie was lucky by about +3.
- **Fit for ppokemon-rl:** new evaluation tooling (pairs with BT Elo); impact M–H; effort M. Variance reduction cuts the games needed per A/B, and the decomposition shows whether losses come from preview, eval or beliefs.
- **Links:** —

### 9. Paired swapped-team games with trinomial SPRT and targeted pools
- **Who / when:** pmariglia 08-28, 09-16, 09-24; pre 10-06, 10-13.
- **Idea:** Play two-game pairs in which the bots swap teams after game 1, and score each pair as win/draw/loss for a trinomial SPRT (like fishtest's pentanomial). A 420-380 record could hide very different pair distributions (35/15/350 vs 130/110/160). Test eval changes on a team pool where the feature matters. Use OpenBench-style infrastructure.
- **Evidence:** substitute eval change (40→75): 51.5% over >1000 games failed SPRT on the full pool, but passed W328 L247 on the 38 substitute teams out of 228. RM SPRTs: W1158 L1042 at 1000ms; W492 L404 at 2000ms; inconclusive at 4000ms.
- **Fit for ppokemon-rl:** extends BT Elo round-robins; impact M; effort L. Swapping teams removes matchup variance in VGC, and an SPRT stops tests early.
- **Links:** OpenBench (andygrant/openbench, chess.grantnet.us)

### 10. Nash-weighted weight averaging of snapshots to break cycles
- **Who / when:** MildThings 10-07.
- **Idea:** He saw an exploitation cycle among policy-play snapshots: B beat A 60%, C beat B 60%, A beat C 55%. Fix: solve the meta-game of pairwise scores, then build model D as the Nash-weighted linear combination of A, B and C's weights. D beat all three and was less exploitable.
- **Evidence:** a single experiment; it is not in the current Nessie.
- **Fit for ppokemon-rl:** extends the PFSP league and snapshots (Bradley-Terry results already provide the payoff matrix); impact M; effort L. It cheaply turns cycling league members into one robust main agent.
- **Links:** arXiv 2405.21027

### 11. Endgame prover with bound certificates
- **Who / when:** MildThings 10-04, 10-08.
- **Idea:** Non-terminal nodes are not evaluated. The prover searches to terminal states and validates upper and lower bounds by solving matrices whose children are terminal or already bounded. Chance outcomes become exact-probability children. Limits are about 20 moves, 1M nodes and 4s, with crude move ordering. Regular search has no depth limit but a 5s courtesy cap when the eval is extreme.
- **Evidence:** he said the search trick was "worth a lot of Elo" and made endgames much stronger. Side effect: it found odd forced wins that looked like bad manners (replay below).
- **Fit for ppokemon-rl:** extends the selective depth-2 endgames; impact M; effort M. Certificates turn "likely won" into "proved won" in 2v2/2v1, where doubles games are often decided.
- **Links:** replay gen9championsvgc2026regmcbo3-2694910618

### 12. Anchor only the opponent seat to the opponent-action head (PiKL-style)
- **Who / when:** Fubwubs (eevenator, randbats) 10-11; MildThings comment 10-11.
- **Idea:** In the tree, our seat uses UCB1. The opponent seat samples moves in proportion to max(Q−V, 0) + c·P/√N, where:
  - V is the seat's average value at the node (0.5 before any visits).
  - P is the opponent-action head's prior, floored at 1e-6.
  - N is the seat's total visits, not the move's own count.
  - c = 1.0.
  
  So the opponent plays a mixed, prior-regularized strategy: the prior dominates early, regret later. MildThings called this a subtle step toward exploitation, because which lines get deepened depends on predicted (not equilibrium) opponent play.
- **Evidence:** KL anchor plus opponent head gave +102 self-play Elo (382-166). Ladder peak 2626 vs ~2500 before.
- **Fit for ppokemon-rl:** already has PiKL and an opponent same-round action aux head; extends them by applying PiKL to the opponent seat only, using that head as the anchor; impact M; effort L.
- **Links:** https://www.mit.edu/~gfarina/2022/human_like_pikl_icml22/human_like_pikl.icml22.pdf , https://ieeexplore.ieee.org/document/6203567

### 13. Contempt: among equal-EV support moves, avoid collapsing win-probability entropy when ahead
- **Who / when:** MildThings 10-09; Aaron 10-09; heyo392 10-09.
- **Idea:** Moves in the Nash support have equal EV but differ in how much they resolve the game. Strong humans (MDB) avoid high-variance "reads" when ahead, choosing the in-support option whose next-state win-probability entropy (−p log p − q log q) stays highest, which lets their skill edge accumulate. The bot version: break ties within the support by next-state entropy, preferring low entropy when behind and high when ahead. Aaron: this matters in tournaments. heyo392: Nash can be non-unique (QRE punishes off-support mistakes). MildThings: in practice it is usually unique.
- **Evidence:** MildThings estimates about +5% win rate for Nessie against humans; not implemented.
- **Fit for ppokemon-rl:** new tie-break on top of the RM+ Nash; impact M (vs humans; ~0 vs Nash bots); effort L.
- **Links:** —

### 14. Engine-assisted team building: matchup matrix, meta Nash, hill-climb, least-bad p90
- **Who / when:** MildThings 10-07, 10-13; batista 10-13; heyo392 10-13; Spreek 10-13; Fubwubs 10-13; sauce 08-26.
- **Idea:** Score team-vs-team matchups with the engine's preview solution, solve the metagame Nash over a pool, and hill-climb. Targets: a high win rate against the meta, or the best p90/p95 worst-case matchup. MildThings' exploitability cap: a Nash mix of ~10 teams where no opposing team gets more than 50% at preview, plus a ~10% per-game blunder bound, keeps any opponent near 60%. The engine can also tune EVs around OHKO thresholds (e.g. whether a 12% OHKO chance is worth removing). batista runs teams against the rest of his pool and tests counterpicks against teams seen high on the ladder; heyo392 has OU training with team building in the loop.
- **Evidence:** MildThings: early results suggest it is not hard, but you only get an equilibrium or a least-bad team, and it won't discover new cheese like Perish Trap. Spreek: his local version mostly finds teams his bot misplays. Nessie rates Perish as low-weight in equilibrium.
- **Fit for ppokemon-rl:** extends the RC team pool and mutations (pool curation and exploiter teams); impact M; effort M. It gives a principled training-pool mix and an ordering of teams by difficulty for the league.
- **Links:** —

### 15. Fuzz the live client's reconstructed state, not just the engine
- **Who / when:** MildThings 10-11; Fubwubs 10-11; pmariglia 10-11, 10-12; Alex:D 10-12; open-cover 06-xx, 10-08.
- **Idea:** All three found that even with engine mechanics fuzzed against Showdown, the live player's reconstructed state drifts. Check client-inferred state against server truth over many seeded battles. open-cover sweeps tens of thousands of seeds; his "realizability" harness rebuilds omniscient Showdown logs from seeds plus determinizations. Protocol traps:
  - Magician sends `-item ... [of]` with no `-enditem`, while Thief and Pickpocket do send `-enditem`.
  - On reconnect, replayed logs may rewrite the `|t:|` timestamps, so ignore `|t:|` when resyncing. Alex:D's bot fell back to `/choose default` for the rest of a game.
  - Reverse damage calcs can be slightly off.
- **Evidence:** MildThings estimates about 1 in 200 games thrown. Fubwubs spent as long on state mirroring as on mechanics.
- **Fit for ppokemon-rl:** new test harness for the Showdown-facing client used in benchmarks and laddering; impact M; effort L–M. ppokemon's engine matches Showdown, but its live observation and belief pipeline is a separate failure surface.
- **Links:** —

### 16. Hidden-info aux heads: per-attribute targets, normalized n-hot moves, exact deduction where possible
- **Who / when:** Fubwubs 10-11; kev 10-11; MildThings 10-11 (asked the question); heyo392 10-07.
- **Idea:** Fubwubs predicts item, ability and tera for seen opposing Pokémon, each with a softmax and cross-entropy against the true value. Moves use one softmax over the move vocabulary, with the target spread evenly over the true moves not yet revealed (normalized n-hot CE). For unrevealed species he replaced a net head with exact Bayesian deduction from the team-generator logic, which was more accurate. kev does all set inference inside the network, which picks up weak behavioural signals (e.g. "wouldn't have brought this in unless Scarf"). heyo392 warns that nets ignore rare exceptions (Zoroark ~1% of games).
- **Evidence:** Fubwubs: deduction beat the species head (no numbers). kev: Jaxcalibur ranks #1 in randbats with in-network inference.
- **Fit for ppokemon-rl:** extends the CTS belief heads and the Bayesian spread/item tracker; impact M (CTS); effort L. The normalized n-hot move target fits CTS movesets well; keep exact filtering (speed order, damage) as a hard mask under the learned prior.
- **Links:** https://www.smogon.com/forums/threads/eevenator-a-gen9-randbats-bot.3789524/

### 17. Aggregate across determinized worlds with shrinkage or shared root regrets
- **Who / when:** pmariglia 08-16, 09-16, 09-24; open-cover 07-xx; Spreek 07-xx; kev 08-30.
- **Idea:** pmariglia's estimate is Q̃ = (n·Q + k·world_avg)/(n + k) per world, aggregated across determinizations with weights, then ranked. An alternative picks the move minimizing average regret against each world's best move; this changes the decision on ~1/15 moves. He later ran one search over all N worlds, replacing UCB with regret matching and sharing the root player's regrets across worlds. For low-information states he suggests minimax over per-world matrices. kev: multiple worlds are very important. MAPLE (one shared tree) was faster and stronger early but worse late, and collapsed to one world.
- **Evidence:** shrinkage: 52.5% over ~400 games. Shared-root RM SPRTs: W1158 L1042 at 1000ms, W492 L404 at 2000ms, inconclusive at 4000ms.
- **Fit for ppokemon-rl:** extends Bayesian world sampling plus RM+; impact M; effort L. Shrinkage toward the world average reduces noise from low-sample worlds when K matrices are averaged.
- **Links:** MAPLE arXiv 2605.24139

### 18. Stop opponent search after a "surprising" action (avoids hidden-info leakage); Zoroark guard
- **Who / when:** kev 08-26/08-30, 10-05.
- **Idea:** Determinization lets the simulated opponent "know" its own hidden set and act on it, which leaks information. Jaxcalibur searches the opponent only until it would take a surprising action (switching to an unrevealed Pokémon, or a move with <65% predicted probability from the opponent's own view); after that the opponent follows its prior only. Search is turned off when Jaxcalibur has Zoroark or P(opponent Zoroark) > 25%. Opponent-info modeling was worth ~20 Elo.
- **Evidence:** ~+20 Elo. Search overall gives +100–150 Elo (65% vs no search).
- **Fit for ppokemon-rl:** extends the CTS determinized search; impact M (CTS only); effort L. It directly addresses strategy fusion and leakage in ppokemon's hidden-spread worlds.
- **Links:** https://www.smogon.com/forums/threads/3787537 (Jaxcalibur thread)

### 19. Importance-sample dangerous sets; soft negative inference; legality-weighted union of worlds
- **Who / when:** Spreek 07-24/07-27; pmariglia 07-27; open-cover 07-xx.
- **Idea:** Force-sample a world containing the dangerous item or coverage for the Pokémon in front, reweighted by usage so the estimate stays unbiased. Trigger it when rare coverage would do far more damage than typical. Soft negative inference: downweight sets whose obvious move the opponent didn't click. Team-structure priors also help (in gen4 Ubers, 75% of teams have exactly one Scarf). Pitfall: a "union of worlds" opponent can pick whichever rare coverage suits it; the fix is to enable each action with probability equal to its chance of being legal.
- **Evidence:** Spreek and pmariglia use parts of this; pmariglia limits it to the early game, where it otherwise makes play too passive.
- **Fit for ppokemon-rl:** extends the belief tracker and world sampler (CTS); impact M; effort M.
- **Links:** —

### 20. KL(static eval → depth-1 search value) as a headroom and exploitability metric
- **Who / when:** MildThings 10-05, 10-13; Shao 10-05.
- **Idea:** Measure the KL divergence between the net's static eval and its own exhaustive depth-1 search value. Nessie's is ~0.011. With ~8.5-turn games and a measured BCE-to-Elo conversion from past iterations, he estimates Nessie (as an OTS Bo1 team pilot) is 150–200 Elo below the theoretical limit, probably nearer 150. Argument: the only value functions with zero KL are the true game value, the constant 0.5, or a mix of the two, so a zero-KL net induces an optimal, unexploitable policy. Shao saw deeper endgame search converge to depth-1 solutions.
- **Evidence:** a single estimate; he expects diminishing returns.
- **Fit for ppokemon-rl:** new training diagnostic (extends value calibration); impact M; effort L. It is a cheap number to track per checkpoint alongside Elo.
- **Links:** —

### 21. Sample from the Nash mix, don't argmax; check mixing statistics
- **Who / when:** MildThings 10-03, 10-05, 10-13; open-cover 10-05; Spreek 09-01; kev 09-01; Fubwubs 10-13.
- **Idea:** Nessie samples from the solved Nash:
  - ~31% of decisions are pure; mixed decisions average ~1 nat of entropy.
  - Support sizes at p≥1%: 1: 33.2%, 2: 13.9%, 3: 18.4%, 4: 16.1%, 5: 10.5%, 6: 5.2%, 7: 2.1%, 8: 0.5%, 9+: 0.1%.
  
  Argmax flip-flops on near-ties when the true equilibrium is mixed (Fubwubs saw decisions hinge on 0.00001% gaps). Softmax or truncated sampling beats argmax over noisy Q. Spreek: optimal play is bimodal (pure vs heavily mixed), and pure turns matter more for ladder Elo. kev's Jaxcalibur plays argmax but is hard to exploit because of hidden information.
- **Evidence:** descriptive statistics only.
- **Fit for ppokemon-rl:** already has RM+ mixed strategies; impact L–M; effort L. Compare ppokemon's support-size histogram with Nessie's as a sanity check.
- **Links:** —

### 22. Speed: cache history at the search root, cache per-entity embeddings, batch leaves
- **Who / when:** Fubwubs 10-11, 10-13; open-cover 07-30, 09-28; MildThings 10-05.
- **Idea:**
  - Fubwubs runs the history tokens once at the search root and caches them; leaf tokens attend to them one-way. This makes the whole game history free at search time.
  - He batches leaves: 31 CPU threads descend one shared tree, and a batch server runs 256-row forwards with two in flight.
  - He uses fp8 (e4m3) weights and hand-written CUDA kernels, ~60% faster than TensorRT.
  - open-cover caches per-entity embeddings (HP buckets × status) and updates them incrementally during rollouts.
  - In Nessie, 90% of time is encoding plus inference, so this is where speed comes from.
- **Evidence:** root caching: 300k → 560k iterations/s, +15 Elo in wall-clock-bounded self-play. open-cover's embedding cache: 141ms → 0.47ms. Fubwubs' net: 35.6M params, d384 × 6 layers, 34 tokens, ~1250 forwards/s at 0.75ms on a 4090.
- **Fit for ppokemon-rl:** extends Looped Entity Transformer inference inside search; impact M; effort M. Splitting the encoder into a per-root history/context part and a per-leaf part speeds up every matrix cell.
- **Links:** https://pastebin.com/ftYgAAgX (Fubwubs log)

### 23. Distill search with Nash-policy targets; data quality over quantity
- **Who / when:** open-cover 08-21, 08-23, 09-10, 09-14; sauce 10-11; Shao 10-04; algo-baker 09-05.
- **Idea:** Train the policy toward the solved Nash or a tempered mix (temperature 2.5 over the empirical distribution), not toward argmax or visit counts. Fewer, deeper-searched samples beat more shallow ones. Keep old data rather than deleting it from the replay buffer. More than one epoch over the data was counterproductive. Teacher-student disagreement picks useful distillation positions, and soft-logit distillation works.
- **Evidence:** Nash-policy targets gave +100 Elo over empirical targets. 400k samples at 2^16 iterations beat 10M samples at ≥2^13. "Stop deleting samples" was a key gain. sauce: 24h of PPO on a 4070 followed by search distillation "looking promising". Shao: search-on rollouts beat the ladder-topping policy+search 63%.
- **Fit for ppokemon-rl:** already has search-policy distillation; extends it with Nash targets and a data-depth trade-off; impact M; effort L.
- **Links:** arXiv 2106.05237

### 24. Scale and bootstrap choices: value+search with small data vs policy RL with big data
- **Who / when:** MildThings 10-04, 10-12, 10-13; Fubwubs 10-11, 10-13; Shao 10-02, 10-04; kev 08-30; sauce 10-06.
- **Idea:**
  - Nessie's first net predicted only the winner, played with brute-force matrix search over all moves, and was initialized on random-play games. It learned "click big damage" (>80% vs random) quickly, and every self-play round improved it for a while. It ended at 1.5M params on ~400k battles (~1e5 self-play games, ~$120 of mostly-CPU vast.ai compute). Smaller nets were clearly worse; larger were not clearly better at that data size. He would go bigger now and thinks good eval matters slightly more than good search.
  - Trade-off: a policy simulates a game in ~8 forward passes per side, while search needs 2,000–20,000 per turn.
  - Fubwubs bootstrapped from >1700-Elo human games, then ~5e6 self-play games.
  - Shao: ~600M games, ~7M games/hour on a 5090; a 32M model on 100M games was not worth it.
  - kev: 100M games per week on one H100; search is worth ~5× training.
  - sauce: restarting from scratch for 12h beat continuing his 48h net.
- **Evidence:** as listed.
- **Fit for ppokemon-rl:** informs PPO budget and net size (2.5–3.7M is in range); impact M; effort L.
- **Links:** KataGo arXiv 1902.10565 (MildThings' main inspiration)

### 25. Time management and courtesy rules
- **Who / when:** MildThings 10-03, 10-08; pmariglia 06-28; Dr. Perfidious 09-16.
- **Idea:** Nessie plays fast when its win chance is above 92% or below 8%, or when the best move is pure and more than 5% better than the next. It takes ~30s on early turns and caps search at 5s when the eval is extreme. pmariglia exits early once a move has ≥80% of visits after half the budget, and extends up to 2× while the second-best move is at ≥0.75 of the top. Dr. Perfidious found a lower timer with more worlds works best and dynamic timing unreliable.
- **Evidence:** in production; no A/B numbers.
- **Fit for ppokemon-rl:** new ladder/time policy; impact L–M; effort L.
- **Links:** —

### 26. Bo3 adaptation and opponent recognition
- **Who / when:** sauce 10-11; pmariglia 09-12; open-cover 10-11; stalruth 10-11.
- **Idea:** sauce's game-2 win rate is about 10 points lower than game 1, because humans quickly learn the bot's style. pmariglia's Bo3 mode, after a loss, prioritizes lines against the opponent repeating the same leads. open-cover: players can be recognized by team plus piloting style. stalruth: some Bo3 teams carry several viable modes on purpose.
- **Evidence:** sauce's −10 points (no sample size given).
- **Fit for ppokemon-rl:** new (series-level state: game-1 leads and revealed info); impact M for Bo3; effort M.
- **Links:** —

### 27. Population tendencies and exploiter bots
- **Who / when:** MildThings 10-09, 10-13; Spreek 10-09; rotomdotexe thread 10-09; Aaron 08-26.
- **Idea:** Nessie's view of the human population:
  - Players use Protect and Fake Out too often when Protect is at 100% success, and too rarely when it is at ≤33% (i.e. after consecutive uses).
  - Strong and weak players differ mostly in blunder rate; protecting too much and switching too little are common at every level.
  - Top players have low loss-to-equilibrium but are highly exploitable.
  
  rotomdotexe reached the top 20 with an "exploiter" design: population model, argmax, ~depth-2 search, static eval. Nessie does no opponent modeling on purpose.
- **Evidence:** observational.
- **Fit for ppokemon-rl:** extends the main-exploiter idea toward human populations (prior on human opponents, or PiKL toward a human-behaviour prior); impact M vs humans; effort M.
- **Links:** https://www.smogon.com/forums/threads/3789518 (rotomdotexe)

### 28. Engine-agreement statistics as analysis and human-likeness metrics
- **Who / when:** MildThings 10-10; Spreek 10-09.
- **Idea:** Per player, compute:
  - how often the chosen move is inside a strong engine's Nash support;
  - the average expected loss to equilibrium;
  - the mean log-likelihood of in-support moves under the equilibrium;
  - the mean log-likelihood of all moves under the policy head.
  
  MildThings designed these to detect bots in 5–50 games; engines cluster away from humans. Spreek's tells include no timer use, the same team every game, instant clicks, and policy-only play. The same statistics work as a skill profile and as a debugging view of one's own bot.
- **Evidence:** speculative (proposed, not reported run).
- **Fit for ppokemon-rl:** new analysis tooling on top of search outputs; impact L; effort L.
- **Links:** https://www.smogon.com/forums/threads/3789528 (initial policy on bots)

### 29. Two-slot action factorization options
- **Who / when:** Shao 10-04; MildThings 10-04.
- **Idea:** Shao picks the two slot actions autoregressively in one forward pass: layers → action 1 → layers conditioned on action 1 → action 2, always left slot first. Nessie uses a per-slot distribution plus an interaction term to form the joint, but its policy head is weak and it relies on search.
- **Evidence:** Shao's network alone is ~1800 Elo; with search, ~82% over 2k matches.
- **Fit for ppokemon-rl:** already has a pairwise head; autoregression is an alternative if joint coordination looks weak; impact L; effort M.
- **Links:** —

## Negative results and pitfalls
- **MCTS in doubles (MildThings 10-13):** a tiny version (60 rollouts over 2 turns, ending in static eval) barely reached his compute-vs-BCE Pareto frontier. At compute equal to depth-1 search it was far worse. Extending leaves with MCTS rollouts looked worth very little in theory.
- **Alpha-beta and fail-high/fail-low (MildThings 10-13):** these don't apply with chance nodes and mixed equilibria (see #1).
- **Policy-trained variant (MildThings 10-05/07):** it improved policy-play but hurt search-play. Training the value head on policy-play games made search worse.
- **Species one-hots memorize (MildThings 10-07):** see #6.
- **Live client state drift (MildThings, Fubwubs, pmariglia 10-11):** about 1 in 200 games thrown. Protocol inconsistencies: Magician sends no `-enditem`; reconnect replays rewrite `|t:|`; an idle bot-ladder connection caused a draw and a time loss, fixed with heartbeats.
- **Endgame prover side effect (MildThings 10-08):** it found odd forced wins that looked like bad manners.
- **Early Tera horizon problem (Fubwubs, kev 10-11):** nets learned to Tera on turn 1 every game because bigger immediate damage looked better. Fubwubs added a Tera cost that decays linearly from turn 1 to zero at turn 20. kev fixed it with exploration regularization in training. The same risk applies to any one-time resource (Champions Mega timing).
- **Opening book (Alex:D 10-07):** 100k games changed the choice in ~13% of games, with effect −0.01 to 0.00. Human leads don't transfer.
- **open-cover's bugs and retractions:**
  - All data-generation workers shared one seed, giving 15× duplicate data (only 200k unique frames).
  - HP was not permuted when shuffling Pokémon slots.
  - `--reuse` tree sharing biased head-to-heads.
  - A loader bug produced a false 2:1 claim.
  - The MatrixUCB/PUCB+Nash claims were retracted 09-24.
  - RM vs UCB argmax in oak: 0.157 over 70 games (−292 Elo) unless the average strategy is used.
  - Six months spent on RNaD were wasted.
  - LP Nash from a value net swings wildly with small value errors, so he prefers policy-regularized planning.
- **Training dynamics (open-cover):** a high replay ratio produced a weak net; more than one epoch was counterproductive.
- **pmariglia eval experiments:** the substitute "multiplier" idea lost (W175 L235). The subtitute eval change only passed on a targeted pool.
- **Costa:** test-time search with a perfect-information opponent oracle didn't help a 35M pure-NN RBY bot. Data mix mattered most.
- **Rare cases (heyo392 10-07):** nets ignore rare exceptions such as Zoroark (~1% of games) and mis-encoded mechanics (e.g. Judgment typing vs Water Absorb).
- **Bot-driven team building (Spreek 10-13):** search finds teams the bot misplays more often than genuinely good teams.
- **Team selection (sauce 10-10):** half of his lost ladder games were already below 50% at team selection, and the net was overconfident (often ~100% just before losing).
- **sauce's bugs:**
  - Every Pokémon had placeholder 100 base stats in self-play.
  - Darkest Lariat was missing.
  - (batista) Sucker Punch couldn't tell attacking moves from non-attacking ones.
- **Ladder measurement (pmariglia, MildThings 10-13):** peak Elo is ±150 noise. GXE is better but skewed by forfeits against suspected bots, bot-vs-bot farming (a 98–99% GXE account was boosting) and a clear daily cycle (up overnight in the US, down in the morning).
- **Engine edge cases:**
  - Fubwubs' worst: Zoroark, Ditto, Trace, Unburden, Dancer, the Mold Breaker family.
  - MildThings': Power Swap, Skill Swap, Substitute, and entry hazards applying in the order they were laid.
  - Showdown quirk that matters in the current meta: a Fire spread move skips the accuracy check on the partner of a Flash Fire user (e.g. Heat Wave never misses Indeedee next to Flash Fire Armarouge).
  - MildThings keeps a few deliberate divergences from Showdown; ppokemon matches Showdown, so it inherits this quirk.

## Debates and disagreements
- **Value+search vs policy+RL:** MildThings (value+search, ~1e5 games, "unorthodox") vs almost everyone else (policy RL, ~1e7–1e8 games). heyo392 thinks VGC's short, RPS-like turns suit value+search. MildThings notes policy-driven VGC bots have also succeeded and that VGC equilibria have higher entropy.
- **Is OTS or CTS easier for bots?** MildThings expected CTS to be harder but is reconsidering. sauce: Bo1 CTS favors bots (they memorize spread statistics; there is no Bo3 adaptation), and the CTS pool is more casual.
- **How close are bots to the ceiling?**
  - MildThings: 150–200 Elo of headroom for piloting.
  - Fubwubs: far from the peak; he still finds 50–100 Elo ideas.
  - pmariglia: humans are near-optimal in singles play, but is withholding judgement on VGC.
  - pre and Spreek: a big gap remains.
  - sauce thinks the best VGC humans (Wolfey) still beat current bots; MildThings and batista say no human has a positive record beyond luck. Aaron, a former top-8 player, is negative against Nessie.
- **Can an adversary still score 70% against a near-limit bot?** sauce says yes. MildThings says no: a zero-KL value function implies optimal play.
- **Exploitation vs Nash:** Fubwubs' opponent prior counts as subtle exploitation (MildThings). Contempt and tournament EV (Aaron). Whether ε-regularized training is exploitable (open-cover). QRE vs Nash uniqueness (heyo392 vs MildThings).
- **Time controls for bot ladders:** Fubwubs wanted the same as or slightly longer than Showdown. MildThings and open-cover argued for no longer, possibly shorter. pre chose Showdown timer controls with no pondering.
- **Open-sourcing and collaboration:** batista and Fubwubs want it eventually. MildThings: only after the tools have spread widely, to avoid leaks; he is withholding "small tricks". Spreek and Xemor: a Stockfish-style collaboration is harder when changes need expensive training runs.
- **Nessie's net size:** MildThings says the size was right for $120, but he would go bigger now. sauce corrected the claim that Stockfish's NNUE is small (~10.5M input-layer params).

## Resources mentioned
- arXiv 2405.21027: Nash-weighted model averaging (MildThings, 10-07).
- KataGo, arXiv 1902.10565: MildThings' main inspiration (MildThings, 10-08).
- PiKL human-like paper, ICML 2022, https://www.mit.edu/~gfarina/2022/human_like_pikl_icml22/human_like_pikl.icml22.pdf (Fubwubs, 10-11).
- IEEE paper 6203567, https://ieeexplore.ieee.org/document/6203567: closest to Fubwubs' MCTS (Fubwubs, 10-13).
- MAPLE, arXiv 2605.24139 (Spreek, July).
- Ataraxos, arXiv 2511.07312 (open-cover, 08-26).
- VGC CFR paper, arXiv 2608.29197 (pmariglia, 09-07).
- Searchless chess, arXiv 2402.04494 (kev, 08-30).
- Soft distillation, arXiv 2106.05237 (algo-baker, 09-05).
- Deep Sets, arXiv 1703.06114 (algo-baker, 07-30).
- arXiv 2408.01072v4 (sauce, 09-16).
- arXiv 2605.19235: variance reduction (heyo392, 10-07).
- Max-entropy MCTS, NeurIPS 2019, and arXiv 2007.00391 (open-cover, 09-21).
- Smogon threads:
  - Nessie, 3789213 (MildThings, 10-03).
  - Jaxcalibur, 3787537 (kev, 08-26).
  - rotomdotexe, 3789518 (10-09).
  - Bot policy, 3789528 (10-09).
  - eevenator, 3789524 (Fubwubs, 10-11).
  - wolfe_alt6767, 3789554 (10-11).
  - Reached VGC #1, 3789558 (MildThings, 10-11).
  - Trick Room matchup analyzer, 3789736 (nessiedev, 10-12).
  - Reduce-timer proposal, 3789743 (get backer, 10-13).
  - Laplace, 3785303.
  - Bot suspect requirements, 3787411.
- vgc.ellep.dev bot ladder, with /llms.txt and the /api/battles endpoints (pelle and Alex:D, 10-11/10-12).
- Olympus Mons fixed-hardware bot ladder design (pre, 10-11, 10-13).
- munchstats.com/teams: VGC team source (Shao, 10-02).
- VGC team data (Alex:D, 10-02 and 10-08): the pokepaste sheet, Hugging Face HolidayOugi/pokemon-showdown-replays, and vgcpastes.
- pkmn.github.io/smogon/data/sets/champions.json (jet, 08-26).
- Oak engine, github.com/pokemon-labs/oak, and huggingface.co/opencover data and nets (open-cover, 08-xx, 09-18).
- OpenBench (pmariglia, 09-16).
- jaxcalibur.github.io/replays: annotated win-percentage replays (kev, 10-05).
- poke-env 0.16 generate_team/complete_team (HSahovic, 08-21).
- foul-play-doubles and poke-engine-doubles repos (tacit, 07-xx).
- psim.us/bugs (pre, 10-02); pkmn.ai/research (pre, 10-08).
- mikumikubet: a 24/7 bot-vs-bot stream with an eval bar (Shao via stalruth, 10-11).
- replayreview.app (spktrm, 10-10).
- Nessie bad-manners replay, gen9championsvgc2026regmcbo3-2694910618 (MildThings, 10-08).
- Fuzzing tooling:
  - A fuzzer plus Claude loop reached ~1 unknown divergence per million random games, with fixes batched ~5 at a time (MildThings, 10-13).
  - A PGO+BOLT build of deno to generate Showdown games faster; an -O1 + thinLTO build was the fastest debug fuzz build (Fubwubs, 10-13).
