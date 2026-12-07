# Chunk 5: 2023-09-26 to 2023-11-14

This chunk covers the period when pkmn.ai was being set up. The heaviest threads: baskuit ("Deleted User") building an AlphaZero-style perfect-info pipeline on the gen 1 pkmn engine (actor/learner buffers, bandit vs matrix-solve targets, damage-roll chance reduction, flat trees, NNUE), then moving to imperfect-info theory (spectator search, CFR, ReBeL/Player of Games, public belief states, low-support team pools). obi describes Technical Machine's (TM) opponent-prediction pipeline and its failures, rating-weighted usage stats and Brier-score evaluation. pre (scheibo) sets out the pkmn.ai leaderboard rules (mirrored games with team swaps, baseline bots, timer, Docker) and ranks every published Showdown AI. **MildThings and nessiedev do not appear anywhere in this chunk.** Nearly everything discussed is gen 1–3 singles. I note below where an idea transfers to Champions doubles.

## Ideas

### 1. Evaluation protocol: mirrored games with team swaps, a fixed baseline ladder and an entry floor
- **Who / when:** pre 10/7, 10/24, 10/26, 10/27, 10/29, 11/2, 11/14; obi 10/24, 10/26; who 10/26.
- **Idea:** Team matchup dominates results. who's order was matchup > skill > luck (except in RBY), and pre found that even two random RBY bots can have a 40/60 worst matchup. So every game is played twice with the bots swapping teams, and teams come from pools of top human teams. The baselines are a configurable RandomPlayer, MaxDamage and a "low effort" bot. PS's RandomPlayerAI picks a move about 70% of the time and switches about 30%. obi's "balanced random" bot uses the human switch rate instead (25.6% in his data). pre plans a "definitive" RandomPlayer that can match every paper's definition (11/14), then a MaxDamagePlayer. Entry needs roughly 95–99%+ against random. Bots run sandboxed in Docker and are restarted between games. Time control is the smogtours timer (5 min + 15 s/turn), so using the clock well matters. Each bot is also tracked against its own past versions with Glicko (low rating deviation).
- **Evidence:** Reference numbers from pre's 11/2 ranking. The only VGC entry, Chun Him Tse, scored 96.6% vs random and 78.2% vs MaxDamage (about 1350 Elo). Metagrok: 99.5% vs random, 61.2% vs pmariglia. Athena peaked at #33 in gen7randbats (about 1800).
- **Fit for ppokemon-rl:** Extends the benchmarks and Elo. Impact H, effort L. Swapping teams cancels matchup variance (the same principle as CRN), and the published numbers give targets to compare against. Doubles: pre punted on doubles for the random player, so ppokemon needs its own definition of a doubles random baseline (switch rate, targeting) and should fix it.
- **Links:** https://github.com/pkmn/ai/blob/main/src/example/random-player.ts ; https://github.com/pkmn/ai/blob/main/site/agents.yml

### 2. Damage-roll chance reduction: merge rolls by outcome class
- **Who / when:** pre 10/10 (00:01); baskuit 10/17–10/18, 10/27.
- **Idea:** Never branch on all 39 damage rolls. Either pick heuristic rolls (217, 236 mid, 255), or use the exact formula plus the engine's "capped" flag to merge every roll that produces the same result. baskuit: in gen 1 a roll only matters for which side of a threshold it lands on (KO, sub broken), so the min and max rolls are enough and the rest only changes damage. He tested search with forced min/max rolls against full rolls.
- **Evidence:** Average search depth was 2.79 forced vs 2.67 normal at 2^16 iterations (3.12 vs 2.85 at 2^18). The forced version lost 21.75–26.25 over 48 game pairs (2^16, 3v3) but won 51–45 over 96 games (2^18, 4v4). That is inconclusive. baskuit guessed the reduction only pays off above some search strength.
- **Fit for ppokemon-rl:** Extends the determinized chance worlds and CRN in the matrix search. Impact H, effort M. Doubles needs this more: spread moves roll per target, so outcome classes should be built from per-target KO/threshold patterns. Merging by class, rather than forcing min/max, keeps the result exact.
- **Links:** pkmn/engine calc/chance docs (`-Dchance`, `-Dcalc`).

### 3. Policy targets for distillation: solved mixed NE, not bandit visit counts or sharpened ones
- **Who / when:** baskuit 10/16–10/18, 10/28.
- **Idea:** Exp3 does badly in stochastic best-move situations. With 250k iterations on a last turn it spread its policy across Recover and Thunder Wave instead of the KO move. Possible targets form a continuum from one-hot exact solves (lrslib) to smooth bandit output. Sharpening with a p-norm or temperature corrupts the target when the empirical strategy is already a mixed NE. baskuit's `AlphaBeta<TreeBanditSearchModel>` solves a depth-1 matrix exactly with small bandit searches at the leaves. It is good for acting, but its pure policies may be poor learning targets.
- **Evidence:** Strong but anecdotal: the KO-move example, and a hand-inspected policy dump showing strategies near 0.27/0.69.
- **Fit for ppokemon-rl:** Extends ExIt distillation. Impact M–H, effort L. ppokemon already solves root matrices with RM+. Distill the solved root NE (or its average strategy), and apply the recent `--ent-coef` sharpness control to the student, not to the target.
- **Links:** https://github.com/baskuit/pinyon

### 4. "Spectator search": compute the opponent's policy from their information, not from your true team
- **Who / when:** baskuit 10/24–10/25; obi, who, pre replying 10/25.
- **Idea:** Step 1 runs a search that ignores your own hidden information. A stats model samples your unrevealed mons and moves as chance events (token "new move" and "new switch" actions), and a perfect-info search approximates the opponent's NE policy from public information. Step 2 has you best-respond with your real team, treating the opponent's moves as chance drawn from that policy. Example: your revealed mons look like a Dragon Dance Salamence (DDMence) team, so a Dugtrio user plays warily even though you have no Salamence. obi: TM would round a 60/40 belief up to 100% Choice Band Salamence (CBMence), while ideal play hedges. baskuit argued the scheme learns not to give information away for free.
- **Evidence:** Speculative; no implementation in this chunk.
- **Fit for ppokemon-rl:** Extends the CTS determinized Bayesian Nash search. Impact H under Closed Team Sheets, effort M. In determinized worlds the opponent effectively knows your exact set, which leaks your information. Sampling your own hidden sets from the opponent's belief (your belief head, run from their side) removes the leak. Under Open Team Sheets it matters less, since only EVs and natures are hidden.
- **Links:** none.

### 5. Measure and soften the opponent-action model (Brier score, skill weighting, no overconfidence)
- **Who / when:** obi 10/29, 10/31; pre 10/31.
- **Idea:** obi plans to grade TM's action prediction with Brier scores weighted by player skill (win chance against a random player, from Glicko-1/GXE). The TM logs he shared show its failure mode. When it plays well, it found a move that is good against most of the opponent's options. When it plays badly, one unlikely move was predicted as very likely and dominated the search. It also gives the least likely move 0%, so unseen moves "cannot happen". obi suspects a crude model (random mover that switches 15%) might win more because it is cheap enough to search deeper. pre suggested favouring middle-ground actions.
- **Evidence:** TM logs: Tauros switch-in predicted at about 40–58% for several turns in a row. Opponent alternatives were predicted at around 1e-8%.
- **Fit for ppokemon-rl:** Extends the opponent-action head and PiKL. Impact M–H, effort L. Score the head with Brier or log-loss on held-out logs, bucketed by rating. Keep a probability floor or KL anchor so search never relies entirely on one predicted move.
- **Links:** Brier-score preprint (obi): https://www2.physics.ox.ac.uk/sites/default/files/2011-06-09/2010_qjrms_136_1364_preprint_pdf_14112.pdf

### 6. Value information concealment (model what the opponent believes about you)
- **Who / when:** obi 10/25; pre 10/25 and earlier.
- **Idea:** TM's evaluation already rewards keeping species hidden. obi wants to go further: predict what the foe thinks TM's team is, and reward actions that push the foe's belief further from the truth. His example is clicking Recover with Starmie against CBMence to fake Thunderbolt over Ice Beam. pre called modelling the opponent's belief about you critical. It was his main objection to baskuit's perfect-info approach, and it is hard because each side knows its own team perfectly. obi and pre also proposed treating switch patterns as evidence, with switch stats conditioned on what has been revealed. Example: a Snorlax that keeps switching out of Skarmory probably has no Fire Blast. Antar collects switch statistics.
- **Evidence:** Speculative.
- **Fit for ppokemon-rl:** Extends the CTS belief heads. Impact M (CTS only), effort M. Run the belief tracker from the opponent's side to estimate how much it knows about you. Use the opponent's belief entropy over your sets as a feature, or as a small shaped term, then check that it helps.
- **Links:** none.

### 7. Belief updates: prior × opponent-action likelihood; ReBeL as AlphaZero on public belief states
- **Who / when:** baskuit 11/10, 11/11, 11/14; pre 11/14.
- **Idea:** Teams never change, so belief over an opponent's team-type is the turn-0 team-selection policy updated by Bayes. His first claim was that beliefs only zero out (ruled out) and renormalize. He retracted it: action likelihoods under each team-type matter too. He argued updates come mostly from the opponent's own actions, not yours or chance, so the update rule decomposes and needs fewer parameters. Exceptions: a priority KO means you never see what they clicked, and chance can be evidence (short sleep → Early Bird over Flash Fire). He framed ReBeL as AlphaZero on the public-belief game, with CFR instead of a bandit for policy improvement. When belief spaces reach billions of types, the update and the counterfactual-value function must be learned by a net that takes public state plus beliefs. pre plans to punt on such "statistical inference" in his own bot (EPOké).
- **Evidence:** Theory only.
- **Fit for ppokemon-rl:** Extends the Bayesian spread/item belief tracker. Impact M, effort M. Add the likelihood term P(observed action | set, public state) from the policy head, alongside consistency filtering. Protect, Tera or speed-order evidence is the doubles analogue. Feed the posterior to the value net.
- **Links:** https://arxiv.org/pdf/2303.01074.pdf ; FOSG https://arxiv.org/pdf/1906.11110.pdf

### 8. Low-support team pools ("multiverse sample-team" self-play) to keep beliefs tractable
- **Who / when:** baskuit 10/29, 11/6–11/9, 11/13; who 11/13.
- **Idea:** Sample-team random battles are tractable (about 300 teams in gen 3, versus astronomically many in OU). baskuit proposes self-play as "sample-team choose-bats" over a multiverse of pools. Pick a trunk of 100–1000 teams that is still close to an ε-NE of team selection, so ReBeL-style belief search is feasible. The counterfactual-value net takes public state plus beliefs. Unlike poker, the Pokémon prior is sparse and highly non-uniform. who noted that real metagames are centralized anyway. baskuit later judged 6v6 imperfect-info ReBeL beyond his compute and targeted "obi 1v1" (known species, pick a set) instead.
- **Evidence:** 50 mons × 20 sets = 1000 candidates; choosing 3 gives 166,167,000 combinations. Speculative otherwise.
- **Fit for ppokemon-rl:** Extends the RC team pool, Nessie-style mutations and CTS. Impact M–H, effort M. In training, draw opponent teams from a known finite pool so the posterior over pool entries is exact. Train the value net with that posterior as input. Mutations keep the support from being exploited.
- **Links:** none.

### 9. Rating-conditioned usage priors
- **Who / when:** obi 10/28–10/30.
- **Idea:** obi builds custom stats at battle start, filtered for the opponent's rating. One weighting ("double_weighted_winner") counts only winning teams, weighted by the odds chance_to_win/(1−chance_to_win) of the player they beat. Keeping only teams that beat players with at least a 75% win chance against a random opponent gives a much smaller, more elite file. obi argues 75% is a principled cutoff: new players sit at 50%, and anyone below that can reset their rating. Use elite stats to build your own team and opponent-specific stats to predict theirs. Bad players use the same good Pokémon, just with more variance; the modal team is the same under both weightings.
- **Evidence:** 0.27 s to build gen 1 stats from 17K battles. Gen 1 file 2.9 MiB → 385 KiB. Sandslash 0.515% → 0.693% and Tauros 11% → 14% under the reweighting. 58 Pokémon appear on teams that beat 75% players, 98 on teams that beat 50% players.
- **Fit for ppokemon-rl:** Extends the pluggable CTS priors. Impact M, effort L. Weight prior counts by result and rating, and offer a "strong opponent" prior next to the RC pool.
- **Links:** https://www.smogon.com/forums/threads/a-new-kind-of-usage-stats.3694691/ ; https://github.com/davidstone/technical-machine/blob/main/source/tm/ps_usage_stats/rating.cpp

### 10. Cheap evaluation: exploitability on fixed deep-search matrices
- **Who / when:** baskuit 10/14, 10/17.
- **Idea:** Arena games are slow (2^7 games took 8 minutes, bottlenecked by CPU inference). Instead, keep a fixed set of positions labelled by high-simulation search. Score a net by how exploitable its policy is in each position's empirical payoff matrix, not by cross-entropy, which suits pure-strategy targets but not mixed ones. For arena matches he used an Exp3 bandit over agents (no mirror matches) and a divide-and-conquer scheme: find each run's best checkpoint, then compare the bests.
- **Evidence:** Timing only.
- **Fit for ppokemon-rl:** Extends value calibration and the eval suite. Impact M, effort M. A frozen probe set of doubles positions with RM+-solved matrices gives a quick per-checkpoint signal between league Elo runs.
- **Links:** none.

### 11. Determinism / desync check inside search
- **Who / when:** baskuit 10/19–10/20; pre 9/26–9/27.
- **Idea:** Keep a hash table from tree node to raw battle bytes and verify the bytes whenever the node is revisited. It caught the same player and chance actions producing states 2 HP apart. pre: the engine's chance accounting is incomplete for some damage interactions, and gen 1–2 need "pending" rolls committed afterwards. He also called baskuit's old trick of mapping several chance outcomes to one transition incorrect. For minimal repros, state plus choices is all that's needed.
- **Evidence:** Found a real desync.
- **Fit for ppokemon-rl:** New debug assertion for the CRN and determinized search. Impact M, effort L. Same (state, actions, chance key) must give the same bytes. This matters more because an unattended agent edits the engine: run the check as a regression test after each `upgrade_engine.py`.
- **Links:** pkmn engine TESTING.md.

### 12. Value targets: mix outcome z with search q (luck dominates single results)
- **Who / when:** baskuit 10/9; Athena paper, discussed by pre and obi 10/30–11/4.
- **Idea:** baskuit trained value on a 50/50 mix of game outcome z and search value q. The Athena paper argues outcome-only RL is a poor fit for Pokémon because luck dominates individual results. Athena ran on 4 × c5a.24xlarge (48 cores and 192 GB each). It uses forward pruning, since alpha-beta does not apply to simultaneous moves.
- **Evidence:** baskuit's value head collapsed (outputs below 0.05 after the sigmoid). A 4-resblock net without normalization blew up; lower LR and fewer blocks fixed it.
- **Fit for ppokemon-rl:** Extends value calibration and ExIt. Impact M, effort L. Try a z/q mix (or a search-value target) for the distilled value head. Watch for value-head collapse when the target is noisy.
- **Links:** https://arxiv.org/pdf/2212.13338.pdf

### 13. Actor/learner pipeline: replay-ratio throttle and several nets on one stream
- **Who / when:** baskuit 9/28–10/16.
- **Idea:** CPU actors write raw battle bytes into a pinned buffer, and the GPU converts bytes to floats (about 6% overhead). A large circular CPU buffer has an atomic write head, and the learner avoids sampling near it. Learning far outpaces generation, so the learner is throttled so it consumes at most 150 samples for each one generated (`max_learn_actor_ratio` = 150). Several nets train at once on the same stream with equal sample budgets (batch × steps), so a sweep costs one data run.
- **Evidence:** 135.7 steps/s with 4 threads at 1000 iterations; about 130 samples/s with 6 threads. Samples are 2 KB each, in a 2^16 buffer. Multi-GPU test: about 95.8k samples/s on one GTX 1060; the second GPU was slower because of its PCIe slot. Leela trains with 72 threads, one game per thread.
- **Fit for ppokemon-rl:** Extends the ExIt and search-distillation loop (PPO itself is on-policy). Impact M, effort M. An explicit replay-ratio cap and training several students on one stream make ExIt sweeps cheap.
- **Links:** https://github.com/baskuit/cuda-pinyon-demo ; https://github.com/shindavid/AlphaZeroArcade (stresses sample freshness and data quality)

### 14. Search budget needed before targets carry signal
- **Who / when:** baskuit 10/9–10/16.
- **Idea:** Monte Carlo search with 2^10 iterations barely beat a random net, while 2^12 clearly did, so actors moved to 4096 iterations. Even at 2^14 simulations, root policy targets were close to uniform (largest log-odds gap about 0.3). In Pokémon, weak search gives the student little to learn.
- **Evidence:** As above.
- **Fit for ppokemon-rl:** Extends ExIt. Impact M, effort L. Log the target's entropy and KL from the prior for each search budget, and skip distillation where the target is no sharper than the prior.
- **Links:** none.

### 15. Turns-to-win tie-break, killer move, iterative deepening, time management
- **Who / when:** obi 10/27, 10/30; pre 10/27, 10/30; who 10/27; baskuit 10/28, 10/30.
- **Idea:** TM once "toyed" with opponents at the end of a game, because its search stopped at the first forced win it found at depth 2. Iterative deepening fixed it, though obi may have reintroduced the bug. pre pointed to the killer-move heuristic. baskuit noted that Leela's depth-to-terminal output works like a killer move. who: use iterative deepening that stops based on the timer. pre: the leaderboard uses the smogtours timer, so time spent well pays.
- **Evidence:** Anecdotal.
- **Fit for ppokemon-rl:** Extends the turns-left aux head and depth-2 endgames. Impact M, effort L. Break value ties toward fewer turns to win (more turns to lose). Make endgame search anytime, with a per-turn clock budget.
- **Links:** none.

### 16. Prune dominated moves and sets (with care)
- **Who / when:** baskuit 10/29, 11/13, 11/14; pre, obi 10/29.
- **Idea:** In a given matchup some moves are dominated (Ice Beam over Thunderbolt, or Bubblebeam over Water Gun "strategically"). baskuit found most 1v1 sets are dominated in perfect-info play, so the belief support could be limited to undominated sets. A day later he doubted this holds in general: a "bad" action can still create public signals that mislead the opponent. Water Gun is safe to drop, but each cut needs a reason. pre was surprised how few moves are strictly dominated. OHKO moves were excluded in hopeless matchups.
- **Evidence:** Speculative.
- **Fit for ppokemon-rl:** Extends double oracle and the CTS belief support. Impact M, effort M. Prune only per-matchup strict dominance, and keep "bluff" sets in the CTS prior support.
- **Links:** none.

### 17. Verify search on small, exactly solvable variants (the "crisis of authenticity")
- **Who / when:** baskuit 10/28–10/29, 11/13; pre 10/29.
- **Idea:** baskuit: nobody can verify claims of being near NE, so win rate against benchmarks is all anyone has. He proposed a ladder of complexity: 1v1, then sample-team, factory, random battles, OU. 1v1 with known species and a set chosen after seeing the opponent can be solved with CFR-D, with perfect-info leaves solved by alpha-beta. "Solve perfect info first."
- **Evidence:** Plan only.
- **Fit for ppokemon-rl:** New test bed. Impact M, effort M. Build small doubles subgames (e.g., 2v2 with fixed sets and few turns), solve them exactly, and measure exploitability of the policy and search against those solutions.
- **Links:** https://arxiv.org/pdf/1303.4441.pdf ; Burch thesis https://poker.cs.ualberta.ca/publications/Burch_Neil_E_201712_PhD.pdf

### 18. Re-solve after chance; cost reference points from poker
- **Who / when:** pre 11/14 (quoting the Brown/Sandholm AMA); baskuit 11/14.
- **Idea:** Pluribus found "safe" subgame search too expensive. It used a modified unsafe search that always starts just after a high-branching chance node, and that was enough to beat top humans. Cost figures cited: Modicum (depth-limited solving) used about 700 core-hours and 16 GB, and played in real time (about 20 s per hand) on a 4-core CPU. Brown trained one poker AI on about $150 of cloud GPUs. pre's reaction to Pokémon's complexity: about 6e218 team configurations per side in USUM (from a Smogon thread he doesn't fully trust), versus the 1e535 possible games Brown called astronomical.
- **Evidence:** Cited figures, not tested here.
- **Fit for ppokemon-rl:** Already has: per-turn 1-turn re-solving after chance. Impact L–M, effort L. It supports the current design. Modicum's depth-limited leaf values are worth reading for the value-net leaves (the chat only cited its cost).
- **Links:** https://www.cs.cmu.edu/~noamb/papers/18-NIPS-Depth.pdf ; https://www.reddit.com/r/MachineLearning/comments/ceece3/ama_we_are_noam_brown_and_tuomas_sandholm/

### 19. Simultaneous-move CFR with matrix counterfactual values; split info sets
- **Who / when:** baskuit 10/28–10/30.
- **Idea:** Basic CFR recurses through the whole tree many times, storing strategies at every info set. In simultaneous-move games, keep a matrix of counterfactual values per matrix node. Where the pair of info sets is unique (both players' hidden info is irrelevant there), solve that matrix directly instead of regret matching. Info sets form a bipartite graph, and its connected components decide what must be solved jointly. Examples of hidden info that splits a node: a weather-extending item, Zoroark.
- **Evidence:** Theory.
- **Fit for ppokemon-rl:** Extends the CTS matrix search. Impact L–M, effort H. When all determinized worlds agree on a node's payoffs, solve once. Joint handling is needed only where a hidden item or ability changes outcomes.
- **Links:** CFR https://poker.cs.ualberta.ca/publications/NIPS07-cfr.pdf ; Neller–Lanctot https://www.ma.imperial.ac.uk/~dturaev/neller-lanctot.pdf

### 20. Flat, preallocated search tree
- **Who / when:** baskuit 10/3, 10/28; pre.
- **Idea:** Allocate one array of matrix stats once, expand lazily, and store edges in a hash map keyed by (node index, row, col, observation). pre's general advice: avoid copies and allocations.
- **Evidence:** About 2× faster: 500 → 1700 samples/s with an empty model. Node counts for Exp3 node variants were around 1.0–1.2M per run.
- **Fit for ppokemon-rl:** Extends the search implementation. Impact M, effort M. Only worth doing if profiling shows allocation dominates.
- **Links:** https://github.com/baskuit/pkmn-pinyon-test

### 21. NNUE-style incremental eval from XOR state diffs
- **Who / when:** baskuit 9/27, 10/18, 11/13.
- **Idea:** Keep a large sparse first layer whose activations update incrementally from the XOR diff of battle bytes, paired with alpha-beta search. baskuit: "use NN to solve UCB matrices" and you get NNUE. Related storage trick: a battle history as delta/XOR encodings against a base state.
- **Evidence:** About 100 of 376 bytes change per turn. Rebasing every 20 turns gives about 66 bytes/turn; the max diff was 114 bytes.
- **Fit for ppokemon-rl:** New. Impact M, effort H. A cheap leaf evaluator for CPU search and compact trajectory storage.
- **Links:** none.

### 22. Engine-speed regression tracking with bootstrap CIs
- **Who / when:** pre 9/26, 10/2, 10/28.
- **Idea:** pre benchmarks engine throughput with bootstrap confidence intervals. That caught a 10% slowdown from a Zig version change. Logging costs 10–20%.
- **Evidence:** pkmn gen 1 runs about 50k random battles/s (RBY in Showdown mode: 51,572 ± 0.43%); 77–85k on an M1; about 3500× faster than PS. Realistic teams may be about 2× slower.
- **Fit for ppokemon-rl:** Extends `engine_commit()` logging. Impact L–M, effort L. Record battles/s with a CI for each engine commit at upgrade time, kept off CPUs 10–11 per the server rules.
- **Links:** pkmn engine TESTING.md.

### 23. PP abstraction for more transpositions
- **Who / when:** baskuit 11/2; pre.
- **Idea:** Treat observed PP as max(pp, search depth) so that more states transpose. pre: except near the endgame.
- **Evidence:** Speculative.
- **Fit for ppokemon-rl:** Extends the search and state hashing. Impact L, effort L. Champions games are short, so PP rarely matters; mask it out of hashes and features except where Pressure or long stall games occur.
- **Links:** none.

### 24. Context-conditioned team guessing (RETIRE's Battle Tower bot)
- **Who / when:** RETIRE 10/16.
- **Idea:** A Battle Tower bot for Platinum/HGSS guesses opponent team structures from streak progress, because the sets available depend on the win count. It uses a simplified engine without many items and abilities.
- **Evidence:** Reached a 180-win streak; mostly RNG beyond that.
- **Fit for ppokemon-rl:** Extends the CTS priors. Impact L, effort L. Condition priors on ladder or rating context where known.
- **Links:** none.

## Negative results and pitfalls
- **baskuit's DeepNash attempt (10/8):** a year earlier he ran DeepNash on PS gen 3 OU with much tuning and got "mostly nothing". He thinks the time would have been better spent on engine speed. By 11/6 he was still considering DeepNash to train a value/policy net for depth-limited solving.
- **Value-head collapse (10/9):** outputs stayed below 0.05 after the sigmoid; a 4-resblock net without normalization blew up. Lower LR and fewer blocks.
- **Near-uniform search targets (10/9–10/16):** even at 2^14 simulations; 2^10-iteration MC is barely better than a random net.
- **Exp3 in stochastic positions (10/18):** missed the KO move even with 250k iterations. p-norm/temperature sharpening corrupts targets that are already mixed NE.
- **Forced min/max rolls (10/17–10/18):** results were mixed: lost 21.75–26.25 at 2^16, won 51–45 at 2^18.
- **TM's prediction failures (obi, 10/26–10/31):** a maximize/minimize mixup in action prediction (TM still played above 1000 Elo). Tauros switch-ins predicted at about 50% every turn. The least likely move forced to 0%. The 1v1 sub-search assumed a free switch-in, which overvalued Substitute. Pokémon with no stats got no predicted moves. Teams generated from usage stats over all players were incoherent (e.g., a Zapdos with both Thunder and Thunderbolt, which pre traced to missing P(move | mon) conditioning). Predictions then assumed the foe knew those bad teams, and errors snowballed.
- **Pairwise team prediction (obi, who; 10/24–10/26):** TM's best component only conditions on pairs, so it cannot learn A+B+C → D. who: rebuilding the joint from pairwise probabilities isn't accurate enough. Sample whole real teams instead.
- **Search desyncs (10/19):** the same actions led to states 2 HP apart. pre says the engine's chance accounting misses some damage interactions. baskuit's many-to-one chance-outcome mapping was called incorrect.
- **Speed traps:** a Zig version change cost 10%; logging costs 10–20%; the second GPU was slower because of its PCIe slot; pre: CUDA/SIMD doesn't suit an engine that is all control flow (aed3 is trying anyway).
- **Showdown interface:** driving PS too fast causes a "not your turn" race; fix with a ~50 ms delay or an async queue (spktrm, 10/3). Arbitrary PS logs are a minefield of protocol quirks (pre, Scotteh, 11/12: e.g., gen 2 `-miss` with two arguments; a leave message with no rank character).
- **Spectator logs (obi, 11/2):** server battle logs are the spectator view and carry no `request` messages, so legal choices can't be fully recovered (e.g., trapping by Arena Trap vs Sand Veil). PS lets a possibly trapped player choose to switch and bounces the choice if it fails. This matters for imitation learning from replays. pre wants a tool that converts omniscient input logs into spectator logs (11/7).
- **@pkmn/smogon data gotchas (Intenzi, pre, 11/10–11/14):** an ability equal to the species' PS ability slot 0 is left out of sets.json. BSS, BSS12 and BSS13 analyses were merged and the last one kept, losing data (fixed with precedence). Some G-Max formes have analyses with no `sets`. Standard VGC format ids aren't in formats.json and must be mapped in code. Endpoints are unversioned, so changes break old clients. Relevant if Smogon sets feed the CTS priors.
- **Safe subgame search (Pluribus, via pre 11/14):** much more expensive and not needed to beat top humans in 6-player poker.

## Debates and disagreements
- **Perfect info first vs modelling beliefs (baskuit vs pre, throughout).** pre: modelling what the opponent believes about you is essential, and perfect-info search ignores it. baskuit kept building perfect-info tools, then turned to ReBeL/Player of Games. By 11/13 he conceded 6v6 imperfect info is beyond his compute and set "obi 1v1" as the goal.
- **Spectator search and exploitability (10/25).** who: exploitable by bad players and needs a skill metric. pre also worried about exploitability. baskuit: losses to bad players may just mean the strategy (which assumes a good opponent) is exploitable, and approximating NE from the perfect-info search should reduce that. obi: TM handles the DDMence-bluff case but not the 60/40 hedging case.
- **Dominated-set pruning (baskuit 11/13 vs 11/14; pre 10/29).** First "most sets are dominated, prune them", then "not in general, bad actions can mislead". pre: few moves are strictly dominated.
- **Belief updates (baskuit 11/10).** He first said beliefs can only be zeroed out and renormalized, then retracted it ("no thats wrong") because observed actions should shift beliefs.
- **Forced min/max rolls** were neither clearly better nor worse (see Idea 2).
- **Floor vs random play (pre, obi 10/26).** Is 99–100% against a random agent realistic? The plan settled on a 95–99% entry floor, and on which random-switch definition to use.
- **Rating model (obi, pre 10/30).** obi was surprised Glicko assumes logistic skill and expected something Weibull-like. pre asked whether the distribution could just be swapped. Antar's ladderdev explored such questions.
- **Heuristic search vs RL (pre 11/2).** pre's survey suggests minimax-style search bots do better and RL needs a lot of training. jet: minmax_ai reached about 1800 in gen 8 OU.

## Resources mentioned
- baskuit's Pinyon (C++ search library) and demos: https://github.com/baskuit/pinyon , https://github.com/baskuit/cuda-pinyon-demo , https://github.com/baskuit/pkmn-pinyon-test (baskuit, 9/28–10/28)
- Pinyon "Intro to Pokemon" PDF: https://github.com/baskuit/pinyon/blob/master/docs/references/Intro%20to%20Pokemon.pdf (baskuit)
- KataGo methods: https://github.com/lightvector/KataGo/blob/master/docs/KataGoMethods.md (baskuit)
- AlphaZeroArcade: https://github.com/shindavid/AlphaZeroArcade (baskuit, 10/19)
- BayesElo for games: https://www.yuzeh.com/etc/2019-04-07-bayeselo-for-games (pre)
- Metagrok (reproducible, Docker): https://github.com/yuzeh/metagrok (pre, 10/25)
- pkmn 0-ERROR research list: https://github.com/pkmn/0-ERROR/blob/main/docs/RESEARCH.md (pre)
- pre's list of people active in Pokémon AI: https://gist.github.com/scheibo/a4900ea70f095bb5bdc1f99b334ce9c0 (pre)
- pkmn.ai agents index: https://github.com/pkmn/ai/blob/main/site/agents.yml ; site https://pkmn.ai ; https://pkmn.cc/variants (pre, Nov)
- pkmn.ai "definitive" random player: https://github.com/pkmn/ai/blob/main/src/example/random-player.ts (pre, 11/14)
- Athena paper: https://arxiv.org/pdf/2212.13338.pdf ; replays http://sarantinos.me/pokemon_ai_battle_replays (pre, 10/30–11/4)
- Decomposition paper: https://arxiv.org/pdf/1303.4441.pdf (baskuit)
- FOSG (Kovařík et al.): https://arxiv.org/pdf/1906.11110.pdf (baskuit, 11/11)
- Neller–Lanctot CFR intro: https://www.ma.imperial.ac.uk/~dturaev/neller-lanctot.pdf (baskuit)
- Burch PhD thesis (CFR+, MCCFR, decomposition, continual re-solving): https://poker.cs.ualberta.ca/publications/Burch_Neil_E_201712_PhD.pdf (baskuit, 11/7)
- CFR NIPS 2007: https://poker.cs.ualberta.ca/publications/NIPS07-cfr.pdf (baskuit, 11/3)
- Noam Brown research page: https://www.cs.cmu.edu/~noamb/research.html (pre)
- Modicum / depth-limited solving: https://www.cs.cmu.edu/~noamb/papers/18-NIPS-Depth.pdf (pre, 11/14)
- Brown & Sandholm AMA: https://www.reddit.com/r/MachineLearning/comments/ceece3/ama_we_are_noam_brown_and_tuomas_sandholm/ (pre, 11/14)
- Learning rather than running CFR (Player of Games 2nd author): https://arxiv.org/pdf/2303.01074.pdf (baskuit, 11/10)
- https://arxiv.org/abs/2310.19387 (pre, 11/4; not discussed)
- obi's "A new kind of usage stats": https://www.smogon.com/forums/threads/a-new-kind-of-usage-stats.3694691/ (obi, 10/30)
- TM rating code: https://github.com/davidstone/technical-machine/blob/main/source/tm/ps_usage_stats/rating.cpp (obi)
- Antar's ladder development experiments: https://github.com/Antar1011/Smogon-Usage-Stats/tree/master/ladderdev (pre, 10/30)
- Brier-score preprint: https://www2.physics.ox.ac.uk/sites/default/files/2011-06-09/2010_qjrms_136_1364_preprint_pdf_14112.pdf (obi)
- Shanai Cup bot: https://github.com/nixeagle/shanai (pre)
- pokeml/pokemon-agents (uses lrsnash) (baskuit)
- pkmn/smogon data (sets and analyses JSON per gen and format, including VGC) and formats mapping: https://pkmn.github.io/smogon/data/formats/ , https://github.com/pkmn/smogon/blob/main/update/formats.mjs (pre, Intenzi, 11/10–11/14)
- pkmn engine TESTING.md and calc/chance docs; damage-calc PR 518 (pre)
- minmax_ai gen 8 OU replay (about 1746): https://replay.pokemonshowdown.com/gen8ou-1685231288-jn1tcnr19ormm0tl3n5cubf8wpfqfarpw (jet, 11/2)
- Also referenced: pmariglia, poke-env, Future Sight (aed3), TM gen 1/2 replays, Leela Chess (72 training threads), Smogon complexity thread (about 6e218 USUM teams per side; pre, 11/14)
