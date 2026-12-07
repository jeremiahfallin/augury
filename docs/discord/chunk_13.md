# Chunk 13: 2026-10-14 to 2026-10-27

The channel spent these two weeks unpacking how Nessie works: its chance-branching double-oracle search, its search-play training, its preview net and its metagame-solve teambuilding. Nessie's author (nessiedev, also posting as MildThings) moved from OTS to CTS. Several developers took up Ataraxos (Stratego) techniques: damping/MMD, advantage filtering and EMA weights. Other threads covered:
- how to build and curate team pools;
- model size, where the evidence favours small nets;
- the move of vgc.bot to rated pairs and conservative ratings;
- belief and stat inference for CTS;
- engine speed and fuzzing with coding agents.

The period ended with a Showdown DDoS, a rule against scraping replays, and batista finding that MCTS beat his old one-ply search.

## Ideas

### 1. Chance-branching search with entropy-ordered leaf expansion (Nessie's search)
- **Who / when:** nessiedev. Writeup quoted by open-cover 10-21; follow-ups 10-16, 10-19, 10-21, 10-26. Shao and LordNimnim 10-24.
- **Idea:** Seed the double oracle with each side's most-likely move from the net. For each joint action, enumerate only the chance events that matter, with no PRNG calls (an onChanceEvent split):
  - KO vs non-KO roll groups instead of all 16 rolls;
  - crit vs non-crit only when the gap is more than about 20% of target HP;
  - secondaries.

  Sum the leaf evals weighted by chance into each cell, then solve the matrix. Refine by expanding leaves from one priority queue spanning all depths. Priority is about reach-prob² × the Bernoulli entropy of the leaf's win prob (−p ln p − q ln q). He measured KL(static eval ‖ depth-1 value) as roughly proportional to that entropy. Rules:
  - never resolve cells whose action pair is outside the current support;
  - do probe off-equilibrium actions with low regret;
  - build the final strategy from values only (the policy just seeds the oracle);
  - play by sampling the equilibrium.
- **Evidence:**
  - Speed and depth: about 10k NPS on one M4 core. At about 45 s/move it reaches depth ~2.5 early and 4-6 in 2v2.
  - It solves endgames faster than his dedicated solver and lands within ~1%.
  - Policy-play scores about 42-58 against depth-1 search. Random oracle seeding is only 10-20% slower.
  - Results: Nessie peaked at ~78% GXE on the Bo3 ladder and was 1st in vgc.bot OTS random.
  - Shao (10-24): seed-based search is always worse than chance branching.
  - Known gaps: chip that enables an end-of-turn KO (sand, poison), and a first-hit crit that changes whether the second hit's roll can KO.
- **Fit for ppokemon-rl:** extends the 1-turn Bayesian Nash/RM+ search (it replaces CRN sampling with chance enumeration and generalises selective depth-2 into entropy-ordered deepening). Impact H, effort M-H. This is the most validated search recipe in the channel and it maps onto the existing matrix search.
- **Links:** https://replay.pokemonshowdown.com/gen9championsvgc2026regmcbo3-2694910618 (a forced win the search proves at depth ~5)

### 2. Advantage filtering in the policy loss (Ataraxos)
- **Who / when:** batista 10-16 (quoting the paper) and 10-24; open-cover 10-26; Shao skeptical 10-24.
- **Idea:** Drop low-|advantage| decisions from the policy-gradient term only; the value loss still uses every decision. batista drops about half, and open-cover keeps 25%. Add an automatic off-switch that disables filtering when move variety collapses or progress stalls.
- **Evidence:** The Ataraxos paper reports ~2.5x less wall-clock per RL iteration, with better sample efficiency and better asymptotic performance. On batista's v2 (22.9M params, ~30k decisions/s on one 5090) it halves update time, and he sees steady gains.
- **Fit for ppokemon-rl:** extends the PPO learner. Impact H, effort L. It is a cheap change, and learner update speed is the bottleneck once the net grows.
- **Links:** arxiv 2511.07312; github.com/AtaraxosAI/stratego

### 3. Damping/MMD plus EMA-averaged weights instead of LR cuts
- **Who / when:** cryolite 10-15; heyo392 10-16; open-cover, Spreek and batista 10-25; batista and sauce 10-26; open-cover 10-27.
- **Idea:**
  - Regularise each update strongly toward a magnet or previous policy (magnetic mirror descent) so the weights stop cycling. This reduces how much you need a league. cryolite suggests optimistic mirror descent or extragradient as alternatives.
  - Keep an EMA or averaged copy of the weights, and evaluate and deploy that copy instead of the last iterate.
  - Test exploitability of the average against the final net.
- **Evidence:**
  - Averaging: open-cover's RNaD on toy games had a last iterate that plateaued, while the averaged net converged to ~0.1 exploitability. The Ataraxos code uses EMA, and Spreek found averages "clearly better".
  - Damping: batista says it kept v2 steady where v1 needed repeated LR cuts. sauce got serious policy collapse with his damping hyperparameters.
  - open-cover cut EMA from .999 to .99 for compute reasons and suspects that hurt.
- **Fit for ppokemon-rl:** extends PPO and the PFSP league. Impact M-H, effort L-M. An EMA snapshot can join the league and be the eval target at almost no cost.
- **Links:** arxiv 2511.07312

### 4. Separate value heads for policy-play and search-play
- **Who / when:** nessiedev 10-26 (sauce reports the opposite experience: his policy matters a lot to his search).
- **Idea:** A position's value under policy-vs-policy play differs a lot from its value under search-vs-search play. Give the net two value outputs:
  - the search-play value as the leaf eval in search and the target for distillation;
  - the policy-play value as the PPO baseline.

  Nessie's policy head was one of about 30 aux targets.
- **Evidence:** Fine-tuning OTS Nessie on policy-play games improved the policy-play value but made the search-play value and search strength worse. His CTS model has both outputs because the targets "significantly" differ.
- **Fit for ppokemon-rl:** extends ExIt distillation and value calibration. Impact M, effort L. ppokemon mixes PPO self-play with search distillation, which is exactly where one head would be fitting two targets.

### 5. Self-play from generated midgame and endgame starts
- **Who / when:** nessiedev 10-22; batista 10-24; alche 10-23/24.
- **Idea:**
  - Run self-play from normal 4v4 starts (post-preview) mixed at a constant ratio with random 3v3, 3v2 and 2v2 positions that have random field conditions and statuses.
  - batista also generates positions with random mons in every slot, weighted toward the meta, so every mon is seen in every role (for example Sneasler as the last mon left).
  - alche proposes a reverse curriculum: endgame, then midgame, then opening, then preview.
- **Evidence:** Nessie got strong on about 375k search-play games with this mix. batista's v2 (400M games) uses it and gains a steady +0.25% every 2 h against the net from 2 h earlier.
- **Fit for ppokemon-rl:** new (start-state distribution for self-play). Impact H, effort M. This depends on ppk_py exposing position construction; if it doesn't, request it from the engine side rather than editing the engine. It covers rare endgames and roles that full games seldom reach.

### 6. Dedicated team-preview net trained on search outputs
- **Who / when:** nessiedev 10-14 and 10-22; sauce 10-25; batista 10-25.
- **Idea:**
  - Inputs and cost: a separate preview net over 6 unordered mons per side, with no field. It costs about 20x the main net but runs once per game.
  - Targets: the main net's depth-1 search value at preview, and the equilibrium distribution over leads and back pairs.
  - Shuffle team order during training so bring and lead choices don't depend on slot order.
- **Evidence:**
  - Speed and accuracy: 1.5 ms per call, ~95% r², KL 0.0044 (versus 0.011 for normal depth-1 search).
  - batista found his v1 changed which mons it brought when he reordered the team, though strength did not change; he now shuffles.
  - sauce built one inspired by Ataraxos.
  - The same net scores team-vs-team matrices for teambuilding (idea 17).
- **Fit for ppokemon-rl:** extends team preview and ExIt. Impact M-H, effort M.

### 7. Contempt as an entropy-weighted objective, plus win-prob clipping
- **Who / when:** nessiedev 10-24 and 10-26; Shao 10-21; ilikenoms 10-26; Astera 10-25.
- **Idea:** Choose the action that maximises value + λ × the average chance-weighted Bernoulli entropy of the leaves under the predicted opponent strategy.
  - Keep λ well below ln2/2. Above that, a position with all leaves at 0.5 outscores a won game.
  - Example matrix [[1,0],[0,1],[0.45,0.45]]: Nash mixes the first two rows, but a stronger player prefers the complex third row.
  - Variants: Shao pulls toward the opponent's in-support moves; ilikenoms adds f(turns remaining) with f(0)=0; nessie's remaining-turns aux head can feed it.
  - Separately, clip win prob at about 98% (Shao) to stop trolling in won positions. Astera traced that trolling to "KO partner" and "KO last mon" looking equally good.
- **Evidence:** Contempt is speculative (nessie's theory, plus a Jensen's-inequality argument for low-variance matchups). Shao reports that clipping fixed the trolling.
- **Fit for ppokemon-rl:** extends root selection in the matrix search; PiKL is a related regulariser. Impact M, effort L. It also gives a natural "vs humans" setting.

### 8. Entropy bonus that targets the search's entropy
- **Who / when:** nessiedev 10-27; Shao 10-27; Xemor asked about this 10-27.
- **Idea:** Measure how mixed the search policy is and steer policy entropy toward that level.
  - Nessie's OTS search averaged about 0.67 nats: pure in a third of positions and about 1 nat otherwise. CTS should be a bit lower because hidden information randomises for you.
  - Use a variable bonus that steps up as policy entropy falls below target.
  - Keep the bonus tiny in near-decided positions so the agent can't troll a won game to farm it.
- **Evidence:** Shao's v2 trains at about 0.8 nats and beats every v1 checkpoint that ended above 1.10 nats, while still mixing in contested positions.
- **Fit for ppokemon-rl:** extends --ent-coef sharpness control. Impact M, effort L. It gives a measured target instead of a fixed coefficient.

### 9. Measure what search buys: budget curves and policy-to-search shift
- **Who / when:** batista and sauce 10-27; batista and open-cover 10-26.
- **Idea:**
  - Track the win rate against no-search as a function of budget (1x, 8x).
  - Track how far search moves the top-move distribution.
  - Track net-vs-search agreement on random positions.

  A flat budget curve signals a broken or too-narrow search. sauce noted from lc0 that a net which wins head-to-head isn't always better under search.
- **Evidence:** batista's 8x budget gave the same win rate as 1x (56% vs no search). Measured against no search:
  - one-ply lookahead over the net's top-16 moves: ~54%;
  - a slower variant: 57%;
  - MCTS: 61%, and faster.

  open-cover warns that an agreement metric can look great if the net collapses.
- **Fit for ppokemon-rl:** extends benchmarks and search eval. Impact M, effort L.

### 10. Transposition table with canonicalised keys
- **Who / when:** nessiedev, pmariglia, Fubwubs 10-14.
- **Idea:**
  - Treat PP ≥4 as equal.
  - Store last-move-used only when something on the field reads it (Encore, Instruct, Copycat).
  - Treat the left/right mirror as identical unless a symmetry breaker is present (for example Imposter Ditto).
  - Keep a separate net-equivalence table so states the net sees identically reuse one eval.
  - Fubwubs hashes infosets rather than full states.
- **Evidence:** Nessie gets about 40% hits. pmariglia found strict hashing rarely hits, and dropping last-used-move gave 15-20% more iterations. Fubwubs says it paid off enormously.
- **Fit for ppokemon-rl:** extends search. It becomes necessary once deepening goes past selective depth-2. Impact M, effort M.

### 11. CTS world sampling from a real-set library, blended with the belief head
- **Who / when:** batista 10-20/21; Shao 10-24; LordNimnim 10-17/19.
- **Idea:**
  - Always use revealed info, and fill the unknowns from a library of about 6,000 real sets (validation teams held out).
  - Sample 8 worlds per decision. World 0 is the most common consistent set; worlds 1-7 are frequency-sampled.
  - With a belief head, weight 80% of the draws by the head and 20% by library frequency.
  - After the first damage or speed observation, replace library spreads with inferred spreads.
  - Train with 50% of sides hidden.
- **Evidence:** A typical CTS position shows about 3.4 of the opponent's 4 mons, 1.4 known moves each, 30% of items and 52% of abilities. The belief net is worth about 6% WR in theory and about 3% in practice. Shao found frequency sampling fine; it plays worse against unusual sets.
- **Fit for ppokemon-rl:** extends CTS masking, the belief heads and the pluggable priors. Impact M, effort M. The visibility statistics are a ready calibration target for synthetic CTS masking.

### 12. Belief heads on both public and private trunks; deductions vs history
- **Who / when:** nessiedev 10-20/21 and 10-26; Fubwubs 10-17; Mowatia 10-21; alche 10-26.
- **Idea:**
  - Attach belief heads to a public-information trunk as well as the private trunk, so internal layers learn opponent details that matter for value and policy.
  - Run two variants in parallel: one feeds provable deductions (nature, spread, item) as inputs, the other gives history only.
  - Track belief symmetrically, including what the opponent can know about you. For Zoroark, reason over "stints" (one switch-in-to-switch-out appearance).
- **Evidence:** Nessie's biggest known flaw is one-sided hidden info: it assumes the opponent knows its back mons and its Zoroark. Ataraxos trains belief only at the end of training. alche found EV guessing didn't help in OTS.
- **Fit for ppokemon-rl:** extends the CTS belief heads. Impact M, effort M.

### 13. Stat-inference tricks for the spread tracker
- **Who / when:** nessiedev 10-20; pmariglia 10-19/20; open-cover 10-21/22; batista 10-21.
- **Idea:**
  - Damage can't separate HP investment from Def investment, so bound the HP×Def product instead, with handling for pixel borders.
  - Use draining moves to pin the HP stat to within a few values.
  - Run a reverse damage calc after each event to prune spreads.
  - When constraints tighten, re-filter past observations retroactively.
  - Brute-force: uniformly sample feasible spreads and check every roll and exact HP.
  - Test the parser with two battles that differ in one set field. The belief has to diverge at the first turn the outcomes differ.
- **Evidence:** batista's v1 solver halved stat-guess error. Shao: speed narrowing works well, but damage-roll narrowing showed no provable strength gain. Pitfall (nessie): a crude spread belief made the bot think an endgame was solved, and it blundered.
- **Fit for ppokemon-rl:** extends the Bayesian spread/item tracker. Impact M, effort M.

### 14. Aux target: future pairwise damage
- **Who / when:** nessiedev 10-24; Spreek 10-24.
- **Idea:** Add an aux head that predicts the total future damage each mon deals to each opposing mon. This gives dense feedback when nothing on the team can kill a wall (Suicune-type problems). Nessie also has a remaining-turns head, and about 30 aux targets in all.
- **Evidence:** Nessie uses it. Spreek has one too but says it is hard to predict with bulky setup mons.
- **Fit for ppokemon-rl:** extends the six aux heads. Impact M, effort L.

### 15. Team-pool curation and scheduling
- **Who / when:** router 10-16; Shao 10-17, 10-22, 10-26; Astera 10-25; batista 10-24; LordNimnim 10-27; nessiedev 10-26; Fubwubs 10-17.
- **Idea:**
  - Pool size: shrink late in training (router went from about 60k to about 1k teams) and add random set variance so teams aren't memorised.
  - Scheduling: give underrepresented mons and archetypes priority and downweight dominating teams. Targeted bursts also work: Astera ran 25% of games against random Trick Room teams, and Shao spent a day on underperforming archetypes.
  - Mutation schedule: use mutated teams early and taper toward tournament teams by the end (batista).
  - LordNimnim's mix: 400-500 good teams, 1500 sample teams and 1500-3k random teams, holding out the good teams. Role-label mons, take 2-4-mon cores and backfill with random same-role mons.
  - CTS caveat (nessie): don't use illegal or made-up sets in CTS training, because they corrupt set guessing. Fubwubs only shifts legal team-generation probabilities.
  - Validate pastes with the Showdown validator: vgcpastes contains errors such as Precipice Blades on Archaludon.
- **Evidence:** router saw a jump in performance. Shao's archetype day improved results without hurting other archetypes. Astera's bot got better against TR.
- **Fit for ppokemon-rl:** extends the RC team pool and Nessie-style mutations. Impact H, effort L. The CTS caveat argues for turning off illegal mutations in CTS runs.

### 16. Antisymmetric matchup net and an Exp3 team sampler
- **Who / when:** open-cover 10-23, 10-24, 10-26, 10-27.
- **Idea:** Encode each team into two vectors (x, y) and set P(A beats B) = σ(x(A)·y(B) − y(A)·x(B)), which is antisymmetric by construction. Train it on rollout results alongside the move net, and drive team sampling with Exp3 over a fixed pool. Validate by playing about 10,000 games per pair on a small set and comparing predicted with observed outcomes by Bernoulli KL.
- **Evidence:** The net scored 0.0516 KL against 0.0749 for a constant 0.5. Warning: Exp3 collapse left his cs1 run training mostly on about 15 teams. One team appeared in 3.8M of 14M games and 5% of games hit the turn cap. The result was an exploitable bot with low-entropy "textbook" play.
- **Fit for ppokemon-rl:** new (a matchup-aware sampler for the pool). Impact M, effort M. Add a floor on per-team probability.

### 17. Metagame solve for teambuilding, and how it fails
- **Who / when:** nessiedev 10-14 and 10-26; Yeray and batista 10-21; Spreek 10-22; spktrm 10-19.
- **Idea:**
  1. Use the preview model to score about 1000 teams against each other.
  2. Solve the matrix game.
  3. Mutate teams outside the support until they score above 50.5% against the solution.
  4. Re-solve and repeat.

  Rank teams by equilibrium weight, not raw win rate. Raw win rate against a random pool just farms common teams; Yeray's top-WR teams were 8 of 10 rain. Next step (nessie): VAE, GAN or diffusion generators that produce unlimited CTS training teams.
- **Evidence:** The hill-climb found the net's blind spots instead (Protect+Detect Sylveon), caused by out-of-distribution interaction terms. His metagame solve has about 18 teams: Kingambit on 74%, all four weathers, and perish at 2%. Spreek's Ataraxos-style team net became too concentrated and exploited the bot's learned set frequencies.
- **Fit for ppokemon-rl:** new. Impact M, effort H. It is useful soon as a blind-spot detector even before it is a teambuilder.

### 18. Evaluation protocol: pairs, crosstabs, conservative ratings, decisive matchups
- **Who / when:** sauce, batista and Shao 10-25; pelle and pre 10-26; nessiedev 10-23 and 10-26; Shao, sauce and pre 10-27; batista 10-25.
- **Idea:**
  - Test with seat-swapped pairs on the same teams across archetypes, and read crosstabs (the game is non-transitive, so Elo is a summary at best).
  - Rank by rating − 2·deviation.
  - Choose matchups that maximise information.
  - Filter or reweight lopsided team matchups. Shao saw up to 86% one-sided even among top tournament teams; he pruned 1600 → 800 → 400 → 200 teams, then ran a 500-game round robin.
  - Plateau-check the current net against the net from 2 h earlier.
  - Use static BCE on self-play positions as the main cheap metric (nessie found it predicted match results very well).
- **Fit for ppokemon-rl:** extends BT Elo and the benchmarks. Impact M, effort L.

### 19. Model size: evidence favours small nets at current game counts
- **Who / when:** Shao 10-22/23 and 10-27; nessiedev 10-22; sauce, Spreek and cryolite 10-27; open-cover 10-27.
- **Idea:** Don't scale parameters until you have billions of games; spend the effort on features and training setup instead. Use distillation (10M → 1M) when inference speed matters.
- **Evidence:**
  - Shao: a 32M net matched an 8M net at about 240M games, and a 384x12 net matched a 4x-smaller one at 345.8M games. His 192x5 (4M) v2 beat every v1 checkpoint by more than 55% after 200M games.
  - batista: 448x8 (22.9M) is better but slower, 55% head-to-head over v1.
  - open-cover: shrinking 20M → 5M lost badly (0.11, later 0.33 WR), but architecture changes were mixed in.
  - Spreek: 1M is clearly worse than 10M.
  - nessie dissents: a 50M model would win if funded (idea 21 and Debates).
- **Fit for ppokemon-rl:** informs Looped Entity Transformer sizing. Impact M, effort L.

### 20. Learner and inference throughput tricks
- **Who / when:** open-cover 10-19 and 10-26; nessiedev 10-18, 10-26 and 10-27; Spreek 10-26; sauce 10-24.
- **Idea:**
  - Batch episodes by history length to cut padding (1.3x), and shrink the history window 128 → 32. Together with torch.compile (+5%) and bigger microbatches, that doubled decisions per second.
  - Mask fainted mons in attention unless a reviver is alive. Spreek found his net used dead tokens as scratch registers, so give it register tokens.
  - Optimisation prompt for agents: ask for the theoretical throughput ceiling and how to approach it while keeping results within float precision.
  - Have the agent write the algorithm in English, estimate instruction counts, then measure cycles. That made Nessie's BSS sim 4x faster at once.
  - Split static team data out of live state (824 → 360 bytes live) and use bitpacking.
- **Fit for ppokemon-rl:** extends the Python learner and inference. Engine-side changes belong to the engine supervisor, not here. Impact M, effort L-M.
- **Links:** pkmn engine commit 4b5d78 (StoredBattle/ActiveBattle split)

### 21. Search-play self-play with high data reuse
- **Who / when:** nessiedev 10-15 and 10-23; Fubwubs 10-15; sauce 10-15/16 and 10-23; batista 10-21.
- **Idea:**
  - Search-play labels sit much closer to true value, but cost 1,000-10,000x more net calls. If the net is capacity-limited, favour search-play; if it is data-limited, favour policy-play.
  - With expensive search data, reuse each batch for 10-20 epochs. With policy-play data, use 1 epoch and don't store it.
  - Fubwubs ran 4k search iterations per decision per side in self-play.
  - A cheaper middle ground is selective deepening instead of naive depth-2.
- **Evidence:** Nessie reached ~78% GXE on about 375k games, with $120 for the main run. Fubwubs says the search budget made a huge difference to net quality. sauce cites Ataraxos finding that search in training just made it slower, but he distills about 1M search games himself. batista says search in the loop helped.
- **Fit for ppokemon-rl:** extends ExIt. Impact M, effort H.

### 22. LR schedules: WSD with Muon, KL early stop, plateau-driven LR
- **Who / when:** Fubwubs 10-17; Myst 10-22; batista 10-25.
- **Idea:** Use a warmup-stable-decay schedule (about 1% warmup, then constant, with decay over the last ~20%) with the Muon optimiser, after a quick LR sweep before the run. In PPO, each plateau broke when updates were made more careful (KL early stop, halving LR). batista adjusts LR from plateau checks against the net from 2 h earlier.
- **Evidence:** Myst: pure-PPO self-play from scratch on one 5070 (about 2.5M games/h) beat the heuristic about 80% of the time at about 37M games and was still climbing past 100M. Fubwubs tried ScheduleFree+ without success.
- **Fit for ppokemon-rl:** extends the PPO trainer. Impact M, effort L.
- **Links:** arxiv 2607.10959 (WSD); arxiv 2605.19095 (ScheduleFree+)

### 23. Diagnostic tests for learned mechanics and observation bugs
- **Who / when:** Myst 10-22; LordNimnim and open-cover 10-25; ilikenoms 10-26; batista 10-21; nessiedev 10-14; sauce 10-17.
- **Idea:**
  - Run short targeted games where every team shares an interaction (Fake Out plus Armor Tail) to check the net learns it.
  - Audit observations: Myst's net couldn't see its own moves or PP.
  - Have an agent build a replay viewer for self-play games (it caught a double-mega bug).
  - Flag suspicious decisions and replay the scenario many times.
  - Treat ladder losses where the bot predicted a high win rate as engine-bug leads.
  - Nessie's move-removal test: delete a random move and see whether the eval rises. As a diagnostic it costs almost nothing; as a training loss it did not pay off (see pitfalls).
- **Evidence:** LordNimnim's model never learned Armor Tail blocks Fake Out after 100M games.
- **Fit for ppokemon-rl:** new test suite. Impact M, effort L.

### 24. Richer inputs: engine-computed relations, move-flag embeddings, bench detail
- **Who / when:** Alex:D 10-23; spktrm 10-14; batista 10-23; open-cover 10-19.
- **Idea:**
  - Feed engine-computed relations as features: speed order and damage classes (KO, 2HKO and so on) of each mon against each foe.
  - Build semantic move embeddings from Showdown's moves.json flags. Nessie already has one-hot plus flags.
  - Give benched mons full detail. batista's v1 couldn't anticipate switches because the bench got too little information.
  - Bucket PP logarithmically (0, 1, 3, 7, 15...).
- **Evidence:** batista's v2 added this and won 55% head-to-head over v1 (confounded by other changes). Alex:D's argument: eval quality beats eval count when search is shallow.
- **Fit for ppokemon-rl:** extends the entity encoder. Impact M, effort M.

### 25. Targeted fuzz sampling and bridge fuzzing
- **Who / when:** Fubwubs 10-17; nessiedev 10-16/17 and 10-26; pre 10-17 and 10-27; batista 10-19 and 10-27.
- **Idea:**
  - Bias fuzz samples toward edge-case mechanics. Put at least one of Zoroark, Ditto, Gardevoir (Trace), an Unburden mon, a Dancer mon and a Mold Breaker mon in each game, and sample the rest from inverse usage.
  - Wrap Showdown's RNG calls and log their context so chance branches can be checked.
  - Require a long clean streak: nessie required 100k consecutive games with no unknown divergence.
  - Separately fuzz the bridge between the Showdown protocol and the fast engine used for online play.
  - Usual suspects: Transform, Zoroark, Trace, and Metal Burst's non-integer damage to a Substitute.
- **Evidence:** Fubwubs found about 100 bugs in the next 100k games after switching to targeted fuzzing, then stopped after 1M clean games; he used llvm-cov to find unexercised paths. pre still finds errors at every clean-fuzz milestone (1 s up to 24 h). batista spent about 2 days fuzzing the bridge.
- **Fit for ppokemon-rl:** extends the SampleWriter feed to the engine's fuzz campaign (bias which battles get sampled) and the online client bridge. The engine itself stays untouched. Impact M, effort L.
- **Links:** PS ExhaustiveRunner; llvm-cov

### 26. Optional opponent-exploitation layer
- **Who / when:** batista 10-21 and 10-26; nessiedev 10-24 and 10-26; sauce 10-24; Astera 10-24 and 10-26; Shao 10-21.
- **Idea:**
  - Keep the equilibrium bot as the core, and add an opt-in mode that starts from a population model of opponents and adjusts to an individual opponent's recent history. Profile features: protect %, switch %, KO greed, updated every 10 games.
  - Shao rebuilds positions from a repeat opponent's past games to target that opponent.
- **Evidence:**
  - nessie predicts about 80-20 against non-adapting bots; sauce saw about 70%. batista's profiling on vgc.bot helped slightly.
  - Astera: pure mixing is poor against humans, who mostly click the super-effective move.
  - Astera: exploiter nets trained against the main net reach at most about 54%.
  - nessie: exploitation backfires against opponents who adapt.
- **Fit for ppokemon-rl:** new (an inference-time mode; the league already has exploiters). Impact L-M, effort M.
- **Links:** arxiv 2003.06769 (iterated RPS)

### 27. Endgame specifics: sucker-punch solver and joint opponent model
- **Who / when:** Shao 10-19; heyo392 10-15; open-cover 10-25; Yeray, pelle and Shao 10-21.
- **Idea:**
  - Shao plans a dedicated 1v1 solver just for Sucker Punch endgames, the one place where a solver beat his net.
  - heyo392's rule of thumb: in a 1-HP Sucker Punch standoff, each side mixes at about 1/(PP+1).
  - Several bots spam Sucker Punch 8 times, suggesting they don't track PP.
  - For opponent prediction, a joint pair-action head avoids incoherent combos such as Trick Room plus Tailwind.
- **Fit for ppokemon-rl:** extends the selective depth-2 endgames and the pairwise slot head. Impact L, effort L.

### 28. Deployment hygiene for ladders and Olympus
- **Who / when:** Shao 10-19; nessiedev 10-26; pre 10-26 and 10-27; sauce 10-27; mia 10-27.
- **Idea:**
  - Connection: a keepalive heartbeat (disconnects cause random moves).
  - Courtesy toward humans: resign dead-lost games and move fast when the result is decided.
  - Configuration: separate settings for humans and bots, and a cap on simultaneous games.
  - pkmn.ai's hosted "Olympus" ladder will use PS time controls (the VGC timer), so a benchmark script should tune the search budget to the host's throughput.
  - Showdown currently has bot-vs-human games as opt-in, and those games don't change human ratings.
- **Fit for ppokemon-rl:** new (deployment). Impact L, effort L.

## Negative results and pitfalls
- **Monotonicity and equality losses (nessiedev 10-14; batista replicated):**
  - Removing a random move raised Nessie's eval in 18% of cases. batista got 18% with no move and 12% with Splash, and worse in CTS.
  - Losses tried: a ReLU(eval(a) − eval(b)) monotonicity term and (eval(blank) − eval(detect))².
  - They fixed the symptom but raised BCE slightly, and each sample needs extra forward and backward passes for a small gradient. Verdict: not practical.
- **Hill-climbing teambuilding with the net as judge** found blind spots (Protect+Detect Sylveon) rather than good teams. Out-of-distribution interactions fool the evaluator (nessiedev 10-14 and 10-26). Spreek's Ataraxos-style team net became too concentrated and exploited the bot's learned set frequencies, and was worse against human teams (10-21).
- **Fine-tuning on policy-play games** hurt search-play value and search strength (nessiedev 10-26).
- **Seeds vs chance branching:** seed-based search is always worse (Shao 10-24).
- **Depth results:**
  - Naive depth-2 is almost never worth it (nessie).
  - Depth 3 on everything is noisy and harmful (batista).
  - Depth-2 with one seed loses to depth-1 with more seeds (Yeray).
  - 1-turn vs 2-turn: same win rate at half the time (jodye).
  - Shao: depth 2 vs depth 3 about 50-50 over 2k pairs.
  - batista: an 8x budget gave no gain until he switched to MCTS.
- **Sheet-aware inputs:** Shao's sheet-seeing model lost 48% over 50k pairs to the blind one until fine-tuned with about 30% OTS games (10-26). Starting CTS-only training with OTS inputs was slightly worse.
- **Exp3 collapse:** the team sampler can collapse onto about 15 teams, producing a low-entropy, exploitable bot (open-cover 10-27).
- **Damping:** sauce saw serious policy collapse with his damping settings (10-26). open-cover's EMA at .99 and 32x fewer games per iteration may have crippled his 5M run (10-27).
- **Imitation:** imitating heuristics or replays has low value beyond a kick-start of about 1M games. LordNimnim stayed below the heuristic after 80M games, and stalled at 125M games after heuristic imitation (10-23 to 10-26). batista: heuristic bots slow you down.
- **Optimisers and search tweaks:** ScheduleFree+ did not work for Fubwubs. NNUE-style cheap evals trade eval quality for speed, a bad trade in a branching, chance-heavy game (nessie, Xemor; open-cover later agreed).
- **Inference value:** EV guessing hasn't helped in OTS (alche). EV tweaks on tournament teams have small WR effects (batista). Damage-roll narrowing showed no provable gain (Shao).
- **Coding agents:**
  - They dismiss real gains as noise (a 0.489 vs 0.49 gate).
  - They have poor intuition about which changes are worth making.
  - "Big idea" prompts produce nonsense, and Sol 6.1 was "worse than useless" for speed work (nessie).
- **Data and tooling bugs:**
  - Out-of-range evals: StockKarp showed a 103% win chance, so clamp outputs.
  - Conversion and pipeline: a bf16 conversion bug, and 33% of training time spent in JSON decode (alche).
  - Team data: an EV import bug with missing EVs (fill from the same species); team-order sensitivity at preview (batista).
  - Fuzz coverage: items only in the holdout pool went unfuzzed, which hid an Eject Button bug (LordNimnim).
  - Showdown version drift: a Showdown gen3 overhaul broke matching, so pin the Showdown version in tests (open-cover).
- **Unlearned mechanics:** after 100M games a model still hadn't learned that Armor Tail blocks Fake Out (LordNimnim). Mocca loved Torkoal Eruption without Trick Room.
- **Win-rate artifacts:** "top win-rate teams" against a random pool are an artifact (everyone's bot loves rain); you need a fixed opposing pool or an equilibrium solve.
- **Replay scraping:** don't scrape Showdown replays aggressively. Staff suspect scrapers during the 10-27 DDoS; the earlier guidance was about 1 req/s.

## Debates and disagreements
- **Model size:**
  - Bigger (nessiedev 10-22): everyone undershot, and a 50M model would beat everyone with a $10-50k budget, given CTS capacity needs and how big branching makes depth costly.
  - Equal or smaller (Shao, sauce, pelle): 32M ≈ 8M and 384x12 ≈ a 4x-smaller net at 240-350M games; maybe billions of games are needed before size matters.
- **Search during training:**
  - Worth it: Nessie (search-play), Fubwubs (4k iterations), batista ("search in the loop helped").
  - Not worth it: Ataraxos and sauce (it just slows things down). sauce distills search games anyway.
- **Role of the policy in search:** nessie says the policy has almost no effect on his search strength (it only seeds the oracle); sauce says the opposite for his.
- **Equilibrium vs exploitation:**
  - Equilibrium (nessie): play true-value equilibrium; exploits get punished by adapting opponents; Elo assumes transitivity.
  - Exploitation (Astera, batista, Shao): exploitation wins more against humans and weak bots.
  - Bennbuild asked for an objective optimality metric. nessie: matches between non-exploiting bots are the best proxy.
- **NNUE / incremental cheap evals:**
  - For: open-cover, early, with a per-entity embedding cache.
  - Against: nessie, Xemor and Alex:D (eval quality beats eval count at shallow depth); open-cover later agreed.
- **Analysis tools:** nessie insists they show mixed strategies and equal moves; router and algo-baker see single-best-move grading as fine for players.
- **Depth:** pmariglia says depth "ain't" much use here (cap it and spend on iterations); nessie says deeper is always better on average, with roughly logarithmic returns.
- **Engine accuracy:**
  - pre: a less accurate but much faster engine might be acceptable.
  - open-cover: train on a less accurate GPU sim and search on the accurate one.
  - batista and LordNimnim: accuracy first.
- **Mutated mons for CTS:** nessie and Fubwubs say no illegal sets in CTS, because they break belief heads; OTS hackmons-style sets are fine.
- **Advantage filtering:** batista uses it; Shao was surprised anyone trains with it.
- **"Superhuman":**
  - Astera: rank 1 on the ladder.
  - pre: blind team-pair matches, about 66% over 100 games against a top human.
  - nessie's list: mikumiku and Nessie certainly, Wolfe_alt and Mocca probably.
- **Rating decay:** vgc.bot uses 4 days; pre wanted 14.

## Resources mentioned
- Ataraxos/Stratego paper, arxiv 2511.07312, and code github.com/AtaraxosAI/stratego (Mowatia, batista, cryolite, open-cover; 10-14 to 10-27).
- KataGo paper (nessiedev 10-26: the main inspiration for Nessie).
- Iterated RPS paper, arxiv 2003.06769 (nessiedev 10-18/19).
- WSD LR schedule, arxiv 2607.10959; ScheduleFree+, arxiv 2605.19095 (Fubwubs 10-17).
- Search inside network layers, arxiv 2406.00877 (sauce 10-24).
- Grokking, arxiv 2402.15555 (sauce 10-25).
- Softmax fix, arxiv 2610.31642, via a Jon Barron tweet (10-25; nessie: cheap, may matter with bf16).
- SSRN 4969862 on team choice and switching over time (Aaron 10-23).
- Distilling Stockfish blog, https://blog.lukesalamone.com/posts/distilling-stockfish/ (Costa 10-23).
- pkmn engine commit 4b5d78 (StoredBattle/ActiveBattle split) and pkmn/engine DESIGN.md, with speed tiers relative to PS: libpkmn about 3500x (pre 10-19 and 10-26).
- pkmn/ps PR #49: Reg M-C support and about 30% faster (spktrm 10-23).
- PS ExhaustiveRunner (pre 10-17); llvm-cov for fuzz coverage (Fubwubs 10-17).
- pokeuraou, github.com/Ikazuchisdiary/pokeuraou: specialist bot and training pipeline, no weights (10-19).
- hal, ericyuegu/hal: open-weights Melee bot (10-17).
- vgc.bot arena: https://vgc.bot/, vgc.bot/specification, vgc.bot/llms.txt (pelle 10-15 onward).
- Randbats stats JSON: pkmn.github.io/randbats/data/stats/gen9randombattle.json (10-18).
- pkmn.ai/papers, pkmn.ai/research and pkmn.ai/release guidance (pre 10-25/26).
- Smogon threads on analysis tools: StockKarp 3789821 (router), anticipate.gg 3789871 (Yeray), Wisp 3790144.
- crob.at (team paste with validation, zxc 10-27); pokepast.es; vgcpastes (contains sheet errors).
- Replay datasets: alche has 160K Champions VGC replays; Shao has 60-70k VGC replays with mikumiku search decisions and 71,179 challenge games from about 5k users, with plans to anonymise via pkmn/stats (10-23 to 10-26).
- Shao is writing a mikumiku paper (10-19/20).
