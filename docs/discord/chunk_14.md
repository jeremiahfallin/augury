# Chunk 14: 2026-10-28 to 2026-11-03

The vgc.bot and pkmn.bot arenas were booming this week, and the channel was dominated by bot owners comparing notes. Main threads: search vs. policy (and whether to train on search-played games, Nessie's revealed "secret sauce"), KataGo-style terminal aux targets (Shao), opponent modelling inside search, team building and team-specific fine-tuning (Ostro's MysteriousWind took #1 on every vgc.bot ladder), fast simulators and fuzzing, and evaluation and anti-cheat rules for pre's hosted Olympus Mons sandbox. Singles bots (gen1/gen3: open-cover, cryolite, Scotteh, HSahovic, MissingNoZero, XatuZero) also got a lot of discussion. nessiedev was very active; MildThings does not appear in this chunk.

## Ideas

### 1. Train on games played with search, not just policy self-play
- **Who / when:** nessiedev 10-29 18:27, 18:34, 18:35, 18:40; Scotteh 10-31 11:18; cryolite, sauce, Dogs same thread; batista 11-01 19:49; counterpoints from MissingNoZero, Jaxcalibur, spktrm, open-cover.
- **Idea:** Nessie's main "secret sauce" is that his training games are played with depth-1 search. That data is roughly 1000x more expensive per game but, in his words, fundamentally better, and it needs quite different training choices. Training on policy-played data reliably made search-time play worse, in a way that was easy to diagnose. His CTS model mixes policy games and search games, with an input feature telling the net which kind of game it is. Scotteh: search data fixes rare far-better moves the policy never samples. cryolite: do it KataGo-style, mixing a small share of expensive data with cheap data. sauce also uses search in training and says it works; Dogs runs PPO and AlphaZero-style training together with nessie-style search.
- **Evidence:** The big run cost $120 for 350k search games, after 15–25k local games. nessiedev says that is comparable compute to the bots trained on 100M–500M policy games, and newer code would make it 2–4x cheaper. Counterpoints: MissingNoZero and Jaxcalibur only succeeded after removing search from training; spktrm says search in self-play slows training massively; batista's search helpers produced only a small share of his data; open-cover would use search in training only to avoid blunders.
- **Fit for ppokemon-rl:** extends ExIt distillation; impact H; effort M. We already distill search targets, but not value training on search-played games, and we have no input flag for search vs. policy games. Both are cheap to add.
- **Links:** none.

### 2. KataGo-style terminal aux targets (end-state per mon, final HP margin)
- **Who / when:** Shao 10-30 21:07; 10-31 20:49–21:13; 11-02 04:33, 18:15. Replies: sauce, Ostro, nessiedev, Spreek, LordNimnim, batista.
- **Idea:** Shao added aux heads predicting the final state of each Pokémon (alive or not, final HP) and the final HP margin, following KataGo's ownership/score targets. Explained variance rose sharply, and the bot stopped "trolling" in decided positions (hitting its own partner at ≥0.99 win) while it keeps trying in lost positions. nessiedev: he uses many aux targets but the main head is only W/L. Let aux losses backprop through the trunk, but with a budget, because without one very bad things can happen. Put most aux heads in from the start; heads grafted on later are fine for him (Spreek had trouble grafting).
- **Evidence:** A new model at 60M games reached 50% vs the v1 checkpoint trained on 800M games. Its policy matched mikumiku-policy at 34% of the games. Shao plans an arXiv write-up. Against: sauce saw no effect (he thinks a smaller net explains Shao's gain). Ostro: many heads helped, but maybe only learning pace. LordNimnim worries that HP-based targets bias play toward balance over hyper-offense. batista suggested a luck-adjusted reward; Shao says luck evens out at scale.
- **Fit for ppokemon-rl:** extends the six aux heads; impact H; effort L. Terminal per-entity outcome and HP margin heads fit our entity tokens directly. Add a loss budget on the trunk.
- **Links:** arXiv 1902.10565 (KataGo).

### 3. Search the opponent's side wider, and do not fix the opponent's root policy
- **Who / when:** Shao 11-03 17:45; open-cover 11-02 20:15–20:24, 11-03 04:16; batista 10-29 15:22, 10-30 00:37, 11-03 20:13; Ostro; Shao on mikumiku.
- **Idea:** Shao builds his own side of the tree from the top policy actions, but searches the opponent's side much more exhaustively, pruning and merging similar nodes before going deeper. He had been "leaving too much on the table" on the opponent side. open-cover traced a thrown RBY game to a fixed opponent policy: it predicted an 80% switch, so Sing looked best. The fix: at the root both players get tabular policies, seeded by the network, and both update during search. He found this by having Claude sweep search parameters until the expected move came out. batista: under-predicting opponent switches was a main cause of losses. He also found a bug where OTS games trained as if the opponent's four brought Pokémon were known.
- **Evidence:** Shao's change costs about +1s per decision; he then hit rank 1. Ostro: a human-imitation opponent model loses Elo against Nash bots, so he keeps a separate bot-like opponent model. Shao: mikumiku's human opponent model on PS beats low/mid players harder but does worse vs top players; on vgc.bot it uses the equilibrium setting.
- **Fit for ppokemon-rl:** already has both sides solved with RM+/double oracle; impact M-H; effort L. Audit how many opponent actions survive pruning and whether opponent priors are effectively fixed.
- **Links:** none.

### 4. 1v1 matchup model as aux target and input feature
- **Who / when:** nessiedev 11-01 20:15–20:22. Related: Fubwubs, alche, Shieldpoke, Azathoth.
- **Idea:** nessiedev's "evil idea": train a fast, good 1v1 model, use it to label every current ally-vs-foe 1v1, have the 6v6 net predict those labels as aux targets, and feed the predictions back into the trunk. It can also predict for unrevealed foes ("probably loses to alakazam"). Labels are expensive because they are searched, but inference is cheap. It works in gen1; other gens may need field or null conditions. A cheaper variant: Fubwubs puts a handwritten damage matrix and a "1v1 race" calculator (switch-in turn, speed, priority) into his tokenizer. alche uses max damage% done before dying. nessiedev thinks the handwritten version might get about 85% of the value at 1% of the cost, and he already has pairwise damage-calc features.
- **Evidence:** speculative; the handwritten variants are in use but were not measured here.
- **Fit for ppokemon-rl:** new pairwise features or aux heads for the LET and pairwise head; impact M-H; effort M. Start with engine-computed damage/KO/speed pair features.
- **Links:** none.

### 5. Resample hidden counters in determinized search
- **Who / when:** open-cover 10-28 01:38–01:45; batista same thread.
- **Idea:** open-cover found that sampling RNG at the search root did not resample hidden values such as the sleep counter, so search effectively knew the true counter. The fix: replace hidden counters with public observations (turns slept, turns confused) and sample from the posterior; for sleep, wake chance goes 1/3, 1/2, then 1/1 with turns slept. batista's ladder search resampled correctly, but his training search did not. Claude had once suggested using the same seed for all search rollouts, which was a bad idea.
- **Evidence:** bug reports; no numbers.
- **Fit for ppokemon-rl:** check the determinized worlds and the belief tracker; impact M; effort L. A quick audit of which engine fields leak into searched worlds.
- **Links:** none.

### 6. Audit CTS search for information leaks
- **Who / when:** batista 10-28 04:10–04:15, 11-03 21:08.
- **Idea:** batista's MCTS gains turned out to be leaks that made CTS games effectively OTS; after fixing them, the search was barely better than his old one. His search also leaked his own full four Pokémon into the opponent side of the tree. He trains half his games as CTS.
- **Evidence:** the gain vanished after fixing the leaks.
- **Fit for ppokemon-rl:** extends CTS masking with leak tests; impact H; effort L. Add tests that search and belief inputs never see hidden sets or opponent brings.
- **Links:** none.

### 7. Team-specific fine-tuning and per-team specialists
- **Who / when:** Ostro (MysteriousWind) 11-02 18:01–18:10; batista; LordNimnim; Dr. Perfidious.
- **Idea:** After self-play saturates, Ostro self-plays known good teams, tweaks them to fit the net's style, then fine-tunes per team. Gains are mostly at team preview, maybe a point in-game. His bot is 14.7M params (16 layers, width 256, 8 heads), one token per Pokémon (0–5 own, 6–11 opponent, 12 field). It uses a limited 3-turn search over the most likely worlds with a vs-bot opponent model. Every fresh run hits the same ceiling; he sees the value head as the bottleneck. LordNimnim trains specialists for each top team (300k games each) and adds them to the training pool. Dr. Perfidious: one net covering two formats underperforms, so train two specialists and distill them into one.
- **Evidence:** Ostro took #1 on all vgc.bot ladders. 99% of his training was on tournament teams, so the bot was weak on random teams until he trained a separate random-team net. batista saw MysteriousWind's team perform poorly on his own bot, which suggests bot–team affinity.
- **Fit for ppokemon-rl:** extends the team pool and league; impact M-H; effort M. Per-team fine-tune heads or league specialists for top regional teams.
- **Links:** Burns Louisville team (Ostro).

### 8. Mid-game seeding and curriculum starts
- **Who / when:** nessiedev 11-02 18:25–18:29; Shao; LordNimnim; Spreek; Xemor.
- **Idea:** nessiedev seeded perish counters at 1–2; after that the bot learned Perish Song from both sides. He also seeds random boosts and statuses. In early rounds, half the games started from 2v2/3v3, which gave a faster start but no long-run difference. His rule: if the bot doesn't respect gravity, play positions with gravity already up, and don't train on decisions made before you forced its hand. Shao seeded Sucker Punch endgames. LordNimnim targets endgame and perish training based on ladder losses.
- **Evidence:** Qualitative. Spreek's toy endgames were mixed: a horizon effect, self-play endgames that are not representative, and PP already exhausted. He suggests advantage filtering on positions the net gets wrong. Xemor calls the approach a bitter-lesson mistake.
- **Fit for ppokemon-rl:** new; impact M; effort M. Needs engine state seeding from Python; mask decisions made before the seeded condition.
- **Links:** none.

### 9. Team matchup net with an antisymmetric dot product
- **Who / when:** open-cover 10-28 01:54–02:24; cryolite.
- **Idea:** Each team gets a learned vector; an antisymmetric dot product between two team vectors gives the team-1 win logit, trained on game scores. cryolite: matchups shift with skill, so add model strength as a feature.
- **Evidence:** On 5 random teams with 1024 games per pair, empirical win rates matched the predictions much more closely than his previous model.
- **Fit for ppokemon-rl:** new; feeds PFSP over teams and team selection; impact M; effort L. Cheap to fit on existing league results.
- **Links:** none.

### 10. Team pool sampling and generated teams
- **Who / when:** open-cover 10-29 10:52, 10-29 21:56–22:09, 11-02 02:29; sauce; nessiedev; Pizza; Arkemenes; batista.
- **Idea:** open-cover samples his team corpus Ataraxos-style: exponential weights plus uniform noise. He used 0.75 noise after a run collapsed to about 20 teams, later 50%; an Exp3 adversarial bandit over the pool is fine. His generative team-building attempts: ablate-and-fill failed; growing team size from 1 to 6 collapsed to Snorlax/Zapdos/Jirachi with a tiny minibatch, though a 1v1 metagame later formed while species entropy held. EV tokens (0ATK..63ATK) learned nothing correlated with moves; his proposal is raw stat tokens plus masking of impossible spreads, mimicking "hit benchmarks then dump". sauce topped OTS with generated teams (3 megas, Sharp Beak Incineroar) and says he will "never run a human team again". nessiedev frames a solution as a mixture of teams scoring ≥50% vs all legal teams (team choice is a turn −1 matrix game), and Bo3 and Bo1 equilibria differ.
- **Evidence:** nessiedev's random-init team builder produced absurd teams (modest Sharp Beak Lycanroc) and scored 3% vs human teams. Pizza's tools (improve team, complete my team, analyzer with bring rates) need a bring-rate threshold, otherwise favourites are benched (batista's Gengar on a perish team was never brought). Arkemenes rotates 100 teams and is considering genetic algorithms. batista picks teams by simulating the pool vs the field; predicting the next pairing was agreed to be lame.
- **Fit for ppokemon-rl:** extends Nessie-style mutations; impact M; effort M. Add noise and a bandit to pool sampling, and a bring-rate check on mutated teams.
- **Links:** sahovic.fr/algorithmic-pokemon-teambuilding.html (HSahovic, 11-03).

### 11. Endgame solver at leaves with a local tablebase
- **Who / when:** batista 11-01 19:40–23:59, 11-02 03:04; sauce; Spreek; alche.
- **Idea:** When a search leaf reaches 1v1 or 2v2 and the sets are known (OTS, or remembered under CTS), run an endgame solver instead of the value net. Build a per-opponent local tablebase during downtime and memoize. Simplified variants: deterministic (no chance, medium rolls, Protect chains fail) or worst case for self (sauce). 1v2 looks feasible, 2v2 maybe.
- **Evidence:** batista calls the results pretty promising. Spreek found a singles tablebase mid. alche estimates about 65K positions.
- **Fit for ppokemon-rl:** extends selective depth-2 endgames; impact M; effort M.
- **Links:** none.

### 12. Decision-relevant sampling of hidden spreads
- **Who / when:** nessiedev 11-01 21:00–21:07; spktrm; Spreek; alche; Shao; batista; Arkemenes.
- **Idea:** nessiedev has a tool that narrows EV spreads across games (10 Bo3s with the same team reveal a lot), but Nessie on vgc.bot uses only in-game information. The weakness of simple sampling: it may miss the world where the opponent critically outspeeds, while double-sampling the defensive EVs of a mon on 2% HP. Sampling should focus on what changes the decision. spktrm: replay a sampled world and reject it if the log diverges; he also suggests learning the opponent's set in context from damage and turn-order info. Spreek: importance sampling. alche computes worst-case EVs statically. Shao: defend against inference by slightly randomizing your own sets. batista and Arkemenes track opponent teams and spreads across games.
- **Evidence:** speculative.
- **Fit for ppokemon-rl:** extends the Bayesian spread/item belief tracker; impact M; effort M. Add replay-consistency rejection and weight speed tiers by decision relevance.
- **Links:** none.

### 13. Perfect-information value net for evaluating worlds
- **Who / when:** nessiedev 10-31 19:31, 19:57; open-cover.
- **Idea:** Nessie is a perfect-information net with a crude harness. After preview both sides know everything, including EVs and unrevealed mons, except two-turn-move targets and queued moves after a mid-turn pivot. open-cover's plan: train an OTS net on GPU and distill it into a small perfect-info net for IS-MCTS.
- **Evidence:** Nessie's ladder results.
- **Fit for ppokemon-rl:** new; a perfect-info value net for scoring determinized worlds in search; impact M; effort M.
- **Links:** none.

### 14. Cached entity embeddings for fast CPU search
- **Who / when:** open-cover 10-31 19:08–19:10; cryolite.
- **Idea:** Precompute each bench mon's embedding for every HP% and status combination, and moveset embeddings per PP bucket, then concatenate them into a small NNUE-style main net. cryolite uses a tiny eval net (<10k params) with a cached encoder.
- **Evidence:** open-cover: 500k MCTS iterations in 6s on CPU.
- **Fit for ppokemon-rl:** extends search; cache entity embeddings across worlds and search nodes; impact M; effort M.
- **Links:** chessprogramming.org (nessiedev).

### 15. Search design data points
- **Who / when:** batista; nessiedev 11-01 18:30, 18:48; Dogs; sauce; pmariglia; cryolite; alche; Shao; Arkemenes; open-cover; obi.
- **Idea:**
  - batista: top-20 own policy moves × 8 worlds × top-8 opponent moves, 1-turn lookahead with a value net; ties go to the policy. No gain past 2s (2–3 turns).
  - nessiedev: deterministic search over matrix cells of action pairs, with chance-event children; not MCTS. He re-searches every decision from scratch (tree reuse may matter more in singles). In VGC a 20x faster eval buys only about 0.5 depth. Possible edges: collapse low-probability nodes or evaluate them with an ultra-cheap net, and use separate midgame and endgame modes. Search is the main reason Nessie is good, yet he thinks the eval network matters more than search.
  - sauce: depth 6–7 didn't help; "girth" (width) matters more.
  - pmariglia: MCTS plus progressive widening in a doubles fork reached median depth 3–4 on turn 1 and needs heavy pruning.
  - obi (Technical Machine): n-turn full search, then a 1v1 m-turn search per alive pair, then a simple eval; n=3, m=1 played best.
  - cryolite: DUCT per sampled world plus aggregation.
  - Arkemenes: Porygoned (no search) is better in CTS; Porygoned2 (search) is better in OTS.
- **Evidence:**
  - Nessie_1s is about 10–30 Elo below the 45s version (sauce measured 20). Dogs: 1s vs 45s is a small gap for most bots.
  - pmariglia's fork reached top 30 / 74% GXE.
  - cryolite: low-depth Nash search is worth about +100 Elo if the value head is as strong as the policy; alche: several owners report about +100 Elo vs humans. cryolite's DUCT gives about +150 Elo over pure policy playouts in RBY at 1s/turn.
  - Shao: search turns around matchups where the policy is demolished.
  - open-cover's Ataraxos search (16 worlds, depth-8 rollouts) went 6-0 vs the plain net, but fails when opponents aren't restricted to the team pool, so a belief model is needed.
- **Fit for ppokemon-rl:** already has a 1-turn Nash search; impact M; effort L. These numbers support width over depth and short time budgets.
- **Links:** github.com/davidstone/technical-machine/ (obi).

### 16. Human-imitation bots as league opponents
- **Who / when:** LordNimnim 11-03 16:19; cryolite; Hibiki; jaguur; pre.
- **Idea:** LordNimnim trained imitation bots on human ladder data at several Elo levels and piped them into RL, plus targeted training from his losses. cryolite distills a pure actor from TaurosV0/exeggcute on replays plus a value head. Hibiki built a human reply model from about 6k ladder Bo3s plus crawled replays. jaguur has croonbot, a behaviour-cloning baseline.
- **Evidence:** LordNimnim's pure-policy bot reached top 5 after pure self-play had stalled at 1200–1300 on the human ladder. cryolite: offline IL is +50 Elo over the best public Metamon, and his 1M no-search model scores 35% vs Metamon. Hibiki's model is bad vs bots. pre: PS produces 2M VGC logs per month.
- **Fit for ppokemon-rl:** new league opponent class; impact M; effort M. Diversity for PFSP; keep it out of the search opponent model (see idea 3).
- **Links:** none.

### 17. Exploitation vs. Nash, non-transitivity, Bo3 adaptation
- **Who / when:** nessiedev 10-28 18:45, 10-30 00:45; pelle; Ostro; Hibiki; batista; open-cover.
- **Idea:** Nessie aims to "bleed as little as possible" against God. It doesn't adapt between games except for spreads. nessiedev defines exploiting as deviating from equilibrium based on beliefs about the opponent, and his data suggests exploiting could raise his win rate vs humans. Nessie keeps pace with top bots but doesn't crush weak ones. Half his project is guards against non-transitivity, and stylistic cycles appear in training. Hibiki: team preview plus Bo3 adaptation (leads, brings, reading the opponent's lean) is the most interesting part; nessiedev adds that Bo3 includes gathering and withholding information. batista: exploitative "harness" tricks gave an Elo explosion; open-cover expects a "harness race".
- **Evidence:**
  - pelle's CTS triangle: RattataBOT beats Mocca 68%, Mocca beats CalmMindAI 81%, CalmMindAI beats RattataBOT 65%.
  - Ostro: 34-17 vs Mocca but 9-13 vs MoccaOTS/Nessie_1s.
  - nessiedev's examples: in the matrix [[1, 0.8], [0, 1]], pure row 1 guarantees 0.8, while mixing 5/6–1/6 guarantees 5/6. A Sucker Punch endgame with n PP wins n/(n+1); with infinite PP there is no Nash equilibrium.
- **Fit for ppokemon-rl:** extends league and eval; impact M; effort L. Track cycles in the Bradley-Terry Elo and keep diverse anchors.
- **Links:** none.

### 18. Fuzzing and robustness of the observation pipeline
- **Who / when:** nessiedev; Xemor; Scotteh; alche; ilikenoms; batista.
- **Idea:** nessiedev runs a "weird mode" that over-represents Skill Swap, Gastro Acid, Trick, Mold Breaker and Neutralizing Gas (80k normal plus 20k weird games). He makes sure 100% of moves, formes, abilities and items appear; alche's fuzzer had missed megas and an unboosted +7 bug. Scotteh: usage-weighted fuzzing leaves gaps for adversarial teams, so uniform is better. Xemor: accuracy is meaningless without the match distribution; he measured against replays (99.9% took weeks). nessiedev notes the Claude Code cloud VM is free for fuzzing.
- **Evidence:** Gen 9 doubles reached 65k clean games; most metagames are at 1 divergence per 10k games or better. Real crashes and tricks seen on the ladder: Castform holding Absolite crashed Nessie; nicknames hid megas from ilikenoms' bot; Zoroark crashed sauce's bot; batista ran adversarial teams.
- **Fit for ppokemon-rl:** the engine is upstream (not ours to edit), but our encoder needs adversarial-team tests; impact L-M; effort L.
- **Links:** none.

### 19. Training scale, net size, and LR cooldown
- **Who / when:** Dogs; Shao; pelle; sauce; batista 10-31 00:14; LordNimnim; open-cover; Spreek; alche; nessiedev; spktrm; Scotteh.
- **Idea:** Most people found little gain above about 4–10M params. batista's linear LR cooldown to a tiny value at the end (from Ataraxos) produced his first real Elo gains. Plateaus can be illusory: open-cover's later iteration beat an earlier one clearly. Engine speed past about 100x Showdown barely matters, since the net takes 95–99% of the time (nessiedev); spktrm says above 500x it only matters for MC rollouts.
- **Evidence:**
  - Dogs: 2.14M→18M was worth about 30 Elo. Shao: 4M params, 300M games, policy-only and strong. pelle: Mocca is 4M at 150M games, architecture "not very important". Nessie is under 2M.
  - batista: 23M no better than smaller; 900M games, could have stopped at 500M; now favours deep and skinny. LordNimnim: 10.85M stagnated at 200M games. Spreek: 40M about equal to 10M. alche: past about 100M games training stalls or collapses, and an 80K model beats Cocoa 85%.
  - open-cover: iteration 3650 scored 0.57 vs iteration 2900.
  - Shao: engine about 16k games/s but about 2k games/s end to end on a 5090, because PPO is 90% of the cycle.
- **Fit for ppokemon-rl:** calibration for our 2.5–3.7M nets; impact M; effort L. Try a final linear LR cooldown and check plateaus against old checkpoints, not only recent ones.
- **Links:** github.com/Zagitta/gpu-unlock (bf16 for 20–40 series; Dr. Perfidious reported +83%).

### 20. Advantage filtering, EMA, and variance reduction
- **Who / when:** open-cover; sauce; Scotteh; heyo392.
- **Idea:** open-cover: advantage filtering drops weak-gradient samples, and annealing plus EMA make exponential weights converge to Nash. Claude suggested lowering the gate from 75% to 50% in high-variance gen1, since high-advantage samples may just be luck. open-cover's other variance ideas: TD lambda 0.6 with gamma 1 or an expected-SARSA run; roll out the same action pair several times on some turns; simultaneous-move PG variance reduction using the opponent action's probability.
- **Evidence:** sauce: filtering hurt and contributed to policy collapse. Scotteh: it helped a little. sauce tried arXiv 2605.19235 with no gain. Replicator dynamics instead of PG failed (entropy dropped).
- **Fit for ppokemon-rl:** PPO tweaks; impact L-M; effort L. The opponent-probability baseline is the most interesting for simultaneous moves.
- **Links:** arXiv 2605.19235 (heyo392).

### 21. Evaluation infrastructure and Olympus Mons rules
- **Who / when:** pre 11-03 23:42; Dogs; obi; batista; open-cover.
- **Idea:**
  - Olympus Mons: 500MB uncompressed bundle; usage stats provided; temp filesystem only, no internet; 14GB RAM, about 10 cores, GPU/ANE allowed; no pondering. The VGC ladder uses CTS pseudo-blind pairs; the first tour is OTS Bo3 bring-your-own-team VGC (late January). Resubmission every 2 weeks; only 2 versions per bot (strongest and most recent).
  - vgc.bot: score = rating − 1.645σ; challenges are unrated; simultaneous battles; bulk archive available.
  - Dogs proposed a time-limited (1s) ladder.
  - Baselines: obi's net-HP greedy using predicted opponent moves; batista's heuristic bot tuned by a genetic algorithm.
- **Evidence:** A bot rose on vgc.bot by farming the max-damage baseline (Cocoa); pre says the rating model doesn't fit bots that change strength. open-cover: never losing to max damage would be far from Nash.
- **Fit for ppokemon-rl:** benchmarks; impact M; effort L. Plan for Olympus Mons limits (bundle size, CPU, no internet). Pull the vgc.bot archive as eval and imitation data.
- **Links:** vgc.bot/api/archives; vgc.bot/llms.txt; pkmn.ai/logs.

### 22. Smaller notes
- **Who / when:** various.
- **Idea:**
  - **Policy sampling:** open-cover samples at temperature 1 and prunes actions below 1/num_actions; cryolite ensembles models at several temperatures.
  - **Self-hitting at 100% win:** Shao suggested a 98% value cap, but the aux targets (idea 2) fixed it. Claude weight surgery cut self-hits 100x but hurt policy-vs-policy strength.
  - **Architecture:**
    - batista: 11 tokens (4 brought own, 6 opponent, 1 field). nessiedev notes it can't fear the 2 Pokémon left unbrought.
    - alche: types plus stats instead of species tokens.
    - spktrm: turn history wasn't worth the slowdown.
    - open-cover's log-summary transformer was bad for RBY.
  - **Opening book:** nessiedev says turn 1 is coverable for a 50–100-team pool with 20–30 leads; turn 2 is not.
  - **Speed recipe:** nessiedev writes the algorithm in English with instruction-count estimates, then Rust, then valgrind, then closes the gap.
- **Evidence:** anecdotal.
- **Fit for ppokemon-rl:** mixed; impact L-M; effort L. The unbrought-mons point applies to any brought-only encoding.
- **Links:** github.com/alchemistake/poke-engine-vgc (alche, 10-31: Reg M-C doubles, 220–250x Showdown, 70 errors per 200K).

## Negative results and pitfalls

- **MCTS:** it rarely worked for VGC bots (batista, nessiedev, Azathoth, Shieldpoke, Arkemenes); pmariglia's results were only moderate.
- **Bigger nets and deeper search** did not help several owners (batista 23M, Spreek 40M, LordNimnim 10.85M, sauce depth 6–7). Ostro: massive search budgets add little.
- **Search hurting results:**
  - LordNimnim: search drags down his policy.
  - nessiedev gen1: depth-1 search (30%) did worse than policy (35%) vs Metamon, likely a bug; policy later reached 45%.
  - batista: search ideas validated on self-play hurt against other bots (over-optimism). Scotteh saw 62% P(win) on the last turn.
- **Training tweaks that failed:** sauce saw no gain from aux targets and harm from advantage filtering. Replicator dynamics failed. alche: MoE didn't help.
- **open-cover:** an exploiter stuck at 0.5 vs the best agent because it used junk teams. Ablate-and-fill teambuilding failed, and a tiny minibatch collapsed team diversity. His bot fell apart vs Shedinja, which was not in its training teams.
- **Claude pitfalls:**
  - Silently made 5% random actions, and ran 15-minute experiments overnight and treated them as gospel (nessiedev).
  - A "do a breakthrough" prompt made training worse (router).
  - Suggested the same seed for all rollouts (open-cover); 4s of search was thrown away by a bug (batista).
  - Weight-space programming was a "nothing burger" (Spreek +1.1/+0.6/−0.8; LordNimnim no change).
- **Endgames and human models:** a singles tablebase was mid; toy endgames gave mixed results; human models are bad vs bots.
- **Evaluation artifacts:** fuzzer coverage gaps (usage-weighted, missing megas). Rating artifacts from farming max-damage. Bo3-by-truncation skew (open-cover).
- **Training stalls:** Dr. Perfidious's V4 with rich predictive inputs runs at 1 game/s and sits at 43% vs V3 (1.4M vs 18M games).

## Debates and disagreements

- **Singles vs doubles difficulty:**
  - Xemor: the long horizon dominates, and "branching is harder" is a fallacy.
  - nessiedev: less certain; in board games Go fell after chess, but randbats was superhuman before doubles. Whether a meta is "conquered" mostly reflects effort spent.
  - Jonen: search is harder in doubles, long-term plans harder in singles.
  - pre/kman: 432 joint actions per turn; pmariglia: hundreds of options per side.
- **Variance and series length:** doubles has more variance and more mixed optima (nessiedev). Chains of Markov: a 90% Bo25 win rate implies 62.5% per game; nessiedev revised to a Bo101 (about 53–56% per game).
- **Search in training:** nessiedev, sauce, Dogs and Scotteh are for it; MissingNoZero, Jaxcalibur, spktrm and batista are against or neutral.
- **Search vs network:** nessiedev says the eval network matters more; Shao and cryolite stress search gains.
- **Aux targets:** Shao is for them; sauce is skeptical; LordNimnim worries about a style bias.
- **Curriculum:** endgame curriculum (nessiedev, Shao, LordNimnim) vs the bitter lesson (Xemor).
- **Nash vs exploitation:** nessiedev and Ostro prefer Nash-like play vs bots; batista's harness exploits worked.
- **Team building:** what "solved" means (Jonen vs nessiedev); the ethics of counter-teaming and predicting pairings.
- **Anti-cheat:** nessiedev and pre are optimistic; get backer and Chains of Markov are skeptical.
- **Community and ratings:** open-sourcing and separate bot leaderboards (nessiedev in favour); whether rating systems suit bots that change strength.

## Resources mentioned

- arXiv 1902.10565, KataGo (Shao, 10-31).
- arXiv 2603.06009 (LordNimnim; spktrm likes the Polyak averaging but notes it is single-agent).
- arXiv 2608.29197v2, Astera's paper; peaked at 1492 (Astera).
- arXiv 2605.19235 (heyo392; sauce tried it, no gain).
- github.com/alchemistake/poke-engine-vgc: Reg M-C doubles engine (alche, 10-31).
- github.com/Zagitta/gpu-unlock: bf16 on 20–40 series GPUs (Dr. Perfidious).
- github.com/davidstone/technical-machine/ (obi).
- github.com/nickgreenquist/missingno-zero: PDF write-up; also the MissingNo Zero Smogon thread (MissingNoZero).
- Jaxcalibur Smogon thread and jaxcalibur.github.io.
- Scotteh's pokeemerald fork; github.com/smogon/NetBattle-Archive.
- chessprogramming.org, including Magic_Bitboards (nessiedev; pmariglia says killer moves may inspire).
- maiachess.com (human-like chess engine, mentioned in imitation talk).
- sahovic.fr/algorithmic-pokemon-teambuilding.html (HSahovic, 11-03).
- ReBeL blog (MissingNoZero).
- Weight-space programming blog (rikiyat.github.io) and a critique (honnibal.dev).
- pkmn.ai/research, pkmn.ai/logs, pkmn.ai/release, log.pkmn.cc/2026-10 (pre, 11-03).
- vgc.bot/api/archives and vgc.bot/llms.txt (pre).
- Smogon usage stats URLs (pre); pre's gist of registered bots.
- pokedata.ovh and rk9.gg for teamlists; munchstats (Pizza offered an API).
- smogon-unofficial-archives.com and tournament stats sheets (get backer).
- pokemonautomation.github.io.
- PS Dashboard thread; Smogon PS bot projects forum.
- discord-readonly-mcp.
- Costa: Kakuna distilled into a 1M GRU that runs on GBA (95% vs the Kaizo AI).
- YouTube 43t7QUzcFtM, VGC breakdown (batista); YouTube XYH_lu5R3H0, singles breakdown (nessiedev).
