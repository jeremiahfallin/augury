# Chunk 17: 2026-11-25 to 2026-12-07

The channel focused on Olympus Mons (OM, the pkmn.ai arena on Mac Minis): bundling bots, the first ladder results, and a new rating model. Through the period it debated whether test-time search really helps, especially in VGC, and swapped PPO/Ataraxos training recipes for breaking plateaus (winsorized advantages, big batches, weight averaging, growing the net). Late in the chunk Reg M-D launched, and attention moved to team building: staged elimination, field-weighted matchup prediction, Thompson sampling over teams, and EV tuning. Bots that adapt to individual opponents across matches (Ostro, batista) also came up. nessiedev posted once (11-26); MildThings did not appear. nessie and Shao were mentioned second-hand.

## Ideas

### 1. Search should refine the policy prior, not replace it with a raw Nash of the value matrix
- **Who / when:** open-cover (11-25 04:07–04:49, 11-26 04:40); Montana (11-25 01:24, 04:20); batista (11-27 22:06 and later).
- **Idea:**
  - open-cover argues that solving a Nash equilibrium directly on a value matrix is discontinuous in the entries, so it is fragile when values are noisy. Most of the signal is in the policy.
  - His modified MMD search treats the policy as a prior and pulls toward it. It tabularizes the opponent's response and adds an anti-cycling fix.
  - Montana says a small top-2/3 × top-2/3 policy matrix with heavy randomization over rolls gives most of the gain in doubles.
  - batista's ExIt search is a 1-ply top-16 × top-16 expected-value search. His Gen 1 plan is full-width 1-ply expectimax plus a KL-regularized 9×9 Nash solved with RM+.
- **Evidence:**
  - Modified MMD beats policy-only about 2:1 at test time in RBY/ADV. open-cover gave up on train-time search.
  - Montana: 1-turn value-matrix search beats policy alone about 60-40 in every doubles experiment, even after temperature sweeps.
  - open-cover's first Bayes-Nash test went 60-88 because not every joint action was explored.
- **Fit for ppokemon-rl:** already has a PiKL-regularized RM+ matrix search. Extend it by checking the KL weight λ, guaranteeing that every top-k joint action is explored, and trying an MMD-style magnet update with a tabular opponent response. Impact H, effort L. Our search is the same shape, so the tuning advice applies directly.
- **Links:** https://github.com/pokemon-labs/lrsnash/blob/rewrite/PERFORMANCE.md (bimatrix solver speeds)

### 2. Asymmetric Bayes-Nash across worlds, with sets inferred by the net
- **Who / when:** Shieldpoke (11-30 13:28; 12-03 00:23, 04:22).
- **Idea:**
  - Shieldpoke's v2 search solved a single pooled Nash over the average of the sampled worlds.
  - v3 solves an asymmetric Bayes-Nash: each opponent type (world) gets its own best response, while our strategy is shared across worlds.
  - It also stopped pruning usage-stat set pools by elimination and instead infers the opponent's sets from what the net knows.
  - Selective depth usually reaches 3–5 plies and at most 11–12, over 48 worlds.
  - He says the gap between VGC and singles search is mostly a CTS-vs-OTS gap.
- **Evidence:**
  - Search is worth about 400 Elo for his bot.
  - With search turned off he went 50/50 at about 1700, after 1.5M self-play games.
- **Fit for ppokemon-rl:** extends the Bayesian Nash search and determinized worlds. Check whether we average payoffs across worlds (the pooled v2 approach) or let the opponent's response depend on its world. Seeding worlds from the belief heads rather than set pools is a natural fit with the CTS belief heads. Impact H, effort M. Under CTS hidden spreads and items this is exactly our setting.
- **Links:** none

### 3. Evaluate search fairly: search vs search, puzzle suites, and ladder bandits
- **Who / when:** Scotteh (around 11-30); Shieldpoke (12-03 01:06); sirpopiel (12-03 11:26); HSahovic and wildfire (Loxias wiki).
- **Idea:**
  - Measuring search against the same policy playing both seats inflates the gain. Test search against search, or against other bots.
  - Shieldpoke built a puzzle suite of positions with known best actions so search changes can be tested in minutes rather than days. It correlates well with match results.
  - sirpopiel is also moving to puzzles for validation but finds a representative set hard to build when version-to-version Elo gaps are small.
  - HSahovic and wildfire A/B test variants with ladder bandits.
- **Evidence:**
  - Shieldpoke reports good correlation between puzzle scores and match results.
  - For context, pre says Noam Brown has said search is worth about 1000 Elo in chess (12-04 00:18).
- **Fit for ppokemon-rl:** extends the benchmarks. Add a puzzle set mined from our own games (positions where a deeper search and a shallow one disagree) and a search-vs-search harness. Impact H, effort M. VGC search gains are contested (see Debates), so we need a cheap and trustworthy way to measure them.
- **Links:** https://pkmn.ai/wiki/projects/Loxias

### 4. Omniscient (perfect-information) critic used only in training
- **Who / when:** batista (11-30 19:03); cryolite (around 11-27); batista reports that nessie trained with perfect info or an omniscient critic (11-26 and 11-30, second-hand).
- **Idea:**
  - Give the value/critic head both teams' full information during training only. The actor still sees only legal information, so inference is unaffected.
  - This lowers the variance of advantages under hidden information.
- **Evidence:**
  - cryolite says an auxiliary critic that sees both teams helped.
  - batista was A/B testing his version.
  - The nessie claim is second-hand.
- **Fit for ppokemon-rl:** new for CTS. Today the critic sees only what the actor sees. An asymmetric critic is a small change to PPO, and the payoff is largest in CTS, where spreads and items are hidden. Impact H, effort M. This is standard asymmetric actor-critic, and our engine can expose the full state cheaply.
- **Links:** https://gameautoresearch.github.io/ (freezai, 11-30; the source of batista's idea)

### 5. Winsorized advantages and big batches break plateaus, and many plateaus are just noise
- **Who / when:** cryolite (11-25 01:33–06:13; 11-27 21:00–21:38; 11-29 19:53); open-cover (11-27 21:29–21:33).
- **Idea:**
  - Clip extreme advantages to percentiles (winsorizing) before the PG loss.
  - Grow games per iteration: Ataraxos's rby4 used 8,192 parallel games per iteration.
  - cryolite found that his apparent plateau was really a noisy gradient. In a convex analogy, batch size behaves like weight averaging over the second half of training.
- **Evidence:**
  - Winsorizing "helps denoising a ton" and broke his plateau the same day.
  - Ataraxos was +75 Elo over his baseline.
  - One more day of training past a "plateau" gave about +50 Elo.
  - Advantage filtering at 0.5 may be a placebo.
  - Sharper policies did worse against Ataraxos self-play.
- **Fit for ppokemon-rl:** extends PPO. Winsorizing is a few lines, and batch-size and games-per-iteration sweeps are cheap. Impact M-H, effort L. Both are low-risk changes.
- **Links:** none

### 6. Weight and checkpoint averaging with a high constant LR
- **Who / when:** batista (11-27 13:17, 14:07–14:31); cryolite (11-27 21:38).
- **Idea:**
  - Train at a high constant LR and average checkpoints from training, for example over the whole second half.
  - batista found that averaging works only when the LR is high enough for the checkpoints to actually differ.
  - Averaging separate runs also helped cryolite.
- **Evidence:**
  - batista's agent proposed averaging and it was a win.
  - An earlier attempt at low LR gave nothing.
  - LR tapering did not help him, because you can't tell a real plateau from a fake one.
- **Fit for ppokemon-rl:** new. Average the league checkpoints (EMA or SWA) and evaluate the result as an extra league member. Impact M, effort L. We already save checkpoints.
- **Links:** none

### 7. Plateau playbook: halve the LR on stalls, grow the net, and use a size curriculum
- **Who / when:** HSahovic (11-27 17:10–17:40; 11-30 21:32; 12-04 15:40); Costa (11-27 05:12; 11-30 20:59); Shieldpoke (11-27 05:18); Scotteh (12-02 22:48; 12-05 02:21).
- **Idea:**
  - HSahovic's LR schedule starts at 3e-5, halves after a couple million games without progress, and stops at 3.75e-6.
  - When stuck he doubles the net ("Sahovic's Law"): his gen1 net went 4M → 9M → 21M.
  - For Reg M-D he resumes his Reg M-C models and trains to plateau against smaller models: nano to plateau, then small against nano, and so on.
  - Shieldpoke broke plateaus with LR decay, gradient clipping and KL regularization.
- **Evidence:**
  - Costa's LR sweep on Gen 3 OU (10M transformer, batch of about 280k decisions = 6,144 battles × 32 steps) at 512 updates: 3e-5 → 28%, 1e-4 → 51%, 3e-4 → 57%. That is one seed and measures early efficiency. His view is that more data beats hyperparameter sweeps.
  - Scotteh forked a run that had not fully plateaued and kept it at full LR; that seemed stronger.
- **Fit for ppokemon-rl:** extends training. Use a plateau-triggered LR halving schedule, and grow the LET or MLP with a warm start from the smaller net. Impact M, effort M. These are concrete numbers we can copy.
- **Links:** https://pkmn.ai/wiki/projects/Loxias

### 8. Distill from a perfect-information teacher, and give the student a Q head
- **Who / when:** open-cover (11-25 17:39; 11-26 04:40, 20:49; 11-28 19:28, 22:25).
- **Idea:**
  - open-cover trained pi4, a 10–15M net that sees both teams. It has a W/D/L value head, two policy heads, an expected-SARSA Q head, and auxiliary roll inputs. He then distilled it into an honest student.
  - Adding a Q head to the student and matching it to the teacher's gave small, free gains.
  - A SARSA Q head also allows MMD search without running the simulator.
- **Evidence:**
  - At about 2.5M games each, pi4 beat rby2 0.685 (1399-7-642 over 2048 games).
  - The student beat his old A0-style net ginger, which has the same size, 0.814 over 4096 games.
  - The teacher beats the student 59-5, so small students still lose a lot.
  - rby4, a non-cheating net trained longer, was a better teacher than pi4.
- **Fit for ppokemon-rl:** extends ExIt distillation. A perfect-info teacher is cheap with our engine. A student Q head would also give sim-free 1-ply payoffs for the matrix search. Impact M, effort M-H.
- **Links:** none

### 9. Warm-start order: distill or ExIt first, then PPO
- **Who / when:** cryolite (around 11-27); HSahovic (around 11-27); LordNimnim (around 11-29–12-01).
- **Idea:**
  - Starting PPO from a distilled or ExIt policy helps a lot. HSahovic distills everything and catches up to the teacher in a couple million games.
  - LordNimnim found that ExIt from scratch followed by PPO works, but PPO followed by ExIt did not.
- **Evidence:**
  - LordNimnim: about 58% for the ExIt-then-PPO order; scratch ExIt gave about +1 after 5 days. His ExIt bot played like his PPO specialist. One bug: the ExIt targets used the opponents' true sets.
  - cryolite: distilling his Tauros model to 1M parameters lost only about 10 Elo.
- **Fit for ppokemon-rl:** extends ExIt and PPO. When a new regulation lands or the net grows, warm-start from a distilled ExIt policy. Make sure ExIt targets never use the opponent's true sets under CTS. Impact M, effort L.
- **Links:** none

### 10. Keep the value loss from swamping the shared trunk; redundant auxiliary info helps
- **Who / when:** MissingNoZero (11-27 23:33); cryolite (around 11-27).
- **Idea:**
  - Scale down the value-loss gradient into the shared layers so it doesn't overpower the policy representation.
  - cryolite found that feeding redundant auxiliary information (things the net could compute itself) still sped learning.
- **Evidence:**
  - MissingNoZero used this trick for a 0.8M net that hit #1 in Gen 1 randbats after 13 hours of pure self-play on an M4 Mac.
- **Fit for ppokemon-rl:** extends the PPO loss and the six auxiliary heads. Audit the per-head gradient norms on the trunk. Impact M, effort L. With six auxiliary heads plus value, trunk interference is likely.
- **Links:** https://github.com/nickgreenquist/missingno-zero/blob/main/GEN1_IN_13_HOURS.md

### 11. Remember individual opponents across matches, and pass information between Bo3 games
- **Who / when:** Ostro (12-04 19:03; 12-06 03:53, 03:56); batista (12-03 22:19; 12-04 01:45; 12-05 23:32); HSahovic (11-28 03:40); sauce and batista on determinism (12-06 03:39–03:50).
- **Idea:**
  - Ostro's search keeps a recency-biased memory of each opponent. When it sees a new set it stops trusting stale memory, and it guards against repeating mistakes.
  - batista builds profiles of opponents in order to exploit them. He even added a module aimed at one specific bot.
  - HSahovic found his bot passed no information between Bo3 games.
  - On OM, memory is wiped between matches, so batista says deterministic play is optimal there.
- **Evidence:**
  - batista says Ostro's bot shifts its play as soon as batista gains an edge, a cat-and-mouse dynamic.
  - Ostro held top spots on vgc.bot.
  - batista had a profile bug that mixed in about 10k games from the previous regulation and only triggered against one bot.
- **Fit for ppokemon-rl:** new. At minimum, carry revealed sets, items and spreads into the belief prior for games 2 and 3 of a Bo3. Optionally keep a per-opponent posterior across matches on persistent ladders. Impact M-H for Bo3 and ladders, effort M.
- **Links:** none

### 12. Train against mutated teams, and weight sampled worlds by frequency
- **Who / when:** Ostro (12-01 07:44–07:59); wildfire (around 12-01–12-02); dogs (around 11-30).
- **Idea:**
  - A bot trained only on its own or curated teams collapses when it pilots, or faces, teams outside that distribution.
  - At preview, sample worlds weighted by how often each set occurs, not from a deduplicated set list.
- **Evidence:**
  - Ostro's bot had a 29% win rate when piloting teams other people submitted, because he had not trained with mutation. His search also used worlds:1 and sheetGuesses:1, which mutated teams punish.
  - wildfire found a bug where preview world sampling deduplicated sets.
  - dogs said Chimera's CTS support was bolted on, with a bad prior over 428 random teams.
- **Fit for ppokemon-rl:** already has Nessie-style mutations. Check that the world sampler and belief tracker weight sets by frequency. Impact M, effort L. Cheap insurance.
- **Links:** none

### 13. Infer the opponent's team from the likelihood of their moves under the policy
- **Who / when:** open-cover (11-25 05:41); sauce and LordNimnim (11-25 and later).
- **Idea:**
  - For each candidate opponent team or set, accumulate the log-probability that our policy, playing from their seat, would have chosen each observed action.
  - Use the result as a Bayesian posterior over sets and teams.
- **Evidence:** mixed. sauce saw a small gain; LordNimnim saw no help in CTS VGC.
- **Fit for ppokemon-rl:** extends the Bayesian spread/item belief tracker with an action-likelihood term next to the damage-roll evidence. Impact M, effort L. The data is already in the tracker, but the gain is unproven in VGC.
- **Links:** none

### 14. Imitation "jars" of rival bots as diverse league opponents
- **Who / when:** batista (11-30 01:49, 05:23); Ostro (around 12-01).
- **Idea:**
  - batista trains imitation nets ("brains in jars") on scraped vgc.bot games of other bots and uses them as training opponents for diversity.
  - He suggested sharing jars so everyone's training benefits.
- **Evidence:**
  - None quantified.
  - Ostro warned that frozen "reply model" opponents are bad in the long run.
  - batista also fine-tunes against play habits scouted from vgc.bot (11-26).
- **Fit for ppokemon-rl:** extends the league as extra exploiter-style opponents built from public logs (vgc.bot and pkmn.bot archives). Keep their share small. Impact M, effort M.
- **Links:** pkmn.bot/api/archives (pelle, 12-03); https://pkmn.ai/wiki/projects/mewstruck

### 15. Staged-elimination team search, weighted by the actual field
- **Who / when:** batista (11-28 02:25; 12-03 18:23; 12-06 04:03, 21:47–22:26); Ostro (12-06 04:02); router critique (12-06 22:36); Braindean (12-03).
- **Idea:**
  - batista's pipeline has five steps:
    1. Play preliminary games to infer the exact spreads of the teams on the ladder.
    2. Play his pool against the pool he actually meets, weighted by how often he meets each opponent.
    3. Run staged elimination: all scraped teams for a few games each, then the top 500, then 100, then about 3.
    4. Tweak the winner.
    5. Have his OTS net rate the meta.
  - Ostro changes teams only after an elimination round on the candidates.
  - Braindean's trickroom.dev uses no-search self-play to score matchups.
- **Evidence:**
  - batista says predicted matchup win rates landed within about 2–4% of observed ladder results against the strong bots (realistically about 10%).
  - router warns that the cheap batched-sim first stage is low confidence and biases toward hyper offense and simple game plans. batista agrees.
- **Fit for ppokemon-rl:** extends the team pool. Use successive-halving tournaments on our engine with policy-only play for the early stages and search for the finals. Impact M-H, effort M.
- **Links:** https://gist.github.com/pkmnbotguy/a8d2e086436f8668 (batista's team-building method; cited by its short id in chat, 12-06 22:08); https://trickroom.dev/

### 16. Mixed team strategies: Nash or CFR over teams, and Thompson sampling at play time
- **Who / when:** heyo392 (12-06 03:58–04:15); sauce (around 11-29 and 12-06 04:25); HSahovic (12-06 22:29–22:34); sirpopiel (11-28 20:40).
- **Idea:**
  - Treat team choice as a game. heyo392 says there is no single good team, only a good distribution of teams, so solve for equilibrium team frequencies with CFR or regret matching.
  - sauce runs a Nash-weighted mix to minimize exploitability.
  - HSahovic rotates 6 teams with Thompson sampling, upweighting teams that do well against specific opponents. sirpopiel did the same when testing generated teams.
- **Evidence:**
  - heyo392's generated OU teams score 64% against strong human teams when the same policy (xatu zero's) pilots both sides.
- **Fit for ppokemon-rl:** new. The team-pool matchup matrix from idea 15 can be solved with the existing RM+ solver to get a team mixture, then Thompson-sampled on ladder. Impact M, effort M. This reuses our matrix machinery.
- **Links:** none

### 17. Team-pool sourcing and coverage
- **Who / when:** batista (12-03 18:25, 21:22; 12-05 14:49); dogs (12-05 14:56); HSahovic (11-26 11:41; 12-05 14:58); Mateus (12-05 14:51–14:59); pelle and LordNimnim (12-03 13:10); router (12-05 15:25); Braindean (12-05 07:34).
- **Idea:**
  - batista periodically re-scrapes Limitless and Showdown replays and sprinkles in variety so every legal mon appears at least once.
  - dogs says generated teams only need to be decent about 1% of the time for the bot to generalize; then use the bot to filter for good ones.
  - Bootstrap with poke-env's smogon-stats teambuilder (HSahovic).
  - Infer OTS-hidden spreads by combining replays plus damage math (pre 11-30; batista 12-05).
  - Mateus had an LLM extract about 120 M-D teams from screenshots, pastes and videos. It was expensive.
  - pelle buckets mons by role in his random-team generator.
- **Evidence:** Braindean found that 36% of scraped Showdown replays were bot games; one bot account played about 3.2k games in a week.
- **Fit for ppokemon-rl:** extends the RC team pool and mutations. Add a coverage guarantee, a bot-account filter for any replay-derived data, and the role-bucket mutation idea. Impact M, effort L.
- **Links:**
  - https://gist.github.com/pkmnbotguy/ea13cfea7a02201a6544113be7a8c9ed (top ~500 M-D teams)
  - https://github.com/pkmn/teams
  - https://silph-scope.com/rentals
  - https://poke-env.readthedocs.io/en/stable/modules/teambuilder.html#module-poke_env.teambuilder.smogon_stats_teambuilder

### 18. Tune EV spreads to damage-calc survival thresholds
- **Who / when:** batista (12-06 02:09–02:51, 12:22–12:24); Scotteh (12-06 12:11).
- **Idea:**
  - Have the agent enumerate the EV thresholds that guarantee specific survivals (for example, Kingambit surviving a sun-boosted Weather Ball from Mega Charizard Y), test those candidates in sims, and keep the best.
  - batista also adapts EVs to the current ladder.
- **Evidence:**
  - Scotteh, from self-play: EVs had a smaller effect than most other changes.
  - batista: EVs matter least next to items, moves and species, but fixing bad EVs gave real gains.
- **Fit for ppokemon-rl:** extends the Nessie mutations with a damage-threshold spread mutator. Impact L-M, effort L.
- **Links:** https://pokepast.es/82d5becc8cc73efc (batista's spread example)

### 19. Paired-seed variance decomposition: matchup versus RNG
- **Who / when:** Shieldpoke (12-05 06:07–08:26).
- **Idea:**
  - Run self-play with fixed team pairings and fixed RNG seeds to separate the outcome variance due to matchup from the variance due to dice.
  - This tells you how many games you need, and whether to pair seeds and teams when evaluating.
- **Evidence:**
  - Singles OU table: Gen 9 matchup ±21% with a low RNG score of 17; Gen 1 matchup ±7% with RNG 87; Gen 7 matchup ±25%.
  - Shieldpoke notes that hidden-information effects such as Tera are not captured.
- **Fit for ppokemon-rl:** extends the benchmarks, which already use common random numbers. Measure the same for Reg M-C/M-D doubles to size A/B tests and justify team-swapped, seed-paired evaluation. Impact M, effort L.
- **Links:** none

### 20. Rating models that account for team-matchup variance and seat effects
- **Who / when:** pre (12-04 00:10, 19:35–23:04; 12-05 03:36); HSahovic (12-04 00:06); open-cover (12-04 19:44); pmariglia (12-04 17:10).
- **Idea:**
  - OM now uses a random-effects logistic model over a 5-category Davidson model, a Bradley-Terry generalization with ties. It models the match-level spread due to team and seat (σ_τ) and a tie weight (κ).
  - Ratings are refit by batch MAP over the whole history.
  - Standings sort by MAP Elo with an SE ≤ 30 gate (about ±59 at 95%).
  - The prior N(1500, 350²) is worth only about half a match of information; tightening it to 200 saves about one match.
  - open-cover proposed per-team-pair handicaps, but there are too few repeats.
- **Evidence:**
  - pre found that high matchup variance compresses ratings.
  - P1 won 53.7% over about 1,600 battles; pmariglia thinks it is small-N noise. OM swaps seats within a match anyway.
  - pre expects about ±15 Elo for VGC within a 3-month season, never ±5.
- **Fit for ppokemon-rl:** extends the Bradley-Terry Elo with a ties category, a matchup random effect, and seat-swapped pairs. Impact M, effort L.
- **Links:** https://pkmn.ai/rules; https://gist.github.com/scheibo/f271675f7ab4cbef4d4d97cb9e79453b; https://tcec-chess.com/bayeselo.txt

### 21. Exploitativeness metric
- **Who / when:** dogs (11-30 17:33–22:00; 12-01 00:29).
- **Idea:**
  - Measure how much a bot over- or under-performs its rating against lower-rated opponents.
  - Exploiters do better against weaker bots than their rating predicts.
  - dogs also has untried ideas for a "contempt" setting.
- **Evidence:**
  - ExIt bots and search bots exploit less.
  - The metric correctly predicted that Ostro Lab uses ExIt and got Mocca wrong.
  - Bring-your-own-team ladders are a big confound.
- **Fit for ppokemon-rl:** new league diagnostic computed from the existing match data. Impact L-M, effort L.
- **Links:** none

### 22. Separate OTS and CTS networks, and resume at a regulation change
- **Who / when:** batista (12-03 18:24–18:27); HSahovic (around 11-30; 12-04 15:01–15:40); awsome-battler (12-04 14:58).
- **Idea:**
  - batista now trains OTS and CTS as fully separate branches rather than sometimes fine-tuning one from the other.
  - When fine-tuning for one team, train 100% on that team and keep the generalist separate.
  - HSahovic trains singles models on a mixture of formats and resumes from the previous regulation's models.
- **Evidence:** HSahovic's OTS fine-tune did not improve OTS after 40M games.
- **Fit for ppokemon-rl:** relevant to the CTS masking work. Consider a separate CTS branch instead of one masked model, and resume from the Reg M-C weights for Reg M-D. Impact M, effort M.
- **Links:** none

### 23. Architecture: wider rather than deeper for VGC
- **Who / when:**
  - sauce, reporting what most people found (11-26 23:37);
  - HSahovic (around 11-26);
  - open-cover (11-28 19:28);
  - awsome-battler, sauce, Scotteh and wildfire on sizes (11-26 to 12-03);
  - a summary of Loxias that open-cover quoted (12-05 22:21);
  - Jonen (around 11-28).
- **Idea:**
  - Reports say more depth did not help in VGC, nor did looped transformers; width helped more.
  - Useful size points:
    - open-cover: students under about 10M parameters are clearly weaker.
    - awsome-battler: 40M → 70M improved.
    - sauce: RBY 600k → 2M helped, and his 2M model tops RBY on OM.
    - wildfire: 8×256 transformer, about 8M parameters, one token per mon plus damage and KO% tokens.
  - The Loxias summary attributes its edge over rby4 to about 15–20× more self-play games and a decision block about 3× larger (9.8M vs 3.29M parameters).
  - Jonen suggests symbolic move features so new moves are easier to add.
- **Evidence:** anecdotal reports, no controlled study.
- **Fit for ppokemon-rl:** directly relevant to the Looped Entity Transformer. Run an ablation of loop count against width at equal FLOPs before investing further in looping. Damage and KO% input features are a cheap add. Impact M, effort M.
- **Links:** https://gist.github.com/wildfire111/b5f3f0a95c78043efe54c2457e2c1831

### 24. Training volume and throughput benchmarks
- **Who / when:** pelle (12-01 17:22); wildfire (around 11-26 and 12-02); batista; LordNimnim; MissingNoZero (11-27, 11-30); cryolite (12-05 22:56); Ostro (12-04 19:03); HSahovic.
- **Idea:** strong VGC bots train on tens to hundreds of millions of games, and early in a regulation, gaps in training volume show up directly as skill gaps.
- **Evidence:**
  - Mocca: 200M games (170M PPO + 30M with search), about $25 on Vast at $0.5/h.
  - wildfire: 170M games, but only +0.5% over the snapshot from 10M games earlier.
  - batista: 2.5k games/s on a 5090.
  - LordNimnim: over 3k games/s with 11M parameters on multiple GPUs; a 15M-game fine-tune for M-D.
  - wildfire: dropping computed input tokens gave 510 games/s on a 4070 (2.5×).
  - MissingNoZero: 362–373 games/s for gen9 OU on a 5090 after a 2.16× speedup.
  - cryolite: severe plateaus after about 30M games.
  - HSahovic has not yet found the point in VGC where more training stops helping.
- **Fit for ppokemon-rl:** methodology. Budget at least 100M games per regulation, and profile featurization cost, since computed tokens can dominate. Impact M, effort L.
- **Links:** https://pkmn.ai/wiki/projects/Loxias

### 25. Search compute: batch network calls across rollouts, and don't expect gains from long think times
- **Who / when:** open-cover (around 11-27); awsome-battler (11-27 19:22); MissingNoZero; pelle; sauce (12-03 17:48).
- **Idea:** GPU search amounts to about 10k small forward passes, so batch them across rollouts and worlds.
- **Evidence:**
  - awsome-battler: pUCT with 2048 rollouts and 32 worlds takes 68 s/move on a Mac. Policy alone scores 66–69% against Foul Play at 100 ms; with search, 70–72%.
  - MissingNoZero: 512 simulations and 4 sampled opponent sets in 0.25 s/move.
  - pelle: going from 3 s to 30 s per turn added only +0.5 WR.
  - sauce was surprised how fast a 2M model searches on Mac hardware.
- **Fit for ppokemon-rl:** extends the search implementation. Batch all K×K×worlds leaf evaluations into one forward pass. Impact M, effort M.
- **Links:** none

### 26. Deterministic or argmax play versus sampling at inference
- **Who / when:** sauce, batista, heyo392 and pre (12-06 03:39–03:52).
- **Idea:**
  - sauce's bot plays fully deterministically: no sampling, though not simply the top Nash action either.
  - batista: with no history (OM wipes memory between matches), playing lower-EV mixed actions only costs you.
  - heyo392: argmax is hard to exploit in large imperfect-information games.
  - The flip side: on persistent ladders and in Bo3, determinism can be learned and exploited (see idea 11).
- **Evidence:** sauce holds #1 on RBY at OM while playing deterministically.
- **Fit for ppokemon-rl:** make the inference temperature and mixed-versus-argmax choice depend on the deployment setting. Impact L-M, effort L.
- **Links:** none

### 27. Subgame resolving (Obscuro-style), and the hunch that sharp policies make search hard
- **Who / when:** heyo392 (12-05 02:22–02:44); Shieldpoke, Mowatia, rejoicing (12-05); cryolite (11-25 01:40).
- **Idea:**
  - heyo392's 1-layer resolving just exploited weaknesses in his own policy. He is now testing Obscuro-style safe subgame resolving, which he finds hard to reconcile with Pokémon.
  - His hunch: training a policy (as opposed to a Stockfish-style value) makes search hard. Shieldpoke suspects overconfident policies.
  - Mowatia suggests injecting noise or forcing exploration.
  - rejoicing suggests searching selectively in endgames.
  - heyo392 says poker keeps a tighter posterior over the opponent's range than Pokémon can.
- **Evidence:**
  - None quantified.
  - It matches cryolite's finding that sharper policies did worse.
- **Fit for ppokemon-rl:** research direction. The existing `--ent-coef` sharpness control could test whether a less sharp prior makes our search gain larger. Impact L-M, effort H.
- **Links:** none

### 28. Use LLM agents for loss review and mechanic torture tests
- **Who / when:** batista (12-04 19:07; 12-03 Dondozo torture suite); open-cover (11-30); pre.
- **Idea:**
  - Have an agent go through the bot's losses to find why it lost. batista calls this the quickest source of easy-to-fix glitches.
  - Have it write targeted tests for edge-case mechanics. batista's Dondozo torture suite found a Perish Song + Eject Button bug.
  - Review with a second model catches bugs the first one missed.
- **Evidence:**
  - Anecdotal but frequent: batista found many bugs this way, including one that only fired against Mocca.
  - MissingNoZero found a config flag that had silently disabled his Rust damage calc.
- **Fit for ppokemon-rl:** process. Add an automated loss-review pass over sampled benchmark losses. Engine bugs it finds go to the engine supervisor, since we don't edit the engine. Impact M, effort L.
- **Links:** none

## Negative results and pitfalls
- **Bayes-Nash without full exploration:** open-cover's Bayes-Nash went 60-88 because not every joint action was explored (11-25).
- **Search on the VGC ladder:** HSahovic says no search spec has beaten pure policy on the VGC ladder, and his OM bot runs policy only (11-26 to 12-05).
- **Deeper search:** batista says deeper VGC search adds noise from guessing future turns. pelle got +0.5 WR going from 3 s to 30 s per turn; MissingNoZero saw no gain from a deeper gen9 search; tinywater agrees (11-26 to 12-01).
- **HSahovic's bugs:** Sleep and Freeze Clause counted fainted Pokémon, and no information passed between Bo3 games (11-28).
- **OTS fine-tune:** HSahovic's OTS fine-tune gave no gain after 40M games (around 11-30).
- **Training order:** LordNimnim found PPO followed by ExIt did not work. His ExIt targets used true sets, a leak. Policy-likelihood team inference did not help him in CTS VGC (11-25 to 12-01).
- **Frozen opponents:** Ostro says frozen "reply model" opponents are harmful long term (around 12-01).
- **Mutation and worlds:** Ostro's bot had a 29% win rate when piloting others' teams because it never trained with mutation, and worlds:1 / sheetGuesses:1 got punished (12-01).
- **World sampling:** wildfire's preview sampling deduplicated sets instead of weighting them by frequency (around 12-02).
- **Silent config:** MissingNoZero had a config flag silently disable his Rust damage calc, making runs 2× slower and 2× more expensive (11-30).
- **Unused aux head:** batista trained an aux head that predicted the opponent's brought mons but never used it at inference (11-26).
- **Stale profile data:** batista's opponent-profile bug mixed in about 10k games from the previous regulation (12-03).
- **LR taper:** it did not help batista; fake plateaus make the timing guesswork (11-27).
- **Self-eval:** having the same policy play both sides inflates search gains (Scotteh).
- **Replay contamination:** 36% of scraped Showdown ladder replays were bot games (Braindean, 12-05).
- **Small students:** distilled students under about 10M parameters are clearly worse; the teacher beat its student 59-5 (open-cover, 11-28).
- **Opponent-head ablation:** replacing the opponent-policy head with a flipped self-policy did not help, so the opponent head was good (router, 12-05).
- **Naive resolving:** 1-layer subgame resolving exploited policy weaknesses (heyo392, 12-05).
- **Long history:** going from 16 to 1024 turns of history helped stall play only, not offense, and probably won't matter for VGC (Shieldpoke).
- **Advantage filtering:** filtering at 0.5 may be a placebo (cryolite, 11-25).
- **Foul Play baselines:** Foul Play is often benchmarked with too little time (100 ms default), and metamon is easy to beat (pre).
- **Seat bias:** P1 won 53.7% over about 1,600 OM battles, probably noise, so swap seats (pre and pmariglia, 12-04).
- **Rating prior:** tightening the Elo prior to 200 is worth only about one match of information (pre, 12-04).
- **Frozen bundles:** an OM bundle can't be patched for two weeks, so one mechanic bug (Parting Shot) cost batista the season (12-05).
- **BSS sourcing:** BSS team sourcing proved impractical because there are no open sheets and the sources are screenshots (Les Extraterrestres, 12-05).

## Debates and disagreements
- **Does search help?**
  - For: Montana (+60-40 in doubles), Shieldpoke (about +400 Elo; "insanely busted"), open-cover (2:1 in RBY/ADV; says nobody has trained enough for search to stop helping), sauce (2-deep helps).
  - Against: HSahovic (the better the net, the less search adds; value noise eventually exceeds policy error), sauce (search makes no difference in singles even though he uses it), batista (VGC ladder).
  - Dates: 11-25 to 12-05.
- **Depth:** batista, pelle, tinywater and MissingNoZero find deeper is useless or harmful; sauce and Shieldpoke (selective deep) find it helps.
- **Theory or exploitation in team choice:** heyo392 wants CFR or Nash team frequencies and theoretically sound methods. batista thinks short-term exploitation of the ladder will converge, and that true CFR gives up free Elo on the current ladder (12-06).
- **Is there a context-free team strength?** batista says no, teams only exist in context. sauce says some teams are strictly dominated. Ostro says a good team is at worst about 40-60 in any matchup (12-06).
- **How much do EVs and teambuilding matter?** Scotteh and batista say little relative to other levers; LordNimnim says more on the ladder (12-06).
- **Random versus BYOT ladders:** sauce says random-team ladders measure general playing strength. LordNimnim and tinywater argue for optimizing for human-team ladders (12-04).
- **Net size:** open-cover says at least about 10M parameters. MissingNoZero's 0.8M net and sauce's 2M net both reached #1. Loxias's edge is credited to more games and a bigger block (11-28 to 12-05).
- **Games needed:** Raphael suggests 1–3M games may be enough; MissingNoZero says that is far too few for pure self-play (12-05).
- **Shorter time limits on OM:** batista wants them for more games; pre opposes because it biases against search (12-04).
- **Fixed-team bot tournaments:** LordNimnim proposes them to test team building; batista says they would be too noisy to say anything about team building (12-06).
- **Rating order:** LCB versus MAP Elo for leaderboard order, with Loxias ranked #1 despite only 43.2% LOS. pre and sauce discussed it, and pre switched to MAP Elo (12-04).
- **Sharing:** open-cover would trade his search for others' weights but won't open source it outright; pre and HSahovic push for open sourcing (12-05).
- **Exploitative versus equilibrium play:** wildfire and batista suggest some ladder strength comes from exploitation. nessiedev says non-transitive head-to-head results are almost unavoidable because the game is a tree of non-transitive matrix games (11-26 11:35).

## Resources mentioned
- **batista's gists:**
  - How mewstruck works: https://gist.github.com/pkmnbotguy/be89b58992d87ac54de53daae66beb2b (12-05)
  - Training recipe: https://gist.github.com/pkmnbotguy/cfcb0176dc2bed3daed33a1cc2d12e20 (12-05; HSahovic recommended it as a starting point, 12-07)
  - Team-building method: gist a8d2e086 (full URL not captured; 12-06)
  - Earlier write-up: https://gist.github.com/pkmnbotguy/7f5ea0f97a6cffdb1e329e1cb10c91c8 (11-30)
- **batista's repo and wiki:** https://github.com/pkmnbotguy/mewstruck-vgc and https://pkmn.ai/wiki/projects/mewstruck (11-27)
- **Top ~500 Reg M-D teams:** https://gist.github.com/pkmnbotguy/ea13cfea7a02201a6544113be7a8c9ed (batista, 12-03)
- **Loxias wiki (HSahovic's OU tips):** https://pkmn.ai/wiki/projects/Loxias (12-01)
- **MissingNoZero's 13-hour Gen 1 write-up:** https://github.com/nickgreenquist/missingno-zero/blob/main/GEN1_IN_13_HOURS.md (11-30)
- **wildfire's ninjask changes:** https://gist.github.com/wildfire111/b5f3f0a95c78043efe54c2457e2c1831 (12-02)
- **openVGCengine:** https://github.com/HibikiDev/openVGCengine (wildfire, 11-30)
- **lrsnash bimatrix solver performance notes:** https://github.com/pokemon-labs/lrsnash/blob/rewrite/PERFORMANCE.md (open-cover, 11-25)
- **Team corpora:** https://github.com/pkmn/teams (Scotteh 11-25; pre added auto-update 12-06). Spreek has about 4k ADV teams (open-cover, 12-06).
- **Engines:**
  - https://github.com/pkmn/engine (cryolite/pre, 11-25)
  - pikapro: https://github.com/spedr/pikapro-engine (MissingNoZero, 11-26)
  - Engine overview: https://pkmn.ai/concepts/engines (pre, 11-27)
  - Scotteh's rustboro reproduces the Showdown RNG (11-27)
- **poke-env smogon-stats teambuilder:** https://poke-env.readthedocs.io/en/stable/modules/teambuilder.html#module-poke_env.teambuilder.smogon_stats_teambuilder (HSahovic, 11-26 and 12-05)
- **jaxcalibur write-up (model basics):** https://jaxcalibur.github.io/ (MissingNoZero 11-27; router 12-05)
- **gameautoresearch:** https://gameautoresearch.github.io/ (freezai, 11-30)
- **Ataraxos paper (MMD) and the Obscuro paper (safe subgame resolving):** Shieldpoke 11-30; heyo392 12-05
- **xtimecrystalbot Smogon thread (full-history input, gen9 randbats):** https://www.smogon.com/forums/threads/xtimecrystalbot%E2%80%942579-elo-peak-gen-9-random-battles.3791538/ (sauce, 11-25)
- **Zero-gradient chess:** https://bitianyuan.com/writing/zero-gradient-chess/ (11-29)
- **No-search self-play matchup tool:** https://trickroom.dev/ (Montana/Braindean, 11-25)
- **VGC team site:** https://vgc.guru/ (LordNimnim, 11-25)
- **Foul Play arena settings:** https://gist.github.com/scheibo/aa5fcab12bfb245cbe637c4c82dd7e3e (pre, 11-28)
- **OM rating model:** https://pkmn.ai/rules and the rating-fix write-up https://gist.github.com/scheibo/f271675f7ab4cbef4d4d97cb9e79453b (pre, 12-04)
- **Release policy:** https://pkmn.ai/release (Scotteh/pre, 11-28 and 12-01)
- **Battle-log sources:**
  - Showdown batch replay endpoint: https://replay.pokemonshowdown.com/api/replays/batch (HSahovic, 12-03)
  - pkmn.bot/api/archives with daily vgc.bot and pkmn.bot logs (pelle, 12-03)
  - Channel logs: https://pkmn.ai/chat/logs/ (batista/dogs, 12-07)
- **Rental-code-to-paste converter:** https://silph-scope.com/rentals (router, 12-05)
- **OM hardware:** macOS 27.2.1 on an Apple M6, Metal 4.1, FP8/FP4/Int4 tensor types available (pre, 12-03)
- **Off-topic for VGC:** Kaggle Pokémon TCG AI Battle ($240k) and the cabt simulator: https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/overview and https://matsuoinstitute.github.io/cabt/ (freezai/Scotteh, 12-05)
