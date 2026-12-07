# Chunk 16: 2026-11-11 to 2026-11-24

The channel spent these two weeks on a few questions. Does expert iteration with very light search (about 1 turn, top-k own × top-k opponent) now beat plain PPO for VGC? Why does search so often hurt (MCTS vs payoff-matrix Nash, the optimizer's curse, overconfident opponent models)? How do you evaluate changes without drowning in variance? Team questions came up too: team pools, specialist fine-tunes, and using the bot to discover teams. Around this ran the launch of pkmn.ai's Olympus Mons (OM) arena (blind-pair team pools, CTS VGC ladder, bundle packaging), the Dec 2 Champions balance patch, the LAIC finals, and complaints about bots laddering 24/7 on Showdown.

**MildThings does not appear in this chunk.** nessiedev appears often: his substantive points are in ideas 2, 4, 14 and 24, and under Pitfalls and Debates. His long AI-ethics and Riemann-hypothesis talk (11-19 to 11-20) is off-topic and skipped.

## Ideas

### 1. Light-search expert iteration (top-k own × top-k opponent, 1 turn, always include switches)
- **Who / when:**
  - batista: 11-18, 11-19, 11-20, 11-21, 11-22
  - Dogs: 11-17
  - Ostro: 11-19
  - LordNimnim: 11-21, 11-23
  - pelle: 11-19
  - counterpoints from Montana and HSahovic (11-22) and open-cover (11-22, 11-23)
- **Idea:** batista calls the VGC "meta" now ExIt with limited search, in training and in play. His setup:
  - Labels come from a 1-turn search over his top 5 moves × 3 opponent replies, taken from an opponent-prediction head, plus the opponent's switches, which are always included.
  - The search must beat the bare net before you start ExIt.
  - Dial search strength against time; search wasn't the training bottleneck.

  Other setups:
  - Ostro: 8 own candidates × 4 opponent replies each, 2 seeds, hidden info guessed.
  - LordNimnim: 32 joint actions × 2 worlds (which back 2 / front 2) on 8 A4000s ≈ 93 games/s.
  - Dogs' Chimera 4 is now pure ExIt and about 3.6x more compute-efficient than his earlier PPO-plus-some-search recipe; he says "PPO sucks".
- **Evidence:**
  - batista: better than pure self-play in OTS, the same in CTS (search is weaker when it must guess hidden info). A new account jumped sharply; 52% vs Mocca in OTS random; 41% vs Chimera across all formats.
  - LordNimnim: ExIt from scratch stagnated at ~44% vs his old model (52% with search), gaining ~0.5% per 5 h at 100 games/s.
  - Montana and HSahovic: search ExIt never beat equal-time plain PPO for doubles. HSahovic also found a bug where ExIt looked at the wrong leaves.
  - open-cover: RBY ExIt with a 200k net reached only ~10% vs his PPO bot; he paused it.
- **Fit for ppokemon-rl:** already has ExIt distillation. Extends it by pruning to top-k own × top-k opponent from the opponent-action aux head, with forced switch inclusion, so labels are cheap enough for every position. Impact H, effort L–M. This is the recipe most top VGC bots converged on, and the pruning lets label generation run at self-play speed.
- **Links:** batista's ExIt writeup claude.ai/artifact/XRVbKfyFZqo2fqU8AFs39N

### 2. Prune ally/side-targeting in doubles search with an exception list (nessiedev)
- **Who / when:** nessiedev 11-24; Montana and open-cover 11-24
- **Idea:** Side-targeting is trivial for search but hard for a policy. Nessie prunes ally-targeted moves from search except in a long list of cases:
  - pivot moves, when a living mon is in the back;
  - stat-lowering moves into a Contrary partner, including one switched or pivoted in the same turn;
  - moves into abilities that benefit from being hit (Stamina; Flash Fire with a Fire move);
  - moves that can paralyze an ally under Trick Room;
  - para/poison/burn moves on an ally when the opponent has a sleep move.

  The list has false positives and negatives. It avoids very wasteful search and, by his estimate, catches over 95% of the cases where self-targeting is reasonable.
- **Evidence:** nessiedev's production practice; no numbers given. Montana: side Parting Shot in Perish lines is a multi-turn pattern policies rate low for a long time.
- **Fit for ppokemon-rl:** extends the 1-turn Nash matrix search's action enumeration and double-oracle. Impact M–H, effort L. Joint-action matrices shrink sharply, freeing budget for worlds and depth-2 endgames, while keeping the rare useful ally targets.
- **Links:** none

### 3. Low-variance, external-opponent evaluation protocol
- **Who / when:**
  - MNZ: 11-12, 11-18, 11-19
  - sirpopiel: 11-19
  - batista: 11-18
  - pre: 11-23
  - Dr. Daniel: 11-18
  - open-cover: 11-11
- **Idea:** MNZ fixed his search by first optimizing the eval:
  - fixed seeds;
  - mirrored games with teams swapped;
  - over 1,000 games for significance;
  - a full-strength Foul Play in the offline eval;
  - a change must beat both the previous version and FP.

  Policy+search vs your own policy is misleading; use external opponents. sirpopiel runs sequential paired-match tests, checking the stopping rule every 50 matches, with different thresholds for experimental and proven changes. batista ships at ≥75% probability of being better. open-cover seeds search with common random numbers so Q-matrix cells for unchanged moves stay identical in team-mutation A/B tests.
- **Evidence:**
  - MNZ's eval went 10x faster and cheaper (<1 h, ~$1.5 vs 8 h).
  - It exposed that his policy beat FP 67% but only 52% with search, which pointed to bugs (Gen4 stats used for 19% of Pokémon; MCTS was a dead end).
  - pre stopped an FP-vs-CFR test early when it was 10–24. It then went 24–11 to a dead heat, so respect SPRT bounds.
  - Dr. Daniel: non-search nets cap around 66–69% vs default FP.
- **Fit for ppokemon-rl:** extends the benchmark suite (already has FP, poke-env and heuristic bots). Add mirrored seeds, paired sequential tests and the dual gate (previous version AND FP). Impact H, effort L–M. Most "search hurts" reports in this chunk were bugs that only a low-variance external eval caught.
- **Links:** none

### 4. Don't maximize against a single benchmark: best responses go pure (nessiedev)
- **Who / when:** nessiedev 11-18; MNZ, Dr. Daniel and heyo392 11-18 to 11-19
- **Idea:** Internal comparisons, one version of your bot against another, are not inherently misleading. External ones help mainly because they make different mistakes. The real danger is that maximizing against any single benchmark is highly exploitable, and not just as overfitting. Equilibria are mixed, but against a fixed opponent with any flawed frequencies the best response is pure on every decision, assuming the opponent can't adapt between games. If both compared agents share a blind spot, the comparison hides it (correlated strengths and weaknesses).
- **Evidence:** reasoning only. MNZ's policy+search looked better vs humans before newer top bots exposed it.
- **Fit for ppokemon-rl:** extends league eval and Bradley-Terry Elo. Gate on a diverse panel (league checkpoints, exploiters, FP, heuristics) and watch for falling policy entropy or mixing on a benchmark-driven change. Impact M, effort L. It guards PiKL/RM+ mixed play against being tuned into a pure exploit of one opponent.
- **Links:** none

### 5. Search overconfidence and the optimizer's curse: shrink trust in the opponent model and calibrate leaves
- **Who / when:**
  - batista: 11-16, 11-20
  - Spreek: 11-20
  - MNZ: 11-16
  - HSahovic: 11-16, 11-20
  - heyo392: 11-14
  - pmariglia: 11-19
- **Idea:** Value-net errors are systematic, so search acting as an optimizer drives into them. Remedies discussed:
  - Spreek (#1 on his ladder): penalty terms that make search less confident in modelling opponent choices "helped a lot".
  - HSahovic: if search hits terminal leaves, check opponent-prediction calibration; otherwise check value calibration, separately for early and mid game.
  - heyo392: Nash matrices are sensitive to critic bias, especially when the policy prior is dropped.
  - batista: his search assumed the worst case instead of using his prediction head; fixing that helped.
- **Evidence:** MNZ: search was fine early but hurt mid/late game, with degraded win chance vs top bots. Spreek reports a large gain from the penalty, with no number. pmariglia: if search is objectively worse than the policy, something is wrong.
- **Fit for ppokemon-rl:** extends PiKL, value calibration and the opponent-action head. Add a tunable temperature or shrinkage on the opponent model inside the matrix game, and phase-split calibration plots. Impact H, effort L–M. PiKL anchors your own side; this anchors the opponent side and the leaves.
- **Links:** none

### 6. Weight determinized worlds by opponent-policy likelihood; use few worlds
- **Who / when:** open-cover 11-16; MNZ 11-16; sirpopiel 11-12; open-cover 11-23 to 11-24 (Bayes-Nash vs FP)
- **Idea:** World priors should include the opponent's policy: weight each sampled team completion by the likelihood of the actions the opponent actually took. To avoid re-running the policy over every past turn, train a net to predict the average log-policy over the battle history given a completion. open-cover thinks 4–8 worlds is ideal; 32 spreads the budget too thin. MNZ dropped from 32 to 16 worlds, sampled from generator set frequencies conditioned on reveals, without policy weighting.
- **Evidence:**
  - open-cover's Bayes-Nash selection led FP's stock 24–20 with 1×4 worlds (not significant). He notes this setup can't bluff because it assumes the opponent knows its sets, and planned a 3×3 test.
  - sirpopiel's max-likelihood calibration of the opponent's reply (temperature, net-vs-search trust, FP-style prediction) helped vs one top bot.
- **Fit for ppokemon-rl:** extends the Bayesian spread/item belief tracker, the CTS belief heads and determinized worlds. Add an action-likelihood factor to world weights, and possibly the amortized log-policy net. Impact H for CTS, effort M. CTS hides moves and items, and the opponent's choices so far are strong evidence.
- **Links:** github.com/open-cover/bayes-nash

### 7. Privileged critic, full-history input and damage-calc features
- **Who / when:**
  - xTimeCrystal: 11-14, 11-20
  - MNZ: 11-20
  - cryolite and Azathoth: 11-20
  - heyo392: 11-19, 11-20
  - freezai: 11-19
  - cryolite: 11-19
- **Idea:** From xTimeCrystal's writeup (#1 gen9 randbats):
  - the critic sees both teams;
  - a matchup aux input is important;
  - damage-calc results are inputs;
  - the input is the full game history, not the current state, because of the long tail of mechanics and inference about the opponent.

  Damage-calc features (cryolite, Azathoth): my moves vs their active and bench, and theirs vs mine, with both min and max rolls. Watch for a bug where later hits of multi-hit moves are dropped. MNZ calls the damage calc essential and says to optimize it to a small share of training time. cryolite: 32–64 history turns is too slow and ~8 may suffice; history carries implicit info (e.g. never clicked Ice Beam). freezai feeds a separate set-prediction net's distribution as input to the main net.
- **Evidence:** xTimeCrystal reached #1 with a 4M sequence transformer; the other points are practitioner reports.
- **Fit for ppokemon-rl:** extends the observation encoder and value head. A privileged value head is new if the critic is currently symmetric-info, and so are damage features if not already present; the belief-head output could feed the policy like freezai's. Impact H, effort M. These are cheap, high-signal inputs for doubles spread damage and KO math.
- **Links:** xTimeCrystal Smogon writeup (no URL given)

### 8. Team-specialist fine-tunes and specialist–generalist cycling
- **Who / when:**
  - batista: 11-12, 11-15
  - LordNimnim: 11-13, 11-15, 11-16
  - Shieldpoke: 11-15
  - Dogs: 11-20
  - Ostro: 11-21
  - sauce: 11-13
- **Idea:** Fine-tune the general net on a single team. batista: general net plus his team scored 63% vs a field of teams, 80% after 8M fine-tune games. Diminishing returns set in after ~10M of the team's 130M total games, and he keeps the general net separate.

  Cycling (LordNimnim): train many specialists on top of the generalist, about 5M games each for 80% of the gain (batista: 10M for 90%). Then distill them back into the generalist and repeat. Shieldpoke does the same with archetype specialists in singles.
- **Evidence:**
  - batista: 63% → 80%.
  - Dogs: Chimera fine-tunes on ~20 teams gave only +2%.
  - LordNimnim: specialists as RL opponents for the generalist didn't work.
  - Ostro gave up on trusting fine-tunes' move selection.
  - In OM's blind-pair pool a team-specific net applies to only ~1/N matches.
- **Fit for ppokemon-rl:** new. Specialist fine-tunes for the user's own OTS/BYOT tournament teams; distillation back can reuse the ExIt pipeline. Impact M–H for fixed-team play, effort M. This is the single biggest per-team gain reported.
- **Links:** none

### 9. Adaptive search budget per turn
- **Who / when:**
  - ilikenoms: 11-11
  - MNZ, about harborlark27: 11-11, 11-13
  - Shieldpoke: 11-14
  - xTimeCrystal: 11-14
  - Dogs: 11-21
- **Idea:** ilikenoms: stop searching when the predicted variance another step would resolve, or KL(current, one-more-step), drops below a cutoff tuned to the time budget. Shieldpoke: more worlds and shallower early, fewer worlds and deeper as info is revealed; search for as long as the opponent takes. xTimeCrystal: search adds most value mid-game.
- **Evidence:** harborlark27 reached 97–98% GXE spending over 90 s on hard mid-game turns with a low median. Dogs calibrates to ~10 s/turn on average.
- **Fit for ppokemon-rl:** extends the 1-turn search and selective depth-2. Use a KL-between-iterations stopping rule and a phase-dependent world/depth schedule. Impact M, effort L–M. It spends compute where the policy and the search disagree.
- **Links:** none

### 10. Training diagnostics checklist: dead inputs, trunk balance, GAE, data bugs
- **Who / when:**
  - MNZ: 11-11, 11-12, 11-14, 11-20
  - open-cover: 11-12
  - Meshy: 11-12
  - batista: 11-13
  - Azathoth: 11-12
- **Idea:** MNZ's list:
  - force positions to test that inputs matter (no dead weights; he found broken gen2 sleep/rest inputs because the bot never used Sleep Talk after Rest);
  - check that type and immunity inputs activate;
  - check gradient balance so the value loss doesn't take over the shared trunk;
  - tune GAE, not just LR;
  - anneal LR near the end;
  - a PFSP league with old, diverse checkpoints (recent ones are all alike).

  Use odd behaviour as a probe for bad inputs.
- **Evidence:** "a lot of juice" from dead-input fixes (MNZ); advantage filtering didn't help in a proper A/B.

  Bugs found:
  - open-cover: bench PP missing from input; the bot switched in a mon with only bad moves left.
  - Meshy: search tracked asleep yes/no but not sleep turns, and lost to Hypnosis.
  - batista: wrong nature applied to guessed spreads in OTS random.
- **Fit for ppokemon-rl:** extends training diagnostics. Add per-input ablation probes, a trunk gradient-norm split, and checks that bench PP and sleep/confusion counters reach both the net and the search worlds. Impact M, effort L. Cheap, and it found real bugs for several top bots.
- **Links:** none

### 11. Team-distribution mix and team counts for training
- **Who / when:**
  - Shieldpoke: 11-14, 11-19
  - Dogs: 11-23
  - batista: 11-21
  - awsome-battler (Dr. Daniel): 11-22, 11-23
  - sauce and Scotteh: 11-21
  - alche: 11-13
- **Idea:** Mixes in use:
  - Shieldpoke: one model for all singles formats, trained on 60% realistic teams, 30% perturbed (one mon or sets changed) and 10% near-random, with a tier code; fine-tune on the actual pool right before deploying. About 20% random sets also inoculate against gimmicks.
  - Dogs: a few thousand base teams plus heavy team and species mutation.
  - batista: OTS random teams keep ~3 mons of a real human team and swap in plausible substitutes for the rest.

  sauce plans no human teams in training for M-D. Scotteh suggests running M-C tabula rasa to see whether training converges on the human meta.
- **Evidence:** Shieldpoke reached #1 in every gen9 singles tier except RU/LC with 250M games. awsome-battler's run used only 200K teams for 2B games by mistake, a bug in his view.
- **Fit for ppokemon-rl:** extends the RC team pool and Nessie-style mutations. Set explicit mixture ratios and keep a near-random slice. Impact M, effort L. It improves robustness to the odd teams OM's pool and ladder will contain.
- **Links:** none

### 12. Use the bot to discover and select teams; track win rate per team
- **Who / when:**
  - Dogs: 11-13, 11-20, 11-21
  - pelle: 11-22
  - batista: 11-21, 11-24
  - open-cover: 11-22
  - Ostro: 11-22
  - nessiedev: 11-21, 11-23
  - heyo392: 11-21
- **Idea:**
  - Dogs: if your bot is good, use it to discover teams instead of building them. He picked best-response teams against top bots and plays a Nash team pool. In OTS, team-pool searches give Nash support of ≤5 teams.
  - pelle picks Mocca's teams by playing many teams and keeping the top ones.
  - open-cover tracks win rate per team in the pool: one team at 12% accounted for a quarter of his losses, another was near 100%.
  - nessiedev asked who would reconstruct the LAIC finals teams and map out the finals with bots. He also flagged that the ikuiku19 bot's developer seems to be doing teambuilding (unusual triple-Mega team).
- **Evidence:**
  - batista's team search put 10 of the top 10 teams on rain.
  - Ostro: matchup labbing predicts winners only slightly above chance; useful in bulk and for spotting weak teams.
  - Dogs' matchup model gave the eventual LAIC finalist a 1.9% matchup.
  - heyo392: a teambuilder isn't needed for #1 on ladder but is for top-human level.
- **Fit for ppokemon-rl:** new team-selection loop on top of the league. Run per-team win-rate telemetry, prune weak teams, and solve a small Nash over candidate teams vs league checkpoints. Impact M, effort M. It builds on the existing RC pool and mutations.
- **Links:** none

### 13. Distill large to small for fast search evals
- **Who / when:**
  - sauce: 11-11, 11-15, 11-21
  - cryolite: 11-17, 11-20, 11-24
  - open-cover: 11-21
  - Arkemenes: 11-13
  - Dr. Daniel: 11-21
- **Idea:** Trade net size for search speed.
  - sauce's lean net: 1.86M vs 8.12M parameters, 8,700 vs 1,220 rows/s, CPU value pass 0.17 vs 1.01 ms/row; distilling from the large net was ~0.08 loss better at equal steps. Now the engine, not the net, bottlenecks his search.
  - cryolite: over 5M is overkill for any format; train big (~15M) and distill to 1–3M at near-zero loss. A small net can fail to learn directly yet succeed via distillation. Distilling to 200k cost ~50 Elo; argmax play beats temperature-1 play by a lot.
  - open-cover: larger is better while training regimes are immature.
- **Evidence:** numbers above. Arkemenes: a 0.9M net trains ~14x faster than 8M. cryolite: evals of ~20 µs at 200k params made PUCT worth +150 Elo.
- **Fit for ppokemon-rl:** extends ExIt distillation. Distill the LET or MLP into a small, fast eval net for search leaves, keeping the larger net as the policy prior. Impact M, effort M. It multiplies the worlds × candidates the matrix search can afford.
- **Links:** none

### 14. Register tokens and learned switch tokens for the transformer
- **Who / when:** nessiedev 11-19; heyo392 11-19
- **Idea:** nessiedev suggests register tokens: blank tokens with no assigned meaning (typed, if using typed attention), as in vision models, so the net can keep global state without overloading an entity token. He expects a small gain, synergistic with choosing depth over width, and found no literature on that interaction. heyo392's critic predicts Q(s,a1,a2), and a learned switch token helped compared with reusing the Pokémon token, which was overloaded.
- **Evidence:** heyo392: switch tokens helped; registers on his event stream unclear. nessiedev: speculative.
- **Fit for ppokemon-rl:** extends the Looped Entity Transformer and pairwise head. Add 2–4 register tokens and dedicated action tokens for switches. Impact L–M, effort L. A cheap architecture A/B, and the looped design is the depth-over-width case nessiedev mentions.
- **Links:** none

### 15. Ataraxos-style regularization: magnet choice and the policy–search gap
- **Who / when:**
  - open-cover: 11-16, 11-17, 11-24
  - MNZ: 11-18
  - heyo392: 11-17
  - cryolite: 11-17, 11-24
- **Idea:**
  - open-cover adapted Ataraxos search to payoff matrices for simultaneous moves; vanilla Ataraxos is bad there. He found a uniform magnet much weaker than a network-prior magnet: in imperfect-information games the trained policy carries more meaning than subtle value differences.
  - A 120 Elo (~2:1) gap between raw policy and policy+search suggests regularization isn't tuned.
  - To get rare plans explored, spike the magnet on chosen "meme" moves such as Perish Song, returning to uniform while Perish is active.
- **Evidence:**
  - open-cover's Magpie topped gen1 on Showdown.
  - MNZ went back to Ataraxos-style search with matrix adaptation after MCTS failed.
  - heyo392: works better than expected and is easy to tune.
  - open-cover now doubts it is ideal for tactical, short-horizon mons.
- **Fit for ppokemon-rl:** already has PiKL; this extends it. Use a network-prior anchor rather than uniform, and track the policy vs policy+search Elo gap as a tuning signal for KL strength. Impact M, effort L–M. The gap measures how much search knowledge ExIt and regularization are leaving on the table.
- **Links:** none

### 16. Opponent-specific modelling: what worked and what didn't
- **Who / when:**
  - sirpopiel: 11-12, 11-13
  - Pizza: 11-12
  - batista: 11-11, 11-12
  - LordNimnim: 11-11
  - xTimeCrystal: 11-14
  - awsome-battler: 11-23
  - Ostro: 11-14
- **Idea:** Approaches discussed:
  - sirpopiel fits a calibrator of the opponent's reply by maximum likelihood on previous games vs that opponent. It adjusts temperature, how much to trust net vs search, and whether to predict FP-style.
  - xTimeCrystal models the opponent as also searching, using only public info, and picks the move with the best EV over opponent × world.
  - Ostro's "anti-exploit tech" protects from exploitation and indirectly exploits, but needs to know who you're playing.
  - awsome-battler asked how to use a separate foe model, since search assumes the foe acts like your own bot.
- **Evidence:**
  - Pizza's per-opponent memory raised item prediction from 81% to 99% and moves from 85% to 99%, with no win-rate change over ~100 battles.
  - batista's per-opponent "brain jar" nets didn't help at all.
  - LordNimnim's distillation of opponents peaked at 50% accuracy.
  - OM's blind pairs hide opponent identity.
- **Fit for ppokemon-rl:** extends the opponent-action aux head. A low-cost version: a per-match temperature on the opponent model, fit online by likelihood. Avoid per-opponent nets. Impact L–M, effort L–M. Reported gains are small, and OM blinds identity.
- **Links:** none

### 17. Preview, lead and start-state augmentation
- **Who / when:** sauce, Meshy and batista 11-11; LordNimnim 11-11, 11-13; Dogs 11-14
- **Idea:** The preview head is hard to train, learns slowly, and search overrides it. LordNimnim trains with random leads so the bot learns to play out of bad leads. He also makes the bot play every position scraped from the ladder (turn 1, preview, etc.) and learn from playing them out.
- **Evidence:** Dogs: random-OTS preview win estimates go as low as 7–10%. No A/B numbers for the augmentation.
- **Fit for ppokemon-rl:** extends self-play start states. Start a fraction of games from scraped or replayed positions and forced bad leads. Impact M, effort M. It covers states that self-play rarely visits, such as hard-down 3v4 positions (idea 18).
- **Links:** none

### 18. Find leaks by game-state statistics and oversample them
- **Who / when:**
  - batista: 11-13, 11-14
  - pelle: 11-13
  - Montana: 11-13, 11-22
  - Meshy: 11-12, 11-22
- **Idea:** Compare behaviour statistics across top bots: % Fake Out, Protect, switching, double Protect, aggression when behind, win rate after losing the first mon. batista found all bots above him had similar stats; his leak was 3v3/3v4 positions, where he switched too much when behind while others protected more. He plans to weight training toward those positions.

  Other bots' traits:
  - Mocca protects 2x more than other top bots.
  - Ostro's bot rarely double-protects, attacks more when behind, and has the best win rate after losing its first mon.
  - sauce's bot converts the first KO of a game best.

  Bots favour low-accuracy moves (Hypnosis) and exploit horizon effects.
- **Evidence:** analysis only; no follow-up result.
- **Fit for ppokemon-rl:** new diagnostic over league games. Bucket by mons-left differential and compare action frequencies to top opponents, then use prioritized position sampling. Impact M, effort L. It turns ladder losses into targeted training data.
- **Links:** none

### 19. Champions Dec 2 balance patch
- **Who / when:**
  - stalruth and others: 11-17
  - nessiedev: 11-17
  - MNZ, batista, cryolite: 11-17
  - sauce: 11-21
  - Meshy: 11-11
- **Idea:** The quarterly patch changes:
  - Rock Slide to 95 accuracy with 20% flinch;
  - Flash Fire's boost is retained through Mega Evolution;
  - Stalwart ignores Substitute;
  - plus learnset additions.

  nessiedev: not an anti-bot measure, since bots can fine-tune to rebalances within hours. Flash Fire is now more likely than not baton-passable. Others say a fresh training run takes a couple of days. For M-D, Meshy and sauce suggest freezing the M-C net and training on top; sauce will use no human teams.
- **Evidence:** patch notes; nessiedev's reasoning.
- **Fit for ppokemon-rl:** this is an engine-side change; ppokemon-rl must not edit the engine. Once the engine supports the patch, move to it with `upgrade_engine.py` between runs, fine-tune from the current checkpoint, and re-run the team pool. Impact M, effort L. Plan a fine-tune, not a restart.
- **Links:** none

### 20. Compute and throughput reference numbers
- **Who / when:**
  - HSahovic: 11-13
  - LordNimnim: 11-13, 11-21
  - Meshy: 11-13
  - sauce: 11-13, 11-16
  - Dr. Perfidious: 11-13
  - pelle: 11-13
  - MNZ: 11-18, 11-20, 11-24
  - Dogs: 11-13
  - Dr. Daniel: 11-18
- **Idea:** Throughput:
  - VGC PPO without search: 3,800 games/s on one RTX 5090 (HSahovic); ~3k (LordNimnim); 1.6k (Meshy).
  - With search: 20–35k games/hour (sauce).
  - Randbats: MNZ 600–700k games/hour at ~$2/hour on vast.ai; his net-side speed is 27x what it was in October.

  Scale:
  - Mocca: 205M games, ~40 h on a 5090+9950X.
  - Dogs: 10M games is enough to top any ladder if done right.
  - Dr. Perfidious: constant Elo gain per doubling of games from 18M to 100M, no wall yet. Games truncated at 300 turns count as losses in training.
- **Evidence:** as stated.
- **Fit for ppokemon-rl:** reference for budgeting on tower via `server/run.sh`. Impact L–M, effort L. Use it to judge whether the PPO/ExIt loop is engine-, CPU- or GPU-bound against peers.
- **Links:** none

### 21. Endgame and risk handling: low-odds outs, contempt, solvers
- **Who / when:**
  - Montana: 11-13
  - Pizza: 11-13
  - sirpopiel: 11-13, 11-19
  - batista: 11-16, 11-18
  - Shieldpoke: 11-13
  - MNZ: 11-13
- **Idea:**
  - Montana: bots are suboptimal in endgames. They leave opponents low-odds outs that could be eliminated, and pick the worse of two hail-marys (needing a flinch vs a crit, plus double Protect).
  - Exact 2v2 solvers: batista can sometimes fully resolve 2v2 endgames; sirpopiel has a game-theoretic endgame solver.
  - Shieldpoke uses a contempt factor and changes the team pool against much weaker opponents. Even at 70% vs ~1200 players he bleeds Elo.
  - MNZ: win/loss-reward bots do odd things once victory is near-certain.
- **Evidence:** sirpopiel's endgame solver gave about +7–8 Elo, not significant.
- **Fit for ppokemon-rl:** already has selective depth-2 endgames. Extend it to minimize the opponent's out probability among near-equal-value moves, as a tie-break. Impact L–M, effort L. Small but visible quality gain.
- **Links:** none

### 22. Rare multi-turn plans (Perish trap, Trick Room) need help to be learned
- **Who / when:**
  - batista: 11-24
  - open-cover: 11-24
  - Montana: 11-24
  - LordNimnim: 11-20
  - Ostro and Jonen: 11-24
  - Shieldpoke: 11-14
- **Idea:**
  - batista's AI analysis: Perish teams play worst when limited to a few plans, rain easiest with 2.
  - Bots are weak at Trick Room (LordNimnim).
  - Perish lines are sequences of odd turns (Perish, Protect/switch, side Parting Shot) that the policy rates low for a long time.
  - Ideas: spike the regularizer magnet on the plan's key moves (idea 15), a specialist fine-tune, or search deep enough to see the payoff.
- **Evidence:** batista had to force a net to use Perish Song at first, and afterwards it only played OK. Ostro and Jonen: Perish and hard TR are real plans that force 50/50s.
- **Fit for ppokemon-rl:** extends team-specialist and exploration settings. Impact L–M, effort M. Important only if the user's pool includes such archetypes or opponents bring them.
- **Links:** none

### 23. Fast exact Nash solving for small matrices
- **Who / when:** open-cover 11-23; batista and pre 11-23
- **Idea:** open-cover rewrote lrsnash. Constant-sum solving is ~1,450x faster than legacy, 2.4 µs per 9×9 game; general-sum is 3.4x faster. A float method handles 50×50 in ~20 ms. pre suggests dispatching to the right solver by matrix size.
- **Evidence:** his benchmarks, matching legacy results.
- **Fit for ppokemon-rl:** extends the RM+ matrix solver. For small pruned matrices (idea 2), an exact LP or vertex solver may beat iterative RM+ on time and exactness. Impact L–M, effort L. Worth a micro-benchmark against RM+ at the matrix sizes ppokemon-rl actually sees.
- **Links:** github.com/open-cover/bayes-nash

### 24. Keep LLM agents on a tight leash for ML design (nessiedev and others)
- **Who / when:**
  - nessiedev: 11-13, 11-14
  - pelle: 11-13
  - pre: 11-13, 11-16
  - MNZ: 11-14, 11-16
  - batista: 11-15
- **Idea:**
  - nessiedev: Fable ran ~3 days unsupervised on his idea before he saw the chosen architecture couldn't represent ~70% of it. Verify representational capacity before long runs.
  - nessiedev: Claude-family models are much weaker at ML judgement calls than their maths ability suggests (he believes deliberately), so verify their design advice.
  - pelle (arXiv 2505.19184): limit adversarial LLM reviews to ~2 rounds, after which reviewers hallucinate bugs.
  - pelle: LLMs misjudge confidence intervals and coding time.
  - MNZ and pelle: keep CLAUDE.md as a short index to topic files; persistent memories go stale and hurt.
  - pre: overnight "final review & fix" runs are harmful.
- **Evidence:** anecdotes. batista's 200k-token CLAUDE.md is a cautionary example.
- **Fit for ppokemon-rl:** process. The engine is already agent-written and supervised; apply the same supervision to RL design changes. Impact M, effort L. It prevents multi-day wasted runs.
- **Links:** arXiv 2505.19184

### 25. League diversity: checkpoint spacing and exploiters
- **Who / when:**
  - MNZ: 11-20, 11-24
  - LordNimnim: 11-20
  - HSahovic: 11-20
  - KevinToodlepoot: 11-24
- **Idea:** MNZ samples old checkpoints a fixed fraction of the time, spaced far enough back that they aren't near-identical. A simple league beats nothing, but you eventually need exploiters for diversity. He planned to retest exploiters now that games are ~20x cheaper.
- **Evidence:**
  - LordNimnim's exploiters never learned to exploit even after 10–15M games, perhaps because a 16k-team pool is too diverse.
  - HSahovic was not convinced exploiters helped.
  - pure self-play warning (ButteredCat, 11-23): a JP ladder bot trained purely by self-play on 30 RTX 5090s for 10B games fell to the 700s late in the season, when the ladder meta was unusual.
- **Fit for ppokemon-rl:** already has PFSP, exploiters with a victim curriculum and Bradley-Terry Elo. Check that exploiters actually reach a high win rate vs their victims, and consider a narrower team pool for exploiter training. Impact L–M, effort L.
- **Links:** none

## Negative results and pitfalls
- MCTS repeatedly lost to matrix/Nash or 1-ply search in VGC at equal budgets.
  - nessiedev (11-18) never made it outperform other search methods despite a lot of effort, and knows no one who has.
  - batista (11-18): about five people found MCTS bad.
  - MNZ (11-18) called his MCTS a dead end.
- Deeper VGC search barely pays.
  - Dogs (11-21): Chimera's 5–7-ply search is worth only ~60 Elo over 1-ply, and is negative in CTS random.
  - batista: search beyond a couple of turns is noise.
- ExIt failures:
  - Montana and HSahovic (11-22): never beat equal-time PPO in doubles.
  - HSahovic: a bug where ExIt looked at the wrong leaves.
  - open-cover (11-23): ~10% vs his PPO bot with a 200k net; he paused ExIt.
  - LordNimnim (11-23): from scratch, stalled at 44% vs his old model.
- Per-opponent nets ("brain jars") didn't help (batista, 11-12). Opponent memory gave large prediction gains but no win-rate change over ~100 battles (Pizza, 11-12).
- Bugs that made search look bad:
  - Gen4 stats used for 19% of Pokémon (MNZ, 11-18);
  - search assumed the worst case instead of using the prediction head (batista, 11-20);
  - no sleep-turn counter in search, exploited by Hypnosis (Meshy, 11-12);
  - wrong nature on guessed spreads (batista, 11-13);
  - bench PP missing from inputs (open-cover, 11-12);
  - multi-hit damage-calc bug (Azathoth, 11-20);
  - only 200K teams used across a 2B-game run (awsome-battler, 11-22);
  - crash when handed Ditto (sauce, 11-16).
- Training and eval pitfalls:
  - Advantage filtering didn't help in a clean A/B (MNZ, 11-14).
  - Forking checkpoints at 100k games led to wrong conclusions, such as thinking LR annealing hurt (MNZ, 11-20).
  - Imitation/AWR plateaus below self-play and risks a local optimum (sirpopiel, 11-17). A bot imitation-trained on its owner's play reached ~20% GXE (jodye, 11-23).
  - Local yardsticks didn't predict ladder results (batista and LordNimnim, 11-15).
- Team-specialist nets used as RL opponents for the generalist didn't work (LordNimnim, 11-16). Specialist fine-tunes on ~20 teams gave only +2% (Dogs, 11-20).
- Stopping A/B tests early: 10–24 became a dead heat (pre, 11-23).
- VinePPO-style MC rollouts in place of the value net are unlikely to help, because Pokémon value nets are already good (nessiedev, 11-19).
- Pure self-play is vulnerable to an unusual late-season ladder meta (ButteredCat, 11-23).

## Debates and disagreements
- **PPO vs ExIt:**
  - For ExIt: Dogs ("PPO sucks"), batista, pelle, Ostro.
  - Against: Montana, HSahovic ("ExIt is a psyop", 11-23) and open-cover ("mons only needs PPO and a big network").
  - awsome-battler's summary (11-23): use PPO, have no bugs, make sure search works, use a big enough net trained long enough.
- **MCTS vs payoff-matrix Nash:**
  - For MCTS in singles: xTimeCrystal (plain MCTS beat Nash for him, 11-14); pmariglia ("skill issue": FP with MCTS and a static eval topped the human ladder, 11-18); cryolite (PUCT +150 Elo in RBY, 11-19/20).
  - For matrix/1-ply in VGC: nessiedev, batista, MNZ, Dogs.
  - Shieldpoke: Nash slightly better vs top play, slightly worse vs weak play.
- **Is search worth it in VGC?**
  - Yes: sauce (crucial, depth 4 gives big gains, 11-21).
  - Barely: batista and Dogs. Dr. Daniel and Jaxcalibur: no search in training, and little gain once the policy is strong.
  - pre: VGC on OM is "mostly eschewing search".
- **Net size:**
  - cryolite: over 5M is overkill; distill.
  - open-cover and heyo392: bigger is better while training regimes are immature.
  - MNZ: 45M is likely too big. Dr. Daniel plans 70M.
- **Internal vs external evals:** MNZ says policy+search vs own policy misleads. nessiedev disagrees that internal comparisons are intrinsically misleading; the real risk is maximizing against any single benchmark (idea 4).
- **Ataraxos/regularized PPO:** heyo392 says it works better than expected. open-cover doubts it suits tactical, short-horizon mons.
- **Bots on the Showdown ladder 24/7** (11-23 to 11-24):
  - open-cover and heyo392 want limits.
  - pre proposed humans meeting bots in only N% of games and bots meeting the same bot at most K times/hour, and agreed humans should be able to block bots.
- **Matchup prediction:** Dogs publishes matchup-based win predictions; Ostro says they are barely above chance except in bulk.

## Resources mentioned
- pikapro-engine (Showdown-exact Rust sim: randbats, OU, Champions BSS and VGC): github.com/spedr/pikapro-engine (Shao, 11-11; sauce migrating, 11-23)
- pokemon-showdown-rs, ≥6x faster than JS (vjeux, 11-11)
- Foul Play randbats sets: github.com/pmariglia/foul-play `fp/data/sets/randbats.py`; pkmn/randbats `data/exact/gen9randombattle` (11-12)
- Metamon changes: github.com/scheibo/metamon (11-12); packaging gist scheibo/db41ace78e3b49a345ab8e12ace63d8d (pre, 11-22)
- pkmn.ai OM arena: pkmn.ai/rules, pkmn.ai/wiki, pkmn.ai/arena; repo pkmn/ai (IMPLEMENTATION.md, DESIGN.md, teams/README.md); llms.txt at raw.githubusercontent.com/pkmn/ai/refs/heads/main/static/llms.txt (pre, 11-12 to 11-24)
- pkmn.bot/connect, pkmn.bot/llms.txt (11-14)
- arXiv 2505.19184: limit adversarial LLM review rounds (pelle, 11-13)
- arXiv 2410.01679, VinePPO (Dr. Daniel, 11-19)
- Weight-space programming blog: rikiyat.github.io/blog/weight-space-programming/; nessiedev's counterpoint link x.com/NeelNanda5/status/2117375052618539485 (11-13/14)
- Stratego Nature paper s41586-026-11036-y; supplement on simulator API design (MNZ, 11-17)
- just_a_simulator: github.com/pkmnbotguy/just_a_simulator (11-16)
- Laplace bot: github.com/influxtion/Laplace-Pokemon-Showdown-AI and trylaplaceai.com (11-15/16)
- open-cover bayes-nash solver: github.com/open-cover/bayes-nash (11-23)
- batista ExIt writeup: claude.ai/artifact/XRVbKfyFZqo2fqU8AFs39N (11-22)
- mikumiku37 Smogon thread, self-play VGC bot #1 on Reg M-C: smogon.com/forums/threads/mikumiku37-a-self-play-vgc-bot-reached-1-on-the-vgc-reg-m-c-ladder.3789199 (11-21)
- xTimeCrystal's Smogon writeup (no URL given, 11-20); /exportinputlog in Showdown for exact seeds when re-simulating your own games (MNZ, 11-20)
- openVGCengine: github.com/HibikiDev/openVGCengine (MNZ, 11-22)
- TCEC-style live eval graphs: tcec-chess.com (sauce and pre, 11-22)
- 0-ERROR: github.com/pkmn/0-ERROR (pre, 11-24)
- amber_eye Slay the Spire RL writeup: 8e9f.github.io/amber_eye (sauce, 11-24)
- google/or-tools for the teambuilder (11-11)
- Colab A100 hours bundled with Google One AI Pro (pre, 11-24)
