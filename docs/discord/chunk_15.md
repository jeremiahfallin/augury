# Chunk 15: 2026-11-04 to 2026-11-10

This week was almost all VGC Champions Reg M-C bots on the vgc.bot ladders (OTS and CTS, random teams and BYOT). The main threads were:
- why search adds so little on top of a strong policy, and how much it depends on the value head;
- value-head losses (HL-Gauss, CE, MSE) and luck adjustment;
- CTS hidden information: belief inference, matching known teams, and leaks in the random-team generator;
- simulator speed and fuzzing;
- team-building (Nash over teams, hill-climbing, specialists);
- norms around exploiting specific bots, game-2 info reuse and human battles on vgc.bot.

MildThings did not post in this chunk. nessiedev posted a lot, on sim correctness and fuzzing, features, value-loss pitfalls, and Nash vs exploitation; all of it is below. batista (MewsTruck) held #1 in several ladders. Near the end, several people reported that an LLM review of their search code found real, Elo-costing bugs.

## Ideas

### 1. Search gains are capped by value-head accuracy and need a policy that keeps some entropy
- **Who / when:** Shao 11-04 and 11-07; sauce 11-04; Ostro 11-07; cryolite and heyo392 11-04; HSahovic 11-06; LordNimnim and spktrm 11-10.
- **Idea:**
  - Shao says search will only ever be as good as your value head. A new net whose value head is ~2% more accurate barely changes search strength, so measure value-head error at scale before expecting search gains.
  - sauce says all of his search gains come from the policy, and that the policy must stay high-entropy: a collapsed, exploiter-like policy can't support search.
  - Ostro: search pulls nets of different strength to similar levels, so net improvements "deleted" by search don't show up. He is now stacking net improvements until they survive search.
  - LordNimnim's policy puts 80–90%+ on one move pre-search, and his search (copied from batista's) rarely overrides it. spktrm says entropy regularization fixes this but is blunt.
- **Evidence:** reported gains from search vary a lot:

  | Who | Setting | Search gain |
  |---|---|---|
  | heyo392 | randbats | ~+300 Elo |
  | cryolite | earlier bot | +150 at best |
  | cryolite | gen-1 bot | successor scores ~80% vs its predecessor using search |
  | HSahovic | gen1ou | ~35 Elo |
  | LordNimnim | VGC | search lost Elo; pure policy edged top 4 |
  | Shieldpoke | vs Foul Play | nothing (helps in self-play and vs kakuna) |

- **Fit for ppokemon-rl:** extends MC value calibration and the `--ent-coef` sharpness control. Impact H; effort L. Gate search work on value-head calibration and BCE, and on how often search overrides the policy and wins. Watch policy entropy so search has room to work.
- **Links:** none.

### 2. Check that every world the search samples is consistent with what has been observed
- **Who / when:** sauce 11-10; batista 11-10.
- **Idea:**
  - sauce found that 8 of his last 35 CTS searches assumed things about the opponent that the game had already ruled out.
  - batista found his search made a bad assumption about opponent sets in future turns, and also problems in team preview. Fixing them made search "a lot better".
  - Both were found by an LLM reviewing the search code. The common lesson: beliefs must filter every sampled world and must carry into deeper nodes.
- **Evidence:** batista went on to dominate CTS BYOT and CTS random ladder results after the fixes. sauce's bot became the only one that made MewsTruck "bleed" in CTS after he adapted batista's write-up.
- **Fit for ppokemon-rl:** extends the belief tracker, CTS masking and determinized worlds. Impact H; effort L. Add an assertion or metric: the fraction of determinized worlds that contradict observed speed order, damage rolls or revealed moves and items should be 0. Also check that depth-2 nodes reuse the updated belief.
- **Links:** batista's CTS search write-up (a claude.ai artifact posted 11-10).

### 3. Regret matching must output the average strategy, not the current one
- **Who / when:** open-cover, pmariglia and heyo392, 11-08.
- **Idea:**
  - open-cover's RM search lost badly to UCB, roughly −0.1 to −0.2 win rate.
  - pmariglia pointed out that the code lacked the average-strategy calculation. The strategy sampled during iterations is not the converged strategy; only the regret-weighted average converges to Nash, and the current strategy cycles.
  - After matching Foul Play's implementation, RM converged to Nash on a test matrix game, but still lost to UCB argmax in his singles MCTS (−112, −280, −700 Elo progression).
- **Evidence:** open-cover's numbers above; pmariglia's poke-engine branch `src/cfr.rs` is the reference implementation.
- **Fit for ppokemon-rl:** already has RM+. Impact H if this is wrong; effort L. Unit-test the RM+ solver on matrix games with known Nash (RPS, biased RPS, Kowtow/Sucker Punch). Confirm the played distribution is the (linearly weighted) average strategy.
- **Links:** github.com/pmariglia/poke-engine/compare/main...somecrap-multi-thread (`src/cfr.rs`).

### 4. Exploit within the near-equilibrium region ("equilibrium in support")
- **Who / when:** Shao 11-07 and 11-10; open-cover 11-09; nessiedev 11-06; Ostro 11-04 and 11-06; batista 11-06.
- **Idea:**
  - open-cover: the set of strategies within ε of Nash exploitability is a region with real volume. Within it, pick the strategy that scores best against a predicted opponent policy. You gain against weak opponents while giving up at most ε in the worst case.
  - Shao ran two copies of the same bot on the OTS-random ladder, one solving for plain equilibrium and one for "equilibrium in support". The in-support copy finished 1st and the plain one 3rd (small sample).
  - nessiedev suspects top bots use per-opponent action models with a soft-argmax skewed from a Nash baseline.
  - Ostro buckets opponents as strongbot (search), weakbot (policy) or croon (greedy), plus a human reply model trained on Showdown replays.
  - batista keeps per-bot play profiles.
- **Evidence:**
  - Shao's ladder A/B above.
  - Croonbot scores 15–20% vs non-exploiting bots but gets crushed (e.g. 250-1) by exploiters, per nessiedev.
  - Ostro says in-game adaptation alone fails: 5–10 turns isn't enough data.
- **Fit for ppokemon-rl:** extends the Bayesian Nash matrix search (RM+, PiKL prior) and the opponent-action aux head. Impact M–H; effort L–M. After solving the K×K matrix, restrict to actions with near-zero regret, then reweight toward the best response to the opponent-action head (or a per-opponent model built from ladder history). Cap the exploitability loss at ε.
- **Links:** arXiv 2003.06769 (RPS paper, posted by nessiedev).

### 5. Lower-variance evaluation: paired team-swapped games, SPRT, luck-adjusted gating, a panel of opponents
- **Who / when:** Azathoth 11-04; open-cover 11-07; nessiedev 11-04 and 11-07; batista and freezai 11-10; pelle 11-04.
- **Idea:**
  - Azathoth and open-cover: play paired matches with teams swapped; it cuts error bars a lot.
  - open-cover: use SPRT-style stopping.
  - nessiedev: use luck-adjusted outcomes for gating only, not for training targets. 100 games at 55/45 is not convincing.
  - batista's standard metric is head-to-head vs the net from 2 hours ago, plus a panel of strong older nets.
  - freezai: test against many older checkpoints to detect cycling.
  - pelle: one-sided matches carry little rating information; ~50/50 games are most informative.
- **Evidence:** batista's HL-Gauss vs CE A/B resolved to 51.21% ±0.19, which shows the sample sizes involved.
- **Fit for ppokemon-rl:** extends the benchmarks and Bradley-Terry Elo. Impact M–H; effort L.
  - Make every A/B a seat-and-team-swapped pair using CRN seeds.
  - Add SPRT stopping and a luck-adjusted score for gating.
  - Keep a fixed panel of old checkpoints to detect cycling.
- **Links:** none.

### 6. Training/deployment parity and information-leak audits
- **Who / when:** heyo392 11-05; batista 11-04 and 11-08; Azathoth 11-10; Shieldpoke 11-10; LordNimnim 11-04.
- **Idea:** many lost games traced back to the deploy path not matching training:
  - own EVs read as 0, a crash after disconnect, a wrong Ogerpon ability (heyo392);
  - an OTS bot playing as if blindfolded because it couldn't see the sheet or the opposing mons; batista squashed ~5 such bugs;
  - Destiny Bond, Wish and Future Sight flags never passed from Showdown (Azathoth), and a Smack Down flag missing in Shieldpoke's bot;
  - usage-stats priors not split by format or type (Shieldpoke's mono bot fused Ground and Water Gastrodon and expected OU sets and abilities).

  There were leaks in training too: batista and LordNimnim trained OTS without hiding the opponent's brought 4. heyo392's advice: have an LLM diff the training and deploy code paths.
- **Evidence:** after its mono fix, Shieldpoke's bot went from stuck to rank 1 in about 30 games. batista says these bugs cost games across ladders.
- **Fit for ppokemon-rl:** new as a test. Impact H; effort L. Feed one battle through both the training observation encoder and the live (poke-env/Showdown) encoder and assert identical tensors. Assert that no hidden field (back 2, unrevealed sets, opponent's brought 4) is nonzero in the observation.
- **Links:** none.

### 7. CTS as "OTS with extra steps": inference plus matching against known teams, with sequential halving at the root
- **Who / when:** batista 11-10, 11-09 and 11-05; Ostro 11-04; sauce 11-04; nessiedev 11-04; LordNimnim 11-05; Dogs 11-10.
- **Idea:**
  - batista's CTS search infers EVs from damage and speed, remembers movesets, and matches opponents against known tournament and ladder teams, since many bots don't rotate teams. sauce summarized it as "sequential halving and doxxing".
  - batista trains 50% CTS and 50% OTS.
  - Ostro: CTS is about raising your guess accuracy; his OTS-trained search carries CTS.
  - sauce leaked information selectively over thousands of OTS battles. Knowing EV spreads mattered more than knowing the back two, and the total hidden-info gap was under ~5% win rate.
  - nessiedev also thinks hidden info matters less in OTS than people assume.
  - Dogs said batista's method is ~90% like his own OTS hidden-info handling.
- **Evidence:**
  - LordNimnim: feeding the true opponent team moved him from 19th to 6th in CTS, which bounds what better beliefs are worth.
  - batista's bot became near-unbeatable in CTS BYOT.
- **Fit for ppokemon-rl:** extends CTS masking, belief heads and the spread/item tracker. Impact H for CTS; effort M.
  - Add a known-teams prior (RC pool plus ladder-observed teams) that the belief tracker can match revealed information against.
  - Try sequential halving over root candidate actions to spend world samples where they matter.
- **Links:** batista's CTS write-up artifact (11-10).

### 8. Inject at every place the simulator reads or compares speed, then fuzz the belief inference
- **Who / when:** nessiedev 11-07; sauce 11-07; Ostro 11-04.
- **Idea:**
  - Wrap every place the sim reads or compares speed so it also emits an event, and do the same for ability activation order and switch order.
  - Then fuzz to confirm the belief tracker attempts an inference at each such site. Without injection, an LLM-written tracker will miss sites.
  - Skip cases that aren't worth it, such as inferring speed EVs from an Electro Ball damage roll.
  - sauce: speed order can also be read from the order of sand damage.
  - Ostro: deduce EVs from damage rolls and move order.
- **Evidence:** nessiedev's experience building Nessie's inference; no numbers given.
- **Fit for ppokemon-rl:** extends the Bayesian spread/item belief tracker. Impact M–H for CTS; effort M. The engine must not be edited here, so request speed-comparison and activation-order events through the engine supervisor, or derive them on the Python side from the existing event log. Then write a fuzz test that every event updates the belief.
- **Links:** none.

### 9. Pick teams by solving Nash over a team-vs-team matchup matrix, and validate outside self-play
- **Who / when:** Dogs 11-08; batista 11-08 and 11-10; Ostro 11-06; LordNimnim 11-08; Pizza 11-05.
- **Idea:**
  - Dogs computed the Nash equilibrium over a database of tournament teams with his bot. A Milotic Coil+Hypnosis team made up 46% of the equilibrium.
  - batista independently arrived at the same team by noticing his bot's preference, then tuned the sets. It is his ladder-dominating team: one mega, no weather or speed control; Fake Out pressure, Hypnosis spam, endgames for Basculegion or Floette.
  - Caveats:
    - Ostro: self-play win rate is unreliable. A cursed Archaludon/Pelipper/Basculegion team had the best self-play win rate even at live search settings but went 49% on the arena. Different net lineages also prefer different teams.
    - LordNimnim (16k teams, 600M games): what beats his bot isn't what beats the ladder.
    - Pizza: recreate opponents' teams to see whether losses are counter-matchups, and judge A/Bs relative to the opponent mix.
- **Evidence:** Dogs's 46% equilibrium weight and batista's ladder results with that team.
- **Fit for ppokemon-rl:** extends the RC pool and Nessie-style mutations. Impact M–H; effort M.
  - Run a teams × teams matrix with search-on play and CRN.
  - Solve it with the existing matrix solver and use the Nash weights to choose BYOT teams and weight pool sampling.
  - Confirm on external bots (poke-env, Foul Play, ladder) before trusting it.
- **Links:** none.

### 10. Value-head loss: HL-Gauss or CE beat MSE; luck-adjusted labels are risky when data is reused
- **Who / when:** batista and nessiedev 11-07; Xemor 11-07; sauce 11-07 and 11-10.
- **Idea:**
  - batista: HL-Gauss beat MSE, and beat plain CE head to head (51.21% ±0.19; from scratch, 50/50 CTS/OTS). His target blends outcome and search value depending on game state.
  - nessiedev would just use CE. His explanation: HL-Gauss can express uncertainty about the eval (e.g. "50% 0.7, 50% 0.9"), which may induce useful trunk features.
  - Caution from nessiedev: CE on luck-corrected labels outside [0,1] has no stationary point. If each row is reused many times (Nessie reuses ~100×), it diverges rather than memorizing. One pass over fresh data is fine.
  - sauce got small gains from luck correction (CE for win/draw/loss plus a draw head), but later found an issue with luck correction that his LLM had earlier dismissed.
  - Xemor saw no gain from HL-Gauss.
- **Evidence:**
  - batista's A/B result above.
  - Reference BCE: Nessie ~0.37–0.38 in both OTS and CTS; batista ~0.388.
- **Fit for ppokemon-rl:** extends the value head and MC calibration. Impact M; effort L. If the value head uses MSE, try CE or HL-Gauss. Report BCE on held-out self-play against the ~0.37–0.39 reference. Keep luck adjustment to gating unless training is strictly one-epoch.
- **Links:** arXiv 2403.03950 ("Stop Regressing", HL-Gauss; posted by batista 11-05).

### 11. Distill into a new net, then continue RL: for architecture changes, blind spots, or smaller and faster nets
- **Who / when:** batista 11-07 and 11-10; nessiedev 11-05; Spreek, HSahovic and sauce 11-10; Dr. Perfidious 11-05.
- **Idea:**
  - batista distilled a 16-layer net into 8 layers and ran ~2 hours of RL; the 8-layer net beat the 16-layer one. He also distills into different shapes and keeps a weak anchor weight. Distillation plus a little training gets back to the same strength quickly.
  - nessiedev: distillation does not have to go from big to small.
  - Spreek: the best fix for a net you suspect has blind spots is to distill it into a fresh net and train from there.
  - HSahovic: it's faster than starting from scratch.
  - sauce: an 8M-param net was slow and probably memorizing; he aims for ~4M. A from-scratch retrain passed his old net (millions of games) after only ~500k games.
- **Evidence:** batista's 8-layer > 16-layer result.
  - Pitfalls: HSahovic's distilled student went 48-52 vs its teacher, then fell to 30-70 once self-play began; the cause turned out to be a setup bug. Dr. Perfidious lost 5 days by loading the wrong (9M-game) teacher.
- **Fit for ppokemon-rl:** new. Impact M; effort M. Use the current checkpoint as teacher to bootstrap a switch between MLP and Looped Entity Transformer (or a smaller fast net for deep search), then resume PPO with a decaying KL anchor. Log the teacher's checkpoint hash.
- **Links:** none.

### 12. Start RL episodes from replay positions and from positions in lost games
- **Who / when:** LordNimnim 11-05 and 11-08; Spreek 11-06.
- **Idea:**
  - LordNimnim continues RL from turn 2/3 of ladder replays.
  - He also runs a loop that replays every lost game from random positions, playing both sides. It gained +5–6 points in self-play.
  - Spreek's value net learned to read the turn count in long games and call them draws. He plans to start games from turn ~700 to break that.
- **Evidence:** LordNimnim's +5–6 points in self-play.
- **Fit for ppokemon-rl:** new. Impact M; effort M; needs state restore from the engine through `ppk_py`. Add a "hard-start" buffer of states from losses against league opponents and benchmarks, and sample a fraction of episodes from it.
- **Links:** none.

### 13. Features and augmentation: log stats, perturbed or fake mons, no species ID
- **Who / when:** nessiedev 11-04 and 11-06; sauce 11-04; open-cover 11-04 and 11-05; Scotteh.
- **Idea:**
  - nessiedev: ln(stat) beats raw stats because speed comparisons under Tailwind or paralysis become additive (ln speed + ln 4 vs ln speed); this matters more early in training. Possibly not true for Little Cup.
  - His OTS training mix was 50% ~1000 human teams with guessed spreads (Showdown usage plus heuristics, e.g. sash mons max speed and attack) and 50% random nonsense. In that half, stats are multiplied by 1+N(0,1/20), typing changes with p=5%, and an illegal move or ability appears at 5% each. There is no species feature.
  - Learning that bad teams lose is useful too. He wouldn't do this for CTS.
  - sauce: feed the learnable-move list instead of species.
  - open-cover: CTS set perturbation needs an input flag marking the game as "fake", or it breaks learning. An ablation showed the net relies far more on the accumulated state than on history tokens. Type-chart features sped early learning; Scotteh saw little gain.
- **Evidence:** Nessie handled new tournament teams fine.
- **Fit for ppokemon-rl:** extends the entity features and Nessie-style mutations. Impact M; effort L. Add ln(stat) channels. Add a perturbed-mon augmentation for OTS with an "augmented" flag. Check whether a species-ID embedding is needed at all.
- **Links:** none.

### 14. Search depth: about 2 turns is the practical limit; depth's value is avoiding next-turn traps
- **Who / when:** Ostro 11-08; HSahovic 11-06; batista; cryolite 11-06; sauce 11-08; Montana.
- **Idea:**
  - Ostro: looking past one turn mostly avoids traps, e.g. taking a KO that leaves you choice-locked into a move the replacement resists. Bots are short-term value extractors, and more depth adds little.
  - HSahovic: "smart up to 5 turns" was worse, so he reverted to 2-turn search.
  - batista: everyone finds deeper search worse and settles around 2.
  - cryolite: depth 6 works, but only with lots of width and exploration (~1 s per decision).
  - sauce searches 4 decisions deep (a Parting Shot counts as one) with ~40 s per turn.
  - Montana: 4-deep doubles is ~10M branches.
- **Evidence:** HSahovic's revert.
- **Fit for ppokemon-rl:** already has 1-turn search with selective depth-2 endgames. Impact M; effort M. Extend depth-2 triggers to trap features: choice lock after a KO, Encore or Disable, forced switch-ins.
- **Links:** none.

### 15. Muon optimizer with a steady, high learning rate; cool down only at the end
- **Who / when:** batista 11-04, 11-05 and 11-07; Dogs 11-07.
- **Idea:**
  - batista: Muon and the nanoGPT speedrun tricks help. Don't lower the LR just because gains slow: keep it high and steady and lower it only near the end. Muon beats Adam at high LR.
  - His RL improved once he stopped aggressive early LR decay. A restart broke a plateau. Ataraxos-style LR damping throughout was fine; a steep cooldown at the end gave nothing.
  - Dogs: Muon has been strictly better than Adam for him.
- **Evidence:** two independent reports.
- **Fit for ppokemon-rl:** new. Impact M; effort L–M. A/B Muon (on hidden matrices only) vs Adam under the paired evaluation in idea 5.
- **Links:** none.

### 16. Archetype specialists and exploiters as league members; specialist fine-tuning for BYOT
- **Who / when:** Shieldpoke 11-05 and 11-10; batista 11-05 and 11-09; Ostro 11-09; open-cover 11-08; router 11-09.
- **Idea:**
  - Shieldpoke's league includes baselines and checkpoints, archetype specialists (100–200 teams each: webs, stall, screens, sun, sand) periodically retrained from the main net, and exploiters.
  - batista: specialist fine-tuning on one team gives great results. He keeps a "hall of fame" of the top 12 snapshots plus fixed old versions.
  - Ostro: fine-tuning on one team cost a few percent of general strength.
  - open-cover's exploiter net trains against a spread of checkpoints (2000, 2250, …, 4000) rather than just the latest, with more uniform teams. Its score went from .295 to .373 over 1000 iterations.
- **Evidence:** the numbers above.
- **Fit for ppokemon-rl:** extends the league (PFSP, main exploiters). Impact M; effort M. Add archetype-specialist agents (rain, sun, Trick Room, Tailwind) as league opponents. For BYOT, fine-tune a team specialist from main and gate it against the general net.
- **Links:** none.

### 17. Team-pool weighting and hill-climbing as part of the model
- **Who / when:** open-cover 11-10; batista 11-10; Pizza 11-05; sauce.
- **Idea:**
  - open-cover: treat the concrete team collection as parameters alongside the weights. Generate candidates with the net and rollouts, and update the pool by A/B testing rather than gradients. He previously weighted his team corpus with exp3 statistics to favor stronger teams.
  - batista hill-climbs by alternating moves and items first, then EVs. Item changes interact non-additively: Scarf Garchomp and Passho Incineroar each helped alone but not together.
  - Pizza: start from random teams, swap mons, then change sets against tournament teams; rotating teams gave a 79% win-rate team.
  - sauce auto-builds a team against whoever is online before queueing.
- **Evidence:** batista's Scarf/Passho interaction; Pizza's 79% team.
- **Fit for ppokemon-rl:** extends the RC pool and Nessie-style mutations. Impact M; effort L–M. Weight team sampling by an exp3/bandit score from league results, and accept a mutation only after a paired A/B.
- **Links:** none.

### 18. Team preview and lead choice deserve their own evaluation
- **Who / when:** batista 11-10; sauce and LordNimnim 11-06; Ostro.
- **Idea:**
  - batista suspected his preview head was hurting OTS random. Preview quality is hard to judge without a strong policy to simulate games or very accurate search, and doing preview properly would use the whole preview timer.
  - Leads are half your active team (Ostro). sauce found the brought 4 as important as the lead 2. LordNimnim estimates leads swing outcomes ~30%.
- **Evidence:** batista climbed to 6th in OTS random while working on this.
- **Fit for ppokemon-rl:** extends team preview with the pairwise head. Impact M; effort M. Offline, compare the preview head's choices against a slow search over (brought 4 × lead 2) using rollouts, and distill the result into the preview head.
- **Links:** none.

### 19. Format or regulation tokens and mixed-format training for fast adaptation
- **Who / when:** open-cover, Shieldpoke, HSahovic and spktrm 11-10; nessiedev 11-04 and 11-06.
- **Idea:**
  - Shieldpoke runs one net across singles tiers with a format signal, and ~20% of his training has random Pokémon. The OU-trained net generalized well to other tiers, including rank 1 in monotype.
  - HSahovic trains 50% OU and 50% randbats.
  - open-cover: a big net with generation-specific move tokens, or a "template" net trained on a diverse contrived meta, then fine-tuned per format.
  - nessiedev: Hibiki's net uses one model for VGC 2013 to present. He predicts strong bots could get good at Reg M-D within 4–6 hours of the rules being known. Risks: Assault Vest, Neutralizing Gas, Dondozo.
- **Evidence:** Shieldpoke's cross-tier results.
- **Fit for ppokemon-rl:** new. Impact M because regulations change every ~3 months; effort M. Add a regulation token and keep a little off-regulation and random-mon data in the mix, so that M-D fine-tuning starts warm.
- **Links:** none.

### 20. Ensemble with a net from a different lineage
- **Who / when:** nessiedev 11-06; sauce 11-04; open-cover 11-04.
- **Idea:**
  - nessiedev guessed a top bot's recent jump came from ensembling with Hibiki's open-weights net. That net is weak alone but adds "orthogonal value"; he calls it a small, easy boost for most people.
  - sauce: randomly switch nets between turns.
  - open-cover: ensembles are bad unless the models are specific to a game stage.
- **Evidence:** anecdotal.
- **Fit for ppokemon-rl:** new. Impact L–M; effort L. Average the value outputs of two lineages (e.g. MLP and LET checkpoints) inside matrix search, and A/B with paired evaluation.
- **Links:** github.com/HibikiDev/openVGCengine (later made private).

### 21. Throughput reality: RL is GPU-bound, but search and cost still reward a fast sim; profile first
- **Who / when:** spktrm, batista, LordNimnim, open-cover, pre and Dogs 11-10; nessiedev 11-04 and 11-05; MissingNoZero 11-05; jaguur.
- **Idea:**
  - Numbers:

    | Who | Measure | Figure |
    |---|---|---|
    | batista | own sim, random games | ~30k games/s, vs Showdown at ~30/s |
    | batista | RL | 2–5k games/s, GPU-bound, depends on net size |
    | LordNimnim | RL on 96 cores | ~3k/s |

  - spktrm: once learning is GPU-bound, the sim only needs to keep the GPU fed. pre and open-cover: search still wants a fast sim, and with an exact sim plus fuzz tests (cheap on GitHub Actions), upkeep is minutes.
  - nessiedev:
    - Net forward passes dominate unless the net is tiny; sim speed matters for strict endgame solvers.
    - Optimize one core, then verify multi-core scaling.
    - Ninjask has a free 33% throughput gain from making the state cheap to clone.
  - Dogs could barely fill his GPU with train-time search, and lost time to a PCIe link that had silently dropped to gen 1.
  - Other examples: MissingNoZero got 5.2x faster and 5.6x cheaper per game after profiling (a 2-GPU pod was using one GPU); poke-env JSON parsing took 30% of jaguur's runtime.
- **Evidence:** the figures above.
- **Fit for ppokemon-rl:** relevant to search speed. Impact L–M; effort L. Profile the split between `ppk_py` clone/step and net inference inside matrix search; check GPU utilization and the PCIe link. Don't edit the engine; report clone costs to the supervisor if they dominate.
- **Links:** none.

### 22. PPO settings and model-size reference points
- **Who / when:** open-cover, batista and HSahovic 11-05 and 11-06; Azathoth 11-05; Spreek 11-04; Arkemenes 11-04.
- **Idea:**
  - Discounting: open-cover (gen 3) uses gamma=1, GAE λ 0.5, TD λ 0.8; batista uses 0.995.
  - Batch sizes: HSahovic 4096 decisions (2M params); open-cover 12.2k (8.5M params), wants 32k.
  - Epochs: batista uses 1 epoch to avoid overfitting to teams; Azathoth (~4500 teams) gets a 1.3x sample-efficiency gain from more.
  - Net sizes: Spreek found 1M params too small and 40M too big; open-cover's floor for singles is ~5M. Arkemenes reached Bo1 #1 with <1M params and 108M games. batista's MewsTruck is 17.4M (256×16), 250M games this run plus distillation, ~1–2B in total.
  - Costs: low hundreds of dollars; a 4090 is ~$0.40/h.
- **Evidence:** reference numbers only.
- **Fit for ppokemon-rl:** already tuned; 2.5–3.7M params is in the normal range. Impact L–M; effort L. Use as a sanity check, especially the epoch count vs team-pool size.
- **Links:** none.

### 23. Exploitability check for equilibrium bots: submit distributions and let the opponent best-respond
- **Who / when:** nessiedev 11-09.
- **Idea:**
  - To find the best equilibrium bot, have bots submit action distributions (the server rolls), and on ~1 in 5 turns reveal the distribution to the opponent, who max-exploits it.
  - Revealing distributions can leak hidden information (e.g. the back Pokémon), so it is technically a different game.
  - His Nash example: with 8 PP of Sucker Punch and Kowtow vs a faster Hyper Voice/Nasty Plot user, both at 1 HP, Kowtow uniformly at random on one of moves 1–9 and Sucker Punch otherwise, which wins 8/9 and cannot be exploited.
- **Evidence:** worked example.
- **Fit for ppokemon-rl:** new evaluation. Impact M; effort M. Offline, let an exploiter that sees the searched distribution on sampled turns play the bot. Report the win-rate drop as an exploitability proxy; it complements main-exploiter training. Use the Kowtow game as a solver unit test.
- **Links:** none.

### 24. Risk preferences differ between ladder and tournament
- **Who / when:** Shao, sauce and Spreek 11-09; batista 11-07.
- **Idea:**
  - Shao runs a setting that discourages risky lines such as raw Hypnosis even when the evaluation is good.
  - sauce: optimal over 100 games is not optimal in single elimination. Spreek: optimal play is probably riskier than humans like.
  - batista's arithmetic: 80% vs the field gives only ~50% odds of making top cut.
- **Evidence:** none quantified. Shao ran the setting overnight on ladder but reported no number; sauce notes his own bot "loves risk".
- **Fit for ppokemon-rl:** new. Impact L–M; effort L. Add an optional variance or risk penalty on the search payoff for tournament Bo3 or top-cut modes; off for ladder.
- **Links:** none.

### 25. Activation steering toward protect/switch
- **Who / when:** batista 11-06.
- **Idea:**
  - Steering activations toward more Protect and switch actions made the policy stronger than the unedited net (no search).
  - Applying two steering edits together cancelled out, and earlier neuron editing was noise.
- **Evidence:** batista's head-to-head result.
- **Fit for ppokemon-rl:** new and experimental. Impact L; effort M. Cheap to try on the LET with a linear probe direction, gated by paired A/B.
- **Links:** none.

### 26. Auxiliary heads others tried
- **Who / when:** Shieldpoke 11-06; LordNimnim 11-06.
- **Idea:**
  - Shieldpoke added a PP-prediction head for long games.
  - LordNimnim's "win-con preservation" head predicted which final Pokémon survive and their HP. It did nothing at 15M games. Ostro's view: removing what stands between your win condition and winning matters more than protecting it.
- **Evidence:** the negative result above.
- **Fit for ppokemon-rl:** already has six aux heads. Impact L; effort L. A PP head is cheap if Struggle/PP-stall endgames show up; skip win-con preservation.
- **Links:** none.

### 27. Value-only plus search with heavy data reuse (Nessie's approach)
- **Who / when:** nessiedev, alche and sauce 11-06.
- **Idea:**
  - Nessie is mostly value plus search, with a very light, undertrained policy. Each training row is reused ~100×, using 2–4 orders of magnitude less data than PPO, but each data point is costlier and of higher quality.
  - alche is building a value-only Nessie-like net with an endgame-to-early-game curriculum and randomized teams.
  - sauce objects that a single float conflates an early-game 50/50 with an endgame coin flip.
- **Evidence:** Nessie's ladder strength.
- **Fit for ppokemon-rl:** alternative design; the project already has PPO, a value head and search distillation. Impact L; effort H. Mainly a reminder that a better value head pays off directly in search (see idea 1).
- **Links:** none.

### 28. Engine correctness cases and fuzzing practice (for the engine supervisor)
- **Who / when:** nessiedev 11-04 and 11-05; pre 11-04; batista and MrDCaba; open-cover 11-04; MissingNoZero 11-05.
- **Idea:**
  - nessiedev's fuzzing advice:
    - Use exact checks by wrapping or injecting Showdown's PRNG, not probabilistic checks.
    - Showdown makes superfluous RNG calls, so you can fuzz without matching every call as long as the branching is represented.
  - nessiedev's nasty test cases:
    - Metal Burst or Comeuppance dealing non-integer damage to a Substitute;
    - Absol mega-evolving and using Curse on Gholdengo through Good as Gold in the same turn;
    - Normal Gem boosting a Future Sight that lands the same turn;
    - a suspected Showdown bug where the Flash Fire user's partner isn't accuracy-checked against a spread Fire move.
  - pre: force Showdown's rolls (pkmn/engine `showdown.ts`).
  - batista and MrDCaba: forced gnarly scenarios (Illusion, Trace, Perish Song, Future Sight) find bugs that 100k random games miss.
  - open-cover: a fast inexact sim for training and an exact one for test-time search.
  - LLM-ported sims had bugs that wasted days of GPU time (MissingNoZero; a Ditto bug found via evaluation against Foul Play).
- **Evidence:** reports above.
- **Fit for ppokemon-rl:** engine is off-limits. Impact L for this repo; effort L. Forward the test-case list to the engine supervisor or ops workspace. Make sure fuzz samples from `SampleWriter` include forced-scenario starts.
- **Links:** github.com/pkmn/engine (`src/test/showdown.ts`); github.com/pokemon-labs/hoenn#sim-accuracy.

## Negative results and pitfalls
- RM without the average-strategy output lost badly to UCB. Even fixed, it lost to UCB argmax in singles MCTS (open-cover, 11-08).
- Deeper search: "smart up to 5 turns" was worse than 2-turn (HSahovic, 11-06); batista says everyone settles around 2 turns.
- Search cost Elo for LordNimnim (11-04) and did nothing against Foul Play for Shieldpoke (11-04). Ostro says search erased every net improvement he tried, including network soup (11-07).
- HL-Gauss gave no gain for Xemor (11-07). CE on luck-adjusted labels outside [0,1] diverges when data is reused (nessiedev, 11-07).
- The win-con preservation aux head was no good after 15M games (LordNimnim, 11-06).
- A heuristic kickstart with no mega step meant the bot never mega-evolved in 30M games, made worse by too high a KL coefficient (LordNimnim, 11-06).
- Distillation pitfalls (11-05 to 11-10): the student degraded in self-play because of a setup bug (HSahovic); the wrong teacher checkpoint wasted 5 days (Dr. Perfidious).
- Aggressive early LR decay stalled RL; a steep end cooldown added nothing (batista, 11-07).
- Self-play team ranking misled: the best self-play team went 49% on the arena (Ostro, 11-06). Item changes interact non-additively (batista).
- Fine-tuning on one team cost a few percent of general strength (Ostro).
- Adapting to an opponent within one game fails: 5–10 turns isn't enough data (Ostro, 11-06).
- The Ataraxos/MMD paper's implementation didn't help with a fixed opponent policy; it just exploited it (open-cover, 11-04). sauce couldn't get MMD to work.
- Dumping a noise target onto a trained exploiter tanked it; training both together worked (open-cover, 11-09; his "DRM" idea).
- Ensembles hurt unless specific to a game stage (open-cover, 11-04).
- Combining two activation-steering edits cancelled them out; earlier neuron editing was noise (batista, 11-06).
- A value net learned to read the turn count in long games and predict draws (Spreek, 11-06).
- Decided positions: bots play nonsense when every option reads ~0% or ~100%. Nessie gave 0.2% to unfinished Wide Guard lines (Ostro, nessiedev, 11-06).
- An overconfident policy (80–90% on one move) means search rarely overrides it; entropy regularization is a blunt fix (LordNimnim, spktrm, 11-10).
- Missing Showdown flags (Destiny Bond, Wish, Future Sight, Smack Down) and usage priors not split by type cost games (Azathoth, Shieldpoke, 11-10).
- OTS training without hiding the opponent's brought 4 leaked information (batista, LordNimnim, 11-04).
- Hardware and plumbing:
  - a silently degraded PCIe link (Dogs, 11-10);
  - a 2-GPU pod using one GPU (MissingNoZero, 11-05);
  - poke-env JSON taking 30% of runtime (jaguur).
- LLM-ported simulators had bugs that wasted GPU days (MissingNoZero; the Ditto bug). Probabilistic fuzz checks are weak (nessiedev, 11-05).
- nessiedev: Claude is bad at diagnosing why one training run beats another and is overconfident in its pet theory (11-07). sauce's LLM initially missed a luck-correction problem (11-10).
- Leaks in vgc.bot's random-team generator: team order plus species predicted the full set 57% of the time vs 33% from species alone; the moveset leaks the EV spread; gender may fingerprint pastes (batista, 11-09).

## Debates and disagreements
- **Where search gains come from:** sauce says 100% from the policy, yet thinks most of Ostro's and Nessie's strength is search. fluttermanemain reached #1 in gen9ou with no search (heyo392). Ostro says search equalizes nets (11-04 to 11-07).
- **Train-time search:**
  - Against: spktrm says it's impractical on one machine; LordNimnim says it isn't worth it and no top bot does it.
  - For or partial: Nessie does it; Dogs uses 1-turn search; batista uses a little; open-cover plans to log root Q-values per action pair (11-09, 11-10).
- **Fast sim needed?** spktrm: no, if learning is GPU-bound. batista, open-cover, pre and LordNimnim: yes, for search and cost. spktrm also worries rewrites miss Showdown coverage, while open-cover says fuzzing keeps upkeep trivial (11-10).
- **Nash vs exploitation:**
  - Toward equilibrium: nessiedev aims for equilibrium and calls exploiting a different goal.
  - Toward exploiting: Ostro and batista exploit specific bots.
  - In between: Shieldpoke worries history inputs make a bot exploitable; Scotteh suggests turn-history inputs to exploit tendencies.
  - Montana: human "levelling" skills don't transfer against Nash-like bots (11-06, 11-10).
- **Hidden information in OTS:** sauce's leak experiment (EV spreads > back two; <5% total) drew pushback from Bennbuild, router and Hibiki. nessiedev thinks it matters less than people think (11-04).
- **One net for many formats:** Shieldpoke wants one net for all of Pokémon; open-cover prefers a template net, then per-format fine-tuning (11-10).
- **MMD:** Xemor says open-cover's MMD is just PPO with a magnet, barely different from uniform regularization (11-04).
- **Why distilled students degrade:** Dogs suspects exposure bias; open-cover suspects non-transitivity (11-08).
- **Type-chart features:** open-cover says they sped early learning; Scotteh warns against forcing intuitions into the net.
- **Value-only search (Nessie) vs PPO:** sauce argues a single float conflates different kinds of 50/50; nessiedev says value plus search is viable in OTS (11-06).
- **What counts as superhuman:** nessiedev's bar is that no human scores >48% in the long run, and says 90% is impossible in VGC (11-06).
- **Ladder ethics:**
  - memorizing random-pool sets (nessiedev: half of Ostro's edge is in-bounds);
  - reusing game-1 info in CTS random Bo2 (vgc.bot moved to Bo3);
  - sniping #1 then going offline;
  - private human battles: pre and nessiedev for, sauce against because of the honeypot risk (11-05 to 11-10).
- **Rating decay:** pelle would halve the half-life from 4 days to 2; LordNimnim suggests decay weighted by games played (11-10).

## Resources mentioned
- Foul Play blog post, https://pmariglia.github.io/posts/foul-play/ (pmariglia, 11-04).
- poke-engine RM/CFR branch, github.com/pmariglia/poke-engine/compare/main...somecrap-multi-thread, `src/cfr.rs` (pmariglia, 11-08).
- arXiv 2403.03950 ("Stop Regressing", HL-Gauss), plus 2608.02181 and 2606.23348 posted without notes (batista, 11-05).
- RPS paper arXiv 2003.06769, also pkmn.ai/research#Wang:2020 (nessiedev and pre, 11-04).
- batista's CTS search write-up (claude.ai artifact) covering sequential halving and team matching (batista, 11-10).
- github.com/pkmnbotguy/just_a_simulator (batista, 11-05) and github.com/pkmnbotguy/pkmn_stuff (batista, 11-07).
- Ninjask, the Rust Champions sim with Showdown parity: Smogon thread 3790873 (pre, 11-04).
- github.com/HibikiDev/openVGCengine and its MODEL_CARD, an open-weights VGC net and engine (sauce, 11-06; Smogon thread 3790902 via Braindean, 11-05).
- github.com/colefoster/vgc-engine (jaguur, 11-04).
- github.com/pokemon-labs/hoenn, including its sim-accuracy section (pmariglia and open-cover, 11-04).
- github.com/pkmn/engine `src/test/showdown.ts`, for forcing Showdown rolls (pre, 11-04).
- github.com/Fubs/randbats-enumerator (pre, 11-05) and github.com/pkmn/randbats data/exact (Fubwubs, 11-06).
- Team corpora: github.com/pkmn/teams, data.pkmn.cc/teams, github.com/pkmn/ai/tree/main/teams (pre, 11-05 and 11-06).
- Matchmaking and rating gist by pelle, gist.github.com/lucaspellegrinelli/6873a72a66d8b8894ab09bbd59e0a5db (11-06).
- scheibo gist on engines (pre, 11-06).
- pkmn.ai/glossary (Bayeselo, NE, bimatrix game), pkmn.ai/concepts/engines, pkmn.ai/release, pkmn.ai/projects (pre and the pkmn bot, 11-06 to 11-09).
- Bayesian Elo, https://www.remi-coulom.fr/Bayesian-Elo/ (11-09).
- ptladder.bennbuild.io (Bennbuild, 11-04).
- Doublewise yomi page, http://doublewise.net/pokemon/yomi.php (pre, 11-06).
- ReplayScouter, fulllifegames.com/Tools/ReplayScouter (Azathoth, 11-05).
- zenosolver fair-play page, a poker solver (Spreek, 11-07).
- Ataraxos paper excerpts on belief-sampled test-time search (sauce and open-cover, 11-04).
- vgc.bot/specification (pelle, 11-04).
- pkmn.ai/chat/logs (stalruth and pre, 11-09).
- Chat-log dashboard, gistpreview.github.io/?0fa06f8f282a8421f4079ab75a0a5377 (pre, 11-10).
- PokeAgent challenge, https://pokeagent.github.io (spktrm, 11-10).
- Shao's engine (~300–330x Showdown with exact RNG draws) and RL environment were announced for release "today or tomorrow" (Shao, 11-10).
