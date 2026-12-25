# Bot ideas from the pkmn.ai Discord logs

This note pulls ideas for our bot out of the pkmn.ai Discord chat logs, from the first message in
October 2020 to 2026-12-07. It gives most weight to **MildThings** and **nessiedev**, who are the
same person: the author of Nessie (Nessie123 on Showdown, "nessie_dev" in
[DIRECTIONS.md](DIRECTIONS.md)). It also covers everyone else, since much of the strongest
material comes from other bot authors.

**About the sources.** The logs are a members-only archive (pkmn.ai/chat/logs, behind a Discord
sign-in), about 11.8 MB of text. It was split into 18 date ranges, and each range was read in full
by a separate reviewer. A further two reviewers read every message from MildThings and from
nessiedev. Their notes, with dates, names and links for every idea, are in
[discord/](discord/): one file per date range plus `focus_MildThings.md` and
`focus_nessiedev.md`. Everything here is what people *said*: results are self-reported,
mostly unreplicated, and often measured against private bots. Where people disagree, this note
says so.

**How this relates to DIRECTIONS.md.** DIRECTIONS.md covers Nessie and mikumiku from their Smogon
threads plus a few Discord remarks relayed second-hand. Those logs are now read first-hand. Most of
what follows is either new or gives detail that DIRECTIONS.md lacked; where a point is already
there, this note says so rather than repeat it.

Code locations are as of commit 2364e50.

## At a glance

| # | Idea | Main sources | Where it lands here | Impact | Effort |
|---|---|---|---|---|---|
| 1 | Give search a value head trained for search play | MildThings, nessiedev, Shao, sauce | `value_ft.py`, `exit_distill.py` | H | L–M |
| 2 | Train the value with cross-entropy or HL-Gauss, not MSE | nessiedev, batista | `ppo.py:308`, `value_ft.py:1368` | M | L |
| 3 | Run the "lying test"; hide species identity from the net | MildThings | `transformer.py:164`, `:355` | M–H | L |
| 4 | Fix the mutation recipe and grow the team pool | nessiedev, MildThings, many | `teams.py` | H | L–M |
| 5 | Audit beliefs, sampled worlds and train/deploy parity | sauce, batista, pmariglia, baskuit, heyo392 | `belief.py`, `search.py`, `showdown.py` | H | L |
| 6 | Weight worlds by how likely the opponent's actual moves were | basket, obi, open-cover, pmariglia, kman | `belief.py`, CTS priors | H (CTS) | M |
| 7 | Cheaper, sharper search: Nessie's pruning, lazy oracle, deepening | nessiedev, open-cover, Montana | `search.py` | H | L → H |
| 8 | Make light-search expert iteration the main training loop | batista, Dogs, nessiedev | `exit_distill.py` | H | L–M |
| 9 | Evaluation that can see a 1–2% change | MildThings, pmariglia, pre, MNZ | `tournament.py`, `arena.py` | H | L–M |
| 10 | PPO tricks: advantage filtering, winsorizing, EMA, Nash merging | batista, cryolite, open-cover, MildThings | `ppo.py`, `league.py` | M–H | L |
| 11 | KataGo-style terminal aux targets, with a loss budget | Shao, nessiedev | `auxiliary.py` | M–H | L |
| 12 | A critic (or teacher) that sees both teams, for CTS | batista, cryolite, open-cover | `ppo.py`, `exit_distill.py` | H (CTS) | M |
| 13 | Treat team preview as its own problem | nessiedev, sauce, Braindean | `search.py:180`, pairwise head | M–H | M |
| 14 | Start games from mid-game and rare positions | nessiedev, LordNimnim, batista | mid-game: `--midgame-frac`; rare: needs an engine request | M | M |
| 15 | Carry what was revealed across a Bo3 | Ostro, batista, nessiedev | `belief.py`, `showdown.py` | M (Bo3) | M |

The first five are cheap and mostly checks of what we already have; I'd start there. Items 7, 13
and 14 have parts that need the engine, which we don't edit: those parts are requests to the
engine supervisor.

## The ideas

### 1. Give search a value head trained for search play

**What was said.** MildThings measured that a value head trained on policy-play games is
miscalibrated when search plays the rest of the game. Policy play is weaker, so outcomes drift
toward the side that is behind: a position search wins 95–5 scores about 92–8 under policy play,
and 90–10 becomes about 87–13, a logit compression of about 1:1.17 outside the tails. When he
fine-tuned Nessie on policy-play games, its value on policy-play positions got much better and
its search got worse. His fix ("my most promising loose end") is an input flag saying who plays
the rest of the game, trained on many cheap policy-play games plus a few hundred thousand
search-play games. For his CTS bot he went further and gave the two kinds of game separate value
outputs, because the two values are "significantly different" (nessiedev, 10-26). Shao, sauce and
others found search gains are capped by value-head accuracy (chunk 15, idea 1).

**Why it matters here.** It is our exact setup: PPO trains the value head under policy play, and
`MatrixSearcher` uses it as the leaf evaluator. `value_ft.py` and `exit_distill.py` already
fine-tune on search values, but nothing tells the net which regime a position belongs to.

**What to do.**
- Plot value calibration separately on search-vs-search games and policy-vs-policy games, and
  look for the ~1.17 logit compression.
- Add a play-mode input flag or a second value output, trained on search-play games, and use it
  at the leaves.
- Log KL(static value → depth-1 search value) per checkpoint (MildThings, 10-05). It measures how
  much search still adds, and a search that never moves off depth 1 usually means a bug.

### 2. Train the value with cross-entropy or HL-Gauss, not MSE

**What was said.** nessiedev trains the win/loss head with cross-entropy and expects MSE to lose
strength that luck correction won't win back. batista A/B-tested HL-Gauss (a Gaussian-smoothed
histogram target, arXiv 2403.03950) against MSE and won, then against plain CE and won again,
51.21% ± 0.19. Two cautions: CE against labels outside [0, 1] (luck-adjusted targets) has no
stationary point and can diverge when data is reused for many epochs (nessiedev to sauce, 11-07),
so keep luck adjustment for gating, not training.

**Here.** PPO's value loss is MSE (`ppo.py:308`), and so is `value_ft.py` (`:1368`).

**What to do.** A/B a BCE or HL-Gauss value loss in `value_ft.py` first (cheap, and it is the
search leaf evaluator), then in PPO. Report BCE on held-out self-play positions for every
checkpoint. Reference points: Nessie about 0.37–0.38, batista 0.388. nessiedev says static BCE
predicted his match results "extremely well".

### 3. Run the "lying test", then hide species identity

**What was said.** MildThings gave Nessie a Farigiraf's exact stats, ability, item and typing but
labelled it Oranguru. The evaluation moved by about 0.05 logits: the net had memorized "Oranguru
weak, Farigiraf strong" rather than reading the features. He removed the species one-hot
(10-06), and Nessie has no species feature at all (nessiedev, 11-04). That is what makes his
mutated "hackmons" Pokémon fully in distribution, and he credits the mutations for Nessie playing
unseen tournament teams about as well as seen ones. Under CTS he'd still rather encode base
stats, typing, abilities and a truncated movepool than a species ID.

**Here.** `transformer.py` gives the net a learned 32-d `species_emb` (line 164, used at 355 and
402) plus the *unmutated* Pokédex features, beside the R05 overridden stats. The net can memorize
species and treat our mutations as noise, which defeats their purpose.

**What to do.** Run the lying test on the current checkpoints: swap the species ID while keeping
everything else, and measure the value shift. If it moves, drop `species_emb` and the Pokédex
`species_feat` (keep the R05 stats), or apply dropout to them, or zero them in mutated battles.
Keep species only where CTS needs it as a key into a set prior, if at all. Check that the type
inputs reflect overridden types.

### 4. Fix the mutation recipe and grow the team pool

**What was said.** nessiedev's exact recipe (11-04): half of training games use ~1,000 human
teams with guessed spreads, "remixed"; the other half use Pokémon based on real ones with stats
multiplied by 1 + N(0, 1/20), typing changed with probability 5%, an illegal move 5% and an illegal
ability 5%. He avoids mutations under CTS, where impossible sets wreck set guessing. His regret: he
never included degenerate sets (Protect + Detect, two- or three-move sets, Swords Dance with
special attacks), so the net never learned that redundancy is bad, and his team search later
hill-climbed straight into "Protect + Detect Sylveon". MildThings also chopped and recombined
teams and up-sampled rare Pokémon (10-03, 10-08). Others (Shieldpoke, open-cover, Dogs,
batista) recommend explicit mixture ratios, a near-random slice, and bandit weighting of the pool.

**Here.** `teams.py` reproduces his numbers but not the mechanism. The full comparison is in
[discord/focus_nessiedev.md](discord/focus_nessiedev.md) ("Set mutations"); in short:
- the species is visible to the net (idea 3);
- `build_species_overrides_list` makes at most 32 mutated Pokédexes (`teams.py:859`), redrawn
  every 200 updates (`refresh_every`), where his read as fresh draws per game;
- synthetic VGC pools force set swaps off (`eff_swap = 0.0`, `teams.py:841`), which removes the
  illegal-move and illegal-ability exposure that is most of his recipe;
- `--mutate-frac` is allowed in CTS runs of `exit_distill`/`value_ft`, and the belief tracker and
  search never read the R05 overrides, so in mutated battles they filter on wrong base stats;
- the real pool has 20 teams, against his ~1,000;
- swaps fire at 8% per Pokémon rather than 5%, and items are mutated too (he didn't mention
  items);
- there are no degenerate sets and no team chopping.

**What to do.** Ask him whether 1/20 is the variance or the standard deviation (the variance
reading gives about ±22%, four times our σ = 0.05). Draw R05 variants per battle or use far more
than 32. Keep illegal move and ability swaps on in synthetic pools. Add a few percent of
deliberately degenerate sets. Turn set swaps off under CTS and keep R05 battles away from the
belief tracker. Grow the real pool well past 20 teams, with chopping and rare-Pokémon up-sampling.

### 5. Audit beliefs, sampled worlds and train/deploy parity

Several of the strongest bots found that their losses came from plumbing, not from the model.
- **Worlds that contradict what was seen.** sauce found that 8 of his last 35 CTS searches assumed
  things the game had already ruled out. batista found his search made bad assumptions about
  opponent sets on later turns and in team preview; fixing them made search "a lot better", and he
  went on to top the CTS ladders. Both bugs were found by an LLM reviewing the search code
  (11-10).
- **Realizability.** In self-play the true sets are known, so assert the tracker never gives the
  truth zero mass (pmariglia, 2024-08). Fuzz speed inference by wrapping every place the engine
  reads or compares speed and checking that the tracker attempts a deduction at each one
  (nessiedev, 11-07). Treat observed speed ties as 50/50, not a hard constraint (pre, 2023-01).
- **Hidden counters.** baskuit found sleep, confusion, Thrash, binding, Disable and Bide counters
  not re-randomized in his determinized worlds, and a sleep bug from a missing `!` (2024–2025).
- **Train/deploy parity.** heyo392's bot read its own EVs as 0 when deployed; batista fixed about
  five bugs where his OTS bot played "blindfolded"; Shieldpoke's went from stuck to rank 1 in
  about 30 games after fixing a usage prior that mixed formats. MildThings' live state tracker drifted from the real battle
  and threw about 1 game in 200; Fubwubs spent as long on state mirroring as on mechanics.
  batista and LordNimnim trained OTS without hiding the opponent's brought four.

**What to do.** Add tests that: no sampled world contradicts observed speed order, damage rolls or
revealed moves and items; the true world keeps non-zero mass in self-play; every hidden counter is
re-sampled per world; depth-2 nodes use the updated belief; one battle fed through the training
encoder and the Showdown-facing encoder (`showdown.py`) gives identical tensors; no hidden field
is non-zero in the observation. Our local server's `|ppkmirror|` path sidesteps protocol
reconstruction, but any public ladder play doesn't. Then do what several people did: have an LLM
review `search.py` and `belief.py` specifically for information leaks and stale beliefs.

### 6. Weight worlds by how likely the opponent's actual moves were

**What was said.** This came up independently across six years: weight each hypothesis about the
opponent's sets by P(observed action | that world), using your own policy net as the model
(basket's UEF-style particle filter, 2024; obi and open-cover, 2025-09; sirpopiel and MNZ, 11-16;
open-cover, 11-25). Damage and speed filtering capture physical evidence only; the choice of move
is evidence too (someone who doesn't Protect a lethal hit probably can't). Related CTS advice:
- **Joint, full-set priors.** pmariglia measured about +100 Elo from better set data, and
  independent per-slot sampling produces incoherent worlds (obi, Maxouille).
- **Match revealed Pokémon against public pastes**, the "cheat code" for VGC (Maxouille).
- **Solve doubles speed inference jointly as a linear program**, which also detects Choice Scarf
  (kman).
- **Keep a probability floor on rare devastating sets.**
- **Use hard constraints from actions:** two different moves rule out a Choice item; a status
  move rules out Assault Vest (pre's EPOké). Fixed-fraction HP changes such as Leftovers pin max
  HP (lighthouse64, 2022).

**Here.** `belief.py` filters on speed order and damage only.

**What to do.** Add an action-likelihood factor to world weights (one batched forward pass per
world per past turn). Seed worlds from full sets in the RC pool and known pastes rather than
independent marginals. Measure the gain against opponents whose teams are *outside* the prior
(pmariglia's warning, 2024-09), or the belief machinery can look better than it is. pre's question
from 2022 still applies: compare belief work against spending the same compute on more search.

### 7. Cheaper, sharper search

Ordered from cheap to expensive. DIRECTIONS.md direction 6 covers the outline; these are the
details from the logs.
1. **Prune ally-targeted moves with an exception list** (nessiedev, 11-24). Keep:
   - pivots with a live Pokémon in the back;
   - stat-lowering moves into a Contrary partner;
   - abilities that benefit from being hit (Stamina; Flash Fire plus a Fire move);
   - paralysis under Trick Room;
   - status moves when the opponent has a sleep move.

   He judges it catches over 95% of sensible cases; MildThings also skipped them until 2v2, except
   healing, draining and pivot moves. pmariglia's VGC fork of Foul Play drops single-target moves into the ally
   (except Pollen Puff, Decorate, multi-hit into Stamina, Rage Fist) and got an "insane" self-play
   win rate from the extra depth (2025-07). This shrinks K×K directly.
2. **Make the double oracle lazy on both sides.** Seed with the policy's top 3 (1 to 5 made little
   difference), and score each new candidate only against the other side's current support,
   never the full matrix. Supports are usually 5–15 options a side. Our screening grows the
   opponent's side only.
3. **Let search refine the policy, and explore every top-k joint action.** open-cover argues that
   a raw Nash of a noisy value matrix is fragile, and his MMD-style search (pulled toward the
   policy) beats policy alone about 2:1 in singles. Montana reports a small top-2/3 × top-2/3
   value-matrix search beats the policy about 60–40 in every doubles test. open-cover's first
   Bayes-Nash test lost 60–88 because not every joint action was explored. We already have PiKL;
   check λ and the coverage of top-k.
4. **Cache network evaluations.** Nessie's transposition table treats PP ≥ 4 as equal, stores the
   last move only when something can read it, and folds left/right mirror states; a "net
   equivalence" table hits about 40% of the time. Feature encoding plus inference is about 90%
   of his search time, so this and batching all K×K×worlds leaves into one forward pass are where
   the time is.
5. **Selective deepening by reach and entropy.** Expand leaves in one queue across all depths,
   ordered mostly by probability of being reached and then by the leaf's Bernoulli entropy. Leaves
   average depth about 1.6–2.5 on turn 1 and 3–6 at 2v2. "My search trick was worth a lot of Elo";
   naive full depth 2 is "~never worth it". This generalizes our endgame-only depth 2.
6. **Branch on chance instead of sampling seeds.** Nessie branches on secondary effects, misses,
   KO vs non-KO (non-KO uses the median roll), and crits when the crit changes damage by more
   than about 20–30% of the target's HP; every other roll is the median. Depth-1 values were
   within about 0.3% RMS of full enumeration, better than any other scheme of comparable cost he
   tried. Our K×K cells use sampled `fast,<hex>` seeds. **This needs an engine hook to force
   chance outcomes**, so it is a request to the engine supervisor, not something to build here.

Also: nessiedev tried MCTS hard and found it "far worse" than depth-1 matrix search at equal
compute in doubles (but see Debates). An endgame prover that keeps upper and lower bounds is
cheap to add once deepening exists; among proven wins, prefer the shortest or most natural line,
since his once found a bizarre bad-manners forced win.

### 8. Make light-search expert iteration the main training loop

**What was said.** In November most top VGC bots converged on expert iteration with very light
search, in training and play (chunk 16, idea 1). batista labels positions with a 1-turn search
over his top 5 moves × the opponent's top 3 (from an opponent-prediction head), always adding
the opponent's switches; the search must beat the bare net before ExIt starts. Dogs' Chimera 4
is now pure ExIt and about 3.6× more compute-efficient than his earlier PPO recipe. nessiedev's
version is heavier: both sides pick moves by depth-1 search, and each datapoint is reused 10–20
epochs (about 375k games topped the Bo3 ladder). His rule of thumb: short on capacity, use search
play; spare capacity and short on data, use policy play.

**Dissent.** Montana and HSahovic never saw search-ExIt beat equal-time plain PPO in doubles, and
HSahovic found his ExIt had been reading the wrong leaves. LordNimnim's ExIt from scratch stalled
around 44% against his old model. open-cover's singles ExIt reached only about 10% against his PPO
bot.

**What to do.** We have `exit_distill.py`. Prune its search to top-k own × top-k opponent from the
`opp` aux head, with switches forced in, so labels are cheap enough for every position, and A/B it
against equal-time PPO with the evaluation in idea 9. Use the solved Nash (or RM+ average) as the
policy target, not visit counts (baskuit).

### 9. Evaluation that can see a 1–2% change

Many "search hurts" reports in the logs turned out to be bugs that only a low-variance test could
catch (chunk 16, idea 3). The protocol people converged on:
- **Team-swapped, seed-paired games.** A plays B on seed s, then B plays A on the same seed with
  teams swapped. Use our common random numbers. Add SPRT stopping (pmariglia, pre).
- **Luck decomposition** (MildThings, 10-03 to 10-06). Split each game into preview judgement,
  opponent blunder (their action against our mix), our deviation, action and belief surprise,
  judgement (eval slippage), cell luck and intrinsic luck. Shao: "gonna steal that". In self-play,
  where both choices are known, it's "a good denoiser". Use it for gating, as nessiedev did.
- **Crosstabs and a panel**, not one number. Elo assumes transitivity, which Pokémon breaks.
  Tuning against one fixed benchmark drives every decision pure, since the best response to a
  flawed opponent is pure (nessiedev, 11-18). Keep a panel of old checkpoints, exploiters, Foul
  Play and heuristics.
- **Measure at the deployment time control**; fast self-play misleads (pmariglia). Compare
  search variants at equal wall-clock, not equal iterations (baskuit).
- **Beware early-stopped parallel evaluation**, which oversamples blowouts (baskuit, 2025-07).
- **External ladders.** vgc.bot (`https://vgc.bot/llms.txt`), pelle's bot ladder and pkmn.ai's
  Olympus Mons are the only places to measure against Nessie, MewsTruck and the rest. Entering one
  is your call.

### 10. PPO tricks that people measured

- **Advantage filtering** (Ataraxos, arXiv 2511.07312): drop low-|advantage| decisions from the
  policy-gradient term only; the value loss keeps them all. The paper reports about 2.5× less
  wall-clock per iteration; batista drops about half, open-cover keeps 25%. Add an off-switch if
  move variety collapses.
- **Winsorized advantages and bigger batches** (cryolite, 11-25 to 11-29): clipping extreme
  advantages "helps denoising a ton" and broke his plateau the same day. Many plateaus are noisy
  gradients: one more day past a "plateau" gave about +50 Elo.
- **EMA weights and damping** (Ataraxos, MMD): evaluate an EMA copy as an extra league member at
  almost no cost.
- **Nash-weighted weight merging** (MildThings, 10-06; Fusion-PSRO, arXiv 2405.21027): his
  policy-play generations cycled (B beat A 60%, C beat B 60%, A beat C 55%). Solving the
  checkpoints' win-rate matrix and averaging their *weights* in the Nash proportions gave a model
  that "reliably beat all of A, B, C, and was less exploitable". Needs checkpoints from one
  lineage. Our league already has the payoff matrix.
- **Muon with a steady high learning rate, cooling down only at the end** (batista, Dogs).

### 11. KataGo-style terminal aux targets, with a loss budget

**What was said.** Shao added heads predicting each Pokémon's final state (fainted or not, final
HP) and the final HP margin, after KataGo's ownership and score targets. A new model reached 50%
against his v1 checkpoint at 60M games instead of 800M, and stopped "trolling" won positions
(hitting its own partner at ≥ 0.99 win probability). sauce saw no effect. nessiedev's heads
include all future pairwise damage (who will ever hurt whom, which helps the horizon) and remaining
turns, about 30 heads in all, and he warns to **budget** aux losses on the trunk: "if you don't
budget then very bad things can happen". MissingNoZero warns the value loss can swamp a shared
trunk too.

**Here.** `auxiliary.py:40` has `opp`, `hp`, `faint`, `turns`, `weather` and `terrain`, all
next-turn except `turns`.

**What to do.** Add per-Pokémon terminal outcome and final HP margin, and a pairwise cumulative
damage head. Log each head's gradient norm on the trunk and cap them.

### 12. A critic, or a teacher, that sees both teams (CTS)

Give the value head the full state of both teams during training only, while the policy sees
only legal information (batista and cryolite, late November; batista heard Nessie trained this
way). It cuts advantage variance where hidden spreads and items add noise, and costs nothing at
inference. open-cover's variant distills from a perfect-information teacher, and gives the
student a Q head so search gets sim-free 1-ply payoffs. Our engine exposes `omniscient_state()`,
so the privileged input is cheap. Keep it strictly out of the actor and out of any ExIt target.

### 13. Treat team preview as its own problem

sauce found half his lost ladder games were already below 50% at team preview (chunk 12).
Bring four of six and lead two gives 90 options a side. Approaches from the logs:
- Nessie first searched the full 90×90 matrix with the main net. It then trained a separate
  preview net about 20× the main net's cost (it runs once a game). Its targets are the searched
  preview value and the equilibrium lead and reserve mix. It scores preview in 1.5 ms and matches
  search to about 95% R² (KL 0.0044). The net also became his teambuilding engine.
- Braindean fills each cell from 100+ rollout games per lead pairing and gets much flatter mixes
  (top option ~10% against Nessie's 30–40%). nessiedev says his net undervalues hidden information,
  which concentrates the mix.
- Equivalent orderings collapse to {lead pair, back pair} (pre).

**Here.** `search_preview` exists but is off by default (`search.py:180`). Turn it on and compare
against the pairwise head's choices on a fixed set of matchups; if it helps, distill it into the
head.

### 14. Start games from mid-game and rare positions

nessiedev started half his early "games" from 3v3, 3v2 or 2v2 with random field, status and
boosts ("gets you off the ground faster"), and seeded Perish Song games with counters at 1 or 2
until "it learned to play perish well from both sides". His advice: don't force the bot to click
the move and train on the decisions before it. LordNimnim and Spreek start episodes from replay
positions and from positions in lost games. batista found rare multi-turn plans (Perish trap,
Trick Room) need help to be learned at all. `--midgame-frac` restarts our own games midway by
replaying them. `Env.from_state` builds made-up positions, but nothing loads one into a single
`VecEnv` slot; that's a request to the engine supervisor.

### 15. Carry what was revealed across a Bo3

Ostro and batista keep revealed sets, items and spreads across games of a set, and some keep a
per-opponent posterior across matches. Nessie adapts nothing between games except spread
knowledge. At minimum, feed games 2 and 3 the spreads, items and moves revealed in game 1.

## What we already do that the logs endorse

- **A per-world opponent strategy in the Bayesian Nash solve.** open-cover spent months arguing
  this is the main correctness point for determinized search. `search.py` already gives the
  opponent a strategy per world.
- **Playing the RM+ average strategy, not the last iterate** (`search.py:294`), and a probability
  floor before sampling (`min_prob`). Both were flagged in the logs as easy to get
  wrong (chunks 11 and 15).
- **Sampling from the mixed strategy** rather than taking the argmax. About a third of Nessie's
  decisions are pure, and mixed ones average about 1 nat of entropy; support sizes 1–9 cover
  33/14/18/16/10.5/5/2/0.5/0.1% of decisions. That's a sanity check for our RM+ outputs.
- **Matrix solving over bandit MCTS** in doubles (baskuit's alpha-beta results, nessiedev's MCTS
  tests).
- **A three-way value target** (search value, TD, result) in `exit_distill.py`, the same blend as
  Nessie's.
- **An opponent-action head, a turns head and a pairwise action head.** Jaxcalibur, Nessie and
  Shao all use versions of these.
- **Nessie-style mutations**, though see ideas 3 and 4.

## Negative results and pitfalls

- **MCTS in doubles.** nessiedev: at equal compute, far worse than depth-1 matrix search. Rollouts
  to replace or extend the value net gave tiny gains.
- **Monotonicity losses.** Teaching "fewer moves can't help" with paired losses fixed the symptom
  but raised BCE and cost two passes per example (nessiedev). Add degenerate sets to the data
  instead.
- **Hill-climbing teams finds the evaluator's errors.** Overnight hill-climbing produced 20 teams
  Nessie rated 58–42 over the originals; half were nonsense. Feed any searched teams back into
  self-play. The evaluator has to be strong, too: scoring sets with a random-move bot pushed
  Scaevolus's optimizer toward plain attacking sets (2022-07).
- **A weak policy prior hurts search.** PUCT and policy-noise Exp3 lost for baskuit. Check the
  prior's quality before raising PiKL's weight.
- **Luck-adjusted CE labels with many epochs diverge.**
- **Full depth-2 search is "~never worth it"**; deepen selectively.
- **Fast evaluators.** NNUE-style speed-for-accuracy trades are bad in fast-branching chance
  games: 20× faster evaluation buys about half a ply (nessiedev).
- **LLM agents** have poor research taste for training changes: they over-read 15-minute runs and
  make silent changes (a hidden 5% random-action rate in nessiedev's Gen 1 starter). Specify the
  bar explicitly and restart context-rotted sessions.
- **One benchmark** (see idea 9): best responses go pure.

## Debates

- **Does test-time search help in VGC?** For: Montana (about 60–40 over policy in every doubles
  test), Nessie, batista's ladder results. Against: MNZ and HSahovic often saw search hurt, though
  many of those cases were later traced to bugs. batista found MCTS beat his old one-ply search
  (late October), against nessiedev's result.
- **Big data vs value plus search.** "Most people have found most success with the big-data
  no-search approach. I found more success with search" (nessiedev). Dogs and batista now favour
  light ExIt.
- **Net size.** nessiedev thinks "everyone undershot" and a 50M model would win. sauce and Shao
  found small nets enough at current game counts; Dogs measured 2.1M → 18M as about +30 Elo.
- **Wide vs deep.** sauce says most people found wider beats deeper for VGC (11-26), which bears on
  the Looped Entity Transformer: worth an equal-FLOPs ablation of loop count against width.
  nessiedev expects register tokens to help deeper models.
- **Exploitation.** Nessie plays pure Nash and never exploits; MildThings estimates contempt would
  add about 5% win rate against humans. He called Fubwubs' PiKL opponent prior "a step towards
  exploitive play", which applies to our PiKL anchor too. Shao and open-cover suggest exploiting
  only inside the near-zero-regret support.

## nessiedev in brief

Pure-maths degree, former semi-professional poker player, once topped the Gen 5 RU ladder, a
former colleague of KataGo's author, and he names KataGo as Nessie's main inspiration. Nessie is a
value-plus-search bot for OTS Reg M-C: about 1.5M parameters, about 375k self-play games
on an M4 Mac Mini plus about $120 of cloud, a lazy double-oracle search at about 10k network calls
a second on one core. It topped the Showdown Bo3 ladder (peak about 78% GXE) and vgc.bot's OTS
Random ladder. He has since worked on CTS (belief heads on public and private trunks), Gen 1, and
teambuilding. His view is that the top bots are already superhuman pilots, but "I've yet to see
even 'good' teambuilding". The full profiles are in
[discord/focus_MildThings.md](discord/focus_MildThings.md) and
[discord/focus_nessiedev.md](discord/focus_nessiedev.md).

**Questions worth asking him**, merged from both profiles:
1. In "stats × (1 + N(0, 1/20))", is 1/20 the variance or the standard deviation? Fresh per game,
   per Pokémon? What did "remixing" the ~1,000 teams involve?
2. With no species feature, how does the net represent Megas and forme-locked mechanics?
3. Did the policy-play/search-play flag get tried, and is the 1:1.17 compression stable enough
   for a single scalar correction?
4. What exactly are the value targets and their weights, and how many epochs per datapoint?
5. What is the exact deepening priority, and how is time split between the root matrix and
   deepening?
6. How are the aux losses budgeted, and which of the ~30 heads mattered most?
7. For CTS, which belief design won: hard deductions or learned history?
8. Did adding degenerate sets fix the teambuilding blind spots?

## Key resources

- Nessie's Smogon thread:
  https://www.smogon.com/forums/threads/nessie123-an-ots-vgc-bot-that-topped-the-reg-m-c-bo3-ladder.3789213/
- KataGo, "Accelerating Self-Play Learning in Go": https://arxiv.org/abs/1902.10565
- Fusion-PSRO (Nash weight merging): https://arxiv.org/abs/2405.21027
- HL-Gauss value loss: https://arxiv.org/abs/2403.03950
- Ataraxos (advantage filtering, damping): https://arxiv.org/abs/2511.07312,
  https://github.com/AtaraxosAI/stratego
- PiKL (human-regularized search): https://www.mit.edu/~gfarina/2022/human_like_pikl_icml22/human_like_pikl_icml22.pdf
- Trick Room website (Braindean's matchup analyzer):
  https://www.smogon.com/forums/threads/trick-room-website-a-matchup-analyzer-and-more-to-come.3789736/
- vgc.bot arena instructions and bulk archives: https://vgc.bot/llms.txt, https://vgc.bot/api/archives
- lrsnash bimatrix solver speeds: https://github.com/pokemon-labs/lrsnash/blob/rewrite/PERFORMANCE.md
- A forced-win endgame test position (turn 17):
  https://replay.pokemonshowdown.com/gen9championsvgc2026regmcbo3-2694910618

## Appendix: what each period covered

The detailed notes for each period are in [discord/](discord/) as `chunk_NN.md`.

| Notes | Dates | Main threads |
|---|---|---|
| chunk_01 | 2020-10 to 2022-08 | pre's `@pkmn` libraries and Zig engine devlog; Scaevolus's 1v1 matchup simulations; hard item constraints from actions |
| chunk_02 | 2022-08 to 2023-03 | pre's Zig engine; randbats set statistics; role-mixture set priors; Technical Machine's search |
| chunk_03 | 2023-03 to 2023-05 | pre's Gen 1 engine and lockstep tests; baskuit on simultaneous-move MCTS, Nash solvers, chance enumeration |
| chunk_04 | 2023-05 to 2023-09 | the pkmn engine's chance "transitions"; EPOké set inference; baskuit's Surskit/Pinyon search library |
| chunk_05 | 2023-09 to 2023-11 | pkmn.ai set up; baskuit's AlphaZero pipeline; spectator search; leaderboard rules with team swaps |
| chunk_06 | 2023-11 to 2024-01 | an exact RBY 1v1 tablebase to validate search; rating methodology; obi's opponent-prediction Brier scores |
| chunk_07 | 2024-01 to 2024-02 | pkmn.ai write-ups and baselines; simultaneous-move alpha-beta beats Exp3 MCTS; set priors worth ~+100 Elo |
| chunk_08 | 2024-02 to 2024-08 | Foul Play's move to MCTS; reverse damage calcs; kman's doubles speed LP; the Wang thesis |
| chunk_09 | 2024-08 to 2024-10 | belief realizability tests; action-likelihood world weighting; Olympus Mons design |
| chunk_10 | 2024-10 to 2025-09 | baskuit's oak; Foul Play's VGC fork (low-70s GXE); hidden-counter audits; luck-adjusted evaluation |
| chunk_11 | 2025-09 to 2026-06 | per-world Bayes-Nash vs averaged visits; Oak's RL loop hygiene; mirror searches; protocol desyncs |
| chunk_12 | 2026-06 to 2026-10-13 | Jaxcalibur; the Champions VGC bot wave (mikumiku, Nessie); Nessie's design explained |
| chunk_13 | 2026-10-14 to 10-27 | Nessie's search and preview net; Ataraxos tricks; team pools; model size |
| chunk_14 | 2026-10-28 to 11-03 | training on search-played games; KataGo terminal aux targets; team-specific fine-tunes |
| chunk_15 | 2026-11-04 to 11-10 | value-head losses; CTS inference; train/deploy parity; LLM reviews finding search bugs |
| chunk_16 | 2026-11-11 to 11-24 | light-search ExIt; why search often hurts; low-variance evaluation; Olympus Mons launch |
| chunk_17 | 2026-11-25 to 12-07 | search refining the prior; omniscient critic; plateau-breaking; Reg M-D and team search |
