# MildThings

**Identity:** MildThings is the author of **Nessie** (Showdown account `nessie123`). They confirmed
it at 2026-10-11 20:41: "@nessiedev is me", and said they would post from the **nessiedev** account
from then on. So this file covers the nessiedev person's messages from 2026-10-02 to 2026-10-11.
It complements `docs/DIRECTIONS.md`, which was built from the Smogon thread plus Discord remarks
relayed second-hand. Points marked **(new vs DIRECTIONS)** aren't in that document.

## Who they are and what they're building

**Background.** Based in Europe. A former colleague of lightvector (the KataGo author; 10-08), and
names the 2019 KataGo paper as Nessie's main inspiration. Knows poker solver and bot-detection
culture well and reasons about Pokémon in those terms. Uses Opus 5.5 most, plus a bit of Sol 6.1,
and Astra for "really delicate stuff" (10-08). Jaxcalibur's result is what got them to start a bot.
It showed the task was "within reach and very likely to fall in the next ~3 months", but Nessie's
design isn't related to Jaxcalibur's (10-03).

**Format.** Pokémon Champions doubles, Regulation M-C, **open team sheets**. It's trained for OTS,
and Bo1 vs Bo3 "doesn't really matter". They worked on full information, and said Nessie would be
"too hard to adapt… to CTS" (10-04). Nessie can play any team, including Pokémon that don't exist
(e.g. a Grass-type Sneasler). It covers only items, abilities and moves that exist in Champions, but
"could be relatively easily extended and fine-tuned" as more become legal (10-03).

**Engine.**
- Their own simulator in **Rust**, chosen for "good performance and decent guarantees of
  correctness".
- Fuzzed against Showdown's implementation, pulled in early September 2026.
- They reimplemented Showdown's Champions in "like a week, with AI". Along the way it flagged 5-10
  likely Showdown bugs, which they guess are about 80% real bugs and 20% faithfully copied quirks of
  the cartridge (10-09).
- Philosophy: match their best guess of the cartridge, not Showdown. They kept "some tiny
  divergences" (10-03), whereas Shao (mikumiku) emulated Showdown 1:1.
- Examples of suspected Showdown quirks:
  - A King's Rock holder using Pollen Puff on its ally can flinch it.
  - A Fire-type spread move into a Flash Fire user skips the accuracy check on the Flash Fire
    user's ally.
  - Metal Burst and Comeuppance can deal half-integer damage to a Substitute, so a Substitute can
    have fractional HP (10-02, 10-03, 10-09).
- A position is about 750 bytes, with booleans bit-packed.
- Deepest searches use about 1 GB of memory.
- A search visualiser runs as a WASM bundle in the browser, even on a phone (10-03).

**Network.**
- About **1.5M parameters** (10-04). Smaller nets were clearly worse. Larger ones were "not clearly
  better on the data sizes I was working with". They "did some nice tricks with network structure
  that help it learn better", but didn't say what.
- Input encoding: one-hots for abilities, moves and items, plus semantic features alongside them.
  The species/forme one-hot was **removed** because of the memorization test in idea 8 (10-06)
  **(new vs DIRECTIONS)**.
- **Policy head** runs in parallel: a distribution per slot, then an interaction term, giving a
  distribution over joint actions (10-04) **(new vs DIRECTIONS)**. It's "very weak": "My net
  basically can't play w/o search" (10-06).
- **Value head** has three targets: the search value, the final result, and an exponentially
  weighted mean (EWM) of the static eval over future turns (10-03).
- **Auxiliary heads**: many. Light A/Bs suggested they help, but none was ablated individually. They
  were also chosen for interpretability (10-03).
- The "net mostly evaluates positions, doesn't play moves"; moves come from search over the value.

**Training.**
- About **400k battles**, with self-play moves chosen by search (10-04: "i trained on 400k battles
  lol"; the Smogon post says about 375k).
- Used vast.ai, but "most my spend was CPU" (10-04).
- **Teams:** open team sheets bulk-downloaded from Regionals, with EVs imputed crudely; "basically
  anything works" (10-08).
- **Diversity measures:**
  - Half of games perturb base stats by ×N(1, 0.05) and randomly change a small fraction of types,
    abilities, moves and items.
  - Teams are randomly chopped and mixed **(new)**.
  - Rare Pokémon are up-sampled **(new)**.
  - Their motive: fear of being "narrowly good on a small set of meta teams" (10-03, 10-08).
- The last few training rounds took Nessie from about 1400 to about 1600 on the ladder "right
  away". That's partly why its GXE/Glicko looked unimpressive (10-11).
- Separately, they experimented with policy-play training. It produced exploitation cycles and the
  Nash weight-merging trick (idea 7), but none of it is in the shipped Nessie (10-06).

**Search** (most of this is in DIRECTIONS; new details are marked):
- About 10,000 net calls per second on **one thread, one core of an M4 Mac Mini**, with no GPU
  (10-03).
- A lazy double oracle seeded with the **top 3** policy moves per side. Seeding with 1 to 5 "didn't
  seem to matter much" **(new)**.
- Ally-targeting choices are pruned except useful cases. Every legal choice is checked only at 2v2.
- Chance branching:
  - secondary effects and misses
  - KO and non-KO branches for any attack that can KO; the non-KO branch uses the median non-KO
    roll
  - a crit branch when the crit changes damage by more than 30% of the target's HP
  - otherwise the median roll, rounded up (often roll 9)
- Leaves average depth about 1.6 on turn 1, and 3-5 at 3v3 or 2v2.
- **Team preview** evaluates all **90×90** options instead of the lazy double oracle. Deepening and
  matrix solving are otherwise the same **(new)**.
- The matrix is solved with **discounted CFR**, but "it doesn't matter what algo", since solving is
  far under 1% of search time **(new)**. Feature encoding plus inference take about 90%;
  mechanics and bookkeeping about 9%, rising at 3v2 and below.
- It plays by sampling from its estimate of the Nash equilibrium. There's no opponent modelling.
- Ladder timing: about 30 s on early turns. Courtesy rules make it play faster at a win chance
  above 92% or below 8%, or when the best move is pure and more than 5% better than the next.
- There's a separate **endgame prover** with a 4 s budget, and regular search has a 5 s courtesy
  cap when the eval is extreme (see idea 11) **(new)**.

**Results.**
- **10-03:** 50-13 in series and 108-42 in games from challenges. Its own breakdown of those games:
  - opponents gave it about 50 extra wins by playing off-equilibrium
  - opponents won about 18 extra through better evaluation or better use of hidden information
  - Nessie was about 3 wins lucky
  - the average matchup at preview was even (49.5-50.5)
- **10-04:** an 821-380 game record, 441 more half-wins than coin flips would give.
- **10-06:** 1,250-586 in games (68%) and 612-194 in sets (about 76.5%). Many of the losses came when
  it rolled a weak team (e.g. Scovillain).
- **Opponent records:** excluding 1-0s, only 5 players had a positive series score (10-04). By
  10-06, only a 6-4 player and a 2-0 player were two sets up.
- **Cheese loss:** it lost 2-0 to Minimize/Acupressure Overqwil with Psych Up partners. In their
  view, Nessie's team had no counterplay.
- **Team pool:** "deliberately not-super-strong", and normally slightly behind at preview (10-11).
- **How mixed its play is** (10-03): about 31% of decisions are pure, and the mean entropy when
  mixed is about 1 nat. Share of decisions by support size (actions with p ≥ 1%):

  | Support size | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9+ |
  |---|---|---|---|---|---|---|---|---|---|
  | Share | 33.2% | 13.9% | 18.4% | 16.1% | 10.5% | 5.2% | 2.1% | 0.5% | 0.1% |
- **Accuracy:** depth-1 search values were within about **0.3% RMS** of a full enumeration over
  every damage roll. That beat every other branching scheme of comparable cost they tried (10-04)
  **(new)**.

**Progress over time.**
- Published 2026-10-03, a few days earlier than planned. The `nessie123` account was meant as a
  burner for experiments until it went on a streak.
- No changes after about Friday, 2026-10-02 (10-04).
- **10-06 to 10-10:** arranged a match against Shao's mikumiku:
  - 30 teams, 15 from each side
  - each team played once by each side, in random order, Bo3
  - set wins decide, then game score, then a tiebreaker
  - three simultaneous lobbies, one M4 core per match
  - each bot runs its normal ladder settings
  - by 10-10 MildThings had 15 teams ready, with the match planned for that weekend
- **10-11:** discovered that the **live player's reconstructed state** sometimes drifted from the
  true battle state. Core mechanics had been fuzzed but the state tracker hadn't. They estimate it
  threw about 1 game in 200, and began fixing it.
- Plans:
  - work "another month or two… at most", then hand off
  - open-source the analysis tool after Reg M-C ends
  - hook Nessie up to pelle's bot ladder (10-11)

## Ideas and techniques

### 1. A value net trained on policy-play is miscalibrated for search-play: add a "who continues this game" flag
- **Who / when:** MildThings, 2026-10-04 and 2026-10-06
- **Idea:**
  - Policy-play is weaker than search-play, so outcomes under policy-play drift toward the
    disadvantaged side. A position search-play wins 95-5 scores about 92-8 under policy-play, and
    90-10 becomes about 87-13. That's a logit conversion ratio of about 1:1.17 outside the tails.
  - A value head trained on policy-play games therefore misvalues positions for search.
  - Their best policy-play had about **1% regret per move** against search value, which loses a
    match **41.5-58.5**.
  - Training the net for better policy-play made it "much better at valuing the game under
    policy-play, but much worse at valuing it under search play".
  - Proposed fix (their "most promising loose end"): add an input feature saying whether the rest
    of the game is played by policy or by search. Then train on millions of cheap policy-play games
    plus a few hundred thousand search-play games.
- **Evidence:** measured calibration gap; the policy-trained net was dropped because search-play got
  worse. The flag fix is untested.
- **Fit for ppokemon-rl:** extends `value_ft.py`/`exit_distill.py`. This is our exact situation:
  PPO (policy-play) trains the value head that `MatrixSearcher` then uses. Check vcal curves for a
  ~1.17 logit compression. A play-mode flag, or a search-play value fine-tune, is cheap. Impact H;
  effort M.
- **Links:** none

### 2. Value targets: blend the search value, the final result, and an EWM of future static evals
- **Who / when:** MildThings, 2026-10-03
- **Idea:** The value head learns from three targets: (a) the search's value of the position, (b)
  the final game result, and (c) an exponentially weighted mean of the static evaluation over
  future turns (KataGo-style). Weights and decay weren't stated.
- **Evidence:** It's part of the shipped Nessie; not ablated.
- **Fit for ppokemon-rl:** already has. `exit_distill.py` builds
  `v_target = w_search·v_search + w_td·TD(λ=0.8) + w_z·z`, the same three-way blend. Possible tweak:
  compute the TD/EWM term from static evals of later positions rather than search values. Impact M;
  effort L.
- **Links:** KataGo paper <https://arxiv.org/abs/1902.10565>

### 3. Chance branching with median rolls instead of random seeds
- **Who / when:** MildThings, 2026-10-03 and 2026-10-04
- **Idea:**
  - Inside each matrix cell, branch only on the chance events that matter, each with its exact
    probability: secondary effects, misses, KO vs non-KO (non-KO takes the median non-KO roll), and
    crit vs non-crit when the difference exceeds 30% of the target's HP.
  - Every other roll is the median, rounded up.
  - The cell value is the probability-weighted sum of its leaves.
- **Evidence:** about **0.3% RMS** against full enumeration of all damage rolls at depth 1. That beat
  every other branching scheme of comparable cost they tried (10-04). It also lets the endgame reach
  exact terminal values.
- **Fit for ppokemon-rl:** new. We use reseeded `fast,<hex>` seeds with common random numbers, which
  is noisier per evaluation. It needs an engine feature to force chance outcomes, so it would be a
  request to the engine supervisor; we don't edit the engine. Impact H (exact, low-variance cells
  with fewer net calls); effort H.
- **Links:** none

### 4. Spend effort on the network, not the search: the search is cheap and the net dominates
- **Who / when:** MildThings, 2026-10-03, 2026-10-04 and 2026-10-05
- **Idea:**
  - With selective deepening, the tree branches so fast that "better network is by far the more
    important half".
  - About 90% of search time is feature encoding plus inference, so optimize encoding and batching.
    The solver costs nothing.
  - Against mikumiku: "if you use search like mine and your hardware can do 10,000 evals/s, you're
    probably just playing with a better net and nessie is cooked long term". Against MCTS-style
    search, "I have a chance".
- **Evidence:** search-time profile; their own judgment.
- **Fit for ppokemon-rl:** extends `search.py`. Profile how much of our search goes to
  `observe_env_structured` and encoding versus the forward pass and env stepping, and favour value
  quality (vcal, distillation) over more RM+ iterations. Impact M; effort L.
- **Links:** none

### 5. Lazy double oracle seeded by policy top-k; new candidates scored only against the support
- **Who / when:** MildThings, 2026-10-03 and 2026-10-08
- **Idea:**
  - Seed each side with the policy head's top 3 joint actions (1 to 5 made little difference) and
    solve that small square.
  - Its equilibrium support is often smaller than the square. Each new candidate is evaluated only
    against the other side's support, never the full matrix ("too wasteful").
  - Ally-targeting choices are skipped until 2v2, except ones that can pay off: abilities that
    benefit from the hit, healing moves, draining moves, and pivots (so a pivot can't fail).
- **Evidence:** It's the shipped search. The example screenshot had a large support on both sides
  (10-08).
- **Fit for ppokemon-rl:** partly has. `MatrixSearcher` builds fixed K×K matrices with
  double-oracle screening of opponent candidates. Two cheap extensions: grow our own side lazily
  too, and add the ally-target pruning rules to candidate selection. Impact M; effort L-M.
- **Links:** search screenshot <https://cdn.discordapp.com/attachments/689316506265321535/1557684927829508188/image.png>

### 6. Selective deepening: "my search trick was worth a lot of Elo"
- **Who / when:** MildThings, 2026-10-03 and 2026-10-04
- **Idea:** Deepen the leaves that matter. On turn 1 leaves average depth about 1.6; at 3v3 or 2v2,
  3-5. Regular search has no depth limit, only time caps. The deepening priority (about
  P(reach)² × leaf-eval entropy) is in the Smogon post and DIRECTIONS.
- **Evidence:** It "made the endgame much, much stronger". No number given.
- **Fit for ppokemon-rl:** extends our selective depth-2 endgames. Generalize to a priority-driven,
  unbounded-depth expansion. Impact H in endgames; effort M-H.
- **Links:** none

### 7. Nash-weighted weight averaging to break exploitation cycles (Fusion-PSRO)
- **Who / when:** MildThings, 2026-10-06
- **Idea:**
  - Successive policy-play generations formed a cycle: B beat A 60% (B trained on A-vs-A data), C
    beat B 60%, but A beat C 55%.
  - Fix: build the pairwise win-rate matrix among the checkpoints, solve it as a matrix game, and
    form model D as the **linear combination of A, B and C's weights** in their Nash-mix proportions.
  - D "reliably beat all of A, B, C, and was less exploitable".
  - They reinvented this independently; it's documented as Fusion-PSRO (Nash Policy Fusion), 2024.
- **Evidence:** worked in their policy-play experiments. Screenshots shared; not in shipped Nessie.
- **Fit for ppokemon-rl:** extends `league.py`/`tournament.py`. We already run round-robins, so add
  a Nash solve over the payoff matrix, average the weights, and test against the members. It needs
  checkpoints from one lineage, since linear merging needs shared initialization. Impact M; effort
  L.
- **Links:** <https://arxiv.org/pdf/2405.21027> (Fusion-PSRO: Nash Policy Fusion for Policy Space
  Response Oracles, Lian et al.); screenshots <https://cdn.discordapp.com/attachments/689316506265321535/1557144620889018489/image.png>,
  <https://cdn.discordapp.com/attachments/689316506265321535/1557144622390837359/image.png>,
  <https://cdn.discordapp.com/attachments/689316506265321535/1557144623531696178/image.png>

### 8. Drop species identity embeddings; test memorization by "lying" to the model
- **Who / when:** MildThings, 2026-10-06
- **Idea:**
  - Feed a Farigiraf's exact stats, ability, item and typing but label it Oranguru. The eval moved
    about **0.05 logits** against that team, so the net had memorized "Oranguru weak, Farigiraf
    strong" instead of learning from the features that matter. They removed the species one-hot.
  - Ability, move and item one-hots stay, since some effects are truly unique, but each comes with
    semantic features.
  - Under CTS, species matters as a key into a distribution of possible sets. Even then they'd
    rather encode base stats, typing, abilities and a (truncated) movepool.
  - Rationale: a small-data approach needs real generalization, and generalizing makes fine-tuning
    for new regulations easy.
- **Evidence:** the swap test above. open-cover tried both species one-hots and species-agnostic
  embeddings and saw no difference (untested rigorously).
- **Fit for ppokemon-rl:** directly relevant. `transformer.py` has a learned 32-d `species_emb` next
  to `species_feat`. Run the swap test on our net. If the eval shifts, drop or dropout
  `species_emb`, or keep it only for CTS belief keys. Impact M; effort L.
- **Links:** none

### 9. Diversity in training teams beyond mutations: chop and mix teams, up-sample rare Pokémon
- **Who / when:** MildThings, 2026-10-03 and 2026-10-08
- **Idea:**
  - Half of games perturb base stats by ×N(1, 0.05) and change a few types, abilities, moves and
    items, for "smoother sampling" and generalization over memorization. Their examples: all base
    stats ±5-10%, or a Water-type Rillaboom.
  - Also randomly chop and recombine teams, and up-sample rare Pokémon.
  - Source teams: Regional OTS dumps with crudely imputed EVs.
- **Evidence:** credited for sample efficiency; not ablated.
- **Fit for ppokemon-rl:** mutations already exist (`teams.py`, R05 `species_overrides`). New:
  team chopping/recombination and rarity-weighted sampling in `build_team_pool`. Impact M; effort
  L.
- **Links:** none

### 10. Split game results into skill and luck terms
- **Who / when:** MildThings, 2026-10-03, 2026-10-04 and 2026-10-06
- **Idea:** Break each game into terms:
  - **Preview judgement** (essentially the lead choice).
  - **Opponent blunder:** the opponent's off-equilibrium loss, scoring their revealed move against
    our mix.
  - **Our deviation:** should be about zero.
  - **Action surprise** and **belief surprise:** wrong guesses about back Pokémon or spreads.
  - **Judgement:** eval slippage after arriving in a position. It should run against us, since we
    arrive more often in positions we overvalue.
  - **Cell luck:** the cell's value minus the value of the opponent's row weighted by our mix, i.e.
    their luck against our sampled action.
  - **Intrinsic luck:** the static value of the resulting position minus the cell's value, i.e.
    chance events.

  When the opponent's action is never revealed (e.g. they flinch to Fake Out), assume a choice
  flattering to them. In self-play, where both sides' choices are known, it's "a good denoiser".
  They also report per-opponent "weighted luck" in sets.
- **Evidence:** applied to 821-380 and 1,250-586 records. Shao: "such a great idea… gonna steal
  that".
- **Fit for ppokemon-rl:** new. Add it to `arena`/`tournament` as a variance-reduced score in the
  spirit of AIVAT. Subtracting cell and intrinsic luck from outcomes in A/B matches between our
  searchers or checkpoints would cut the games needed per Elo comparison. Impact M-H; effort M.
- **Links:** screenshots <https://cdn.discordapp.com/attachments/689316506265321535/1556425949929803847/image.png>,
  <https://cdn.discordapp.com/attachments/689316506265321535/1556843218635849758/image.png>

### 11. Endgame prover with bound certificates
- **Who / when:** MildThings, 2026-10-04 and 2026-10-08
- **Idea:**
  - A separate solver evaluates no non-terminal leaves with the net. It expands to game-over states
    and assigns non-terminal nodes upper and lower bounds by solving matrices whose children are
    terminal or already bounded.
  - Chance nodes branch exactly, with true probabilities.
  - Move ordering is crude. The cap is about 20 moves or 1M nodes, and it gets a 4 s budget.
  - Regular search's better ordering usually finds natural lines first.
- **Evidence:** "endgames are more or less solved" (10-02). Pitfall: on turn 17 of a ladder game it
  played a bizarre "forced win" bad-manners line instead of the natural Matcha Gotcha line,
  probably because the prover found the chance-free proof first.
- **Fit for ppokemon-rl:** extends our depth-2 endgames. Bounds let search stop early and give exact
  value targets for training. Among proven wins, prefer the shortest or most natural line. Impact M;
  effort M-H.
- **Links:** <https://replay.pokemonshowdown.com/gen9championsvgc2026regmcbo3-2694910618>

### 12. Search at team preview over all 90×90 choices
- **Who / when:** MildThings, 2026-10-03
- **Idea:** Preview uses the same deepening and matrix solving as later turns, but enumerates all
  90×90 bring/lead options instead of the lazy oracle.
- **Evidence:** it's the shipped behaviour; their luck breakdown treats preview judgement as a
  separate skill term.
- **Fit for ppokemon-rl:** we have `search_preview` (off by default; preview trusts the policy). Test
  turning it on, possibly with a cheaper full enumeration of 90×90 using the value net at the
  post-preview state. Impact M; effort L-M.
- **Links:** none

### 13. Parallel policy head: per-slot distributions plus an interaction term
- **Who / when:** MildThings, 2026-10-04
- **Idea:** One distribution per active slot, then an interaction term, giving a joint distribution.
  It's used only to propose search candidates. They were surprised by Shao's sequential version
  (slot 1, then slot 2 conditioned on it) and asked whether it is run in both orders.
- **Evidence:** the policy head is weak on its own; it doesn't need to be strong.
- **Fit for ppokemon-rl:** already has (pairwise head). Impact L.
- **Links:** none

### 14. Courtesy and time-management rules
- **Who / when:** MildThings, 2026-10-03 and 2026-10-08
- **Idea:** Think longest on early turns (about 30 s). Move fast when the win chance is above 92% or
  below 8%, or the best move is pure and more than 5% better than the second. Cap the endgame prover
  at 4 s, and regular search at 5 s when the eval is extreme.
- **Evidence:** ladder practice.
- **Fit for ppokemon-rl:** extends play-time search, and would also save compute when generating
  search self-play data for exit distillation. Impact L-M; effort L.
- **Links:** none

### 15. Equilibrium-size numbers as a sanity benchmark
- **Who / when:** MildThings, 2026-10-03
- **Idea:** About 31% of decisions are pure. Mixed ones average about 1 nat of entropy. Support
  shares are 33/14/18/16/10.5/5/2/0.5/0.1% for sizes 1-9+, so K of about 8 per side covers almost
  everything.
- **Evidence:** Nessie's own decisions.
- **Fit for ppokemon-rl:** a reference for our RM+ outputs. If our supports are much wider, the
  values may be too noisy (CRN, seeds). Impact L; effort L.
- **Links:** none

### 16. Diagnostic: KL divergence from static eval to depth-1 search value
- **Who / when:** MildThings, 2026-10-05, to Shao
- **Idea:** When deeper search keeps converging to depth-1 solutions, measure how far depth-1 search
  moves the static eval (the KL divergence). This shows whether search adds information or the net
  already captures it. Getting "stuck at depth 1" usually indicates a bug.
- **Evidence:** advice only.
- **Fit for ppokemon-rl:** add it to `ppk-vcal` or search logging next to raw_value. Impact L-M;
  effort L.
- **Links:** none

### 17. Contempt: entropy-aware choice among equal-value moves
- **Who / when:** MildThings, 2026-10-09
- **Idea:**
  - In equilibrium, every in-support move has the same EV but leaves a different next-state
    entropy, −p·log p − q·log q.
  - Strong humans avoid entropy-collapsing choices, especially when ahead. This is the chess
    engine's "contempt", and matches MDB's remark that bots "go for reads when they're ahead". Their
    data supports it across many good players.
  - A pure-Nash bot will press a 0.51 button over a 0.50 game, but a stronger player can score more
    by prolonging the game.
- **Evidence:** they estimate Nessie "would gain like 5% winrate" against humans with contempt;
  not implemented.
- **Fit for ppokemon-rl:** new, and only for play against weaker opponents or humans. Never use it
  in self-play targets. Tie-break or regularize the RM+ solution toward high-entropy successors.
  Impact M against humans; effort M.
- **Links:** none

### 18. Population tendencies are exploitable, but they chose pure Nash
- **Who / when:** MildThings, 2026-10-06 and 2026-10-09
- **Idea:** Their data shows "big stuff to exploit populations on". Over-protecting and
  under-switching affect weak and strong players alike; the main difference between them is blunder
  rate. Nessie does no opponent modelling.
- **Evidence:** ladder-data analysis; not exploited.
- **Fit for ppokemon-rl:** relates to the PiKL prior. A human-population opponent prior in search
  would exploit these tendencies. Optional. Impact L-M; effort M.
- **Links:** none

### 19. Fuzz the live player's state reconstruction, not just the engine
- **Who / when:** MildThings, 2026-10-11 (Fubwubs reported the same)
- **Idea:** Core mechanics were fuzzed against Showdown, but the live player rebuilding state from
  the protocol was not. It "occasionally loses track", and they estimate it throws about 1 game in
  200. Fubwubs spent as long fixing state mirroring as matching mechanics.
- **Evidence:** discovered after about 1,800 ladder games.
- **Fit for ppokemon-rl:** our local server bypasses this with the exact `|ppkmirror|` seed mirror.
  If we ever play on the public Showdown or a bot-ladder server without that patch, fuzz protocol
  reconstruction against the engine first. Impact M (only off the local server); effort M.
- **Links:** none

### 20. Prove a team pool can't be beaten: metagame Nash over teams plus a blunder bound
- **Who / when:** MildThings, 2026-10-06
- **Idea:** Hill-climb teams, then solve a metagame Nash over the pool, e.g. about 10 teams with
  frequencies such that no opposing team has a preview-assessed win rate above 50%. Combined with a
  bound on per-game blunders (about 10% of a game), that would show nobody can score 60%. They
  haven't done it, and early-game evals are their least certain.
- **Evidence:** speculative.
- **Fit for ppokemon-rl:** extends `teams.py` and `tournament.py`. Use it to pick a robust ladder or
  benchmark pool, and to test against preview-level counter-teams. Impact M; effort M.
- **Links:** none

### 21. CTS is harder to make unexploitable; search self-play makes exploiter training expensive
- **Who / when:** MildThings, 2026-10-06
- **Idea:**
  - Under CTS, a bot that an opponent fully dissects (without reading its RNG) could likely be
    beaten 75% or more.
  - A "serious attempt" could get to where nobody scores above 55%. The wording is ambiguous: this
    may be about OTS or about a serious CTS effort.
  - They haven't trained exploiters at scale because search self-play is costly. With policy-play
    they saw exploitation cycles (idea 7).
- **Evidence:** opinion.
- **Fit for ppokemon-rl:** supports keeping `exploiter.py` against the full search agent in CTS.
  Impact M; effort M.
- **Links:** none

### 22. Belief: Zoroark/Illusion and inference from public cues
- **Who / when:** MildThings, 2026-10-05
- **Idea:** An optional mode allows more possible game states on turn 1. Logic rules out or
  identifies Zoroark from speed order, ability text and similar cues. Mostly untested.
- **Evidence:** "Mine basically doesn't" handle it in practice.
- **Fit for ppokemon-rl:** we're already Illusion-safe via `hidden_bench`. Speed-order inference
  for Illusion could join `belief.py`. Impact L; effort L-M.
- **Links:** none

### 23. Fair bot-vs-bot match protocol
- **Who / when:** MildThings, 2026-10-06 and 2026-10-11
- **Idea:**
  - Each side contributes half of a fixed pool (15 + 15 teams). Every team is played once by each
    bot, in random order, Bo3.
  - Series wins decide, then games, then a tiebreaker.
  - Match hardware or nodes per second; "a hardware fight" isn't interesting, and being 20-50× out
    in FLOPS would be "silly".
  - Time controls no longer than Showdown's.
  - Suggested a random-teams bot ladder to compare piloting alone.
- **Evidence:** used for the mikumiku match.
- **Fit for ppokemon-rl:** mostly has (paired evaluation, tournaments). Add a mode where each side
  brings its own teams and a node-budget-matched setting for Foul Play comparisons. Impact L; effort
  L.
- **Links:** none

### 24. Value-to-policy route vs policy sampling
- **Who / when:** MildThings, 2026-10-05, to open-cover
- **Idea:** Choosing moves from values (search) is viable but "a huge tradeoff". If you do drive
  play from a policy, softmax sampling, possibly truncated, beats argmaxing Q-values.
- **Evidence:** their experience.
- **Fit for ppokemon-rl:** relevant to `--ent-coef` sharpness and to how ExIt targets are sampled.
  Impact L; effort L.
- **Links:** none

### 25. Auxiliary heads double as explanations
- **Who / when:** MildThings, 2026-10-03
- **Idea:** Choose aux heads that can explain the eval: "none of your Pokémon are likely to do much
  damage to Corvinite", or "it's 80% certain Trick Room will be set up in the next 2 turns". Light
  A/B tests suggested they help strength; no per-head ablation.
- **Evidence:** light A/Bs.
- **Fit for ppokemon-rl:** extends `auxiliary.py`. Candidates: per-pair damage, Trick Room or
  Tailwind within N turns, and the dashboard. Impact L-M; effort L.
- **Links:** none

### 26. Engine-correctness practice
- **Who / when:** MildThings, 2026-10-02 and 2026-10-09
- **Idea:** Differential fuzzing against Showdown. Once 1e9 games turn up no recurring issue,
  you're "probably sure" a fix is right. Trust Showdown over an LLM's guess about mechanics "99 out
  of 100" times. LLMs can rebuild an engine from a reference implementation in about a week.
- **Evidence:** their own engine.
- **Fit for ppokemon-rl:** the engine is out of scope for us (the supervisor owns it). This is
  context only. Impact L.
- **Links:** <https://psim.us/bugs> (given to them by pre)

## Advice they gave others
- **To Shao (10-05):** a search that never goes past depth 1 sounds like a bug. Check the KL from
  static eval to depth-1 search value.
- **To Shao (10-06):** proposed the match format (see idea 23). Shared the idea of a luck
  breakdown, which Shao adopted.
- **To sauce (10-03, 10-06):** explained the full search: branching, the lazy double oracle,
  seeding with top 3, value targets, chance handling and timing. Recommended Nash weight-merging if
  successive checkpoints form a cycle.
- **To open-cover (10-05):** the solver choice doesn't matter (DCFR, under 1% of time). Sample from
  the equilibrium. Softmax policy sampling beats argmax over Q-values.
- **To Alex:D (10-08):**
  - Use OTS teams from Regionals with crude EV imputation; "basically anything works".
  - Perturb stats, types and so on; chop and mix teams; up-sample rare Pokémon.
  - Experiment, but when testing one idea keep everything else "standard" by copying what worked
    for others.
- **To Spreek (10-09):** trust Showdown over Claude on mechanics, especially for older generations.
- **To Hydrametr0nice and the Showdown devs (10-09):** uncontroversial remaining Showdown bugs can
  be fixed much faster with AI, within the codebase's norms.
- **To pelle and the bot-ladder organisers (10-11):**
  - Add a random-teams ladder to compare piloting.
  - Time controls no longer than Showdown's.
  - Both "bring your own hardware" and "equal hardware provided" formats are good, but avoid ten
    competing bot ladders.
- **To pre, on bot detection (10-10):** compile four statistics per player:
  - how often their move is in a strong engine's Nash support
  - average expected loss against equilibrium
  - mean log-likelihood of in-support moves under the equilibrium
  - mean log-likelihood of all moves under the policy head

  They expect engines to cluster apart from humans, detectable in 5-50 games, and about 4× longer
  if only half the moves are consulted.
- **To Glaze (10-10):** someone consulting a bot on a second device on most turns is detectable in
  5-10 games, if the infrastructure exists.

## Opinions, claims and disagreements
- **Exploiting means leaving Nash (10-09, vs open-cover).** "By exploiting, you are necessarily
  moving away from nash, and are therefore exploitable", at least when the equilibrium is unique.
  open-cover argued that a regularized exploiter can still be nearly unexploitable.
- **Uniqueness of equilibria (10-09, vs heyo392).** heyo392 noted that Nash isn't unique (QRE, as
  in GTO Wizard). MildThings agreed in principle, but said it usually is unique in zero-sum
  simultaneous games. Non-unique cases look like "fake out + X vs protect both", where mixing in
  more is lossless but pointless.
- **Fubwubs' PiKL opponent prior (10-11).**
  - Called it empirically motivated rather than theoretically grounded, "a step towards exploitive
    play": deepening is guided by what the opponent might play rather than by equilibrium.
  - After learning that it argmaxes for us and runs regret matching with a prior for the opponent,
    they said it implies "a lot more exploitation" than they first thought.
  - This bears on our PiKL regularization.
- **Endgames are "more or less solved"** (10-02). **The best VGC bots are already beyond humans**
  (10-11).
- **Human exhibitions:** nine games is too small a sample to tell who is better (10-02).
- **Ladder policy:** opt-in bot labels and opt-out of bot pairing, like lichess (10-02). Showdown
  should ban bots from the main ladders and add bot tags "like, yesterday", enforcing it later
  (10-09).
- **rotomdotexe:** an "exploiter bot rather than a tool for actual optimal play", built naively in
  4 days. It probably models the population and argmaxes with depth-2 search, but it's valuable as a
  wake-up call (10-09).
- **CTS:** puzzled that most bots and players chose CTS. Seeing several bots do well on CTS/Bo1
  made them reconsider whether CTS is harder for bots; a more casual player pool may explain it
  (10-11).
- **Disclosure:** won't write a document that lets someone tell Claude "make nessie2" and top a
  ladder 72 hours later. They want the community to have a head start on countermeasures and rules.
  With expertise it might already be possible, or without it for $5k-10k of cloud and LLM spend
  (10-08).
- **The future:** a "stockfish and leela and many private forks situation" (10-11).
- **Size and compute:** 1.5M parameters is enough at their data scale; bigger wasn't clearly better.
  Shao, for comparison, found a 32M model trained on 100M games "wasn't worth it" (10-04).
- **Poker parallels:**
  - Good players exploit population tendencies, and GTO tools have existed for about 10 years
    there.
  - Poker sites are tight-lipped about bot detection.
  - If detection were poor, "there would be bot networks making like, 8 figures per year" (10-10).
- **Showdown's mechanics philosophy:** start from 100% fidelity to the cartridge and layer mods and
  clauses on top (10-09).
- **Tooling:** Opus 5.5 is "clearly the best commercial model right now"; subscription plans are
  far cheaper than API pricing if you use them heavily (10-08).

## Resources they shared
- **Nessie's Smogon thread (10-03):** <https://www.smogon.com/forums/threads/nessie123-an-ots-vgc-bot-that-topped-the-reg-m-c-bo3-ladder.3789213/>
- **Fusion-PSRO, Nash policy weight fusion (10-06):** <https://arxiv.org/pdf/2405.21027>
- **KataGo, "Accelerating Self-Play Learning in Go" (2019), their main inspiration (10-08):**
  <https://arxiv.org/abs/1902.10565>. They also mentioned lightvector's Arimaa paper (ideas "don't
  translate well"), and pmariglia linked the KataGo docs: <https://github.com/lightvector/KataGo/tree/master/docs>
- **Replay with the endgame prover's bad-manners line (turn 17, 10-08):**
  <https://replay.pokemonshowdown.com/gen9championsvgc2026regmcbo3-2694910618>
- **Another bot thread (10-11):** <https://www.smogon.com/forums/threads/reached-vgc-1-with-my-bot.3789558/>.
  On 10-09 they reacted to rotomdotexe, which Aaron posted: <https://www.smogon.com/forums/threads/rotomdotexe-a-vgc-bot-i-created-with-almost-no-machine-learning-background-and-hit-top-20-on-the-m-c-ladder.3789518/>
- **LexiconVGC post (10-11):** <https://x.com/LexiconVGC/status/2109100324975968692>
- **Screenshots** of the luck breakdown, the search example and the per-opponent table, at the
  Discord CDN links above, plus a cell-branching example:
  <https://cdn.discordapp.com/attachments/689316506265321535/1555955313356840980/image.png>
  and opponent records: <https://cdn.discordapp.com/attachments/689316506265321535/1556359872642289695/image.png>
- **Referenced:** the TubNationTV podcast with MDB (contempt argument); the PiKL paper Fubwubs posted
  (<https://www.mit.edu/~gfarina/2022/human_like_pikl_icml22/human_like_pikl_icml22.pdf>), whose
  second author is David Wu, as MildThings noted.

## Questions worth asking them
1. What are the "nice tricks with network structure" that help a 1.5M-parameter net learn better?
2. What is the policy head's training target (search Nash or visit mix?), and what weights and EWM
   decay go into the three value targets?
3. Did the policy-play/search-play flag (idea 1) ever get tried? Is the 1:1.17 logit compression
   stable, and could a single scalar calibration fix most of it?
4. For the Fusion-PSRO-style merge: were A, B and C fine-tunes of one lineage? Were all weights
   averaged, normalization layers included, and was D then fine-tuned further?
5. How exactly was the 0.3% RMS measured (positions, depth)? Which other branching schemes lost?
6. When does the lazy double oracle stop adding candidates (a regret threshold, or a budget)?
7. How do the prover and regular search share work and bounds? Did they fix the replay's
   bad-manners line by preferring shortest or natural proofs?
8. How does training handle hidden information: the near-perfect-information variant, and how
   ladder play samples spreads and back Pokémon ("belief surprise")?
9. How are the luck terms computed when the opponent's action is hidden, and are they used to
   denoise A/B tests between versions?
10. How much did the state-reconstruction desync actually cost after the fix? And what was the
    result of the mikumiku match (30-team play-all, 2026-10-10/11)?
11. Which aux heads mattered most, and was any ablated?
12. Team chopping and rare-Pokémon up-sampling: what rates, and did they measure the effect on real
    teams?
13. With about 90% of time in encoding and inference, is encoding incremental or cached between
    sibling nodes? How is the 750-byte position laid out?
14. Would contempt be implemented as an entropy bonus among in-support moves, and was the +5%
    estimate measured or guessed?
15. Do they plan a CTS version, and how would they avoid being cheesed (team-sheet priors, belief
    heads)?
