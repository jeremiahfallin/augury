# nessiedev

Source: all 10 parts of the nessiedev focus extract (2026-10-11 to 2026-11-26), read in full.
Dates below are message dates (YYYY-MM-DD) in the log.

**Identity note:** on 2026-10-11 MildThings posted that @nessiedev "is me" and that he'd use that
account from then on. **nessiedev and MildThings are the same person**, the author of Nessie
(Nessie123 on Showdown). In the project's docs/DIRECTIONS.md he appears as "nessie_dev".

## Who they are and what they're building

**Background.** Pure-maths degree. Former semi-professional poker player who has coached poker and
taught maths at a high level (10-17). Once topped the Gen 5 RU ladder. Aged 32. Says his goal is
tools that raise players' understanding (equilibrium vs exploitative play, style errors), not a
ladder bot: "the bot is almost incidental", there to prove its opinions are worth listening to
(10-13, 11-02). He says he is "not that interested in making nessie stronger" but wants to fix its
teambuilding defects and contribute tricks to a future community "stockfish of VGC" (10-16, 10-29).
He says he is seriously concerned about AI x-risk and may go to work at Anthropic (11-20).

**Bot: Nessie (OTS Champions VGC Reg M-C, doubles).**
- **Format:** open team sheets only; he had no plans to adapt it to CTS (10-11). It can also play
  M-A and M-B (10-28). Accounts on vgc.bot were Nessie (renamed from NessieOTS) and Nessie_1s, a
  version that spends about 1 s per move, launched 11-02 and guessed to be 10-30 Elo weaker. The
  1 s version came about 40x faster than the full-time version (10-29, 11-02).
- **Architecture: value + search, not policy.** "My model is value & search rather than policy."
  He is in the minority, since most people use policy plus RL (10-13). No PPO, barely any GPU
  (10-21). The policy head is "terrible"/"pretty weak" and is treated as one of about 30 aux
  targets. It is used only to seed the double oracle; random seeding is 10-20% slower (10-26,
  10-30). Attention trunk; fainted Pokémon are masked in attention unless a reviver is alive
  (10-18, 10-26). Semantic move embeddings: flags plus a one-hot, so Protect and Detect look the
  same except for the one-hot, and King's Shield, Spiky Shield and Baneful Bunker get extra flags
  (10-14). **No species feature** (11-04). Pairwise damage-calc input features (11-03). No turn
  history: "last move used" is part of the state, stored only when something reads it (10-24).
  Main head is W/L trained with cross-entropy; aux heads include all future pairwise damage dealt
  and remaining turns (10-24, 10-26, 10-30).
- **A second net just for team preview:** it is about 20x the cost of the main net, but runs at
  most once per game. Inputs are 6 unordered Pokémon per side, with no field. Its targets are the
  main net's depth-1-searched preview value and the equilibrium distribution of leads and
  reserves. It scores preview in 1.5 ms with about 95% R² (about 95% KL reduction) against actually
  searching preview, with KL 0.0044 (versus about 0.011 for the main net's static-to-depth-1 KL)
  (10-14). The full 90x90 preview matrix is no longer searched (10-13).
- **Training:**
  - Bootstrapped from random-play games. Early nets predicted only the winner. It learned "click
    big damage" fast (>80% vs random), then each self-play round was a clear gain (10-12, 10-13).
  - Self-play moves were chosen by depth-1 search, roughly 1,000x the cost of policy play but
    with better labels (10-29).
  - About 375k games in total: 15-25k local, then about 350k on $120 of vast.ai. Total spend was
    about $160 by 10-14. He says this was comparable compute to the people who ran 100M-500M
    policy games (10-29).
  - Each datapoint was reused for 10-20 epochs (10-23), later described as "chew on every
    datapoint like 100 times" (11-07).
  - Half of the early rounds started from mid-game positions (3v3, 3v2, 2v2) with random field
    conditions, statuses and boosts, kept at a constant mix (10-22, 11-02). Perish Song got
    special seeding (11-02).
  - Half of self-play games were played with mutated "hackmons" sets (see Set mutations).
  - Hardware is an M4 Mac mini; $1 of rental bought about 4 hours of Mac-equivalent compute
    (10-22).
- **Evaluation:** his main metric is static BCE on self-play positions. It predicted head-to-head
  results "extremely well"; matches were run only occasionally because search play is expensive
  (10-23). He used luck adjustment for gating but not in training (11-07). Nessie's BCE is about
  0.37-0.38 (11-07).
- **Search:** each turn is a simultaneous-move matrix game solved by a lazy double oracle.
  - Chance events are branched explicitly; the search never calls a PRNG.
  - Leaves are expanded selectively, across all depths at once, ordered by probability of being
    reached and leaf entropy.
  - It uses a transposition table and a "net-equivalence table" with about 40% hits.
  - Ally-targeted moves are pruned unless the move is on a list of exceptions.
  - Each position is re-searched from scratch after every decision.
  - Speed is about 10k network calls a second on one core: depth about 2.5 at the start and 4-6
    at 2v2 with about 40 s. It uses nearly all of the 45 s clock on vgc.bot.
  - In endgames, search solved positions faster than his strict solver and within about 1%.
  - He calls search "the main reason Nessie is good" (10-30), yet also says evaluation matters
    more than search (10-13, 11-01).
- **Hidden information:** handled "crudely": a near-perfect-information net plus a harness that
  keeps the set of worlds consistent with the evidence so far (back Pokémon, Zoroark). This is
  one-sided: it assumes the opponent knows Nessie's back line and where its Zoroark is. He calls
  this the biggest current flaw (10-17). Spreads are narrowed from stat bounds (10-19). Within a
  set it learns your spreads, and it adapts nothing else between games (11-02).
- **Results:**
  - #1 on the Showdown Bo3 ladder; peak about 78% GXE and still climbing when he stopped. The same
    account was used for the whole run, from about 55% GXE (10-21).
  - "No human has a positive record against Nessie in excess of both 1 series, and their net
    luck" (10-13). Several former Worlds top-8 players played it (10-13). About 90 Bo3
    challenges a day (10-21).
  - vgc.bot: #1 in OTS Random and about #10-11 in bring-your-own-team OTS, because its team pool
    is intentionally weak (10-22, 10-23). It was 8-4 up on server-assigned seat-swapped teams
    (10-16). Only sauce's account was positive against it, at 10-8 (10-31).
  - It keeps pace with the top bots but doesn't crush weak bots, because it covers lines above
    their level and does no exploiting (10-27, 10-31).
- **Scaling estimate:** if his scaling trends hold, Nessie is about 150-200 Elo below the limit
  for Bo1 OTS piloting, "possibly 150 is already an overestimate". Method: KL(static eval to
  depth-1 value) is about 0.011; an average game is about 8.5 turns, giving about 0.011 × 4.25
  of BCE left to remove; he then applies his observed BCE-to-Elo map (10-13).

**Progress over time (after the ladder run):**
- 10-14 to 10-22: teambuilding experiments with the preview net and metagame solving; found
  Nessie's evaluation blind spots.
- 10-19 onward: **CTS work.**
  - Public and private trunks, both with belief heads.
  - Two designs tried in parallel: deductions that must be true, and "here's some history,
    figure it out".
  - Training mixes policy-play and search-play games, with a flag to tell them apart and
    separate value outputs for each.
  - Policy play gets an entropy bonus.
  - The CPU outproduces the GPU, so he trains about 0.5 epochs and discards half the rows: 200M
    rows after about 40 h (10-23), gaining about 1-2%/day policy-vs-policy (10-26).
  - He had "big concerns" about the CTS team pool (10-29, 11-07). "NessieCTS_preview" might go
    on vgc.bot.
- 10-24 to 10-30: AI-written sims for other metagames, including a BSS sim with <1 divergence per
  100k games (still 5-12x slower than he wants) and Gen 9 doubles (65k clean games).
- 10-29 to 11-02: **Gen 1 OU** singles.
  - A sim more than 500x Showdown's speed, written in about 45 min.
  - Policy play scored 35% against metamon, later 45%.
  - Depth-1 search scored *worse* than policy, which he suspects is a search bug.
  - An "evil trick" (a 1v1 model used as aux targets) "seems to be working".
- 10-28 and 11-07: a "crazy thing" teambuilder initialised from random weights; it "crashed and
  burned" on the first try, and he was retuning hyperparameters. Also "dark magic" (11-07, 11-13):
  an unpublished idea he believes is not in the literature, being applied to CTS but in his view
  better suited to OTS and singles. Fable ran it unsupervised for 3 days with an architecture that
  couldn't represent 70% of it. No result reported.

## Ideas and techniques

### 1. Self-play where depth-1 search picks the moves, then heavy reuse of each datapoint
- **Who / when:** nessiedev, 10-13, 10-15, 10-23, 10-29, 11-06
- **Idea:** Generate self-play games where both sides pick moves by depth-1 matrix search over the
  value net, then train the value net on those games.
  - Data costs about 1,000-10,000x more per game than policy play (thousands of network calls per
    player per turn instead of 1-90), but the outcomes sit closer to the true value.
  - Train 10-20 epochs per datapoint. "You need to make very different decisions about how you
    train on it."
  - When to prefer it: if the net is short on capacity, search play; if it has spare capacity and
    is short on data, policy play.
- **Evidence:** about 375k games ($120 cloud plus about 20 h on the Mac) were enough to top the
  Bo3 ladder. He believes nobody has replicated it, and calls it "fundamentally better" data but
  under-explored (10-29). A middle ground (cheaper partial search during self-play) appears in
  the pokeuraou repo (10-19).
- **Fit for ppokemon-rl:** extends ExIt/search distillation (`exit_distill.py`, `value_ft.py`).
  Impact H, effort M. The project already has the search; the change is to make search-play
  games a main value-training source with many epochs, not occasional distillation.
- **Links:** https://github.com/Ikazuchisdiary/pokeuraou

### 2. Keep separate value targets for policy-play and search-play games
- **Who / when:** nessiedev, 10-26, 10-29
- **Idea:** Fine-tuning OTS Nessie on policy-play games made value on policy-play positions much
  better, but value on search-play positions worse, and search itself got worse. For CTS he now
  trains on both kinds of games, with a feature marking which kind and separate value outputs,
  because the two values are "significantly different".
- **Evidence:** a measured, easy-to-diagnose regression in search strength.
- **Fit for ppokemon-rl:** extends value calibration and `--value-key v_search`. Impact H,
  effort L-M. A direct warning for PPO-trained value heads used as search leaf evaluators: keep a
  search-play value head or flag rather than one shared value.

### 3. Branch on chance events instead of sampling seeds
- **Who / when:** nessiedev, 10-19, 10-21
- **Idea:** The search never calls a PRNG. At each chance event (through an `onChanceEvent`
  callback in his sim) it splits or declines to split:
  - KO vs non-KO
  - crit vs no-crit, when the damage difference exceeds about 20% of the target's HP
  - secondary effects and misses
  - otherwise one damage roll
  He doesn't enumerate damage rolls fully. Known gaps: a hit that leaves the target low enough to
  die to sand or poison at end of turn, and a crit on attack 1 turning attack 2 into a KO roll.
- **Evidence:** search "effectively solved endgames faster than my actual endgame solver, and
  almost always within like 1%". DIRECTIONS.md (from the Smogon post) quotes a 30% crit threshold
  and about 0.5% agreement; the logs say 20% and 1%.
- **Fit for ppokemon-rl:** the project uses common random numbers and sampled worlds. Impact M-H,
  effort H, and it needs an engine-side chance hook, so it would be a request to the engine
  supervisor. It removes seed noise from the K×K cells.

### 4. Selective deepening ordered by reach probability and leaf entropy, across all depths
- **Who / when:** nessiedev, 10-13, 10-19, 10-21, 11-01
- **Idea:** A "leaf" is a statically evaluated but unexpanded position. Expand leaves in order of
  how likely they are to be reached (mostly), then how likely their value is to change, using
  the Bernoulli entropy of the evaluation, -p·log p - q·log q, as a proxy. A single ordering spans
  all depths, so a big chance outcome can reach grandchildren before a small one is expanded
  once. Display convention: d = average leaf depth, e.g. 1.1. Naive full depth-2 search is "~never
  worth it"; gains are roughly logarithmic in positions evaluated (10-19).
- **Evidence:** about depth 2.5 at the start and 4-6 at 2v2 within a 40 s budget. Alpha-beta and
  fail-high/fail-low don't fit, because low-value leaves inside the equilibrium still matter
  (10-13).
- **Fit for ppokemon-rl:** extends "selective depth-2 endgames". Impact M-H, effort M-H. It
  replaces the fixed endgame-only depth-2 with a global budgeted deepening queue.

### 5. A lazy double oracle seeded by the policy, scoring new candidates only against the support
- **Who / when:** nessiedev, 10-13, 10-21, 10-26
- **Idea:** Seed each side's candidates from the policy head and solve the small matrix. Add
  candidates and score them only against the opponent's support. Cells outside the support stay
  unresolved. The policy only speeds things up; random seeding is 10-20% slower. The root policy
  plays no part in the final strategy.
- **Evidence:** his screenshot shows unresolved cells (DIRECTIONS.md: 95 of 144 cells scored).
  Equilibrium supports are usually 5-15 options per side (10-13).
- **Fit for ppokemon-rl:** already has double-oracle opponent screening plus RM+. Impact M,
  effort L-M. Check that candidates are scored only against the support, not the full K×K.

### 6. A dedicated team-preview net distilled from searched preview
- **Who / when:** nessiedev, 10-14, 10-22
- **Idea:** A separate, larger net with 6 unordered Pokémon a side and no field. Its targets are
  (a) the main net's depth-1-searched preview value and (b) the equilibrium lead/reserve
  distribution. Inference takes 1.5 ms. Since it runs once per game, it can be about 20x the main
  net's cost.
- **Evidence:** about 95% R² / KL reduction, KL 0.0044. It became the engine of his teambuilding
  experiments, where it scores thousands of matchups cheaply. He confirmed the blind spots it
  showed came from the main net, not the preview net (10-22).
- **Fit for ppokemon-rl:** new. The project's pairwise head picks preview. Impact M (preview is
  "turn 0" with 90 options a side), effort M. It also enables fast matchup evaluation.

### 7. Cross-entropy on win probability, not MSE; HL-Gauss as an alternative
- **Who / when:** nessiedev with batista, 11-07
- **Idea:** Treat the value output as a logit and train it with BCE/CE against W/L. He expects a
  loss going from CE to MSE, and that luck correction wouldn't win it back.
  - HL-Gauss may help by letting the trunk express uncertainty about the evaluation.
  - Caution: CE with labels outside [0,1] (luck-adjusted targets) has no stationary point, and
    reusing data many times can make it diverge. It is fine at about 1 epoch.
- **Evidence:** batista's head-to-head: HL-Gauss beat plain CE 51.21% ±0.19 (after an earlier test
  where HL-Gauss beat MSE). Nessie's BCE is about 0.37-0.38; batista's was 0.388.
- **Fit for ppokemon-rl:** PPO's value loss is MSE (`ppo.py:307`), and distill uses MSE.
  Impact M, effort L. A cheap A/B, especially for the leaf evaluator.
- **Links:** https://arxiv.org/abs/2403.03950 (HL-Gauss, posted by Spreek)

### 8. Static BCE on self-play positions as the cheap progress metric; luck adjustment only for gating
- **Who / when:** nessiedev, 10-23, 11-07
- **Idea:** Track the value net's BCE on fresh self-play positions; run H2H matches only now and
  then. Use luck-adjusted outcomes when gating, not as training labels. If you train by policy
  play, matches are cheap, so just play them.
- **Evidence:** BCE gains predicted match results "extremely well" for his search-play setup.
- **Fit for ppokemon-rl:** extends the evaluation setup. Impact M, effort L. Cheap to log for
  every checkpoint alongside the Bradley-Terry Elo.

### 9. Mid-game starts and seeded rare states
- **Who / when:** nessiedev, 10-22, 11-02
- **Idea:**
  - In early rounds, half the "games" start from 2v2, 3v3 or 3v2 with random field conditions,
    statuses and boosts.
  - For mechanics the bot never learns to fear (Perish Song), start games mid-way with perish
    counters at 1 or 2. If the bot "doesn't respect gravity", make it play positions where
    gravity is already up.
  - Don't force the bot to click the move and then train on the decisions before it.
- **Evidence:** after seeding, "it learned to play perish well from both sides". Mid-game starts
  "get you off the ground faster" but don't matter long-run.
- **Fit for ppokemon-rl:** new. Impact M, effort M; needs an engine way to build arbitrary
  states (or play random moves to a midgame first). Targets known blind spots such as Perish
  Trap and Trick Room.

### 10. Aux targets: all future pairwise damage, remaining turns, and around 30 others
- **Who / when:** nessiedev, 10-24, 10-26, 11-02
- **Idea:**
  - Predict all future damage dealt by each Pokémon to each other one. If nothing can ever hurt an
    opponent, the net gets strong feedback about it, which helps horizon problems.
  - Remaining turns.
  - About 30 aux targets in all, most present from the start, some grafted on later.
  - Let aux losses backprop into the trunk, but **budget** them: "if you don't budget then very
    bad things can happen".
  - Partly done for interpretability.
- **Evidence:** early ablations suggested they helped. No full with/without run. Ostro and Shao
  reported improvements after adding Nessie-style heads; Shao's stopped "≥0.99 trolling".
- **Fit for ppokemon-rl:** extends the six aux heads, whose HP-change head covers only the next
  turn. Impact M, effort L-M. Add a pairwise cumulative-damage head, then check the
  loss-budget weights.

### 11. A 1v1 matchup model as aux targets fed back into the trunk ("evil trick")
- **Who / when:** nessiedev, 10-31, 11-01
- **Idea:**
  - Train a fast, strong 1v1 model and run it on every live ally-foe pair.
  - The main net predicts those values as aux targets, and its predictions feed back into the
    trunk.
  - This exposes win conditions (one Pokémon beats all remaining foes) and lets it reason about
    unrevealed foes ("probably loses to Alakazam").
  - Labels come from search, so they are expensive for policy data and cheap relative to
    search-play data.
- **Evidence:** "seems to work" in Gen 1. It may fail where field conditions expire; other gens
  might need versions with and without current conditions. He thinks alche's and Fubwubs's
  cheaper variants might capture "85% of what matters at 1% of the cost".
- **Fit for ppokemon-rl:** new. Impact L-M for doubles (2v2 interactions matter more), effort H.
  Speculative for VGC.

### 12. A transposition table with canonicalised state
- **Who / when:** nessiedev, 10-14, 10-24
- **Idea:** Treat all PP values ≥4 as equal. Store last-move-used only if something can read it
  (an Encore or Instruct user). Treat left/right mirror states as equal unless something breaks
  the symmetry (Imposter Ditto). Plus a net-equivalence table, so identical net inputs aren't
  re-evaluated.
- **Evidence:** about 40% hit rate. Non-net work is under 10% of search time. pmariglia found
  exact-state TTs rarely hit in singles, and that turning off last-move tracking gave 15-20%
  more iterations.
- **Fit for ppokemon-rl:** new for search. Impact M, effort M. Under determinized worlds, caching
  value-net calls on canonical keys could cut forward passes substantially.

### 13. Prune ally-targeted moves except on a list of exceptions
- **Who / when:** nessiedev, 11-24
- **Idea:** Ally-targeted moves are pruned except:
  - pivots with a live Pokémon in the back
  - stat-lowering moves into a Contrary partner, possibly after a same-turn switch or pivot
  - abilities that benefit from being hit (Stamina; Flash Fire plus a Fire move)
  - paralysis moves under Trick Room
  - para, poison or burn moves when the opponent has a sleep move
  - "more clauses"
  He judges that this catches more than 95% of reasonable self-target cases, with some false
  positives and negatives. Easy with search, "kinda hard with policy".
- **Fit for ppokemon-rl:** new for K-candidate generation. Impact M, effort L-M. Shrinks K×K.

### 14. log(stats) as features
- **Who / when:** nessiedev, 11-04
- **Idea:** "free alpha": log(stats) beats raw stats, because speed comparisons under modifiers
  become additions, e.g. ln(spe(cam)) + ln 4 > ln(spe(sneasler)) for Tailwind and paralysis. It
  matters more early in training, and maybe not in Little Cup.
- **Fit for ppokemon-rl:** partly there: mon features go through symlog, but `species_feat` base
  stats are linear /100. Impact L, effort L.

### 15. Contempt as entropy preservation
- **Who / when:** nessiedev, 10-24, 10-26, 10-30
- **Idea:** When you have a skill edge, maximise value + λ·(average entropy of the leaf
  evaluations), choosing lines that keep the game complex over coin flips. λ must be well below
  ln2/2, or a 50% position with 50% leaves outranks a won game. The aux remaining-turns head could
  feed it. Conversely, "when you're ahead, if you respect your opponent, you also have to make a
  play sometimes" (the matrix [[1,0.8],[0,1]] example: mix 5/6 and 1/6 to win 5/6 regardless).
- **Evidence:** speculative. Not used in Nessie, which never exploits.
- **Fit for ppokemon-rl:** new. Impact L-M (a ladder and weak-bot farming lever), effort L.

### 16. An entropy bonus in policy play, scaled to measured equilibrium entropy
- **Who / when:** nessiedev, 10-27
- **Idea:** Nessie's searches average about 0.67 nats of move entropy: pure in about 1/3 of
  positions, about 1 nat when mixed. For CTS policy play, track entropy and apply a variable bonus
  that steps up as entropy falls below target. The target is slightly lower than OTS because
  hidden information randomises for you. Keep the bonus small when a position is near-decided, so
  the bot can't troll a won position to farm entropy.
- **Evidence:** "I think it helps a lot", though unproven.
- **Fit for ppokemon-rl:** extends `--ent-coef`. Impact M, effort L. Gives a principled target
  entropy instead of a fixed coefficient.

### 17. Policy play is still strong and very cheap
- **Who / when:** nessiedev, 10-16
- **Idea:** Nessie's policy play scores about 42-58 against depth-1 search, at about 1,200 games
  a second on one core, versus 10k network calls a second for search.
- **Fit for ppokemon-rl:** a benchmark number for the gap between the project's policy and its
  search. Impact L.

### 18. Spread inference from stat bounds; speed inference at every speed read
- **Who / when:** nessiedev, 10-15, 10-19, 11-01, 11-07
- **Idea:**
  - Compute bounds on stats, sometimes on products like HP×Def, handling the HP-bar pixel border.
  - Drain moves can pin the HP stat to within a few values.
  - Narrow over time, and across games in a set. As a spectator, about 10 Bo3s with one team
    pins spreads down a lot.
  - For speed: wrap every place the sim reads or compares speed so it logs, then fuzz to confirm
    the inference code attempts a deduction at each one. Ability activation order and switch
    order are chance events too.
  - Validate that narrowing never rules out the ground truth and that it cuts belief entropy.
    (He didn't A/B it for strength.)
- **Evidence:** Shao: speed inference "works very well", damage-based narrowing gave no provable
  gain. Nessie still blunders when a needed spread wasn't sampled; nothing forces it to consider
  more spreads when it thinks it has solved a position (10-15, 11-01).
- **Fit for ppokemon-rl:** extends the Bayesian spread/item tracker. Impact M, effort M. Add the
  speed-read injection audit, and carry beliefs across Bo3 games.

### 19. Hidden information as a consistent-world set; known weaknesses
- **Who / when:** nessiedev, 10-17, 10-31, 11-04
- **Idea:**
  - Keep the set of worlds consistent with the evidence (back Pokémon, Zoroark identity) and
    remove contradicted worlds.
  - Nessie is one-sided: it assumes the opponent knows Nessie's back line.
  - The net is near-perfect-information: preview choices and stat points are revealed, with small
    exceptions (two-turn move targets, queued moves after a mid-turn pivot).
  - His view: hidden information matters less in OTS VGC than people think, and Nessie not being
    weak is his evidence (11-04).
  - On an 11-token design (4 own, 6 theirs, 1 field): it "cannot express them being afraid of the
    2 you didn't bring" (11-03).
- **Fit for ppokemon-rl:** already has determinized worlds plus CTS belief heads. Impact L.
  Mostly a calibration point: a crude OTS harness was enough for superhuman play.

### 20. The CTS design he is exploring
- **Who / when:** nessiedev, 10-20, 10-26, 10-29, 11-05
- **Idea:**
  - Belief heads on both a public trunk and a private trunk, inside the main value/policy net, so
    the layers reason about the opponent's team.
  - Two designs in parallel: hard deductions that must be true, and "here's some history, figure
    it out".
  - Mixed policy and search games.
  - For CTS teambuilding he sees two options: accept memorising the meta (your bot is not
    universal), or seriously solve CTS teambuilding, "which surely contains lots of look-alike
    cheese".
  - "The thing that's tricky is looking at an unfamiliar 6 and trying to figure out what cheese
    your opponent is trying for… basically impossible to get data on."
- **Evidence:** unproven; strength unknown. His early CTS results say "capacity pays" if you take
  the PPO/big-data route (10-22).
- **Fit for ppokemon-rl:** already has CTS masking plus belief heads. Impact M (validation of the
  design), effort -.

### 21. Training-team diversity: about 1,000 base teams, remixed, plus 50% fakemons
- **Who / when:** nessiedev, 10-14, 10-22, 11-04, 11-06
- **Idea:** see "Set mutations". "You don't need a huge number of good teams, learning that bad
  teams have disadvantages is useful too." Varied training is why it's happy with off-meta teams,
  and why it plays unseen human teams about as well as seen ones.
- **Fit for ppokemon-rl:** extends `teams.py`; the meta pool has just 20 teams. Impact H,
  effort L-M.

### 22. Teambuilding by solving a metagame matrix, then hill-climbing (a cautionary result)
- **Who / when:** nessiedev, 10-13, 10-14, 10-22, 10-24, 10-26, 11-03
- **Idea:**
  1. Train the preview net.
  2. Take about 300, later about 1,000, existing teams.
  3. Score all pairs.
  4. Solve the matrix game; the support is about 20 teams.
  5. Perturb teams outside the support and keep improving mutations until one scores above 50.5%
     against the support.
  6. Re-solve and repeat.
- **Evidence:**
  - Ranking existing teams works well. Overnight hill-climbing produced 20 teams Nessie rated
    58-42 over the originals, but half were nonsense: hill-climbing finds the evaluator's errors,
    such as "protect + detect Sylveon".
  - Other outputs: a metagame solve of about 18 teams (perish at 2%, all four weathers,
    dual-weather teams, Kingambit on 74%).
  - A "crazy thing" generative teambuilder (the Rillaboom/Volcarona/Lycanroc paste) crashed and
    burned.
  - Also tried VAE, GAN and diffusion ideas to generate unlimited CTS teams; he expects them to
    fail.
  - His conclusion: the top bots are superhuman pilots, but "I've yet to see even 'good'
    teambuilding".
- **Fit for ppokemon-rl:** new (the project uses a fixed pool). Impact M later, effort H. The
  immediate lesson is defensive: any team search the project does will exploit value-net blind
  spots unless those teams are fed back into self-play.

### 23. Synthetic-pair training for monotonicity and equality (a negative result)
- **Who / when:** nessiedev, 10-14
- **Idea:** Take a random position and delete a random move from one Pokémon. In 18% of cases the
  evaluation *improves* for that side, which should be close to 0% (Last Resort cases excluded).
  - Loss ReLU(eval(a) - eval(b)) for monotonicity.
  - Swap a non-Protect move for Detect versus for no move: loss (eval_blank - eval_detect)² for
    equality.
- **Evidence:** in isolation it fixes the symptom but slightly raises BCE. Two forward and two
  backward passes for an 18% chance of a small gradient: "nice idea, but doesn't seem practical".
  He suspects it would help interleaved with normal training; untested.
- **Fit for ppokemon-rl:** low priority. Impact L, effort M. Cheaper fix: include degenerate sets
  in mutations (see Set mutations).

### 24. MCTS doesn't work in doubles (negative result)
- **Who / when:** nessiedev, 10-13, 10-30, 11-01, 11-16, 11-19
- **Idea:** He tried MCTS (value from policy-head rollouts) hard. At most, about 60 rollouts for
  2 turns ending in static evaluation landed just on his compute-vs-BCE Pareto frontier, "not a
  useful point". At equal compute to depth-1 search it was "far worse". Extending leaves with
  rollouts promised tiny gains. He advises against swapping the value net for Monte Carlo rollouts.
- **Fit for ppokemon-rl:** supports the project's matrix search. Impact - (avoid).

### 25. Evaluation methodology in a non-transitive game
- **Who / when:** nessiedev, 10-20, 10-23, 10-26, 10-27, 11-04, 11-16, 11-26
- **Idea:**
  - Elo and Glicko assume transitivity, which fails in Pokémon; in general you can only present
    a crosstab.
  - Maximising against one fixed benchmark (such as a max-damage bot) is a poor and eventually
    highly exploitable proxy: against any fixed flawed opponent, the best response is pure on
    every decision.
  - Best match format in his view: seat-swapped pairs with some adjustment for lopsided matchups.
    Balanced starts hide a bot's skill at rescuing 85:15 positions.
  - "Top winrate teams" under random pairings just farm whatever is common in the pool. Instead,
    fix an opposing population or solve the team matrix game.
  - A 100-game 55-45 is not convincing.
  - Internal comparisons are fine; the danger is correlated blind spots.
- **Fit for ppokemon-rl:** extends the league, Bradley-Terry Elo and benchmarks. Impact M,
  effort L. Publish crosstabs, use seat-swapped pairs, and don't tune against heuristic bots.

### 26. Engine speed: packed state, and net inference dominates
- **Who / when:** nessiedev, 10-17, 10-18, 10-21, 10-29, 11-04, 11-05
- **Idea:**
  - Pack bools into bits and keep the state dense; cheaper clones produced a "massive (non-net)
    speedup". Claude argued against it and was wrong.
  - Above about 100x Showdown, the sim doesn't matter for engine play: the network is 95-99% of
    the time, and his sim was under 10% of compute cost.
  - Optimise inference: batching, custom kernels, activation choice, masking fainted Pokémon.
  - Make one core fast first, then check multi-core scaling.
  - Ninjask's clone alone offers about 33% more throughput.
- **Fit for ppokemon-rl:** the engine is off-limits, but the inference advice applies to search
  and collection. Impact M, effort M.

### 27. Fuzzing methodology for a Showdown-faithful sim
- **Who / when:** nessiedev, 10-13, 10-16, 10-17, 10-30, 11-01, 11-05
- **Idea:**
  - Patch Showdown's battle to wrap RNG calls and log their context, so chance branches match
    exactly, with exact values. Probabilistic checks are "very bad" (his critique of batista's
    fuzzer).
  - Run one agent fuzzing and delegating, with 2-3 fixer agents, for 10-12 h, until there are
    100k consecutive games with no unknown divergence. He reached about 1 per million random
    games.
  - Add a "weird mode" that overrepresents Skill Swap, Gastro Acid, Trick, Mold Breaker and
    Neutralizing Gas (80k normal plus 20k weird games).
  - Make sure every legal move, forme, ability and item appears in fuzz games.
  - Reusing fixed seeds is closer to tests than to fuzzing.
  - Matching every Showdown RNG call is optional if branching is represented correctly; Showdown
    rolls superfluously even for 100% events.
- **Fit for ppokemon-rl:** engine-side (supervisor). Impact L for this repo. Pass the weird-mode
  and full-coverage ideas to the ops workspace if they aren't there already.

### 28. Bugs he suspects in Showdown, which a Showdown-faithful engine reproduces
- **Who / when:** nessiedev, 10-13, 10-14, 10-27, 11-04
- **Idea:**
  - The partner of a Flash Fire user skips the accuracy check against fire spread moves (Heat
    Wave never misses Indeedee next to Flash Fire Armarouge). This is the one he calls
    meta-relevant; knowing it matters for strength.
  - A Normal Gem used on the turn Future Sight lands boosts the Future Sight too.
  - Metal Burst and Comeuppance can do non-integer damage to a Substitute.
  - Mega Absol-Z can Curse Gholdengo on the turn it Mega Evolves, bypassing Good as Gold.
  - Entry hazards activate in the order they were laid.
- **Fit for ppokemon-rl:** already handled, since ppokemon matches Showdown bug-for-bug. Useful as
  fuzz probes.

### 29. Register tokens
- **Who / when:** nessiedev, 11-19 (Spreek 10-26 found his net using dead tokens as scratch)
- **Idea:** add blank "register" tokens to the transformer as global scratch space. He expects a
  small gain, synergistic with deeper rather than wider models.
- **Fit for ppokemon-rl:** extends the Looped Entity Transformer. Impact L, effort L.
  Speculative.

### 30. Bigger nets for the big-data route
- **Who / when:** nessiedev, 10-13, 10-22, 11-03
- **Idea:** "Everyone undershot", and a 50M model would beat everyone even with mistakes. This
  rests on early CTS results, where capacity pays for PPO/big data, and on how fast the branching
  is: even 40x the cost per pass is less than one depth level. He sized Nessie for a $100 budget
  and would go bigger with more money. NNUE-style speed-for-accuracy trades are bad in fast-
  branching chance games: 20x faster evaluation buys only about 0.5 depth.
- **Evidence:** sauce disagreed (his evidence pointed the other way, but he conceded CTS); Dogs
  reported 2.14M to 18M was worth about 30 Elo.
- **Fit for ppokemon-rl:** relevant to the 2.5M MLP and 3.7M transformer. Impact M, effort M
  (compute).

### 31. Exploitation is a separate problem (he deliberately skips it)
- **Who / when:** nessiedev, 10-18, 10-24, 10-26, 11-06
- **Idea:** "Exploit humans as a whole" and "exploit this opponent" are different problems.
  - He suspects some top vgc.bot bots run per-opponent action models with (soft-)argmax against
    them, or rating-based contempt.
  - A strong human-prediction model could score well even with a weak evaluation, but would get
    crushed once its style is identified, unless it adapts quickly.
  - A cutting-edge per-human exploit bot would "really demoralise people".
  - He may build a demo "evil nessie" that exploits your last 30 games.
- **Evidence:** a paper beating humans at iterated rock-paper-scissors with simple algorithms
  (arxiv 2003.06769). He has data suggesting exploiting could have raised his win rate against
  humans a lot.
- **Fit for ppokemon-rl:** the project has main exploiters (a different meaning: league
  exploiters). Impact L for equilibrium play; M for ladder score.
- **Links:** https://arxiv.org/pdf/2003.06769

### 32. Bo3 details
- **Who / when:** nessiedev, 11-02, 11-03
- **Idea:** Bo3 and Bo1 equilibria differ in general (information gathering and withholding). He
  calls this icing on the cake that nobody has worked on. Nessie adapts nothing between games
  except spread knowledge.
- **Fit for ppokemon-rl:** low priority. Impact L.

### 33. Time use and "courtesy" behaviour
- **Who / when:** nessiedev, 10-15, 10-26, 11-02
- **Idea:** Use nearly the full clock (45 s on vgc.bot), but play instantly once the endgame is
  solved. Against humans, resign dead-lost positions and move fast when a position is nearly
  decided. Proposed that vgc.bot let bots declare simultaneous-game limits and use a separate
  queue for humans.
- **Fit for ppokemon-rl:** relevant to Showdown play only. Impact L.

### 34. Ensembling with an open-weights net
- **Who / when:** nessiedev, 11-06
- **Idea:** He suspected Mocca's sudden jump came from ensembling with Hibiki's open-weights net
  ("orthogonal value… even though alone it's not very good"). He wouldn't do it himself but called
  it an easy, small boost. Pelle said he didn't do it. The only good idea he saw in that repo: one
  net for many VGC formats (2013 to now).
- **Fit for ppokemon-rl:** new. Impact L-M, effort L. Legal only for weights whose licence
  permits it.
- **Links:** https://github.com/HibikiDev/openVGCengine

### 35. Using LLM agents for engine and bot work
- **Who / when:** nessiedev, 10-15, 10-17, 10-18, 10-24, 10-29, 10-30, 11-07, 11-14
- **Idea:** His speed recipe for CPU code:
  1. Have the agent write the algorithm in English and estimate instructions per step.
  2. Translate it to Rust.
  3. Measure instructions per step with valgrind.
  4. Close the gap.
  This gave 4x on his BSS sim (10-27). Another good loop: "theoretical throughput limit? how
  close are we? get closer without differences larger than float precision".
  His warnings:
  - LLMs have poor research taste for NN training: they over- and under-update on 15-minute
    experiments and leave silent changes (a hidden 5% random-action rate in his Gen 1 starter).
  - Specify the fuzz bar explicitly (for example 100x speed and under 1 divergence per 100k games).
  - Restart sessions that are context-rotted.
- **Fit for ppokemon-rl:** process advice. Impact M, effort L.

## Set mutations

### What nessiedev actually described (logs)
- **Proportion:** "50% of my self-play games were with 'hackmons' (not official hackmons, some BS
  I made up)" (10-14). "My training sample is basically 50% ~1000 human teams (w/ guessed
  spreads), and 50% totally random bullshit, including mons that don't exist" (11-04).
- **Exact recipe (11-04 16:52):** "I don't give species as a feature. Half my sample was played
  with mons that are based on a real mon, but have:
  - their stats multiplied by 1+N(0,1/20)
  - their typing changed with probability 5%
  - some illegal move from a pool with chance 5%
  - or an illegal ability 5%."
- **Base teams:** about 1,000 human teams, with spreads guessed from Showdown usage stats plus
  heuristics such as "sash mons basically always go max speed and offense" (11-04). He did "a
  bunch of remixing of them (even before getting into the weird fake-mons stuff)" (11-06). He
  explained neither "remixing" nor what "pool" the illegal moves come from. "You don't need a
  huge number of good teams, learning that bad teams have disadvantages is useful too" (11-06).
- **OTS only:** "I wouldn't do this for CTS" (11-04), because in CTS illegal sets would wreck set
  guessing: "you might have a totally won game but you throw because you're trying to cover for
  like, extremespeed snorlax" (10-27).
- **Purpose and evidence:**
  - Everything becomes "in distribution", since the mutated half could have generated any team.
  - Nessie plays unseen tournament teams about as well as seen ones, except cheese (11-04).
  - It is "happy w/ off-meta teams" (10-22).
  - He expects day-one strength in a new regulation after 4-6 hours of fine-tuning (11-04).
- **Known gap the mutations didn't cover (10-14):** "I didn't think to include truly terrible
  sets like detect + protect, or pokemon with only 2/3 moves… Or like, swords dance and 3 special
  attacks." Because similar moves never appeared together, the net never learned that they are
  redundant. This blind spot surfaced when teambuilding hill-climbed into protect+detect Sylveon
  (10-14, 10-22). His attempted fix (the monotonicity and equality losses in idea 23) was
  impractical; the obvious data fix is to include degenerate sets.
- **Limits:** abilities with unique effects (Neutralizing Gas, Dondozo's ability) are
  "not representable" without extending the one-hot, and aren't modelled in his mechanics
  (10-15, 11-04).
- **Ambiguity:** "1+N(0,1/20)" could mean standard deviation 0.05 (the project's reading, base
  100 → mostly 90-110) or variance 1/20 (standard deviation about 0.22, base 100 → mostly
  56-144). He's a mathematician, so the variance reading is plausible. **Ask him.**
- DIRECTIONS.md (relayed remarks [6]) also lists held items among the mutated attributes; the logs
  I read don't mention items.

### How the project's version compares (`src/ppokemon_rl/teams.py` at 2287a12)
**What matches:**
- Base-stat noise N(1, 0.05), clamped to 1..255, applied to every species in the pool and its
  other formes (so Megas too) via engine R05 `species_overrides`. This matches if his 1/20 is a
  standard deviation.
- 5% single-type swap (one type slot replaced by a random one of the 18 types). Matches.
- Off-pool moves and abilities: swaps draw from the pool's vocabulary, padded with random-team
  sets when the pool has fewer than 20 items. That resembles "illegal move from a pool".
- The README example uses `--mutate-frac 0.5`, matching his 50%.

**What differs:**
1. **The species is visible to the net.** The transformer feeds a learned `species_emb`
   (32-d), the *unmutated* dex `species_feat` (base stats/100 and types), and the R05 base stats
   (`transformer.py:354-362`). Nessie has no species feature at all, which is what makes mutated
   Pokémon look like any other Pokémon to the net and forces it to reason from stats, types,
   moves and abilities. With an identity embedding plus clean dex features, the net can memorise
   species and treat the mutations as noise. That undercuts the whole point (generalisation and
   day-one strength on new formats). **Biggest gap.** Options: drop `species_emb` and the dex
   `species_feat` (keep the R05 stats); apply dropout to them; or zero them in mutated battles.
   Also check that the type embedding (`ty_ids` from the observation) reflects overridden types.
2. **Probabilities:** item, ability and move swaps each fire at 8% per Pokémon; his rate is 5%.
   The project also mutates items (except Mega Stones), which he didn't mention.
3. **Extra stat-point noise:** the project adds Gaussian noise (sd 4) to stat points. It isn't in
   his description, but it's a harmless legal stand-in.
4. **Too few variants:** `build_species_overrides_list` makes at most **32** distinct mutated
   dexes, shared across slots and redrawn only every `refresh_every` (200) updates. His wording
   suggests fresh draws per game, possibly per Pokémon. The project's overrides are per species
   per battle (both sides' copies of a species share one mutation). Fine as a mechanism, but 32
   variants per 200 updates is much less diversity.
5. **The two mutations don't line up:** set mutations attach to `mutate_frac` of *pool entries*;
   R05 overrides attach independently to `mutate_frac` of *env slots*. At 0.5, about 25% of games
   get both, 25% get neither, and the rest get one. His half of games are uniformly "hackmons".
   This is probably harmless, but it's not the same recipe.
6. **Defaults are off:** `mutate_frac` defaults to 0.0 in `ppo.py`, `exit_distill.py` and
   `value_ft.py`, and to 0.40 in `distill.py`. Mutations only happen if the run asks for them.
7. **Synthetic VGC pools turn off the key ingredient:** with `--teams vgc`/`vgc_mix`, swaps are
   forced to 0 (`eff_swap = 0.0`), leaving only stat-point noise and R05. That drops the
   illegal-move and illegal-ability exposure that makes up most of his recipe.
8. **CTS:** he explicitly avoids mutations under CTS. The project allows `--mutate-frac` in CTS
   modes of `exit_distill`/`value_ft`. Under CTS, at least move, ability and item swaps should be
   off (they corrupt the belief heads' species-to-set priors).
   - R05 changes are also invisible to the Bayesian spread tracker: `belief.py`/`search.py` never
     read `species_overrides`, and search uses "ONLY public Pokédex species base stats"
     (`search.py:346`).
   - So in mutated battles, speed-order and damage filtering run on wrong base stats. Keep mutated
     battles out of any run that uses the tracker, or feed it the overrides.
9. **Base team breadth:** his ~1,000 human teams (remixed) versus the project's **20-team** RC
   pool plus random or synthetic teams. The mutations were meant as a supplement to a broad real
   pool, not a substitute for one.
10. **No degenerate sets:** he wishes he had included Protect+Detect, 2-3-move sets and Swords
    Dance with special attacks. The project's move swap even avoids duplicate moves, but it never
    deliberately creates redundant or empty sets.
11. **No mid-game starts:** his diversity also came from random mid-game positions with random
    field, status and boosts (idea 9). The project has none.

**Verdict:** the project reproduces the *numbers* (N(1, 0.05) stats, 5% types, 50%) but not the
*mechanism that makes it work*: Nessie hides species identity, so mutated Pokémon are fully in
distribution. Next steps, roughly in order:
1. Confirm what N(0,1/20) means.
2. Remove or dropout species identity features, at least in mutated battles.
3. Draw R05 variants fresh per battle, or use far more than 32.
4. Use swap rates of about 5% and keep illegal move/ability swaps on in synthetic pools.
5. Add a few percent of deliberately degenerate sets.
6. Disable set swaps in CTS and keep R05 battles away from the belief tracker.
7. Grow the real base pool well beyond 20 teams.

## Advice they gave others
- **Bootstrapping** (Cora, 10-12): random-play games are enough to learn "click big damage" (>80%
  vs random), then self-play rounds improve steadily. Replays aren't a route to an objectively
  stronger model; he keeps his for an exploiter or bot detection (10-23).
- **Engine** (Su(2), 10-24): code none of the sim yourself. Have an LLM write it plus a fuzzer that
  reconciles with Showdown; without the fuzzer "they will get lost and write lots of bugs". Wrap
  Showdown's RNG calls for exact checks (batista, 11-05). Represent every legal move, forme,
  ability and item in fuzz games (alche, 11-01). Rewrite Showdown "in rust, with a fuzzer" (zxc,
  10-21). Profile before optimising the sim, since net inference dominates (alche, 11-04).
- **Data reuse:** with policy play, reuse each datapoint once or not at all, keeping only a slice
  to compare on. With search play, squeeze every datapoint; he did 10-20 epochs (10-23).
- **Value + search** (alche, 11-06): you'll have 2-4 orders of magnitude less data than the PPO
  people, so use many tricks to get the most from it.
- **Search depth:** for training, depth 2 is rarely worth it; selective deepening beats blind
  depth-2 (LordNimnim, 10-19).
- **Aux heads** (Shao, Ostro, 11-02): backprop them into the trunk, but budget their losses.
- **Seeding rare mechanics** (LordNimnim, 11-02): start positions where the mechanic is already
  active rather than forcing the click.
- **Luck-corrected CE labels outside [0,1]** (sauce, 11-07): safe only with about 1 epoch, since
  there's no stationary point.
- **HL-Gauss** (batista, 11-07): first called it a noisier CE, then retracted; it may help by
  expressing evaluation uncertainty.
- **Plateau claims** (batista, 11-07): Claude is bad at diagnosing why a run worked and
  overconfident in pet theories.
- **Team strength statistics** (Jonen, Yeray, 10-20, 10-24): random-pairing win rates reward
  farming the pool. Fix the opposing population or solve the matrix game.
- **Rating** (10-27, 11-04): non-transitivity breaks Elo; show crosstabs; don't attach emotional
  value to #1; "People should want to be the very best, not trick some judge".
- **Exploiter bots** (Astera, 10-26): exploiting wins only while the opponent doesn't
  counter-adjust.
- **Credentials:** be careful giving an agent a funded API key; keep secrets off vast.ai machines.
- **Older formats** (celo.turk, 10-28): the "standard formula" gets a newcomer to "good" without
  domain or ML expertise.
- **Strategy for humans:** players click Protect and Fake Out too often when Protect is 100%, but
  not enough at ≤33% (10-13). Sleep moves at 60-75% are worth trying often (10-16). Bots stay in
  with lowered stats and switch out boosted far more than humans (10-28). Reg M-C is "a weather
  and terrain war" (10-24). Contempt in teambuilding is good: an even 45/55 matchup spread beats
  a high-variance 55% average (Jensen's inequality, 10-16).

## Opinions, claims and disagreements
- **Equilibrium vs exploitation** (various): Nessie never exploits, "trying to bleed as little as
  possible when playing against God" (11-02). He says top humans are low-loss but highly
  exploitable; the top ~50 crush the next 500 mainly through exploitation and stronger teams
  (10-13, 10-16). Pokémon is "solvable, like poker" in the Nash sense (11-09). Nessie would still
  beat nearly any human if it announced its move distribution each turn (11-09).
- **Disagreement with algo-baker** (10-17) over analysis tools: he called any tool that hides
  that several moves can be equally good under Nash "counter-productive" for understanding.
  algo-baker called that "ridiculous". It turned heated; he cited his poker and ladder
  credentials, and both dropped it.
- **Analysis tools:** critiqued StockKarp, WISP and Yeray's tool for wrong evaluations (a
  guaranteed win rated 12%; >100% win chance; grading a top player's regional final as a 74%
  cumulative blunder). Says charging money for tools risks backlash and should follow "the
  lichess model". He has a WASM in-browser analysis bundle and editor, withheld until credible
  open weights exist (10-16).
- **With sauce** (10-13): sauce claimed an adversarial bot will always score 70% even at the
  limit. He: no; zero KL between static and depth-1 values implies the true value function (or
  0.5, or a mix of the two).
- **"Search matters more than the net"** (Meshy, 11-01): "no". He thinks a good network/eval
  matters more, though he also credits search for Nessie (10-30).
- **Xemor's singles-vs-doubles claim** (10-28): he says the evidence leans the other way. Any
  metagame with a $1,000 one-month bot competition would produce a superhuman winner.
- **90% win rates:** impossible in VGC (hax, Rock Slide); maybe possible in some singles via stall
  (11-06). Superhuman means no human can score above 48% in the long run under fair conditions
  (11-06). Top bots "are superhuman already" in randbats and VGC (10-26). He calls
  mikumiku/Nessie superhuman "for sure", Wolfe_alt and Mocca probably, and Jaxcalibur too in a
  different format (10-27).
- **Pokémon is not finite** (Astera, 10-28): PP plus Struggle don't bound games; switching
  forever and PP recovery mean you need repetition or no-progress rules. Zugzwang is common. The
  Sucker Punch endgame: with n PP you win n/(n+1) by picking a uniform turn to Kowtow; with
  infinite PP there is no Nash.
- **Anti-cheat:** more optimistic than most. Chess and poker survive bigger incentives, detection
  will improve, and dooming risks being self-fulfilling. Engine-loss charts work as "centipawns"
  for Pokémon (10-28). Bots should get a separate leaderboard (10-31, 11-07).
- **Openness:** shares sims only with people he trusts. Hasn't given anyone access to Nessie, but
  will release everything if paid tools create an unequal field (10-13, 10-30). Called Hibiki's
  open-weights release premature and its claims wrong or disingenuous (11-05). Expects a public
  bot as good as the best private ones within 3-6 months (10-22).
- **Deckbuilding vs teambuilding:** he thinks TCG deckbuilding is easier, since it's a smaller,
  chunkier space while EV spreads have sharp edges (10-16). Teambuilding is "turn -1" with 10^big
  options, a matrix game; Bo3 and Bo1 equilibria differ (11-03).
- **LLMs:** Sol 6.1 "worse than useless" for making code fast; Claude made more progress in 30
  minutes (10-26). Fable 5.2 and "Slopus" seem deliberately nerfed for NN training design, which
  he thinks is good, citing labs' motives and recursive-self-improvement risk (11-14, 11-15).
- **Policy vs search shares:** "most people have found most success with the big-data no-search
  approach. I found more success with search" (10-15). Eval+search is under-explored (10-29).
- **Jax/GPU sims** (10-20): "dark magic"; he doesn't know what makes branchless batched sims
  efficient for doubles.

## Resources they shared
- Trick Room website (a matchup analyzer from Braindean), 10-13:
  https://www.smogon.com/forums/threads/trick-room-website-a-matchup-analyzer-and-more-to-come.3789736/
- Iterated rock-paper-scissors exploitation paper, 10-18 and 11-04: https://arxiv.org/pdf/2003.06769
- pokeuraou (a specialist bot that searches during self-play; no weights), 10-19 (via Yeray):
  https://github.com/Ikazuchisdiary/pokeuraou
- WISP self-play VGC bot and reviewer, critiqued 10-22:
  https://www.smogon.com/forums/threads/wisp-a-self-play-vgc-doubles-bot-for-reg-m-c-bo3-released-as-a-practice-partner-and-game-reviewer.3790144/
- vgc.bot bot-arena instructions, 10-26: https://vgc.bot/llms.txt ; bulk archives:
  https://vgc.bot/api/archives (from alche/pelle, 11-03)
- A forced-win endgame replay test case (turn 17; turn 22 for the 1v1), 10-24:
  https://replay.pokemonshowdown.com/gen9championsvgc2026regmcbo3-2694910618
- KataGo paper: "my main inspiration" (10-27; no URL)
- chessprogramming.org and Magic Bitboards, 10-29: https://chessprogramming.org/ ,
  https://chessprogramming.org/Magic_Bitboards
- Maia chess (human-like play at a target level), 10-30: https://www.maiachess.com/
- PS bot projects forum, 11-02: https://www.smogon.com/forums/forums/ps-bot-projects.1059/
- missingno-zero writeup (randbats in old gens; "the Jaxcalibur formula works on older gens
  too"; better after dropping search from training), 11-02:
  https://github.com/nickgreenquist/missingno-zero/blob/main/missingno-zero.pdf
- openVGCengine (Hibiki's open weights), 11-06 (link posted by sauce):
  https://github.com/HibikiDev/openVGCengine
- LLMs playing Pokémon blog, 11-06: https://blog.doubleword.ai/llms-play-pokemon
- Poker solver author's thread, 11-07: https://x.com/OlegOstroumov/status/2119111418402251135
- HL-Gauss paper (from Spreek, discussed by him), 11-07: https://arxiv.org/abs/2403.03950
- Singles game breakdown video, 11-01: https://www.youtube.com/watch?v=XYH_lu5R3H0
- His own Smogon thread (referenced 10-30), "Nessie123: An OTS VGC bot that topped the Reg M-C
  Bo3 ladder":
  https://www.smogon.com/forums/threads/nessie123-an-ots-vgc-bot-that-topped-the-reg-m-c-bo3-ladder.3789213/

## Questions worth asking them
1. In "stats multiplied by 1+N(0,1/20)", is 1/20 the standard deviation or the variance? Are
   draws per Pokémon or per species, fresh every game, and applied to both sides?
2. Are the 5% type, move and ability changes per Pokémon per attribute, and are items mutated
   too? What "pool" do the illegal moves and abilities come from: all moves, or the meta's
   moves?
3. What did "remixing" the ~1,000 base teams involve: swapping Pokémon between teams, swapping
   sets, re-spreading? Roughly how many distinct teams did Nessie see?
4. With no species feature, how does the net represent Megas, formes and species-locked
   mechanics? How did you guess spreads for the 1,000 human teams?
5. Exactly which value targets do you use: search value, final result, an exponentially weighted
   mean of later static evaluations? With what weights, and how many epochs (10-20, or "about
   100")?
6. What is the exact deepening priority (DIRECTIONS.md cites reach² × entropy)? How do you
   allocate between the root matrix and deepening?
7. How do you budget aux-head losses, and which of the ~30 heads mattered most?
8. How does the preview net handle the 90×90 preview (which subset is searched for its labels)?
9. How is luck adjustment done for gating?
10. For CTS, which belief design won (hard deductions or learned history), and how strong is
    NessieCTS?
11. Did the 1v1-model aux trick help beyond Gen 1? What became of the "dark magic" idea?
12. Did adding degenerate sets (Protect+Detect, 2-3 moves) fix the teambuilding blind spots?
