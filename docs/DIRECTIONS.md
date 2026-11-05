# Directions from mikumiku37 and Nessie123

Two bots reached #1 on Showdown's Regulation M-C ladder in September and October 2026. That's
the format our engine plays: Champions doubles with open team sheets. This note covers how
each bot is built, based on what its author has posted, and what each idea would take here.

**About the sources.** Neither bot has published code, weights or a full technical writeup,
though both authors say a writeup is coming. Everything below comes from the authors' own posts
in their Smogon threads [1, 2], plus remarks nessie_dev made on Discord [6]. The Discord remarks
reached us second-hand and aren't public. For mikumiku37 it also draws on the Jaxcalibur
writeup [3], whose design mikumiku's author says it adapts. Ladder results are self-reported and
aren't controlled comparisons. Sources were read on 2026-11-04; the Nessie thread was reread and
the Discord remarks added on 2026-11-05.

## At a glance

| | Our agent (selfplay-001) | mikumiku37 [1] | Nessie123 [2] |
|---|---|---|---|
| Author | | Shao | nessie_dev |
| Result | 93.5% vs random | #1 Reg M-C Bo1, 1857 Elo (Oct 1) | #1 Reg M-C Bo3 open sheets, briefly (Sep 28) |
| Network | MLP over per-Pokémon rows, 2.1M parameters | transformer, about 8.7M parameters | not described; about 1.5M parameters, with policy, value and auxiliary heads |
| Action head | a choice's logit is the sum of each slot's logit | slot 1 first, then slot 2 conditioned on it through a pairwise term | not described; it proposes search's candidates |
| Training | PPO self-play, reward only at the end | PPO against a league, reward only at the end | self-play with moves chosen by search; the value head learns from search values, results and later evaluations |
| Opponents | the current policy | half the current policy, half past snapshots weighted toward hard ones | not stated |
| Teams | `random_team` (the fuzzer's generator) | about 1,260 public tournament teams | about 300 tournament teams on the ladder; half of training games mutate base stats, types, abilities, moves and items |
| Auxiliary heads | none | none mentioned | many, all predicting what happens next |
| Games trained | 138,203 | about 330 million | about 375,000 |
| Compute | 15.5 minutes, RTX 4060 Ti | 48.3 hours, one RTX 5090 | about 20 hours on an M4 Mac Mini, plus about $120 of cloud compute |
| Search in play | none | one-turn 8×8 payoff matrix per sampled world | lazy double oracle with chance branching and selective deepening, about 10,000 network calls a second on one core |
| Simulator | ppokemon engine (Rust), driven from Python | its own Rust engine, about 650x faster than Showdown | not named |

The two bots sit near opposite ends of the same design. mikumiku runs cheap search on a policy
trained by massive model-free self-play. Nessie runs heavy search, and the moves it picks become
the training data for a tiny evaluator: 880 times fewer games, on a Mac Mini. nessie_dev sees it
the same way: basically the same approach, with big data and RL on one side and small data and
auxiliary targets on the other [6].

## mikumiku37

Shao announced it on 2026-10-02 [1, post 1]. It accepts Bo1 challenges with open team sheets.

**Network.** A small transformer of about 8.7M parameters, trained from scratch [1, post 1]. Its
inputs are the battle from its own side plus static dex data (types, base stats, move data).
It has no damage calculator, usage statistics or speed-order resolver. The thread doesn't give
layer counts, widths or the input encoding. The design is adapted from Jaxcalibur (see below),
with extra modeling for doubles.

**Action head.** A joint action covers both active slots, and each slot's action includes its
target. Slot 1 is predicted first. Slot 2 is then predicted conditioned on slot 1's choice
through a pairwise term, with legality masks over the pair [1, post 19].

**Training** [1, posts 1 and 19]:
- PPO with only the end-of-battle reward, and no human replays.
- League: about half of games are against the current policy, the rest against past
  snapshots. Snapshots are weighted toward those the policy still struggles against
  (prioritized fictitious self-play, PFSP).
- Shao hasn't tested the league against pure self-play. He keeps it as insurance against
  being exploited and forgetting, and says pure self-play might be better.
- Teams: about 1,260 public tournament teams from Reg M-B and M-C, some with guessed stat
  spreads.
- Scale: 8,192 battles in parallel, 32 steps each per update (about 262,000 samples per
  update).
- Speed: collection runs at about 100,000 steps per second including network inference. The
  PPO gradient step takes about 70% of wall time, so learning is the bottleneck, not the
  simulator.
- The checkpoint that reached #1 had played about 330 million games in 48.3 hours on one RTX
  5090. That's about 1,900 games a second.
- Its engine plays about 7,000 random battles a second on one core.

**Search at play time** [1, posts 1, 3 and 19]:
1. For each decision it samples 16 worlds.
2. In each world it builds a payoff table: its top 8 joint actions against the opponent's top
   8 replies.
3. To score a cell, it steps the real engine with both joint actions under several random
   seeds and asks the value net about the next turn's position. There's no rollout.
4. It averages the value over seeds and worlds.
5. It solves the table with regret matching, blending worst case with expected value.

Search depth is one turn; it doesn't build a tree. With 4 seeds per cell, outlier rolls caused
odd plays; it now uses 16, and Shao says 64 to 128 would be ideal. Deeper search in endgames
scored about 51.4% from endgame starts, which Shao judged not significant and not worth the
compute.

**Results.** The network alone peaked at 1747 over 100 games. With search it went 248-110
(69.3%) and reached #1 in its 358th game, at 1857 Elo and 81.2% GXE [1, post 1].

**Not stated:** the input encoding and layer sizes, how hidden information (opponent stat
spreads, unrevealed reserves) is sampled into worlds, and team preview.

## Jaxcalibur, the design mikumiku adapts

A Gen 9 Random Battles (singles) bot that held #1 on that ladder in August 2025 [3]:
- **Engine:** reimplemented in pure JAX, so thousands of games run in parallel on the GPU.
- **Network:** an 8.5M-parameter non-causal transformer with pre-RMSNorm. Each token type
  (Pokémon, moves, events and so on) gets its own MLP weights, a position-based mixture of
  experts.
- **Tokens:**
  - 1 for the field
  - 2 for the active Pokémon
  - 5 for the candidate moves (plus Struggle)
  - 6 for its own team
  - 6 for the opponent's team (masked until revealed)
  - 16 for recent events
  - 24 matchup tokens, one per pair of its Pokémon and an opposing Pokémon, holding damage
    calculations. These join the residual stream halfway through the network.
- **Policy:** logits are read off the tokens themselves. Each team-slot token gives one logit
  (switch to it), and each move token gives two (use it, or Terastallize and use it).
- **Value and auxiliary heads:** the value head predicts the win probability. Auxiliary heads
  predict each opponent Pokémon's item, ability, moves and Tera type, and the opponent's next
  action. The next-action head made the bot substantially stronger.
- **Training:**
  - PPO with GAE; the reward is 1 for a win and 0 for a loss, undiscounted.
  - Besides the entropy bonus, a "zero-avoiding" term (a KL toward the uniform policy) keeps
    rarely right moves like Encore from dying out.
  - Pure self-play: about 100 million games in about a week on one H100, with no search
    during training.
  - Smaller networks trained longer beat bigger ones trained for fewer steps.
- **Search:**
  - pUCT modified for simultaneous moves: edges are sampled toward positive advantage, which
    approaches regret matching.
  - Each simulation uses its own random seed instead of branching on chance.
  - Worlds are sampled from the network's predictions.
  - Depth 4, with 20,480 rollouts over 32 worlds. The author estimates search adds 100 to 150
    Elo.

## Nessie123

nessie_dev announced it on 2026-10-03 [2, post 1]. It accepts Bo3 challenges with open team
sheets and draws from a pool of about 300 teams. These are the Baltimore Regional's open team
sheets for teams that went 6-2 or better, some with imputed stat points.

It can play any team, including Pokémon that don't exist; the author's example is a Grass-type
Sneasler. It's trained for open team sheets, and Bo1 or Bo3 makes little difference to it [6].

The Smogon thread is light on detail, and the author held the rest back for a later writeup
[2, post 9]. Most of what follows on mutations, value targets and search comes from the
Discord remarks [6].

**Network.** An evaluator of about 1.5M parameters, with a policy head, a value head and many
auxiliary heads [2, post 1; 6]:
- The policy head proposes the candidate moves that search starts from.
- The value head learns from three targets: the search's value of the position, the final
  result, and an exponentially weighted mean of the static evaluation over later turns.
- Each auxiliary head predicts something about the future:
  - future weather and terrain
  - which Pokémon will deal how much damage to which
  - each player's next moves
  - how long each Pokémon will survive
  - how long the game will last
  - how much uncertainty (entropy) the next turn will resolve

  The post says the list goes on.

A position is packed into about 750 bytes, with flags stored as bits [6]. The architecture,
its inputs and the policy head's training target haven't been described.

**Training** [2, post 1; 6]:
- About 375,000 self-play games, with moves chosen by search, so the labels are high quality.
- Half of self-play games mutate the teams [6]:
  - each base stat is multiplied by a draw from N(1, 0.05)
  - a small fraction of types, abilities, moves and held items are changed at random

  So these games include Pokémon that don't exist. The aim is a smoother sampling of the space
  the author cares about, so the network generalizes instead of memorizing. In the thread this
  is a single sentence [2, post 1]. A reader asked how 50% was chosen and whether artificial
  sets hurt play on real teams, and got no answer there [2, post 8].
- Games use a near-perfect-information variant: stat points are revealed to the opponent once
  leads and reserves are picked.
- Compute: about 20 hours on an M4 Mac Mini plus about $120 of cloud compute.
- The author credits "three choices" for the sample efficiency without naming them in that
  sentence. From context they're probably search-guided data, auxiliary heads and mutations.
  None was ablated.
- The author describes Nessie as going from value to policy. By our reading, that means its
  moves come from search over the value net, not from a policy trained directly. The author
  calls the route viable but a huge tradeoff, without saying what the tradeoff is [6].

**Search** [2, post 1; 6]:
1. **A lazy double oracle.** Each side starts with a few candidates from the policy head, and
   the small matrix is solved. Its support is often smaller than the matrix. Each new candidate
   is then scored only against the other side's moves in the support, not against every
   candidate.
2. **Pruned candidates.** Until the endgame (2v2), it doesn't consider every legal choice.
   Moves aimed at the ally are skipped except where they can pay off: abilities that benefit
   from the hit, healing moves, draining moves, and pivot moves (so a pivot can't fail).
3. **Chance branching.** For each joint action it branches on the chance events that matter,
   each with its probability:
   - secondary effects (does Shadow Ball's stat drop happen?) and misses
   - any attack that can KO: a KO branch, and a non-KO branch using the median non-KO roll
   - critical hits, when a crit changes the damage by more than 30% of the target's HP

   Every other damage roll is the median, rounded up (often the 9th of the 16 rolls). So a cell
   needs no random seeds.
4. It evaluates the leaves and sums them weighted by probability to get the cell values.
5. It solves the matrix game for both sides' equilibrium strategies.
6. **Selective deepening.** It deepens the root's leaves in order of roughly (chance of
   reaching the leaf)² × (entropy of the leaf's static evaluation). On turn 1 the leaves
   average a depth of about 1.6; at 3v3 or 2v2 they often reach 3 to 5.
7. It plays by sampling from the equilibrium, with no attempt to exploit the opponent.

**Speed** [6]:
- About 10,000 network calls a second on one CPU core.
- From the opening down to about 3v3, about 90% of search time goes to feature encoding and
  network inference, and about 9% to mechanics and game-tree bookkeeping.
- On the ladder it takes about 30 s on early turns and less later. Courtesy rules make it
  answer faster when it rates its win chance above 92% or below 8%, or when the best move is
  pure and more than 5% better than the second best.

**An example.** A screenshot of Nessie's search viewer, which the author shared [6]:

![One turn of Nessie's search: a 12×12 payoff matrix with a 4×3 equilibrium support, and one cell broken into its chance outcomes](images/nessie-search-example.png)

- **Top:** one turn's payoff matrix, as side A's win estimate, for 12 candidates a side. The
  equilibrium support (boxed) is A1-A4 against B1-B3. Beside each off-support candidate is
  how much worse it does against the other side's equilibrium mix: from −0.93 to −14.22 points.
- **Dashes** are cells never scored: most late candidates were scored only against the support.
  95 of the 144 cells were scored. A6, B5 and B9 have fuller rows and columns, probably because
  they were in the support for a while (our reading).
- **Bottom:** one cell (A1 against B2, 51%) broken into its six chance outcomes. Area is
  probability and colour is A's win estimate. The largest outcome (47%) was searched about two
  turns deeper; the others are static evaluations. The selected outcome, at 6.3%, is the one in
  which Garchomp's Rock Slide misses Tsareena. The panel labels the node "Sampled chance",
  which isn't explained.

**Results.**
- In endgames of 2v2 or fewer, the search reaches terminal positions almost everywhere. It
  agrees within about 0.5% with a strict solver that enumerates every damage roll [2, post 1].
- It runs on one CPU core of the Mac Mini, with no GPU.
- At team preview it rated itself slightly behind on average (48-52).
- The author calls the ladder harness crude in its handling of hidden information.

**Equilibrium sizes** [2, post 24]. A doubles turn has over 100 legal choices, of which over 40
are not nearly always bad. Yet the equilibrium's support has a median of 3 choices. It's a
single choice in about 31% of positions and 5 or fewer in about 92%. Small candidate sets
are enough.

## Where they agree

- **Root search is a matrix game.** At the root, both solve a one-turn simultaneous-move
  matrix game for a mixed strategy, using the policy to propose candidates. Neither plays the
  network's raw policy on the ladder.
- **Real teams.** Both train or play on real tournament teams, not random ones. Nessie also
  mutates half of its training teams, so it plays Pokémon that don't exist.
- **Reward only at the end** of a battle (stated for mikumiku and Jaxcalibur).
- **Small networks** of 1.5M to 8.7M parameters. The strength comes from either the scale of
  self-play or search.
- **A purpose-built fast engine.**

## Directions for our bot

Where we are: selfplay-001 played 138,203 battles in 932 s. 67% of that time went to collecting
rollouts, 20% to PPO updates and the rest to evaluation, so we're bound by collection, the
reverse of mikumiku. The run plateaued over its last 100 updates, and its policy-update size
(KL) was climbing toward the early-stop limit.

The directions are in order of value for effort. The first four touch only this repository.

### 1. A league of past checkpoints (mikumiku)

Play about half of training battles against frozen past checkpoints, weighted toward the ones
the current policy does worst against, for example in proportion to (1 - win rate)². This goes
straight at the plateau.

We already have most of the pieces:
- checkpoints every 25 updates
- `Arena` pairings by player
- a `collect` that records only the learner's decisions, so a snapshot's moves are dropped
- `play_match` for keeping win rates current

Add learning-rate decay at the same time. Measure with `ppk-eval` against fixed old
checkpoints, not the in-training "vs previous" figure, which can't resolve gains over 10
updates.

**Tried on 2026-11-04: no gain at 300 updates.** `ppk-train --opponent league` (`league.py`)
does the above with (1 - p)² weights. Snapshots are taken every 10 updates, and all snapshots
share one vmapped forward per round. Three 300-update runs on the PC were compared with
selfplay-001 (self-play, constant learning rate):

- decay-001: self-play with the learning rate decaying from 3e-4 to 3e-5
- league-const-001: the league at a constant learning rate
- league-001: the league with decay

Each match is 1,000 battles (±3.1%):

| Final checkpoint | vs random | vs selfplay-001 @100 | vs selfplay-001 @200 | vs selfplay-001 final |
|---|---|---|---|---|
| selfplay-001 | 93.0% | 62.4% | 57.6% | |
| decay-001 | 91.4% | 62.4% | 56.5% | 50.1% |
| league-const-001 | 90.3% | 60.4% | 51.7% | 47.9% |
| league-001 | 90.9% | 61.0% | 51.1% | 44.9% |

Decay cut the end-of-run KL from 0.035 to 0.004 but didn't change strength. So the climbing
KL wasn't what capped selfplay-001.

The league didn't help either. selfplay-001 beat league-001 55.1% of the time, at the edge of
significance. Two things count against the league at this length:
- Its learner sees 25% fewer decisions per update, because it learns from only one side of a
  league battle.
- Its updates take about 20% longer.

At 140,000 battles, forgetting doesn't look like what limits the agent: every run beats the
old anchors by about the same margin. The league stays available for much longer runs, where
mikumiku uses it. The plateau points more at what directions 2 to 5 change: training teams,
learning signal, action head and scale. These are single runs with one seed each.

### 2. Real teams, plus mutations (both)

`random_team` is the fuzzer's team generator: random legal sets, far from what's played.
`Env` takes lists of set dicts, the format Showdown team strings unpack to
(`../ppokemon-engine/crates/py/src/lib.rs`). So a pool of tournament teams converts directly.
Reg M-C uses open team sheets, so the sets are public.

- Add a team pool, and sample both sides' teams from it per battle.
- Follow Nessie and mutate half of training teams so the policy doesn't overfit to the pool.
  Nessie multiplies each base stat by N(1, 0.05) and changes a small fraction of types,
  abilities, moves and items [6].
- Set dicts can express part of that:
  - **Abilities:** the engine accepts one the species can't have. Checked on 2026-11-05: a
    Tyrantrum with Gluttony played a battle to the end.
  - **Moves:** ones outside the species' movepool probably work too, but that's untested.
  - **Items and stat points:** ordinary set fields. Stat points are the legal stand-in for
    Nessie's base-stat noise.
  - **Base stats and typing:** set dicts have no field for them, since the species fixes both.
    Requested on 2026-11-05 as engine task R05, queued behind R04 and P09:
    `Env(..., species_overrides=...)` gives a battle its own base stats and types, like a
    Showdown mod. It also adds an observation block after offset 1486 with own base stats
    and foe types and base stats; existing offsets don't move. `record()` refuses an
    overridden battle, so `SampleWriter` has to skip those battles.
- Keep some `random_team` battles in the mix, and evaluate on held-out real teams.

### 3. Auxiliary heads (Nessie, Jaxcalibur)

In self-play every target comes free from the rollout:
- the opponent's next choice: both sides are ours, so we have its choice string and can encode
  it with `ChoiceEncoder` from its own observation
- each Pokémon's HP change by the next decision, read from the next observation
- which Pokémon faint next turn
- turns remaining
- next turn's weather and terrain

Each target becomes a small head on the trunk, with its loss added to the PPO loss at a small
weight. Jaxcalibur found the opponent-action head made the bot substantially stronger. The
heads should also sharpen the value head (explained variance 0.56 at the end of selfplay-001),
and search depends on the value head.

**Tried on 2026-11-05: a small gain, now on by default.** `auxiliary.py` adds six heads:
- `opp`: the opponent's choice in the same round, scored over its legal choices like the
  policy
- `hp` and `faint`: each Pokémon's HP change and whether it faints by the side's next
  decision, matched by team index because switches reorder the slots
- `turns`: log(1 + turns left), for battles that ended normally
- `weather` and `terrain`: which one is up at the next decision

The loss weight is 0.1 (`--aux-coef`). Two 300-update runs on the PC were compared with
decay-001, which is the same run without heads:
- aux-001: all six heads
- aux-opp-001: the opponent head only

Each match is 1,000 battles (±3.1%):

| Final checkpoint | vs random | vs selfplay-001 @100 | vs selfplay-001 @200 | vs decay-001 |
|---|---|---|---|---|
| selfplay-001 | 90.2% | 63.1% | 55.6% | 49.9% |
| decay-001 | 91.5% | 63.6% | 55.6% | |
| aux-opp-001 | 92.2% | 65.2% | 58.3% | 52.7% |
| aux-001 | 93.1% | 67.8% | 59.4% | 53.6% |

aux-001 also beat aux-opp-001 53.9% of the time, and selfplay-001 52.3%.

- **The gain is small but consistent.** All heads add about 4 points against both old anchors,
  and 53.6% head to head, just outside the noise. These are single runs with one seed each.
- **The other heads help the opponent head.** By the end, aux-001 predicted the opponent's
  exact choice 40% of the time, and aux-opp-001 37%.
- **The value head didn't improve.** Explained variance over the last 20 updates was 0.55 in
  all three runs, so the gain comes through the policy's shared representation. Policy
  entropy ended lower with heads: 1.16 against 1.36.
- **The cost:** the run took about 10% longer (1,176 s against 1,074 s). Collection and the
  update each took about 0.1 s more.

### 4. A pairwise term in the action head (mikumiku)

Our logit for a choice is the sum of its two slots' logits. The joint policy is therefore close
to two independent per-slot policies: slot 2 can't depend on slot 1's choice except through
legality. It can't express "attack if my partner Protects, Protect if my partner attacks", or
coordinate targets.

We already enumerate the legal joint choices and gather their components in `choice_logits`.
Adding an interaction is cheap:

- logit(a1, a2) = l1(a1) + l2(a2) + ⟨E1[a1] ⊙ W·h, E2[a2]⟩
- E1 and E2 are small learned embeddings of the slot actions, and h is the trunk state.

The same term works at team preview, between picks.

### 5. Rollout throughput (mikumiku, Jaxcalibur)

mikumiku trained on about 2,400 times as many games as selfplay-001, at about 13 times our game
rate. The engine isn't what limits us. In the engine's P04 benchmark it played about 1,400
random battles a second on one core (`../ppokemon-engine/docs/PERFORMANCE.md`), against our 148
battles a second of self-play. The limit is our Python loop: reading choice strings and stepping
envs one at a time.

On our side:
- rollout worker processes on tower's 18 allowed CPUs, kept off CPUs 10-11, feeding batched
  GPU inference
- more parallel battles per round

On the engine side, a batched step call that steps many envs at once and returns legal choices
as integers instead of strings. That would be an engine task for the supervisor, since we don't
edit the engine.

Do this before making the network bigger. Jaxcalibur found more training beats more
parameters, and at 138,000 games our network size isn't the limit.

### 6. One-turn matrix search at play time (both)

Start with mikumiku's simpler version:
1. Take the top K joint actions from each side's policy.
2. Score each cell by cloning the env, stepping both choices and evaluating the value net.
3. Solve the matrix with regret matching and sample from the result.

Nessie's numbers say K = 8 already covers most equilibria. Try it in `ppk-eval` first, to
measure the gain over the raw policy.

It runs into two engine limits:
- **Every clone draws the same rolls.** A clone carries its parent's random-number state.
  Stepped with the same choices, two clones always reach the same state (checked: 549 of 549
  cases identical). So a cell can't be scored over several seeds. mikumiku found even 4 seeds
  too noisy. This needs an engine feature such as reseeding a clone, which is an engine task.
  Nessie avoids seeds altogether: it branches on the few chance events that matter and uses
  the median damage roll for everything else [6]. That would need an engine that can force a
  chance outcome (a miss, a crit, a given roll). Ours can't do that either, so it's an
  alternative engine task, one that gives exact cell values instead of noisy ones.
- **A clone sees hidden information.** It holds the true state, including the opponent's stat
  points and unrevealed reserves. That's acceptable for self-play experiments, since Nessie
  trains in a near-perfect-information variant anyway. Honest play needs worlds consistent
  with what the side has seen, and `Env` can't be built from a hypothetical mid-battle state:
  it only starts at team preview from two teams. This is a second engine task.

Cost: at mikumiku's settings, 8 × 8 cells × 16 worlds × 16 seeds is about 16,000 engine steps
and value evaluations per decision. That's fine for evaluation, but too much for training at
our scale. Two of Nessie's choices cut the count: scoring new candidates only against the
current support (95 of 144 cells in its example), and pruning ally-targeted moves. Nessie
spends about 90% of search time on encoding and inference [6]. Expect the same here, so the
cells of a matrix should share one batched forward pass.

### 7. Self-play with search choosing the moves (Nessie)

Once search works, train on its output: its equilibrium as the policy target and the outcomes
as value targets. This is expert iteration, in the style of AlphaZero. Nessie's value head
learns from the search's value, the final result and an exponentially weighted mean of later
static evaluations [6]. Its policy head's target hasn't been stated, so the equilibrium target
is our reading. The author calls this route viable but a huge tradeoff, without saying what
the tradeoff is [6]. It's the sample-efficient route: Nessie reached #1 with about 375,000
games, under three times selfplay-001's count, on a Mac Mini. It's the biggest of these
projects and depends on 6.

### 8. A transformer encoder (Jaxcalibur, mikumiku)

One token per Pokémon, move, field state and recent event, with policy logits read off the move
and Pokémon tokens. That's the README's idea of scoring a move by its embedding, so what's
learnt about a move carries over between Pokémon. It comes last because both reports point at
training scale and search, not network size, as what limits strength.

### Suggested order

1. Directions 1 to 4: each is small, and they address the plateau, the training distribution
   and the learning signal.
2. Direction 5: it multiplies everything else.
3. Directions 6 and 7: they need two engine tasks first (reseed a clone; build a battle from a
   hypothetical state).
4. Direction 8.

## Open questions the promised writeups may answer

- **mikumiku:** input encoding and layer sizes, how worlds are sampled, team preview.
- **Nessie:** the network and its inputs, the policy head's target, when the double oracle
  stops adding candidates, what the "huge tradeoff" of training the policy from the value is,
  and whether the mutations and auxiliary heads were ablated.

## Sources

1. Shao, mikumiku37 thread, Smogon PS! Bot Projects. Posts 1 and 3 (2026-10-02) and post 19
   (2026-10-07). <https://www.smogon.com/forums/threads/3789199/>
2. nessie_dev, "Nessie123: An OTS VGC bot that topped the Reg M-C Bo3 ladder", Smogon. Post 1
   (2026-10-03), posts 9 and 24 (post 24 on 2026-10-04), and post 8, a reader's question.
   <https://www.smogon.com/forums/threads/nessie123-an-ots-vgc-bot-that-topped-the-reg-m-c-bo3-ladder.3789213/>
3. Jaxcalibur technical writeup. <https://jaxcalibur.github.io/>
4. pkmn.ai project list, which shows both as active since 2026 with custom engines.
   <https://pkmn.ai/projects/>
5. Engine: `../ppokemon-engine/crates/py/src/lib.rs` (`Env`, `clone`, `random_team`) and
   `../ppokemon-engine/docs/PERFORMANCE.md`.
6. nessie_dev on Discord, relayed to us on 2026-11-05; not public. Includes the search-viewer
   screenshot in `images/nessie-search-example.png`.
7. Our run: `runs/selfplay-001/metrics.jsonl` on tower.
