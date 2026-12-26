# Where we lose to Hibiki

What the Hibiki games of December 24-25, 2026 show about gen 8 (`xformer-md-cts-008-r2`): at which
turns and with which teams it loses, which causes were tested, and what is still open. Nothing here
has been trained on yet, and gen 9 hasn't been measured.

**In short**

- Without search we win 42% against Hibiki. We are about even on reaching turn 4 and slip to a
  37-40% chance by turn 10. Turn 10 onward costs almost nothing more.
- With search we win 54%, and the slide over turns 4-9 is gone.
- The clearest cause so far: in those turns the network gives some much better moves almost no
  chance, so training hardly ever tries them.
- Results differ by team. Games with Kingambit go worst, games with Froslass or Heatran best. Why
  is unknown.

## The games

All on one PC, Reg M-D, the 20 Hibiki benchmark teams, every matchup played both ways. Those teams
are also in our training pool, so unseen teams aren't the explanation.

| Set | Folders in `runs/hibiki-local/` | Games | Win rate |
|---|---|---:|---:|
| 1: no search | `raw008-1` to `-5` | 3,791 | 43.3 ± 1.6% |
| 2: no search, input flag fixed (see [below](#other-causes-tested)) | `flag008-1` to `-8` | 4,077 | 41.2 ± 1.5% |
| 3: tower's search options, no belief model | `search008-1` to `-5` | 1,092 | 54.3 ± 3.0% |

Margins are 95%. They treat games as independent unless marked "by matchup", which counts all games
of one matchup as a single group. That is the safer reading for anything about teams: there are only
206 matchups, and the 10 most played hold 31% of the games.

## By turn

`turn_edge.py` takes each game at a fixed turn and plays it out 8 times with our no-search network on
both sides. "Chance" is our win rate in those playouts.

| | Set 1 | Set 2 | Set 3, search |
|---|---:|---:|---:|
| Chance on reaching turn 4 | 51.2 ± 1.4 | 50.0 ± 1.3 | 55.5 ± 2.5 |
| Chance on reaching turn 6 | 46.9 ± 1.6 | 44.7 ± 1.5 | 54.3 ± 2.9 |
| Chance on reaching turn 8 | 43.1 ± 2.1 | 39.5 ± 2.0 | 51.5 ± 3.9 |
| Chance on reaching turn 10 | 39.9 ± 3.4 | 37.4 ± 3.3 | 50.6 ± 6.5 |
| Change over turns 4-9, points over all games | -7.4 ± 1.4 | -8.8 ± 1.3 | -0.6 ± 2.6 |
| Change from turn 10 on, points over all games | -0.6 ± 0.4 | -0.6 ± 0.4 | -0.7 ± 0.7 |

- Over turns 4-9, search does 6.8 ± 2.9 points better than set 1. Both played with the wrong flag.
- Don't quote the tool's numbers for team preview or turns 1-3. They change with how the playouts are
  done (likeliest move or sampled, gen 8 or gen 6); from turn 4 on they don't.

Win rate by the turn the game ended falls the same way. It mixes cause and effect, since a game ends
when someone wins, so use the table above for conclusions.

| Ended on turn | Set 1 | Set 2 | Set 3, search |
|---|---:|---:|---:|
| 5 or earlier | 52.6 | 54.6 | 60.6 |
| 6-7 | 46.1 | 43.5 | 57.5 |
| 8-9 | 39.4 | 36.1 | 52.2 |
| 10 or later | 36.7 | 34.3 | 46.5 |

## By team

Since every matchup is played both ways, a team being strong or weak in itself cancels out.

**Pokémon.** Our win rate in no-search games where either side has it, against all other games. Of
the 24 Pokémon with enough games, these three hold up in both sets. Margins are by matchup.

| Pokémon | With | Without | Difference | Set 1 | Set 2 | Set 3, search |
|---|---:|---:|---:|---:|---:|---:|
| Kingambit | 34 | 44 | -9.5 ± 4.6 | -9.7 ± 5.9 | -9.3 ± 5.6 | -10.9 ± 9.6 |
| Heatran | 45 | 35 | +10.1 ± 5.0 | +10.8 ± 5.6 | +9.6 ± 5.7 | +8.5 ± 6.5 |
| Froslass | 48 | 37 | +11.6 ± 6.2 | +11.8 ± 6.5 | +11.6 ± 6.9 | +5.4 ± 7.0 |

Regieleki looks similar to Froslass (+10.5 ± 8.2) but shares its teams, so the two can't be told
apart.

**Teams.** The gap is our win rate playing the team minus Hibiki's playing the same team. The four
widest:

| Team | We win | Hibiki wins | Gap, by matchup |
|---|---:|---:|---:|
| Excadrill, Gholdengo, Milotic, Sinistcha, Staraptor, Tyranitar | 34 | 71 | -38 ± 11 |
| Basculegion, Charizard, Floette-Eternal, Kingambit, Regidrago, Whimsicott | 33 | 68 | -34 ± 6 |
| Heatran, Kingambit, Primarina, Raichu, Rillaboom, Staraptor | 29 | 60 | -31 ± 8 |
| Floette-Eternal, Garchomp, Incineroar, Kingambit, Rillaboom, Sneasler | 40 | 71 | -30 ± 14 |

**How sure is a general "weak half"?** Less sure than the rows above. Picking the 10 weakest teams on
one set and scoring them on another, margins by matchup:

| Picked on | Scored on | Both teams weak | Neither weak | Difference |
|---|---|---:|---:|---:|
| Set 1 | Set 2 | 33.4 | 49.7 | 16.3 ± 5.8 |
| Set 2 | Set 1 | 37.3 | 46.3 | 9.0 ± 9.7 |
| Set 1 | Set 3, search | 46.6 | 55.0 | 8.3 ± 8.2 |

A gap counts both our games with a team and our games against it, so it can't say whether we play the
team badly or play badly against it.

## What goes wrong in turns 4-9

From random turn 4-9 positions in set 1. Gains are points of win chance for changing one move, with
both sides then playing like our network. Margins are by matchup.

- **Better moves exist.** Playing out every legal move in 204 positions, choosing without seeing
  Hibiki's hidden sets, gains 6.1 ± 3.2 points per position. In a quarter of them (50) the playouts
  promise 20 points or more; new playouts of those confirm 24 ± 11 on average, and 6% are clearly
  worse.
- **The network almost never plays them.** In those 50 positions it gives the better move under 1% in
  90% and under 0.01% in 68%. They have a median of 93 legal moves, of which 2 get 1% or more.
- **Its judgment is better than its choices.** Where new playouts confirm the gain (about half of the
  50), its own value estimate one turn later prefers the better move about 90% of the time. So the
  main problem looks like lost variety: PPO can't learn from moves it never samples.
- **Search is a weak teacher.** Its top move gains 2.7 ± 2.2 points in the same 204 positions, and
  half of the 50 better moves aren't among the 10 it considers.
- **The clearest pattern is a missing Protect.** In 5% of 1,032 positions two separate searches both
  protect where the network attacks. That gains 23 ± 14 points against the move Hibiki really made,
  but only 6 ± 16 against the replies our network expects. The network does see the attack coming (it
  expects it 66% of the time, and it comes 69%), so the reason is unknown.

## Other causes tested

- **Hidden information: no.** Seeing all of Hibiki's sets is worth 0.1 ± 0.7 points per move.
- **Misjudging Hibiki's moves: unproven.** Its real moves cost us 2.7 ± 1.1 points per move more than
  the ones we expect in set 1, but only 0.9 ± 1.2 in set 2.
- **Wrong input flag: real, but no gain here.** `ppk-showdown` and the root of the search feed the
  network 0 for "series over" where training always saw 1 (`observe_env_structured` in
  `structured.py`, not fixed yet). With the right value gen 8 beats itself 52.5 ± 1.1% over 6,000
  simulated games, but against Hibiki set 2 did no better than set 1 (-2.1 ± 2.2). Not tested with
  search.

## Still open

- Why Kingambit, Froslass and Heatran games differ, and whether we play those teams badly or play
  badly against them.
- Whether keeping rare moves in play fixes turns 4-9: `--floor-coef 0.01 --clip-high 0.28` is a
  suggestion from the numbers above, not a tested setting.
- Whether lessons from playouts help. They would have to come from the full training pool, not only
  these 20 teams, and be judged in games.
- `--midgame-frac` is a small lever: 0.15 moves turns 4-9 from 38% to 41% of an update's decisions
  and leaves about 11% fewer of them.
- Whether any of this holds for gen 9 or for other teams.

## Data and how to repeat it

The games, ratings and one-off scripts are in `runs/hibiki-local/` on Jeremiah's PC. Git ignores
`runs/`, so they are not on tower. Each game folder's `config.json` has its exact settings; the games
ran on engine `7d3d860`.

| What | Files in `runs/hibiki-local/` |
|---|---|
| Ratings by turn | `edge008-*.json`, `flagedge008-*.json`, `searchedge008-*.json` |
| Results by team | `by_team*.py` and their output, `by_team*.txt` |
| Turn 4-9 positions and playouts | `mistakes/` |

The scripts behind the hidden-information, expected-move and 6,000-game flag tests weren't kept; only
their results are.

To rate a set of games by turn (they must be saved with `ppk-showdown --save-replays all`, because
losses alone would bias every number):

```
uv run python -m ppokemon_rl.turn_edge runs/hibiki-local/raw008-1/replays --checkpoint runs/xformer-md-cts-008-r2/latest.pt
```
