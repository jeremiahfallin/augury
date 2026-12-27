# Averaging every sampled outcome in endgame depth-2 search

Once both sides have two or fewer Pokémon left, search refines the most important cells of its
payoff matrix by looking one turn further. Until December 2026 each refined cell rested on a single
sampled outcome per world. It now averages all of them. This note covers the change, a second bug
found while testing it, and what the two are worth.

**Result:** the error of refined cells fell from 0.40 to 0.15 on the [-1, 1] value scale, but no
change in win rate was found. From 500 endgame positions, each played from both seats, the new search
scored 50.3% ± 1.4 against the old one.

## What was wrong

**One outcome per cell (the reported problem).** For each (my action, opponent action) cell, search
plays the turn with `seeds / worlds` random seeds: 4 per world at benchmark settings. Depth 2
evaluated only the first outcome that didn't end the game, and used that value for all the others.
A cell's value therefore depended on one damage roll, miss or crit.

**Values assigned to the wrong positions (found on the way).** This one affected only closed team
sheets (`--search-cts`), which the Hibiki benchmarks use. When a value batch exactly filled the
search pool, `update_and_mask` took its rows to be in pool order when they weren't, so the network
scored mismatched inputs. In 30 endgame positions at benchmark settings it hit 124 of 948 depth-2
batches (13%) and 2 of 142 one-turn batches. It hit none of the 652 batches from turns 1 and 3. The
affected depth-2 values averaged 0.03 in size where the correct ones averaged 0.52, so decided
positions looked even. Every closed-team-sheet search benchmark before commit `64a0e1c` ran with it.

## What changed

- `SearchConfig.depth2_children`, or `--search-depth2-children` in `ppk-eval` and `ppk-showdown`:
  how many outcomes each refined cell averages. 0 means all and is the default; 1 is the old
  estimate. Outcomes that ended the game keep their exact result and their share of the average.
- Depth-2 leaf values are now computed in shared GPU batches, and the small depth-2 games are solved
  together.
- The row-order bug is fixed. There is no option to bring it back.

`ppk-exit` and `value_ft.py` don't set the option, so they use the new default too.

## Accuracy

Error of the refined cells against a reference with four times the seeds (16 outcomes per world),
same worlds and candidates. 30 endgame positions were run and 22 had refined cells. The table uses the
18 (594 cells) where every version refined the same cells. Brackets are 95% intervals from resampling
positions.

| Search | RMSE | Wrong sign when the reference is beyond ±0.3 |
|---|---|---|
| Before, both bugs | 0.40 [0.29, 0.52] | 8.1% |
| Row-order bug fixed, one outcome | 0.34 [0.22, 0.48] | 5.2% |
| **All outcomes (default)** | 0.15 [0.10, 0.20] | 1.2% |
| All outcomes, `--search-depth2-seeds 2` | 0.15 [0.11, 0.20] | 1.4% |
| No depth 2 (one-turn values) | 0.37 | not computed |

Paired over positions, averaging cut the error by 0.19 [0.09, 0.31] and the row-order fix by 0.06
[0.02, 0.10]. Before the change, refining a cell left it no closer to the reference than its one-turn
value. The reference is the new method with more samples, so this measures sampling noise, not whether
depth 2 itself is right.

## Decision time

The same 18 endgame positions on an otherwise idle RTX 3090, benchmark settings. Only turns that
trigger depth 2 are affected.

| Search | Mean | Median | 95th percentile | Max |
|---|---|---|---|---|
| Before (`ad8fb0e`) | 2.40 s | 2.76 s | 4.25 s | 4.53 s |
| Now, `--search-depth2-children 1` | 1.21 s | 1.22 s | 2.13 s | 2.33 s |
| **Now, all outcomes (default)** | 2.87 s | 2.95 s | 6.43 s | 6.87 s |
| Now, all outcomes, `--search-depth2-seeds 2` | 1.94 s | 2.04 s | 3.86 s | 4.25 s |
| Depth 2 off | 0.62 s | 0.66 s | 0.74 s | 0.77 s |

Batching halves the cost of the old estimate, and averaging all outcomes spends that saving and a
little more. With four matches sharing the GPU, the new default averaged 4.4 s a decision with a
95th percentile of 14.1 s, against 2.3 s and 5.1 s for the old estimate. Allow for that when running
several workers against a clock.

## Win rate

The two searches differ only once depth 2 triggers, so games start there: at the first turn where
both sides have two or fewer Pokémon left, in recorded self-play games of the raw policy
(`xformer-md-cts-008-r2`, Hibiki's 20-team Reg M-D pool, closed team sheets). Each of the 500
positions is played twice with the same battle seed, swapping which search has which seat. The
sample size was fixed beforehand.

| New search against | Score (95% interval) | Position pairs won / split / lost |
|---|---|---|
| Old search, both bugs | 50.3% (48.9 to 51.7) | 26 / 451 / 23 |
| Old estimate with the row-order bug fixed | 49.8% (48.4 to 51.2) | 23 / 452 / 25 |

**Neither match found a difference.** They can't tell whether the change is slightly better or
slightly worse, but they make an endgame effect of more than about 2 points either way unlikely in
search against search. The intervals are narrow because about 90% of pairs split: the position, not
the search, decided who won. In 150 recorded games, 57% reached such an endgame, so the effect on
whole games would be smaller still.

## Which setting to use

Win rate gives no reason to prefer one setting, so this comes down to accuracy against time:

- `--search-depth2-seeds 2` with all outcomes is the best trade measured: nearly the default's
  accuracy, in less time than search took before the change.
- `--search-depth2-children 1` is the fastest, if decision time matters most.

## Limits

- Search played itself. Hibiki plays differently, so a gain or loss against it could be larger. This
  neither confirms nor rules out endgame weakness as the reason long games against it go badly.
- The starting positions come from the raw policy, not from search or from games against Hibiki, and
  only one checkpoint was tested.
- In the match, "old search" is the new code with one outcome per cell and the row-order bug put
  back. On a small test model it matched `ad8fb0e` in 11 of 12 positions; in the other, two cells
  differed by less than 0.001.
- `--search-depth2-seeds 2` was checked for accuracy and time but not for win rate.
- `ppk-showdown` was checked only as far as the option reaching the searcher, not in a live battle.
