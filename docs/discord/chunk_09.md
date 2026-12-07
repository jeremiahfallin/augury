# Chunk 9: 2024-08-03 to 2024-10-03

The channel was dominated by four threads:
- pre's work on pkmn/engine chance "transitions": pending outcome consolidation, damage-roll coalescing and capping, and hidden durations.
- pmariglia moving Foul Play to his Rust poke-engine with MCTS. It reached about 82% GXE and rank 4 in gen4 randbats, and topped the pkmn.ai project list.
- basket (shown as "Deleted User") running alpha-beta versus MCTS experiments in gen 1, and designing determinized, transposition-table-based imperfect-information search inspired by Sokota's Update Equivalence Framework.
- obi measuring Technical Machine's opponent-action prediction with Brier scores.

There was also a long design discussion of pre's Olympus Mons bot ladder: allowed stats, swapped-team pairs, and a CPU-only category. kman contributed a doubles speed-inference LP.

MildThings and nessiedev do not post in this chunk. Almost everything is singles, mostly gen 1 and gen 4 randbats. Doubles and VGC relevance is noted per idea.

## Ideas

### 1. Fuzz the belief tracker against ground truth in self-play (a "realizability" test)
- **Who / when:**
  - pmariglia, 2024-08-09 and 2024-08-22.
  - pre, 2024-08-22 and 2024-09-13.
  - basket, 2024-10-03.
- **Idea:** pmariglia found his reverse damage calc bugs by running tens of thousands of self-play games and treating the simulator as the source of truth. basket proposed a client test that keeps a "flock" of full battle states consistent with the observations. On each new observation it forces many seeds per particle, keeps the transitions that match and culls the rest. If the flock ever becomes empty, there is a bug. pre's fuzzing data:
  - 80% of bugs show up in the first second of fuzzing, 8% within 10s, and 0.8% within 100s.
  - Every failing state should be saved as a compact regression fixture: the 384-byte battle buffer plus the choices made.
- **Evidence:** pre's fuzz-time distribution. pmariglia credits the fuzzing with fixing reverse-calc errors that he says had made a measurable difference on the ladder.
- **Fit for ppokemon-rl:** extends the Bayesian spread/item belief tracker and CTS masking. Impact H, effort L. In self-play the true sets are known, so it is cheap to assert that the tracker never gives the true spread or item zero mass and that CTS masking never leaks. Failing states can be kept as fixtures.
- **Links:** https://gist.github.com/scheibo/ccc1bb9720eb5c7ed0a756a662e55e3b (PS logs turned into engine test cases)

### 2. Solve doubles speed inference jointly as an LP (with Choice Scarf detection)
- **Who / when:** kman (doubles bot), quoted by pre, 2024-09-09.
- **Idea:** kman's SpeedInference module turns every observed move order from the Showdown log into a linear constraint and solves an LP for the opponent's speeds. It also infers Choice Scarf when the constraints become infeasible without it. In doubles, two unknown opposing speeds interact through shared orderings, so they have to be solved jointly; per-mon updates are not enough. Speed ties, Trick Room, Tailwind and paralysis all become constraint modifiers.
- **Evidence:** working in kman's doubles bot; no numbers given.
- **Fit for ppokemon-rl:** extends the belief tracker's speed-order filtering. Impact H, effort M. Joint feasibility across both opposing mons, and across our own known speeds, tightens the spread posterior faster than independent filtering. Infeasibility is also a direct signal for Scarf or other items.
- **Links:** https://github.com/pmariglia/poke-engine/commit/eef53a08 (related poke-engine speed-range work, cited by pre)

### 3. Weight determinized worlds by how likely the opponent's observed actions were under each world (UEF-style particle filter)
- **Who / when:**
  - basket, 2024-08-25 and 2024-09-26.
  - Maxouille, 2024-09-14.
- **Idea:** Sokota's Update Equivalence Framework (Algorithm 1) samples histories consistent with the player's observations. Sampling can be biased (for example, forcing the moves already revealed) as long as importance weights correct it afterwards, which makes it a particle filter over the belief under the current joint policy.
- basket's extension is to weight each sampled opposing team by its reach probability: the probability that the opponent's policy would have taken the observed actions in that world. His example is "they would not have switched X into Y if they had Swampert in the back". Maxouille made the same point less formally: condition set predictions on behaviour, such as a Charizard switching out against Heatran making Earthquake unlikely.
- basket recommends regularising the search with MMD (magnetic mirror descent), sampling only at the root, and expects it to be much simpler than ReBeL or SoG.
- **Evidence:** speculative. basket worried the policy evaluations per node may be too expensive.
- **Fit for ppokemon-rl:** extends determinized worlds and the belief tracker / CTS belief heads. Impact H, effort M. ppokemon already has a policy net, so one forward pass per world per past turn gives the likelihood weights. Damage and speed filtering only capture physical evidence; this adds behavioural evidence.
- **Links:**
  - https://pkmn.ai/research/#Sokota:2024
  - arXiv 2206.05825 (MMD)
  - https://github.com/ssokota

### 4. Spread inference as a convex feasibility problem, and narrowing items and abilities as well as stats
- **Who / when:**
  - basket, 2024-09-07 and 2024-09-08.
  - pre, 2024-09-07.
- **Idea:** basket models the observed damage rolls as linear constraints on the simplex of EV spreads. The feasible set is convex, so an LP can find it, with a "rolls near the mean are likeliest" objective acting like a regression. An alternative is to re-simulate the turn under candidate stats and keep the consistent ones.
- pre's caveats:
  - Inverting the final damage formula only gives ranges, so a real reverse calc has to narrow items and abilities together with stats.
  - Keeping a full pdf over stats is too expensive.
  - The AI needs stats, not spreads.
  - @pkmn/spreads maps stats back to spreads.
- **Evidence:** speculative design; pre's EPOké/gmd reverse calc uses the engine as the forward calculator.
- **Fit for ppokemon-rl:** extends the Bayesian spread/item tracker. Impact M, effort M. An LP or polytope representation could replace or prune the discrete spread grid, and joint item/ability hypotheses (Choice Band, Life Orb, Intimidate already applied) avoid explaining damage with a wrong spread.
- **Links:** https://github.com/pkmn/EPOke/tree/main/spreads

### 5. Match revealed Pokémon against public team pastes (the "cheat code")
- **Who / when:**
  - Maxouille, 2024-09-14.
  - pmariglia, 2024-09-14 and 2024-09-22.
- **Idea:** Many ladder players use published teams. Look the revealed species, and later moves and items, up in a database of public pastes. If they match, jump the belief to that paste's exact sets. pmariglia called full-team datasets "a cheat code" for a bot and said rank 4 in gen4 randbats would not have been possible without full sets. He wants a per-Pokémon map of full sets with counts, so that once some attributes are seen, the rest is filled in from real co-occurring sets.
- **Evidence:** pmariglia's ladder ranks: rank 4 and 82% GXE with full-team datasets.
- **Fit for ppokemon-rl:** extends the CTS priors and the RC team pool. Impact H, effort M. VGC teams are heavily shared (paste sites, rental codes), and pastes include EVs. Under CTS a 6-species preview often identifies a paste outright, and under OTS it pins down spreads. Pitfall: pre's planned Olympus Mons ladder bans full-team datasets.
- **Links:** none.

### 6. Sample opposing sets jointly from full-set data, not slot by slot
- **Who / when:**
  - obi, 2024-09-14 to 2024-09-16.
  - pmariglia, 2024-09-22.
  - jet, around 2024-08-30.
- **Idea:** obi's statistical predictor hit the conditional-correlation pitfall: for example, Thunderbolt Starmie almost always also carries Ice Beam, so per-move marginals are wrong. pmariglia frames set prediction as completing the unknowns from a dataset conditioned on what has been observed, using p(move | item), p(move | ability) and p(move | other moves). jet asked for co-usage stats p(move1 and move2). Joint (full-set) sampling keeps the coherence.
- **Evidence:** qualitative.
- **Fit for ppokemon-rl:** extends the pluggable CTS priors and determinized-world sampling. Impact M, effort L to M. If the zero-prior or usage priors sample moves, items and spreads independently, determinized worlds include incoherent sets that distort the payoff matrices.
- **Links:**
  - https://github.com/davidstone/pokemon-usage-stats
  - https://www.smogon.com/forums/threads/a-new-kind-of-usage-stats.3694691/

### 7. Measure belief and determinization gains against opponents whose teams differ from your priors
- **Who / when:**
  - pmariglia, 2024-09-22.
  - pre and basket, the same day.
- **Idea:** pmariglia's IS-MCTS, which samples opposing sets from usage stats, scored only about 50% against an argmax-most-likely-set baseline at 100ms. pre and basket explained the null result: the test teams were sample teams that the most-likely sets already describe well, so self-play cannot show the gain. Evaluation needs a diverse team generator, or a ladder test, where opponents deviate from the prior.
- **Evidence:** about 50% win rate, sample size not stated, 100ms per move.
- **Fit for ppokemon-rl:** extends the benchmarks and the CTS evaluation. Impact M, effort L. Evaluate CTS belief heads and determinized Nash search against opponents drawn from team pools or mutations outside the prior (Nessie-style off-meta sets). Otherwise the belief machinery can look useless or falsely good.
- **Links:** none.

### 8. Fair head-to-head protocol: swapped-team pairs, a fixed time per move, and averaging out luck
- **Who / when:**
  - pmariglia, 2024-09-03.
  - pre, 2024-08-05 and 2024-09-22.
  - basket, 2024-08-05.
- **Idea:**
  - Each pairing plays two games with the teams swapped, which cancels the team matchup (pre's Olympus Mons design).
  - Give every agent the same fixed time per move. pmariglia's example is 100ms, with alpha-beta falling back to its last completed depth. Never let one algorithm set the shared budget: basket's alpha-beta-sets-the-clock setup biased his AB versus MCTS results.
  - Treat Elo as SGD and use a low K. A single Elo snapshot is noisy with this much chance, so average over many games.
  - Poker-style variance reduction (arXiv 2303.14857) can cut the games needed.
  - Glicko-2 volatility can be farmed.
  - Ordo (the chess-engine rating tool) was also discussed.
- **Evidence:** basket's results swung with the time protocol (see Debates).
- **Fit for ppokemon-rl:** extends the benchmarks and the Bradley-Terry Elo. Impact M, effort L. Swapped-team pairs with common random numbers are cheap on the Rust engine and would tighten the benchmark confidence intervals. The variance-reduction paper is a direct upgrade for evaluating the league.
- **Links:**
  - https://arxiv.org/pdf/2303.14857
  - https://github.com/pkmn/ai/blob/main/DESIGN.md
  - https://www.reddit.com/r/TheSilphRoad/comments/hwff2d/farming_volatility_how_a_major_flaw_in_a/

### 9. Score opponent-action prediction with Brier and log loss on human data, and mind the details
- **Who / when:** obi, 2024-09-14 to 2024-09-16 and 2024-10-01.
- **Idea:** obi scores Technical Machine's opponent models with the Brier score (0 is best, 2 is worst):

  | Model | Brier |
  |---|---|
  | random, with a 16.4% switch rate | 0.795 |
  | TM's depth-1 search | 0.764 |
  | statistical matchup model | 0.754 |
  | max-damage | 0.663 |

  Max-damage scores best but is deterministic, so its log score is infinite and it is exploitable.
- Later findings (10-01):
  - Using uncapped damage, not limited by the target's remaining HP, predicts human choices 3.83% better than capped damage. He suspects it correlates with damage to likely switch-ins.
  - Including the user's own HP is worth 3.75%.
- **Evidence:** the numbers above.
- **Fit for ppokemon-rl:** extends the PiKL anchor and opponent policy, and the auxiliary heads. Impact M, effort L. Calibrating the opponent-prediction head against human VGC logs with Brier and log loss shows whether the PiKL anchor is realistic. Uncapped damage to each target is a cheap feature for doubles targeting.
- **Links:**
  - https://replay.pokemonshowdown.com/gen1ou-2204538717
  - https://replay.pokemonshowdown.com/gen1ou-2213909738

### 10. Oracle-opponent ablation to decide whether to invest in prediction or in decision-making
- **Who / when:** obi, 2024-09-25.
- **Idea:** Give the agent the opponent's true next action (an oracle predictor) and measure the gain in win rate. A large gain means better prediction is worth the effort; a small one means decision-making is the bottleneck. obi noted it is impractical once the search goes deeper than one ply.
- **Evidence:** speculative; not run.
- **Fit for ppokemon-rl:** new diagnostic for the 1-turn Nash search. Impact M, effort L. ppokemon's search is 1-turn, so the oracle is practical: replace the opponent's mixed strategy with the action actually taken in self-play or replays. This splits the remaining loss into belief or prediction error versus value-net error.
- **Links:** none.

### 11. Usage priors generated from self-play, and rating-bucketed priors
- **Who / when:** obi, 2024-09-14 to 2024-09-16.
- **Idea:** Bootstrap usage stats without human data: start from uniform teams, self-play, take the stats of the winning teams, and repeat. Separately, the human "elite" stats are filtered to the winning teams of high-Glicko players, so they misrepresent weaker opponents; bucket the stats by rating to model them. Maxouille noted that the low ladder still copies elite or sample teams.
- **Evidence:** speculative.
- **Fit for ppokemon-rl:** extends the CTS priors and the RC team pool. Impact M, effort M. Pokémon Champions Reg M-C usage data will be thin early on, so self-play-derived priors from the league's own team pool (the teams that win) are a natural fallback prior.
- **Links:** https://github.com/davidstone/pokemon-usage-stats

### 12. Value the gimmick (Mega, Tera) as an unspent resource
- **Who / when:**
  - pmariglia, 2024-09-18.
  - Maxouille, the same day.
- **Idea:** pmariglia ranks the per-generation gimmicks by how hard they are for bots: megas easiest, then Z-moves about level with Tera, then Dynamax hardest. The hard part is the opportunity cost: search cannot see the future value of saving the gimmick. His proposed fix is to give the evaluation explicit value for still having it available. Maxouille added that Z-moves are easy to predict.
- **Evidence:** speculative.
- **Fit for ppokemon-rl:** extends the value net and value calibration. Impact M, effort L. With 1-turn search, the value net carries all of the "save the Mega or Tera" reasoning. Check its calibration conditioned on which side still has the gimmick, and consider an explicit input flag.
- **Links:** none.

### 13. Track payoff variance alongside the mean, and fix "choking" when ahead
- **Who / when:**
  - basket, 2024-09-27.
  - obi, 2024-09-27 and 2024-10-01.
- **Idea:** basket points out that the variance of the payoff is trivial to compute during matrix solving or alpha-beta, and can be approximated in bandits. Separately, obi reports that TM plays badly at the end of battles it is winning. With variance, a risk-aware tiebreak becomes possible: when ahead, prefer the low-variance lines among near-equal-value options.
- **Evidence:** a replay of TM throwing a winning position; nothing quantitative.
- **Fit for ppokemon-rl:** extends the Nash matrix search. Impact M, effort L. The K×K world-averaged payoffs already have per-world samples, so the variance is free. When the value is near 1, a variance-penalised selection can stop overly cute plays in won endgames.
- **Links:** https://replay.pokemonshowdown.com/gen1ou-2211108404

### 14. Precompute a Pokémon-versus-Pokémon matchup table at battle start
- **Who / when:**
  - basket, 2024-09-15 to 2024-10-02.
  - pmariglia and pre, 2024-10-02.
- **Idea:** basket's handcrafted evaluation uses a 1v1 matchup matrix computed by Monte Carlo search at the start of each battle, since 1v1 search is fast and good. It is keyed by set identity plus HP bucket, status and move access, and shared across the parallel determinized searches. His count is about 478 gen 1 randbats sets, giving about 1M entries with HP in thirds.
- Concerns raised:
  - pmariglia's version blew up once volatiles and side conditions were included.
  - pre suggested treating non-vanilla states as modifiers of a vanilla matchup value, and checking against logs how often each state actually occurs.
- **Evidence:** pmariglia's negative experience; the rest is design.
- **Fit for ppokemon-rl:** new team-preview / bring-4 feature. Impact M, effort M. In VGC, a pairwise or 2v2 matchup table computed at preview (via value-net rollouts) could inform which 4 to bring and serve as cheap leaf features. The pairwise head may already capture part of this.
- **Links:** https://github.com/baskuit/oak

### 15. Share work across determinized worlds: bucketed transposition caches and a "super-tree" over information sets
- **Who / when:**
  - basket, 2024-08-13, 2024-09-22 and 2024-09-25.
  - pre, 2024-09-25.
  - pmariglia, 2024-09-25.
- **Idea:** basket runs 32 single-threaded perfect-information searches, one per determinization, and combines their final policies. He noted that they duplicate work when the sampled teams are similar.
- Proposed fixes:
  - Hash a bucketed abstraction of the state (HP buckets, log stat ratios instead of raw boosts, move usability) so that near-identical states share entries. His examples: 39 damage rolls collapse into a few buckets; 2^24 entries of 64 bytes is about 1GB.
  - Store statistics on edges (Monte Carlo graph search) so that transpositions don't corrupt them.
  - A "super-tree" whose nodes are public or own-private information sets, with the per-world searches as leaves.
- pmariglia's IS-MCTS alternatives (sampling the opposing active at the root on each iteration, or separate trees per information set with a joint root move list) had not worked yet.
- **Evidence:** naive Zobrist hashing cost about 20% runtime on 1M rollouts; the rest is design.
- **Fit for ppokemon-rl:** extends the determinized Nash search. Impact M, effort M. A cache of value-net evaluations keyed on a bucketed abstraction would let worlds that differ only in, say, an unrevealed bench spread reuse leaf evaluations, and it fits with CRN.
- **Links:**
  - https://github.com/baskuit/simple-alpha-beta-with-tt/blob/master/hash.cpp
  - https://programming.guide/robin-hood-hashing.html

### 16. Hidden durations as part of the belief state, with the engine omniscient and the client masking
- **Who / when:**
  - pre and basket, 2024-08-20.
  - pre, 2024-08-25.
- **Idea:**
  - Some information is visible to only one player, such as confusion or Thrash length and the sleep counter, so information splits into p1-private, p2-private and public.
  - The engine should stay omniscient and the driver or client should decide what to expose.
  - Bayesian updates over hidden durations depend on priors (for example, the prior that the opponent holds Grip Claw).
  - Determinizations should sample hidden durations consistent with what has been observed.
  - pre tracks observed durations as an enum {unset, started, continuing, ended}.
- **Evidence:** design.
- **Fit for ppokemon-rl:** extends determinized worlds. Impact M, effort M. Check that the worlds resample hidden durations (sleep turns, confusion, Encore, Taunt, Tailwind and Trick Room counters where hidden), consistent with the turns observed so far, rather than copying the true values from the engine. Copying them is an information leak.
- **Links:** https://pkmn.cc/engine-roadmap

### 17. Coalesce and cap chance outcomes, prune tiny branches, and trade damage-roll fidelity for samples
- **Who / when:**
  - pre, 2024-08-05 to 2024-08-13.
  - pmariglia, 2024-08-05 to 2024-08-09.
  - basket, 2024-08-03.
- **Idea:**
  - pre's coalescing of damage rolls into equivalent outcomes cut the update count from 13,430 to 81, about 165x fewer. Capping treats all rolls as equivalent when every roll KOs or breaks a Substitute. The catch is residual poison and recoil, so only cap when the Pokémon faints directly from the hit.
  - About 36% of turns have probability-1 outcomes, so search should prune tiny-probability events.
  - pmariglia: MCTS with 3 damage rolls (min, average, max) does only 60% of the rollouts of single-roll MCTS, and at 100ms the single-roll version wins.
  - basket: about 16 "principal" branches (forced hit, miss or crit per side) cover most of the chance mass.
- **Evidence:** the numbers above.
- **Fit for ppokemon-rl:** extends determinized worlds and CRN. Impact M, effort L to M. When sampling chance for the K×K payoffs, merge outcomes that give identical states (every roll KOs) and allocate samples by probability mass. This lowers variance per engine call without touching the engine.
- **Links:** https://github.com/pkmn/engine/blob/main/docs/RESEARCH.md#simulators

### 18. Incremental exploitability check to decide when to re-solve the root matrix
- **Who / when:** basket, 2024-08-09 and 2024-08-16.
- **Idea:** For "matrix-aware" MCTS, basket keeps joint-action {value sum, visits} at the root, solves for the Nash equilibrium and samples from it, because decoupled UCT fails on RPS-like mixed situations. He rejected R-NaD as an incremental solver. Instead he updates the exploitability of the current root strategy as the empirical matrix changes, and re-solves only when it crosses a threshold. A 4×4 matrix plus UCB data fits in a 112-byte TT entry.
- **Evidence:** basket reported matrix-aware MCTS as much stronger than plain MCTS, but his baseline was Exp3.
- **Fit for ppokemon-rl:** already has the Nash matrix search with RM+ and double oracle. Impact L, effort L. The exploitability-threshold trigger could decide when double oracle or depth-2 expansion is worth re-running in an anytime budget.
- **Links:** http://www.maths.lse.ac.uk/personal/stengel/ETissue/ARSvS.pdf

### 19. Early setup under unrevealed information: fix it with search and beliefs, not evaluation hacks
- **Who / when:**
  - pmariglia, 2024-09-29 to 2024-10-01.
  - basket, 2024-10-01.
- **Idea:** pmariglia multiplied boost value by a factor that goes negative when the opponent has 4 or 5 unrevealed Pokémon, to stop his bot boosting too early.
- Side effects:
  - It also penalises boosts that were not self-inflicted, such as Motor Drive.
  - MCTS tie-breaks favour Dragon Dance plus Outrage because the end state looks better.
- basket's position: the evaluation should always value boosts. Lookahead should discover that a switch into a check refutes the setup; if anything, use a sigmoid ramp to mid-game. pmariglia agreed, and said his real aim was to penalise the act of using a setup move. He could not make it perform better.
- **Evidence:** no improvement measured.
- **Fit for ppokemon-rl:** diagnostic. Impact L to M, effort L. In CTS, ppokemon's determinized worlds should handle "unrevealed checks" naturally. Track the turn-1 and turn-2 setup rate under CTS versus OTS as a sanity metric, rather than shaping rewards.
- **Links:** none.

### 20. Test positions taken from real replays
- **Who / when:**
  - basket, 2024-08-25.
  - pre, 2024-08-25 and 2024-09-09.
- **Idea:** Load real mid-battle positions from replays (battle bytes at turn N) into the engine, then compare search variants or the value net on realistic states instead of random-play states. pre warns that random-play matrices differ from real ones; kman makes the same point. Because a spectator replay doesn't show EVs and IVs, a set-guessing step is needed.
- **Evidence:** design. pre notes that about a third of random-play matrices are 8×8 or larger.
- **Fit for ppokemon-rl:** extends the benchmarks. Impact M, effort M. A fixed suite of VGC replay positions gives a regression test for search and value calibration that does not depend on self-play's state distribution.
- **Links:**
  - https://github.com/baskuit/oak/blob/main/src/replay.js
  - https://pkmn.cc/debug.html

### 21. Hindsight labels: use the end-of-battle reveals to fill earlier turns
- **Who / when:** basket, 2024-08-25 to 2024-09-02.
- **Idea:** Keep two client views per replay: the current-turn view, and the "max revealed" end-of-battle view. Use the latter to fill in sets at earlier turns when building positions or training targets.
- **Evidence:** design.
- **Fit for ppokemon-rl:** extends the CTS belief heads if they are trained on human replays. Impact L to M, effort L. The end-of-game reveals give belief-head targets for earlier turns, although under CTS some of the set remains unrevealed even at the end.
- **Links:** none.

### 22. Olympus Mons rules, if ppokemon ever enters
- **Who / when:**
  - pre, 2024-09-22 and 2024-09-23.
  - pmariglia, 2024-09-23.
- **Idea:** pre's planned bot ladder:
  - It takes a corpus of high-rated games from a stable meta and assigns teams from it.
  - Each pairing plays two games with the teams swapped.
  - Bots run with no network and a read-only filesystem, and are restarted between games.
  - Docker images are capped at about 500 MiB and stats at 100 MiB or less.
  - Bots may compute aggregated stats from the anonymised corpus:
    - joint distributions of two variables are fine;
    - anything that holds for at least 1/10000 of a Pokémon is allowed;
    - full-team datasets and training on full teams are not.
  - There is a CPU-only "controlled" category and an "open" category; Zoroark is banned.
- **Evidence:** a design document.
- **Fit for ppokemon-rl:** new. Impact L, effort L. A useful external benchmark later. The restriction to two-variable joint stats limits what the CTS priors could use there.
- **Links:** https://github.com/pkmn/ai/blob/main/DESIGN.md

### 23. Every agent is a state-to-action-distribution function, which allows recursive opponent models
- **Who / when:** obi, 2024-09-17.
- **Idea:** obi unified prediction and decision-making: a pure strategy is a distribution with probability 1. That allows self-play matrices between any strategies, and nested opponent models, such as TM modelling the opponent as an expectimax player that in turn models a max-damage player.
- **Evidence:** design.
- **Fit for ppokemon-rl:** already has (policies, PiKL anchor and the league). Impact L, effort L. It supports using league snapshots or Foul Play as alternative opponent models inside search for exploitative play.
- **Links:** https://github.com/davidstone/technical-machine

### 24. MCTS tuning results from Foul Play (low exploration, short budgets)
- **Who / when:** pmariglia, 2024-08-05 to 2024-09-15.
- **Idea:**
  - A bug revealed that c=0.25 beat the standard c=2.
  - Variance-based exploration from the sm-tron paper performed about the same.
  - UCB beat Exp3.
  - MCTS reaches depth of about 14, against about 4 for minimax in the same time.
  - Returns diminish after 1 to 3 seconds of search.
  - The final move is the most-visited one.
  - The Rust engine on its own was worth about 60% head-to-head against the Python engine; Python took 224ms for depth-2 expectiminimax against 3.6ms in Rust.
  - He says set prediction matters as much as or more than engine optimisation.
- **Evidence:**
  - 82% GXE, rank 4 in gen4 randbats.
  - About 60% head-to-head for engine speed alone.
  - 58% for MCTS over alpha-beta.
- **Fit for ppokemon-rl:** mostly not applicable; ppokemon uses 1-turn matrix search with RM+, not MCTS. Impact L, effort L. The takeaway that set prediction is roughly as important as engine optimisation supports prioritising the belief work.
- **Links:**
  - https://github.com/pmariglia/poke-engine
  - https://mlanctot.info/files/papers/sm-tron-bnaic2013.pdf
  - https://poke-engine.readthedocs.io/en/latest/installation.html

### 25. GPU simulators versus a CPU engine with small networks
- **Who / when:**
  - mathy and pre, 2024-08-20.
  - basket, 2024-08-05 to 2024-08-25.
- **Idea:** mathy pointed to a JAX battle simulator (ninjax), mctx and Sebulba/Podracer for putting the whole RL loop on GPU. pre countered:
  - The engine does about 1M updates per 10s on a single thread.
  - Branchy one-to-many chance expansion doesn't batch.
  - Shallow networks or NNUE are better on CPU, with GPUs for big networks.
- basket's NNUE idea: sparse incremental evaluation from state diffs via make/unmake. pmariglia noted that evaluation was only 4% of his search time.
- **Evidence:** pre's throughput numbers; the rest is speculative.
- **Fit for ppokemon-rl:** low. Impact L, effort H. Only relevant if search-time network inference becomes the bottleneck.
- **Links:**
  - https://github.com/ndarwin314/ninjax
  - https://github.com/google-deepmind/mctx
  - arXiv 2104.06272

## Negative results and pitfalls

Opponent models and search:
- **Max-damage opponent model is harmful** (obi, 09-18). TM assuming the opponent is a max-damage player played very badly: it expected Explosion every turn and kept switching to Gengar. Max-damage gives the best Brier score but is deterministic, so its log loss is infinite and it is exploitable. obi's "net HP" variant (heals count as damage, self-damage penalised) first looked worse; the cause was capped versus uncapped damage (10-01).
- **IS-MCTS with usage-sampled sets showed no gain** (pmariglia, 09-22): about 50% against the argmax set at 100ms, probably because the test teams were sample teams. Other IS-MCTS variants (root sampling of the opposing active; separate trees per information set) had not worked by 09-25.
- **Stats-based move pruning** without search proving the moves bad did not work for pmariglia (09-14).
- **Boost-penalty evaluation hack** did not improve play (pmariglia, 10-01). See idea 19.
- **3 damage rolls versus 1 in MCTS:** the single roll wins at 100ms (pmariglia, 08-09).
- **Variance-based exploration** was about equal to a constant c, or slightly worse (pmariglia, 08-09).
- **R-NaD rejected as an incremental Nash solver:** there was not enough signal and the supports kept changing (basket, 08-16).
- **Uninformed MCTS rollouts were terrible** (pmariglia, 08-05). pre: heavy rollouts with an evaluation function might be fine.

Matchup tables and randbats team inference:
- **Matchup tables blew up** once volatiles and side conditions were included (pmariglia, 10-02). In later generations, hazards mean states are rarely vanilla (pre).
- **Reverse-engineering randbats seeds or teams is brittle** (pre, 09-19 and 09-24). Teams use separate unobservable per-player seeds, and the data can change at any time. basket found that rejection sampling whole teams yields almost nothing. Sets are nearly independent given the generator's type and weakness constraints, so sampling sets independently is enough (09-26 to 10-03).

Engine, data and evaluation infrastructure:
- **Engine speed regressions from toolchain upgrades:** a Zig version change cost 20% (pre, 08-30). The relevance to ppokemon is that it should benchmark engine speed on every `upgrade_engine.py` move.
- **Extra tracking fields cost speed:** poke-engine's last_used_move and damage_dealt features made the engine 15% slower (pmariglia, 08-03).
- **Imported real teams had 0 EVs by accident** in basket's simulations (09-21). Validate team import.
- **Rational probabilities overflow 128 bits** after two confusion secondaries; reduce them eagerly (pre, 09-20). About 0.00003% of denominators exceed 64 bits.
- **Zobrist hashing added about 20% runtime** (basket, 09-22).
- **Depth-3 alpha-beta used 11GB of resident memory for 2 threads; depth 4 exhausted 32GB** (basket, 09-02).
- **Elo snapshots are noisy under chance; Glicko-2 volatility can be farmed** (pmariglia and pre, 08-05).
- **Fuzz harness silently not running tests** (pre, 09-09). Make sure the harness can actually fail.

Showdown protocol and interface:
- **Frisk in doubles:** the -item line points to the frisker, not the target (PS PR 10453). The protocol docs are unreliable.
- **Team preview hides formes** for Arceus, Silvally, Genesect and Urshifu (`Urshifu-*`), so the bot must resolve the forme when the Pokémon switches in (pmariglia, 09-14). Urshifu matters in VGC.
- **Cosmetic formes** follow a naming scheme (Gastrodon versus Gastrodon-East, Aegislash versus Aegislash-Blade); startswith() hacks broke on Mew and Mewtwo (09-20).
- **@pkmn/client issues** (H_Karp, 08-20 and 08-25): it ignores most |request| JSON fields, and duplicates moves to 8 on switching in formats without team preview.
- **Forced choices can error** (Imprison, trapping), so the bot must handle choice errors (pre, 09-22).
- **PS uses move ids instead of move slots**, which produces a bug class: Hyper Beam called via Metronome should underflow PP (pre, 10-01). A PS-bug-for-bug engine inherits these quirks.
- **Bot tells:** an instant "hf" reveals a bot, so add jittered delays (pmariglia, 09-18).

Endgames:
- **TM chokes in won endgames** (obi, 09-27 and 10-01).

## Debates and disagreements

- **Alpha-beta versus MCTS.**
  - basket (gen 1, top-100 OU teams): depth-3 AB scored about 0.65 against MCTS given the same wall time; depth 4 broke even at 0.497 (N=197). Exp3-based MCTS scored about 0.35 against AB, and UCB-based about 0.6.
  - pmariglia: alpha-beta was 58% for MCTS in gen4 randbats ("throw minimax in the trash"). He also objected that letting AB set the clock biases the test, and argued for a fixed time per move.
  - kman found the cross-generation consistency surprising; basket called it probably coincidence.
- **Evaluation hacks versus lookahead for early setup:** pmariglia against basket (09-29 to 10-01). They converged on basket's view.
- **Full-team datasets.** pmariglia considers them essential (his rank 4). pre's Olympus Mons bans them and allows only aggregated stats: two-variable joints, and facts true of at least 1/10000 of a Pokémon. pre thinks the k-anonymity-like threshold may need a hard floor for rarely used Pokémon.
- **Seed and team reverse-engineering:** basket wants a "randbat wallhack"; pre calls it misguided and fragile and suggests a hybrid of randbats stats plus the generator's heuristics. basket eventually agreed that sampling sets independently is enough.
- **Engine design.**
  - pre's external transitions (via -Dchance and -Dcalc, diff and patch) against pmariglia's and basket's internal instruction generation. basket proposed an "early stop" update variant (08-30).
  - pre says AI engines can sacrifice correctness for speed; pmariglia agrees "for elo" but uses PS as the source of truth.
- **Is RL viable?** pre said, at the time, that arguably nobody had succeeded with RL bots and the attempts were discouraging. who argued that average players are too weak to imitate, and Scotteh that there is not enough data, so self-play is needed. mathy argued for putting everything on GPU; pre favoured a CPU engine with small networks.
- **Nash solver choice:** pre and obi say an LP in floating point is enough for two-player zero-sum; lrsnash's exact all-equilibria output is overkill and forces bigints. pre warns that solver benchmarks depend on realistic matrices. basket says AB or solve-every-node approaches never apply in doubles.
- **Matchup tables:** basket is optimistic for gen 1; pmariglia is pessimistic; pre suggested modifiers on a vanilla matchup value plus frequency stats from logs.
- **Rating systems:** pre was reading up on Ordo; pmariglia distrusts point-in-time Elo; basket says Elo is SGD so lower K, and letting agents pick their own teams avoids contrived RPS effects.

## Resources mentioned

- https://github.com/pmariglia/poke-engine: Rust engine for gens 4 to 9 with Python bindings (pmariglia, 08-03 and 09-03).
- https://poke-engine.readthedocs.io/en/latest/installation.html: poke-engine Python bindings documentation (pmariglia, 09-15).
- https://github.com/pkmn/ai/commit/664bdbb8: Foul Play listed at the top of the pkmn.ai projects (pre, 09-15).
- https://github.com/pkmn/engine/blob/main/docs/RESEARCH.md#simulators: list of simulators (pre, 08-03).
- https://gist.github.com/scheibo/ccc1bb9720eb5c7ed0a756a662e55e3b: PS logs turned into engine tests (pre, 08-03).
- https://github.com/AnnikaCodes/PyKMN/blob/main/examples/pkmn_benchmark.py: PyKMN Python bindings for libpkmn (08-03).
- https://github.com/smogon/damage-calc/issues/331: damage-calc mechanics flows differ between gen 4, gens 5 and 6, and gens 7 to 9 (08-03).
- https://github.com/smogon/pokemon-showdown/pull/10453/files: Frisk doubles protocol bug (08-04).
- https://arxiv.org/pdf/2303.14857: variance reduction for evaluation, from poker (pre, 08-05).
- https://www.reddit.com/r/TheSilphRoad/comments/hwff2d/farming_volatility_how_a_major_flaw_in_a/: Glicko-2 volatility farming (pre, 08-05).
- https://github.com/baskuit/simple-alpha-beta-with-tt/blob/master/hash.cpp: toy alpha-beta with a transposition table (basket, 08-07).
- https://programming.guide/robin-hood-hashing.html: Robin Hood hashing (pre, 08-07).
- https://github.com/baskuit/oak: gen 1 search and bots, including bull.cc, replay.js and the restart branch (basket, 08-07 to 10-01).
- https://mlanctot.info/files/papers/sm-tron-bnaic2013.pdf: simultaneous-move MCTS selection strategies (pmariglia, 08-09).
- https://github.com/pkmn/engine/commit/ac9225d5: Lemire fast range reduction in the engine's RNG (pre, 08-10).
- https://github.com/pkmn/nash: lrsnash extraction (pre, 08-10).
- http://www.maths.lse.ac.uk/personal/stengel/ETissue/ARSvS.pdf: equilibrium computation in bimatrix games (pre, 08-10).
- https://cgi.csc.liv.ac.uk/~rahul/bimatrix_solver/: bimatrix Nash solver (08-14).
- https://gist.github.com/scheibo/1dd2111db184e059084af2de961b69f2: calls to lrsnash, gambit and glpk (pre, 08-14).
- https://youtu.be/2wgOaf-sxkc: video of a Pokémon simulation study (08-17).
- https://github.com/ndarwin314/ninjax: JAX battle simulator on GPU (mathy, 08-20).
- https://github.com/google-deepmind/mctx: JAX MCTS library (mathy, 08-20).
- arXiv 2104.06272: Sebulba and Podracer RL architectures (mathy, 08-20).
- https://pkmn.ai/research/#Sokota:2024: Update Equivalence Framework (basket, 08-20 and 08-25).
- arXiv 2206.05825: magnetic mirror descent (basket, 08-25).
- https://github.com/ssokota: Sokota's repositories (basket, 08-25).
- https://gist.github.com/scheibo/aaea2b42596c3b3e02a336662b801be8: engine speed benchmark (pre, 08-30).
- https://github.com/singiamtel/showdown-tests/blob/master/src/battle.test.ts#L15: driving the PS simulator from tests (zxc, 09-02).
- https://github.com/pkmn/EPOke/tree/main/spreads: @pkmn/spreads, mapping stats to spreads (pre, 09-07).
- https://github.com/pmariglia/poke-engine/commit/eef53a08: poke-engine commit cited alongside kman's speed inference (pre, 09-09).
- https://pkmn.cc/debug.html: pkmn debug tool (pre, 09-09).
- https://pkmn.cc/engine-roadmap: engine roadmap (pre, 09-09).
- https://log.pkmn.cc/2024-08/: pkmn devlog (pre, 09-09).
- https://github.com/smogon/pokemon-showdown/blob/master/data/rulesets.ts#L638: formes hidden at team preview (Marty, 09-14).
- https://github.com/davidstone/pokemon-usage-stats: TM's detailed and elite usage stats (obi, 09-15).
- https://github.com/davidstone/technical-machine: TM, including its Strategy interface and Showdown client (obi, 09-17 and 10-02).
- https://replay.pokemonshowdown.com/gen1ou-2204538717: TM with a max-damage opponent model, a failure (obi, 09-18).
- https://www.smogon.com/forums/threads/a-new-kind-of-usage-stats.3694691/: co-occurrence usage stats (Maxouille, 09-18).
- https://github.com/pkmn/ai/blob/main/DESIGN.md: Olympus Mons ladder design (pre, 09-22).
- https://github.com/pkmn/stats/blob/main/stats/src/reports.ts#L185: the 1/10000 reporting cutoff used as precedent (pre, 09-23).
- https://replay.pokemonshowdown.com/gen1ou-2211108404 and https://replay.pokemonshowdown.com/gen1ou-2213909738: TM choking in won games (obi, 09-27 and 10-01).
- https://github.com/smogon/pokemon-showdown/blob/master/PROTOCOL.md: Showdown protocol (basket, 10-02).
- https://pkmn.cc/dev: pkmn Discord invite (pre, 09-29).
