# PPO Training Speedup Tracker

Living tracker of systems, GPU, and algorithmic training speedups evaluated for `ppokemon-rl` (starting from Nick Greenquist's [self-play PPO speedup writeup](https://gist.github.com/nickgreenquist/b90fb5160161446d280f2760620dd392) plus our own 7-part waterfall profiling).

**Verification discipline:**
- **Exact changes** (float/math-equivalent) ship after Tier-1 unit/parity tests + warm benchmark.
- **Non-exact changes** (subsampling, off-policy lag, precision beyond BF16 inference) stay **default-OFF** until they pass a matched-seed 200-update Tier-3 A/B + paired H2H + 5-pool `ppk-panel` gate.

---

## Measured Cumulative Throughput (`12.04M` Gen-9 `movepool` + CTS + `hl_gauss` + `all,cts`, Local RTX 3090, Windows — no Triton `--compile`)

| Milestone | Commit | `collect_s` | `train_s` | Wall / update | Throughput | Speedup | Parity Status |
|---|---|---:|---:|---:|---:|---:|---|
| Baseline (`ht-ab-full-200`, `256×64`, full PPO) | pre-`5b61d9c` | `6.18 s` | `11.07 s` | `17.25 s` | `1,321 dec/s` | `1.00×` | Reference |
| + Exact Pack v1 + `--ht-subsample` (`256×64`) | `5b61d9c` | `5.89 s` | `5.80 s` | `11.69 s` | `1,943 dec/s` | **`1.47×`** | Tier-3 A/B + `ppk-panel` **PASS** (5/5 pools) |
| + Frozen static tables + chunked Rollout + `512×32` + 14-snap League | `444d88e` | `3.93 s` | `5.80 s` | `9.74 s` | **`2,421 dec/s`** | **`1.83×`** | Exact (93/93 tests) |
| *Production `ep=3, mb=1536, lr=3e-5` steady state (`u=5..9`, 14-snap League)* | `444d88e` | `4.01 s` | `5.24 s` | `9.26 s` | `~2,360 dec/s` | — | Peak VRAM `9.37 / 10.49 GiB` |

*Current steady-state waterfall (`9.26 s/u`): `wf_grad_s 4.63 s` (50%) · `wf_league_s 1.61 s` (17%) · `wf_learner_s 1.21 s` (13%) · `wf_rollout_s 0.63 s` (7%) · `wf_prep_s 0.61 s` (7%) · `wf_encode_s 0.35 s` (4%) · `wf_sim_s 0.08 s` (1%). ~85% of wall time is now GPU Transformer compute.*

---

## Shipped & Verified

| # | Speedup | Status | Type | Measured Impact | Where It Lives |
|---|---|---|---|---|---|
| 1 | **Final-block `:13` entity-token pruning** (`TransformerBlock.forward(..., q_len=13)` keeps 29-token K/V context, prunes Q/attn/FFN/`final_norm` to the 13 readout tokens) | **Shipped** (`5b61d9c`) | Exact | `-36%` final block fwd; exact FP32 & BF16 parity | `transformer.py` |
| 2 | **Fused CUDA Adam** (`make_adam(..., fused=True)` on CUDA) | **Shipped** (`5b61d9c`) | Exact | Eliminates per-tensor optimizer kernel launch overhead | `ppo.py`, `exploiter.py` |
| 3 | **Batched EMA** (`torch._foreach_lerp_` in `update_ema`) | **Shipped** (`5b61d9c`) | Exact | Single multi-tensor kernel vs ~150 param launches | `ppo.py` |
| 4 | **1× precomputed frozen `magnet_agent` & specialist teachers** per update | **Shipped** (`5b61d9c`) | Exact | `3–4×` fewer frozen teacher forwards (once over kept rows instead of every epoch) | `ppo.py` |
| 5 | **CPU-side metadata checks + batched GPU→CPU metric readout** | **Shipped** (`5b61d9c`) | Exact | Removes per-minibatch `.item()` GPU syncs for `width`, `is_tp`, arch masks, and stats | `ppo.py` |
| 6 | **Batched GPU `assert_model_finite()` checkpoint gate** | **Shipped** (`5b61d9c`) | Exact | Single GPU sync before saving; blocks NaN-poisoned checkpoints | `ppo.py` |
| 7 | **League exact forced-single-action skip** (`n_legal == 1`) | **Shipped** (`5b61d9c`) | Exact | Skips GPU forward on forced 1-choice turns (`logp = 0.0`) | `league.py` |
| 8 | **League 2-tier count-sorted split + cached `vmap` + zero-copy full-group gather** (`k >= 4`, pad `>= 12%`, `saved >= 100`, rel `>= 8%`) | **Shipped** (`5b61d9c`) | Exact | Cuts skewed-tail padding without thrashing flat tails | `league.py` |
| 9 | **`--compile`** (`torch.compile(..., dynamic=True)` on CUDA when Triton is available; auto-skips on Windows) | **Shipped** (`5b61d9c`) | Exact | Default ON; ready to benchmark live on `tower` (Linux) | `ppo.py`, `arena.py` |
| 10 | **`--gc-freeze`** (`gc.collect()` + `gc.freeze()` after update 1 + 30-min sweeps) | **Shipped** (`5b61d9c`) | Exact | Eliminates Python gen-2 GC pauses | `ppo.py` |
| 11 | **7-part waterfall telemetry** (`wf_sim/encode/learner/league/rollout/prep/grad_s`) + `expandable_segments:True` | **Shipped** (`5b61d9c`) | Exact / Infra | Live bottleneck visibility in `metrics.jsonl` + dashboard; cuts VRAM fragmentation | `arena.py`, `ppo.py`, `dashboard.py`, `dashboard.html`, `server/run.sh` |
| 12 | **Unbiased `1/p` Horvitz-Thompson advantage subsampling** (`--ht-subsample`, `35%` top + `25%` low → `~51.25%` rows) | **Shipped** (`5b61d9c`, opt-in) | Non-exact (**Tier-3 PASS**) | `train_s` `11.07 → 5.80 s` (`-47.6%`), total **`1.47×`**; 200u A/B H2H `50.3% ± 1.4%` (`meta`, 4,000g), `ppk-panel` beat/tied Full on **5/5 pools** | `ppo.py`, `auxiliary.py` |
| 13 | **Frozen static `MoveEncoder`/`movepool` table caching** (`frozen_inference_tables()` + precomputed stacked tables in `League._restack()`) | **Shipped** (`444d88e`) | Exact | `-8.4%` League `vmap` fwd + faster learner & eval inference; auto-disabled under grad | `transformer.py`, `league.py`, `ppo.py`, `evaluate.py` |
| 14 | **Chunked `Rollout` obs/struct/CTS (`Rollout.add_round`) + direct `opp_comps` packing in `auxiliary.targets`** | **Shipped** (`444d88e`) | Exact | Eliminates per-decision Python boxing in `collect()`; `-23%` aux target prep | `ppo.py`, `cts.py`, `auxiliary.py` |

---

## Tried & Decided Against (Do Not Re-Try Without New Hardware/Constraints)

| # | Idea | Outcome | Measured Result & Reason Rejected |
|---|---|---|---|
| 1 | **In-process `--overlap` (async `collect()` on secondary CUDA stream + 1-update weight lag + fresh BF16 critic pass)** | **Implemented, benchmarked & reverted** | On 1× RTX 3090 (`12.04M movepool`, `512×32`, `ep=3`, `lr=3e-5`), wall dropped only `9.26 → 8.48 s/u` (**`1.09×`**, `-8.4%`) while peak reserved VRAM jumped **`+1.4 to +3.1 GiB`** (`10.49 → 11.89–13.62 GiB`, too tight for `tower`'s 16 GB 4060 Ti already at `13.2/16.4 GiB`) and lag `approx_kl`/`clip_frac` rose ~10× (cold-start `lr=1e-4/3e-4` even tripped `target_kl=0.05` at `ep=1`). Root cause: `collect()` is already 72% GPU (`2.82 s`), so the mandatory `~1.0 s` fresh BF16 critic pass cancels out almost all of the `1.06 s` CPU work that overlap can hide on 1 GPU. *Revisit only on a 2-GPU box.* |
| 2 | **Dense `choice_logits` over `[B, 360, 4, 32]` instead of `legal.nonzero()`** | **Analyzed & rejected** | Team Preview `L = 360` padding blows dense intermediate memory to `~377 MB/call` vs `~51 MB` sparse. |
| 3 | **Reusing stale rollout critic values under 1-update weight lag** | **Rejected** (gist Section 6A) | Looks healthy through `u ~ 12` then collapses critic `explained_var` (`0.404 → 0.270`) and entropy past `u ~ 50`. Fresh BF16 critic pre-pass is mandatory if overlap is ever re-enabled. |
| 4 | **Multi-process `MPS=OFF` CUDA Graphs on 1 GPU** | **Rejected** (gist Section 3C) | Hardware GPU context preemption between learner and inference processes costs `+24%` learner time (`+0.97–1.25 s/u`), swamping collector gains. |
| 5 | **`MALLOC_ARENA_MAX=2` on single-process multi-threaded Rust pools** | **Rejected** (gist Section 3C/4) | Causes `14.0×` futex slowdown when 16–46 Rust threads share one process heap (only safe for multi-process single-threaded workers). |
| 6 | **Blanket Linux THP disable (`NUMPY_MADVISE_HUGEPAGE=0`)** | **Rejected** (gist Section 3B/4) | Flat (`1.005×`) to `-18%` slower on healthy hosts; only use if a specific machine shows multi-second THP compaction stalls. |
| 7 | **Unfused math attention (`Q@K^T + masked_fill + softmax`) replacing PyTorch SDPA** | **Rejected** (gist Section 3B) | `-21.5%` slower on BF16 consumer GPUs. |
| 8 | **Full-batch pre-tokenization when `--ht-subsample` is active** | **Rejected** (gist Section 3C) | Wastes GPU work tokenizing the ~49% of rows HT immediately discards before backward. |

---

## Remaining Ideas — Prioritized Backlog

| Priority | Idea | Expected Impact | Effort | Target Bottleneck / Notes |
|---|---|---|---|---|
| **P0** | **Measure `--compile` (`torch.compile`) + `--ht-subsample` + `512×32` on `tower` (Linux)** | High (`~1.2–1.5×` extra on top of `1.83×`) | Trivial (already implemented) | Windows lacked Triton so `--compile` auto-skipped locally. On `tower` Linux, ~85% of our `9.26 s/u` is GPU Transformer compute (`wf_grad 4.63 s` + `wf_learner 1.21 s`), which Inductor attacks directly with zero lag and minimal VRAM. |
| **P1** | **Compact integer / lazy-unpacked GPU auxiliary targets (`auxiliary.Targets`)** | Medium–High VRAM (`-2–4 GiB` peak) + minor speed | Low–Medium | Currently full kept-rollout aux targets (including `foe_moves` / `opp` / `hp` / `faint`) move to GPU upfront. Storing compact `int16`/`uint8` indices and unpacking only the active minibatch frees VRAM headroom on `tower`'s 16 GB RTX 4060 Ti (allowing larger `league_gpu_size` or `minibatch`). |
| **P1** | **Compiled stacked `League` tail (`bmm`/`baddbmm` + static `K`-buckets `{2,4,8,12,16,20}` + `dynamic=None`)** | Medium (`wf_league_s` is `1.61 s`, 17% of wall) | Medium–High | Replace eager `torch.func.vmap` over `League` snapshots with an explicit batched `(K, B, d)` compiled path using `mark_static(K)` + `mark_dynamic(B)` (avoiding the PyTorch `dynamic=True` SymInt/SDPA crash). Worth profiling on `tower` after P0 to see how big `wf_league_s` is relative to compiled `wf_grad_s`. |
| **P2** | **2-D `envs × rounds × minibatch` sweep on `tower` (16 GB 4060 Ti) & local (24 GB 3090)** | Low–Medium (`~5–15%`) | Low | Once P0 (`--compile` + HT) is measured on `tower`, sweep `(envs, rounds, minibatch)` jointly (`512×32` vs `384×42` vs `256×64`, `mb=1536/2048/3072`) to hit the exact L2/VRAM sweet spot per GPU. |
| **P2** | **Promote `--ht-subsample` to default ON (or standard preset in run scripts)** | Ergonomic / Ops | Trivial | Already passed 200-update Tier-3 A/B + 4,000g H2H + 5/5 `ppk-panel` pools (`-47.6%` `train_s`). Keep flag toggleable via `--no-ht-subsample`. |
| **P3** | **Sync-free GPU-side `optimizer.found_inf` NaN guard** | Low (safety + tiny sync savings) | Low | Only needed if we add per-minibatch NaN-skipping or static CUDA graphs; our current once-per-save `assert_model_finite()` already avoids per-step syncs. |
| **P3** | **2-GPU actor/learner overlap** (`collect` on GPU 1, `ppo_update` on GPU 0 + fresh BF16 critic pass) | High (`~1.35–1.5×`) **only on 2+ GPUs** | Medium | Single-GPU overlap stalled at `1.09×` due to SM contention; on dedicated 2-GPU hardware there is zero SM contention and `collect_s` hides completely behind `train_s`. |

---

## Already Built Into `ppokemon-rl` (Solved Before This Effort)

For completeness, major items from the reference gist that `ppokemon-rl` already had in place:
- **In-process PyO3 Rust simulator (`ppk_py.VecEnv`)** with multi-threaded `step_bound` and fused `same_step` autoresets (`wf_sim_s` is already just `0.08 s` / 1% of wall — no subprocess pipe/JSON/base64 IPC or `/dev/shm` rings needed).
- **Native Rust structured observation encoding (`observe_structured_into`)** (`wf_encode_s = 0.35 s` / 4% of wall).
- **Pure BF16 mixed-precision inference & training** (`torch.amp.autocast("cuda", dtype=torch.bfloat16)`) with FP32 master weights, FP32 GAE, and FP32 losses.
- **RAM-backed GPU working-set League** (`--league-gpu-size`, `--exploiter-gpu-size`) rotating snapshots onto GPU in BF16.
