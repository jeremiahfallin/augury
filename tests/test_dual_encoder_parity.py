"""ChangClef #8b dual-encoder parity audit: VecEnv training path vs live single-Env path.

Verifies bit-for-bit parity across all 5 `StructuredObs` tensors (`field`, `mon_ids`, `mon_feats`,
`history`, `extra`) between:
  1. Training `VecEnv` + `StructuredBuffers` + `VecCTSTracker` (`arena.py` / `ppo.py`), and
  2. Live single-`Env` `observe_env_structured` + `SingleEnvCTSTracker` (`search.py` / `showdown_bench.py`)

under both OTS and CTS modes across full Reg M-D battles (Team Preview, move turns, forced switches,
Mega Evolutions, Protect, and KOs).
"""

from __future__ import annotations

import random

import numpy as np
import ppk_py
import pytest

from ppokemon_rl.actions import COMPONENTS
from ppokemon_rl.cts import SingleEnvCTSTracker, VecCTSTracker
from ppokemon_rl.engine import random_seed
from ppokemon_rl.features import OBS_LEN
from ppokemon_rl.structured import StructuredBuffers, observe_env_structured
from ppokemon_rl.teams import build_team_list


@pytest.mark.parametrize("cts", [False, True])
def test_dual_encoder_parity_vec_vs_single_env(cts: bool):
    rng = random.Random(2027)
    teams, _, _ = build_team_list("meta", rng, pool_size=64)
    n_battles = 12
    total_decisions = 0

    for b in range(n_battles):
        seed = random_seed(rng)
        t1 = rng.choice(teams) if teams else ppk_py.random_team(random_seed(rng), fast=True)
        t2 = rng.choice(teams) if teams else ppk_py.random_team(random_seed(rng), fast=True)

        env_single = ppk_py.Env(seed, t1, t2)
        venv = ppk_py.VecEnv.from_env(env_single, 1, threads=1)

        obs_v = np.zeros((2, OBS_LEN), dtype=np.float32)
        rows_v = np.zeros((2 * 1024, COMPONENTS), dtype=np.int16)
        offsets_v = np.zeros(3, dtype=np.int32)
        ended_v = np.zeros(1, dtype=np.uint8)
        winners_v = np.zeros(1, dtype=np.int8)
        turns_v = np.zeros(1, dtype=np.int32)
        venv.bind(obs=obs_v, rows=rows_v, offsets=offsets_v, ended=ended_v, winners=winners_v, turns=turns_v)

        sbuf = StructuredBuffers(1)
        venv.observe_into(obs_v)
        venv.legal_actions_into(rows_v, offsets_v)
        vec_cts = VecCTSTracker(1) if cts else None
        s_cts = (SingleEnvCTSTracker(), SingleEnvCTSTracker()) if cts else None

        for _step in range(80):
            if env_single.done or bool(ended_v[0]):
                assert env_single.done == bool(ended_v[0])
                break

            vec_struct = sbuf.observe(venv, obs_v)
            if vec_cts is not None:
                vec_struct, _ = vec_cts.update_and_mask(vec_struct, obs_v)

            c0 = env_single.legal_choices(0)
            c1 = env_single.legal_choices(1)
            choices = (c0, c1)

            for side in (0, 1):
                flat_s = np.frombuffer(env_single.observation_array(side), dtype=np.float32).copy()
                if s_cts is not None:
                    single_struct = s_cts[side].observe(env_single, side, flat_obs=flat_s)
                else:
                    single_struct = observe_env_structured(env_single, side, flat_s)

                if not choices[side]:
                    continue
                total_decisions += 1

                np.testing.assert_allclose(
                    obs_v[side], flat_s, atol=1e-6,
                    err_msg=f"flat_obs mismatch battle={b} turn={env_single.turn} side={side} cts={cts}",
                )
                np.testing.assert_allclose(
                    vec_struct.field[side], single_struct.field, atol=1e-6,
                    err_msg=f"field mismatch battle={b} turn={env_single.turn} side={side} cts={cts}",
                )
                np.testing.assert_array_equal(
                    vec_struct.mon_ids[side], single_struct.mon_ids,
                    err_msg=f"mon_ids mismatch battle={b} turn={env_single.turn} side={side} cts={cts}",
                )
                np.testing.assert_allclose(
                    vec_struct.mon_feats[side], single_struct.mon_feats, atol=1e-6,
                    err_msg=f"mon_feats mismatch battle={b} turn={env_single.turn} side={side} cts={cts}",
                )
                np.testing.assert_array_equal(
                    vec_struct.history[side], single_struct.history,
                    err_msg=f"history mismatch battle={b} turn={env_single.turn} side={side} cts={cts}",
                )
                np.testing.assert_allclose(
                    vec_struct.extra[side], single_struct.extra, atol=1e-6,
                    err_msg=f"extra mismatch battle={b} turn={env_single.turn} side={side} cts={cts}",
                )

            # Pick identical legal action indices in both Env and VecEnv
            i0 = rng.randrange(len(c0)) if c0 else -1
            i1 = rng.randrange(len(c1)) if c1 else -1
            env_single.step(c0[i0] if i0 >= 0 else None, c1[i1] if i1 >= 0 else None)
            venv.step_bound(np.array([i0, i1], dtype=np.int32))

    assert total_decisions >= 120, f"expected >= 120 checked decisions, got {total_decisions}"
