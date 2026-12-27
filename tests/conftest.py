import random

import numpy as np
import pytest
import torch

from ppokemon_rl.engine import new_battle

SIDES = (0, 1)


@pytest.fixture(autouse=True)
def _isolate_rng_state():
    """Save and restore global Python/NumPy/PyTorch RNG state around every test."""
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.random.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def random_states(battles: int, seed: int = 0):
    """(env, side, obs) at every decision of `battles` random battles, before it's made."""
    rng = random.Random(seed)
    for _ in range(battles):
        env = new_battle(rng)
        while not env.done and env.turn < 200:
            picks = []
            for side in SIDES:
                choices = env.legal_choices(side)
                if choices:
                    yield env, side, np.frombuffer(env.observation_array(side), dtype=np.float32)
                picks.append(rng.choice(choices) if choices else None)
            env.step(*picks)


@pytest.fixture(scope="session")
def states():
    """Snapshots (cloned envs) of decisions from 40 random battles."""
    return [(env.clone(), side, obs.copy()) for env, side, obs in random_states(40)]
