import random

import numpy as np
import pytest

from ppokemon_rl.engine import new_battle

SIDES = (0, 1)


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
