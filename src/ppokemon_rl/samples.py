"""Send a sample of training/evaluation battles to the server's fuzz campaign.

The campaign replays every battle dropped into the samples folder against Pokémon
Showdown; one where the engine and Showdown disagree becomes a fix task for the engine.
This tests the engine on the situations your policies actually reach, which random
fuzzing can miss. See docs/RL_TRAINING.md in the engine repository.

Battles that cannot be replayed by Showdown (species_overrides, fast PRNG, reseeded,
or non-recording VecEnv slots) raise ValueError on `env.record()` and are skipped.
"""

import json
import os
import random
import socket
import time
import warnings
from pathlib import Path

import ppk_py


class SampleWriter:
    """Saves about `rate` of the finished battles it's shown, at most `max_per_hour`.

    `folder` defaults to `$PPK_SAMPLES_DIR`; with neither, nothing is saved. Call
    `maybe_save(env)` once per finished battle.
    """

    def __init__(self, folder: str | os.PathLike | None = None, rate: float = 1 / 1000,
                 max_per_hour: int = 2000, run: str | None = None, rng: random.Random | None = None):
        folder = folder or os.environ.get("PPK_SAMPLES_DIR")
        self.folder = Path(folder) if folder else None
        if self.folder and not self.folder.is_dir():
            raise FileNotFoundError(f"samples folder {self.folder} doesn't exist")
        if self.folder and not hasattr(ppk_py.Env, "record"):
            warnings.warn("This engine build has no Env.record() yet (engine task R03), so no samples are "
                          "saved. Run upgrade_engine.py once R03 is accepted.", stacklevel=2)
            self.folder = None
        self.rate = rate
        self.max_per_hour = max_per_hour
        self.prefix = f"{socket.gethostname()}-{os.getpid()}-{run or time.strftime('%Y%m%d-%H%M%S')}"
        self.rng = rng or random.Random()
        self.saved = 0
        self.skipped = 0
        self._hour = None
        self._this_hour = 0

    def maybe_save(self, env: ppk_py.Env) -> Path | None:
        """Save `env`'s battle with probability `rate`; returns the file written, if any."""
        if self.folder is None or self.rng.random() >= self.rate:
            return None
        hour = int(time.time() // 3600)
        if hour != self._hour:
            self._hour, self._this_hour = hour, 0
        if self._this_hour >= self.max_per_hour:
            return None
        try:
            record = env.record()
        except ValueError:
            # Non-replayable battle (species_overrides, fast PRNG, reseeded, or record=False).
            self.skipped += 1
            return None
        self._this_hour += 1
        self.saved += 1
        path = self.folder / f"{self.prefix}-{self.saved:06d}.json"
        # The campaign may pick a file up at any moment: write it whole under another name first.
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(record))
        os.replace(tmp, path)
        return path
