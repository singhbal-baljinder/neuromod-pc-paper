"""Intermittent observation noise (paper, Experimental conditions).

White Gaussian noise of standard deviation `level` (in normalised observation units, i.e. a fraction of each
channel's range) is added to the observation inside the noise windows only. One standard-normal vector is drawn
every step whether or not the window is open, so the noise sequence depends only on the seed and is identical
for every method compared on a cell.
"""

from __future__ import annotations

import numpy as np


class IntermittentNoise:
    def __init__(self, level: float, windows, size: int, seed: int):
        self.level, self.windows, self.size = float(level), tuple(windows), int(size)
        self._rng = np.random.default_rng(seed)

    def is_on(self, k: int) -> bool:
        return any(start < k < end for start, end in self.windows)  # open interval, as run

    def __call__(self, k: int, y: np.ndarray) -> np.ndarray:
        draw = self._rng.standard_normal(self.size)
        return y + draw * (self.level if self.is_on(k) else 0.0)
