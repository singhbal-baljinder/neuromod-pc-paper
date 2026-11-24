"""Load the offline benchmark's result files for the analysis.

A *cell* is one (condition, noise level) experiment; each holds one run per (method, seed). `load` reads the per-step
RMSE and timing of every run once and returns a `Results` with a tidy table of run-level numbers:

    method, condition, noise, seed, rmse_mm (trajectory mean), clean_mm / noisy_mm (outside / inside the noise
    windows), step_ms (predict + update per step, ms, array)

plus `series(...)` for any per-step array of one run (precision, neuromodulators, ...).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from neuromod_pc.experiments import config
from neuromod_pc.experiments.offline import RESULTS, path_for


@dataclass
class Results:
    root: Path
    runs: pd.DataFrame  # one row per run
    rmse_steps: dict  # (method, condition, noise, seed) -> per-step RMSE [mm], float32

    @property
    def cells(self) -> list[tuple[str, float]]:
        return sorted({(c, z) for c, z in zip(self.runs.condition, self.runs.noise)},
                      key=lambda cz: (config.CONDITION_NAMES.index(cz[0]), cz[1]))

    @property
    def seeds(self) -> list[int]:
        return sorted(self.runs.seed.unique())

    def cell_means(self, column: str = "rmse_mm") -> pd.DataFrame:
        """(condition, noise) x method table of seed-mean values."""
        return self.runs.groupby(["condition", "noise", "method"])[column].mean().unstack("method")

    def series(self, method: str, condition: str, noise: float, seed: int, key: str) -> np.ndarray:
        with np.load(path_for(method, condition, noise, seed, self.root)) as f:
            return f[key]

    def sample_size(self, noisy_only: bool = False) -> str:
        """Short disclosure of the support behind a figure, e.g. 'n = 24 cells x 5 seeds = 120 trials'."""
        runs = self.runs[self.runs.noise > 0] if noisy_only else self.runs
        per_cell = runs.groupby(["condition", "noise"]).seed.nunique()
        n_cells = len(per_cell)
        if n_cells == 0:
            return "n = 0 cells"
        if per_cell.nunique() == 1:
            s = int(per_cell.iloc[0])
            return f"n = {n_cells} cells" if s == 1 else f"n = {n_cells} cells x {s} seeds = {n_cells * s} trials"
        return f"n = {n_cells} cells, {int(per_cell.sum())} trials (seeds vary across cells)"


def load(methods, root: Path = RESULTS, conditions=config.CONDITION_NAMES, noise_levels=config.NOISE_LEVELS,
         seeds=config.SEEDS, require_all: bool = True) -> Results:
    """Read every run of the grid. With `require_all`, a missing run is an error (the statistics pair methods
    across cells, so a hole would silently change them)."""
    rows, steps, missing = [], {}, []
    for method in methods:
        for condition in conditions:
            for noise in noise_levels:
                for seed in seeds:
                    path = path_for(method, condition, noise, seed, root)
                    if not path.exists():
                        missing.append(path)
                        continue
                    with np.load(path) as f:
                        rmse = 1000.0 * f["rmse_m"]
                        step_ms = 1000.0 * (f["t_predict"] + f["t_update"])
                    m = config.window_mask(len(rmse), config.NOISE_WINDOWS)
                    rows.append({"method": method, "condition": condition, "noise": float(noise), "seed": int(seed),
                                 "rmse_mm": float(np.mean(rmse[np.isfinite(rmse)])),
                                 "clean_mm": float(np.mean(rmse[~m])), "noisy_mm": float(np.mean(rmse[m])),
                                 "step_ms": step_ms.astype(np.float32)})
                    steps[(method, condition, float(noise), int(seed))] = rmse.astype(np.float32)
    if missing and require_all:
        listing = "\n  ".join(str(p) for p in missing[:10])
        raise FileNotFoundError(f"{len(missing)} runs missing, e.g.\n  {listing}\nrun the benchmark first "
                                f"(pixi run offline) or pass the subset you have")
    return Results(Path(root), pd.DataFrame(rows), steps)
