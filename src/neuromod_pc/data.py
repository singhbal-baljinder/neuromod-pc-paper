"""The pneumatic soft-arm recordings (data/pneumatic) and their normalisation.

Each recording is a 40 Hz motor-babbling run of the three-module pneumatic arm. One text line per sample holds
the sample index, the 10 commanded pressures, and four mocap frames (base and the tip of each module), in metres.
The observation y is the position of each module tip relative to the base (9 values, millimetres in the file
format's parse, metres here); the input u is the 10 pressures.

Both are min-max normalised to [0, 1] per channel over the recording itself and rounded to 5 decimals, as in
the original pipeline (``utils_pneumatic.parse_and_normalize_babbling_data`` with a single dataset), so the
networks see exactly the values they saw for the paper. The legacy de-normalisation of predictions also rounded
to 5 decimals of a metre (10 um); that rounding is dropped here (effect on the RMSE < 0.003 mm).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "pneumatic"
RATE_HZ = 40

# Paper Table 1: perturbation experiments and the recording each one uses.
CONDITIONS = {
    "F1": "bal_babbling_openloop_40_Hz_push",  # two small pushes
    "F2": "bal_babbling_openloop_40_Hz_hold_3",  # sustained hold
    "F3": "bal_babbling_openloop_40_Hz_hold_4",  # forced trajectory
    "FA1": "bal_babbling_openloop_40_Hz_cable1off",  # one tube removed
    "FA2": "bal_babbling_openloop_40_Hz_cable1off_2",  # a different tube removed
    "FA3": "bal_babbling_openloop_40_Hz_cables12off",  # two tubes removed
}


@dataclass(frozen=True)
class Recording:
    name: str
    u: np.ndarray  # (N, 10) normalised pressures
    y: np.ndarray  # (N, 9) normalised tip positions
    y_m: np.ndarray  # (N, 9) tip positions relative to the base, metres
    y_min_m: np.ndarray  # (9,) normalisation bounds, metres
    y_max_m: np.ndarray

    def to_metres(self, y_normalised: np.ndarray) -> np.ndarray:
        return y_normalised * (self.y_max_m - self.y_min_m) + self.y_min_m


def parse(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(pressures (N, 10), tip positions relative to the base in millimetres (N, 9)) from one recording."""
    text = path.read_text()
    text = (text.replace(" array([ ", "").replace(" array([[", "").replace("[", "").replace("],", ",")
            .replace("]),", ",").replace(" ", ""))
    pressures, frames = [], []
    for line in text.split("]])\n"):
        if len(line) <= 10:
            continue
        values = [float(v) for v in line.split(",")]
        pressures.append(values[1:11])
        frames.append(values[11:23])
    pressures, frames = np.array(pressures), np.array(frames).reshape(-1, 4, 3)
    tips_mm = (frames[:, 1:, :] - frames[:, :1, :]).reshape(-1, 9) * 1000.0
    return pressures, tips_mm


def _normalise(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Min-max to [0, 1] per channel, rounded to 5 decimals as in the original pipeline (the network saw these)."""
    lo, hi = values.min(axis=0), values.max(axis=0)
    return np.round((values - lo) / (hi - lo), 5), lo, hi


def load(condition: str, n_samples: int | None = 10_000) -> Recording:
    """The recording of a paper condition (F1..FA3), first `n_samples` samples."""
    name = CONDITIONS[condition]
    pressures, tips_mm = parse(DATA_DIR / f"{name}.txt")
    u, _, _ = _normalise(pressures)
    y, lo_mm, hi_mm = _normalise(tips_mm)
    sl = slice(None, n_samples)
    return Recording(name=name, u=u[sl], y=y[sl], y_m=tips_mm[sl] * 1e-3, y_min_m=lo_mm * 1e-3, y_max_m=hi_mm * 1e-3)
