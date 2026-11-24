"""The paper's offline benchmark, in one place (paper, Experimental setup and Table 1)."""

from neuromod_pc.data import CONDITIONS, RATE_HZ

N_SAMPLES = 10_000  # first 250 s of each recording
DT = 1.0 / RATE_HZ
NOISE_LEVELS = (0.0, 0.1, 0.3, 0.5)  # std of the injected noise, normalised units
NOISE_WINDOWS = ((1000, 2500), (4000, 4400), (5500, 6500))  # samples (open intervals)
SEEDS = (1000, 1001, 1002, 1003, 1004)
CONDITION_NAMES = tuple(CONDITIONS)


def window_mask(n: int, windows=NOISE_WINDOWS):
    """Boolean mask of the samples inside the noise windows (the samples the noise is added to)."""
    import numpy as np

    k = np.arange(n)
    return np.any([(k > s) & (k < e) for s, e in windows], axis=0)
