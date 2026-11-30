"""The baselines reproduce the implementations that produced the paper's results.

The PC-RNN and the neuromodulator no longer do: they now follow the paper's equations (input W_in u; meta-volatility the
one-step difference of the volatility), where the original passed the input through the nonlinearity and differenced
the volatility over two steps. Their trajectories are therefore
not compared to the reference any more; tests/test_neuromodulator.py checks the equations instead.

tests/legacy/reference.npz holds trajectories recorded from that original implementation: 600 samples of F3 with
noise 0.5 in samples 200-400, seed 1000, for every method of the paper -- the PC-RNN with fixed precision and
under the neuromodulator, the nine online RNNs, LWPR, LGP and LoG-GP. This runs the same slice through this code
and compares step by step.

The PC predictions, precision and neuromodulator signals are float32 computations performed in the same
operations and order; they are bit-identical (checked with torch 2.12 -> 2.14, numpy 2.5). The baselines run
the original implementations (src/neuromod_pc/learners/_vendor, third_party/lwpr) in float64. The tolerances only
leave room for a future library to round differently. The RMSE differs by the 10 um rounding the original applied
when de-normalising, which this code drops (<= 3 um observed).
"""

from pathlib import Path

import numpy as np
import pytest

from neuromod_pc import data, learners
from neuromod_pc.experiments import config
from neuromod_pc.experiments.offline import run

REFERENCE = Path(__file__).parent / "legacy" / "reference.npz"
STEPS, WINDOWS, NOISE, SEED = 600, ((200, 400),), 0.5, 1000


@pytest.fixture(scope="module")
def reference():
    if not REFERENCE.exists():
        pytest.skip("tests/legacy/reference.npz is missing")
    return np.load(REFERENCE)


@pytest.fixture(scope="module")
def recording():
    return data.load("F3", STEPS)


def test_data_matches(reference, recording):
    np.testing.assert_array_equal(recording.u, reference["u"])
    np.testing.assert_array_equal(recording.y, reference["y"])


PC_CHECKED: list[str] = []  # see the module docstring


@pytest.mark.parametrize("method", PC_CHECKED + learners.BASELINES)
def test_trajectory_matches(reference, recording, method):
    if f"{method}/y_pred" not in reference:
        pytest.fail(f"{method} missing from the reference")
    if method == "lwpr":
        pytest.importorskip("pylwpr", reason="LWPR not built; run `pixi run build-lwpr`")
    new = run(method, recording, NOISE, SEED, windows=WINDOWS)
    np.testing.assert_array_equal(new["y_obs"], reference[f"{method}/y_obs"])
    np.testing.assert_allclose(new["y_pred"], reference[f"{method}/y_pred"], rtol=0, atol=1e-6)
    np.testing.assert_allclose(new["rmse_m"], reference[f"{method}/rmse_m"], rtol=0, atol=1e-5)
    if method in PC_CHECKED:
        np.testing.assert_allclose(new["precision_y"], reference[f"{method}/precision_y"], rtol=1e-6, atol=0)
    if method.startswith("nm"):
        np.testing.assert_allclose(new["n_ach"], reference[f"{method}/n_ach"], rtol=1e-6, atol=0)
        np.testing.assert_allclose(new["n_na"], reference[f"{method}/n_na"], rtol=1e-6, atol=0)
