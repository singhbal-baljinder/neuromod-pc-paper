"""The properties of G2 that the paper states (Section "Neuromodulation inference", Fig. 2)."""

import numpy as np
import pytest
import torch

from neuromod_pc.neuromodulator import Neuromodulator, NMParams


def _relax(n_ach: float, n_na: float, eps: float, steps: int, pi0: float = 1.0, params=NMParams()) -> list[float]:
    """Run only the precision update with the modulators held at fixed values."""
    nm = Neuromodulator(1, pi_init=pi0, dt=1 / 40, params=params)
    nm.n_ACh, nm.n_NA = torch.tensor(n_ach), torch.tensor(n_na)
    trace = []
    for _ in range(steps):
        nm._infer(torch.tensor([[eps]]))
        trace.append(float(nm.precision()))
    return trace


def test_fixed_point_is_one_over_ach_eps2():
    pi = _relax(n_ach=2.0, n_na=500.0, eps=0.3, steps=5000)[-1]
    assert pi == pytest.approx(1.0 / (2.0 * 0.3 ** 2), rel=1e-3)


def test_ach_sets_the_level():
    low_ach = _relax(n_ach=1.0, n_na=500.0, eps=0.3, steps=5000)[-1]
    high_ach = _relax(n_ach=4.0, n_na=500.0, eps=0.3, steps=5000)[-1]
    assert high_ach == pytest.approx(low_ach / 4.0, rel=1e-3)


def test_na_sets_the_speed():
    target = 1.0 / (1.0 * 0.3 ** 2)
    slow = _relax(n_ach=1.0, n_na=10.0, eps=0.3, steps=200)
    fast = _relax(n_ach=1.0, n_na=100.0, eps=0.3, steps=200)
    assert abs(fast[-1] - target) < abs(slow[-1] - target)


def test_precision_stays_in_bounds():
    params = NMParams(pi_min=0.1, pi_max=100.0)
    assert min(_relax(n_ach=1e3, n_na=1e3, eps=5.0, steps=500, params=params)) >= 0.1 - 1e-6
    assert max(_relax(n_ach=1e-3, n_na=1e3, eps=1e-3, steps=500, params=params)) <= 100.0 + 1e-4


def test_variance_rise_drives_na_up_and_ach_gate_down():
    """A sudden rise of the error volatility opens the NA gate (fast change) and closes ACh's phasic part."""
    nm = Neuromodulator(1, pi_init=100.0, dt=1 / 40)
    rng = np.random.default_rng(0)
    for _ in range(200):  # quiet: small error with some spread, so sigma > 0 and Delta < 0
        e = 0.05 + 0.01 * rng.standard_normal()
        nm.update(np.array([e]), abs(e))
    quiet_na, quiet_gate = float(nm.n_NA), float(nm.n_ACh) / float(nm.sigma)
    assert quiet_na < 2.0 * nm.p.K_NA_min  # NA gate closed
    assert quiet_gate > 0.9 * (nm.p.K_ACh_max + nm.p.K_ACh_min)  # ACh phasic gate open
    nm.update(np.array([0.5]), 0.5)  # the error jumps
    assert float(nm.n_NA) > 100 * quiet_na
    assert float(nm.n_ACh) / float(nm.sigma) < 0.1 * quiet_gate


def test_volatility_is_std_and_meta_volatility_one_step():
    """Eq. 10: sigma is the standard deviation of the last T errors, sdot its one-step difference over dt."""
    from neuromod_pc.neuromodulator import Neuromodulator, NMParams
    import torch
    T, dt = 5, 0.025
    nm = Neuromodulator(output_size=3, pi_init=100.0, dt=dt, params=NMParams(T=T))
    errors = [0.3, 0.1, 0.7, 0.2, 0.9, 0.4, 0.05]
    window, prev = [0.0] * T, 0.0
    for e in errors:
        nm.update(torch.full((3,), 0.1), e)
        window = [e] + window[:-1]
        var = float(torch.tensor(window).std(unbiased=False))
        assert abs(float(nm.sigma) - var) < 1e-6
        assert abs(float(nm.sigma_dot) - (var - prev) / dt) < 1e-4
        prev = var
