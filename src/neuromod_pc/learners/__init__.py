"""Every online learner compared in the paper, behind one interface.

    learner = make("nm", input_size=10, output_size=9, dt=1/40)
    y_hat = learner.predict(u)        # prediction of the next observation, before seeing it
    learner.update(u, y_observed)     # learn from the (possibly noisy) observation
    learner.log()                     # per-step diagnostics (precision, neuromodulators, ...)

All recurrent learners start from the same initial weights for a given seed: `make` draws them from numpy's
global generator in a fixed order (W_in, W_rec, W_out, x0), exactly as the original wrapper did, so the caller
seeds once and every method gets the same matrices. (The draw happens for the non-parametric methods too, so
the generator is in the same state when any method's own constructor runs.)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from neuromod_pc.learners.pc import PCLearner, make_pc
from neuromod_pc.learners.rnn import OnlineRNNLearner

HIDDEN_SIZE = 100


@dataclass(frozen=True)
class Method:
    key: str
    label: str  # as printed in the paper's figures and tables
    family: str  # "pc", "rnn" or "nonparametric"
    options: dict


RNN_ALGORITHMS = {"rtrl": "RTRL", "kf_rtrl": "KF-RTRL", "reverse_kf_rtrl": "Rev-KF-RTRL", "rflo": "RFLO",
                  "dni": "DNI", "efficient_bptt": "E-BPTT", "future_bptt": "F-BPTT", "kernl": "KERNL",
                  "uoro": "UORO"}

# Every method of the paper. `nm` is the proposed method (G2 with the parameters of Table 2, pi_0 = 100).
METHODS: dict[str, Method] = {m.key: m for m in [
    Method("fp_low", r"PC-RNN-I-FP ($\pi_y=0.1$)", "pc", {"precision_y": 0.1}),
    Method("fp_high", r"PC-RNN-I-FP ($\pi_y=100$)", "pc", {"precision_y": 100.0}),
    Method("nm", r"PC-RNN-I-AP ($\pi^{0}_y=100$)", "pc", {"precision_y": 100.0, "nm": True}),
    *[Method(f"rnn_{alg}", label, "rnn", {"algorithm": alg}) for alg, label in RNN_ALGORITHMS.items()],
    Method("lwpr", "LWPR", "nonparametric", {}),
    Method("lgp", "LGP", "nonparametric", {}),
    Method("log_gp", "LoG-GP", "nonparametric", {}),
]}

PC_METHODS = [k for k, m in METHODS.items() if m.family == "pc"]
BASELINES = [k for k, m in METHODS.items() if m.family != "pc"]


def draw_initial_weights(input_size: int, output_size: int, hidden_size: int = HIDDEN_SIZE) -> dict:
    """Initial weights shared by every recurrent learner (paper Table 3), from numpy's global generator."""
    return {
        "W_in": np.random.normal(0, np.sqrt(1 / input_size), (hidden_size, input_size)),
        "W_rec": np.random.normal(0, np.sqrt(1 / hidden_size), (hidden_size, hidden_size)),
        "W_out": np.random.normal(0, np.sqrt(1 / hidden_size), (output_size, hidden_size)),
        "b_rec": np.zeros(hidden_size),
        "b_out": np.zeros(output_size),
        "x0": np.random.normal(0, np.sqrt(1 / hidden_size), (hidden_size,)),
    }


def make(key: str, input_size: int, output_size: int, dt: float):
    """A fresh learner for the method `key`; seed numpy/torch before calling for reproducible weights."""
    if key not in METHODS:
        raise ValueError(f"unknown method {key!r}; available: {sorted(METHODS)}")
    method = METHODS[key]
    weights = draw_initial_weights(input_size, output_size)
    if method.family == "pc":
        return make_pc(weights, input_size, output_size, dt, **method.options)
    if method.family == "rnn":
        return OnlineRNNLearner(weights, **method.options)
    from neuromod_pc.learners import nonparametric

    cls = {"lwpr": nonparametric.LWPRLearner, "lgp": nonparametric.LGPLearner,
           "log_gp": nonparametric.LoGGPLearner}[key]
    return cls(input_size, output_size, **method.options)


__all__ = ["BASELINES", "METHODS", "PC_METHODS", "Method", "OnlineRNNLearner", "PCLearner", "draw_initial_weights",
           "make"]
