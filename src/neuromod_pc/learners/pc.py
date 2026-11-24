"""PC-RNN-I with fixed precision (FP) or with its precision driven by the neuromodulator (paper Algorithm 1)."""

from __future__ import annotations

import numpy as np

from neuromod_pc.neuromodulator import Neuromodulator, NMParams
from neuromod_pc.pc_rnn import PCRNN


class PCLearner:
    """G1, optionally under G2.

    Per sample k (Algorithm 1): G1 predicts; once k > T, G2 takes G1's prediction error on the observation,
    updates its precision belief, and writes it into G1; then G1 runs inference and learning on the observation.
    Before that, G1 runs at its initial precision while G2's window has nothing to read.
    """

    def __init__(self, g1: PCRNN, g2: Neuromodulator | None = None):
        self.g1, self.g2 = g1, g2
        self._k = 0
        self._y_hat = None
        self._log = {"n_ach": 0.0, "n_na": 1.0, "f_nm": np.nan}

    def predict(self, u: np.ndarray) -> np.ndarray:
        self._y_hat = self.g1.predict(u)
        return self._y_hat

    def update(self, u: np.ndarray, y: np.ndarray) -> None:
        if self._y_hat is None:
            self.predict(u)
        if self.g2 is not None and self._k > self.g2.p.T:
            eps = y - self._y_hat
            info = self.g2.update(eps, float(np.linalg.norm(eps)))
            self.g1.precision_y = self.g2.precision()
            self._log = {"n_ach": info["n_ACh"], "n_na": info["n_NA"], "f_nm": info["F"]}
        self.g1.update(u, y)
        self._k += 1
        self._y_hat = None

    def log(self) -> dict:
        return {"precision_y": self.g1.precision_y.numpy().reshape(-1).copy(), **self._log}


def make_pc(weights: dict, input_size: int, output_size: int, dt: float, precision_y: float,
            nm: bool = False, nm_params: NMParams = NMParams(), precision_x: float = 1.0,
            eta: float = 1e-3) -> PCLearner:
    g1 = PCRNN(input_size, weights["W_in"].shape[0], output_size, **weights, precision_x=precision_x,
               precision_y=precision_y, eta_infer=eta, eta_learn=eta)
    g2 = None
    if nm:
        g2 = Neuromodulator(output_size, pi_init=precision_y, dt=dt, params=nm_params)
    return PCLearner(g1, g2)
