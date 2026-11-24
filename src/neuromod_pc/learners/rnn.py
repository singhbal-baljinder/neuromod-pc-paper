"""The nine online-RNN baselines: one vanilla RNN, nine online gradient approximations (Marschall et al. 2020).

All share the PC-RNN's initial weights (same seed, same draw order) and its sigmoid hidden activation; the output
is linear and the loss the squared error, minimised by plain SGD (learning rate 1e-3, one step per sample).

Per sample: `predict` advances the network one step on the input and reads its output; `update` attaches the
observation to that same forward pass, lets the algorithm compute its gradient estimate and takes the SGD step.
(An earlier version of the original wrapper stepped the network a second time inside `update`; the code that
produced the paper had already fixed this, and so does this port.)
"""

from __future__ import annotations

import numpy as np

from neuromod_pc.learners._vendor.online_rnn import learning_algorithms as la
from neuromod_pc.learners._vendor.online_rnn.functions import identity, mean_squared_error, sigmoid, tanh
from neuromod_pc.learners._vendor.online_rnn.network import RNN
from neuromod_pc.learners._vendor.online_rnn.optimizers import Stochastic_Gradient_Descent

ACTIVATIONS = {"sigmoid": sigmoid, "tanh": tanh, "identity": identity}


def _algorithm(name: str, rnn: RNN, learning_rate: float, truncation: int):
    """Constructors as in the original wrapper (several draw random matrices from numpy's global generator)."""
    builders = {
        "rtrl": lambda: la.RTRL(rnn),
        "kf_rtrl": lambda: la.KF_RTRL(rnn),
        "reverse_kf_rtrl": lambda: la.Reverse_KF_RTRL(rnn),
        "rflo": lambda: la.RFLO(rnn, alpha=1),
        "dni": lambda: la.DNI(rnn, optimizer=Stochastic_Gradient_Descent(lr=learning_rate)),
        "efficient_bptt": lambda: la.Efficient_BPTT(rnn, T_truncation=truncation),
        "future_bptt": lambda: la.Future_BPTT(rnn, T_truncation=truncation),
        "kernl": lambda: la.KeRNL(rnn, optimizer=Stochastic_Gradient_Descent(lr=learning_rate)),
        "uoro": lambda: la.UORO(rnn),
    }
    if name not in builders:
        raise ValueError(f"unknown online-RNN algorithm {name!r}; available: {sorted(builders)}")
    return builders[name]()


class OnlineRNNLearner:
    def __init__(self, weights: dict, algorithm: str, learning_rate: float = 1e-3, truncation: int = 100,
                 activation: str = "sigmoid"):
        self.rnn = RNN(weights["W_in"], weights["W_rec"], weights["W_out"], weights["b_rec"], weights["b_out"],
                       h=weights["x0"], activation=ACTIVATIONS[activation], alpha=1, output=identity,
                       loss=mean_squared_error)
        self.optimizer = Stochastic_Gradient_Descent(lr=learning_rate)
        self.algorithm = _algorithm(algorithm, self.rnn, learning_rate, truncation)
        self.rnn.x_prev = np.zeros(self.rnn.n_in)
        self.rnn.y_prev = np.zeros(self.rnn.n_out)
        self._stepped = False

    def predict(self, u: np.ndarray) -> np.ndarray:
        self.rnn.next_state(np.asarray(u, dtype=float).reshape(-1))
        self.rnn.z_out()
        self._stepped = True
        return np.array(self.rnn.output.f(self.rnn.z)).reshape(-1)

    def update(self, u: np.ndarray, y: np.ndarray) -> None:
        if not self._stepped:
            self.predict(u)
        rnn = self.rnn
        rnn.x = np.asarray(u, dtype=float).reshape(-1)
        rnn.y = np.asarray(y, dtype=float).reshape(-1)
        rnn.y_hat = rnn.output.f(rnn.z)
        rnn.error = rnn.loss.f_prime(rnn.z, rnn.y)
        self.algorithm.update_learning_vars()
        grads = self.algorithm()
        rnn.params = self.optimizer.get_updated_params(rnn.params, grads)
        rnn.W_rec, rnn.W_in, rnn.b_rec, rnn.W_out, rnn.b_out = rnn.params
        rnn.x_prev, rnn.y_prev = rnn.x.copy(), rnn.y.copy()
        self._stepped = False

    def log(self) -> dict:
        return {}
