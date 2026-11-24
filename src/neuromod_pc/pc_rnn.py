"""PC-RNN-I: the perceptive subsystem G1 (paper, Section "Predictive coding recurrent neural network").

Generative model, one step (paper Eq. 2):

    x_hat_k = W_r f(x_{k-1}) + W_in f(u_{k-1}) + b      + omega_x,   omega_x ~ N(0, Pi_x^-1)
    y_hat_k = W_out f(x_{k-1})            + b_out        + omega_y,   omega_y ~ N(0, Pi_y^-1)

Free energy (paper Eq. 3), with diagonal precisions:

    F = 1/2 [ eps_y' Pi_y eps_y - ln|Pi_y| + eps_x' Pi_x eps_x - ln|Pi_x| ],
    eps_y = y_k - y_hat_k,   eps_x = x_{k-1} - x_hat_k.

Each sample runs one gradient step on F w.r.t. the state x ("infer_states") and then one w.r.t. the weights
("learn_params"), at the same step size eta.

The observation precision Pi_y is NOT inferred here: in the paper it is written from outside every step by the
neuromodulator G2 (``pc.precision_y = nm.precision()``), or held fixed for the PC-RNN-I-FP baselines. Pi_x is fixed.

Faithfulness to the code that produced the paper (``predictive_dyn_models.my_predictive_model.MyTemporalPC``):
every operation that changes a number is kept, in the same order and on the same dtypes, so the port reproduces
the original trajectories (tests/test_legacy_equivalence.py). One modelling detail differs from the paper's notation and is kept as run: the input enters through the
nonlinearity, W_in f(u), while the W_in gradient uses u (docs/implementation_notes.md).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

_NONLINEARITIES = {
    "sigmoid": (torch.sigmoid, lambda z: torch.sigmoid(z) * (1.0 - torch.sigmoid(z))),
    "tanh": (torch.tanh, lambda z: 1.0 - torch.tanh(z) ** 2.0),
    "linear": (lambda z: z, lambda z: torch.ones_like(z)),
}


class PCRNN(nn.Module):
    """One-sample-at-a-time predictive coding RNN with known input (PC-RNN-I)."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        W_in: np.ndarray,
        W_rec: np.ndarray,
        W_out: np.ndarray,
        b_rec: np.ndarray,
        b_out: np.ndarray,
        x0: np.ndarray,
        precision_x: float = 1.0,
        precision_y: float = 100.0,
        eta_infer: float = 1e-3,
        eta_learn: float = 1e-3,
        activation: str = "sigmoid",
    ):
        super().__init__()
        if activation not in _NONLINEARITIES:
            raise ValueError(f"activation must be one of {sorted(_NONLINEARITIES)}, got {activation!r}")
        self.f, self.df = _NONLINEARITIES[activation]
        self.input_size, self.hidden_size, self.output_size = input_size, hidden_size, output_size
        self.eta_infer, self.eta_learn = float(eta_infer), float(eta_learn)

        self.Wr = nn.Linear(hidden_size, hidden_size, bias=True)
        self.Win = nn.Linear(input_size, hidden_size, bias=False)
        self.Wout = nn.Linear(hidden_size, output_size, bias=True)
        with torch.no_grad():
            self.Wr.weight.copy_(torch.tensor(W_rec))
            self.Wr.bias.copy_(torch.tensor(b_rec))
            self.Win.weight.copy_(torch.tensor(W_in))
            self.Wout.weight.copy_(torch.tensor(W_out))
            self.Wout.bias.copy_(torch.tensor(b_out))

        self.x = torch.from_numpy(np.asarray(x0)).float().reshape(1, hidden_size)  # posterior state
        self.precision_x = torch.ones((1, hidden_size)) * precision_x
        self.precision_y = torch.ones((1, output_size)) * precision_y

    # --- generative model -------------------------------------------------------------------------

    def _predict(self, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(y_hat, x_hat) from the current posterior state and the input u of shape (1, 1, input_size)."""
        y_hat = self.Wout(self.f(self.x))
        x_hat = self.Wr(self.f(self.x)) + self.Win(self.f(u[:, 0, :]))
        return y_hat, x_hat

    @torch.no_grad()
    def predict(self, u: np.ndarray) -> np.ndarray:
        """Predicted observation y_hat_k for the input u_{k-1}; does not change any state."""
        y_hat, _ = self._predict(_as_input(u))
        return y_hat.numpy().reshape(-1)

    # --- inference and learning --------------------------------------------------------------------

    @torch.no_grad()
    def update(self, u: np.ndarray, y: np.ndarray) -> None:
        """One state-inference step, then one parameter-learning step, on the observation y."""
        u, y = _as_input(u), torch.from_numpy(np.asarray(y)).float().reshape(1, -1)
        self._infer_states(u, y)
        self._learn_params(u, y)

    def _infer_states(self, u: torch.Tensor, y: torch.Tensor) -> None:
        y_hat, x_hat = self._predict(u)
        err_y = self.precision_y * (y - y_hat)
        err_x = self.precision_x * (self.x - x_hat)
        d = torch.diag_embed(self.df(self.x).squeeze(0))
        grad_x = err_y @ (-d @ self.Wout.weight.T).T + err_x @ (-d @ self.Wr.weight.T).T
        self.x += -self.eta_infer * grad_x[-1, :]

    def _learn_params(self, u: torch.Tensor, y: torch.Tensor) -> None:
        y_hat, x_hat = self._predict(u)
        err_x_raw = self.x - x_hat
        err_x = self.precision_x * err_x_raw
        err_y_raw = y - y_hat
        err_y = self.precision_y * err_y_raw
        h = self.f(self.x)
        eta = self.eta_learn
        self.Wr.weight += -eta * (err_x.T @ (-h))
        self.Wout.weight += -eta * (err_y.mT @ (-h))
        grad_b = self.precision_x * err_x_raw * (-1)
        self.Wr.bias += -eta * grad_b.reshape(grad_b.shape[1])
        grad_bout = self.precision_y * err_y_raw * (-1)
        self.Wout.bias += -eta * grad_bout.reshape(grad_bout.shape[1])
        self.Win.weight += -eta * (err_x.mT @ (-u[:, 0, :]))


def _as_input(u) -> torch.Tensor:
    return torch.from_numpy(np.asarray(u)).float().reshape(1, 1, -1)
