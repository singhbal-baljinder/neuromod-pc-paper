"""The neuromodulatory subsystem G2 (paper, Sections "Neuro-modulatory system generative model" and
"Neuro-modulation inference").

G2 observes only G1's prediction error eps_y and holds a belief pi about its precision. Per step:

1. Pinned states (infinite-precision channels, paper Eqs. 9-10). From the scalar error magnitude e_k:
       sigma_k  = standard deviation of the last T values of e            (volatility)
       sdot_k   = (sigma_k - sigma_{k-2}) / dt                            (meta-volatility; see note)
       Delta_k  = sdot_k - alpha * sigma_k
       n_NA     = K_NA_max  * s( beta * Delta_k) + K_NA_min
       n_ACh    = (K_ACh_max * s(-beta * Delta_k) + K_ACh_min) * sigma_k
2. Inference (paper Eq. 15): one gradient step on F_NM in the log-precision l = ln pi,
       l <- clip( l - eta_0 * n_NA * 1/2 (n_ACh * exp(l) * eps_y^2 - 1),  [ln pi_L, ln pi_H] )
   whose fixed point is pi* = 1 / (n_ACh eps_y^2): ACh sets the level, NA the speed.

The parameters of Table 2 are fixed. The operations are those of the code that produced the paper, in the same
order. Three details are described in docs/implementation_notes.md:
- sigma is the rolling standard deviation of e (the manuscript writes the variance);
- the caller passes e = ||eps_y||_2 (the manuscript writes the mean squared error);
- sdot differences sigma against its value two steps back, not one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import torch

_SIGMOID_CLAMP = 50.0


def _sigmoid(z: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(torch.clamp(z, -_SIGMOID_CLAMP, _SIGMOID_CLAMP))


@dataclass(frozen=True)
class NMParams:
    """Hyperparameters of G2; defaults are the paper's Table 2."""

    K_ACh_max: float = 1000.0
    K_ACh_min: float = 1.0
    K_NA_max: float = 1000.0
    K_NA_min: float = 1.0
    alpha: float = 1.0
    beta: float = 1000.0
    T: int = 100  # rolling window for sigma (samples; 2.5 s at 40 Hz)
    eta_0: float = 1e-3  # base step of the log-precision update
    pi_min: float = 0.1
    pi_max: float = 100.0

    def as_dict(self) -> dict:
        return asdict(self)


class Neuromodulator:
    """G2: infers the observation precision of G1 from G1's prediction errors."""

    def __init__(self, output_size: int, pi_init: float, dt: float, params: NMParams = NMParams()):
        if not 0.0 < params.pi_min < params.pi_max:
            raise ValueError(f"require 0 < pi_min < pi_max, got {params.pi_min}, {params.pi_max}")
        self.p, self.dt = params, float(dt)
        self.output_size = output_size
        self._log_lo, self._log_hi = math.log(params.pi_min), math.log(params.pi_max)

        # Gate parameters (Table 2), as tensors.
        self.theta = {k: torch.tensor(float(getattr(params, k))) for k in ("K_ACh_max", "K_ACh_min", "alpha", "beta")}
        self.K_NA_max, self.K_NA_min = torch.tensor(float(params.K_NA_max)), torch.tensor(float(params.K_NA_min))

        # State.
        self.log_pi = torch.full((1, output_size), float(math.log(float(pi_init))))
        self._e_buffer = torch.zeros(int(params.T))
        self.sigma = torch.tensor(0.0)
        self._sigma_prev = torch.tensor(0.0)  # sigma one step back, so sdot spans two steps (as run)
        self.sigma_dot = torch.tensor(0.0)
        self.n_ACh = torch.tensor(0.0)
        self.n_NA = torch.tensor(1.0)
        self._delta = torch.tensor(0.0)

    # --- public API ---------------------------------------------------------------------------------

    def precision(self) -> torch.Tensor:
        """pi as a (1, output_size) float32 tensor, to write into G1."""
        return torch.exp(self.log_pi).detach().clone()

    def update(self, eps_y, e_rms: float) -> dict:
        """One G2 step on G1's prediction error eps_y (shape (output_size,)) with magnitude e_rms."""
        eps_y = torch.as_tensor(eps_y).float().reshape(1, self.output_size)
        self._pin_states(torch.tensor(float(e_rms)))
        self._infer(eps_y)
        return {"F": float(self.free_energy(eps_y)), "n_ACh": float(self.n_ACh), "n_NA": float(self.n_NA),
                "sigma": float(self.sigma), "sigma_dot": float(self.sigma_dot)}

    def free_energy(self, eps_y: torch.Tensor) -> torch.Tensor:
        """F_NM summed over outputs (paper Eq. 13, log-precision form); diagnostic only."""
        n = self.n_ACh
        return 0.5 * (n * torch.exp(self.log_pi) * eps_y ** 2 - torch.log(torch.clamp(n, min=1e-30))
                      - self.log_pi).sum()

    # --- steps --------------------------------------------------------------------------------------

    def _pin_states(self, e: torch.Tensor) -> None:
        self._e_buffer = torch.roll(self._e_buffer, 1)
        self._e_buffer[0] = e
        mean = self._e_buffer.mean()
        sigma_new = torch.sqrt(torch.clamp(((self._e_buffer - mean) ** 2).mean(), min=0.0))
        self.sigma_dot = (sigma_new - self._sigma_prev) / self.dt
        self._sigma_prev = self.sigma.clone()
        self.sigma = sigma_new

        th = self.theta
        self._delta = self.sigma_dot - th["alpha"] * self.sigma
        self.n_NA = self.K_NA_max * _sigmoid(th["beta"] * self._delta) + self.K_NA_min
        self.n_ACh = (th["K_ACh_max"] * _sigmoid(-th["beta"] * self._delta) + th["K_ACh_min"]) * self.sigma

    def _infer(self, eps_y: torch.Tensor) -> None:
        grad = 0.5 * (self.n_ACh * torch.exp(self.log_pi) * eps_y ** 2 - 1.0)
        self.log_pi = torch.clamp(self.log_pi - self.p.eta_0 * self.n_NA * grad, self._log_lo, self._log_hi)
