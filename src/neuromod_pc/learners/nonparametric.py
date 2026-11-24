"""The non-parametric baselines: LWPR, LoG-GP and LGP, with the settings the paper ran them with.

They map the current input (pressures) to the current position, with no recurrent state, and learn by adding
the observation to their local models.
"""

from __future__ import annotations

import numpy as np


class LWPRLearner:
    """Locally weighted projection regression (Vijayakumar et al.), C++ library `third_party/lwpr`.

    init_D = 40 I (initial distance metric), init_alpha = 250 (initial distance-metric learning rate), with
    meta-learning and distance-metric updates on. Build the module once with `pixi run build-lwpr`.
    """

    def __init__(self, input_size: int, output_size: int, init_D: float = 40.0, init_alpha: float = 250.0):
        try:
            from pylwpr import LWPR
        except ImportError as exc:  # pragma: no cover - depends on the build step
            raise ImportError("LWPR needs its C++ module: run `pixi run build-lwpr` once") from exc
        self.model = LWPR(input_size, output_size)
        self.model.init_D = init_D * np.eye(input_size)
        self.model.init_alpha = init_alpha * np.ones([input_size, input_size])
        self.model.meta = True
        self.model.update_D = True

    def predict(self, u: np.ndarray) -> np.ndarray:
        prediction, _confidence = self.model.predict_conf(np.asarray(u).reshape(-1))
        return np.asarray(prediction)

    def update(self, u: np.ndarray, y: np.ndarray) -> None:
        self.model.update(np.asarray(u).reshape(-1), np.asarray(y).reshape(-1))

    def log(self) -> dict:
        return {}


class LoGGPLearner:
    """Locally growing GP (Lederer et al. 2021): at most 100 local GPs of at most 100 points each, ARD kernel."""

    def __init__(self, input_size: int, output_size: int, max_points: int = 100, max_models: int = 100):
        from neuromod_pc.learners._vendor.loggp import LoGGP

        self.model = LoGGP(xSize=input_size, outs=output_size, pts=max_points, N=max_models, ard=True)

    def predict(self, u: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict(np.asarray(u).reshape(-1)))

    def update(self, u: np.ndarray, y: np.ndarray) -> None:
        self.model.update(np.asarray(u).reshape(-1), np.asarray(y).reshape(-1))

    def log(self) -> dict:
        return {}


class LGPLearner:
    """Local GP regression (Nguyen-Tuong et al. 2009), one model collection per output.

    Gaussian kernel (sigma_s = 1, width 10), new local model when the best weight is below w_gen = 0.1, at most
    100 models of 100 points, prediction from the 5 nearest models, noise sigma_n = 0.01. Before the first
    model exists (or on a numerical failure) the prediction is zero, as in the original wrapper.
    """

    def __init__(self, input_size: int, output_size: int, max_points: int = 100, max_models: int = 100,
                 w_gen: float = 0.10, n_predict: int = 5):
        from neuromod_pc.learners._vendor.lgp import GaussianKernel, LGPCollection

        kernel = GaussianKernel(sigma_s=1.0, width=10.0)
        self.output_size = output_size
        self.models = [LGPCollection(kernel=kernel, w_gen=w_gen, max_local_data=max_points, max_models=max_models,
                                     n_predict=n_predict, sigma_n=0.01) for _ in range(output_size)]

    def predict(self, u: np.ndarray) -> np.ndarray:
        u = np.asarray(u).reshape(-1)
        y = np.zeros(self.output_size)
        try:
            for i, model in enumerate(self.models):
                y_i = model.eval_mean(u)
                y[i] = y_i if np.isscalar(y_i) else y_i[0]
        except (ZeroDivisionError, ValueError, AttributeError):
            return np.zeros(self.output_size)
        return y

    def update(self, u: np.ndarray, y: np.ndarray) -> None:
        u, y = np.asarray(u).reshape(-1), np.asarray(y).reshape(-1)
        for i, model in enumerate(self.models):
            model.update(u, y[i])

    def log(self) -> dict:
        return {}
