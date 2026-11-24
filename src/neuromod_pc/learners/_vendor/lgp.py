"""
Local Gaussian Process Regression
Nguyen-Tuong, Peters, Seeger — NeurIPS 2008

One LGPCollection per output dimension.
"""
import numpy as np
from scipy.linalg import solve_triangular, cholesky


# ---------------------------------------------------------------------------
# Kernel
# ---------------------------------------------------------------------------

class GaussianKernel:
    """
    k(xp, xq) = sigma_s * exp(-0.5 * width * ||xp - xq||²)

    width is a positive scalar (isotropic). The paper uses a diagonal W;
    a scalar is equivalent to W = width * I.
    """
    def __init__(self, sigma_s: float = 1.0, width: float = 10.0):
        self.sigma_s = sigma_s
        self.width = width

    def eval(self, xp: np.ndarray, xq: np.ndarray) -> float:
        """Scalar kernel between two points."""
        diff = xp - xq
        return float(self.sigma_s * np.exp(-0.5 * self.width * diff.dot(diff)))

    def eval_vec(self, X: np.ndarray, x: np.ndarray) -> np.ndarray:
        """
        Vectorised kernel between x (dim,) and every column of X (dim, N).
        Returns shape (N,). Replaces the N-iteration Python loop in predict.
        """
        diff = X - x[:, None]                          # (dim, N)
        sq_dist = np.einsum("ij,ij->j", diff, diff)    # (N,)  ||xi - x||^2
        return self.sigma_s * np.exp(-0.5 * self.width * sq_dist)

    def eval_matrix(self, X: np.ndarray) -> np.ndarray:
        """
        Vectorised symmetric kernel matrix for X (dim, N). Returns (N, N).
        Replaces the N^2-iteration Python nested loop in _rebuild.

        Uses ||xi - xj||^2 = ||xi||^2 + ||xj||^2 - 2 xi^T xj,
        reducing the computation to one BLAS matrix multiply.
        """
        sq_norms = np.einsum("ij,ij->j", X, X)                  # (N,)
        sq_dist  = sq_norms[:, None] + sq_norms[None, :] - 2.0 * (X.T @ X)
        sq_dist  = np.maximum(sq_dist, 0.0)                      # clip numerical noise
        return self.sigma_s * np.exp(-0.5 * self.width * sq_dist)


# ---------------------------------------------------------------------------
# Single local GP
# ---------------------------------------------------------------------------

class LocalGP:
    """
    One GP model covering a local region of the input space.

    Internals
    ---------
    Rather than recomputing K^{-1} from scratch on every update, we store
    the lower-Cholesky factor L of (K + sigma_n I).  This gives two modes:

      Build-up  (N < max_data): rank-1 Cholesky extension — O(N^2).
      At capacity (N = max_data): FIFO drop + full vectorised rebuild.
        The rebuild is O(N^2) kernel eval (one numpy call) + O(N^3) Cholesky
        (BLAS), but N is fixed so the cost is constant every step — no jitter.

    Data layout
    -----------
    X : (input_dim, N)
    y : (N,)
    """

    def __init__(self, kernel: GaussianKernel, sigma_n: float = 0.01,
                 max_data: int = 100):
        self.kernel   = kernel
        self.sigma_n  = sigma_n
        self.max_data = max_data

        self.X      : np.ndarray | None = None   # (dim, N)
        self.y      : np.ndarray | None = None   # (N,)
        self.L      : np.ndarray | None = None   # (N, N) lower Cholesky of K_y
        self.alpha  : np.ndarray | None = None   # (N,)   K_y^{-1} y
        self.center : np.ndarray | None = None   # (dim,)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _rebuild(self):
        """
        Full recompute of L and alpha from current X, y.
        Uses eval_matrix so the kernel computation is a single numpy call.
        """
        K_y        = self.kernel.eval_matrix(self.X) + self.sigma_n * np.eye(self.X.shape[1])
        self.L     = cholesky(K_y, lower=True)
        z          = solve_triangular(self.L,   self.y, lower=True)
        self.alpha = solve_triangular(self.L.T, z,      lower=False)
        self.center = self.X.mean(axis=1)

    def _rank1_update(self, x: np.ndarray, y_new: float):
        """
        Extend L and alpha by one point without a full rebuild — O(N^2).

        New Cholesky block:
            l  = L^{-1} k          (forward substitution)
            d  = sqrt(k_nn - l^T l)
            L' = [[L, 0], [l^T, d]]

        alpha is recovered via two further triangular solves.
        """
        k    = self.kernel.eval_vec(self.X, x)          # (N,) vectorised
        k_nn = self.kernel.eval(x, x) + self.sigma_n

        l = solve_triangular(self.L, k, lower=True)     # (N,)
        d = np.sqrt(max(k_nn - l @ l, 1e-10))           # clip for stability

        # z_old = L^{-1} y  — must be computed before self.L is overwritten
        z_old  = solve_triangular(self.L, self.y, lower=True)
        z_n    = (y_new - l @ z_old) / d

        # Back-substitution for alpha:
        #   d * alpha_n = z_n
        #   L^T alpha_old = z_old - l * alpha_n
        alpha_n   = z_n / d
        alpha_old = solve_triangular(self.L.T, z_old - l * alpha_n, lower=False)

        N     = self.L.shape[0]
        L_new = np.zeros((N + 1, N + 1))
        L_new[:N, :N] = self.L
        L_new[N,  :N] = l
        L_new[N,   N] = d

        self.L      = L_new
        self.alpha  = np.append(alpha_old, alpha_n)
        self.X      = np.hstack([self.X, x[:, None]])
        self.y      = np.append(self.y, y_new)
        self.center = self.X.mean(axis=1)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train(self, X: np.ndarray, y: np.ndarray):
        """Full initialisation from a data batch."""
        self.X = np.asarray(X, dtype=float)
        self.y = np.asarray(y, dtype=float).ravel()
        self._rebuild()

    def update(self, x: np.ndarray, y_new: float):
        """
        Online update with one new point.

        N < max_data : rank-1 Cholesky extension (O(N^2), no jitter).
        N = max_data : FIFO drop + full vectorised rebuild (constant cost).
        """
        if self.X.shape[1] < self.max_data:
            self._rank1_update(x, float(y_new))
        else:
            self.X = np.hstack([self.X[:, 1:], x[:, None]])
            self.y = np.append(self.y[1:], float(y_new))
            self._rebuild()

    def predict(self, x: np.ndarray) -> float:
        """Posterior mean at x: y_bar = k^T alpha."""
        k = self.kernel.eval_vec(self.X, x)             # vectorised — one call
        return float(k @ self.alpha)


# ---------------------------------------------------------------------------
# Collection of local GPs  (Algorithm 1 + Algorithm 2 from the paper)
# ---------------------------------------------------------------------------

class LGPCollection:
    """
    Maintains a set of LocalGP models that together cover the input space.

    Parameters
    ----------
    kernel         : shared GaussianKernel
    w_gen          : distance threshold below which a new model is spawned
                     (w_gen in the paper). In (0, sigma_s]; ~0.1*sigma_s is
                     a good starting point.
    max_local_data : max data points kept per local model
    max_models     : hard cap on the number of local models
    n_predict      : number of nearest models used for weighted prediction (M in paper)
    sigma_n        : noise variance shared by all local models
    """

    def __init__(self, kernel: GaussianKernel, w_gen: float,
                 max_local_data: int = 100, max_models: int = 50,
                 n_predict: int = 5, sigma_n: float = 0.01):
        self.kernel         = kernel
        self.w_gen          = w_gen
        self.max_local_data = max_local_data
        self.max_models     = max_models
        self.n_predict      = n_predict
        self.sigma_n        = sigma_n
        self.models: list[LocalGP] = []

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _nearest(self, x: np.ndarray) -> tuple[LocalGP | None, float]:
        """Return the model whose center is closest to x (highest kernel value)."""
        if not self.models:
            return None, -np.inf
        distances = [self.kernel.eval(m.center, x) for m in self.models]
        idx = int(np.argmax(distances))
        return self.models[idx], distances[idx]

    def _top_M(self, x: np.ndarray) -> list[tuple[float, LocalGP]]:
        """Return the n_predict nearest models sorted by descending kernel distance."""
        scored = [(self.kernel.eval(m.center, x), m) for m in self.models]
        scored.sort(key=lambda t: t[0], reverse=True)
        return scored[: self.n_predict]

    # ------------------------------------------------------------------
    # Algorithm 1 — partitioning and online learning
    # ------------------------------------------------------------------

    def update(self, x: np.ndarray, y: float):
        """
        Assign x to the nearest local model or spawn a new one.

          v = max_k w_k
          if v > w_gen  -> add to nearest model
          else          -> create new model (if budget allows)

        When the model cap is reached and no nearby model exists, the
        point is absorbed by the closest model (graceful degradation).
        """
        nearest, d = self._nearest(x)

        if (nearest is None or d < self.w_gen) and len(self.models) < self.max_models:
            m = LocalGP(self.kernel, sigma_n=self.sigma_n,
                        max_data=self.max_local_data)
            m.train(x[:, None], np.array([y]))
            self.models.append(m)
        else:
            nearest.update(x, y)

    # ------------------------------------------------------------------
    # Algorithm 2 — prediction
    # ------------------------------------------------------------------

    def eval_mean(self, x: np.ndarray) -> float:
        """
        Weighted prediction using the n_predict nearest local models.

            y_hat = sum(w_k * y_bar_k) / sum(w_k)      (Eq. 5 / Algorithm 2)

        Returns 0.0 if no models have been trained yet.
        """
        if not self.models:
            return 0.0

        top   = self._top_M(x)
        w_sum = sum(w for w, _ in top)

        if w_sum == 0.0:
            return top[0][1].predict(x)

        return sum(w * m.predict(x) for w, m in top) / w_sum

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    @property
    def n_models(self) -> int:
        return len(self.models)
