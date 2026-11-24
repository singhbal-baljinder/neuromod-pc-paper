"""Paired statistics of the paper (Tables "pairwise_stats" and "regime_split").

Every comparison is paired by cell: one value per (condition, noise level), the seed-mean of the run-level RMSE.
The per-(cell, seed) pairing, with more power but correlated rows (seeds share the trajectory and the noise), is
computed alongside and reported in the text log only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


def holm(pvals) -> np.ndarray:
    """Holm-Bonferroni step-down adjusted p-values."""
    p = np.asarray(pvals, dtype=float)
    adjusted, running = np.empty_like(p), 0.0
    for rank, idx in enumerate(np.argsort(p)):
        running = max(running, (p.size - rank) * p[idx])
        adjusted[idx] = min(running, 1.0)
    return adjusted


def rank_biserial(differences) -> float:
    """Matched-pairs rank-biserial correlation (Kerby 2014); +1 when every difference is positive."""
    d = np.asarray(differences, dtype=float)
    d = d[d != 0]
    if d.size == 0:
        return 0.0
    ranks = np.argsort(np.argsort(np.abs(d))) + 1
    w_pos, w_neg = ranks[d > 0].sum(), ranks[d < 0].sum()
    return float((w_pos - w_neg) / (w_pos + w_neg))


def wilcoxon_p(differences) -> float:
    """Two-sided Wilcoxon signed-rank p-value; 1 when every difference is zero (no evidence either way)."""
    d = np.asarray(differences, dtype=float)
    if not np.any(d != 0):
        return 1.0
    try:
        p = float(stats.wilcoxon(d, zero_method="wilcox", correction=False, alternative="two-sided").pvalue)
    except ValueError:
        return 1.0
    return p if np.isfinite(p) else 1.0


@dataclass
class Comparison:
    method: str
    median_diff: float  # median of (method - reference), mm; > 0: the reference is better
    p_raw: float
    p_adj: float
    r: float

    @property
    def significant(self) -> bool:
        return self.p_adj < 0.05


def pairwise(matrix: pd.DataFrame, reference: str) -> tuple[list[Comparison], dict]:
    """Friedman omnibus, then each method against `reference` (Wilcoxon signed-rank, Holm across the family).

    `matrix`: rows are paired observations, columns methods. Rows with a missing value are dropped. Returns the
    comparisons sorted by adjusted p (then effect size), and the omnibus result."""
    matrix = matrix.dropna()
    if len(matrix) < 3:
        raise ValueError(f"need at least 3 complete paired rows, got {len(matrix)}")
    chi2, p_friedman = stats.friedmanchisquare(*matrix.to_numpy().T)
    others = [m for m in matrix.columns if m != reference]
    diffs = {m: (matrix[m] - matrix[reference]).to_numpy() for m in others}
    p_raw = [wilcoxon_p(diffs[m]) for m in others]
    out = [Comparison(m, float(np.median(diffs[m])), p, float(pa), rank_biserial(diffs[m]))
           for m, p, pa in zip(others, p_raw, holm(p_raw))]
    out.sort(key=lambda c: (c.p_adj, -abs(c.r)))  # stable: ties keep the panel order
    return out, {"chi2": float(chi2), "df": matrix.shape[1] - 1, "p": float(p_friedman), "n": len(matrix)}


def regime_split(runs: pd.DataFrame, reference: str, others: list[str], per_seed: bool = False) -> dict:
    """On the noisy cells, compare `others` with `reference` separately outside and inside the noise windows.

    Returns {method: {"clean": Comparison, "noisy": Comparison}} with Holm correction within each regime."""
    noisy = runs[(runs.noise > 0) & runs.method.isin([reference, *others])]
    keys = ["condition", "noise", "seed"] if per_seed else ["condition", "noise"]
    out = {m: {} for m in others}
    for regime, column in (("clean", "clean_mm"), ("noisy", "noisy_mm")):
        matrix = noisy.groupby([*keys, "method"])[column].mean().unstack("method").dropna()
        if len(matrix) < 3:
            raise ValueError(f"need at least 3 noisy cells with every PC method, got {len(matrix)}")
        diffs = {m: (matrix[m] - matrix[reference]).to_numpy() for m in others}
        p_raw = [wilcoxon_p(diffs[m]) for m in others]
        for m, p, pa in zip(others, p_raw, holm(p_raw)):
            out[m][regime] = Comparison(m, float(np.median(diffs[m])), p, float(pa), rank_biserial(diffs[m]))
        out["_n"] = len(matrix)
    return out


def bootstrap_ci(values, rng: np.random.Generator, n_boot: int = 2000, alpha: float = 0.05):
    """Mean and percentile-bootstrap confidence interval."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size < 2:
        m = float(arr.mean()) if arr.size else float("nan")
        return m, m, m
    boots = arr[rng.integers(0, arr.size, size=(n_boot, arr.size))].mean(axis=1)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(arr.mean()), float(lo), float(hi)
