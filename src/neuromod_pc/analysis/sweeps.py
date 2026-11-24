"""The three parameter-sweep figures of the paper (section "Parameter ablation and interpretability").

    python -m neuromod_pc.analysis.sweeps          # after `python -m neuromod_pc.experiments.sweeps`

writes into results/paper/figures/:

    sweep_fixed_phasicness_beta_K_NA_min_paper_figure_pct_vs_FP_high.pdf
        (A) improvement over FP-high per (beta, K_NA_min), (B) phasic index of n_NA (its coefficient of variation),
        (C) one point per configuration, Spearman rho with a bootstrap CI and a log fit
    sweep_fixed_K_ACh_inverted_U_pct_vs_FP_high.pdf
        improvement over FP-high against K_ACh_min, one curve per K_ACh_max
    sweep_fixed_T_alpha_alpha1_T_effects.pdf
        at alpha = 1: (A) RMSE outside / at the onset of / during the noise windows and overall, against T,
        (B) RMSE jump at noise onset and drop at noise offset

Improvement over FP-high = 100 (RMSE_FP-high - RMSE) / RMSE_FP-high, per run against the FP-high run of the same cell
and seed, then averaged over the runs of a configuration.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats as sstats

from neuromod_pc.analysis import style
from neuromod_pc.experiments import config, sweeps
from neuromod_pc.experiments.offline import RESULTS as OFFLINE, path_for

OUT = OFFLINE.parent / "paper" / "figures"
PHASIC_WARMUP = 0.05  # fraction of the G2 trace skipped before the phasic index
TRANSIENT = int(3.0 * config.RATE_HZ)  # samples: the 3 s after a noise edge
PUBLICATION_RC = {
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif", "serif"], "font.size": 9,
    "axes.titlesize": 10, "axes.labelsize": 9, "axes.linewidth": 0.6, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "legend.fontsize": 8, "legend.frameon": False, "mathtext.fontset": "stix", "axes.titlepad": 5,
    "axes.labelpad": 3, "savefig.dpi": 600,
}
PRETTY = {"beta": r"$\beta_{ap}$", "alpha": r"$\alpha$", "K_ACh_max": r"$K_{ACh}^{max}$",
          "K_ACh_min": r"$K_{ACh}^{min}$", "K_NA_min": r"$K_{NA}^{min}$", "T": r"$T$"}


def tick(v) -> str:
    v = float(v)
    if v == 0:
        return "0"
    if abs(v) < 0.01 or abs(v) >= 10000:
        return f"{v:.0e}".replace("e+0", "e+").replace("e-0", "e-")
    return f"{v:g}"


# --- loading --------------------------------------------------------------------------------------------------------

def load(sweep: str, root: Path = sweeps.RESULTS, offline: Path = OFFLINE) -> list[dict]:
    """One record per run: the configuration, the cell, the RMSE (mm, per step and mean), the FP-high reference
    RMSE of the same cell and seed, and the n_NA trace from G2's first step on."""
    fp_high = {}
    records, missing = [], []
    for combo in sweeps.configurations(sweep):
        T = int(combo.get("T", sweeps.params_for(combo).T))
        for c in sweeps.CONDITIONS:
            for z in sweeps.NOISE_LEVELS:
                for seed in sweeps.SEEDS:
                    f = sweeps.path(sweep, combo, c, z, seed, root)
                    if not f.exists():
                        missing.append(f)
                        continue
                    key = (c, z, seed)
                    if key not in fp_high:
                        with np.load(path_for("fp_high", c, z, seed, offline)) as ref:
                            fp_high[key] = 1000.0 * float(np.mean(ref["rmse_m"]))
                    with np.load(f) as d:
                        rmse = 1000.0 * d["rmse_m"].astype(float)
                        n_na = d["n_na"][T + 1:].astype(float)
                    records.append({"combo": combo, "condition": c, "noise": z, "seed": seed, "rmse": rmse,
                                    "rmse_mm": float(rmse.mean()), "fp_high_mm": fp_high[key], "n_na": n_na})
    if missing:
        raise FileNotFoundError(f"{len(missing)} runs of sweep {sweep!r} missing, e.g. {missing[0]}; "
                                f"run python -m neuromod_pc.experiments.sweeps --sweeps {sweep}")
    return records


def improvement(r: dict) -> float:
    return 100.0 * (r["fp_high_mm"] - r["rmse_mm"]) / r["fp_high_mm"]


def phasic_index(n_na: np.ndarray, warmup: float = PHASIC_WARMUP) -> float:
    """Coefficient of variation of n_NA after the first `warmup` fraction of G2's trace (high = phasic)."""
    post = n_na[int(round(warmup * len(n_na))):]
    mu = float(np.mean(post)) if len(post) > 1 else float("nan")
    return float(np.std(post)) / mu if np.isfinite(mu) and abs(mu) > 1e-9 else float("nan")


def _grid(records, keys, value):
    xs = sorted({r["combo"][keys[0]] for r in records})
    ys = sorted({r["combo"][keys[1]] for r in records})
    M = np.full((len(ys), len(xs)), np.nan)
    for j, x in enumerate(xs):
        for i, y in enumerate(ys):
            v = [value(r) for r in records if r["combo"][keys[0]] == x and r["combo"][keys[1]] == y]
            v = [a for a in v if np.isfinite(a)]
            if v:
                M[i, j] = np.mean(v)
    return M, xs, ys


def _annotate(ax, M, fmt, fontsize=6, light=0.55):
    lo, hi = np.nanmin(M), np.nanmax(M)
    span = max(hi - lo, 1e-9)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=fontsize,
                        color="white" if (M[i, j] - lo) / span > light else "black")


def bootstrap_spearman(x, y, n_boot=1000, seed=12345):
    """95% percentile CI of Spearman's rho, resampling (x, y) pairs; degenerate resamples dropped."""
    rng, rhos = np.random.default_rng(seed), []
    for _ in range(n_boot):
        idx = rng.integers(0, len(x), size=len(x))
        if np.all(x[idx] == x[idx][0]) or np.all(y[idx] == y[idx][0]):
            continue
        rho = sstats.spearmanr(x[idx], y[idx]).statistic
        if np.isfinite(rho):
            rhos.append(rho)
    if len(rhos) < n_boot // 2:
        return float("nan"), float("nan")
    return float(np.percentile(rhos, 2.5)), float(np.percentile(rhos, 97.5))


def log_fit(x, y, n_query=200):
    """Least squares y = a + b log(x + c), c by grid search (closed form in a, b)."""
    span = float(x.max() - x.min())
    eps = 1e-6 * span
    c_min = max(eps, -float(x.min()) + eps)
    best = (np.inf, 0.0, 0.0, c_min)
    for c in np.geomspace(c_min, max(c_min * 1e4, span * 10), 50):
        b, a = np.polyfit(np.log(x + c), y, 1)
        err = float(np.sqrt(np.mean((y - a - b * np.log(x + c)) ** 2)))
        if err < best[0]:
            best = (err, a, b, c)
    _, a, b, c = best
    xq = np.linspace(x.min(), x.max(), n_query)
    return xq, a + b * np.log(xq + c), c


# --- figures --------------------------------------------------------------------------------------------------------

def phasicness_figure(records):
    keys = list(sweeps.SWEEPS["phasicness_beta_K_NA_min"])
    perf, xs, ys = _grid(records, keys, improvement)
    phasic, _, _ = _grid(records, keys, lambda r: phasic_index(r["n_na"]))
    perf, phasic, ys_shown = np.flipud(perf), np.flipud(phasic), list(reversed(ys))

    per_combo = {}
    for r in records:
        ph, pf = phasic_index(r["n_na"]), improvement(r)
        if np.isfinite(ph) and np.isfinite(pf):
            b = per_combo.setdefault((r["combo"][keys[0]], r["combo"][keys[1]]), ([], []))
            b[0].append(ph)
            b[1].append(pf)
    combos = sorted(per_combo)
    ph = np.array([np.mean(per_combo[k][0]) for k in combos])
    pf = np.array([np.mean(per_combo[k][1]) for k in combos])
    rho, p = sstats.spearmanr(ph, pf)
    lo, hi = bootstrap_spearman(ph, pf)
    trials = Counter((r["combo"][keys[0]], r["combo"][keys[1]]) for r in records)
    per = Counter(trials.values()).most_common(1)[0][0]

    fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(7.16, 3.5), constrained_layout=True,
                                        gridspec_kw={"width_ratios": [1.0, 1.0, 1.05]})
    label = "Improvement vs FP-high (%)"
    for ax, M, cmap, fmt, title, cbar, letter in (
            (axA, perf, "PuBuGn", "{:+.1f}", "Performance Map", label, "A"),
            (axB, phasic, "YlGnBu", "{:.2f}", "Phasic Index Map", "Phasic Index (CV of NA)", "B")):
        im = ax.imshow(M, origin="lower", cmap=cmap, aspect="auto")
        ax.set_xticks(range(len(xs)), [tick(v) for v in xs])
        ax.set_yticks(range(len(ys_shown)), [tick(v) for v in ys_shown])
        ax.set_xlabel(PRETTY[keys[0]])
        ax.set_ylabel(PRETTY[keys[1]])
        ax.set_title(title, fontsize=9)
        _annotate(ax, M, fmt)
        cb = plt.colorbar(im, ax=ax, orientation="horizontal", location="bottom", fraction=0.05, pad=0.06,
                          shrink=0.92, aspect=22)
        cb.set_label(cbar, fontsize=8)
        cb.ax.tick_params(labelsize=7)
        cb.outline.set_linewidth(0.5)
        ax.text(-0.20, 1.04, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom")

    axC.scatter(ph, pf, s=28, color="#3a7a3a", edgecolor="black", linewidth=0.4, alpha=0.85, zorder=5)
    xq, yq, c = log_fit(ph, pf)
    axC.plot(xq, yq, "-", color="#666", linewidth=1.2, alpha=0.85, zorder=3,
             label=f"$y = a + b\\,\\log(x{'+' if c >= 0 else ''}{c:.2g})$")
    axC.axhline(0, color="black", linestyle=":", linewidth=0.5, alpha=0.5, zorder=1)
    axC.axvline(1.0, color="#444", linestyle="--", linewidth=0.8, alpha=0.8, zorder=2,
                label="CV $\\approx$ 1.0 separates\npositive from negative\nimprovement")
    axC.set_xlabel("Phasic Index (CV of NA)")
    axC.set_ylabel(label)
    axC.set_title(f"Phasic NA $\\leftrightarrow$ Performance\n$\\rho$={rho:.2f}, 95% CI [{lo:.2f}, {hi:.2f}], "
                  f"n={len(combos)}", fontsize=9)
    axC.grid(True, linestyle=":", linewidth=0.4, alpha=0.5, zorder=0)
    axC.legend(loc="lower right", fontsize=7, frameon=True, framealpha=0.92, edgecolor="#aaa", handlelength=2.0,
               handletextpad=0.5, borderpad=0.4, labelspacing=0.4).get_frame().set_linewidth(0.5)
    axC.text(-0.22, 1.04, "C", transform=axC.transAxes, fontsize=11, fontweight="bold", va="bottom")
    fig.suptitle("Phasic neuromodulator activity correlates with performance", fontsize=10, fontweight="bold",
                 y=1.05)
    fig.text(0.5, 1.01, f"n = {len(trials)} configurations $\\times$ {per} trials = {len(trials) * per} total trials",
             ha="center", va="top", fontsize=7.5, color="#444", style="italic")
    return fig, f"Spearman rho = {rho:.3f} (p = {p:.2e}), 95% CI [{lo:.3f}, {hi:.3f}], n = {len(combos)} configurations"


def k_ach_figure(records):
    buckets = {}
    for r in records:
        buckets.setdefault((r["combo"]["K_ACh_max"], r["combo"]["K_ACh_min"]), []).append(improvement(r))
    kmax_values = sorted({k[0] for k in buckets})
    kmin_values = np.array(sorted({k[1] for k in buckets}))
    per = Counter(len(v) for v in buckets.values()).most_common(1)[0][0]
    fig, ax = plt.subplots(figsize=(4.2, 3.4), constrained_layout=True)
    cmap = plt.get_cmap("viridis")
    best = []
    for i, kmax in enumerate(kmax_values):
        means = np.array([np.mean(buckets[(kmax, kmin)]) for kmin in kmin_values])
        color = cmap(i / max(len(kmax_values) - 1, 1) * 0.9 + 0.05)
        ax.plot(kmin_values, means, marker="o", markersize=4.5, linewidth=1.5, color=color,
                label=f"$K_{{ACh}}^{{max}}$ = {kmax:g}")
        j = int(np.argmax(means))
        ax.scatter(kmin_values[j], means[j], marker="*", s=110, color=color, edgecolor="black", linewidth=0.6,
                   zorder=6)
        best.append(f"K_ACh_max={kmax:g}: best K_ACh_min={kmin_values[j]:g} ({means[j]:+.1f}%)")
    ax.set_xscale("log")
    ax.set_xlabel("$K_{ACh}^{min}$")
    ax.set_ylabel("RMSE Reduction vs FP-high (%)")
    ax.axhline(0, color="black", linestyle=":", linewidth=0.5, alpha=0.5, zorder=1)
    ax.set_title("Inverted-U across $K_{ACh}^{max}$", fontsize=10, fontweight="bold", pad=14)
    ax.text(0.5, 1.02, f"n={per} trials per configuration", transform=ax.transAxes, ha="center", va="bottom",
            fontsize=7.5, color="#444", style="italic")
    ax.grid(True, linestyle=":", linewidth=0.4, alpha=0.5)
    ax.legend(loc="lower right", fontsize=7, frameon=True, framealpha=0.92, edgecolor="#aaa", ncol=2,
              handlelength=1.6, handletextpad=0.5, columnspacing=1.0, labelspacing=0.3,
              borderpad=0.4).get_frame().set_linewidth(0.5)
    return fig, "\n".join(best)


def windowed(rmse: np.ndarray, windows=config.NOISE_WINDOWS, transient: int = TRANSIENT) -> dict:
    """Means outside the noise windows, over the first `transient` samples in them, over the rest, and overall;
    and the RMSE jump at each onset / drop at each offset (mean of `transient` samples after minus before)."""
    n = len(rmse)
    outside = np.ones(n, dtype=bool)
    onset, sustained, penalties, gains = [], [], [], []
    for s, e in windows:
        lo, hi = max(0, s + 1), min(n, e)  # the noise is on for s < k < e
        outside[lo:hi] = False
        onset.extend(range(lo, min(lo + transient, hi)))
        sustained.extend(range(min(lo + transient, hi), hi))
        if s - transient >= 0 and s + transient <= n:
            penalties.append(rmse[s:s + transient].mean() - rmse[s - transient:s].mean())
        if e - transient >= 0 and e + transient <= n:
            gains.append(rmse[e - transient:e].mean() - rmse[e:e + transient].mean())
    return {"outside": rmse[outside].mean(), "onset": rmse[onset].mean(), "sustained": rmse[sustained].mean(),
            "overall": rmse.mean(), "onset_penalty": np.mean(penalties), "offset_gain": np.mean(gains)}


def t_effects_figure(records, alpha: float = 1.0):
    rows = [r for r in records if abs(r["combo"]["alpha"] - alpha) < 1e-9]
    Ts = np.array(sorted({r["combo"]["T"] for r in rows}), dtype=float)
    per_T = {T: [windowed(r["rmse"]) for r in rows if r["combo"]["T"] == T] for T in Ts}

    def series(key):
        vals = [np.array([w[key] for w in per_T[T]]) for T in Ts]
        sem = [v.std(ddof=1) / np.sqrt(v.size) if v.size > 1 else 0.0 for v in vals]
        return np.array([v.mean() for v in vals]), np.array(sem)

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.16, 3.7), constrained_layout=True,
                                   gridspec_kw={"width_ratios": [1.05, 1.0]})
    for lab, col, mk, key in (("Outside noise", "#7f7f7f", "v", "outside"),
                              (f"Onset transient (first {TRANSIENT / config.RATE_HZ:g} s in noise)", "#c0392b", "o",
                               "onset"),
                              ("Sustained noise", "#2ca25f", "s", "sustained"), ("Overall mean", "#000000", "o",
                                                                                  "overall")):
        mu, se = series(key)
        axA.errorbar(Ts, mu, yerr=se, marker=mk, markersize=4.5, linewidth=1.4, elinewidth=0.8, capsize=2.5,
                     color=col, label=lab)
    overall, _ = series("overall")
    i = int(np.argmin(overall))
    axA.axvline(Ts[i], color="#c0392b", linestyle=":", linewidth=0.8, alpha=0.7, zorder=1)
    axA.scatter([Ts[i]], [overall[i]], marker="*", s=110, color="#c0392b", edgecolor="black", linewidth=0.6,
                zorder=6, label=f"$T^* = {Ts[i]:g}$ ({overall[i]:.1f} mm)")
    axA.set_xscale("log")
    axA.set_xlabel("Buffer length $T$ (samples)")
    axA.set_ylabel("Mean RMSE [mm]")
    axA.set_title("Mean RMSE by noise period", fontsize=10)
    axA.grid(True, linestyle=":", linewidth=0.4, alpha=0.5)
    axA.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=7, frameon=False, ncol=2,
               handlelength=1.6, handletextpad=0.5, columnspacing=1.0, labelspacing=0.4, borderaxespad=0.0)
    axA.text(-0.18, 1.0, "A", transform=axA.transAxes, fontsize=11, fontweight="bold", va="bottom")

    x, w = np.arange(len(Ts)), 0.38
    for off, key, col, lab in ((-w / 2, "onset_penalty", "#c0392b", "Onset penalty (lower = better)"),
                               (w / 2, "offset_gain", "#2ca25f", "Offset gain (higher = better)")):
        mu, se = series(key)
        axB.bar(x + off, mu, w, yerr=se, color=col, alpha=0.85, edgecolor="black", linewidth=0.4,
                error_kw=dict(ecolor="black", elinewidth=0.7, capsize=2.5), label=lab)
    axB.axhline(0, color="black", linewidth=0.5, alpha=0.6)
    axB.set_xticks(x, [tick(T) for T in Ts])
    axB.set_xlabel("Buffer length $T$ (samples)")
    axB.set_ylabel("$\\Delta$ RMSE [mm]")
    axB.set_title("Adaptation at noise transitions", fontsize=10)
    axB.grid(True, axis="y", linestyle=":", linewidth=0.4, alpha=0.5)
    axB.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=7, frameon=False, ncol=2,
               handlelength=1.6, handletextpad=0.5, columnspacing=1.5, borderaxespad=0.0)
    axB.text(-0.18, 1.0, "B", transform=axB.transAxes, fontsize=11, fontweight="bold", va="bottom")
    per = len(per_T[Ts[0]])
    fig.suptitle("Effect of buffer length $T$ on adaptation", fontsize=10, fontweight="bold", y=1.06)
    fig.text(0.5, 1.02, f"at $\\alpha = {alpha:g}$, n = {len(Ts)} configurations $\\times$ {per} trials = "
                        f"{len(Ts) * per} total trials", ha="center", va="top", fontsize=7.5, color="#444",
             style="italic")
    return fig, f"overall RMSE by T: {dict(zip(Ts.astype(int).tolist(), np.round(overall, 2).tolist()))}"


FIGURES = {
    "phasicness_beta_K_NA_min": (phasicness_figure, "sweep_fixed_phasicness_beta_K_NA_min_paper_figure_pct_vs_FP_high"),
    "K_ACh": (k_ach_figure, "sweep_fixed_K_ACh_inverted_U_pct_vs_FP_high"),
    "T_alpha": (t_effects_figure, "sweep_fixed_T_alpha_alpha1_T_effects"),
}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sweeps", nargs="+", choices=sorted(FIGURES), default=list(FIGURES))
    parser.add_argument("--results", type=Path, default=sweeps.RESULTS)
    parser.add_argument("--offline", type=Path, default=OFFLINE, help="where the FP-high reference runs are")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    style.setup()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.sweeps:
        make, filename = FIGURES[name]
        with plt.rc_context(PUBLICATION_RC):
            fig, summary = make(load(name, args.results, args.offline))
            fig.savefig(args.out / f"{filename}.pdf", bbox_inches="tight")
        plt.close(fig)
        print(f"  figures/{filename}.pdf\n    " + summary.replace("\n", "\n    "))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
