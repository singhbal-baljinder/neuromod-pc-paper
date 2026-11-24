"""The paper's figures from the offline benchmark, plus the illustration of the precision dynamics (Fig. 2)."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.ndimage import uniform_filter1d

from neuromod_pc.analysis import stats, style
from neuromod_pc.analysis.results import Results
from neuromod_pc.data import RATE_HZ
from neuromod_pc.experiments import config
from neuromod_pc.neuromodulator import NMParams


def exponential_smoothing(x: np.ndarray, a: float) -> np.ndarray:
    out = np.empty_like(np.asarray(x, dtype=float))
    out[0] = x[0]
    for k in range(1, len(x)):
        out[k] = a * x[k] + (1 - a) * out[k - 1]
    return out


def best_in_family(res: Results, family: str) -> str | None:
    """The member of `family` with the lowest RMSE averaged over cells (each cell a seed mean)."""
    means = res.cell_means()
    members = [m for m in style.FAMILIES[family] if m in means]
    return min(members, key=lambda m: means[m].mean()) if members else None


def _subtitle(fig, text: str, y: float) -> None:
    fig.text(0.5, y, text, ha="center", va="bottom", fontsize=7.5, color="#444", style="italic")


# --- Fig. "overall_summary" -----------------------------------------------------------------------------------------

def overall_summary(res: Results, methods: list[str], pc_methods: list[str]):
    """(A) mean RMSE per method over every run, +- std; (B) distribution of the per-step RMSE (ECDF), the baselines
    as a band per family."""
    fig, (ax_bar, ax_ecdf) = plt.subplots(1, 2, figsize=(7.16, 4.0), constrained_layout=True)

    per_run = res.runs.groupby("method").rmse_mm
    bars = sorted(({"id": m, "mean": per_run.get_group(m).mean(), "std": per_run.get_group(m).std(ddof=0)}
                   for m in methods), key=lambda s: s["mean"], reverse=True)
    handles = ax_bar.bar([style.label(s["id"]) for s in bars], [s["mean"] for s in bars],
                         yerr=[s["std"] for s in bars], color=[style.COLORS[s["id"]] for s in bars], capsize=2.5,
                         edgecolor="black", linewidth=0.5)
    ap = [s["mean"] for s in bars if s["id"].startswith("nm")]
    if ap:
        ax_bar.axhline(min(ap), color=style.COLORS["nm"], linestyle="--", linewidth=0.8, zorder=0,
                       label=f"PC-RNN-I-AP best ({min(ap):.1f} mm)")
        ax_bar.legend(loc="upper right", fontsize=6)
    pad = 0.02 * max(ax_bar.get_ylim()[1], 1)
    for bar, s in zip(handles, bars):
        ax_bar.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + s["std"] + pad, f"{s['mean']:.1f}",
                    ha="center", va="bottom", fontsize=6, color="#222222")
    ax_bar.set_ylabel("Avg. RMSE [mm]")
    ax_bar.set_title("Mean RMSE", fontweight="bold", fontsize=9)
    ax_bar.set_title("A", loc="left", fontweight="bold", fontsize=11)
    plt.setp(ax_bar.get_xticklabels(), rotation=45, ha="right", fontsize=7)
    ax_bar.grid(True, axis="y", alpha=0.2)

    grid = np.linspace(0, 50, 2000)

    def ecdf(method):
        x = np.sort(np.concatenate([v for k, v in res.rmse_steps.items() if k[0] == method]))
        return np.interp(grid, x, np.arange(1, x.size + 1) / x.size, left=0.0, right=1.0)

    for family, members in style.FAMILIES.items():
        present = [m for m in members if m in methods]
        curves = np.array([ecdf(m) for m in present])
        if not len(curves):
            continue
        color = style.COLORS[family]
        if len(present) == 1:  # only the family's best was run: its own curve, no band
            ax_ecdf.plot(grid, curves[0], color=color, linewidth=1.1, linestyle="--",
                         label=f"{style.label(present[0])} (best {'non-param.' if family == 'Non-Parametric' else 'RNN'})")
            continue
        ax_ecdf.fill_between(grid, curves.min(0), curves.max(0), color=color, alpha=0.2, lw=0)
        ax_ecdf.plot(grid, curves.mean(0), color=color, linewidth=1.1, linestyle="--",
                     label=f"{family} (range, n={len(curves)})")
    for m in pc_methods:
        ax_ecdf.plot(grid, ecdf(m), label=style.label(m), color=style.COLORS[m], linewidth=1.4, zorder=10)
    ax_ecdf.set(xlim=(0, 40), ylim=(0, 1.02), xlabel="RMSE [mm]", ylabel="Fraction of trajectory")
    ax_ecdf.set_title("RMSE distribution", fontweight="bold", fontsize=9)
    ax_ecdf.set_title("B", loc="left", fontweight="bold", fontsize=11)
    ax_ecdf.grid(True, alpha=0.2, linestyle="--")
    ax_ecdf.legend(loc="lower right", fontsize=6, frameon=False)

    fig.suptitle("Overall accuracy across all conditions", fontsize=10, fontweight="bold", y=1.06)
    _subtitle(fig, res.sample_size(), 1.0)
    return fig


# --- Fig. "noise_summary" -------------------------------------------------------------------------------------------

def noise_summary(res: Results, pc_methods: list[str]):
    """(A) RMSE outside / inside the noise windows and over the whole run, on the noisy cells, with 95% bootstrap
    CIs; (B) RMSE inside the noise windows against the noise level. PC methods plus the best of each family."""
    fig, (ax_io, ax_sens) = plt.subplots(1, 2, figsize=(7.16, 3.6), constrained_layout=True)
    best_np, best_rnn = best_in_family(res, "Non-Parametric"), best_in_family(res, "RNNs")
    shown = list(pc_methods) + [m for m in (best_np, best_rnn) if m]

    def name(m):
        tag = " (best non-param.)" if m == best_np else " (best RNN)" if m == best_rnn else ""
        return style.label(m) + tag

    def color(m):
        return style.COLORS["Non-Parametric"] if m == best_np else style.COLORS["RNNs"] if m == best_rnn \
            else style.COLORS[m]

    rng = np.random.default_rng(0)
    noisy = res.runs[res.runs.noise > 0]
    bars = []
    for m in shown:
        r = noisy[noisy.method == m]
        ci = {k: stats.bootstrap_ci(r[col], rng) for k, col in
              (("in", "noisy_mm"), ("out", "clean_mm"), ("total", "rmse_mm"))}
        bars.append({"m": m, **ci})
    bars.sort(key=lambda b: b["total"][0])
    x, w = np.arange(len(bars)), 0.26

    def draw(offset, key, lab, col):
        means = np.array([b[key][0] for b in bars])
        err = np.array([[b[key][0] - b[key][1], b[key][2] - b[key][0]] for b in bars]).T
        ax_io.bar(x + offset, means, w, yerr=err, label=lab, color=col, edgecolor="black", linewidth=0.5,
                  capsize=1.5)

    draw(-w, "out", "Clean Signal", "lightgrey")
    draw(0.0, "in", "Injected Noise", "salmon")
    draw(w, "total", "Trajectory Total", "#444444")
    ax_io.set_xticks(x)
    ax_io.set_xticklabels([name(b["m"]) for b in bars], rotation=40, ha="right", fontsize=7)
    ax_io.set_ylabel("Avg. RMSE [mm] (95% CI)")
    ax_io.set_title("Clean vs Noisy Periods", fontweight="bold", fontsize=9)
    ax_io.set_title("A", loc="left", fontweight="bold", fontsize=11)
    ax_io.legend(ncol=1, loc="upper left", fontsize=6)
    ax_io.grid(True, axis="y", alpha=0.2)

    sigmas = sorted(res.runs.noise.unique())
    for m in shown:
        r = res.runs[res.runs.method == m]
        means = [stats.bootstrap_ci(r.loc[r.noise == s, "noisy_mm"], rng)[0] for s in sigmas]
        ax_sens.plot(sigmas, means, marker="o", color=color(m), linewidth=1.4, markersize=4.5, label=name(m))
    ax_sens.set_xticks(sigmas)
    ax_sens.set_xticklabels([f"{s}" for s in sigmas])
    ax_sens.set_xlabel(r"Noise level $\sigma$")
    ax_sens.set_ylabel("RMSE during noise periods [mm]")
    ax_sens.set_title("Noise Sensitivity", fontweight="bold", fontsize=9)
    ax_sens.set_title("B", loc="left", fontweight="bold", fontsize=11)
    ax_sens.grid(True, alpha=0.2)
    ax_sens.legend(loc="upper left", fontsize=6, ncol=1, frameon=False)

    fig.suptitle("Performance under injected sensor noise", fontsize=10, fontweight="bold", y=1.06)
    _subtitle(fig, res.sample_size(noisy_only=True), 0.99)
    return fig, {"best non-parametric": best_np, "best RNN": best_rnn}


# --- Figs. "temporal_compact_fault" / "temporal_compact_force" ------------------------------------------------------

def temporal(res: Results, condition: str, noise: float, seed: int, title: str, ap: str = "nm",
             fp_high: str = style.FP_HIGH, fp_low: str = style.FP_LOW, smooth_window: int = 20):
    """One run of one cell over time: (A) smoothed RMSE of the PC methods and the best baseline of each family,
    (B) the precision of the AP network (last output) against the two fixed precisions, (C) n_ACh and n_NA."""
    fig, (ax_rmse, ax_prec, ax_mod) = plt.subplots(3, 1, figsize=(3.5, 5.4), sharex=True, constrained_layout=True)
    fault, force = condition.startswith("FA"), not condition.startswith("FA")
    best_np, best_rnn = best_in_family(res, "Non-Parametric"), best_in_family(res, "RNNs")

    def events(ax, first=False):
        if noise > 0:
            for i, (s, e) in enumerate(config.NOISE_WINDOWS):
                ax.axvspan(s / RATE_HZ, e / RATE_HZ, color="red", alpha=style.NOISE_SHADE, lw=0,
                           label="Noise injection" if first and i == 0 else None)
        if fault:
            ax.axvline(style.FAULT_TIME_S, color="black", linestyle="-.", linewidth=0.9, zorder=1,
                       label="Sensor fault" if first else None)
        elif force:
            ax.axvspan(*style.FORCE_SPAN_S, color="black", alpha=style.FORCE_SHADE, lw=0,
                       label="External force" if first else None)

    traces = [(best_np, style.COLORS["Non-Parametric"], 0.9, 0.85, 3, "--"),
              (best_rnn, style.COLORS["RNNs"], 0.9, 0.85, 3, "--"),
              (fp_low, style.FP_LOW_TRACE, 1.0, 0.85, 5, "-"),
              (fp_high, style.COLORS[fp_high], 1.4, 1.0, 9, "-"),
              (ap, style.COLORS[ap], 1.4, 1.0, 10, "-")]
    shown = []
    for m, col, lw, alpha, z, ls in traces:
        if m is None:
            continue
        rmse = exponential_smoothing(res.rmse_steps[(m, condition, float(noise), seed)], style.TEMPORAL_SMOOTHING)
        t = np.arange(rmse.size) / RATE_HZ
        ax_rmse.plot(t, rmse, color=col, linewidth=lw, alpha=alpha, linestyle=ls, label=style.label(m), zorder=z)
        shown.append(rmse)
    events(ax_rmse, first=True)
    ax_rmse.set_ylabel("RMSE [mm]")
    ax_rmse.grid(True, alpha=0.2, linestyle="--")

    pi = res.series(ap, condition, noise, seed, "precision_y")[:, -1]
    ax_prec.plot(np.arange(pi.size) / RATE_HZ, pi, color=style.COLORS[ap], linewidth=1.2, zorder=10)
    for m, col in ((fp_high, style.COLORS[fp_high]), (fp_low, style.FP_LOW_TRACE)):
        ax_prec.axhline(float(np.median(res.series(m, condition, noise, seed, "precision_y")[:, -1])), color=col,
                        linewidth=1.0, linestyle="--", alpha=0.85, zorder=3)
    events(ax_prec)
    ax_prec.set_ylabel(r"Precision $\pi_y$")
    ax_prec.grid(True, alpha=0.2, linestyle="--")

    p = NMParams()
    for key, col, lab in (("n_ach", style.ACH_COLOR, r"$n_{ACh}$"), ("n_na", style.NA_COLOR, r"$n_{NA}$")):
        x = res.series(ap, condition, noise, seed, key)
        t = np.arange(x.size) / RATE_HZ
        ax_mod.plot(t, x, color=col, alpha=0.15, linewidth=0.4, zorder=1)
        ax_mod.plot(t, uniform_filter1d(x, size=smooth_window, mode="nearest"), color=col, linewidth=1.0,
                    label=lab, zorder=5)
    for level in (p.K_NA_min, p.K_NA_min + p.K_NA_max):
        ax_mod.axhline(level, color="#444444", linestyle=":", linewidth=0.6, zorder=0)
    events(ax_mod)
    ax_mod.set_yscale("log")
    ax_mod.set_ylim(bottom=1e-2)  # n_ACh is ~0 while G2's window is still zero-padded
    ax_mod.set_ylabel("Modulators (log)")
    ax_mod.set_xlabel("Time [s]")
    ax_mod.grid(True, alpha=0.2, which="both")

    window = (5.0, shown[-1].size / RATE_HZ)
    ax_rmse.set_xlim(window)
    visible = np.concatenate([s[int(window[0] * RATE_HZ):] for s in shown])
    lo, hi = float(np.nanmin(visible)), float(np.nanmax(visible))
    margin = 0.03 * (hi - lo) if hi > lo else 0.5
    ax_rmse.set_ylim(max(0.0, lo - margin), hi + margin)

    ax_rmse.set_title(title, fontweight="bold", fontsize=9)  # the run shown is seed `seed` (printed by paper.py)
    for ax, letter in ((ax_rmse, "A"), (ax_prec, "B"), (ax_mod, "C")):
        ax.set_title(letter, loc="left", fontweight="bold", fontsize=11)
    event_names = ("Noise injection", "Sensor fault", "External force")
    seen, methods_h, events_h = set(), [], []
    for h, lab in zip(*[a + b for a, b in zip(ax_rmse.get_legend_handles_labels(),
                                               ax_mod.get_legend_handles_labels())]):
        if lab in seen:
            continue
        seen.add(lab)
        (events_h if lab in event_names else methods_h).append((h, lab))
    handles = methods_h + events_h
    fig.legend([h for h, _ in handles], [lab for _, lab in handles], loc="outside lower center",
               ncol=min(3, len(handles)), fontsize=6, frameon=False)
    return fig


# --- Fig. "precision_dynamics" (method section) ---------------------------------------------------------------------

def precision_dynamics():
    """pi' = eta_0 n_NA (1/pi - n_ACh eps^2) from pi(0) = 1: NA sets the speed, ACh the level 1/(n_ACh eps^2)."""
    rc = {"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
          "font.size": 8, "axes.labelsize": 9, "axes.titlesize": 10, "legend.fontsize": 7, "xtick.labelsize": 8,
          "ytick.labelsize": 8, "lines.linewidth": 1.5, "axes.grid": True, "grid.alpha": 0.3,
          "grid.linestyle": "--"}
    na_color, ach_color = "#F00930", "#004488"
    scenarios = [(1, 1, r"Baseline ($n_{NA}=1,n_{ACh}=1$)", "black", "-"),
                 (10, 1, r"High NA ($n_{NA}=10,n_{ACh}=1)$", na_color, "--"),
                 (1, 2, r"High ACh ($n_{NA}=1,n_{ACh}=2)$", ach_color, "-.")]
    eta_0, eps = 0.1, 0.5
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(3.5, 2.8))
        t_eval = np.linspace(0, 100, 1000)
        for na, ach, lab, col, ls in scenarios:
            sol = solve_ivp(lambda t, x: eta_0 * na * (1 / max(x[0], 1e-6) - ach * eps ** 2), (0, 100), [1.0],
                            t_eval=t_eval)
            ax.plot(sol.t, sol.y[0], label=lab, color=col, ls=ls)
            ax.axhline(1 / (ach * eps ** 2), color=col, linestyle=":", linewidth=1.2)
        ax.annotate("", xy=(95, 4.08), xytext=(95, 1.9), arrowprops=dict(arrowstyle="<-", color="tab:red", lw=1.2))
        ax.text(98, 4.2, "Lower steady-state\n" + r"(High $n_{ACh}$)", color=ach_color, fontsize=8,
                fontweight="bold", ha="right")
        ax.annotate("", xy=(4, 2.5), xytext=(12, 1.55),
                    arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=.2", color=na_color, lw=1.0))
        ax.text(1, 4.2, "Faster Adaptation\n(High $n_{NA}$)", color=na_color, fontsize=8, fontweight="bold",
                ha="left")
        ax.set_title("Neuromodulatory Effects on Precision", pad=8)
        ax.set(xlabel="Time $t$", ylabel="Precision $x(t)$", ylim=(0, 5.0), xlim=(0, 100))
        ax.legend(loc="lower right", frameon=True, framealpha=0.9, edgecolor="0.8")
        fig.tight_layout()
    return fig
