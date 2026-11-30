"""Figure style, method panels, labels and colours of the paper's figures and tables."""

from __future__ import annotations

import matplotlib as mpl

from neuromod_pc.learners import METHODS, RNN_ALGORITHMS

# --- method panels ------------------------------------------------------------------------------------------------
NONPARAMETRIC = ["lwpr", "lgp", "log_gp"]
RNNS = [f"rnn_{a}" for a in RNN_ALGORITHMS]
FAMILIES = {"Non-Parametric": NONPARAMETRIC, "RNNs": RNNS}

# The PC methods of the paper: fixed precision (low, high) and the proposed neuromodulated precision.
PC_METHODS = ["fp_low", "fp_high", "nm"]
REFERENCE = "nm"  # every pairwise test compares against the proposed method
FP_LOW, FP_HIGH = "fp_low", "fp_high"


def all_methods() -> list[str]:
    """Every method of the paper, in the order of its tables (the twelve baselines, then the PC methods)."""
    return NONPARAMETRIC + RNNS + PC_METHODS


def label(method: str) -> str:
    return METHODS[method].label


COLORS = {
    "lwpr": "#d62728", "lgp": "#ff7f0e", "log_gp": "#e377c2",
    "rnn_rtrl": "#7f7f7f", "rnn_kf_rtrl": "#555555", "rnn_reverse_kf_rtrl": "#333333", "rnn_rflo": "#bcbd22",
    "rnn_dni": "#17becf", "rnn_efficient_bptt": "#aec7e8", "rnn_future_bptt": "#ffbb78", "rnn_kernl": "#dbdb8d",
    "rnn_uoro": "#c7c7c7",
    "fp_low": "#1f77b4", "fp_high": "#0d3b66",
    "nm": "#1a5e1a",
    "Non-Parametric": "#aa5f14", "RNNs": "#99c00c",
}
FP_LOW_TRACE = "#E89A9A"  # FP-low in the temporal figures
ACH_COLOR, NA_COLOR = "#4D72B0", "#D17935"
NOISE_SHADE, FORCE_SHADE = 0.15, 0.15

# Events marked in the temporal figures (seconds), as drawn in the paper.
FAULT_TIME_S = 86.0
FORCE_SPAN_S = (90.0, 117.5)

# Exponential smoothing of the per-step RMSE in the temporal figures: s_k = a o_k + (1 - a) s_{k-1}.
TEMPORAL_SMOOTHING = 0.01


# Every figure is drawn at the width it is printed (cas-dc: text width 494.5 pt, column width 238.3 pt), so the font
# sizes below are the printed sizes. DejaVu Sans with STIX math, as in the manuscript's TikZ figures.
TEXT_W, COL_W = 494.5 / 72.27, 238.3 / 72.27  # inches
LETTER, TITLE, LABEL, TICK, LEGEND, NOTE = 10, 9, 8, 7, 7, 6  # pt: panel letter, panel title, axis label, ...


def setup() -> None:
    mpl.use("Agg")
    mpl.rcParams.update({
        "text.usetex": False, "font.family": "DejaVu Sans", "mathtext.fontset": "stix", "mathtext.default": "normal",
        "font.size": LABEL, "axes.labelsize": LABEL, "axes.titlesize": TITLE, "legend.fontsize": LEGEND,
        "xtick.labelsize": TICK, "ytick.labelsize": TICK, "lines.linewidth": 1.2,
        "figure.dpi": 300, "savefig.format": "pdf", "legend.frameon": False, "savefig.transparent": False,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
