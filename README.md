# neuromod-pc-paper

Code and data for *Neuro-modulated Predictive Coding Neural Networks for Online Robot Learning Under Uncertainty*
(B. S. Bal, L. Cohen, A. Pitti, M. S. Nazeer, C. Laschi, L. Cañamero).

A predictive-coding recurrent network (G1, PC-RNN-I) learns the forward dynamics of a pneumatic soft arm online,
one sample at a time. A neuromodulatory subsystem (G2) observes G1's prediction errors and sets its observation
precision through two signals modelled on acetylcholine (expected uncertainty: the level of the precision) and
noradrenaline (unexpected uncertainty: the speed at which the precision changes). This repository regenerates every
figure and table of the paper that comes from the experiments.

## Install

Requires [pixi](https://pixi.sh). Linux, CPU only.

    pixi install
    pixi run test        # builds LWPR once, then the unit tests and the equivalence tests (below)

## Regenerate the results

    pixi run smoke         # one cell, two methods, ~10 s
    pixi run reproduce     # everything below, in order

or step by step (each step resumes where it stopped; `--jobs N` sets the number of processes, default half the
logical CPUs):

| Step | Command | Runs | Cost |
|---|---|---|---|
| benchmark: 15 methods x 6 conditions x 4 noise levels x 5 seeds | `pixi run offline` | 1800 | ~13 CPU-h |
| parameter sweeps of G2 | `pixi run sweeps` | 1530 | ~3 CPU-h |
| every figure and table | `pixi run figures` | | minutes |

Figures and tables are written to `results/paper/{figures,tables}` under the file names the manuscript includes;
`results/paper/logs/` holds the numbers behind each table. A subset of the benchmark, e.g.

    pixi run python -m neuromod_pc.experiments.offline --methods pc --conditions F3 --noise 0.5

(`--methods` takes method keys or the groups `pc`, `baselines`, `all`; keys in `src/neuromod_pc/learners/__init__.py`).

| Output | Paper | Produced by |
|---|---|---|
| `precision_dynamics.pdf` | Fig. 2 | `analysis/paper.py` |
| `overall_summary_multi_final.pdf`, `noise_summary_multi_final.pdf` | Figs. 6, 7 | `analysis/paper.py` |
| `fig_temporal_compact_force_multi_final.pdf`, `..._fault_...` | Figs. 8, 9 | `analysis/paper.py` |
| `sweep_fixed_*.pdf` (three files) | Figs. 10-12 | `analysis/sweeps.py` |
| `init_cond_all_methods.tex` | Table 1 | `analysis/tables.py` |
| `pairwise_stats_multi_final.tex`, `regime_split_stats_multi_final.tex`, `exec_times_table_multi_final.tex` | Tables 4-6 | `analysis/tables.py` |

Per-step execution times (`exec_times`) are measured inside the runs, so they depend on the machine and on how many
processes share it.

## What is where

| Path | Content |
|---|---|
| `src/neuromod_pc/pc_rnn.py` | G1, the PC-RNN-I |
| `src/neuromod_pc/neuromodulator.py` | G2, the neuromodulator (parameters of Table 2) |
| `src/neuromod_pc/learners/` | every compared method behind one `predict` / `update` interface |
| `src/neuromod_pc/learners/_vendor/` | the baselines' original implementations (online RNNs, LoG-GP, LGP), with provenance |
| `third_party/lwpr/` | the LWPR C library (LGPL), built into the environment by `pixi run build-lwpr` |
| `src/neuromod_pc/experiments/` | the benchmark (`config.py` is its grid) and the parameter sweeps |
| `src/neuromod_pc/analysis/` | figures, tables and statistics |
| `data/pneumatic/` | the six recordings of the experimental conditions, with `SHA256SUMS` |
| `tests/` | unit tests and the equivalence tests; `tests/legacy/reference.npz` holds the reference trajectories |
| `docs/implementation_notes.md` | implementation details beyond the paper's equations |

## Data

`data/pneumatic/*.txt`: 40 Hz motor babbling of the three-module pneumatic soft arm, one line per sample with the
sample index, the 10 commanded pressures and four motion-capture frames (base and the tip of each module, metres).

| Condition | Perturbation | Recording |
|---|---|---|
| F1 | two small pushes | `bal_babbling_openloop_40_Hz_push.txt` |
| F2 | sustained hold | `bal_babbling_openloop_40_Hz_hold_3.txt` |
| F3 | forced trajectory | `bal_babbling_openloop_40_Hz_hold_4.txt` |
| FA1 | one tube removed | `bal_babbling_openloop_40_Hz_cable1off.txt` |
| FA2 | a different tube removed | `bal_babbling_openloop_40_Hz_cable1off_2.txt` |
| FA3 | two tubes removed | `bal_babbling_openloop_40_Hz_cables12off.txt` |

Each condition is combined with four levels of intermittent observation noise (0, 0.1, 0.3, 0.5), giving the 24
experimental conditions. The mapping is in `src/neuromod_pc/data.py` (`CONDITIONS`), the noise model in
`src/neuromod_pc/noise.py`.

## Licence

MIT (`LICENSE`), for the code and data of this repository. Third-party code keeps its own licence:
LWPR (`third_party/lwpr/`) is LGPL (`third_party/lwpr/COPYING`); the vendored baselines in
`src/neuromod_pc/learners/_vendor/` are listed with their origin and licence in that folder's `README.md`.

## Faithfulness

`tests/test_legacy_equivalence.py` runs a slice of a recording through this code and compares it with trajectories
recorded from the implementation that produced the paper's results: the PC methods are bit-identical and every
baseline agrees to float precision.
