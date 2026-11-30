# Implementation notes

Details of the implementation that the paper's equations and text do not spell out, or write in a different form.
The code is the implementation that produced the paper's results (`tests/test_legacy_equivalence.py`).

## Error signals of the neuromodulator (G2)

- **Error magnitude.** G2 is driven by the scalar e_k = ||y_obs,k - ŷ_k||_2, the Euclidean norm of G1's prediction
  error on the observation G1 receives (the noisy one when noise is injected), as in Eq. `detection_vars`. The
  evaluation RMSE is a different quantity: the root mean square over the outputs, against the clean observation.
- **Volatility.** σ_e is the rolling standard deviation of e over the last T samples, as in Eq. `detection_vars`.
  `neuromodulator.py`, `_pin_states`.
- **Meta-volatility.** σ̇_e = (σ_k - σ_{k-1}) / dt, as in Eq. `detection_vars`. `neuromodulator.py`, `_pin_states`.
- *Result folders.* `results_std/` holds the results of the code as described here. `results/` was produced by the
  earlier version (σ̇_e differenced over two steps, input through the nonlinearity); `results_variance/` by a
  variant with σ_e the rolling variance, which leaves the gate parameters of Table 2 at the wrong scale.
- **Start-up.** G2 starts at k = T + 1 with its window of the last T errors initialised to zeros, so during its
  first T steps σ_e is computed over a partly zero-padded window. Before that, G1 runs at its initial precision.
  `learners/pc.py`, `neuromodulator.py`.
- **Precision bounds.** The log-precision is clipped to [ln 0.1, ln 100] after every step.

## The PC-RNN (G1)

- The input enters linearly, x̂ = W_r f(x) + W_in u + b, as in Eq. `gen_model_discrete`; f is the sigmoid.
  `pc_rnn.py`, `_predict`.
- Inference and learning use the same step size η = 10^-3; Π_x = 1.

## Data and noise

- Inputs (10 pressures) and observations (9 tip coordinates relative to the base) are min-max normalised per
  channel over each recording and rounded to 5 decimals. RMSE values are computed in metres against the clean
  observation and reported in millimetres. `data.py`.
- The first 10 000 samples (250 s) of each recording are used. `experiments/config.py`.
- Noise: y_n = y + w, w ~ N(0, σ²), σ ∈ {0.1, 0.3, 0.5} in normalised units (a fraction of each channel's range),
  added in the windows of samples (1000, 2500), (4000, 4400) and (5500, 6500) (25-62.5 s, 100-110 s,
  137.5-162.5 s, open intervals). One standard-normal vector is drawn per step in or out of the windows, so every
  method sees the same noise on a cell. `noise.py`, `experiments/config.py`.
- Seeds 1000-1004. For each run, numpy, torch and Python's generator are seeded before the learner is built and
  again before the run; all recurrent learners draw the same initial weights. `experiments/offline.py`,
  `learners/__init__.py`.

## Figures and statistics

- The temporal figures (Figs. 8, 9) show seed 1000 and smooth the per-step RMSE with s_k = a o_k + (1 - a) s_{k-1},
  a = 0.01, as stated in the paper's Results section. No other figure smooths. `analysis/style.py`, `TEMPORAL_SMOOTHING`.
- The best non-parametric and the best RNN baseline shown in Figs. 7-9 are those with the lowest RMSE averaged over
  all cells.
- Pairwise and regime-split tests (Tables 4, 5) pair by cell (24 cells; 18 noisy cells for the regime split), each
  the mean over the 5 seeds; Wilcoxon signed-rank tests with Holm correction, rank-biserial effect size. The pairing
  per (cell, seed) is reported in `results/paper/logs/`. Clean and noisy periods are the noise windows, also on
  the noise-free cells.

## Parameter sweeps (Figs. 10-12)

- Each configuration varies two G2 parameters, all others at the values of Table 2, and runs on F1 and FA1, noise
  levels 0, 0.3 and 0.5, seeds 1000-1002 (18 runs per configuration).
- Improvement over FP-high = 100 (RMSE_FP-high - RMSE) / RMSE_FP-high, per run against the FP-high run of the same
  cell and seed, then averaged over the runs of a configuration.
- Phasic index of n_NA (Fig. 10): coefficient of variation of n_NA after its first 5 % (warm-up), averaged over
  the 18 runs of a configuration; Spearman's ρ over the configuration means, with a bootstrap confidence interval.
- Fig. 12: RMSE change over the 3 s (120 samples) before and after each noise onset and offset.

## Baselines

All baselines share the PC-RNN's hidden size and memory budget. As run:

- Online RNNs (RTRL, KF-RTRL, Rev-KF-RTRL, RFLO, DNI, E-BPTT, F-BPTT, KERNL, UORO): hidden size 100, sigmoid
  hidden units, linear output, squared error, SGD with learning rate 10^-3, one update per sample, truncation 100
  (E-BPTT, F-BPTT), RFLO α = 1.
- LWPR: init_D = 40 I, init_alpha = 250, meta-learning on.
- LoG-GP: at most 100 local models of 100 points, ARD.
- LGP: Gaussian kernel (σ_s = 1, width 10), w_gen = 0.1, at most 100 models of 100 points, 5 models per
  prediction, σ_n = 0.01.

Sources and licences of the baseline implementations: `src/neuromod_pc/learners/_vendor/README.md`.
