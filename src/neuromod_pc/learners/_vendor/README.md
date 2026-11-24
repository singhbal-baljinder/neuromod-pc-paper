# Third-party baseline implementations

Copied unchanged (apart from import lines) from the repository that produced the paper's results
(`predictive_architecture_softarm`, commit a2081df, `predictive_dyn_models/predictive_dyn_models/`), so
the baselines regenerate exactly what was run. `tests/test_legacy_equivalence.py` checks it.

| Path | Method(s) | Origin |
|---|---|---|
| `online_rnn/` | RTRL, KF-RTRL, Rev-KF-RTRL, RFLO, DNI, E-BPTT, F-BPTT, KeRNL, UORO | O. Marschall, *A unified framework of online learning algorithms for training recurrent neural networks*, JMLR 21 (2020); code adapted from https://github.com/omarschall/vanilla-rtrl (release branch). `utils.py` keeps only the three helpers the algorithms use. |
| `loggp.py` | LoG-GP | A. Lederer, A. J. Ordóñez Conejo et al., *Gaussian process-based real-time learning for safety critical applications*, ICML 2021 (paper ref. `Lederer2021`). BSD licence (header). |
| `lgp.py` | LGP | D. Nguyen-Tuong, M. Seeger, J. Peters, *Model learning with local Gaussian process regression*, Advanced Robotics 2009 (paper ref. `Nguyen2009`). |
| `../../../../third_party/lwpr/` | LWPR | S. Klanke, S. Vijayakumar, S. Schaal, *A library for locally weighted projection regression*, JMLR 9 (2008); LGPL (`COPYING`). Python module renamed to `pylwpr`. Built by `pixi run build-lwpr`. |

Edits: package-relative imports; LoG-GP's per-step print "no room for more divisions" is a warning (shown once); `from pdb import set_trace` removed (unused); docstrings holding LaTeX made raw
strings (silences SyntaxWarning).
