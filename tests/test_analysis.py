"""The analysis runs end to end and its statistics behave as stated, on a small synthetic result set."""

import numpy as np
import pytest

from neuromod_pc.analysis import paper, stats, style
from neuromod_pc.experiments import config
from neuromod_pc.experiments.offline import path_for

STEPS, WINDOWS = 800, ((200, 400), (500, 600))


def test_holm_matches_definition():
    p = np.array([0.01, 0.04, 0.03, 0.005])
    # sorted: 0.005*4, 0.01*3, 0.03*2, 0.04*1 -> running max 0.02, 0.03, 0.06, 0.06
    np.testing.assert_allclose(stats.holm(p), [0.03, 0.06, 0.06, 0.02])


def test_wilcoxon_identical_methods_is_not_significant():
    assert stats.wilcoxon_p(np.zeros(20)) == 1.0
    assert stats.holm([stats.wilcoxon_p(np.zeros(20)), 1e-6])[0] == 1.0


def test_rank_biserial_extremes():
    assert stats.rank_biserial([1, 2, 3]) == 1.0
    assert stats.rank_biserial([-1, -2, -3]) == -1.0
    assert stats.rank_biserial([0, 0]) == 0.0


@pytest.fixture
def fake_results(tmp_path, monkeypatch):
    """Every (method, cell) of the paper for one seed; the proposed method is best, FP-high is bad only in
    the noise windows, FP-low only outside them."""
    monkeypatch.setattr(config, "NOISE_WINDOWS", WINDOWS)
    rng = np.random.default_rng(0)
    mask = config.window_mask(STEPS, WINDOWS)
    for method in style.all_methods():
        for c in config.CONDITION_NAMES:
            for noise in config.NOISE_LEVELS:
                base = {"nm": 2.0, "fp_high": 2.2, "fp_low": 6.0}.get(method, 10.0)
                rmse = base + rng.random(STEPS)
                if method == "fp_high":
                    rmse[mask] += 20 * noise
                if method == "fp_low":
                    rmse[mask] -= 3.0
                pi = np.full((STEPS, 9), {"fp_low": 0.1}.get(method, 100.0))
                path = path_for(method, c, noise, 1000, tmp_path)
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez(path, rmse_m=rmse / 1000, t_predict=np.full(STEPS, 1e-4), t_update=np.full(STEPS, 2e-4),
                         precision_y=pi, n_ach=rng.random(STEPS) * 10, n_na=1 + rng.random(STEPS) * 100)
    return tmp_path


def test_paper_outputs(fake_results, tmp_path):
    out = tmp_path / "paper"
    assert paper.main(["--results", str(fake_results), "--out", str(out), "--seeds", "1000"]) == 0
    for name in ("overall_summary", "noise_summary", "fig_temporal_compact_fault", "fig_temporal_compact_force"):
        assert (out / "figures" / f"{name}_multi_final.pdf").stat().st_size > 1000
    pairwise = (out / "tables" / "pairwise_stats_multi_final.tex").read_text()
    assert "significantly better ($p<0.05$) than 14 of 14 alternatives" in pairwise
    regime = (out / "tables" / "regime_split_stats_multi_final.tex").read_text()
    fp_high_row = next(line for line in regime.splitlines() if line.startswith(style.label("fp_high")))
    clean_diff, noisy_diff = float(fp_high_row.split("&")[1]), float(fp_high_row.split("&")[3])
    assert clean_diff == pytest.approx(0.2, abs=0.05)  # outside the windows FP-high is 0.2 mm worse ...
    assert noisy_diff > 5.0  # ... inside them much worse
    assert (out / "tables" / "exec_times_table_multi_final.tex").exists()
    assert (out / "tables" / "init_cond_all_methods.tex").exists()


def test_sweep_figures(tmp_path, monkeypatch):
    """The three sweep figures build from a reduced synthetic sweep."""
    from neuromod_pc.analysis import sweeps as figs
    from neuromod_pc.experiments import sweeps

    monkeypatch.setattr(sweeps, "CONDITIONS", ("F1",))
    monkeypatch.setattr(sweeps, "NOISE_LEVELS", (0.5,))
    monkeypatch.setattr(sweeps, "SEEDS", (1000,))
    monkeypatch.setitem(sweeps.SWEEPS, "phasicness_beta_K_NA_min", {"beta": [1.0, 10.0, 1000.0], "K_NA_min": [1.0, 10.0]})
    monkeypatch.setitem(sweeps.SWEEPS, "K_ACh", {"K_ACh_max": [10.0, 1000.0], "K_ACh_min": [0.1, 1.0, 10.0]})
    monkeypatch.setitem(sweeps.SWEEPS, "T_alpha", {"T": [10, 100, 1000], "alpha": [1.0, 10.0]})
    rng, n = np.random.default_rng(0), config.N_SAMPLES
    offline = tmp_path / "offline"
    ref = path_for("fp_high", "F1", 0.5, 1000, offline)
    ref.parent.mkdir(parents=True)
    np.savez(ref, rmse_m=np.full(n, 0.010))
    for name in sweeps.SWEEPS:
        for i, combo in enumerate(sweeps.configurations(name)):
            f = sweeps.path(name, combo, "F1", 0.5, 1000, tmp_path / "sweeps")
            f.parent.mkdir(parents=True, exist_ok=True)
            np.savez(f, rmse_m=(0.006 + 0.001 * i + 0.002 * rng.random(n)).astype(np.float32),
                     n_na=(1 + rng.exponential(1 + i, n)).astype(np.float32))
    out = tmp_path / "figures"
    assert figs.main(["--results", str(tmp_path / "sweeps"), "--offline", str(offline), "--out", str(out)]) == 0
    assert len(list(out.glob("sweep_fixed_*.pdf"))) == 3
