"""Every figure and table of the paper that comes from the offline benchmark.

    python -m neuromod_pc.analysis.paper                      # after `pixi run offline`

Writes into results/paper/ (or --out) under the names the manuscript includes, so the folders can be copied over
the manuscript's figures/ and tables/:

    figures/overall_summary_multi_final.pdf          Fig. overall performance
    figures/noise_summary_multi_final.pdf            Fig. noise summary
    figures/fig_temporal_compact_fault_multi_final.pdf, ..._force_...   Figs. FA3-N / F3-N over time
    figures/precision_dynamics.pdf                   Fig. 2 (illustration of the precision dynamics)
    tables/pairwise_stats_multi_final.tex, regime_split_stats_multi_final.tex, exec_times_table_multi_final.tex,
    tables/init_cond_all_methods.tex
    logs/*.txt                                       the numbers behind each table, and the per-seed pairings
    cell_means.csv                                   seed-mean RMSE of every method in every cell

The parameter-sweep figures come from `neuromod_pc.analysis.sweeps`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from neuromod_pc.analysis import figures, results, style, tables
from neuromod_pc.experiments import config
from neuromod_pc.experiments.offline import RESULTS

OUT = RESULTS.parent / "paper"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=RESULTS, help="the offline benchmark's result folder")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(config.SEEDS))
    parser.add_argument("--anchor-seed", type=int, default=1000, help="the run shown in the temporal figures")
    parser.add_argument("--fault-cell", default="FA3")
    parser.add_argument("--force-cell", default="F3")
    parser.add_argument("--temporal-noise", type=float, default=0.5)
    args = parser.parse_args(argv)

    style.setup()
    suffix = "_multi_final"
    methods, pc = style.all_methods(), style.PC_METHODS
    fig_dir, tab_dir, log_dir = (args.out / d for d in ("figures", "tables", "logs"))
    for d in (fig_dir, tab_dir, log_dir):
        d.mkdir(parents=True, exist_ok=True)

    print(f"loading {len(methods)} methods x {len(config.CONDITION_NAMES) * len(config.NOISE_LEVELS)} cells x "
          f"{len(args.seeds)} seeds from {args.results}")
    res = results.load(methods, args.results, seeds=args.seeds)
    print(f"{len(res.runs)} runs ({res.sample_size()})")

    def save_fig(fig, name):
        fig.savefig(fig_dir / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)
        print(f"  figures/{name}.pdf")

    def save_table(tex_log, name):
        tex, log = tex_log if isinstance(tex_log, tuple) else (tex_log, None)
        (tab_dir / f"{name}.tex").write_text(tex)
        print(f"  tables/{name}.tex")
        if log:
            (log_dir / f"{name}.txt").write_text(log)
            print("    " + log.replace("\n", "\n    ").rstrip())

    save_fig(figures.overall_summary(res, methods, pc), f"overall_summary{suffix}")
    fig, best = figures.noise_summary(res, pc)
    save_fig(fig, f"noise_summary{suffix}")
    print(f"    best baselines (lowest mean RMSE over cells): {best}")
    noise = args.temporal_noise
    print(f"    temporal figures: seed {args.anchor_seed}")
    save_fig(figures.temporal(res, args.fault_cell, noise, args.anchor_seed,
                              f"{args.fault_cell}-N$_{{{noise}}}$: Sensor Fault and Noise"),
             f"fig_temporal_compact_fault{suffix}")
    save_fig(figures.temporal(res, args.force_cell, noise, args.anchor_seed,
                              f"{args.force_cell}-N$_{{{noise}}}$: External Force and Noise"),
             f"fig_temporal_compact_force{suffix}")
    save_fig(figures.precision_dynamics(), "precision_dynamics")

    save_table(tables.pairwise(res, methods), f"pairwise_stats{suffix}")
    save_table(tables.regime_split(res, pc), f"regime_split_stats{suffix}")
    save_table(tables.exec_times(res, methods), f"exec_times_table{suffix}")
    save_table(tables.init_protocol(), "init_cond_all_methods")

    means = res.cell_means()[methods]
    means.columns = [style.label(m) for m in methods]
    means.round(3).to_csv(args.out / f"cell_means{suffix}.csv")
    print(f"  cell_means{suffix}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
