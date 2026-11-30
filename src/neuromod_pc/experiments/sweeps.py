"""Parameter sweeps of the neuromodulator (paper, "Parameter ablation and interpretability").

    python -m neuromod_pc.experiments.sweeps --jobs 8                 # the three sweeps of the paper (resumes)
    python -m neuromod_pc.experiments.sweeps --sweeps T_alpha --jobs 8

Each sweep varies two G2 parameters on a grid, all others at the paper's values (Table 2), and runs G1 + G2 on
F1 and FA1, noise levels 0, 0.3 and 0.5, seeds 1000-1002 (18 runs per configuration). G2's parameters are fixed
at the configuration's values. One file per run:

    results/sweeps/<sweep>/<param>=<value>_<param>=<value>/<condition>_N<noise>_seed<seed>.npz

holding the per-step RMSE, n_NA, n_ACh and the precision of the last output. The FP-high reference the figures
compare against is the offline benchmark's `fp_high` run of the same cell and seed (computed here if missing).
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from tqdm import tqdm

from neuromod_pc import data
from neuromod_pc.experiments import config
from neuromod_pc.experiments.offline import RESULTS as OFFLINE, path_for, run, run_and_save
from neuromod_pc.learners import draw_initial_weights
from neuromod_pc.learners.pc import make_pc
from neuromod_pc.neuromodulator import NMParams

RESULTS = OFFLINE.parent / "sweeps"
CONDITIONS = ("F1", "FA1")
NOISE_LEVELS = (0.0, 0.3, 0.5)
SEEDS = (1000, 1001, 1002)
PI_INIT = 100.0

# name -> the two swept NMParams fields and their values (first = x axis of the figures)
SWEEPS = {
    "phasicness_beta_K_NA_min": {"beta": [0.1, 1.0, 10.0, 100.0, 500.0, 1000.0],
                                 "K_NA_min": [0.1, 1.0, 10.0, 100.0, 500.0, 1000.0]},
    "K_ACh": {"K_ACh_max": [1.0, 10.0, 100.0, 500.0, 1000.0],
              "K_ACh_min": [0.1, 1.0, 10.0, 100.0, 500.0]},
    "T_alpha": {"T": [10, 100, 500, 1000],
                "alpha": [0.1, 1.0, 10.0, 100.0, 500.0, 1000.0]},
}


def configurations(sweep: str) -> list[dict]:
    grid = SWEEPS[sweep]
    return [dict(zip(grid, values)) for values in itertools.product(*grid.values())]


def params_for(combo: dict) -> NMParams:
    return replace(NMParams(), **{k: (int(v) if k == "T" else float(v)) for k, v in combo.items()})


def combo_dir(combo: dict) -> str:
    return "_".join(f"{k}={v:g}" for k, v in combo.items())


def path(sweep: str, combo: dict, condition: str, noise: float, seed: int, root: Path = RESULTS) -> Path:
    return root / sweep / combo_dir(combo) / f"{condition}_N{noise:.1f}_seed{seed}.npz"


def run_one(sweep: str, combo: dict, condition: str, noise: float, seed: int, root: Path = RESULTS) -> str:
    params = params_for(combo)

    def build(input_size, output_size, dt):
        weights = draw_initial_weights(input_size, output_size)
        learner = make_pc(weights, input_size, output_size, dt, precision_y=PI_INIT, nm=True, nm_params=params)
        return learner

    out = run(build, data.load(condition, config.N_SAMPLES), noise, seed)
    target = path(sweep, combo, condition, noise, seed, root)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(f".{os.getpid()}.tmp.npz")
    meta = {"sweep": sweep, "combo": combo, "condition": condition, "noise_level": noise, "seed": seed,
            "nm_params": params.as_dict(), "pi_init": PI_INIT}
    np.savez_compressed(tmp, meta=json.dumps(meta), rmse_m=out["rmse_m"].astype(np.float32),
                        n_na=out["n_na"].astype(np.float32), n_ach=out["n_ach"].astype(np.float32),
                        precision_y=out["precision_y"][:, -1].astype(np.float32))
    tmp.replace(target)
    return f"{sweep} {combo_dir(combo)} {condition} N={noise:.1f} seed={seed}: {1000 * out['rmse_m'].mean():.2f} mm"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sweeps", nargs="+", choices=sorted(SWEEPS), default=list(SWEEPS))
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                        help="parallel processes, each single-threaded (default: half the logical CPUs)")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--offline", type=Path, default=OFFLINE, help="where the FP-high reference runs are kept")
    args = parser.parse_args(argv)

    jobs = [(run_one, (s, c, cond, z, seed, args.out)) for s in args.sweeps for c in configurations(s)
            for cond in CONDITIONS for z in NOISE_LEVELS for seed in SEEDS
            if args.force or not path(s, c, cond, z, seed, args.out).exists()]
    # the FP-high reference of every cell (shared with the offline benchmark)
    jobs += [(run_and_save, ("fp_high", cond, z, seed, args.offline)) for cond in CONDITIONS for z in NOISE_LEVELS
             for seed in SEEDS if not path_for("fp_high", cond, z, seed, args.offline).exists()]
    print(f"{len(jobs)} runs to go on {args.jobs} process(es)")
    progress = tqdm(total=len(jobs), desc="sweep runs", dynamic_ncols=True)
    if args.jobs <= 1:
        for fn, a in jobs:
            tqdm.write(fn(*a))
            progress.update()
    else:
        with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as pool:
            for future in as_completed([pool.submit(fn, *a) for fn, a in jobs]):
                tqdm.write(future.result())
                progress.update()
    progress.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
