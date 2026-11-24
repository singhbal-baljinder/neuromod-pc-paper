"""The offline benchmark: every method learns each recording online, one sample at a time.

    python -m neuromod_pc.experiments.offline --jobs 8              # every method of the paper (resumes)
    python -m neuromod_pc.experiments.offline --conditions F3 --noise 0.5 --seeds 1000 --methods fp_high nm
    python -m neuromod_pc.experiments.offline --methods pc          # groups: pc, baselines, all (default)

Each run (method, condition, noise level, seed) writes one file,
results/offline/<method>/<condition>_N<noise>_seed<seed>.npz, holding the per-step prediction, the noisy
observation the learner saw, the RMSE against the clean observation (metres), the precision and the
neuromodulator signals, and the timing of predict and update. Existing files are skipped unless --force.

Protocol per run (as for the paper): seed numpy/torch/random, build the learner (shared initial weights), seed
again, then for every sample predict, corrupt the observation, score the prediction against the clean one,
and update on the corrupted one.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from neuromod_pc import data, learners
from neuromod_pc.experiments import config
from neuromod_pc.noise import IntermittentNoise

RESULTS = Path(__file__).resolve().parents[3] / "results" / "offline"

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)


def run(method, recording: data.Recording, noise_level: float, seed: int, windows=config.NOISE_WINDOWS) -> dict:
    """One online-learning run; returns per-step arrays.

    `method` is a key of `learners.METHODS`, or a callable (input_size, output_size, dt) -> learner for a variant
    that is not in the registry (the parameter sweeps)."""
    n, m = recording.y.shape
    seed_everything(seed)
    build = method if callable(method) else (lambda i, o, dt: learners.make(method, i, o, dt))
    learner = build(recording.u.shape[1], m, config.DT)
    seed_everything(seed)
    noise = IntermittentNoise(noise_level, windows, m, seed)

    out = {k: np.zeros((n, m)) for k in ("y_pred", "y_obs", "precision_y")}
    out |= {k: np.zeros(n) for k in ("rmse_m", "n_ach", "n_na", "f_nm", "t_predict", "t_update")}
    out["noise_on"] = np.array([noise.is_on(k) for k in range(n)])
    for k in range(n):
        u, y = recording.u[k], recording.y[k]
        y_obs = noise(k, y)
        t0 = time.perf_counter()
        y_pred = learner.predict(u)
        t1 = time.perf_counter()
        out["rmse_m"][k] = np.sqrt(np.mean((recording.to_metres(y_pred) - recording.y_m[k]) ** 2))
        learner.update(u, y_obs)
        t2 = time.perf_counter()
        out["y_pred"][k], out["y_obs"][k] = y_pred, y_obs
        out["t_predict"][k], out["t_update"][k] = t1 - t0, t2 - t1
        log = learner.log()
        out["precision_y"][k] = log.get("precision_y", np.nan)
        out["n_ach"][k], out["n_na"][k], out["f_nm"][k] = log.get("n_ach", np.nan), log.get("n_na", np.nan), \
            log.get("f_nm", np.nan)
    return out


def path_for(method: str, condition: str, noise_level: float, seed: int, root: Path = RESULTS) -> Path:
    return root / method / f"{condition}_N{noise_level:.1f}_seed{seed}.npz"


def run_and_save(method: str, condition: str, level: float, seed: int, out: Path = RESULTS) -> str:
    """One run of the grid, written atomically to its file; returns a one-line summary."""
    recording = data.load(condition, config.N_SAMPLES)
    result = run(method, recording, level, seed)
    meta = {"method": method, "label": learners.METHODS[method].label, "condition": condition,
            "recording": recording.name, "noise_level": level, "seed": seed,
            "noise_windows": config.NOISE_WINDOWS, "n_samples": config.N_SAMPLES,
            "torch": torch.__version__, "numpy": np.__version__}
    target = path_for(method, condition, level, seed, out)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, meta=json.dumps(meta), **result)
    tmp.replace(target)
    return f"{method:>18} {condition:>4} N={level:.1f} seed={seed}: RMSE {1000 * result['rmse_m'].mean():.2f} mm"


def expand_methods(names: list[str]) -> list[str]:
    groups = {"pc": learners.PC_METHODS, "baselines": learners.BASELINES, "all": list(learners.METHODS)}
    out = []
    for name in names:
        for key in groups.get(name, [name]):
            if key not in learners.METHODS:
                raise SystemExit(f"unknown method {key!r}; available: {sorted(learners.METHODS)} or {sorted(groups)}")
            if key not in out:
                out.append(key)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--methods", nargs="+", default=["all"],
                        help="method keys or groups: pc (the three PC methods), baselines (the twelve), "
                             "all (default)")
    parser.add_argument("--conditions", nargs="+", default=list(config.CONDITION_NAMES))
    parser.add_argument("--noise", nargs="+", type=float, default=list(config.NOISE_LEVELS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(config.SEEDS))
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                        help="parallel processes, each single-threaded (default: half the logical CPUs)")
    parser.add_argument("--force", action="store_true", help="recompute runs that already have a file")
    args = parser.parse_args(argv)

    methods = expand_methods(args.methods)
    cells = [(m, c, z, s) for c in args.conditions for z in args.noise for s in args.seeds for m in methods]
    todo = [cell for cell in cells if args.force or not path_for(*cell, args.out).exists()]
    print(f"{len(cells)} runs, {len(cells) - len(todo)} already done, {len(todo)} to go on {args.jobs} process(es)")
    progress = tqdm(total=len(todo), desc="runs", dynamic_ncols=True)
    if args.jobs <= 1:
        for cell in todo:
            tqdm.write(run_and_save(*cell, args.out))
            progress.update()
    else:
        with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as pool:
            futures = [pool.submit(run_and_save, *cell, args.out) for cell in todo]
            for future in as_completed(futures):
                tqdm.write(future.result())
                progress.update()
    progress.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
