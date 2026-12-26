"""Runs the authors' tests/test_kpi.py, unmodified, to collect rollouts of one policy.

usage: python docker/collect.py POLICY SETTING EPISODES SEED OUT_DIR

POLICY is mpc, dagger, dagger_sf, sac, sac_sf, bc, gail, airl, density or ppo.
SETTING is near_wall, near_wall_flex (Young's modulus 10 % lower) or random.
The rollouts go to OUT_DIR/demos (the layout of the authors' demos folder) and the
acados solver times to OUT_DIR/times.

Two things differ from calling `python -m tests.test_kpi`: networks that were saved on
a GPU are loaded on the CPU, and the work folder is a temporary one, because acados
writes generated code with fixed names in the current folder.
"""
import functools
import json
import os
import runpy
import sys
import tempfile
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent


def main():
    policy, setting, episodes, seed, out = sys.argv[1:6]
    out = Path(out).resolve()
    work = Path(tempfile.mkdtemp(prefix="flexarm_"))
    for name in ("models", "trained_models"):
        os.symlink(REPO / name, work / name)
    os.chdir(work)
    sys.path.insert(0, str(REPO))
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        torch.load = functools.partial(torch.load, map_location="cpu")

    sys.argv = [
        "test_kpi",
        "kpi.collect_demos=True",
        f"kpi.collect_{policy}=True",
        f"kpi.random_goal={setting == 'random'}",
        f"kpi.more_flexible={setting == 'near_wall_flex'}",
        f"kpi.n_demos={episodes}",
        f"kpi.seed={seed}",
        f"kpi.demo_dir={out / 'demos'}",
        f"kpi.plot_dir={work / 'plots'}",
    ]
    start = time.time()
    names = runpy.run_module("tests.test_kpi", run_name="__main__", alter_sys=False)
    result = {
        "policy": policy,
        "setting": setting,
        "wall_time_s": time.time() - start,
        "mpc_s": [float(t) for t in getattr(names["expert"].controller, "debug_timings", [])],
        "filter_s": [float(t) for t in names["safety_filter"].debug_timings],
    }
    times = out / "times"
    times.mkdir(parents=True, exist_ok=True)
    with open(times / f"{setting}_{policy}.json", "w", encoding="utf-8") as f:
        json.dump(result, f)
    print(f"[collect] {setting} {policy}: {result['wall_time_s']:.0f} s")


if __name__ == "__main__":
    main()
