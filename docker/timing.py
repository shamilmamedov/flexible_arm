"""Policy evaluation times on the CPU, following the authors' tests/test_timing.py.

usage: python docker/timing.py OUT_JSON [REPETITIONS]

One observation is evaluated many times. For the NMPC and the safety filter the time is
the one that acados reports (time_tot); for the networks it is the forward pass. The
authors' script needs CUDA and times randomly initialised SAC networks of the same size;
here the released networks are used, on one CPU thread.
"""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import SAC

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from utils.gym_utils import (  # noqa: E402
    SafetyWrapper,
    create_unified_flexiblearmenv_and_controller_and_safety_filter as create,
)
from utils.utils import seed_everything  # noqa: E402

DAGGER = "trained_models/IL/DAGGER/2023-09-04_14-44/SEED_0/best_model.pt"
SAC_ZIP = "trained_models/RL/SAC/2023-09-04_14-44/SEED_0/best_model.zip"


def enter_work_folder():
    """acados writes generated code with fixed names in the current folder."""
    work = Path(tempfile.mkdtemp(prefix="flexarm_"))
    for name in ("models", "trained_models"):
        os.symlink(REPO / name, work / name)
    os.chdir(work)


def stats(seconds):
    ms = 1000 * np.asarray(seconds, dtype=float).ravel()
    return {
        "mean_ms": float(ms.mean()),
        "std_ms": float(ms.std()),
        "median_ms": float(np.median(ms)),
        "max_ms": float(ms.max()),
    }


def time_network(policy, observation, repetitions):
    seconds = []
    with torch.no_grad():
        for i in range(repetitions + 100):
            start = time.perf_counter()
            action = policy._predict(observation, deterministic=True)
            if i >= 100:
                seconds.append(time.perf_counter() - start)
    return np.array(seconds), action


def time_mpc(n_seg, repetitions):
    """n_seg segments per link in the control model, and in the state estimator."""
    enter_work_folder()
    seed_everything(0)
    env, expert, _ = create(
        create_controller=True,
        add_wall_obstacle=True,
        env_opts={"n_seg_estimator": n_seg},
        cntrl_opts={"n_seg": n_seg},
    )
    expert.controller.reset()
    observation = env.reset()[0].reshape(1, -1)
    for _ in range(repetitions):
        expert.predict(observation)
    return stats(expert.controller.debug_timings)


def main():
    out = Path(sys.argv[1]).resolve()
    repetitions = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    torch.set_num_threads(1)
    result = {}
    for n_seg in (3, 2, 5):
        result[f"NMPC nseg={n_seg}"] = time_mpc(n_seg, repetitions if n_seg == 3 else 300)

    enter_work_folder()
    seed_everything(0)
    env, _, safety_filter = create(add_wall_obstacle=True, create_safety_filter=True)
    observation = torch.from_numpy(env.reset()[0].reshape(1, -1))
    networks = {
        "DAGGER": torch.load(DAGGER, map_location="cpu"),
        "SAC": SAC.load(SAC_ZIP, device="cpu").policy,
    }
    for name, policy in networks.items():
        seconds, action = time_network(policy, observation, repetitions)
        safe = SafetyWrapper(policy, safety_filter)
        safety_filter.reset()
        for _ in range(repetitions):
            safe._apply_safety(action, observation)
        result[name] = stats(seconds)
        result[f"{name}+SF"] = stats(seconds + np.array(safety_filter.debug_timings).ravel())
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    for name, row in result.items():
        print(f"[timing] {name:12s} " + "  ".join(f"{k}={v:.3f}" for k, v in row.items()))


if __name__ == "__main__":
    main()
