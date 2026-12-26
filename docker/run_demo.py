"""Headless demo: rollouts of the released policies, solver times, and the comparison.

Environment variables:
  EPISODES  episodes per policy (default 20; the paper uses 100, about 1 h 20 min on 3 cores)
  SETTINGS  comma list of near_wall, near_wall_flex, random (default near_wall)
  POLICIES  comma list, `main` (NMPC, DAgger and SAC with and without filter; default)
            or `all` (adds bc, airl, gail, density, ppo)
  SEED      default 0, as in the authors' configuration
  WORKERS   parallel processes (default 3)
  OUT_DIR   results folder (default: a temporary folder)
"""
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAIN = ["mpc", "dagger_sf", "sac_sf", "dagger", "sac"]
OTHERS = ["bc", "airl", "gail", "density", "ppo"]
TIME_LIMIT = 4 * 3600


def collect(job):
    policy, setting, episodes, seed, out = job
    log = Path(out) / "logs" / f"{setting}_{policy}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(HERE / "collect.py"), policy, setting, episodes, seed, out]
    with open(log, "w", encoding="utf-8") as f:
        code = subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, timeout=TIME_LIMIT, check=False).returncode
    print(f"[demo] {setting} {policy}: {'done' if code == 0 else f'exit {code}, see {log}'}", flush=True)
    return code


def main():
    out = os.environ.get("OUT_DIR") or tempfile.mkdtemp(prefix="flexarm_out_")
    policies = os.environ.get("POLICIES", "main")
    policies = {"main": MAIN, "all": MAIN + OTHERS}.get(policies) or policies.split(",")
    jobs = [
        (policy, setting, os.environ.get("EPISODES", "20"), os.environ.get("SEED", "0"), out)
        for setting in os.environ.get("SETTINGS", "near_wall").split(",")
        for policy in policies
    ]
    print(f"[demo] {len(jobs)} jobs of {jobs[0][2]} episodes; results in {out}", flush=True)
    # Times first, alone, so that the rollouts do not disturb them.
    timing = Path(out) / "timing.json"
    with open(Path(out) / "timing.log", "w", encoding="utf-8") as f:
        subprocess.run(
            [sys.executable, str(HERE / "timing.py"), str(timing)],
            stdout=f, stderr=subprocess.STDOUT, timeout=TIME_LIMIT, check=True,
        )
    with open(Path(out) / "timing.log", encoding="utf-8") as f:
        print("".join(line for line in f if line.startswith("[timing]")), end="", flush=True)
    with ThreadPoolExecutor(int(os.environ.get("WORKERS", "3"))) as pool:
        codes = list(pool.map(collect, jobs))
    if any(codes):
        print("[demo] RESULT: FAIL (a job did not finish)")
        return 1
    return subprocess.run([sys.executable, str(HERE / "report.py"), out], check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
