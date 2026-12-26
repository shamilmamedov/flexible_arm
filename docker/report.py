"""KPIs (the authors' kpi.py) of new rollouts next to those of the authors' rollouts.

usage: python docker/report.py OUT_DIR
"""
import json
import sys
from pathlib import Path

import numpy as np
from imitation.data import serialize

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import kpi  # noqa: E402

FOLDERS = {
    "near_wall": "near_wall_goal",
    "near_wall_flex": "near_wall_goal/more_flexible",
    "random": "random_goal",
}
POLICIES = ["mpc", "dagger", "dagger_sf", "sac", "sac_sf", "bc", "airl", "gail", "density", "ppo"]
FULL = 100  # episodes per policy in the paper


def summary(path):
    data = serialize.load(path)
    rollouts = [data[i] for i in range(len(data))]
    distance = np.array(kpi.trajectory_final_distance(rollouts))
    violations = np.array(kpi.constraint_violation(rollouts))
    return {
        "n": len(rollouts),
        "median_cm": float(np.median(distance)),
        "mean_cm": float(distance.mean()),
        # mean over wall and ground, as in tests/test_kpi.py and Fig. 5
        "violations": float(violations.mean()),
        "episodes_violating": float(np.mean(violations.sum(axis=1) > 0)),
    }


def find(root, setting, policy):
    names = ["mpc_nseg3_h0.004", "mpc"] if policy == "mpc" else [policy]
    for name in names:
        path = Path(root) / FOLDERS[setting] / f"{name}.pkl"
        if path.exists():
            return path
    return None


def compare(out):
    """Returns {setting: {policy: (ours, authors)}} and prints it."""
    table = {}
    for setting in FOLDERS:
        rows = {}
        for policy in POLICIES:
            ours = find(out / "demos", setting, policy)
            theirs = find(REPO / "demos", setting, policy)
            if ours and theirs:
                rows[policy] = (summary(ours), summary(theirs))
        if not rows:
            continue
        table[setting] = rows
        print(f"\n[{setting}]  final distance [cm] and violating steps per episode: ours | authors' rollouts")
        print(f"{'policy':10s} {'n':>9s} {'median':>15s} {'mean':>15s} {'violations':>15s} {'episodes viol.':>15s}")
        for policy, (a, b) in rows.items():
            cells = [f"{a['n']:4d}|{b['n']:4d}"]
            for key in ("median_cm", "mean_cm", "violations", "episodes_violating"):
                cells.append(f"{a[key]:7.2f}|{b[key]:7.2f}")
            print(f"{policy:10s} " + " ".join(cells))
    return table


def checks(rows, times):
    """The pass criterion: near-wall goals, nominal model (Figs. 4 and 5)."""
    ours = {k: v[0] for k, v in rows.items()}
    theirs = {k: v[1] for k, v in rows.items()}
    med = {k: v["median_cm"] for k, v in ours.items()}
    vio = {k: v["violations"] for k, v in ours.items()}
    full = min(v["n"] for v in ours.values()) >= FULL
    # With few episodes the medians and the violation counts are too noisy for the full limits.
    factor, reduction = (1.8, 3.0) if full else (3.0, 1.0)
    speedup = times["NMPC nseg=3"]["mean_ms"] / times["DAGGER+SF"]["mean_ms"]
    result = {
        f"medians within a factor {factor} of the authors'": all(
            1 / factor < med[k] / theirs[k]["median_cm"] < factor for k in med
        ),
        "NMPC < DAgger < SAC < SAC+SF in median distance": med["mpc"] < med["dagger"] < med["sac"] < med["sac_sf"],
        f"filter divides DAgger's and SAC's violations by more than {reduction:g}": (
            vio["dagger_sf"] * reduction < vio["dagger"] and vio["sac_sf"] * reduction < vio["sac"]
        ),
        f"DAgger+SF at least 6.4 times faster than the NMPC (is {speedup:.1f}, paper 8.6)": speedup >= 6.4,
    }
    if full:
        result["DAgger < DAgger+SF in median distance"] = med["dagger"] < med["dagger_sf"]
        result["DAgger violates less than SAC; NMPC and DAgger+SF below 3 steps"] = (
            vio["dagger"] < vio["sac"] and vio["mpc"] < 3 and vio["dagger_sf"] < 3
        )
    return full, result


def main():
    out = Path(sys.argv[1]).resolve()
    table = compare(out)
    with open(out / "kpi.json", "w", encoding="utf-8") as f:
        json.dump(table, f, indent=1)
    with open(out / "timing.json", encoding="utf-8") as f:
        times = json.load(f)
    rows = table.get("near_wall", {})
    if not set(POLICIES[:5]) <= set(rows):
        print("[demo] RESULT: none (the near-wall rollouts of the five main policies are needed)")
        return 1
    full, result = checks(rows, times)
    print(f"\n[demo] {'full' if full else 'quick (few episodes, wider limits)'} check")
    for name, ok in result.items():
        print(f"[demo]   {'ok  ' if ok else 'FAIL'} {name}")
    passed = all(result.values())
    print(f"[demo] RESULT: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
