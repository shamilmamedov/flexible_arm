---
venue: IROS
year: 2024
repo: shamilmamedov__flexible_arm
url: https://github.com/shamilmamedov/flexible_arm
commit: fe633ce
paper: Safe Imitation Learning of Nonlinear Model Predictive Control for Flexible Robots
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/requirements.txt, docker/run_demo.py, docker/collect.py, docker/timing.py, docker/report.py
base_image: python:3.10-slim-bookworm
gpu_required: "no"
data: bundled (released policies in trained_models, the authors' rollouts in demos)
demo: closed-loop rollouts of the released policies with and without the safety filter against the acados NMPC on near-wall goals, solver times, comparison with the authors' rollouts
run_command: docker build -t flexible_arm:demo . && docker run --rm flexible_arm:demo
result: success
result_detail: "100 near-wall episodes per policy, median final distance ours/authors [cm]: NMPC 0.91/0.93, DAgger 6.24/5.73, DAgger+SF 11.70/13.17, SAC 20.72/20.59, SAC+SF 77.1/82.3; constraint violations per episode 1.75/1.17, 14.7/10.4, 0.86/1.02, 28.3/32.3, 6.06/4.55; DAgger+SF 9.0x faster than the NMPC (7.6x in a second measurement, paper 8.6x); criterion fixed beforehand, PASS"
fixes: "acados v0.2.3 built from source with t_renderer 0.0.34; versions of Pipfile.lock instead of requirements.txt; imitation fork installed over https with --no-deps (it asks for stable-baselines3 2.0, the policies were saved with 2.1); GPU-saved networks mapped to the CPU; separate work folders because acados writes fixed file names; CPU version of the CUDA-only timing script"
image_size: 3.4 GB
build_minutes: 30
work_minutes: 245
date: "2026-12-26"
---

## Summary

The released policies and the acados NMPC were run in closed loop with the authors' own collection script
(`tests/test_kpi.py`, unmodified) and evaluated with their `kpi.py`. The results agree with Figs. 4, 5 and 6 of the
paper (arXiv 2212.02941v3), and the speed-up of the proposed DAgger + safety filter over the NMPC is 9.0, and 7.6 in a second measurement (paper: "eightfold";
the authors' numbers give 44.7/5.2 = 8.6). No network was trained.

## Repository

Python: CasADi models of a three-joint arm with two flexible links (0 to 10 segments per link), a Gymnasium environment
(10 segments, CVODES, noise, EKF), an NMPC and a safety filter in acados, KPIs, and training scripts for BC, DAgger,
GAIL, AIRL, Density, SAC and PPO. The policies and the rollouts behind the figures are in the repository. The submodule
`imitation` is a fork (github.com/Erfi/imitation); its commit a88444c can still be fetched. No licence file.
Branch `dev-e` (three commits, February 2024) adds a penalty reward and 4M training steps; it has no new policies.

## Steps

1. Paper from arXiv; Figs. 4 to 6 and Table II read from the text and the page images. Fig. 5 prints no numbers.
2. Image: `requirements.txt` (pin 2.6.4, numpy 1.22) disagrees with `Pipfile.lock` and with the `system_info.txt` inside the
   policies (Python 3.10.12, PyTorch 2.0.1, stable-baselines3 2.1.0, numpy 1.24.4). The latter versions were used.
   The first build failed: with the PyTorch CPU index alone, pip tried to build dependencies of torch from source;
   they are now installed from PyPI first. Builds with at most 3 jobs (`-j3`), runs with `--cpus=3`.
3. Evaluator check: the authors' `demos/` through their `kpi.py` give the values of Figs. 4 to 6 (table below, "authors").
4. Pass criterion, written before the first closed-loop run (`CRITERION.txt`; achievability checked by bootstrap of the
   authors' rollouts): near-wall goals, nominal model, seed 0, 100 episodes per policy; medians within a factor 1.8 of the
   authors'; NMPC < DAgger < DAgger+SF and DAgger < SAC < SAC+SF in median distance; the filter divides violations by at
   least 3 for DAgger and SAC; DAgger < SAC in violations; NMPC and DAgger+SF below 3; speed-up at least 6.4.
   It was not changed.
5. Runs: near-wall seed 0 (100 episodes), near-wall seed 1 (50), 10 % lower stiffness (50), random goals with all policies (50).
   Three processes in parallel; about 40 min per 100 episodes and policy.
6. Timing alone in the container (`docker/timing.py`), 1000 evaluations of one observation as in `tests/test_timing.py`.

## Result

Median and mean final distance [cm]; violations are time steps per episode, averaged over wall and ground as in
`tests/test_kpi.py` (the total is twice as large). Format: ours / authors' rollouts.

| Near-wall goals (Figs. 4, 5), seed 0 | n | median | mean | violations | episodes with a violation |
|---|---|---|---|---|---|
| NMPC | 100/100 | 0.91 / 0.93 | 4.02 / 4.63 | 1.75 / 1.17 | 0.16 / 0.15 |
| DAgger | 100/100 | 6.24 / 5.73 | 9.14 / 7.30 | 14.71 / 10.37 | 0.37 / 0.36 |
| DAgger+SF (proposed) | 100/100 | 11.70 / 13.17 | 29.21 / 24.89 | 0.86 / 1.02 | 0.06 / 0.08 |
| SAC | 100/100 | 20.72 / 20.59 | 29.08 / 30.20 | 28.33 / 32.28 | 0.42 / 0.51 |
| SAC+SF | 100/100 | 77.13 / 82.34 | 80.06 / 76.11 | 6.06 / 4.55 | 0.31 / 0.24 |

Seed 1 (50 episodes), medians 0.95, 6.26, 10.56, 20.47, 75.79 cm and violations 1.15, 13.78, 1.06, 34.06, 5.14 in the same order. For SAC and SAC+SF this is not an independent
repeat: the same 50 episodes as in seed 0 (see the reviewer note).

| 10 % lower stiffness (Fig. 5, crosses) | n | median | mean | violations |
|---|---|---|---|---|
| NMPC | 50/100 | 0.92 / 0.92 | 4.77 / 3.68 | 4.16 / 4.09 |
| DAgger | 50/10 | 6.11 / 5.14 | 9.75 / 6.98 | 14.43 / 20.35 |
| DAgger+SF | 50/100 | 12.90 / 10.68 | 24.45 / 22.95 | 1.19 / 1.67 |
| SAC | 50/10 | 21.52 / 28.28 | 33.18 / 26.41 | 38.16 / 37.35 |
| SAC+SF | 50/100 | 77.75 / 80.71 | 76.30 / 80.51 | 5.02 / 5.88 |

| Random goals (Fig. 6; SAC and PPO from the text) | n | median | mean |
|---|---|---|---|
| NMPC | 50/100 | 0.92 / 0.92 | 1.97 / 2.05 |
| DAgger | 50/100 | 4.92 / 5.43 | 7.51 / 7.53 |
| BC | 50/100 | 98.25 / 102.15 | 104.14 / 102.81 |
| AIRL | 50/100 | 40.35 / 38.21 | 41.30 / 39.38 |
| GAIL | 50/100 | 77.13 / 74.41 | 78.94 / 76.05 |
| Density | 50/100 | 95.60 / 100.85 | 96.45 / 97.62 |
| SAC | 50/100 | 13.05 / 12.19 | 17.20 / 16.74 |
| PPO | 50/100 | 88.84 / 108.26 | 96.69 / 112.44 |

| Mean evaluation time [ms] | ours (one CPU thread, i7-11700KF, shared computer) | authors (`tests/test_kpi.py`, networks on GPU) |
|---|---|---|
| NMPC | 52.3 | 44.7 |
| DAgger / SAC | 0.07 / 0.10 | 0.21 / 0.25 |
| DAgger+SF / SAC+SF | 5.79 / 5.89 | 5.2 / 5.1 |
| NMPC / DAgger+SF | 9.0 | 8.6 |

Inside the seed 0 rollouts (three processes in parallel): NMPC 65.5 ms, filter 7.0 ms, ratio 9.3.
Table II, mean NMPC time relative to 2 segments: 3 segments 1.75 (paper 1.653), 5 segments 3.50 (paper 2.95), from 1000
and 300 solves of one observation; the distance and time-to-goal columns of Table II were not run.

```
[demo] full check
[demo]   ok   medians within a factor 1.8 of the authors'
[demo]   ok   NMPC < DAgger < SAC < SAC+SF in median distance
[demo]   ok   filter divides DAgger's and SAC's violations by more than 3
[demo]   ok   DAgger+SF at least 6.4 times faster than the NMPC (is 9.0, paper 8.6)
[demo]   ok   DAgger < DAgger+SF in median distance
[demo]   ok   DAgger violates less than SAC; NMPC and DAgger+SF below 3 steps
[demo] RESULT: PASS
```

Default command of the image (20 episodes, 18 min). Its limits are wider because of the small sample, and were also set
before it was run (medians within a factor 3, violations lowered by the filter). The speed-up was 7.6 in this run:

```
[near_wall]  final distance [cm] and violating steps per episode: ours | authors' rollouts
policy             n          median            mean      violations  episodes viol.
mpc          20| 100    0.89|   0.93    4.57|   4.63    2.30|   1.17    0.15|   0.15
dagger       20| 100    4.77|   5.73    6.49|   7.30   17.60|  10.37    0.35|   0.36
dagger_sf    20| 100    9.78|  13.17   33.34|  24.89    0.97|   1.02    0.10|   0.08
sac          20| 100   23.69|  20.59   30.56|  30.20   32.42|  32.28    0.40|   0.51
sac_sf       20| 100   74.06|  82.34   75.38|  76.11    2.98|   4.55    0.15|   0.24

[demo] quick (few episodes, wider limits) check
[demo]   ok   medians within a factor 3.0 of the authors'
[demo]   ok   NMPC < DAgger < SAC < SAC+SF in median distance
[demo]   ok   filter divides DAgger's and SAC's violations by more than 1
[demo]   ok   DAgger+SF at least 6.4 times faster than the NMPC (is 7.6, paper 8.6)
[demo] RESULT: PASS
```

These 20 episodes use seed 0 too, so they are the start of the 100-episode run, not an independent sample; seed 1 is an independent repeat for NMPC, DAgger and DAgger+SF only.
The final image was rebuilt after these runs (only a comment in `docker/run_demo.py` changed). A two-episode check on it for NMPC and
DAgger+SF gave the same returns, digit for digit, as the first image. The full demo was not repeated on the rebuilt image.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/shamilmamedov__flexible_arm.git
cd shamilmamedov__flexible_arm
docker build -t flexible_arm:demo .
docker run --rm --cpus=3 --memory=24g flexible_arm:demo                       # 20 episodes per policy
mkdir -p out && chmod 777 out
docker run --rm --cpus=3 --memory=24g -e EPISODES=100 -v "$PWD/out:/out" -e OUT_DIR=/out flexible_arm:demo   # the table above, about 1 h 20 min
# stiffness mismatch and the other imitation algorithms:
#   -e SETTINGS=near_wall,near_wall_flex,random -e POLICIES=all   (BC, GAIL, AIRL, Density, PPO have authors' rollouts for random only)
```

## Limitations / notes

- No training was run: the policies are the authors'. The rollouts are new random tasks for NMPC, DAgger and DAgger+SF; about half of the SAC and SAC+SF tasks are also
  in the authors' rollouts (reviewer note), but no trajectory is a copy. The agreement is statistical.
- Fig. 5: the DAgger and SAC points for the mismatched model come from 10 episodes in `demos/near_wall_goal/more_flexible`,
  the others from 100. With 50 episodes, the paper's rise in DAgger's violations under mismatch (10.4 to 20.4) did not appear (14.7 to 14.4); SAC's rose (28.3 to 38.2).
- "# constraint violations" in Fig. 5 is the mean of the wall count and the ground count, in 4 ms steps, for the end effector only.
- Two details of the safety filter looked like possible faults: its EKF predicts 10 ms per call although it is called every 4 ms, and it is
  not reset between episodes. Neither explains the loss of accuracy of DAgger+SF: with 4 ms, with a reset at each new goal, and with both
  (50 episodes each), the median distances were 11.90, 14.25 and 16.06 cm and the violations 0.46, 0.73 and 0.59, inside the sampling noise of the original (11.70 cm, 0.86).
- README and code differ in NMPC weights (stage weight P: 2e3 in the README, 3e3 in `mpc_3dof.py`); the code was used as it is.
- `safty_filter_3dof.py:270` sets the terminal `Vx_e` with `np.ones(nx)` where `mpc_3dof.py:184` uses `np.eye(nx)`. Intended? Not tested.
- Older scripts do not start with the current code: `mpc_evaluate.py` and `regulation_task.py` (`cannot import name 'print_timings' from 'utils'`),
  `imitation_evaluate.py` (`No module named 'gymnasium_utils'`), `simulate_mpc_3dof.py` (`unexpected keyword argument 'x_ref'`). The paper's path is `tests/test_kpi.py`.
- The safety filter's QP failed in 59 of 37086 steps with DAgger and in 123 of 37500 with SAC (status 4); the code then uses the previous plan.
- `tests/test_timing.py` needs CUDA; `docker/timing.py` replaces it on the CPU and times the released SAC network instead of a random one.

## Reviewer note (2026-12-26)

Median and mean distances and violations of the near-wall table were computed again from the raw rollouts of both seeds with a separate script: all values equal.
The same script showed that the SAC and SAC+SF runs do not depend on `kpi.seed`: `SAC.load` of stable-baselines3 sets the random generators again with the seed saved
in the policy (0). So the 50 episodes of "seed 1" are identical to 50 episodes of seed 0, and 54 (SAC) and 49 (SAC+SF) of the 100 goals are also in the authors' files,
with other trajectories. The other policies loaded in this way (PPO, GAIL, AIRL, Density) also have the saved seed 0. NMPC, DAgger and DAgger+SF have new tasks and a real repeat.
`success` stays: the criterion was written before the first run and asks for the 100 episodes of seed 0, and the comparison of the proposed method (DAgger+SF against the
NMPC, accuracy, violations and time) rests on independent tasks. The rollouts behind the tables come from the image before the last rebuild.

## Test of this branch

All runs on 2026-12-26, CPU only, `--cpus=3 --memory=24g`, on a computer with other jobs. No network was trained.

**Full default demo** (20 episodes per policy, 18.6 min) with the image built from a fresh clone of this branch (unchanged layers came from the build cache):
RESULT: PASS, exit code 0. All rollout values are equal to the block above. Times: NMPC 55.3 ms, DAgger+SF 6.40 ms, ratio 8.7.
The NMPC times relative to 2 segments were 1.58 (3 segments) and 3.17 (5 segments); paper 1.653 and 2.95.

**Seeds.** `tests/test_kpi.py` calls `seed_everything(SEED)` in line 48, and loads the policy later. `SAC.load` and `PPO.load` (stable-baselines3 2.1.0)
call `_setup_model`, which calls `set_random_seed` with the seed saved in the file. It is 0 for SAC, PPO, GAIL, AIRL and Density. After the load, the first
draws of NumPy are the same with `kpi.seed` 0 and 1. DAgger and BC are loaded with `torch.load` and keep `kpi.seed`. In a copy with `seed_everything(SEED)` after
each `load`, two episodes of SAC with seed 0 have the same goals as before, and with seed 1 other goals (also SAC+SF). `model.set_random_seed(SEED)` also restores the draws.
Goals compared with a tolerance of 1e-6 m: 55 of the 100 SAC goals (seed 0) are also in the authors' `sac.pkl`, 49 in their `sac_sf.pkl`, 69 in at least one of
their near-wall files. The median distance over the other 45, 51 and 31 goals is 18.2, 21.3 and 20.6 cm (all: 20.7; authors: 20.6).
The random generator also makes the measurement noise, so the tasks change after an episode that ends early. In the authors' files, the near-wall policies share at most 22 of 100 tasks. With random goals, the NMPC and
DAgger share at most one task with any other policy, while SAC, PPO, BC, GAIL, AIRL and Density share 24 to 100 with each other.

**Sampled or mean action.** `rollout.rollout` of `imitation` has `deterministic_policy=False` by default, so `test_kpi.py` samples the action from the
Gaussian policy. The standard deviations of the DAgger policy are 6.80, 0.63 and 0.34 Nm (torque limits 20, 10, 10 Nm). The authors' rollouts were made in this way: the
recorded actions differ from the mean action with a standard deviation of 6.73, 0.63 and 0.34 Nm (DAgger) and 6.46, 3.59 and 3.09 Nm (SAC).
The training scripts for SAC and the IRL methods, `test_timing.py` and `test_video.py` use `deterministic=True`. We compared both in a copy, on the same near-wall tasks (random generators set
at each reset with the number of the episode). Tasks 51 to 100 of DAgger+SF were run after the result of tasks 1 to 50 was known, as a confirmation:

| Policy | tasks | median [cm], sampled / mean action | mean [cm] | violations | episodes with a violation |
|---|---|---|---|---|---|
| DAgger+SF | 1 to 50 | 17.18 / 6.17 | 29.92 / 20.98 | 2.01 / 3.23 | 0.14 / 0.16 |
| DAgger+SF | 51 to 100 | 13.00 / 6.80 | 30.96 / 23.58 | 0.49 / 1.38 | 0.04 / 0.12 |
| DAgger+SF | all 100 | 15.12 / 6.58 | 30.44 / 22.28 | 1.25 / 2.31 | 0.09 / 0.14 |
| DAgger | 1 to 50 | 5.29 / 5.37 | 9.58 / 10.39 | 11.23 / 9.09 | 0.36 / 0.24 |
| SAC | 1 to 50 | 19.96 / 21.03 | 26.66 / 27.34 | 22.31 / 24.89 | 0.44 / 0.48 |
| SAC+SF | 1 to 50 | 84.97 / 89.63 | 80.79 / 87.17 | 4.16 / 6.87 | 0.22 / 0.34 |

DAgger+SF, bootstrap 95 % interval of the change over 100 tasks: median -15.5 to -4.5 cm, mean -11.4 to -5.2 cm, violations -0.5 to +2.9. SAC+SF: violations +0.1 to +5.6.

**Terminal cost of the safety filter.** `Vx_e[:nx, :nx] = np.ones(nx)` (all ones) against `np.eye(nx)` in a copy, DAgger+SF, the same 100 near-wall tasks, sampled actions:
median 15.12 / 15.07 cm, mean 30.44 / 29.82 cm, violations 1.25 / 1.28. No difference beyond chance (95 % interval of the change of the mean: -2.7 to +1.3 cm).
