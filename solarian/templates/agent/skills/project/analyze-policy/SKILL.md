---
name: analyze-policy
description: Check that a learned policy (UMI, diffusion) works on this robot's arm, gripper and camera with `solarian analyze-policy` - preflight of calibrations and latencies, a tracking test on synthetic policy-shaped chunks, benchmark trials judged by a vision model - then act on the report's to-do list, tune motor gains with `solarian tune-arm`, and judge a change with `compare=`. Use when a policy wiggles, lags, overshoots, succeeds less than expected, or before trusting a new arm, checkpoint or setting.
---

# Analyze a policy on this robot

Docs: `solarian docs show policy_readiness`. Flags: `solarian analyze-policy --help`, `solarian tune-arm --help`.

## 1. The check block

`analyze-policy` reads a `check:` block from the policy's skill config. Its tools must be entries of the controller's `tools` in `{{ package }}/controller.py`: `tool` runs the policy and is started with `config=<this file>`; `start_tool`, `view_tool` and `rest_tool` move the arm and are started with the file's `arm` and `gripper`. Every run ends at `rest_tool` (default `ground`) with the arm's and gripper's torque cut, so it must be a pose where the arm rests on its own: check it with the user before the first run.

```yaml
# conf/skills/<policy>.yaml
check:
  tool: cup_arrange          # runs this policy
  start_tool: home           # where each trial starts
  view_tool: home            # where the wrist camera sees the result
  rest_tool: ground          # where the arm rests, torque off, after the run
  trials: 5
  trial_s: 60
  object: the espresso cup and saucer
  success: >-
    Is the espresso cup standing upright on the saucer, with its handle pointing to the left of the image?
```

Ask the user for the success question and the object: they decide what counts as done. The vision model is `agent.monitor` in `conf/controller.yaml`; without one the user judges each trial.

## 2. Run it

The robot, the relay and the policy server must be up, and the user resets the scene before each trial, so the user runs it, not you:

```bash
solarian analyze-policy skill=<policy>                       # all three stages
solarian analyze-policy skill=<policy> stages=preflight      # no motion: safe to run yourself
```

## 3. Read the report

`reports/analyze-policy/<policy>/<time>/summary.md` starts with **What to do**, most fundamental first. Act on it in that order:

- a preflight FIX names a calibration command (`calibrate-arm`, `calibrate-gripper`, `calibrate-camera-latency`);
- late ticks come first: the arm's tick work is longer or less even than its period, so the other marks are measured on an uneven loop. Lowering `frequency` alone does not help while the work still exceeds the period. The report's Arm tick work section names the phase that dominates (actions, IK solve, joint write, joint read); take load off that first;
- a failing shape, tip ratio or rest jitter means the arm rings: `solarian tune-arm tune=true` on the robot host, which writes `motor_params` into `conf/modules/<arm>.yaml`;
- tracking passes but the policy run fails shape or chunk disagreement: the policy changes its mind between chunks, which no gain fixes;
- observation age over 500 ms: shorten the inference (the report splits it into encode, transport and model).

If the summary lists episodes as not analysed, the robot's recordings are on another host: `solarian analyze-policy report=<folder>` there. `solarian analyze-episode session=<folder> episode=N arm=<arm>` gives the same analysis for any recorded episode.

## 4. Judge a change

Change one thing, run the report again, and compare:

```bash
solarian analyze-policy 'compare=[<before folder>,<after folder>]'
```

Five trials give a wide interval on the success rate; weigh the motion metrics (shape, jerk, chunk disagreement) as much as the count.

## Check it

```bash
solarian analyze-policy --help
solarian analyze-policy skill=<policy> stages=preflight
```

The preflight prints one line per finding and fails on a skill config with no `check:` block.
