"""Test how cleanly an arm follows policy-shaped chunks, and tune its motor gains until it does.

A policy that predicts a chunk every second asks the arm to splice onto a new
path every second, from a plan that is already 600 ms stale. A motor whose
position loop is too stiff for its load rings on each of those splices, and
the policy, seeing the ring, chases it: the wiggle. Vendor gains are tuned for
a motor on a bench, not for a shoulder carrying a forearm.

This drives the module directly, on the robot host, the way ``calibrate-arm``
does: no relay, no policy, so what it measures is the arm alone.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from solarian.analysis.chunks import SyntheticChunks, TrackingPath
from solarian.analysis.limits import SHAPE
from solarian.analysis.tracking import drive_module, failed, score_tracking, tracking_cost
from solarian.cli import BaseCommand, CommandRegistry
from solarian.cli.base import listed
from solarian.cli.commands._calibration import (
    SETTLE_S,
    cfg_float,
    free_drive_pose,
    module_running,
    pick_module,
    run_control_loop,
)
from solarian.core.arm_module import ArmModule
from solarian.core.module_yaml import module_yaml_path, patch_actuator_fields

#: How far (m) the model may land from a path pose before the path is shrunk:
#: an arm asked past its reach would be scored on the clipping, not the tracking.
_REACH_TOL_M = 0.003
_PARK_SPEED = 0.5
#: How far (rad) any joint may be from the tuning pose once the arm returns to it.
_RETURN_TOL_RAD = 0.05


def _tuning_grid(module: ArmModule, joints: list[str]) -> tuple:
    grids = {type(module.actuators[j]).bus_class.tuning_grid for j in joints}
    if len(grids) != 1:
        raise SystemExit(f"Joints {joints} sit on buses with different gains; tune them one bus at a time.")
    return grids.pop()


def _reachable_path(module: ArmModule, center: np.ndarray) -> TrackingPath | None:
    """The tracking path around *center*, shrunk until the model can follow all of it."""
    for scale in (1.0, 0.75, 0.5):
        path = TrackingPath(center, size_m=tuple(np.array([0.06, 0.04, 0.03]) * scale))
        poses = path.poses(np.arange(0.0, path.duration, 0.25))
        if all(np.linalg.norm(module.reachable_pose(p)[0][:3] - p[:3]) < _REACH_TOL_M for p in poses):
            if scale < 1.0:
                print(f"Shrunk the path to {scale:.0%} of its size so the arm can reach all of it here.")
            return path
    return None


def _move_joints(module: ArmModule, q: list[float]) -> None:
    module.moveJ(q, speed=_PARK_SPEED)
    run_control_loop(module, module.last_waypoint_time - time.monotonic() + SETTLE_S)


def _park(module: ArmModule, release: str) -> bool:
    """Move to the arm's rest pose, where it can go limp; for an arm with none, wait for a hand on it.

    Returns whether the arm parked itself.
    """
    rest = module.rest_joints()
    if rest is None:
        input(f"{release} Support the arm, then press Enter...")
        return False
    _move_joints(module, [rest[name] for name in module.read_joints()])
    return True


def _apply_gains(module: ArmModule, gains: dict[str, dict], q_center: list[float]) -> None:
    """Put *gains* into force: park, torque off, bring the module up again, return.

    The bring-up writes each actuator's ``motor_params``. Re-running it rather
    than writing registers here is what keeps the order right on every arm:
    each one already knows which of its writes only take with the motors
    disabled, and how to enable holding.
    """
    parked = _park(module, "The motors will be released to take new gains.")
    for name, params in gains.items():
        module.actuators[name].cfg.motor_params = params
    module.disable_torque()
    module.initialize_hardware()
    # A start_relaxed arm comes up limp; on the robot its next motion action
    # energises it, but this drives the module directly.
    if module.relaxed:
        module.energise()
    time.sleep(SETTLE_S)
    if not parked:
        input("Gains written. Let go of the arm, then press Enter...")
    _move_joints(module, q_center)
    off = max(abs(q - c) for q, c in zip(module.read_joints().values(), q_center))
    if off > _RETURN_TOL_RAD:
        raise RuntimeError(
            f"The arm is {off:.2f} rad from where it tunes after taking new gains, "
            "so it is not following; stopping rather than scoring a run it did not move in."
        )


def _run(module: ArmModule, path: TrackingPath, cfg) -> tuple:
    source = SyntheticChunks(
        path,
        disagreement_mm=cfg_float(cfg, "disagreement", 25.0),
        seed=int(cfg_float(cfg, "seed", 0)),
    )
    latency = float(module.cfg.action_latency or 0.05)
    trace, t_start = drive_module(module, source, latency=latency)
    scored = score_tracking(trace, path, t_start, fk=module.forward_kinematics)
    return trace, t_start, scored


def _print(label: str, scored: dict, arm: str) -> None:
    moving = scored["moving"]
    worst = moving.get("worst_joint", "-")
    delay = moving["joints"].get(worst, {}).get("delay_ms", float("nan"))
    print(f"\n--- {label}: worst joint {worst}, delay {delay:.0f} ms, cost {tracking_cost(scored):.2f}")
    for c in scored["checks"]:
        print("  " + c.line())
        if not c.passed:
            print("      fix: " + c.limit.fix.format(arm=arm, joint=worst))


@CommandRegistry.register("tune-arm", "robot")
class TuneArmCommand(BaseCommand):
    category = "Robot"
    help = "Test how cleanly an arm follows policy-shaped chunks, and tune its motor gains until it does."
    description = """
    Pick an arm module and place it where the task works. The arm then follows
    about 25 s of chunks shaped like a UMI policy's: a new 16-step plan every
    second, anchored 600 ms in the past, each 25 mm off the last. The path
    holds still, sweeps a lifted figure-eight with a wrist twist, then dashes
    between four corners and stops at each.

    It is scored against the marks analyze-policy uses: ringing on the worst
    joint (shape, at most 0.7), tool-tip motion over commanded (at most 2.5),
    and jitter at rest (at most 0.1 deg). That is all it does without tune.

    With tune=true it sweeps the gains the motors' bus declares (Robstride:
    spd_kp 8, then loc_kp 30, 20, 15; Feetech: P then D) on the joints
    that failed, or on the worst one if none did. Each key is swept with the
    earlier ones held at their best. Between candidates the arm parks at its
    rest pose (or you hold it), the motors take the new gains with torque off,
    and the arm returns. The candidate with the lowest shape, plus penalties
    for lag and for a tip that moves faster than commanded, is written to each
    joint's motor_params in conf/modules/<arm>.yaml.

    A report with the plots of every run is written under reports/tune-arm/.
    """
    params = {
        "tune": "Sweep the bus's gains and write the best (default: false, test only).",
        "joints": "A list of joints to tune (default: those that fail, else the worst).",
        "disagreement": "Average chunk-to-chunk disagreement in mm (default: 25).",
        "seed": "Seed of the chunk offsets, so runs compare like for like (default: 0).",
    }
    examples = (
        "solarian tune-arm",
        "solarian tune-arm tune=true",
        "solarian tune-arm tune=true 'joints=[shoulder_lift,elbow_flex]'",
    )

    def handle(self, cfg) -> None:
        module = pick_module("arm", base_cls=ArmModule)
        if module is None:
            return
        tune = bool(OmegaConf.select(cfg, "tune") or False)
        out_dir = Path("reports") / "tune-arm" / module.name / datetime.now().strftime("%Y-%m-%d_%H_%M_%S")
        runs: list[tuple[str, dict, object, float, dict]] = []

        with module_running(
            module,
            "The arm will follow about 25 s of policy-shaped chunks around where you place it"
            + (", once per gain candidate, parking between candidates." if tune else ".")
            + "\nKeep the volume clear and a hand on the power.",
        ):
            center = free_drive_pose(
                module, "Move the arm to the middle of where the task works, about 10 cm clear of everything."
            )
            q_center = list(module.read_joints().values())
            path = _reachable_path(module, center)
            if path is None:
                print("The arm cannot follow even a half-size path from here. Place it nearer the middle of its reach.")
            else:
                gains = {name: dict(module.actuators[name].cfg.motor_params) for name in module.read_joints()}
                trace, t_start, scored = _run(module, path, cfg)
                runs.append(("current gains", {}, trace, t_start, scored))
                _print("current gains", scored, module.name)

                if tune:
                    best = self._sweep(module, path, cfg, q_center, gains, scored, runs)
                    if best is not None:
                        self._write(module, gains, best)
            # Leaving module_running releases torque, which drops an arm held
            # anywhere but on its stops.
            _park(module, "Torque will be released.")

        if path is not None:
            self._report(module, out_dir, path, runs)

    def _sweep(self, module, path, cfg, q_center, gains, baseline, runs) -> dict[str, dict] | None:
        names = OmegaConf.select(cfg, "joints")
        if names:
            joints = listed(names)
        else:
            moving = baseline["moving"]["joints"]
            joints = [j for j, m in moving.items() if m["shape"] > SHAPE.most]
            joints = joints or [baseline["moving"].get("worst_joint")]
        joints = [j for j in joints if j]
        if not joints:
            print("No joint moved enough to tune.")
            return None
        grid = _tuning_grid(module, joints)
        if not grid:
            print(f"The bus of {joints} declares no tuning_grid; nothing to sweep.")
            return None
        print(f"\nTuning {', '.join(joints)}.")

        best_cost, best = tracking_cost(baseline), {}
        held: dict[str, float] = {}
        tried = {json.dumps({j: gains[j] for j in joints}, sort_keys=True)}
        for key, values in grid:
            for value in values:
                trial = {**held, key: value}
                label = ", ".join(f"{k} {v:g}" for k, v in trial.items())
                candidate = {j: {**gains[j], **trial} for j in joints}
                if json.dumps(candidate, sort_keys=True) in tried:
                    continue
                tried.add(json.dumps(candidate, sort_keys=True))
                _apply_gains(module, candidate, q_center)
                trace, t_start, scored = _run(module, path, cfg)
                runs.append((label, trial, trace, t_start, scored))
                _print(label, scored, module.name)
                cost = tracking_cost(scored)
                if cost < best_cost:
                    best_cost, best = cost, trial
            if key in best:
                held[key] = best[key]
        _apply_gains(module, {j: {**gains[j], **best} for j in joints}, q_center)
        if not best:
            print("\nNo candidate beat the current gains; nothing written.")
            return None
        print(f"\nBest: {', '.join(f'{k} {v:g}' for k, v in best.items())} (cost {best_cost:.2f}).")
        return {j: {**gains[j], **best} for j in joints}

    def _write(self, module, gains: dict, best: dict[str, dict]) -> None:
        yaml_path = module_yaml_path(module.name)
        if yaml_path is None:
            print(f"{module.name} has no yaml; the gains are in force until the robot restarts.")
            return
        patch_actuator_fields(yaml_path, {j: {"motor_params": params} for j, params in best.items()})
        for j, params in best.items():
            print(f"  wrote {j}.motor_params: {params} to {yaml_path}")

    def _report(self, module, out_dir: Path, path: TrackingPath, runs) -> None:
        from solarian.analysis.plots import arm_sections, html_page, section_html, summary_html

        out_dir.mkdir(parents=True, exist_ok=True)
        metrics = {label: {k: v for k, v in scored.items() if k != "checks"} for label, _, _, _, scored in runs}
        for label, _, _, _, scored in runs:
            metrics[label]["checks"] = [
                {"what": c.limit.what, "value": c.value, "most": c.limit.most, "passed": c.passed}
                for c in scored["checks"]
            ]
            metrics[label]["cost"] = tracking_cost(scored)
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))

        lines = [f"# tune-arm {module.name}", "", "| run | worst joint | shape | delay ms | tip ratio | rest deg | cost | passes |",
                 "|---|---|---|---|---|---|---|---|"]
        for label, _, _, _, scored in runs:
            moving = scored["moving"]
            worst = moving.get("worst_joint", "-")
            lines.append(
                f"| {label} | {worst} | {moving.get('worst_shape', float('nan')):.2f} "
                f"| {moving['joints'].get(worst, {}).get('delay_ms', float('nan')):.0f} "
                f"| {moving.get('tip', {}).get('ratio', float('nan')):.2f} | {scored['rest_jitter_deg']:.3f} "
                f"| {tracking_cost(scored):.2f} | {'yes' if not failed(scored) else 'no'} |"
            )
        (out_dir / "summary.md").write_text("\n".join(lines) + "\n")

        parts = [summary_html("\n".join(lines))]
        for label, _, trace, t_start, _ in runs:
            window = trace.between(t_start + path.rest_s, t_start + path.duration)
            parts.append(f"<h2>{label}</h2>")
            parts.extend(section_html(section) for section in arm_sections(
                window, fk=module.forward_kinematics, label=label, max_joint_speed=module.cfg.max_joint_speed))
        (out_dir / "report.html").write_text(html_page(f"tune-arm {module.name}", parts), encoding="utf-8")
        print(f"\nReport: {out_dir / 'summary.md'} and {out_dir / 'report.html'}")
