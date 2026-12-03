"""Check an arm, gripper, camera and policy together, and report what to fix.

Runs on the controller host, with the robot, the relay and the policy server
up. Three stages, each optional:

- **preflight** reads the configuration and moves nothing: the calibrations
  the policy depends on, clock sync, whether the policy server answers.
- **tracking** sends UMI-shaped synthetic chunks (``TrackingSkill``) from
  where the policy itself runs, while the robot records, so the link and the
  robot's scheduling are part of what is measured.
- **benchmark** runs the policy for N trials. Before each you reset the
  scene; after each the arm moves to where its wrist camera sees the result,
  and a vision model judges it.

Every episode is recorded on the robot, with its traces, and filed in the
report's ``run.json``. The motion analysis reads those recordings, so it runs
wherever they are: here when the robot's ``recordings/`` is visible, or on
the robot host with ``report=<folder>``.
"""

from __future__ import annotations

import logging
import socket
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
from omegaconf import OmegaConf

from solarian.analysis.report import EpisodeRef, Run, build_report, compare, preflight_lines, summary_lines
from solarian.cli import BaseCommand, CommandRegistry
from solarian.cli.base import listed
from solarian.utils import StatusBoard, get_class, setup_process_logging

logger = logging.getLogger(__name__)

STAGES = ("preflight", "tracking", "benchmark")
#: Seconds a tool that moves the arm (home, the view pose) may take.
_MOVE_TIMEOUT_S = 30.0
#: Seconds for the robot to open or seal an episode.
_RECORD_TIMEOUT_S = 10.0
#: Round trip to the relay above which the clock offset is not trusted to a
#: few milliseconds, and chunk timestamps with it.
_CLOCK_RTT_S = 0.01


def load_skill_spec(skill: str) -> tuple[dict, dict]:
    """The skill's resolved yaml and its ``check:`` block."""
    import yaml

    from solarian.core.conf_paths import skill_config_path
    from solarian.utils.configs import resolve_with_deployment

    path = skill_config_path(skill if skill.endswith(".yaml") else f"{skill}.yaml")
    if not path.is_file():
        raise SystemExit(f"No skill config at {path}.")
    spec = resolve_with_deployment(yaml.safe_load(path.read_text()) or {}, source=path)
    check = spec.get("check")
    if not check or "tool" not in check:
        raise SystemExit(
            f"{path} has no check: block naming the controller tool that runs it; "
            "see `solarian docs show policy_readiness`."
        )
    return spec, check


def _module_field(module: str, key: str):
    """A module yaml field as plain data, or None.

    A block comes back unresolved: its device paths name the robot host's
    deployment, which this host need not have.
    """
    from solarian.core.module_yaml import module_yaml_path
    from solarian.utils.configs import load_yaml

    path = module_yaml_path(module)
    if path is None:
        return None
    value = OmegaConf.select(load_yaml(path), key)
    return OmegaConf.to_container(value, resolve=False) if OmegaConf.is_config(value) else value


def _reachable(url: str) -> bool:
    parsed = urlparse(url)
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        with socket.create_connection((parsed.hostname, port), timeout=2.0):
            return True
    except OSError:
        return False


def preflight(skill: str, spec: dict) -> list[dict]:
    """What the policy depends on that a config file can show, each with the command that fixes it.

    ``ok`` is None for a note: a fact worth reading next to the results
    that is not wrong by itself.
    """
    from solarian.core import clock_sync

    findings: list[dict] = []

    def need(module: str, key: str, fix: str) -> None:
        value = _module_field(module, key)
        present = value is not None and not (isinstance(value, (int, float)) and value <= 0)
        findings.append({"ok": present, "what": f"{module}.{key}", "value": value if present else "not set", "fix": fix})

    arm, gripper, camera = spec["arm"], spec.get("gripper"), spec.get("camera")
    actuators = _module_field(arm, "actuators") or {}
    uncalibrated = [n for n, a in actuators.items() if "real_range_min" not in a or "real_range_max" not in a]
    findings.append({
        "ok": not uncalibrated, "what": f"{arm} joint ranges",
        "value": f"missing on {', '.join(uncalibrated)}" if uncalibrated else "calibrated",
        "fix": "Calibrate the arm's joints: `solarian calibrate` on the robot host",
    })
    need(arm, "action_latency", "Measure the arm's latencies: `solarian calibrate-arm` on the robot host")
    need(arm, "receive_latency", "Measure the arm's latencies: `solarian calibrate-arm` on the robot host")
    need(arm, "max_speed", "Measure the arm's speed limits: `solarian calibrate-arm` on the robot host, mode speed")
    need(arm, "max_joint_speed", "Measure the arm's speed limits: `solarian calibrate-arm` on the robot host, mode speed")
    gains = [
        f"{n} ({', '.join(f'{k} {v}' for k, v in a['motor_params'].items())})"
        for n, a in actuators.items() if a.get("motor_params")
    ]
    findings.append({"ok": None, "what": f"{arm} motor_params",
                     "value": "; ".join(gains) or "none: the vendor gains", "fix": ""})
    if gripper:
        need(gripper, "action_latency", "Measure the gripper's latencies: `solarian calibrate-gripper` on the robot host")
        need(gripper, "receive_latency", "Measure the gripper's latencies: `solarian calibrate-gripper` on the robot host")
    if camera:
        need(camera, "receive_latency", "Measure the camera's latency: `solarian calibrate-camera-latency` on the robot host")

    synced = clock_sync.is_synced()
    findings.append({
        "ok": synced and clock_sync.get_rtt() < _CLOCK_RTT_S, "what": "Clock sync with the relay",
        "value": (f"offset {clock_sync.get_offset() * 1000:.1f} ms, round trip {clock_sync.get_rtt() * 1000:.1f} ms"
                  if synced else "not synced"),
        "fix": "Sync the clocks (`solarian sync-clock`) over a wired or less loaded link",
    })
    url = spec.get("policy_server_url")
    if url:
        findings.append({"ok": _reachable(str(url)), "what": "Policy server", "value": str(url),
                         "fix": f"Start the policy server: `solarian run-service {skill}`"})
    frequency, steps = spec.get("frequency"), spec.get("steps_per_inference")
    if frequency and steps:
        findings.append({"ok": None, "what": "Inference period", "value": f"{steps / frequency:.2f} s", "fix": ""})
    return findings


def _arm_fk(arm: str):
    """The arm's forward kinematics, off the robot class.

    Off the robot host the model may not build (no MuJoCo, no meshes); the
    report then goes without tool-tip metrics rather than failing.
    """
    from solarian.conf import settings

    module = getattr(get_class(settings.ROBOT_CLASS), arm, None)
    if module is None:
        logger.warning("No tool-tip metrics: the robot class has no module %r", arm)
        return None
    failed = False

    def fk(q: np.ndarray) -> np.ndarray:
        nonlocal failed
        if not failed:
            try:
                return module.forward_kinematics(q)
            except Exception as exc:
                failed = True
                logger.warning("No tool-tip metrics: %s", exc)
        return np.full((len(q), 6), np.nan)

    return fk


def write_report(out_dir: Path, recordings: Path, arm: str) -> None:
    """Build the report in *out_dir* from its run.json and print its summary."""
    metrics = build_report(out_dir, recordings, fk=_arm_fk(arm))
    print("\n" + "\n".join(summary_lines(metrics, recordings)))
    print(f"\nReport: {out_dir / 'summary.md'} and {out_dir / 'report.html'}")


def _ask(prompt: str) -> str:
    """A line from the operator, with the status board out of the way of the prompt."""
    StatusBoard.stop()
    try:
        return input(prompt).strip().lower()
    finally:
        StatusBoard.start_ui()


class _Session:
    """The schedule ``analyze-policy`` runs alongside the controller's own loop."""

    def __init__(self, controller, skill: str, spec: dict, check: dict, stages: list[str], cfg, out_dir: Path, run: Run):
        self.c = controller
        self.skill = skill
        self.spec = spec
        self.check = check
        self.stages = stages
        self.cfg = cfg
        self.out_dir = out_dir
        self.run = run
        self.modules = {k: spec[k] for k in ("arm", "gripper") if spec.get(k)}
        self.session_name = f"analyze-policy_{skill}"

    def __call__(self) -> None:
        if "preflight" in self.stages:
            self.run.preflight = preflight(self.skill, self.spec)
            self.run.save(self.out_dir)
            print("\n".join(["", "Preflight:", *preflight_lines(self.run.preflight)]))
        if not {"tracking", "benchmark"} & set(self.stages):
            return
        self._stop_other_skills()
        try:
            self._wait_for_robot_recording()
            if "tracking" in self.stages:
                self._tracking()
            if "benchmark" in self.stages:
                self._benchmark()
        finally:
            if self.c.running:
                self._park()

    def _on_control(self, fn):
        return self.c.call_on_control_thread(fn).result(timeout=10.0)

    def _wait_until(self, condition, timeout_s: float) -> bool:
        deadline = time.monotonic() + timeout_s
        while self.c.running and not condition():
            if time.monotonic() > deadline:
                return False
            time.sleep(0.05)
        return self.c.running

    def _stop_other_skills(self) -> None:
        """Stop what the project started on its own, such as teleop from ``on_start``.

        Left running, it keeps commanding an arm through the run: a key or the
        leader arm moves it mid-trial, and its IK loads the robot host the
        tested arm shares.
        """
        names = self._on_control(lambda: list(self.c.running_skills))
        for name in names:
            self._on_control(lambda name=name: self.c.stop_skill(name, reason="analyze-policy needs the robot"))
        self._wait_until(lambda: not any(self.c.skill_active(n) for n in names), _MOVE_TIMEOUT_S)

    def _wait_for_robot_recording(self) -> None:
        self._on_control(lambda: self.c.set_recording_targets(controller=False, robot=True))
        if not self._wait_until(lambda: self.c.robot_recording["enabled"], 5.0):
            raise RuntimeError("The robot is not recording: either it never reported in, "
                               "or conf/robot.yaml sets recording.enabled: false")

    def _move(self, tool: str) -> None:
        name = self._on_control(lambda: self.c.start_tool(tool, **self.modules))
        if not self._wait_until(lambda: not self.c.skill_active(name), _MOVE_TIMEOUT_S):
            self._on_control(lambda: self.c.stop_skill(name, reason="analyze-policy: move timed out"))

    def _park(self) -> None:
        """Leave the arm where it rests with its torque cut, so its motors do not heat while idle."""
        tool = self.check.get("rest_tool", "ground")
        print(f"\nParking {self.spec['arm']} with {tool} and cutting its torque.")
        self._move(tool)
        self._on_control(lambda: self.c.relax(*self.modules.values()))

    def _recorded(self, kind: str, trial: int, task: str, body) -> EpisodeRef:
        """Run *body* inside one robot episode, and say which episode it was.

        Only the policy's camera is encoded: every other encoder competes with
        the arm's loop for the robot host, and the arm would be measured
        slower than it runs.
        """
        camera = self.spec.get("camera")
        self.c.start_recording(task, session=self.session_name, cameras=[camera] if camera else None)
        if not self._wait_until(lambda: self.c.robot_recording["active"], _RECORD_TIMEOUT_S):
            raise RuntimeError("The robot did not open an episode")
        rec = self.c.robot_recording
        ref = EpisodeRef(kind=kind, session=rec["session"], episode=int(rec["episode"]),
                         robot_dir=rec.get("robot_dir"), trial=trial)
        t0 = time.monotonic()
        try:
            body()
        finally:
            ref.duration_s = time.monotonic() - t0
            self.c.stop_recording()
            self._wait_until(lambda: not self.c.robot_recording["active"], _RECORD_TIMEOUT_S)
        return ref

    def _run_skill(self, build, timeout_s: float) -> None:
        name = self._on_control(lambda: self.c.start_skill(build()))
        if not self._wait_until(lambda: not self.c.skill_active(name), timeout_s):
            self._on_control(lambda: self.c.stop_skill(name, reason="analyze-policy: trial time is up"))
            self._wait_until(lambda: not self.c.skill_active(name), 5.0)

    def _tracking(self) -> None:
        from solarian.analysis.tracking import TrackingSkill
        from solarian.core.module_yaml import read_module_field

        arm = self.spec["arm"]
        print(f"\nTracking test: {arm} follows about 25 s of synthetic chunks around its start pose.")
        self._move(self.check.get("start_tool", "home"))
        params = {
            "arm": arm,
            "action_latency": read_module_field(arm, "action_latency", 0.05),
            "disagreement_mm": float(OmegaConf.select(self.cfg, "disagreement") or 25.0),
            "seed": int(OmegaConf.select(self.cfg, "seed") or 0),
        }
        place = self.spec.get("execution_place", "controller")
        ref = self._recorded("tracking", 0, f"analyze-policy {self.skill}: tracking", lambda: self._run_skill(
            lambda: TrackingSkill(params=params, execution_place=place), 60.0))
        self.run.episodes.append(ref)
        self.run.save(self.out_dir)

    def _benchmark(self) -> None:
        trials = int(OmegaConf.select(self.cfg, "trials") or self.check.get("trials", 5))
        trial_s = float(self.check.get("trial_s", 60.0))
        start_tool = self.check.get("start_tool", "home")
        view_tool = self.check.get("view_tool", start_tool)
        question = self.check.get("success")
        agent = self.c.cfg.agent
        monitor_cfg = agent.monitor if agent is not None else None
        by_operator = bool(OmegaConf.select(self.cfg, "confirm")) or monitor_cfg is None or not question
        config = f"{self.skill}.yaml"
        for trial in range(1, trials + 1):
            if not self.c.running:
                return
            answer = _ask(f"\nTrial {trial} of {trials}: reset the scene ({self.check.get('object', 'the task')}), "
                          "then press Enter. s skips this trial, q stops. ")
            if answer == "q":
                return
            if answer == "s":
                continue
            self._move(start_tool)
            ref = self._recorded("trial", trial, f"analyze-policy {self.skill}: trial {trial}", lambda: self._run_skill(
                lambda: self.c.tools[self.check["tool"]].build(config=config), trial_s))
            self._move(view_tool)
            time.sleep(1.0)
            frame = self._wrist_frame()
            if frame is not None:
                from solarian.core.ai.agent.vision import encode_jpeg

                ref.image = f"trial_{trial}.jpg"
                (self.out_dir / ref.image).write_bytes(encode_jpeg(np.ascontiguousarray(frame.data)))
            if frame is not None and monitor_cfg is not None and question:
                ref.p_success = _verdict(monitor_cfg, frame, question, self.skill)
                if ref.p_success is not None:
                    ref.success = ref.p_success >= 0.5
            if by_operator or ref.success is None:
                ref = self._operator_verdict(ref)
            print(f"Trial {trial}: {'success' if ref.success else 'failure' if ref.success is False else 'no verdict'}"
                  + (f" (p {ref.p_success:.2f})" if ref.p_success is not None else ""))
            self.run.episodes.append(ref)
            self.run.save(self.out_dir)

    def _operator_verdict(self, ref: EpisodeRef) -> EpisodeRef:
        model = "" if ref.success is None else f" The model says {'success' if ref.success else 'failure'}."
        answer = _ask(f"Did trial {ref.trial} succeed?{model} [y/n, Enter keeps the model's] ")
        if answer in ("y", "n"):
            ref.success, ref.by_operator = answer == "y", True
        return ref

    def _wrist_frame(self):
        camera = self.spec.get("camera")
        if not camera:
            return None
        images, _ = self.c.agent_inputs()
        return next((im for im in images if im.label.startswith(f"{camera}/")), None)


def _verdict(monitor_cfg, frame, question: str, skill: str) -> float | None:
    """The vision model's probability that *question* holds in *frame*; None if it would not say."""
    from solarian.core.ai.agent.model import ImagePart
    from solarian.core.ai.agent.monitor import MonitorEvidence, MonitorQuestion, make_monitor
    from solarian.core.ai.agent.vision import make_view

    view = make_view(frame, max_side=monitor_cfg.image_max_side, grid=False, overlays=False)
    evidence = MonitorEvidence(
        context=f"Task: {skill}. The robot has finished the task and moved its arm so the wrist camera sees the result.",
        reference=[],
        frames=[ImagePart(jpeg=view.jpeg, label=frame.label)],
        data={},
        cache_key=f"analyze-policy-{skill}",
    )
    try:
        answers, _ = make_monitor(monitor_cfg).assess(evidence, [MonitorQuestion(name="success", instructions=question)])
    except Exception:
        logger.exception("The vision model could not judge the trial")
        return None
    answer = answers[0] if answers else None
    return None if answer is None or answer.refused else answer.probability


@CommandRegistry.register("analyze-policy", "controller")
class AnalyzePolicyCommand(BaseCommand):
    category = "Controller"
    help = "Check an arm, gripper, camera and policy together, and report what to fix."
    description = """
    Runs on the controller host with the robot, the relay and the policy server
    up. The skill's conf/skills yaml needs a check: block naming the controller
    tool that runs it, the tools that move the arm to where a trial starts and to
    where the wrist camera sees the result, and the vision model's success
    question. Every run ends with the arm at rest_tool (default ground) and its
    torque cut.

    preflight reads the configuration: calibrations, latencies, speed limits,
    clock sync, whether the policy server answers. tracking sends about 25 s of
    synthetic UMI-shaped chunks from where the policy runs, and scores how the
    arm follows them. benchmark runs the policy for N trials: you reset the scene
    before each, the arm moves to its view pose after, and the vision model from
    the controller's agent.monitor judges the wrist frame (or you do, with
    confirm=true or no monitor configured).

    Each episode is recorded on the robot with its traces. The report goes to
    reports/analyze-policy/<skill>/<time>/: summary.md with what to do,
    report.html with the plots, metrics.json. Its motion analysis reads the
    robot's recordings: when they are not on this host, run
    `solarian analyze-policy report=<folder>` where they are.
    compare=[<before>,<after>] lines two reports up, to judge one change.
    """
    params = {
        "skill": "The policy's conf/skills file, without .yaml.",
        "stages": "A list of stages: preflight, tracking, benchmark (default: all three).",
        "trials": "Benchmark trials (default: the check block's trials, else 5).",
        "confirm": "Ask you to confirm or override each verdict (default: false).",
        "disagreement": "Tracking test: average chunk-to-chunk disagreement in mm (default: 25).",
        "seed": "Tracking test: seed of the chunk offsets (default: 0).",
        "recordings": "Where the robot's sessions are on this host (default: recordings/robot).",
        "report": "Rebuild the report in this folder from its run.json; needs no robot.",
        "compare": "Two report folders, [before,after]: how the headline metrics moved.",
    }
    examples = (
        "solarian analyze-policy skill=cup_arrange_left_arm",
        "solarian analyze-policy skill=cup_arrange_left_arm 'stages=[preflight,tracking]'",
        "solarian analyze-policy report=<report folder>",
        "solarian analyze-policy 'compare=[<before folder>,<after folder>]'",
    )

    def handle(self, cfg) -> None:
        from solarian.conf import settings
        from solarian.core.conf_paths import project_path
        from solarian.core.configs import ControllerConfig
        from solarian.utils.configs import parse_with_friendly_errors

        recordings = project_path(OmegaConf.select(cfg, "recordings") or "recordings/robot")
        if OmegaConf.select(cfg, "compare"):
            self._compare(listed(OmegaConf.select(cfg, "compare")))
            return
        if OmegaConf.select(cfg, "report"):
            out_dir = Path(str(OmegaConf.select(cfg, "report")))
            write_report(out_dir, recordings, Run.load(out_dir).arm)
            return
        skill = OmegaConf.select(cfg, "skill")
        if not skill:
            raise SystemExit("Name the policy: solarian analyze-policy skill=<its conf/skills file>")
        skill = str(skill).removesuffix(".yaml")
        spec, check = load_skill_spec(skill)
        stages = listed(OmegaConf.select(cfg, "stages") or STAGES)
        unknown = set(stages) - set(STAGES)
        if unknown:
            raise SystemExit(f"Unknown stages {sorted(unknown)}; choose from {', '.join(STAGES)}.")
        out_dir = project_path("reports") / "analyze-policy" / skill / datetime.now().strftime("%Y-%m-%d_%H_%M_%S")
        run = Run(skill=skill, arm=spec["arm"], gripper=spec.get("gripper"),
                  gripper_field=str(check.get("gripper_field", spec.get("gripper_action_field", "gripper"))),
                  object=str(check.get("object", "")))
        run.save(out_dir)

        log_level = getattr(logging, getattr(settings, "LOG_LEVEL", "INFO"), logging.INFO)
        setup_process_logging(level=log_level, logger_name=None)
        controller_cfg = parse_with_friendly_errors(ControllerConfig, OmegaConf.to_container(cfg))
        # The session brackets its own episodes.
        controller_cfg.record = False
        controller = get_class(settings.CONTROLLER_CLASS)(controller_cfg)
        try:
            controller.connect()
            controller.initialize()
            controller.start(session=_Session(controller, skill, spec, check, stages, cfg, out_dir, run))
        except KeyboardInterrupt:
            StatusBoard.stop()
        finally:
            controller.disconnect()
            StatusBoard.stop()
        write_report(out_dir, recordings, run.arm)

    def _compare(self, folders: list[str]) -> None:
        import json

        from solarian.analysis.report import METRICS_FILE

        dirs = [Path(p) for p in folders]
        if len(dirs) != 2:
            raise SystemExit("compare takes two report folders: 'compare=[<before>,<after>]'")
        before, after = (json.loads((d / METRICS_FILE).read_text()) for d in dirs)
        lines = compare(before, after)
        (dirs[1] / "compare.md").write_text(f"# {dirs[1].name} against {dirs[0].name}\n\n" + "\n".join(lines) + "\n")
        print("\n".join(lines))
