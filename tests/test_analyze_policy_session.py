"""analyze-policy's schedule against a fake controller: what runs, in what order, and what is filed."""

from __future__ import annotations

import json
from concurrent.futures import Future
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

import solarian.cli.commands.analyze_policy as analyze_policy
from solarian.analysis.report import Run


class _Tool:
    def __init__(self, name, log):
        self.name, self.log = name, log

    def build(self, **params):
        return SimpleNamespace(tool=self.name, params=params)


class _Controller:
    def __init__(self):
        self.running = True
        self.log: list = []
        self.tools = {"cup_arrange": _Tool("cup_arrange", self.log)}
        self.robot_recording = {"enabled": True, "active": False, "episode": 3, "session": "0007_s", "robot_dir": "R"}
        #: What the project's on_start left running.
        self.running_skills = {"teleop": object()}

    def call_on_control_thread(self, fn):
        future = Future()
        future.set_result(fn())
        return future

    def set_recording_targets(self, controller=None, robot=None):
        self.log.append(("targets", controller, robot))

    def start_tool(self, name, **params):
        self.log.append(("tool", name, params))
        return name

    def start_skill(self, skill):
        self.log.append(("skill", getattr(skill, "tool", type(skill).__name__), skill.params))
        return "policy"

    def skill_active(self, name):
        return False

    def stop_skill(self, name, reason=""):
        self.log.append(("stop", name))
        self.running_skills.pop(name, None)

    def start_recording(self, task, session=None, cameras=None):
        self.log.append(("record", task, cameras))
        self.robot_recording["active"] = True

    def stop_recording(self):
        self.log.append(("seal",))
        self.robot_recording["active"] = False
        self.robot_recording["episode"] += 1

    def relax(self, *modules):
        self.log.append(("relax", modules))

    def relax(self, *modules):
        self.log.append(("relax", modules))


SPEC = {"arm": "right_arm", "gripper": "right_gripper", "camera": "right_wrist_camera", "execution_place": "server"}
CHECK = {"tool": "cup_arrange", "start_tool": "home", "trials": 2, "object": "cup"}
MODULES = {"arm": "right_arm", "gripper": "right_gripper"}
PARK = [("tool", "ground", MODULES), ("relax", ("right_arm", "right_gripper"))]


@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setattr(analyze_policy.time, "sleep", lambda s: None)


def _operator(monkeypatch, controller, *answers):
    """Answer the prompts in turn, logging each by its first word beside what the controller did."""
    answers = iter(answers)

    def ask(prompt):
        controller.log.append(("ask", prompt.split()[0]))
        return next(answers)

    monkeypatch.setattr(analyze_policy, "_ask", ask)


def test_the_operator_starts_ends_and_judges_each_attempt_with_the_arm_resting_between(quick, tmp_path, monkeypatch):
    controller = _Controller()
    # A key that is not y or n is asked again.
    _operator(monkeypatch, controller, "", "", "", "y", "", "", "", "maybe", "n")
    run = Run(skill="cup", arm="right_arm", gripper="right_gripper")
    session = analyze_policy._Session(controller, "cup", SPEC, CHECK, ["benchmark"], OmegaConf.create({}), tmp_path, run)
    session()

    def trial(n, verdict_asks):
        return [
            *PARK,
            ("ask", "Trial"),
            ("tool", "home", MODULES),
            ("ask", "Press"),
            ("record", f"analyze-policy cup: trial {n}", ["right_wrist_camera"]),
            ("skill", "cup_arrange", {"config": "cup.yaml"}),
            ("ask", "The"),
            ("stop", "policy"),
            ("seal",),
            *[("ask", "Did")] * verdict_asks,
        ]

    expected = [("stop", "teleop"), ("targets", False, True), *trial(1, 1), *trial(2, 2), *PARK]
    assert controller.log == expected

    saved = Run.load(tmp_path)
    assert [(e.trial, e.episode, e.session, e.robot_dir) for e in saved.episodes] == [(1, 3, "0007_s", "R"), (2, 4, "0007_s", "R")]
    assert [e.success for e in saved.episodes] == [True, False]


def test_a_skipped_trial_or_a_stop_leaves_the_arm_parked_once(quick, tmp_path, monkeypatch):
    controller = _Controller()
    _operator(monkeypatch, controller, "s", "", "q")
    run = Run(skill="cup", arm="right_arm", gripper="right_gripper")
    session = analyze_policy._Session(controller, "cup", SPEC, CHECK, ["benchmark"], OmegaConf.create({}), tmp_path, run)
    session()

    assert controller.log[2:] == [
        *PARK, ("ask", "Trial"),
        ("ask", "Trial"), ("tool", "home", MODULES), ("ask", "Press"),
        *PARK,
    ]
    assert run.episodes == []


def test_a_run_from_before_operator_verdicts_still_loads(tmp_path):
    Run("cup", "right_arm").save(tmp_path)
    raw = json.loads((tmp_path / "run.json").read_text())
    raw["episodes"] = [{"kind": "trial", "session": "s", "episode": 1, "trial": 1, "success": True,
                        "p_success": 0.9, "by_operator": False, "image": "trial_1.jpg"}]
    (tmp_path / "run.json").write_text(json.dumps(raw))
    assert Run.load(tmp_path).episodes[0].success is True


def test_the_tracking_test_runs_where_the_policy_does(quick, tmp_path, monkeypatch):
    monkeypatch.setattr("solarian.core.module_yaml.read_module_field", lambda module, key, default: 0.04)
    controller = _Controller()
    session = analyze_policy._Session(controller, "cup", SPEC, CHECK, ["tracking"], OmegaConf.create({}), tmp_path, Run("cup", "right_arm"))
    session()
    kind, name, params = controller.log[4]
    assert (kind, name) == ("skill", "TrackingSkill")
    assert params["arm"] == "right_arm" and params["action_latency"] == 0.04
    assert Run.load(tmp_path).episodes[0].kind == "tracking"


def test_a_run_that_fails_still_parks_the_arm_at_its_rest_tool_with_torque_cut(quick, tmp_path):
    controller = _Controller()
    controller.robot_recording["enabled"] = False
    check = {**CHECK, "rest_tool": "rest"}
    session = analyze_policy._Session(controller, "cup", SPEC, check, ["tracking"], OmegaConf.create({}), tmp_path, Run("cup", "right_arm"))

    with pytest.raises(RuntimeError, match="not recording"):
        session()

    assert controller.log[-2:] == [
        ("tool", "rest", {"arm": "right_arm", "gripper": "right_gripper"}),
        ("relax", ("right_arm", "right_gripper")),
    ]


def test_a_run_that_fails_still_parks_the_arm_at_its_rest_tool_with_torque_cut(quick, tmp_path):
    controller = _Controller()
    controller.robot_recording["enabled"] = False
    check = {**CHECK, "rest_tool": "rest"}
    session = analyze_policy._Session(controller, "cup", SPEC, check, ["tracking"], OmegaConf.create({}), tmp_path, Run("cup", "right_arm"))

    with pytest.raises(RuntimeError, match="not recording"):
        session()

    assert controller.log[-2:] == [
        ("tool", "rest", {"arm": "right_arm", "gripper": "right_gripper"}),
        ("relax", ("right_arm", "right_gripper")),
    ]
