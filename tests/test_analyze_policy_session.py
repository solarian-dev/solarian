"""analyze-policy's schedule against a fake controller: what runs, in what order, and what is filed."""

from __future__ import annotations

from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest
from omegaconf import OmegaConf

import solarian.cli.commands.analyze_policy as analyze_policy
from solarian.analysis.report import Run
from solarian.core.ui.base import UIImage


class _Tool:
    def __init__(self, name, log):
        self.name, self.log = name, log

    def build(self, **params):
        return SimpleNamespace(tool=self.name, params=params)


class _Controller:
    def __init__(self):
        self.running = True
        self.log: list = []
        self.cfg = SimpleNamespace(agent=None)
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

    def agent_inputs(self):
        frame = UIImage(label="right_wrist_camera/image", data=np.zeros((48, 64, 3), np.uint8))
        return [frame], {}


SPEC = {"arm": "right_arm", "gripper": "right_gripper", "camera": "right_wrist_camera", "execution_place": "server"}
CHECK = {"tool": "cup_arrange", "start_tool": "home", "view_tool": "look", "trials": 2, "trial_s": 1, "object": "cup"}


@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setattr(analyze_policy.time, "sleep", lambda s: None)
    answers = iter(["", "y", "", "n"])
    monkeypatch.setattr(analyze_policy, "_ask", lambda prompt: next(answers))


def test_each_trial_starts_home_records_only_the_policy_then_looks_and_is_judged(quick, tmp_path):
    controller = _Controller()
    run = Run(skill="cup", arm="right_arm", gripper="right_gripper")
    session = analyze_policy._Session(controller, "cup", SPEC, CHECK, ["benchmark"], OmegaConf.create({}), tmp_path, run)
    session()

    modules = {"arm": "right_arm", "gripper": "right_gripper"}
    one_trial = [
        ("tool", "home", modules),
        ("record", "analyze-policy cup: trial {n}", ["right_wrist_camera"]),
        ("skill", "cup_arrange", {"config": "cup.yaml"}),
        ("seal",),
        ("tool", "look", modules),
    ]
    expected = [("stop", "teleop"), ("targets", False, True)] + [
        (*step[:1], step[1].format(n=n), *step[2:]) if step[0] == "record" else step
        for n in (1, 2) for step in one_trial
    ] + [("tool", "ground", modules), ("relax", ("right_arm", "right_gripper"))]
    assert controller.log == expected

    saved = Run.load(tmp_path)
    assert [(e.trial, e.episode, e.session, e.robot_dir) for e in saved.episodes] == [(1, 3, "0007_s", "R"), (2, 4, "0007_s", "R")]
    # No monitor is configured, so the operator decides.
    assert [(e.success, e.by_operator) for e in saved.episodes] == [(True, True), (False, True)]
    assert (tmp_path / "trial_1.jpg").stat().st_size > 0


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
