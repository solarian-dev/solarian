"""tune-arm's sweep and gain switching, on a fake arm whose tracking depends on its gains."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

import solarian.cli.commands.tune_arm as tune_arm
from solarian.cli.commands.tune_arm import TuneArmCommand


class _Bus:
    tuning_grid = (("loc_kp", (40.0, 30.0, 20.0, 15.0)), ("spd_kp", (6.0, 4.0)))


class _Actuator:
    bus_class = _Bus

    def __init__(self, params):
        self.cfg = SimpleNamespace(motor_params=params)


class _Arm:
    name = "left_arm"
    last_waypoint_time = 0.0

    def __init__(self, rest=True):
        self.actuators = {
            "lift": _Actuator({"limit_cur": 13.0, "loc_kp": 40.0, "spd_kp": 6.0}),
            "wrist": _Actuator({"loc_kp": 40.0}),
        }
        self.rest = rest
        self.start_relaxed = False
        self.relaxed = False
        self.events: list = []

    def rest_joints(self):
        return {"lift": 0.0, "wrist": 0.0} if self.rest else None

    def read_joints(self):
        return {"lift": 0.5, "wrist": 0.1}

    def moveJ(self, q, speed=None):
        self.events.append(("moveJ", list(q)))

    def disable_torque(self):
        self.events.append("disable")

    def apply_motor_params(self):
        self.events.append(("write", dict(self.actuators["lift"].cfg.motor_params)))

    def initialize_hardware(self):
        self.events.append("initialize")
        self.apply_motor_params()
        self.relaxed = self.start_relaxed

    def energise(self):
        self.events.append("energise")
        self.relaxed = False


def _scored(loc_kp, spd_kp):
    shape = 0.3 + abs(loc_kp - 20.0) * 0.03 + (0.05 if spd_kp == 6.0 else 0.0)
    return {
        "moving": {"worst_joint": "lift", "worst_shape": shape, "joints": {"lift": {"shape": shape, "delay_ms": 60.0}}},
        "rest_jitter_deg": 0.02,
        "checks": [],
    }


@pytest.fixture
def arm(monkeypatch):
    arm = _Arm()
    monkeypatch.setattr(tune_arm, "run_control_loop", lambda *a, **k: None)
    monkeypatch.setattr(tune_arm.time, "sleep", lambda s: None)

    def run(module, path, cfg):
        p = module.actuators["lift"].cfg.motor_params
        return None, 0.0, _scored(p["loc_kp"], p["spd_kp"])

    monkeypatch.setattr(tune_arm, "_run", run)
    return arm


def test_the_sweep_holds_each_gain_at_its_best_and_writes_the_winner(arm):
    gains = {name: dict(a.cfg.motor_params) for name, a in arm.actuators.items()}
    runs: list = []
    best = TuneArmCommand()._sweep(
        arm, None, OmegaConf.create({"joints": "lift"}), [0.5, 0.1], gains, _scored(40.0, 6.0), runs
    )

    assert best == {"lift": {"limit_cur": 13.0, "loc_kp": 20.0, "spd_kp": 4.0}}
    # The current gains are never re-run, nor is a candidate equal to one already tried.
    assert [label for label, *_ in runs] == ["loc_kp 30", "loc_kp 20", "loc_kp 15", "loc_kp 20, spd_kp 4"]
    # The winner is left in force, and the wrist was never touched.
    assert arm.actuators["lift"].cfg.motor_params == best["lift"]
    assert arm.actuators["wrist"].cfg.motor_params == {"loc_kp": 40.0}


def test_gains_change_only_parked_with_torque_off_and_the_arm_returns(arm):
    tune_arm._apply_gains(arm, {"lift": {"loc_kp": 20.0, "spd_kp": 6.0}}, [0.5, 0.1])
    assert arm.events == [
        ("moveJ", [0.0, 0.0]),
        "disable",
        "initialize",
        ("write", {"loc_kp": 20.0, "spd_kp": 6.0}),
        ("moveJ", [0.5, 0.1]),
    ]


def test_an_arm_that_starts_relaxed_is_energised_before_it_returns(arm):
    arm.start_relaxed = True
    tune_arm._apply_gains(arm, {"lift": {"loc_kp": 30.0}}, [0.5, 0.1])
    assert arm.events[-3:] == [("write", {"loc_kp": 30.0}), "energise", ("moveJ", [0.5, 0.1])]


def test_an_arm_that_does_not_return_after_new_gains_stops_the_sweep(arm, monkeypatch):
    monkeypatch.setattr(arm, "read_joints", lambda: {"lift": 0.0, "wrist": 0.0})
    with pytest.raises(RuntimeError, match="not following"):
        tune_arm._apply_gains(arm, {"lift": {"loc_kp": 30.0}}, [0.5, 0.1])


def test_an_arm_without_a_rest_pose_is_held_by_the_user(arm, monkeypatch):
    arm.rest = False
    prompts: list[str] = []
    monkeypatch.setattr("builtins.input", lambda text="": prompts.append(text) or "")
    tune_arm._apply_gains(arm, {"lift": {"loc_kp": 30.0}}, [0.5, 0.1])
    assert len(prompts) == 2 and "Support the arm" in prompts[0]
    assert arm.events[0] == "disable"


def test_a_test_run_parks_the_arm_before_torque_is_released(arm, monkeypatch):
    from contextlib import contextmanager

    @contextmanager
    def running(module, warning, confirm=True):
        yield module
        module.disable_torque()

    monkeypatch.setattr(tune_arm, "pick_module", lambda *a, **k: arm)
    monkeypatch.setattr(tune_arm, "module_running", running)
    monkeypatch.setattr(tune_arm, "free_drive_pose", lambda module, prompt: None)
    monkeypatch.setattr(tune_arm, "_reachable_path", lambda module, center: object())
    monkeypatch.setattr(tune_arm, "_print", lambda *a: None)
    monkeypatch.setattr(TuneArmCommand, "_report", lambda *a: None)

    TuneArmCommand().handle(OmegaConf.create({}))
    assert arm.events == [("moveJ", [0.0, 0.0]), "disable"]


def test_no_better_candidate_restores_the_current_gains_and_writes_nothing(arm, monkeypatch):
    monkeypatch.setattr(tune_arm, "_run", lambda module, path, cfg: (None, 0.0, _scored(20.0, 4.0) | {
        "moving": {"worst_joint": "lift", "worst_shape": 5.0, "joints": {"lift": {"shape": 5.0, "delay_ms": 60.0}}}}))
    gains = {name: dict(a.cfg.motor_params) for name, a in arm.actuators.items()}
    best = TuneArmCommand()._sweep(
        arm, None, OmegaConf.create({"joints": "lift"}), [0.5, 0.1], gains, _scored(20.0, 4.0), []
    )
    assert best is None
    assert arm.actuators["lift"].cfg.motor_params == gains["lift"]
