"""The tracking test: synthetic and replayed UMI chunks, the direct driver, the skill, and the marks."""

from __future__ import annotations

import queue
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import solarian.analysis.tracking as tracking
from solarian.analysis.chunks import ChunkTiming, ReplayChunks, SyntheticChunks, TrackingPath, sendable
from solarian.analysis.limits import SHAPE, TRACKING_LIMITS, Check, check
from solarian.analysis.motion import POSE_FIELDS, PolicyTrace, chunk_agreement
from solarian.analysis.tracking import TrackingSkill, drive_module, failed, score_tracking, tracking_cost
from solarian.core.action import ActionType

CENTER = np.array([0.3, 0.0, 0.2, np.pi, 0.0, 0.0])


def _short_path():
    return TrackingPath(CENTER, rest_s=1.5, figure8_period_s=3.0, figure8_cycles=1, stop_move_s=0.4, stop_hold_s=0.4)


def test_the_path_starts_and_ends_at_the_centre_without_a_jump():
    path = TrackingPath(CENTER)
    s = np.arange(0.0, path.duration, 0.01)
    poses = path.poses(s)
    np.testing.assert_allclose(poses[0], CENTER, atol=1e-9)
    np.testing.assert_allclose(poses[-1, :3], CENTER[:3], atol=1e-4)
    steps = np.linalg.norm(np.diff(poses[:, :3], axis=0), axis=1)
    assert steps.max() < 0.004  # 0.4 m/s at most
    assert [p[0] for p in path.phases] == ["rest", "figure8", "stops"]
    assert path.phases[-1][2] == pytest.approx(path.duration)
    rest = path.poses(np.arange(0.0, path.rest_s, 0.1))
    np.testing.assert_allclose(rest, np.tile(CENTER, (len(rest), 1)), atol=1e-12)


def test_synthetic_chunks_are_timed_like_umi_and_disagree_by_what_was_asked():
    timing = ChunkTiming()
    source = SyntheticChunks(TrackingPath(CENTER), timing, disagreement_mm=25.0, seed=1)
    source.start(100.0)
    ts, poses = source.chunk(100.0, lead=0.05)
    # The first plan starts after the arm can act on it; none of it is behind.
    assert ts[0] == pytest.approx(100.0 + 0.05 + timing.dt)
    assert len(ts) == timing.horizon and poses.shape == (timing.horizon, 6)

    ts, _ = source.chunk(101.0, lead=0.05)
    assert ts[0] == pytest.approx(101.0 - timing.obs_age)
    assert np.diff(ts) == pytest.approx(np.full(timing.horizon - 1, timing.dt))
    assert sendable(ts, 101.0, 0.05).sum() == timing.horizon - 7

    chunks = []
    source.start(0.0)
    for k in range(int(source.duration)):
        ts, poses = source.chunk(float(k))
        planned = np.hstack([poses, np.zeros((len(poses), 1))])
        chunks.append(SimpleNamespace(planned_ts=ts, planned=planned))
    moving = [c for c in chunks if c.planned_ts[0] > source.path.rest_s]
    assert chunk_agreement(moving)["disagreement_mm_p50"] == pytest.approx(25.0, rel=0.35)


def test_without_disagreement_every_chunk_lies_on_the_path():
    source = SyntheticChunks(TrackingPath(CENTER), disagreement_mm=0.0)
    source.start(0.0)
    source.chunk(0.0)
    ts, poses = source.chunk(5.0)
    np.testing.assert_allclose(poses, source.path.poses(ts), atol=1e-12)


def _policy_rows(n=4):
    rows = []
    for k in range(n):
        t = 50.0 + k
        ts = t - 0.6 + np.arange(16) * 0.1
        planned = np.zeros((16, 7))
        planned[:, 0] = 0.3 + 0.01 * k
        rows.append({"t": t, "obs_ts": t - 0.6, "planned": planned.tolist(), "sent_ts": ts[7:].tolist(),
                     "sent": planned[7:].tolist(), "dt_exec": 0.1})
    return PolicyTrace.from_table(pd.DataFrame(rows))


def test_a_replay_resends_each_recorded_plan_on_its_own_schedule():
    source = ReplayChunks(_policy_rows())
    assert source.timing.period == pytest.approx(1.0)
    np.testing.assert_allclose(source.start_pose, [0.3, 0, 0, 0, 0, 0])
    source.start(1000.0)
    ts, poses = source.chunk(1000.0)
    assert ts[0] == pytest.approx(1000.0 - 0.6)
    assert poses[0, 0] == pytest.approx(0.3)
    assert len(source.chunk(1000.5)[0]) == 0
    ts, poses = source.chunk(1002.2)
    # Two plans fell due; only the latest is worth sending.
    assert poses[0, 0] == pytest.approx(0.32)
    assert ts[0] == pytest.approx(1002.0 - 0.6)


class _FakeArm:
    """One joint that turns 5 rad per metre of x, following its target 60 ms late, optionally ringing."""

    frequency = 100.0

    def __init__(self, clock, ring_rad=0.0):
        self.clock = clock
        self.ring = ring_rad
        self.waypoints: list[tuple[float, np.ndarray]] = [(0.0, CENTER.copy())]
        self.history: list[tuple[float, float]] = []
        self._row: list[float] = []

    def trace_columns(self):
        return ["t", *(f"cmd.{f}" for f in POSE_FIELDS), "q_cmd.j", "q_meas.j", "joint_speed_bound", "replans", "reseeds"]

    def scheduleL(self, pose, t):
        self.waypoints = [w for w in self.waypoints if w[0] < t] + [(t, np.asarray(pose, float))]

    def control_step(self):
        self.clock["now"] += 1.0 / self.frequency
        now = self.clock["now"]
        times = np.array([w[0] for w in self.waypoints])
        poses = np.array([w[1] for w in self.waypoints])
        target = np.array([np.interp(now, times, poses[:, i]) for i in range(6)])
        q_cmd = 5.0 * target[0]
        self.history.append((now, q_cmd))
        h = np.array(self.history)
        q_meas = np.interp(now - 0.06, h[:, 0], h[:, 1]) + self.ring * np.sin(2 * np.pi * 4.0 * now)
        self._row = [now, *target, q_cmd, q_meas, 0.0, 0.0, 0.0]

    def update_observations(self):
        pass

    def trace_values(self):
        return self._row


@pytest.fixture
def clock(monkeypatch):
    state = {"now": 500.0}
    monkeypatch.setattr(tracking, "synced_time", lambda: state["now"])
    monkeypatch.setattr(tracking, "precise_wait", lambda **_: None)
    return state


@pytest.mark.parametrize("ring_rad, passes", [(0.0, True), (0.03, False)])
def test_a_driven_arm_is_scored_against_the_shared_marks(clock, ring_rad, passes):
    path = _short_path()
    arm = _FakeArm(clock, ring_rad=ring_rad)
    trace, t_start = drive_module(arm, SyntheticChunks(path, disagreement_mm=0.0), latency=0.05)
    assert len(trace) == pytest.approx((path.duration + 1.0) * arm.frequency, abs=2)

    scored = score_tracking(trace, path, t_start)
    assert set(scored["phases"]) == {"rest", "figure8", "stops"}
    assert scored["moving"]["joints"]["j"]["delay_ms"] == pytest.approx(60, abs=10)
    assert (not failed(scored)) is passes
    if not passes:
        assert failed(scored)[0].limit is SHAPE
    assert np.isfinite(tracking_cost(scored))


def _scored(shape: float, tip: dict) -> dict:
    return {
        "moving": {"worst_joint": "j", "worst_shape": shape, "joints": {"j": {"delay_ms": 50.0}}, "tip": tip},
        "rest_jitter_deg": 0.01,
    }


def test_a_tip_that_overshoots_costs_more_than_a_little_shape():
    stiffer = tracking_cost(_scored(0.86, {"ratio": 1.74}))
    assert stiffer > tracking_cost(_scored(0.91, {"ratio": 0.72}))
    assert tracking_cost(_scored(0.91, {"ratio": 0.72})) == tracking_cost(_scored(0.91, {"ratio": 0.95}))


def test_without_kinematics_the_tip_adds_nothing():
    assert tracking_cost(_scored(0.8, {})) == tracking_cost(_scored(0.8, {"ratio": 0.9}))


def test_a_measure_that_could_not_be_taken_does_not_fail():
    assert all(c.passed for c in check({}))
    assert not Check(SHAPE, 0.9).passed
    assert "FAIL" in Check(SHAPE, 0.9).line()


def test_late_ticks_come_first_and_fixes_name_the_joint():
    assert TRACKING_LIMITS[0].metric == "moving.late_pct"
    assert "joints=[wrist_flex]" in SHAPE.fix.format(arm="left_arm", joint="wrist_flex")


def test_the_skill_sends_schedule_l_waypoints_and_traces_each_chunk(clock):
    arm_obs = SimpleNamespace(**{f: SimpleNamespace(value=float(v)) for f, v in zip(POSE_FIELDS, CENTER)})
    skill = TrackingSkill(params={"arm": "left_arm", "action_latency": 0.05})
    skill.observations = {"left_arm": SimpleNamespace(last_k=lambda k: [arm_obs])}
    skill.trace_outbox = queue.Queue()
    skill.setup()

    actions = skill.control_step(0.1)
    assert actions and all(a.action_type == ActionType.MODULE_ACTION for a in actions)
    first = actions[0].data["left_arm"]
    assert first["action_type"] == ActionType.SCHEDULE_L
    assert set(first["data"]) == set(POSE_FIELDS)
    assert skill.control_step(0.1) is None  # the next plan is a period away

    clock["now"] += 1.0
    assert skill.control_step(0.1)
    rows = []
    while not skill.trace_outbox.empty():
        stream, row = skill.trace_outbox.get()
        assert stream == "policy"
        rows.append(row)
    trace = PolicyTrace.from_table(pd.DataFrame(rows))
    assert len(trace.chunks) == 2
    assert trace.chunks[1].obs_ts == pytest.approx(clock["now"] - 0.6)

    clock["now"] += skill.source.duration + 2.0
    assert skill.control_step(0.1) is None
    assert skill._finished
