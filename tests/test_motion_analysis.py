"""Motion analysis on synthetic traces whose delay, ringing, splices and disagreement are known."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from solarian.analysis.motion import (
    ArmTrace,
    PolicyTrace,
    arm_metrics,
    chunk_agreement,
    jerk,
    lag_and_shape,
    policy_metrics,
    rest_metrics,
    scalar_tracking,
)

RATE = 100.0


def _t(seconds=20.0):
    return np.arange(0.0, seconds, 1.0 / RATE)


def _motion(t):
    """A joint swinging the way a policy moves one: a few tenths of a radian at about 1 Hz."""
    return 0.3 * np.sin(2 * np.pi * 0.7 * t) + 0.1 * np.sin(2 * np.pi * 1.9 * t)


def _late(t, x, delay):
    return np.interp(t - delay, t, x)


def _ringing(t, hz=8.0, amp=0.01):
    return amp * np.sin(2 * np.pi * hz * t)


def _arm_table(t, q_cmd, q_meas, target=None, replans=None, q_meas_t=None):
    n = len(t)
    target = np.zeros((n, 6)) if target is None else target
    cols = {"t": t}
    cols.update({f"cmd.{f}": target[:, i] for i, f in enumerate(("x", "y", "z", "rx", "ry", "rz"))})
    for j, name in enumerate(("lift", "elbow")):
        cols[f"q_cmd.{name}"] = q_cmd[:, j]
    for j, name in enumerate(("lift", "elbow")):
        cols[f"q_meas.{name}"] = q_meas[:, j]
    if q_meas_t is not None:
        for j, name in enumerate(("lift", "elbow")):
            cols[f"q_meas_t.{name}"] = q_meas_t[:, j]
    cols["joint_speed_bound"] = np.zeros(n)
    cols["replans"] = np.zeros(n) if replans is None else replans
    cols["reseeds"] = np.zeros(n)
    return pa.table(cols)


def test_a_joint_that_is_only_late_has_its_delay_found_and_a_clean_shape():
    t = _t()
    cmd = _motion(t)
    delay, shape, _, _ = lag_and_shape(t, cmd, _late(t, cmd, 0.05))
    assert delay == pytest.approx(0.05, abs=0.006)
    assert shape < 0.1


def test_a_joint_read_every_other_tick_is_timed_by_when_its_replies_arrived():
    t = _t()
    cmd = np.stack([_motion(t), _motion(t)], axis=1)
    truth = np.stack([_late(t, cmd[:, j], 0.03) for j in range(2)], axis=1)
    # Lift gets a fresh reply 2 ms before every other tick and repeats it
    # in between; elbow gets one 2 ms before each tick.
    arrived = t[:, None] - 0.002 + np.zeros((len(t), 2))
    arrived[1::2, 0] = arrived[0::2, 0][: len(arrived[1::2])]
    read = np.stack([_late(t, cmd[:, j], 0.03) for j in range(2)], axis=1)
    read[:, 0] = np.interp(arrived[:, 0], t, truth[:, 0])
    read[:, 1] = np.interp(arrived[:, 1], t, truth[:, 1])
    # Jitter of a few microseconds converting the same arrival to synced time.
    arrived += np.random.default_rng(0).uniform(-5e-6, 5e-6, arrived.shape)

    as_seen = arm_metrics(ArmTrace.from_table(_arm_table(t, cmd, read)))["joints"]
    timed = arm_metrics(ArmTrace.from_table(_arm_table(t, cmd, read, q_meas_t=arrived)))["joints"]

    assert as_seen["lift"]["delay_ms"] > timed["lift"]["delay_ms"] + 3
    assert timed["lift"]["delay_ms"] == pytest.approx(30, abs=3)
    assert timed["elbow"]["delay_ms"] == pytest.approx(30, abs=3)
    assert timed["lift"]["stale_pct"] == pytest.approx(50, abs=1)
    assert timed["elbow"]["stale_pct"] == 0
    assert timed["lift"]["age_ms_p90"] == pytest.approx(12, abs=0.5)
    assert timed["elbow"]["age_ms_p50"] == pytest.approx(2, abs=0.5)
    assert "stale_pct" not in as_seen["lift"]


def test_a_ringing_joint_fails_the_shape_mark_and_its_buzz_is_named():
    t = _t()
    cmd = np.stack([_motion(t), _motion(t)], axis=1)
    meas = np.stack([_late(t, cmd[:, 0], 0.04) + _ringing(t, amp=0.02), _late(t, cmd[:, 1], 0.04)], axis=1)
    m = arm_metrics(ArmTrace.from_table(_arm_table(t, cmd, meas)))

    assert m["worst_joint"] == "lift"
    assert m["joints"]["lift"]["shape"] > 0.7
    assert m["joints"]["elbow"]["shape"] < 0.2
    assert m["joints"]["lift"]["ringing_hz"] == pytest.approx(8.0, abs=0.5)
    assert m["joints"]["lift"]["delay_ms"] == pytest.approx(40, abs=6)
    assert m["rate_hz"] == pytest.approx(RATE, rel=0.01)


def test_tick_work_is_summarised_and_a_trace_from_before_it_still_reads():
    t = _t()
    cmd = np.stack([_motion(t), _motion(t)], axis=1)
    table = _arm_table(t, cmd, cmd)
    older = arm_metrics(ArmTrace.from_table(table))
    assert older["work_ms"] == {}

    write = np.where(np.arange(len(t)) % 5 == 0, 9.0, 1.0)
    table = table.append_column("write_ms", pa.array(write))
    m = arm_metrics(ArmTrace.from_table(table).between(t[0], t[-1]))
    assert m["work_ms"] == {"write": {"p50": 1.0, "p90": pytest.approx(9.0)}}


def test_a_holding_command_has_no_shape_rather_than_noise_over_noise():
    t = _t()
    cmd = np.zeros((len(t), 2))
    meas = cmd + np.random.default_rng(0).normal(0, 1e-4, cmd.shape)
    m = arm_metrics(ArmTrace.from_table(_arm_table(t, cmd, meas)))
    assert np.isnan(m["joints"]["lift"]["shape"])
    assert "worst_joint" not in m


def test_rest_metrics_catch_a_buzz_while_holding():
    t = _t(5.0)
    hold = np.zeros((len(t), 2))
    buzz = hold.copy()
    buzz[:, 1] = _ringing(t, hz=23.0, amp=np.radians(0.3))
    rest = rest_metrics(ArmTrace.from_table(_arm_table(t, hold, buzz)))
    assert rest["elbow"]["jitter_deg"] == pytest.approx(0.3 / np.sqrt(2), rel=0.15)
    assert rest["elbow"]["hz"] == pytest.approx(23.0, abs=1.0)
    assert rest["lift"]["jitter_deg"] < 1e-6


def test_a_splice_that_yanks_the_commanded_pose_stands_out_from_ordinary_steps():
    t = _t(4.0)
    target = np.zeros((len(t), 6))
    target[:, 0] = 0.05 * t  # 0.5 mm per tick
    replans = np.zeros(len(t))
    replans[200:] = 1
    target[200:, 0] += 0.02  # a 20 mm jump the tick the chunk landed
    q = np.stack([_motion(t), _motion(t)], axis=1)
    m = arm_metrics(ArmTrace.from_table(_arm_table(t, q, q, target=target, replans=replans)))
    assert m["replans"] == 1
    assert m["splice"]["step_mm_p50"] == pytest.approx(0.5, abs=0.01)
    assert m["splice"]["replan_step_mm_max"] == pytest.approx(20.5, abs=0.01)


def test_jerk_separates_a_smooth_path_from_one_with_corners():
    t = _t(4.0)
    smooth_path = 0.1 * np.sin(2 * np.pi * 0.5 * t)
    cornered = np.interp(t, np.arange(0, 4.1, 0.15), 0.1 * np.sin(2 * np.pi * 0.5 * np.arange(0, 4.1, 0.15)))
    rms = lambda x: float(np.sqrt(np.mean(jerk(x, t)[50:-50] ** 2)))  # noqa: E731
    # Analytically 0.1 * (pi)^3 / sqrt(2) ~ 2.2 m/s^3 for the sine.
    assert rms(smooth_path) == pytest.approx(0.1 * np.pi ** 3 / np.sqrt(2), rel=0.1)
    assert rms(cornered) > 5 * rms(smooth_path)


def test_a_tip_that_rings_more_than_its_command_has_a_high_tip_ratio():
    t = _t()
    cmd = np.stack([_motion(t), _motion(t)], axis=1)
    meas = np.stack([_late(t, cmd[:, 0], 0.04) + _ringing(t, amp=0.04), _late(t, cmd[:, 1], 0.04)], axis=1)

    def fk(q):
        pose = np.zeros((len(q), 6))
        pose[:, 0] = 0.3 * np.cos(q[:, 0]) + 0.2 * np.cos(q[:, 0] + q[:, 1])
        pose[:, 2] = 0.3 * np.sin(q[:, 0]) + 0.2 * np.sin(q[:, 0] + q[:, 1])
        return pose

    target = fk(cmd)
    m = arm_metrics(ArmTrace.from_table(_arm_table(t, cmd, meas, target=target)), fk=fk)
    assert m["tip"]["ratio"] > 1.5
    assert m["tip"]["lag_mm_mean"] > 1.0
    assert m["tip"]["jerk_meas_rms"] > m["tip"]["jerk_cmd_rms"]


def test_a_gripper_that_lags_its_command_has_the_lag_reported():
    t = _t(10.0)
    cmd = 40 + 30 * np.sign(np.sin(2 * np.pi * 0.25 * t))
    cmd = np.convolve(cmd, np.ones(20) / 20, mode="same")
    meas = _late(t, cmd, 0.12)
    m = scalar_tracking(t, cmd, t, meas)
    assert m["delay_ms"] == pytest.approx(120, abs=10)
    assert m["overshoot"] < 1.0


def _chunk_row(t, offset_m, dt_exec=0.1, n=16, sent_from=6):
    ts = t - 0.6 + np.arange(n) * dt_exec  # anchored at an observation 600 ms old
    planned = np.zeros((n, 7))
    planned[:, 0] = 0.1 * ts + offset_m
    planned[:, 6] = 0.05
    return {
        "t": t, "obs_ts": t - 0.6, "obs_pose": [0.0] * 6, "obs_width": 0.05,
        "planned": planned.tolist(), "sent_ts": ts[sent_from:].tolist(), "sent": planned[sent_from:].tolist(),
        "dt_exec": dt_exec, "arm_n": n - sent_from, "gripper_n": n - sent_from,
        "arm_lead_ms": 50.0, "gripper_lead_ms": 30.0, "buffers_ms": 5.0, "prep_ms": 20.0,
        "predict_ms": 300.0, "encode_ms": 10.0, "transport_ms": 40.0, "model_ms": 250.0,
    }


def test_consecutive_chunks_that_disagree_by_25_mm_are_measured_at_25_mm():
    rows = [_chunk_row(float(k), 0.025 * (k % 2)) for k in range(6)]
    table = pa.Table.from_pylist(rows)
    trace = PolicyTrace.from_table(table)

    np.testing.assert_allclose(trace.chunks[0].planned_ts, rows[0]["t"] - 0.6 + np.arange(16) * 0.1, atol=1e-9)
    m = policy_metrics(trace)
    assert m["inferences"] == 6
    assert m["obs_age_ms_p50"] == pytest.approx(600)
    assert m["period_s_p50"] == pytest.approx(1.0)
    assert m["sent_frac"] == pytest.approx(10 / 16)
    assert m["disagreement_mm_p50"] == pytest.approx(25.0, abs=0.01)
    assert m["seam_mm_max"] == pytest.approx(25.0, abs=0.01)
    assert m["zigzag_p50"] == pytest.approx(1.0)


def test_the_report_sections_build_from_traces_with_a_tip_for_every_legend_entry():
    from solarian.analysis.plots import arm_sections, html_page, policy_section, scalar_section, section_html

    t = _t(6.0)
    q = np.stack([_motion(t), _motion(t)], axis=1)
    target = np.zeros((len(t), 6))
    target[:, 0] = 0.1 * t
    trace = ArmTrace.from_table(_arm_table(t, q, _late(t, q[:, 0], 0.04)[:, None].repeat(2, 1), target=target))
    trace.bound[100:110] = True
    policy = PolicyTrace.from_table(pd.DataFrame([_chunk_row(float(k), 0.0) for k in range(1, 6)]))
    fk = lambda q: np.hstack([q[:, :1] * 0.1, np.zeros((len(q), 5))])  # noqa: E731

    sections = [*arm_sections(trace, fk=fk, policy=policy, label="Trial 1", max_joint_speed=1.8,
                              action_latency=0.04),
                policy_section(policy, title="Trial 1: inference"),
                scalar_section(t, t, t, t, t0=0.0, unit="mm", title="Trial 1: gripper")]
    assert [s.title for s in sections[:3]] == ["Trial 1: chunks and errors", "Trial 1: joints",
                                               "Trial 1: end effector"]
    chunks, joints = sections[0].figure, sections[1].figure
    assert {"target", "commanded", "measured", "sent waypoint", "dropped waypoint",
            "target − measured"} <= {d.name for d in chunks.data}
    assert any(s.name == "new chunk" and s.showlegend for s in chunks.layout.shapes)

    speeds = [d for d in joints.data if d.legend == joints.data[-1].legend]
    assert {d.name for d in speeds} == {*trace.joints, "max_joint_speed", "limit cut the step"}
    assert list(next(d for d in speeds if d.name == "max_joint_speed").y) == [1.8, 1.8]

    for section in sections:
        fig = section.figure
        assert all(fig.layout[axis].title.text == "time (s)" and fig.layout[axis].showticklabels
                   for axis in fig.layout if axis.startswith("xaxis"))
        assert all(fig.layout[axis].title.text for axis in fig.layout if axis.startswith("yaxis"))
        tips = fig.layout.meta["legend_tips"]
        shown = {f"{d.legend or 'legend'}|{d.name}" for d in fig.data if d.showlegend is not False}
        assert shown <= set(tips), f"{section.title}: no tip for {shown - set(tips)}"
        assert section.about
        assert "scattergl" not in {d.type for d in fig.data}
    page = html_page("t", [section_html(s) for s in sections])
    assert page.count("plotly-graph-div") >= len(sections) and "legend_tips" in page


def test_chunks_that_agree_have_no_disagreement():
    trace = PolicyTrace.from_table(pd.DataFrame([_chunk_row(float(k), 0.0) for k in range(4)]))
    assert chunk_agreement(trace.chunks)["disagreement_mm_p50"] == pytest.approx(0.0, abs=1e-9)
