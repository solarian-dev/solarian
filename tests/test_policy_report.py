"""analyze-policy's report: scoring recorded episodes, the to-do list, compare, and preflight."""

from __future__ import annotations

import json
import re

import numpy as np
import pyarrow as pa
import pytest

import solarian.core.recording.archive as archive
from solarian.analysis.report import (
    COMPARE_KEYS,
    EpisodeRef,
    Run,
    build_report,
    compare,
    median_metrics,
    wilson,
)

RATE = 100.0
JOINTS = ("lift", "elbow")


def _arm_table(t, ring_rad=0.0):
    # Still for the tracking path's opening rest, as the real path is.
    envelope = np.clip(t - 2.0, 0.0, 1.0)[:, None]
    q_cmd = envelope * np.stack([0.3 * np.sin(2 * np.pi * 0.7 * t), 0.2 * np.sin(2 * np.pi * 0.5 * t)], 1)
    q_meas = np.interp(t - 0.05, t, q_cmd[:, 0])[:, None] * [1, 0] + np.interp(t - 0.05, t, q_cmd[:, 1])[:, None] * [0, 1]
    q_meas[:, 0] += ring_rad * np.sin(2 * np.pi * 4.0 * t)
    cols = {"t": t}
    target = np.zeros((len(t), 6))
    target[:, 0] = 0.3 + 0.05 * np.sin(2 * np.pi * 0.7 * t)
    cols.update({f"cmd.{f}": target[:, i] for i, f in enumerate(("x", "y", "z", "rx", "ry", "rz"))})
    cols.update({f"q_cmd.{n}": q_cmd[:, j] for j, n in enumerate(JOINTS)})
    cols.update({f"q_meas.{n}": q_meas[:, j] for j, n in enumerate(JOINTS)})
    cols.update({"joint_speed_bound": np.zeros(len(t)), "replans": np.zeros(len(t)), "reseeds": np.zeros(len(t))})
    return pa.table(cols)


def _policy_table(seconds, offset_mm, tracking_start=None):
    rows = []
    for k in range(1, int(seconds) - 1):
        t = float(k)
        ts = t - 0.6 + np.arange(16) * 0.1
        planned = np.zeros((16, 7))
        planned[:, 0] = 0.01 * ts + offset_mm / 1000 * (k % 2)
        row = {
            "t": t, "obs_ts": t - 0.6, "obs_pose": [0.0] * 6, "obs_width": 0.05,
            "planned": planned.tolist(), "sent_ts": ts[6:].tolist(), "sent": planned[6:].tolist(),
            "dt_exec": 0.1, "arm_n": 10, "gripper_n": 10, "arm_lead_ms": 50.0, "gripper_lead_ms": 30.0,
            "buffers_ms": 5.0, "prep_ms": 20.0, "predict_ms": 300.0, "encode_ms": 10.0,
            "transport_ms": 40.0, "model_ms": 250.0,
        }
        if tracking_start is not None:
            row["tracking_start"] = tracking_start
        rows.append(row)
    return pa.Table.from_pylist(rows)


def _episode(seconds, ring_rad, offset_mm, tracking=False):
    t = np.arange(0.0, seconds, 1.0 / RATE)
    width = 40 + 20 * np.sin(2 * np.pi * 0.3 * t)
    return {
        "right_arm": _arm_table(t, ring_rad),
        "policy": _policy_table(seconds, offset_mm, tracking_start=0.0 if tracking else None),
        "right_gripper": pa.table({"t": t, "cmd": width}),
        "table": pa.table({"obs.right_gripper.ts": t, "obs.right_gripper.gripper": np.interp(t - 0.08, t, width)}),
    }


EPISODES = {
    0: _episode(30.0, 0.0, 0.0, tracking=True),
    1: _episode(20.0, 0.02, 25.0),
    2: _episode(20.0, 0.02, 25.0),
}


class _FakeSession:
    def __init__(self, path):
        self.path = path

    def read_trace(self, episode, stream):
        return EPISODES[episode].get(stream)

    def read_table(self, episode):
        return EPISODES[episode]["table"]

    def episode_members(self, episode):
        return ["video/wrist_camera.image.mp4", "episode.parquet"] if episode == 1 else ["episode.parquet"]

    def read_bytes(self, member):
        assert member == "episodes/000001/video/wrist_camera.image.mp4"
        return b"mp4"

    def episode_meta(self, episode):
        return {"start_ts": -1.0}


@pytest.fixture
def report_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(archive, "Session", _FakeSession)
    recordings = tmp_path / "recordings"
    (recordings / "Robot_pi" / "0001_session").mkdir(parents=True)
    run = Run(skill="cup_arrange_right_arm", arm="right_arm", gripper="right_gripper", object="the cup and saucer")
    run.episodes = [
        EpisodeRef("tracking", "0001_session", 0, robot_dir="Robot_pi"),
        EpisodeRef("trial", "0001_session", 1, robot_dir="Robot_pi", trial=1, success=True),
        EpisodeRef("trial", "0001_session", 2, robot_dir="Robot_pi", trial=2, success=False),
        EpisodeRef("trial", "0002_elsewhere", 0, trial=3, success=True),
    ]
    run.preflight = [
        {"ok": False, "what": "right_arm.action_latency", "value": "not set", "fix": "Run calibrate-arm"},
        {"ok": None, "what": "right_arm joints with motor_params", "value": "none", "fix": ""},
    ]
    out = tmp_path / "report"
    run.save(out)
    return out, recordings


def test_a_report_scores_every_found_episode_and_says_what_to_do(report_dir):
    out, recordings = report_dir
    metrics = build_report(out, recordings)

    bench = metrics["benchmark"]
    assert (bench["trials"], bench["judged"], bench["successes"]) == (3, 3, 2)
    assert bench["ci95"] == pytest.approx(wilson(2, 3))

    # The tracking run followed cleanly; the trials rang and their chunks disagreed.
    assert all(c["passed"] for c in metrics["tracking_checks"])
    failed = {c["metric"] for c in metrics["policy_checks"] if not c["passed"]}
    assert {"arm.worst_shape", "policy.disagreement_mm_p50", "policy.obs_age_ms_p50"} <= failed
    assert metrics["policy_median"]["policy"]["disagreement_mm_p50"] == pytest.approx(25.0, abs=0.5)
    assert metrics["policy_median"]["gripper"]["delay_ms"] == pytest.approx(80, abs=10)

    summary = (out / "summary.md").read_text()
    todo = summary.split("## What to do")[1].split("##")[0]
    # Setup first, then the arm, each fix once though two checks name it.
    assert todo.index("Run calibrate-arm") < todo.index("tune-arm")
    assert todo.count("tune-arm") == 1
    assert "smoothing settings" in todo
    assert "2 of 3 trials succeeded" in summary
    assert "0002_elsewhere" in summary.split("## Not analysed")[1]
    page = (out / "report.html").read_text()
    assert "Trial 2" in page
    # Trial 1's video sits beside its charts. They start at its first chunk
    # (t = 1 s), two seconds into the video, whose frame 0 is the episode start.
    assert (out / "trial_1.wrist_camera.image.mp4").read_bytes() == b"mp4"
    assert page.count("<video") == 1
    assert re.search(r"data-video-offset='2\.0000'><div class='charts'>.*?<video src='trial_1\.wrist_camera\.image\.mp4'",
                     page, re.S)
    assert "<h1>analyze-policy cup_arrange_right_arm" in page and "<span class='badge bad'>FAIL</span>" in page
    json.loads((out / "metrics.json").read_text())


def test_a_gripper_that_traced_no_command_is_scored_on_its_recorded_actions_in_mm():
    from solarian.analysis.report import score_episode

    t = np.arange(0.0, 20.0, 1.0 / RATE)
    width = 40 + 20 * np.sin(2 * np.pi * 0.3 * t)
    episode = {
        **_episode(20.0, 0.0, 0.0),
        "right_gripper": pa.table({"t": t, "cmd": np.full(len(t), np.nan)}),
        "table": pa.table({
            "t": t - t[0], "wall_ts": t, "act.right_gripper.gripper": width,
            "obs.right_gripper.ts": t, "obs.right_gripper.aperture_mm": np.interp(t - 0.08, t, width),
            "obs.right_gripper.gripper": np.full(len(t), 30.0),
        }),
    }

    class Session:
        read_trace = staticmethod(lambda _, stream: episode.get(stream))
        read_table = staticmethod(lambda _: episode["table"])

    run = Run(skill="cup", arm="right_arm", gripper="right_gripper", object="the cup")
    scored = score_episode(Session(), 0, run)
    assert scored.gripper_unit == "mm"
    assert scored.metrics["gripper"]["delay_ms"] == pytest.approx(80, abs=10)


def test_compare_lines_up_two_reports(report_dir):
    out, recordings = report_dir
    before = build_report(out, recordings)
    after = json.loads(json.dumps(before))
    after["benchmark"]["rate"] = 1.0
    after["started"] = "later"
    lines = compare(before, after)
    rate = next(line for line in lines if line.startswith("| Success rate"))
    assert rate.endswith("| 0.67 | 1.00 | +0.33 |")
    assert not any(line.startswith("| setting") for line in lines)


def test_compare_lists_the_settings_that_changed(report_dir):
    out, recordings = report_dir
    run = Run.load(out)
    run.settings = {"skill": {"steps_per_inference": 8, "smoothing": {"rtc": False}},
                    "arm": {"pose_interpolation": None, "max_speed": [0.3, 1.0]}}
    run.save(out)
    before = build_report(out, recordings)
    after = json.loads(json.dumps(before))
    after["settings"]["skill"]["smoothing"] = {"rtc": "soft", "chunk_blend_s": 0.2}
    after["settings"]["arm"]["pose_interpolation"] = "cubic"
    lines = compare(before, after)
    assert lines[len(COMPARE_KEYS) + 2:len(COMPARE_KEYS) + 5] == ["", "| setting | before | after |", "|---|---|---|"]
    assert lines[len(COMPARE_KEYS) + 5:] == [
        "| arm.pose_interpolation | default | cubic |",
        "| skill.smoothing.chunk_blend_s | default | 0.2 |",
        "| skill.smoothing.rtc | False | soft |",
    ]
    assert compare(before, before)[-1] == "| (none changed) | | |"


def test_wilson_is_wide_at_five_trials():
    lo, hi = wilson(5, 5)
    assert lo == pytest.approx(0.566, abs=0.001) and hi == 1.0
    assert np.isnan(wilson(0, 0)[0])


def test_medians_are_taken_per_metric_and_skip_what_is_not_a_number():
    m = median_metrics([
        {"arm": {"worst_shape": 0.4, "worst_joint": "lift"}, "x": float("nan")},
        {"arm": {"worst_shape": 0.9}},
        {"arm": {"worst_shape": 0.5}},
    ])
    assert m["arm"] == {"worst_shape": 0.5}
    assert np.isnan(m["x"])


def test_preflight_names_what_is_missing_and_the_command_that_fixes_it(tmp_path, monkeypatch):
    from solarian.cli.commands.analyze_policy import load_skill_spec, preflight

    conf = tmp_path / "conf"
    (conf / "modules").mkdir(parents=True)
    (conf / "skills").mkdir()
    (conf / "modules" / "right_arm.yaml").write_text(
        "action_latency: 0.04\nreceive_latency: 0.005\nmax_speed: [0.2, 2.0]\n"
        "actuators:\n  lift:\n    real_range_min: 1\n    real_range_max: 2\n    motor_params: {loc_kp: 20}\n"
        "  elbow:\n    real_range_min: 1\n"
    )
    (conf / "skills" / "cup.yaml").write_text(
        "arm: right_arm\ngripper: right_gripper\nframe: 1\nfrequency: 10\nsteps_per_inference: 10\n"
        "policy_server_url: http://127.0.0.1:9\ncheck:\n  tool: cup_arrange\n"
    )
    monkeypatch.setenv("SOLARIAN_CONF_PATH", str(conf))

    spec, check = load_skill_spec("cup")
    assert check["tool"] == "cup_arrange"
    found = {f["what"]: f for f in preflight("cup", spec)}
    assert found["right_arm joint ranges"]["ok"] is False and "elbow" in found["right_arm joint ranges"]["value"]
    assert found["right_arm.action_latency"]["ok"] is True
    assert found["right_arm.max_joint_speed"]["ok"] is False
    assert "calibrate-arm" in found["right_arm.max_joint_speed"]["fix"]
    assert found["right_gripper.action_latency"]["ok"] is False
    assert found["right_arm motor_params"]["value"] == "lift (loc_kp 20)"
    assert found["Policy server"]["ok"] is False
    assert found["Inference period"]["value"] == "1.00 s"


def test_a_skill_without_a_check_block_is_refused(tmp_path, monkeypatch):
    from solarian.cli.commands.analyze_policy import load_skill_spec

    (tmp_path / "conf" / "skills").mkdir(parents=True)
    (tmp_path / "conf" / "skills" / "cup.yaml").write_text("arm: right_arm\n")
    monkeypatch.setenv("SOLARIAN_CONF_PATH", str(tmp_path / "conf"))
    with pytest.raises(SystemExit, match="no check: block"):
        load_skill_spec("cup")
