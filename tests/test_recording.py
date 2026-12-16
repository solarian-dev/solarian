"""Episode recording: the schema walk, the frame grid, and a sealed episode."""

from __future__ import annotations

import base64
import json
import os
import re
import threading
import time
from collections import deque
from multiprocessing.managers import SharedMemoryManager
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pyarrow.parquet as pq
import pytest

import solarian.core.recording.structure

from solarian.core.action import Action, ActionType, ActuatorField, ModuleAction
from solarian.core.arm_module import ArmModule
from solarian.core.clock_sync import LatencyEma, synced_time
from solarian.core.conf_paths import project_path
from solarian.core.configs import ActuatorConfig, ControllerRecordingConfig, RecordingConfig
from solarian.core.controller import Controller
from solarian.core.controller_gui import ControllerGUI
from solarian.core.data import BoundingBoxData, ImageData, MaskData, PointData, PosData, TemperatureData
from solarian.core.event import Event, EventType
from solarian.core.execution import ExecutionMode
from solarian.core.gripper_module import GripperModule
from solarian.core.ik import CartesianIKActuator, MinkIK
from solarian.core.message import Message
from solarian.core.observation import ModuleObs, Observation, SensorField
from solarian.core.actuator_bus import ActuatorBus
from solarian.core.camera_bus import ArchivesFrames, CameraBus
from solarian.core.recording.controller_recorder import ControllerRecorder
from solarian.core.recording.episode_log import EpisodeLog
from solarian.core.recording.export import export_lerobot
import solarian.core.recording.identity as identity
from solarian.core.recording.identity import RobotIdentity
from solarian.core.recording.recorder import SessionRecorder
from solarian.core.recording.schema import build_schema
from solarian.core.recording.session import (
    CameraMeta,
    SessionPaths,
    format_session_dir,
    parse_session_dir,
    read_manifest,
)
from solarian.core.recording.structure import build_structure
from solarian.core.recording.timeline import frame_index_for, repeats_for
from solarian.core.recording.video_writer import VideoWriter
from solarian.core.robot import Robot
from solarian.core.servo import Servo
from solarian.core.ui.base import UICommand, UICommandType, recording_status
from solarian.sim import ModuleAttachment, SceneConfig

ARCHIVE_SHAPE = (48, 64, 3)
FPS = 10.0


@pytest.fixture
def schema_classes():
    """A two-module robot: one arm with a temperature, one camera.

    Defining these inside a fixture and restoring the registries afterwards is
    what keeps the rest of the suite's active ``Observation`` subclass intact —
    ``__init_subclass__`` makes class definition a global side effect.
    """
    previous = (
        Observation._active_subclass,
        ModuleObs._active_subclass,
        Action._active_subclass,
        ModuleAction._active_subclass,
    )

    class _ArmObs(ModuleObs):
        shoulder = SensorField(
            PosData(path=("arm", "shoulder", "pos")), mid=(-90.0, 90.0), unit="deg"
        )
        shoulder_temp = SensorField(TemperatureData(path=("arm", "shoulder", "temp")))

    class _CamObs(ModuleObs):
        image = SensorField(
            ImageData(path=("cam", "sensor", "rgb"), shape=ARCHIVE_SHAPE)
        )

    class _Obs(Observation):
        arm = _ArmObs()
        cam = _CamObs()

    class _ArmAction(ModuleAction):
        shoulder = ActuatorField(PosData(path=("arm", "shoulder", "pos")))

    class _Action(Action):
        arm = _ArmAction()

    yield _Obs, _Action

    (
        Observation._active_subclass,
        ModuleObs._active_subclass,
        Action._active_subclass,
        ModuleAction._active_subclass,
    ) = previous


def _observation(obs_cls, *, t: float, shoulder: float, with_image: bool):
    data = {
        "arm": {
            "shoulder": {"value": shoulder, "timestamp": t},
            "shoulder_temp": {"value": 41.0, "timestamp": t},
        }
    }
    if with_image:
        data["cam"] = {
            "image": {
                "value": np.zeros(ARCHIVE_SHAPE, dtype=np.uint8),
                "timestamp": t,
            }
        }
    return obs_cls(data)


# --- the frame grid --------------------------------------------------------


def test_a_timestamp_on_a_slot_boundary_lands_in_that_slot():
    """Float error must not push an exactly-on-time frame into the slot before."""
    assert frame_index_for(100.0 + 3 / 30.0, 100.0, 30.0) == 3


def test_a_frame_before_the_episode_started_is_not_encoded():
    n_repeats, cursor = repeats_for(99.9, 100.0, 30.0, next_index=0)

    assert (n_repeats, cursor) == (0, 0)


def test_a_late_frame_fills_every_slot_it_skipped():
    """Repeating is what keeps the mp4 in step with wall clock."""
    n_repeats, cursor = repeats_for(100.0 + 2 / 30.0, 100.0, 30.0, next_index=0)

    assert (n_repeats, cursor) == (3, 3)


def test_a_second_frame_inside_one_slot_is_dropped():
    n_repeats, cursor = repeats_for(100.001, 100.0, 30.0, next_index=1)

    assert (n_repeats, cursor) == (0, 1)


def test_recorder_and_encoder_agree_on_the_slot_for_the_same_capture():
    """The invariant the whole design rests on: no index crosses a process."""
    start, capture = 100.0, 100.0 + 7.4 / 30.0

    _, cursor = repeats_for(capture, start, 30.0, next_index=0)

    assert cursor - 1 == frame_index_for(capture, start, 30.0)


# --- the schema walk -------------------------------------------------------


def test_schema_is_derived_from_the_project_not_hand_written(schema_classes):
    schema = build_schema()

    assert set(schema.column_names) == {
        "t",
        "wall_ts",
        "obs.arm.ts",
        "obs.arm.shoulder",
        "obs.arm.shoulder_temp",
        "obs.cam.ts",
        "cam.cam.image.frame_index",
        "cam.cam.image.capture_ts",
        "act.arm.shoulder",
    }


def test_an_image_field_becomes_a_camera_rather_than_a_column(schema_classes):
    schema = build_schema()

    assert [c.name for c in schema.cameras] == ["cam.image"]


def test_threshold_bands_survive_into_the_schema_document(schema_classes):
    """Flattened to a float vector, a servo temperature reads as a joint angle."""
    document = build_schema().to_json()

    assert document["obs.arm.shoulder_temp"]["data_class"] == "TemperatureData"
    assert document["obs.arm.shoulder_temp"]["high"] == 60.0
    assert "high" not in document["obs.arm.shoulder"]


def test_a_two_sided_band_keeps_both_of_its_sides(schema_classes):
    """Written as a bare 90.0, a joint's +-90 limit reads as a one-sided >= 90."""
    document = build_schema().to_json()

    assert document["obs.arm.shoulder"]["mid"] == [-90.0, 90.0]


def test_a_command_warns_at_the_same_band_as_its_reading():
    """The fixture's actions are all PosData, which declares no band."""
    field = ActuatorField(TemperatureData(path=("arm", "shoulder", "temp")))

    assert (field.mid, field.high) == (50.0, 60.0)


def test_every_column_declares_a_unit_even_when_it_has_none(schema_classes):
    """A null unit is a gap in the project's schema; an absent key hides it."""
    document = build_schema().to_json()

    assert all("unit" in column for column in document.values())
    assert document["obs.arm.shoulder"]["unit"] == "deg"
    assert document["obs.arm.shoulder_temp"]["unit"] == "degC"
    assert document["wall_ts"]["unit"] == "s"
    assert document["cam.cam.image.frame_index"]["unit"] is None


def test_timestamps_stay_out_of_the_statistics(schema_classes):
    """float32 cannot resolve a millisecond inside a Unix epoch."""
    assert build_schema().numeric_columns() == (
        "obs.arm.shoulder",
        "obs.arm.shoulder_temp",
        "act.arm.shoulder",
    )


# --- the robot's structure -------------------------------------------------


class _StructureRobot:
    """Only what ``build_structure`` reads, so no config loading is needed."""

    is_sim = False
    scene = SceneConfig(
        attachments=[
            ModuleAttachment(module="arm", mjcf="arm1.xml", prefix="right/")
        ]
    )

    def __init__(self, modules):
        self.modules = modules


def _structure_arm(mjcf="arm1.xml"):
    class _Arm(ArmModule):
        ik_backend = MinkIK(
            mjcf=mjcf, joints={"shoulder_pan": "shoulder_pan"}, frame="flange"
        )

    arm = _Arm.__new__(_Arm)
    arm.actuators = {
        "shoulder_pan": Servo(
            ActuatorConfig(
                port="/dev/null",
                model="sts3250",
                mode="range_m100_100",
                sim_joint="right/shoulder_pan",
            )
        ),
        "x": CartesianIKActuator(ActuatorConfig(port="/dev/null", id=0, mode="raw")),
    }
    arm.sensors = dict(arm.actuators)
    return arm


def test_a_column_can_be_traced_back_to_the_joint_that_produced_it():
    """Column names alone make a viewer guess which robot it is looking at."""
    structure = build_structure(_StructureRobot({"arm": _structure_arm()}))

    arm = structure["modules"]["arm"]
    assert arm["kind"] == "arm"
    assert arm["components"]["shoulder_pan"]["normalization"] == {
        "mode": "range_m100_100",
        "range": [-100.0, 100.0],
        "joint": "right/shoulder_pan",
    }


def test_a_virtual_pose_axis_is_not_confused_with_a_joint():
    structure = build_structure(_StructureRobot({"arm": _structure_arm()}))

    assert structure["modules"]["arm"]["components"]["x"] == {
        "class": "CartesianIKActuator",
        "kind": "cartesian_axis",
        "axis": "x",
    }


def test_a_grippers_ends_of_travel_come_with_their_unit():
    """The unit is how a consumer tells the aperture column from the servo's."""
    gripper = GripperModule.__new__(GripperModule)
    gripper.actuators = {}
    gripper.sensors = {}
    gripper.cfg = SimpleNamespace(
        aperture_table=None, aperture_closed_mm=2.0, aperture_open_mm=92.0
    )

    structure = build_structure(_StructureRobot({"gripper": gripper}))

    assert structure["modules"]["gripper"]["aperture"] == {
        "range": [2.0, 92.0],
        "unit": "mm",
    }


def test_the_structure_says_which_frame_a_recorded_pose_is_in():
    """mink resolves the TCP against the uncomposed arm, not the scene world."""
    structure = build_structure(_StructureRobot({"arm": _structure_arm()}))

    kinematics = structure["modules"]["arm"]["kinematics"]
    assert kinematics["joints"] == {"shoulder_pan": "shoulder_pan"}
    assert kinematics["pose_frame"] == "arm_mjcf_base"


def test_the_attachment_graph_survives_but_the_viewer_flags_do_not():
    structure = build_structure(_StructureRobot({"arm": _structure_arm()}))

    assert structure["scene"]["attachments"][0]["prefix"] == "right/"
    assert "show_frames" not in structure["scene"]


def test_an_asset_is_named_portably_rather_than_by_local_path():
    """A plugin's absolute path names a directory on the recording machine only."""
    installed = Path(solarian.core.recording.structure.__file__).parent / "arm.xml"
    arm = _structure_arm(mjcf=str(installed))

    structure = build_structure(_StructureRobot({"arm": arm}))

    assert structure["modules"]["arm"]["kinematics"]["mjcf"] == (
        "solarian/core/recording/arm.xml"
    )


# --- a sealed episode ------------------------------------------------------


@pytest.fixture
def clock(monkeypatch):
    """Drive the recorder's clock from the test.

    ``t`` and the episode's duration come from the wall clock, so a loop that
    writes twenty rows as fast as it can produces an episode lasting
    microseconds. Holding the clock is what lets a test say "rows 10 ms apart"
    and mean it.
    """
    state = {"now": 1_000_000.0}
    monkeypatch.setattr(
        "solarian.core.recording.recorder.synced_time", lambda: state["now"]
    )
    return state


@pytest.fixture
def recorder(tmp_path, schema_classes, clock):
    with SharedMemoryManager() as shm_manager:
        writer = VideoWriter(
            name="cam.image", fps=FPS, shape=ARCHIVE_SHAPE, preset="ultrafast"
        )
        sink = writer.open(shm_manager)
        session = SessionRecorder(
            root=tmp_path,
            session="testing",
            fps=FPS,
            writers={"cam.image": writer},
            robot={"class": "TestRobot", "modules": {}},
            cameras={
                "cam.image": CameraMeta(
                    width=ARCHIVE_SHAPE[1],
                    height=ARCHIVE_SHAPE[0],
                    source_fps=FPS,
                )
            },
            video_options={"codec": "libx264", "crf": 20},
            task="put the cup down",
        )
        yield session, sink
        session.close()


def _record_one_episode(session, sink, obs_cls, action_cls, clock, *, n_rows=20):
    session.start_episode()
    start = session._start_ts
    frame = np.zeros(ARCHIVE_SHAPE, dtype=np.uint8)
    for i in range(n_rows):
        t = clock["now"] = start + i * 0.01
        # One capture every five rows, so the table is faster than the video
        # exactly as a real arm is faster than a camera.
        with_image = i % 5 == 0
        if with_image:
            sink.write_frame(frame, t)
        session.note_module_action(
            "arm",
            ModuleAction(
                action_type=ActionType.SERVO_J,
                data={"shoulder": {"value": float(i), "timestamp": t}},
            ),
        )
        session.write_row(_observation(obs_cls, t=t, shoulder=float(i),
                                       with_image=with_image))
    return session.end_episode()


def test_an_episode_keeps_module_and_skill_traces(recorder, schema_classes, clock):
    from solarian.core.recording.archive import Session

    session, sink = recorder
    session.note_trace_row("policy", {"t": 0.0, "arm_n": 3})
    session.start_episode()
    session.note_trace_rows("arm", ["t", "cmd.x"], np.array([[1.0, 0.1], [2.0, 0.2]]))
    session.note_trace_rows("arm", ["t", "cmd.x"], np.array([[3.0, 0.3]]))
    session.note_trace_row("policy", {"t": 1.0, "arm_n": 4, "sent": [[0.1, 0.2], [0.3, 0.4]]})
    session.note_trace_row("policy", {"t": 2.0, "arm_n": 5, "predict_ms": 80.5})
    meta = session.end_episode()

    assert meta.traces == ["arm", "policy"]
    archive = Session(session.paths.root)
    assert archive.traces(0) == ["arm", "policy"]
    arm = archive.read_trace(0, "arm").to_pydict()
    assert arm == {"t": [1.0, 2.0, 3.0], "cmd.x": [0.1, 0.2, 0.3]}
    policy = archive.read_trace(0, "policy").to_pydict()
    assert policy["arm_n"] == [4, 5]
    assert policy["sent"] == [[[0.1, 0.2], [0.3, 0.4]], None]
    assert policy["predict_ms"] == [None, 80.5]
    assert archive.read_trace(0, "gripper") is None


def test_traces_outside_an_episode_are_dropped(recorder, schema_classes, clock):
    session, sink = recorder
    session.start_episode()
    session.end_episode()
    session.note_trace_rows("arm", ["t"], np.array([[1.0]]))
    session.note_trace_row("policy", {"t": 1.0})
    session.start_episode()
    meta = session.end_episode()
    assert meta.traces == []
    assert not (session.paths.episode_dir(1) / "trace").exists()


def test_a_trace_channel_crosses_shared_memory_in_order():
    from solarian.core.recording.trace import TraceChannel

    with SharedMemoryManager() as shm_manager:
        channel = TraceChannel(shm_manager, ["t", "cmd"])
        assert channel.drain().shape == (0, 2)
        for i in range(5):
            channel.put([float(i), 10.0 * i])
        rows = channel.drain()
        assert rows.tolist() == [[float(i), 10.0 * i] for i in range(5)]
        assert channel.drain().shape == (0, 2)


def test_a_skill_traces_plain_values_its_host_forwards():
    import queue

    from solarian.core.skill import Skill, drain_traces, trace_actions

    class _Tracer(Skill):
        def control_step(self, dt):
            return None

    skill = _Tracer.__new__(_Tracer)
    skill.skill_name = "tracer"
    skill.trace_outbox = None
    skill.trace("policy", t=1.0)
    assert drain_traces(skill) == []

    skill.trace_outbox = queue.Queue()
    skill.trace("policy", t=np.float64(1.5), sent=np.array([[1, 2], [3, 4]]), n=np.int64(2))
    skill.trace("policy", t=2.5)
    [action, second] = trace_actions(skill)
    assert action.action_type == ActionType.TRACE
    assert action.data == {"stream": "policy", "row": {"t": 1.5, "sent": [[1, 2], [3, 4]], "n": 2}}
    assert type(action.data["row"]["t"]) is float
    assert second.data["row"] == {"t": 2.5}
    assert drain_traces(skill) == []


def test_a_sealed_episode_has_a_table_a_video_and_a_ledger_line(
    recorder, schema_classes, clock
):
    session, sink = recorder
    obs_cls, action_cls = schema_classes

    meta = _record_one_episode(session, sink, obs_cls, action_cls, clock)

    episode_dir = session.paths.episode_dir(0)
    assert (episode_dir / "episode.parquet").is_file()
    assert (episode_dir / "episode.json").is_file()
    assert session.paths.video_path(0, "cam.image").is_file()
    assert [e["episode"] for e in read_manifest(session.paths)] == [0]
    assert meta.n_rows == 20


def test_an_episode_encodes_only_the_cameras_it_names(recorder, schema_classes, clock):
    session, sink = recorder
    obs_cls, _ = schema_classes

    session.start_episode(cameras=["wrist"])
    assert not sink.accepting
    for i in range(5):
        t = clock["now"] = session._start_ts + i * 0.01
        session.write_row(_observation(obs_cls, t=t, shoulder=float(i), with_image=True))
    meta = session.end_episode()

    assert meta.status == "ok" and meta.n_frames == {}
    assert not session.paths.video_path(0, "cam.image").exists()
    table = pq.read_table(session.paths.episode_dir(0) / "episode.parquet")
    assert table.column("obs.arm.shoulder").to_pylist() == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert set(table.column("cam.cam.image.frame_index").to_pylist()) == {-1}


def test_every_module_update_becomes_a_row(recorder, schema_classes, clock):
    """The table samples at the union of every rate, not at one chosen grid."""
    session, sink = recorder
    obs_cls, action_cls = schema_classes

    _record_one_episode(session, sink, obs_cls, action_cls, clock)

    table = pq.read_table(session.paths.episode_dir(0) / "episode.parquet")
    assert table.num_rows == 20
    assert table.column("obs.arm.shoulder").to_pylist()[:3] == [0.0, 1.0, 2.0]


def test_a_signal_that_did_not_advance_carries_its_last_value_forward(
    recorder, schema_classes, clock
):
    """A row with holes is not a sample of the robot's state."""
    session, sink = recorder
    obs_cls, action_cls = schema_classes

    _record_one_episode(session, sink, obs_cls, action_cls, clock)

    table = pq.read_table(session.paths.episode_dir(0) / "episode.parquet")
    frame_indices = table.column("cam.cam.image.frame_index").to_pylist()
    # Rows run at 100 Hz against a 10 fps grid, so ten consecutive rows point
    # at the same frame even though only every fifth row carried an image.
    assert frame_indices[:10] == [0] * 10
    assert frame_indices[10:] == [1] * 10


def test_the_action_recorded_is_the_one_the_robot_received(recorder, schema_classes, clock):
    session, sink = recorder
    obs_cls, action_cls = schema_classes

    _record_one_episode(session, sink, obs_cls, action_cls, clock)

    table = pq.read_table(session.paths.episode_dir(0) / "episode.parquet")
    assert table.column("act.arm.shoulder").to_pylist()[:3] == [0.0, 1.0, 2.0]


def _schedule(session, start, values, dt=0.1):
    """Hand the recorder one chunk, a waypoint per module action."""
    for i, value in enumerate(values):
        session.note_module_action(
            "arm",
            ModuleAction(
                action_type=ActionType.SCHEDULE_J,
                data={"shoulder": {"value": float(value), "timestamp": start + i * dt}},
            ),
        )


def _act_column(session, index=0):
    table = pq.read_table(session.paths.episode_dir(index) / "episode.parquet")
    return table.column("act.arm.shoulder").to_pylist()


def test_a_scheduled_chunk_is_played_out_rather_than_collapsed(
    recorder, schema_classes, clock
):
    """A policy schedules seconds of motion in one burst.

    Taking the last waypoint of that burst would label every row with a pose
    the arm will not reach for another second — an action that never
    belonged to the observation beside it.
    """
    session, _ = recorder
    obs_cls, _ = schema_classes
    session.start_episode()
    start = session._start_ts
    _schedule(session, start, [0.0, 1.0, 2.0, 3.0])

    for t in (start, start + 0.25):
        clock["now"] = t
        session.write_row(_observation(obs_cls, t=t, shoulder=9.0, with_image=False))
    session.end_episode()

    assert _act_column(session) == [0.0, 2.0]


def test_a_new_chunk_replaces_the_tail_of_the_one_it_interrupts(
    recorder, schema_classes, clock
):
    """The module's interpolator drops superseded waypoints; so must the table."""
    session, _ = recorder
    obs_cls, _ = schema_classes
    session.start_episode()
    start = session._start_ts
    _schedule(session, start, [0.0, 1.0, 2.0, 3.0])
    _schedule(session, start + 0.15, [99.0])

    clock["now"] = start + 0.35
    session.write_row(
        _observation(obs_cls, t=clock["now"], shoulder=9.0, with_image=False)
    )
    session.end_episode()

    assert _act_column(session) == [99.0]


def test_cancelling_a_trajectory_forgets_the_waypoints_it_threw_away(
    recorder, schema_classes, clock
):
    """A stopped skill leaves seconds of chunk behind that the arm never runs."""
    session, _ = recorder
    obs_cls, _ = schema_classes
    session.start_episode()
    start = session._start_ts
    session.note_module_action(
        "arm",
        ModuleAction(
            action_type=ActionType.SERVO_J,
            data={"shoulder": {"value": 5.0, "timestamp": start}},
        ),
    )
    _schedule(session, start, [0.0, 1.0, 2.0])
    session.note_module_action(
        "arm", ModuleAction(action_type=ActionType.CANCEL_TRAJECTORY, data={})
    )

    clock["now"] = start + 0.5
    session.write_row(
        _observation(obs_cls, t=clock["now"], shoulder=9.0, with_image=False)
    )
    session.end_episode()

    assert _act_column(session) == [5.0]


def test_a_streamed_command_is_recorded_the_moment_it_arrives(
    recorder, schema_classes, clock
):
    """Only SCHEDULE_* names a future instant. Teleop means "now"."""
    session, _ = recorder
    obs_cls, _ = schema_classes
    session.start_episode()
    start = session._start_ts
    session.note_module_action(
        "arm",
        ModuleAction(
            action_type=ActionType.MOVE_J,
            # A MOVE carries no target time, so Data stamps it on construction
            # — which is a wall clock this test has moved away from.
            data={"shoulder": {"value": 7.0, "timestamp": start + 10.0}},
        ),
    )

    clock["now"] = start
    session.write_row(_observation(obs_cls, t=start, shoulder=9.0, with_image=False))
    session.end_episode()

    assert _act_column(session) == [7.0]


def test_episode_metadata_reports_quality_without_opening_the_data(
    recorder, schema_classes, clock
):
    session, sink = recorder
    obs_cls, action_cls = schema_classes

    _record_one_episode(session, sink, obs_cls, action_cls, clock)

    document = json.loads(
        (session.paths.episode_dir(0) / "episode.json").read_text()
    )
    assert document["status"] == "ok"
    assert document["task"] == "put the cup down"
    assert document["n_frames"]["cam.image"] > 0
    assert document["stats"]["obs.arm.shoulder"]["max"] == 19.0
    assert document["stats"]["obs.arm.shoulder"]["count"] == 20


def test_the_archive_decodes_to_the_frame_count_the_metadata_claims(
    recorder, schema_classes, clock
):
    """Frame indices in the table are only meaningful if the mp4 really has them."""
    import av

    session, sink = recorder
    obs_cls, action_cls = schema_classes

    meta = _record_one_episode(session, sink, obs_cls, action_cls, clock)

    with av.open(str(session.paths.video_path(0, "cam.image"))) as container:
        decoded = sum(1 for _ in container.decode(video=0))
    assert decoded == meta.n_frames["cam.image"]


def test_an_episode_seals_while_the_camera_is_still_feeding_the_encoder(
    recorder, schema_classes, clock
):
    """The encoder stops at the stop timestamp, not when the queue runs dry.

    ``write_frame`` itself does not look at the episode. A producer that
    keeps pushing must not hold the seal open until the timeout. The camera
    bus stops calling it once the episode is no longer accepting.
    """
    session, sink = recorder
    obs_cls, action_cls = schema_classes
    frame = np.zeros(ARCHIVE_SHAPE, dtype=np.uint8)

    _record_one_episode(session, sink, obs_cls, action_cls, clock, n_rows=5)
    session.start_episode()
    feeding = True

    def keep_capturing():
        while feeding:
            clock["now"] += 1.0 / FPS
            sink.write_frame(frame, clock["now"])
            time.sleep(0.002)

    pump = threading.Thread(target=keep_capturing, daemon=True)
    pump.start()
    try:
        time.sleep(0.2)
        started = time.monotonic()
        meta = session.end_episode()
        sealed_in = time.monotonic() - started
    finally:
        feeding = False
        pump.join(timeout=5.0)

    assert meta is not None and meta.status == "ok"
    # Waiting for the queue to run dry would have cost the whole seal timeout
    # and left the file without its tail.
    assert sealed_in < 5.0
    # Frames captured after the episode ended belong to no episode, so the
    # grid stops at the stop instant rather than running on with the camera.
    assert meta.n_frames["cam.image"] <= round((meta.end_ts - meta.start_ts) * FPS) + 1


def test_the_archive_keeps_its_index_at_the_front(recorder, schema_classes, clock):
    """A plain mp4 indexes itself in a trailer, so one that never closed is not
    a short video but no video at all. Fragmenting it makes a killed episode
    decode up to wherever it stopped."""
    session, sink = recorder
    obs_cls, action_cls = schema_classes

    _record_one_episode(session, sink, obs_cls, action_cls, clock)

    data = session.paths.video_path(0, "cam.image").read_bytes()
    boxes = []
    offset = 0
    while offset < len(data) - 8:
        size = int.from_bytes(data[offset : offset + 4], "big")
        boxes.append(data[offset + 4 : offset + 8].decode("latin-1"))
        if size == 0:
            break
        offset += size
    assert "moof" in boxes
    assert boxes.index("moov") < boxes.index("mdat")


def test_a_video_that_never_sealed_is_not_labelled_a_good_episode(
    recorder, schema_classes, clock, monkeypatch
):
    """An unsealed mp4 is missing its tail; the metadata has to say so."""
    session, sink = recorder
    obs_cls, action_cls = schema_classes
    monkeypatch.setattr(
        session.writers["cam.image"], "end_episode", lambda stop_time: None
    )

    meta = _record_one_episode(session, sink, obs_cls, action_cls, clock, n_rows=5)

    assert meta.status == "video_failed"
    assert meta.n_frames["cam.image"] == 0
    assert read_manifest(session.paths)[0]["status"] == "video_failed"


def test_session_metadata_is_written_when_the_first_episode_opens(recorder, tmp_path):
    """A robot that boots and never records leaves nothing and spends no number."""
    session, _ = recorder
    assert session.paths is None and list(tmp_path.iterdir()) == []

    session.start_episode()
    document = json.loads(session.paths.session_json.read_text())

    assert document["robot"]["class"] == "TestRobot"
    assert document["fps"] == FPS
    assert "obs.arm.shoulder" in document["schema"]
    assert document["obs_fields"]["arm"] == ["shoulder", "shoulder_temp"]
    number, stamp, name = parse_session_dir(session.paths.root.name)
    assert (document["source"], document["number"], document["name"]) == ("robot", number, name)
    assert document["id"] == f"{number:04d}_{stamp}" and name == "testing"
    assert session.next_session == number + 1


def test_a_dropped_episode_leaves_nothing_behind(recorder, schema_classes):
    """Re-recording a bad take must not shift every later episode's index."""
    session, sink = recorder
    obs_cls, action_cls = schema_classes

    session.start_episode()
    session.write_row(_observation(obs_cls, t=session._start_ts, shoulder=1.0,
                                   with_image=True))
    session.drop_episode()

    assert not session.paths.episode_dir(0).exists()
    assert read_manifest(session.paths) == []
    assert session.episode_count == 0


def test_a_second_episode_records_after_the_first_is_sealed(
    recorder, schema_classes, clock
):
    """No pause between takes: sealing one episode sets up the next."""
    session, sink = recorder
    obs_cls, action_cls = schema_classes

    _record_one_episode(session, sink, obs_cls, action_cls, clock, n_rows=5)
    _record_one_episode(session, sink, obs_cls, action_cls, clock, n_rows=5)

    assert [e["episode"] for e in read_manifest(session.paths)] == [0, 1]
    assert session.paths.video_path(1, "cam.image").is_file()


def test_naming_a_session_moves_later_episodes_into_its_own_directory(
    recorder, schema_classes, clock
):
    """One `solarian record` run is one directory, named by the operator."""
    session, sink = recorder
    obs_cls, action_cls = schema_classes
    _record_one_episode(session, sink, obs_cls, action_cls, clock, n_rows=5)

    first = parse_session_dir(session.paths.root.name)

    session.open_session("cup stacking!")
    _record_one_episode(session, sink, obs_cls, action_cls, clock, n_rows=5)

    number, _, name = parse_session_dir(session.paths.root.name)
    assert (number, name) == (first[0] + 1, "cup_stacking")
    assert session.episode_count == 1
    assert [e["episode"] for e in read_manifest(session.paths)] == [0]


def test_reasking_for_the_open_session_does_not_roll_the_directory(
    recorder, schema_classes, clock
):
    """RECORD_START is retried until the robot answers, and carries the name."""
    session, sink = recorder
    obs_cls, action_cls = schema_classes
    _record_one_episode(session, sink, obs_cls, action_cls, clock, n_rows=5)
    before = session.paths.root

    session.open_session("testing")

    assert session.paths.root == before


def test_session_numbers_continue_past_the_highest_on_disk(tmp_path):
    """Numbers order sessions; a gap or an older unnumbered directory is no claim."""
    (tmp_path / "0007_abcdef_old").mkdir()
    (tmp_path / "cup_stacking__2026-01-01_10-00-00").mkdir()

    paths = SessionPaths.allocate(tmp_path, "new")

    number, stamp, name = parse_session_dir(paths.root.name)
    assert (number, name) == (8, "new")
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}_\d{2}_\d{2}_\d{2}", stamp)


def test_a_session_directory_says_when_it_was_recorded():
    """Number first so a listing sorts; the date so a person finds the take."""
    created_at = time.mktime((2026, 12, 1, 15, 3, 42, 0, 0, -1))

    assert format_session_dir(27, created_at) == "0027_2026-12-01_15_03_42"
    assert format_session_dir(27, created_at, "cup stacking!") == "0027_2026-12-01_15_03_42_cup_stacking"
    assert parse_session_dir("0027_2026-12-01_15_03_42") == (27, "2026-12-01_15_03_42", None)
    assert parse_session_dir("0027_2026-12-01_15_03_42_cups") == (27, "2026-12-01_15_03_42", "cups")
    assert parse_session_dir("0004_71c1f5_Arm1Robot") == (4, "71c1f5", "Arm1Robot")


def test_an_unnamed_session_has_no_suffix(tmp_path):
    paths = SessionPaths.allocate(tmp_path)

    assert parse_session_dir(paths.root.name)[2] is None


# --- which robot ------------------------------------------------------------


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """The identifier files a robot could read, none present until a test writes one."""
    files = {name: tmp_path / name for name in ("serial-number", "cpuinfo", "machine-id")}
    monkeypatch.setattr(identity, "MACHINE_ID_FILES", tuple(files.values()))
    monkeypatch.setattr(identity, "ID_FILE", tmp_path / "home" / "robot_id")
    monkeypatch.setattr(identity.sys, "platform", "linux")
    monkeypatch.setattr(identity.socket, "gethostname", lambda: "raspberrypi1.local")
    return files


def test_a_pi_is_known_by_its_cpu_serial_before_its_machine_id(machine):
    """The serial survives a reflashed SD card; the machine id does not."""
    machine["machine-id"].write_text("f00d\n")
    machine["cpuinfo"].write_text("processor\t: 0\nSerial\t\t: 10000000a3b4c5d6\n")
    from_cpuinfo = identity.derived_robot_id()
    machine["serial-number"].write_text("10000000a3b4c5d6\x00")

    assert identity.machine_id() == "10000000a3b4c5d6"
    assert identity.derived_robot_id() == from_cpuinfo
    assert re.fullmatch(r"[0-9a-f]{6}", from_cpuinfo)


def test_a_cpuinfo_without_a_real_serial_falls_through(machine):
    machine["cpuinfo"].write_text("Serial\t\t: 0000000000000000\n")
    machine["machine-id"].write_text("f00d\n")

    assert identity.machine_id() == "f00d"


def test_a_machine_with_no_identifier_keeps_the_one_it_made_up(machine):
    first = identity.derived_robot_id()

    assert identity.ID_FILE.read_text().strip() == first
    assert identity.derived_robot_id() == first


def test_the_robot_folder_names_the_class_the_host_and_the_id(machine):
    machine["machine-id"].write_text("f00d\n")

    derived = RobotIdentity.resolve("Arm1Robot")
    configured = RobotIdentity.resolve("Arm1Robot", "left station")

    assert derived.dir_name == f"Arm1Robot_raspberrypi1_{derived.robot_id}"
    assert derived.host == "raspberrypi1"
    assert (configured.robot_id, configured.dir_name) == ("left station", "Arm1Robot_left_station")


def test_a_session_can_adopt_a_directory_name_and_episode_index(
    recorder, schema_classes, clock, tmp_path
):
    """How the controller files its take beside the robot's: same name, same index."""
    session, sink = recorder
    obs_cls, action_cls = schema_classes

    session.open_session("testing", dir_name="0003_abcdef_testing")
    session.start_episode(index=4)
    session.end_episode()

    assert session.paths.root == tmp_path / "0003_abcdef_testing"
    assert [e["episode"] for e in read_manifest(session.paths)] == [4]
    assert session.episode_count == 5


def test_an_adopted_directory_moves_the_next_session_number_past_it(recorder):
    """The robot reports this, so the controller's next choice clears it."""
    session, _ = recorder

    session.open_session(None, dir_name="0011_2026-12-01_15_03_42")
    session.start_episode()
    session.end_episode()

    assert session.next_session == 12


def test_an_episode_skips_the_indices_the_other_side_already_used(recorder):
    """A take only the controller recorded left the robot's counter behind."""
    session, _ = recorder

    session.open_session(None, dir_name="0003_2026-12-01_15_03_42")
    index = session.start_episode(min_index=2)
    session.end_episode()

    assert index == 2 and session.episode_count == 3


def test_the_controller_records_what_reached_it_in_the_robots_layout(
    tmp_path, schema_classes, clock
):
    """Same files as the robot's session, so export and the viewer read either."""
    obs_cls, action_cls = schema_classes
    start = clock["now"]
    with SharedMemoryManager() as shm_manager:
        recorder = ControllerRecorder(
            root=tmp_path,
            cfg=ControllerRecordingConfig(preset="ultrafast"),
            fps=FPS,
            task="put the cup down",
            session="testing",
            shm_manager=shm_manager,
        )
        recorder.start(_observation(obs_cls, t=start, shoulder=0.0, with_image=True))
        episode_dir = recorder.episode_dir
        for i in range(20):
            t = clock["now"] = start + i * 0.01
            recorder.note_sent(action_cls(
                action_type=ActionType.MODULE_ACTION,
                data={"arm": {"action_type": int(ActionType.SERVO_J),
                              "data": {"shoulder": {"value": float(i), "timestamp": t}}}},
            ))
            recorder.feed(_observation(obs_cls, t=t, shoulder=float(i), with_image=i % 5 == 0))
        recorder.stop()
        assert recorder.episode_dir is None
        # Kept past the seal: what happens between takes is logged after this episode.
        assert recorder.log.dir == episode_dir / "logs"
        recorder.close()

    events = [json.loads(line) for line in (episode_dir / "logs" / "events.jsonl").read_text().splitlines()]
    assert [(e["kind"], e["episode"]) for e in events] == [("episode_started", 0), ("episode_ended", 0)]
    assert events[0]["task"] == "put the cup down"
    document = json.loads((episode_dir.parent.parent / "session.json").read_text())
    assert (document["source"], document["robot"]) == ("controller", None)
    assert document["cameras"]["cam.image"]["width"] == ARCHIVE_SHAPE[1]
    table = pq.read_table(episode_dir / "episode.parquet")
    assert table.num_rows == 20
    assert table.column("act.arm.shoulder").to_pylist()[:3] == [0.0, 1.0, 2.0]
    assert (episode_dir / "video" / "cam.image.mp4").is_file()


def test_a_dropped_episode_takes_its_log_with_it(tmp_path, schema_classes, clock):
    obs_cls, _ = schema_classes
    with SharedMemoryManager() as shm_manager:
        recorder = ControllerRecorder(
            root=tmp_path, cfg=ControllerRecordingConfig(preset="ultrafast"), fps=FPS,
            task=None, session="testing", shm_manager=shm_manager,
        )
        recorder.start(_observation(obs_cls, t=clock["now"], shoulder=0.0, with_image=True))
        log = recorder.log
        recorder.drop()
        log.event("late")
        recorder.close()

    assert recorder.log is None and not log.dir.exists()


def test_the_controller_logs_what_its_trackers_mark_on_each_new_frame(tmp_path):
    recorder = ControllerRecorder(
        root=tmp_path, cfg=ControllerRecordingConfig(), fps=FPS, task=None, session="testing",
        shm_manager=None, overlays={("cam", "image"): ["target_mask", "target_box", "target_point"]},
    )
    recorder.log = EpisodeLog(tmp_path / "logs")
    camera = SimpleNamespace(module="cam", field="image", name="cam.image")
    mask = np.zeros((48, 64), np.uint8)
    mask[10:20, 30:40] = 1
    fields = {
        "target_mask": MaskData(value=mask),
        "target_box": BoundingBoxData(value=np.array([30, 10, 40, 20])),
        "target_point": PointData(value=np.zeros(3, np.float32)),
    }
    marked = SimpleNamespace(get=fields.get)
    empty = SimpleNamespace(get={"target_mask": MaskData(value=np.zeros((48, 64), np.uint8))}.get)

    recorder._log_overlays(camera, marked, (48, 64), 1.0)
    recorder._log_overlays(camera, marked, (48, 64), 1.0)
    recorder._log_overlays(camera, empty, (48, 64), 2.0)

    (row,) = [json.loads(line) for line in (tmp_path / "logs" / "overlays" / "cam.image.jsonl").read_text().splitlines()]
    assert row["ts"] == 1.0 and row["size"] == [48, 64]
    assert row["target_box"] == {"box": [30, 10, 40, 20]} and "target_point" not in row
    png = np.frombuffer(base64.b64decode(row["target_mask"]["mask"]), np.uint8)
    assert (cv2.imdecode(png, cv2.IMREAD_UNCHANGED) == mask).all()


def test_rows_written_outside_an_episode_are_discarded(recorder, schema_classes):
    session, sink = recorder
    obs_cls, _ = schema_classes

    session.write_row(_observation(obs_cls, t=1.0, shoulder=1.0, with_image=True))

    assert session.end_episode() is None
    assert session.paths is None


# --- export -----------------------------------------------------------------


@pytest.fixture
def exported(tmp_path, recorder, schema_classes, clock):
    """Two recorded episodes, converted to LeRobot v2.1."""
    session, sink = recorder
    obs_cls, action_cls = schema_classes
    _record_one_episode(session, sink, obs_cls, action_cls, clock, n_rows=20)
    _record_one_episode(session, sink, obs_cls, action_cls, clock, n_rows=20)

    out = tmp_path / "lerobot"
    stats = export_lerobot(session.paths.root, out, remap=False)
    return out, stats


def test_export_writes_the_layout_a_lerobot_reader_globs_for(exported):
    out, stats = exported

    assert (out / "meta" / "info.json").is_file()
    assert (out / "meta" / "episodes.jsonl").is_file()
    assert (out / "meta" / "tasks.jsonl").is_file()
    assert (out / "data" / "chunk-000" / "episode_000001.parquet").is_file()
    assert (
        out
        / "videos"
        / "chunk-000"
        / "observation.images.cam.image"
        / "episode_000001.mp4"
    ).is_file()
    assert stats.n_episodes == 2


def test_export_declares_the_codebase_version_its_readers_check(exported):
    out, _ = exported

    info = json.loads((out / "meta" / "info.json").read_text())

    assert info["codebase_version"] == "v2.1"
    assert info["fps"] == FPS
    assert info["robot_type"] == "TestRobot"
    assert info["features"]["observation.state"]["names"] == [
        "obs.arm.shoulder",
        "obs.arm.shoulder_temp",
    ]
    assert info["features"]["action"]["names"] == ["act.arm.shoulder"]


def test_export_resamples_the_native_rate_table_onto_one_grid(exported):
    """The session runs at whatever each module does; LeRobot wants row i at i/fps."""
    out, _ = exported

    table = pq.read_table(out / "data" / "chunk-000" / "episode_000000.parquet")

    # 20 rows at 100 Hz is 0.19 s, which is two slots of a 10 fps grid.
    assert table.num_rows == 2
    assert table.column("timestamp").to_pylist() == [0.0, pytest.approx(0.1)]
    assert table.column("frame_index").to_pylist() == [0, 1]
    assert table.column("index").to_pylist() == [0, 1]
    assert table.column("episode_index").to_pylist() == [0, 0]


def test_export_holds_the_last_sample_rather_than_inventing_one(exported):
    """Sample-and-hold is the only resampling that cannot fabricate a reading."""
    out, _ = exported

    table = pq.read_table(out / "data" / "chunk-000" / "episode_000000.parquet")
    state = [list(row) for row in table.column("observation.state").to_pylist()]

    # Row 10 is the last one at or before t=0.1 with rows every 0.01 s.
    assert [row[0] for row in state] == [0.0, 10.0]


def test_the_global_index_runs_across_episodes(exported):
    """LeRobot's `index` is a dataset-wide row number, not a per-episode one."""
    out, _ = exported

    second = pq.read_table(out / "data" / "chunk-000" / "episode_000001.parquet")

    assert second.column("index").to_pylist() == [2, 3]
    assert second.column("episode_index").to_pylist() == [1, 1]


def test_the_exported_video_has_one_frame_per_table_row(exported):
    """`frame_index` only means anything if row i really is video frame i."""
    import av

    out, _ = exported
    path = (
        out / "videos" / "chunk-000" / "observation.images.cam.image"
        / "episode_000000.mp4"
    )

    with av.open(str(path)) as container:
        decoded = sum(1 for _ in container.decode(video=0))

    assert decoded == 2


def test_exporting_the_same_task_twice_reuses_its_index(exported):
    out, _ = exported

    tasks = [json.loads(line) for line in
             (out / "meta" / "tasks.jsonl").read_text().splitlines()]

    assert tasks == [{"task_index": 0, "task": "put the cup down"}]


def test_an_unsealed_episode_is_not_exported(tmp_path, recorder, schema_classes, clock):
    """Its table has no final row group and its mp4 has no footer."""
    session, sink = recorder
    obs_cls, action_cls = schema_classes
    _record_one_episode(session, sink, obs_cls, action_cls, clock, n_rows=20)
    session.start_episode()
    session.write_row(_observation(obs_cls, t=session._start_ts, shoulder=1.0,
                                   with_image=True))

    stats = export_lerobot(session.paths.root, tmp_path / "out", remap=False)

    assert stats.n_episodes == 1


# --- the archive tap on the camera bus --------------------------------------


class _FakeCameraBus(CameraBus):
    """A camera bus with the hardware taken out, to exercise the archive tap."""

    is_connected = True

    def connect(self):
        pass

    def disconnect(self):
        pass

    def read(self, data_type, component_names, normalize=True):
        return {}


def _camera_cfg(**overrides):
    cfg = SimpleNamespace(
        archive_width=None,
        archive_height=None,
        resize_width=None,
        resize_height=None,
        color_mode="bgr",
    )
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


def test_a_servo_bus_is_not_asked_where_its_video_goes():
    """The archive tap belongs to cameras. Servo buses share the base class."""
    assert not issubclass(ActuatorBus, ArchivesFrames)
    assert issubclass(CameraBus, ArchivesFrames)
    assert not hasattr(ActuatorBus, "archive_sinks")


def test_a_closed_episode_does_not_resize_or_queue_the_capture():
    """Between takes the archive resize is pure waste: nothing will encode it."""
    bus = _FakeCameraBus(port="cam0", components={})
    captured = []
    bus.archive_sinks["camera"] = SimpleNamespace(
        accepting=False,
        write_frame=lambda frame, ts: captured.append((frame.shape, ts)),
    )

    stamp = bus.archive_capture(
        "camera",
        np.zeros((1520, 2028, 3), np.uint8),
        _camera_cfg(archive_width=1332, archive_height=1000),
    )

    assert captured == []
    assert bus.capture_timestamps["camera"] == stamp


def test_an_open_episode_still_queues_the_downscaled_frame():
    bus = _FakeCameraBus(port="cam0", components={})
    captured = []
    bus.archive_sinks["camera"] = SimpleNamespace(
        accepting=True,
        write_frame=lambda frame, ts: captured.append(frame.shape),
    )

    bus.archive_capture(
        "camera",
        np.zeros((1520, 2028, 3), np.uint8),
        _camera_cfg(archive_width=1332, archive_height=1000),
    )

    assert captured == [(1000, 1332, 3)]


@pytest.mark.parametrize("pix_fmt", ["rgb24", "bgr24"])
def test_the_archive_keeps_the_cameras_colour_order(tmp_path, pix_fmt):
    """The encoder converts to YUV itself rather than letting swscale do it.

    Reaching for the wrong conversion would swap red and blue in every
    episode a bgr camera records, and nothing downstream looks at a colour
    closely enough to notice.
    """
    import av

    shape = (48, 64, 3)
    red = np.zeros(shape, dtype=np.uint8)
    red[..., 2 if pix_fmt == "bgr24" else 0] = 255

    path = tmp_path / "take.mp4"
    with SharedMemoryManager() as shm_manager:
        writer = VideoWriter(
            name="cam", fps=FPS, shape=shape, preset="ultrafast",
            input_pix_fmt=pix_fmt,
        )
        sink = writer.open(shm_manager)
        writer.start_episode(str(path), 100.0)
        for i in range(3):
            sink.write_frame(red, 100.0 + i / FPS)
        stats = writer.end_episode(100.0 + 5 / FPS)
        writer.close()

    assert stats is not None and stats.n_frames > 0
    with av.open(str(path)) as container:
        decoded = next(container.decode(video=0)).to_ndarray(format="rgb24")
    r, g, b = (int(v) for v in decoded[24, 32])
    assert r > 150 and g < 80 and b < 80, f"decoded as rgb({r}, {g}, {b})"


def test_a_capture_held_across_slots_gets_a_timestamp_per_copy(tmp_path):
    """A camera slower than the grid repeats a capture to fill the gap.

    Each copy is a distinct frame to the muxer and needs its own pts. Letting
    the encoder infer one only works while no capture ever repeats, and the
    mp4 an equal pts produces is rejected outright rather than degraded.
    """
    import av

    shape = (48, 64, 3)
    fps = 10.0
    path = tmp_path / "take.mp4"
    with SharedMemoryManager() as shm_manager:
        writer = VideoWriter(name="cam", fps=fps, shape=shape, preset="ultrafast")
        sink = writer.open(shm_manager)
        writer.start_episode(str(path), 100.0)
        # One capture every 0.3 s against a 0.1 s grid: three slots apiece.
        for i in range(5):
            sink.write_frame(np.full(shape, i * 40, dtype=np.uint8), 100.0 + i * 0.3)
        stats = writer.end_episode(100.0 + 5 * 0.3)
        writer.close()

    assert stats.n_repeat > 0, "the capture rate should have forced repeats"
    assert stats.complete, "the episode did not seal"
    with av.open(str(path)) as container:
        pts = [frame.pts for frame in container.decode(video=0)]
    assert pts == sorted(set(pts)), f"duplicate or out-of-order pts: {pts}"
    assert len(pts) == stats.n_frames


def test_the_encoder_does_not_thread_by_default():
    """Left to itself x264 counts the cores and takes them from the control loop."""
    assert VideoWriter(name="cam", fps=FPS, shape=ARCHIVE_SHAPE).threads == 1


def test_the_encoder_yields_to_the_rest_of_the_robot():
    """It buffers seconds of captures; a frame the camera misses is gone.

    So when the board runs out of cores the encoder is the one that should
    wait, and it makes the time back once the motion stops.
    """
    with SharedMemoryManager() as shm_manager:
        writer = VideoWriter(name="cam", fps=FPS, shape=ARCHIVE_SHAPE)
        writer.open(shm_manager)
        encoder = os.getpriority(os.PRIO_PROCESS, writer.pid)
        writer.close()

    assert encoder > os.getpriority(os.PRIO_PROCESS, os.getpid())


class _AffinityRobot(Robot):
    """The episode-boundary handlers on a board with cores worth reserving."""

    def __init__(self, cores):
        self.recorder = SimpleNamespace(
            is_recording=False,
            episode_count=0,
            session_dir_name=None,
            next_session=0,
            end_episode=self._end,
            drop_episode=self._end,
            open_session=lambda name: None,
            start_episode=self._start,
        )
        self._seal_thread = None
        self._record_request = 0
        self._all_cores = cores
        self.modules = {"arm": SimpleNamespace(pid=11, core=None)}
        self._local_skills = {"cup": SimpleNamespace(pid=22)}
        self._bus_servers = [SimpleNamespace(pid=33, core=None)]

    def _start(self, task=None, skill=None, min_index=None, cameras=None):
        self.recorder.is_recording = True
        return 0

    def _end(self):
        self.recorder.is_recording = False

    def control_loop(self):
        pass

    def disconnect(self):
        pass


def _affinity_spy(monkeypatch):
    seen: dict[int, set[int]] = {}
    monkeypatch.setattr(
        os,
        "sched_setaffinity",
        lambda pid, mask: seen.__setitem__(pid, set(mask)),
        raising=False,
    )
    return seen


def test_an_open_episode_keeps_everything_else_off_the_encoders_core(monkeypatch):
    """The encoder confines itself to the last core; that only helps if alone.

    Every other process on the board is free to be scheduled there otherwise,
    and on this hardware the ones that would are the camera module and the
    policy skill — the two the encoder must not be competing with.
    """
    seen = _affinity_spy(monkeypatch)
    Robot._instance = None
    robot = _AffinityRobot([0, 1, 2, 3])

    robot.start_recording(SimpleNamespace(data={"request": 1}), 0.0)

    assert seen == {os.getpid(): {0, 1, 2}, 11: {0, 1, 2}, 22: {0, 1, 2}, 33: {0, 1, 2}}


def test_the_core_comes_back_once_the_encoder_has_drained(monkeypatch):
    """An idle encoder must not hold a quarter of the board.

    And it is not idle when recording stops — it is idle when the backlog
    that recording left behind is on disk, which is what the seal waits for.
    """
    seen = _affinity_spy(monkeypatch)
    Robot._instance = None
    robot = _AffinityRobot([0, 1, 2, 3])
    robot.start_recording(SimpleNamespace(data={"request": 1}), 0.0)
    seen.clear()

    robot.stop_recording(SimpleNamespace(data={"request": 2}), 0.0)
    robot._await_seal()

    assert seen == {
        os.getpid(): {0, 1, 2, 3},
        11: {0, 1, 2, 3},
        22: {0, 1, 2, 3},
        33: {0, 1, 2, 3},
    }


def test_a_board_too_small_to_spare_a_core_keeps_all_of_them(monkeypatch):
    """Below three cores the control path loses more than the encoder gains."""
    seen = _affinity_spy(monkeypatch)
    Robot._instance = None
    robot = _AffinityRobot([0, 1])

    robot.start_recording(SimpleNamespace(data={"request": 1}), 0.0)

    assert seen == {}


def test_an_open_episode_leaves_an_own_core_module_and_its_bus_server_alone(monkeypatch):
    seen = _affinity_spy(monkeypatch)
    Robot._instance = None
    robot = _AffinityRobot([0, 1, 2, 3])
    robot.modules["arm"].core = 2
    robot.modules["camera"] = SimpleNamespace(pid=12, core=None)
    robot._bus_servers[0].core = 2

    robot.start_recording(SimpleNamespace(data={"request": 1}), 0.0)

    assert seen == {os.getpid(): {0, 1}, 12: {0, 1}, 22: {0, 1}}


def _own_core_robot(cores, *wanting):
    robot = _AffinityRobot(cores)
    robot.modules = {
        name: SimpleNamespace(
            name=name,
            cfg=SimpleNamespace(own_core=name in wanting),
            execution_mode=ExecutionMode.PROCESS,
            core=None,
        )
        for name in ("left_arm", "right_arm", "camera")
    }
    return robot


def test_an_own_core_module_gets_the_core_before_the_encoders(monkeypatch):
    """The encoder confines itself to the last core of whatever it inherits."""
    seen = _affinity_spy(monkeypatch)
    Robot._instance = None
    robot = _own_core_robot([0, 1, 2, 3], "left_arm")

    robot._assign_own_cores()

    assert robot.modules["left_arm"].core == 2
    assert robot.modules["camera"].core is None
    assert seen == {0: {0, 1, 3}}


def test_a_host_without_a_core_to_spare_shares_them(monkeypatch, caplog):
    seen = _affinity_spy(monkeypatch)
    Robot._instance = None
    robot = _own_core_robot([0, 1, 2, 3], "left_arm", "right_arm")

    robot._assign_own_cores()

    assert robot.modules["left_arm"].core == 2
    assert robot.modules["right_arm"].core is None
    assert "right_arm" in caplog.text
    assert seen == {0: {0, 1, 3}}


class _SealRobot(Robot):
    """The episode-boundary handlers only: no zmq, no modules, no encoders."""

    def __init__(self, seal):
        self.recorder = SimpleNamespace(
            end_episode=seal,
            drop_episode=seal,
            open_session=lambda name, dir_name=None: self.opened.append((name, dir_name)),
            start_episode=lambda task=None, skill=None, min_index=None, cameras=None: 0,
        )
        self.opened: list[tuple] = []
        self._seal_thread = None
        self._record_request = 0
        # No cores to reserve: this robot has no encoder and no children.
        self._all_cores = []

    def control_loop(self):
        pass

    def disconnect(self):
        pass


def test_the_robot_files_the_session_under_the_name_the_controller_chose():
    Robot._instance = None
    robot = _SealRobot(lambda: None)

    robot.start_recording(
        SimpleNamespace(data={"request": 1, "session": "cups", "dir_name": "0005_2026-12-01_15_03_42_cups"}),
        0.0,
    )

    assert robot.opened == [("cups", "0005_2026-12-01_15_03_42_cups")]


@pytest.mark.parametrize("dir_name", ["../elsewhere", "a/b", ".."])
def test_a_session_name_that_leaves_the_robots_folder_is_refused(dir_name):
    """The name arrives off the wire and is joined onto a path."""
    Robot._instance = None
    robot = _SealRobot(lambda: None)

    robot.start_recording(SimpleNamespace(data={"request": 1, "dir_name": dir_name}), 0.0)

    assert robot.opened == []


def test_sealing_an_episode_does_not_block_the_control_loop():
    """A seal drains the encoder backlog, which the queue depth makes seconds.

    Held on the control loop that is seconds of an arm that stops answering,
    right as the operator finishes a take.
    """
    sealing, release = threading.Event(), threading.Event()

    def seal(*args, **kwargs):
        sealing.set()
        release.wait(10.0)

    Robot._instance = None
    robot = _SealRobot(seal)
    try:
        started_at = time.monotonic()
        robot.stop_recording(SimpleNamespace(data={"request": 1}), 0.0)
        returned_in = time.monotonic() - started_at

        assert sealing.wait(2.0), "the seal never started"
        assert returned_in < 0.5, f"stop_recording blocked for {returned_in:.2f}s"

        # An encoder holds one episode at a time, so the next take has to wait
        # even though the operator does not.
        opened = threading.Event()
        threading.Thread(
            target=lambda: (
                robot.start_recording(SimpleNamespace(data={"request": 2}), 0.0),
                opened.set(),
            ),
            daemon=True,
        ).start()
        assert not opened.wait(0.3), "a take opened while the last was still sealing"

        release.set()
        assert opened.wait(5.0), "the next take never opened"
    finally:
        release.set()
        Robot._instance = None


def test_a_repeated_stop_while_sealing_neither_waits_nor_seals_again():
    """The controller re-sends a stop until the robot acknowledges it."""
    release = threading.Event()
    seals = []

    def seal(*args, **kwargs):
        seals.append(True)
        release.wait(10.0)

    Robot._instance = None
    robot = _SealRobot(seal)
    try:
        robot.stop_recording(SimpleNamespace(data={"request": 1}), 0.0)
        started_at = time.monotonic()
        robot.stop_recording(SimpleNamespace(data={"request": 1}), 0.0)
        returned_in = time.monotonic() - started_at

        assert returned_in < 0.5, f"the repeat blocked for {returned_in:.2f}s"
        release.set()
        robot._await_seal()
        assert seals == [True]
    finally:
        release.set()
        Robot._instance = None


def test_the_archive_is_not_fed_between_episodes(recorder):
    session, sink = recorder

    assert sink.accepting is False
    session.start_episode()
    assert sink.accepting is True
    session.end_episode()
    assert sink.accepting is False


def test_the_archive_keeps_the_frame_the_sensor_produced():
    """Unset archive_* records the capture, not what the policy is fed."""
    bus = _FakeCameraBus(port="cam0", components={})
    captured = []
    bus.archive_sinks["camera"] = SimpleNamespace(
        write_frame=lambda frame, ts: captured.append(frame.shape)
    )

    bus.archive_capture("camera", np.zeros((1520, 2028, 3), np.uint8), _camera_cfg())

    assert captured == [(1520, 2028, 3)]


def test_an_archive_resolution_downscales_the_capture():
    """The knob for encoder CPU on a Pi, applied before the frame is queued."""
    bus = _FakeCameraBus(port="cam0", components={})
    captured = []
    bus.archive_sinks["camera"] = SimpleNamespace(
        write_frame=lambda frame, ts: captured.append(frame.shape)
    )

    bus.archive_capture(
        "camera",
        np.zeros((1520, 2028, 3), np.uint8),
        _camera_cfg(archive_width=1332, archive_height=1000),
    )

    assert captured == [(1000, 1332, 3)]


def test_the_observation_and_the_archive_name_the_same_instant():
    """Two stamps would put the table's frame index on the wrong frame."""
    bus = _FakeCameraBus(port="cam0", components={})
    stamps = []
    bus.archive_sinks["camera"] = SimpleNamespace(
        write_frame=lambda frame, ts: stamps.append(ts)
    )

    returned = bus.archive_capture(
        "camera", np.zeros((8, 8, 3), np.uint8), _camera_cfg()
    )

    assert stamps == [returned] == [bus.capture_timestamps["camera"]]


def test_the_archive_and_the_observation_share_one_downscale():
    """Two resizes of one capture to one size is the camera loop's worst waste."""
    bus = _FakeCameraBus(port="cam0", components={})
    captured = []
    bus.archive_sinks["camera"] = SimpleNamespace(
        write_frame=lambda frame, ts: captured.append(frame)
    )
    cfg = _camera_cfg(
        archive_width=1014,
        archive_height=760,
        resize_width=1014,
        resize_height=760,
    )

    observation = bus.archive_and_finish(
        "camera", np.zeros((1520, 2028, 3), np.uint8), cfg
    )

    assert observation.shape == (760, 1014, 3)
    assert captured[0] is observation


def test_the_colour_swap_survives_being_moved_after_the_downscale():
    """The saving is only free because the two commute. Hold them to it."""
    import cv2

    bus = _FakeCameraBus(port="cam0", components={})
    bus.archive_sinks["camera"] = SimpleNamespace(write_frame=lambda frame, ts: None)
    cfg = _camera_cfg(
        archive_width=64,
        archive_height=48,
        resize_width=64,
        resize_height=48,
        color_mode="rgb",
    )
    frame = np.random.default_rng(0).integers(0, 255, (96, 128, 3), dtype=np.uint8)

    was = cv2.resize(
        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (64, 48), interpolation=cv2.INTER_AREA
    )

    assert np.array_equal(bus.archive_and_finish("camera", frame, cfg), was)


def test_an_archive_larger_than_the_observation_still_comes_off_the_capture():
    """Sharing one downscale is only sound while both want the same size."""
    bus = _FakeCameraBus(port="cam0", components={})
    captured = []
    bus.archive_sinks["camera"] = SimpleNamespace(
        write_frame=lambda frame, ts: captured.append(frame.shape)
    )
    cfg = _camera_cfg(
        archive_width=1014,
        archive_height=760,
        resize_width=224,
        resize_height=224,
    )

    observation = bus.archive_and_finish(
        "camera", np.zeros((1520, 2028, 3), np.uint8), cfg
    )

    assert captured == [(760, 1014, 3)]
    assert observation.shape == (224, 224, 3)


def test_a_measured_age_and_the_configured_one_are_added_not_chosen_between():
    """They are different stages, so preferring one drops what it never saw.

    The hardware dates the exposure; the constant covers ISP, transfer and
    publish after it. Taking the larger, or the measured, silently discards the
    rest -- on a Pi 5 the sensor age is ~40 ms of a ~150 ms pipeline.
    """
    bus = _FakeCameraBus(port="cam0", components={})
    bus.capture_latency = 0.25
    bus.measured_capture_age = 0.04

    before = synced_time()
    stamp = bus.archive_capture("camera", np.zeros((8, 8, 3), np.uint8), _camera_cfg())

    assert stamp == pytest.approx(before - 0.29, abs=1e-2)


def test_receive_latency_is_subtracted_from_the_capture_stamp():
    """A frame is older than the moment the bus finished reading it."""
    bus = _FakeCameraBus(port="cam0", components={})
    bus.capture_latency = 0.25

    before = synced_time()
    stamp = bus.archive_capture("camera", np.zeros((8, 8, 3), np.uint8), _camera_cfg())

    assert stamp <= before - 0.25 + 1e-3


# --- observation sender: JPEG a frame once ---------------------------------


class _CountingBuffer:
    def __init__(self, sample):
        self._sample = sample
        self.count = 0
        self.gets = 0

    def push(self):
        self.count += 1

    def get(self):
        self.gets += 1
        return self._sample


class _ArmSample:
    def to_dict(self):
        return {
            "shoulder": {"value": 1.0, "timestamp": 0.0},
            "shoulder_temp": {"value": 41.0, "timestamp": 0.0},
        }


class _CamSample:
    def to_dict(self):
        return {
            "image": {
                "value": np.zeros(ARCHIVE_SHAPE, dtype=np.uint8),
                "timestamp": 0.0,
            }
        }


class _DeltaRobot(Robot):
    """The observation filter only: no zmq, no shared memory, no modules."""

    def __init__(self):
        self.observation_buffers = {}
        self._last_obs_count = {}
        self.recorder = None
        self.identity = None
        self._record_request = 0
        self._last_recording_sent = None
        self.skills_status_buffer = None
        self._skill_status_sent = 0
        self._events_to_send = deque()
        self._events_in_flight = deque()
        self._event_seq = 0
        self._event_stream = "run"
        self._last_preview_image_s = 0.0
        self._image_seq = 0
        self._image_acked = None
        self._last_ack_s = 0.0
        self._video_encoders = {}
        self._video_failure = None
        self._relay_codecs = frozenset()
        self._keyframe_requests = deque()
        self._passthrough = {}
        self.cfg = SimpleNamespace(preview_image_hz=30.0, preview_images_in_flight=2, preview_codec="jpeg")

    def control_loop(self):
        pass

    def disconnect(self):
        pass


@pytest.fixture
def delta_robot():
    Robot._instance = None
    robot = _DeltaRobot()
    yield robot
    Robot._instance = None


def test_an_unchanged_camera_frame_is_not_read_again(schema_classes, delta_robot):
    """The sender wakes at 200 Hz; the camera publishes at 30. Re-reading
    copies and JPEG-encodes the same 960x540 frame."""
    arm = _CountingBuffer(_ArmSample())
    cam = _CountingBuffer(_CamSample())
    delta_robot.observation_buffers = {"arm": arm, "cam": cam}
    arm.push()
    cam.push()

    first = delta_robot.get_observation()
    assert first["arm"] is not None and first["cam"] is not None
    assert arm.gets == 1 and cam.gets == 1

    second = delta_robot.get_observation()
    assert second.is_empty()
    assert arm.gets == 1 and cam.gets == 1

    arm.push()
    third = delta_robot.get_observation()
    assert third["arm"] is not None and third["cam"] is None
    assert arm.gets == 2 and cam.gets == 1


def test_an_unchanged_observation_is_not_sent_again(delta_robot):
    empty = Observation({})
    assert delta_robot._should_send_observation(empty) is True

    delta_robot._last_recording_sent = delta_robot._recording_snapshot()
    assert delta_robot._should_send_observation(empty) is False

    delta_robot._record_request = 1
    assert delta_robot._should_send_observation(empty) is True

    delta_robot._last_recording_sent = delta_robot._recording_snapshot()
    delta_robot.skills_status_buffer = SimpleNamespace(count=1)
    assert delta_robot._should_send_observation(empty) is True


def test_preview_images_are_not_sent_faster_than_preview_image_hz(schema_classes, delta_robot):
    """The episode table still sees every capture; the JPEG path does not."""
    obs = _observation(schema_classes[0], t=0.0, shoulder=1.0, with_image=True)

    first = delta_robot._preview_observation(obs)
    assert first["cam"] is not None and first["arm"] is not None

    second = delta_robot._preview_observation(obs)
    assert second["cam"] is None and second["arm"] is not None

    delta_robot._last_preview_image_s -= 1.0 / 30.0
    third = delta_robot._preview_observation(obs)
    assert third["cam"] is not None, "one period later the next frame goes out"


def _previews_sent(robot, obs, n):
    """How many of ``n`` preview periods in a row put the image on the wire."""
    sent = 0
    for _ in range(n):
        robot._last_preview_image_s -= 1.0
        if robot._preview_observation(obs)["cam"] is not None:
            robot._image_seq += 1
            sent += 1
    return sent


def test_preview_images_are_not_held_before_the_relay_confirms_one(schema_classes, delta_robot):
    """An older relay never confirms; its robot sends at preview_image_hz as before."""
    obs = _observation(schema_classes[0], t=0.0, shoulder=1.0, with_image=True)

    assert _previews_sent(delta_robot, obs, 10) == 10


def test_preview_images_wait_for_the_relay_at_the_in_flight_limit(schema_classes, delta_robot):
    obs = _observation(schema_classes[0], t=0.0, shoulder=1.0, with_image=True)
    delta_robot._image_acked = 0
    delta_robot._last_ack_s = time.monotonic()

    assert _previews_sent(delta_robot, obs, 5) == 2
    held = delta_robot._preview_observation(obs)
    assert held["cam"] is None and held["arm"] is not None, "joints still go out"

    delta_robot._image_acked = 1
    assert _previews_sent(delta_robot, obs, 5) == 1


def test_preview_images_resume_when_confirmations_stop(schema_classes, delta_robot):
    """A relay that stopped reading gets a trickle, not a frozen preview."""
    obs = _observation(schema_classes[0], t=0.0, shoulder=1.0, with_image=True)
    delta_robot._image_seq = delta_robot._image_acked = 0
    delta_robot._last_ack_s = time.monotonic()
    assert _previews_sent(delta_robot, obs, 5) == 2

    delta_robot._last_ack_s -= 1.5
    assert _previews_sent(delta_robot, obs, 5) == 2, "one more in-flight window, then wait again"


class _SentSocket:
    def __init__(self):
        self.sent = []

    def send(self, raw, flags=0):
        self.sent.append(Message.deserialize(raw))


def test_only_messages_carrying_an_image_are_numbered(schema_classes, delta_robot):
    delta_robot.state_socket = _SentSocket()
    delta_robot.disabled_modules = set()
    delta_robot._obs_compress_latency = LatencyEma()

    delta_robot.send_observation(_observation(schema_classes[0], t=0.0, shoulder=1.0, with_image=False))
    delta_robot.send_observation(_observation(schema_classes[0], t=0.1, shoulder=1.0, with_image=True))
    delta_robot.send_observation(_observation(schema_classes[0], t=0.2, shoulder=1.0, with_image=True))

    assert [m.data.get("image_seq") for m in delta_robot.state_socket.sent] == [None, 1, 2]


def test_a_module_that_advanced_is_still_sent(schema_classes, delta_robot):
    delta_robot._last_recording_sent = delta_robot._recording_snapshot()
    obs = _observation(schema_classes[0], t=0.0, shoulder=1.0, with_image=False)

    assert delta_robot._should_send_observation(obs) is True


# --- asking the robot for a boundary ---------------------------------------


class _FakeControllerRecorder:
    """What the controller asks of its own recorder, in order."""

    def __init__(self):
        self.calls: list[tuple[str, dict]] = []
        self.is_recording = False
        self.episode_index = 0
        self.session_dir_name = None
        self.episode_dir = None

    def start(self, latest, **kwargs):
        self.calls.append(("start", kwargs))
        self.is_recording = True

    def stop(self):
        self.calls.append(("stop", {}))
        self.is_recording = False

    def drop(self):
        self.calls.append(("drop", {}))
        self.is_recording = False


class _RecordingCtrl(Controller):
    """Only the recording-request machinery: no zmq, no modules, no skills.

    The controller's recorder is a fake run inline, so a test sees each
    boundary the moment the controller decides it.
    """

    def __init__(
        self, *, controller: bool = False, robot: bool = True, root: str = "recordings/controller"
    ):
        self.cfg = SimpleNamespace(
            task="put the cup down",
            recording=ControllerRecordingConfig(controller=controller, robot=robot, root=root),
        )
        self.events = {"rerecord_episode": False}
        self.last_observation = None
        self._init_recording()
        self.controller_recorder = _FakeControllerRecorder()
        self._on_controller_recorder = lambda command: command(self.controller_recorder)


def test_a_boundary_is_resent_until_the_robot_echoes_it():
    """The controller's action socket is CONFLATE, so one ask is not a boundary."""
    ctrl = _RecordingCtrl()
    ctrl.start_recording()

    assert ctrl._retry_record_request() is not None
    assert ctrl._retry_record_request() is not None

    ctrl.robot_recording["request"] = ctrl._record_request_id
    assert ctrl._retry_record_request() is None


def test_a_restarted_controller_is_not_answered_by_the_last_ones_echo():
    """The robot still echoes the previous controller's last request."""
    earlier = _RecordingCtrl()
    earlier.start_recording()
    earlier.stop_recording()
    time.sleep(0.01)

    ctrl = _RecordingCtrl()
    ctrl.robot_recording["request"] = earlier._record_request_id
    ctrl.start_recording()

    assert ctrl._retry_record_request().action_type == ActionType.RECORD_START


def test_a_newer_boundary_replaces_one_the_robot_never_answered():
    """Queued instead of replaced, a stale START would reopen the sealed episode."""
    ctrl = _RecordingCtrl()
    ctrl.start_recording()
    ctrl.stop_recording()

    assert ctrl._retry_record_request().action_type == ActionType.RECORD_STOP


def test_a_boundary_the_robot_never_answers_is_given_up_on():
    ctrl = _RecordingCtrl()
    ctrl.start_recording()
    ctrl._record_request_deadline = time.monotonic() - 1.0

    assert ctrl._retry_record_request() is None


# --- the operator's keys ----------------------------------------------------


def _press(ctrl: Controller, key: str) -> None:
    ctrl.toggle_recording_on_r(Event(EventType.KEY_DOWN, data={"key": key}))


def test_r_opens_an_episode_and_then_seals_it():
    ctrl = _RecordingCtrl()

    _press(ctrl, "r")
    assert ctrl._record_request.action_type == ActionType.RECORD_START

    # Only the robot flips this, so a toggle needs it echoed back first.
    ctrl.robot_recording["active"] = True
    _press(ctrl, "r")
    assert ctrl._record_request.action_type == ActionType.RECORD_STOP


@pytest.mark.parametrize("key", ["delete", "backspace"])
def test_delete_throws_the_episode_away_under_either_name(key):
    """A laptop's delete key is backspace; only full-size boards send delete."""
    ctrl = _RecordingCtrl()
    ctrl.start_recording()

    _press(ctrl, key)

    assert ctrl._record_request.action_type == ActionType.RECORD_DROP
    assert ctrl.events["rerecord_episode"] is True
    assert ctrl.episode_over.is_set()


def test_the_gripper_keys_do_not_touch_recording():
    """``x`` closes the gripper now, so it must not discard the take too."""
    ctrl = _RecordingCtrl()
    ctrl.start_recording()
    opened = ctrl._record_request

    _press(ctrl, "x")
    _press(ctrl, "z")

    assert ctrl._record_request is opened


# --- where an episode records -----------------------------------------------


def _starts(ctrl: _RecordingCtrl) -> list[dict]:
    return [kwargs for name, kwargs in ctrl.controller_recorder.calls if name == "start"]


def test_a_controller_only_episode_never_asks_the_robot():
    ctrl = _RecordingCtrl(controller=True, robot=False)

    ctrl.start_recording(session="cups")

    assert ctrl._record_request is None
    (start,) = _starts(ctrl)
    assert start["session"] == "cups" and start["dir_name"] is None
    assert ctrl.recording_state["active"] is True
    assert ctrl.recording_state["enabled"] is True


def test_a_robot_only_episode_leaves_the_controller_recorder_alone():
    ctrl = _RecordingCtrl(controller=False, robot=True)

    ctrl.start_recording()
    ctrl._open_pending_controller_episode()
    ctrl.stop_recording()

    assert ctrl.controller_recorder.calls == []
    assert ctrl._record_request.action_type == ActionType.RECORD_STOP


def test_with_both_sides_the_controller_files_its_take_under_the_robots():
    """Same session directory, same episode index: the two datasets line up."""
    ctrl = _RecordingCtrl(controller=True, robot=True)
    ctrl.robot_recording["enabled"] = True
    ctrl.start_recording()

    ctrl.robot_recording["request"] = ctrl._record_request_id
    ctrl._open_pending_controller_episode()
    assert _starts(ctrl) == [], "an echo while the last take seals is not an open episode"

    ctrl.robot_recording.update(active=True, episode=3, session="0002_abcdef_cups")
    ctrl._open_pending_controller_episode()

    (start,) = _starts(ctrl)
    assert (start["dir_name"], start["index"]) == ("0002_abcdef_cups", 3)


def test_a_robot_that_cannot_record_leaves_the_controller_on_its_own_numbering():
    ctrl = _RecordingCtrl(controller=True, robot=True)
    ctrl.robot_recording["enabled"] = False
    ctrl.start_recording()

    ctrl.robot_recording["request"] = ctrl._record_request_id
    ctrl._open_pending_controller_episode()

    (start,) = _starts(ctrl)
    assert start["dir_name"] is None and start["index"] is None


def test_a_robot_that_never_answers_does_not_hold_the_controller_back():
    ctrl = _RecordingCtrl(controller=True, robot=True)
    ctrl.start_recording()
    request_id, _, start = ctrl._pending_controller_start
    ctrl._pending_controller_start = (request_id, time.monotonic() - 1.0, start)

    ctrl._open_pending_controller_episode()

    (start,) = _starts(ctrl)
    assert start["dir_name"] is None


ROBOT_DIR = "Arm1Robot_raspberrypi1_a3b4c5"


def _per_robot_ctrl(tmp_path, *, controller=True, robot=True, next_session=None) -> _RecordingCtrl:
    ctrl = _RecordingCtrl(controller=controller, robot=robot, root=str(tmp_path))
    ctrl.robot_recording.update(enabled=True, robot_dir=ROBOT_DIR, next_session=next_session)
    return ctrl


def _sent_start(ctrl: _RecordingCtrl) -> dict:
    return ctrl._record_request.data


@pytest.mark.parametrize(
    "on_controller, robot_next, expected",
    [(None, 7, 7), ("0009_2026-11-30_10_00_00", 3, 10), ("0004_71c1f5_Arm1Robot", None, 5)],
)
def test_the_session_number_clears_both_sides(tmp_path, on_controller, robot_next, expected):
    """A missing number on one side then means that side was not recording."""
    if on_controller:
        (tmp_path / ROBOT_DIR / on_controller).mkdir(parents=True)
    ctrl = _per_robot_ctrl(tmp_path, next_session=robot_next)

    ctrl.start_recording()

    dir_name = _sent_start(ctrl)["dir_name"]
    assert parse_session_dir(dir_name)[0] == expected
    assert ctrl._pending_controller_start[2]["dir_name"] == dir_name


def test_one_run_keeps_its_session_until_it_is_renamed(tmp_path):
    ctrl = _per_robot_ctrl(tmp_path, robot=True, controller=False, next_session=2)
    ctrl.start_recording(session="cups")
    first = _sent_start(ctrl)["dir_name"]

    ctrl.start_recording()
    assert _sent_start(ctrl)["dir_name"] == first

    ctrl.robot_recording["next_session"] = 3
    ctrl.start_recording(session="plates")
    renamed = _sent_start(ctrl)
    assert parse_session_dir(first)[::2] == (2, "cups")
    assert parse_session_dir(renamed["dir_name"])[::2] == (3, "plates")
    assert renamed["session"] == "plates"


def test_a_controller_only_take_skips_the_episodes_the_robot_recorded(tmp_path):
    ctrl = _per_robot_ctrl(tmp_path, controller=True, robot=False, next_session=0)
    ctrl.start_recording()
    (start,) = _starts(ctrl)
    ctrl.controller_recorder.calls.clear()
    ctrl.controller_recorder.is_recording = False

    ctrl.robot_recording.update(session=start["dir_name"], episode=4)
    ctrl.start_recording()

    (again,) = _starts(ctrl)
    assert again["dir_name"] == start["dir_name"] and again["min_index"] == 4


def test_the_robot_is_told_which_episodes_the_controller_recorded_alone(tmp_path):
    ctrl = _per_robot_ctrl(tmp_path, next_session=0)
    ctrl.start_recording()
    ctrl.controller_recorder.session_dir_name = _sent_start(ctrl)["dir_name"]
    ctrl.controller_recorder.episode_index = 3

    ctrl.start_recording()

    assert _sent_start(ctrl)["min_episode"] == 3


def test_a_robot_that_does_not_name_its_folder_keeps_the_flat_layout(tmp_path):
    """An older robot allocates the session itself; the controller follows it."""
    ctrl = _RecordingCtrl(controller=True, robot=True, root=str(tmp_path))

    ctrl.start_recording()

    assert _sent_start(ctrl)["dir_name"] is None
    assert ctrl._robot_recordings_root() == tmp_path


def test_a_switch_flipped_mid_take_still_lets_stop_reach_both_sides():
    """The switches pick the next episode; the open one seals where it started."""
    ctrl = _RecordingCtrl(controller=True, robot=False)
    ctrl.start_recording()

    ctrl.set_recording_targets(controller=False, robot=True)
    ctrl.redo_recording()

    assert [name for name, _ in ctrl.controller_recorder.calls] == ["start", "drop"]
    assert ctrl._record_request is None
    assert ctrl.recording_targets == {"controller": False, "robot": True}


def test_with_both_switches_off_nothing_would_record():
    ctrl = _RecordingCtrl(controller=False, robot=False)

    ctrl.start_recording()

    assert ctrl._record_request is None and ctrl.controller_recorder.calls == []
    assert ctrl.recording_state["enabled"] is False
    assert recording_status(ctrl.recording_state) == "not recording (both switches off)"


def test_the_status_line_names_the_sides_recording():
    ctrl = _RecordingCtrl(controller=True, robot=True)
    ctrl.robot_recording.update(enabled=True)
    assert recording_status(ctrl.recording_state) == "paused, 0 recorded (robot+controller)"

    ctrl.robot_recording.update(active=True, episode=2)
    assert recording_status(ctrl.recording_state) == "REC episode 2 (robot)"


def test_the_switches_are_flipped_by_a_ui_command():
    ctrl = _RecordingCtrl(controller=False, robot=True)

    ctrl.handle_ui_command(UICommand(UICommandType.RECORD_TARGETS, {"controller": True}))

    assert ctrl.recording_targets == {"controller": True, "robot": True}


def test_a_relative_recordings_root_lives_in_the_project(tmp_path, monkeypatch):
    monkeypatch.setenv("SOLARIAN_PROJECT_PATH", str(tmp_path))

    assert project_path(ControllerRecordingConfig().root) == tmp_path / "recordings" / "controller"
    assert project_path(RecordingConfig().root) == tmp_path / "recordings" / "robot"
    assert project_path("/elsewhere") == Path("/elsewhere")


class _FakePygame:
    """Just the name table: pygame reports named keys as words, not chars."""

    NAMES = {1: "a", 2: "space", 3: "delete", 4: "backspace", 5: "left shift", 6: "f1"}

    class key:  # noqa: N801 - mirrors pygame's own lowercase module name
        @staticmethod
        def name(code: int) -> str:
            return _FakePygame.NAMES[code]


@pytest.mark.parametrize(
    "code, expected",
    [(1, "a"), (2, "space"), (3, "delete"), (4, "backspace"), (5, None), (6, None)],
)
def test_the_window_passes_through_the_named_keys_bindings_use(code, expected):
    """Dropping every multi-character name loses space and delete with it."""
    gui = object.__new__(ControllerGUI)
    gui._pygame = _FakePygame

    assert gui._event_char(code) == expected
