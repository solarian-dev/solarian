"""Camera previews as video: the codec, and the robot, relay and controller that use it."""

from __future__ import annotations

import struct
from collections import deque
from fractions import Fraction
from types import SimpleNamespace

import av
import cv2
import numpy as np
import pytest

from solarian.core.action import Action, ModuleAction
from solarian.core.clock_sync import LatencyEma
from solarian.core.controller import Controller
from solarian.core.data import ImageData, PosData
from solarian.core.message import Message
from solarian.core.observation import ModuleObs, Observation, SensorField
from solarian.core.preview_codec import (
    PreviewDecoder,
    PreviewEncoder,
    VideoReceiver,
    avc_decoder_config,
    nal_units,
    starts_whole,
    to_avcc,
)
from solarian.core.robot import Robot
from solarian.core.server import RelayServer

SHAPE = (120, 160, 3)


def _scene(i: int, shape=SHAPE) -> np.ndarray:
    """Smooth shading with a disc moving across it."""
    h, w = shape[:2]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    image = np.stack(
        [
            128 + 100 * np.sin((x + i * 3) / 20),
            128 + 100 * np.cos(y / 15),
            128 + 60 * np.sin((x + y) / 25 + i / 5),
        ],
        axis=-1,
    ).astype(np.uint8)
    cv2.circle(image, ((10 + i * 4) % w, h // 2), 15, (240, 240, 240), -1)
    return image


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(255.0**2 / mse)


def _stream(n: int, *, keyframes_at=(), shape=SHAPE):
    encoder = PreviewEncoder(shape[1], shape[0], fps=15, bitrate_kbps=1500)
    frames = []
    for i in range(n):
        if i in keyframes_at:
            encoder.request_keyframe()
        frames.append(encoder.encode(_scene(i, shape), 100.0 + i / 15))
    return frames


# --- the codec ---------------------------------------------------------------


def test_each_frame_is_one_packet_that_decodes_close_to_the_original():
    frames = _stream(30)
    decoder = PreviewDecoder("h264")

    assert all(f is not None for f in frames), "zerolatency: nothing is held back"
    decoded = [decoder.decode(f.data, seq=i, key=f.key, refresh=f.refresh) for i, f in enumerate(frames)]

    assert frames[0].key and frames[0].refresh == 0 and starts_whole(frames[0].data, "h264")
    assert all(d is not None for d in decoded), "a receiver from the start shows every frame"
    assert min(_psnr(d, _scene(i)) for i, d in enumerate(decoded)) > 30.0


def test_keyframes_after_the_first_are_intra_refreshes_unless_requested():
    frames = _stream(40, keyframes_at=(20,))
    keys = [(i, f.refresh) for i, f in enumerate(frames) if f.key]

    assert keys[0] == (0, 0)
    assert (15, 15) in keys, "a refresh is a keyframe a receiver needs a period more for"
    assert (20, 0) in keys and starts_whole(frames[20].data, "h264"), "a requested one is an IDR"


def test_a_receiver_joining_mid_stream_waits_for_a_whole_picture():
    frames = _stream(40)
    decoder = PreviewDecoder("h264")

    shown = [
        i for i, f in enumerate(frames)
        if i >= 5 and decoder.decode(f.data, seq=i, key=f.key, refresh=f.refresh) is not None
    ]

    assert shown[0] == 30, "the refresh starting at 15 is whole 15 frames later"


def test_a_lost_packet_holds_the_last_picture_until_a_keyframe():
    frames = _stream(30, keyframes_at=(20,))
    decoder = PreviewDecoder("h264")

    results = {
        i: decoder.decode(f.data, seq=i, key=f.key, refresh=f.refresh)
        for i, f in enumerate(frames)
        if i != 10
    }

    assert results[9] is not None
    assert all(results[i] is None for i in range(11, 20)), "nothing built on the missing frame"
    assert decoder.waiting is False and results[20] is not None
    assert _psnr(results[20], _scene(20)) > 30.0


def test_an_odd_sized_camera_comes_back_its_own_size():
    shape = (121, 161, 3)
    (frame,) = _stream(1, shape=shape)
    receiver = VideoReceiver()
    obs = {"cam": {"image": {"value": frame.data, "timestamp": 1.0}}}

    out = receiver.decode(obs, {"cam.image": {"codec": "h264", "seq": 1, "key": True, "refresh": 0, "shape": [121, 161]}})

    assert out["cam"]["image"]["value"].shape == shape
    assert isinstance(obs["cam"]["image"]["value"], bytes), "the message itself is left as it arrived"


def test_a_camera_without_a_whole_picture_is_left_out_and_asks_for_a_keyframe():
    frames = _stream(3)
    receiver = VideoReceiver()
    obs = {"cam": {"image": {"value": frames[2].data, "timestamp": 1.0}}, "arm": {"j": {"value": 1.0, "timestamp": 1.0}}}

    out = receiver.decode(obs, {"cam.image": {"codec": "h264", "seq": 3, "key": False, "shape": list(SHAPE[:2])}})

    assert "cam" not in out and "arm" in out, "receivers replace a module whole; it keeps its last frame"
    assert receiver.waiting_keys == ("cam.image",)


def test_a_keyframe_converts_to_what_webcodecs_reads():
    (frame,) = _stream(1)

    codec, description = avc_decoder_config(frame.data)
    avcc = to_avcc(frame.data)

    assert codec.startswith("avc1.42"), "x264 ultrafast is constrained baseline"
    assert description[0] == 1 and description[4] == 0xFF
    units, offset = [], 0
    while offset < len(avcc):
        (length,) = struct.unpack(">I", avcc[offset:offset + 4])
        units.append(avcc[offset + 4:offset + 4 + length])
        offset += 4 + length
    assert offset == len(avcc)
    assert [u[0] & 0x1F for u in units if u[0] & 0x1F in (5, 7, 8)] == [5], "parameter sets ride in the description"
    assert len(nal_units(frame.data)) > len(units)


@pytest.mark.skipif("libx265" not in av.codecs_available, reason="PyAV built without libx265")
def test_h265_from_a_camera_decodes():
    ctx = av.CodecContext.create("libx265", "w")
    ctx.width, ctx.height, ctx.pix_fmt = SHAPE[1], SHAPE[0], "yuv420p"
    ctx.time_base = Fraction(1, 15)
    ctx.options = {"x265-params": "log-level=none:bframes=0", "preset": "ultrafast", "tune": "zerolatency"}
    packets = []
    for i in range(10):
        frame = av.VideoFrame.from_ndarray(_scene(i), format="rgb24").reformat(format="yuv420p")
        frame.pts = i
        packets.extend(ctx.encode(frame))
    decoder = PreviewDecoder("hevc")

    pictures = [decoder.decode(bytes(p), seq=i, key=p.is_keyframe) for i, p in enumerate(packets)]

    assert starts_whole(bytes(packets[0]), "hevc")
    assert all(p is not None for p in pictures)
    assert _psnr(pictures[-1], _scene(len(packets) - 1)) > 28.0


# --- the robot, relay and controller ------------------------------------------


@pytest.fixture
def schema():
    previous = (
        Observation._active_subclass,
        ModuleObs._active_subclass,
        Action._active_subclass,
        ModuleAction._active_subclass,
    )

    class _ArmObs(ModuleObs):
        shoulder = SensorField(PosData(path=("arm", "shoulder", "pos")))

    class _CamObs(ModuleObs):
        image = SensorField(ImageData(path=("cam", "sensor", "rgb"), shape=SHAPE))

    class _Obs(Observation):
        arm = _ArmObs()
        cam = _CamObs()

    yield _Obs

    (
        Observation._active_subclass,
        ModuleObs._active_subclass,
        Action._active_subclass,
        ModuleAction._active_subclass,
    ) = previous


def _obs(obs_cls, i: int):
    return obs_cls(
        {
            "arm": {"shoulder": {"value": float(i), "timestamp": 100.0 + i / 15}},
            "cam": {"image": {"value": _scene(i), "timestamp": 100.0 + i / 15}},
        }
    )


class _Wire:
    def __init__(self):
        self.sent: list[bytes] = []

    def send(self, raw, flags=0):
        self.sent.append(raw)

    def messages(self):
        return [Message.deserialize(raw) for raw in self.sent]


class _VideoRobot(Robot):
    """The send path only: no zmq, no shared memory, no modules."""

    def __init__(self):
        self.recorder = None
        self.identity = None
        self._record_request = 0
        self.skills_status_buffer = None
        self._skill_status_sent = 0
        self._events_to_send = deque()
        self._events_in_flight = deque()
        self._event_seq = 0
        self._event_stream = "run"
        self.disabled_modules = set()
        self._obs_compress_latency = LatencyEma()
        self._image_seq = 0
        self._image_acked = None
        self._relay_codecs = frozenset()
        self._video_encoders = {}
        self._video_seq = {}
        self._keyframe_requests = deque()
        self._last_forced_keyframe = {}
        self._video_failure = None
        self._passthrough = {}
        self.cfg = SimpleNamespace(
            preview_codec="h264",
            preview_image_hz=15.0,
            preview_images_in_flight=2,
            preview_bitrate_kbps=1500,
            preview_encoder="libx264",
        )
        self.state_socket = _Wire()

    def control_loop(self):
        pass

    def disconnect(self):
        pass


@pytest.fixture
def video_robot():
    Robot._instance = None
    yield _VideoRobot()
    Robot._instance = None


def test_the_robot_sends_jpeg_until_the_relay_says_it_reads_h264(schema, video_robot):
    video_robot.send_observation(_obs(schema, 0))
    video_robot._relay_codecs = frozenset({"jpeg", "h264", "hevc"})
    video_robot.send_observation(_obs(schema, 1))
    video_robot.send_observation(_obs(schema, 2))

    first, second, third = video_robot.state_socket.messages()
    assert "video" not in first.data
    assert cv2.imdecode(np.frombuffer(first.data["observation"]["cam"]["image"]["value"], np.uint8), 1) is not None
    assert second.data["video"] == {"cam.image": {"codec": "h264", "seq": 1, "key": True, "refresh": 0, "shape": [120, 160]}}
    assert third.data["video"]["cam.image"]["seq"] == 2 and not third.data["video"]["cam.image"]["key"]
    assert third.data["image_seq"] == 3, "the relay's confirmations still count every image message"


def test_a_keyframe_asked_for_repeatedly_is_forced_once_per_round_trip(schema, video_robot):
    video_robot._relay_codecs = frozenset({"h264"})
    for i in range(3):
        video_robot.send_observation(_obs(schema, i))
    for i in range(3, 6):
        video_robot._keyframe_requests.append("cam.image")
        video_robot.send_observation(_obs(schema, i))

    keys = [m.data["video"]["cam.image"]["key"] for m in video_robot.state_socket.messages()]
    assert keys == [True, False, False, True, False, False]


def test_an_encoder_that_cannot_open_falls_back_to_jpeg(schema, video_robot):
    video_robot._relay_codecs = frozenset({"h264"})
    video_robot.cfg.preview_encoder = "no_such_encoder"

    video_robot.send_observation(_obs(schema, 0))
    video_robot.send_observation(_obs(schema, 1))

    assert [("video" in m.data) for m in video_robot.state_socket.messages()] == [False, False]
    assert video_robot._video_failure is not None


def _relay(host=None):
    relay = RelayServer.__new__(RelayServer)
    relay._processors = {}
    relay.skill_host = host
    relay._logged_absent_robot = False
    relay.robot_cmd_sender = _Wire()
    relay.client_state_sender = _Wire()
    relay._images_received = relay._images_confirmed = (0, 0)
    relay._video = VideoReceiver()
    relay._keyframes_wanted = ()
    return relay


def _video_messages(schema, n, *, robot_cls=_VideoRobot):
    Robot._instance = None
    robot = robot_cls()
    robot._relay_codecs = frozenset({"h264"})
    for i in range(n):
        robot.send_observation(_obs(schema, i))
    Robot._instance = None
    return robot.state_socket.sent


def test_the_relay_forwards_video_untouched_and_says_it_reads_it(schema):
    relay = _relay()
    raws = _video_messages(schema, 3)

    for raw in raws:
        relay._relay_robot_message(raw)
    relay._confirm_images()

    assert relay.client_state_sender.sent == raws
    (ack,) = relay.robot_cmd_sender.messages()
    assert set(ack.data["codecs"]) >= {"jpeg", "h264", "hevc"} and ack.data["obs_ack"] == 3
    assert "keyframe" not in ack.data, "nothing here decodes, so nothing waits"


class _Host:
    hosting = True

    def __init__(self):
        self.observations = []

    def drain_status_records(self):
        return []

    def put_observation(self, observation):
        self.observations.append(observation)


def test_a_relay_hosting_a_skill_decodes_video_and_asks_for_what_it_missed(schema):
    host = _Host()
    relay = _relay(host)
    raws = _video_messages(schema, 4)

    relay._relay_robot_message(raws[0])
    relay._relay_robot_message(raws[2])
    relay._confirm_images()

    first = host.observations[0]
    assert _psnr(first["cam"]["image"].value, _scene(0)) > 30.0
    assert host.observations[1]["cam"] is None, "after the gap it keeps the last whole frame"
    (ack,) = relay.robot_cmd_sender.messages()
    assert ack.data["keyframe"] == ["cam.image"]


def _receiving_controller(messages):
    ctrl = Controller.__new__(Controller)
    ctrl._obs_latency = LatencyEma()
    ctrl._obs_age_latency = LatencyEma()
    ctrl.telemetry = {}
    ctrl.last_observation = {}
    ctrl.observation_buffers = {}
    ctrl.controller_recorder = None
    ctrl._robot_event_stream = "run"
    ctrl._robot_event_seq = 0
    ctrl._robot_disabled = set()
    ctrl._video = VideoReceiver()
    ctrl._keyframes_wanted = ()
    payloads = list(messages)
    ctrl.state_socket = SimpleNamespace(recv=lambda flags=0: payloads.pop(0))
    for _ in messages:
        ctrl.get_state()
    return ctrl


def test_the_controller_decodes_video_in_get_state(schema):
    raws = _video_messages(schema, 3)

    ctrl = _receiving_controller(raws)

    assert _psnr(ctrl.last_observation["cam"]["image"].value, _scene(2)) > 30.0
    assert ctrl.last_observation["arm"]["shoulder"].value == 2.0
    assert ctrl._keyframes_wanted == ()


def test_a_controller_that_lost_a_frame_asks_the_robot_for_a_keyframe(schema):
    raws = _video_messages(schema, 3)

    ctrl = _receiving_controller([raws[0], raws[2]])

    assert _psnr(ctrl.last_observation["cam"]["image"].value, _scene(0)) > 30.0, "the last whole frame"
    assert ctrl.last_observation["arm"]["shoulder"].value == 2.0, "joints are not held back"
    assert ctrl._keyframes_wanted == ("cam.image",)
