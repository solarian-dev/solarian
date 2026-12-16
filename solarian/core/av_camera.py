"""A camera FFmpeg can open: an RTSP IP camera, a V4L2 device, a video file.

The reference for cameras that deliver compressed video. Each packet is
decoded for the observation and the archive, and an H.264 or H.265 packet is
also published as it arrived, which the robot sends to the relay without
encoding the picture again (``preview_passthrough``).

``port`` is anything ``ffmpeg -i`` accepts: ``rtsp://user:pass@10.0.0.20/stream1``,
``/dev/video2``, ``clips/table.mp4``.
"""

from __future__ import annotations

import logging
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np

from solarian.core.camera import Camera
from solarian.core.camera_bus import CameraBus, shows_capture
from solarian.core.camera_packets import AnnexB, CameraPacket
from solarian.core.clock_sync import synced_time
from solarian.core.configs import CameraConfig, ModuleConfig
from solarian.core.data import Data, ImageData
from solarian.core.module import Module

logger = logging.getLogger(__name__)

_PASSABLE = ("h264", "hevc")
_OPEN_TIMEOUT_S = 5.0
#: How long a live source may go silent before the bus reopens it, and how
#: long a read waits before it warns.
_READ_TIMEOUT_S = 2.0
_RECONNECT_MIN_DELAY_S = 0.1
_RECONNECT_MAX_DELAY_S = 5.0
_STOP_TIMEOUT_S = 2.0
_ROTATIONS = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, -90: cv2.ROTATE_90_COUNTERCLOCKWISE}


class AVCameraSensorConfig(CameraConfig):
    """A camera opened with FFmpeg.

    Docs: https://solarian.dev/docs/sensors
    """

    #: FFmpeg input format, for a source FFmpeg cannot guess from ``port``:
    #: ``avfoundation`` for a Mac's camera. ``/dev/video*`` is ``v4l2``.
    input_format: str | None = None
    #: FFmpeg input options. An RTSP source gets ``rtsp_transport: tcp`` (a
    #: lost UDP packet smears the picture until the next keyframe) and a V4L2
    #: device gets ``video_size``, ``framerate`` and ``input_format: h264``
    #: from ``width``, ``height`` and ``fps``, unless set here. A V4L2 camera
    #: that only sends MJPG needs ``input_format: mjpeg``; it is decoded but
    #: has nothing to pass through.
    input_options: dict[str, str] = {}
    #: For a file: play it at its own frame rate, starting over at its end.
    #: Off hands the module each frame in turn as fast as it reads them, for
    #: tests and offline replays. A live source is live either way.
    realtime: bool = True


@dataclass
class _Arrival:
    """A packet as demuxed, before the module reads the frame it belongs to."""

    data: bytes
    key: bool
    #: When it was demuxed. Monotonic.
    arrived: float
    codec: str
    width: int
    height: int
    parameter_sets: bytes


class AVCameraBus(CameraBus):
    """Demuxes and decodes on a thread of its own, so a live source's packets
    are taken off the network or the device as they come; ``read`` hands the
    module the newest frame and publishes every packet since the last read.
    """

    publishes_packets = True

    def __init__(self, port: str, components: Dict[str, "AVCamera"], calibration=None):
        super().__init__(port, components, calibration)
        self._name, camera = next(iter(components.items()))
        self._cfg: AVCameraSensorConfig = camera.cfg
        self._file = not str(port).startswith("/dev/") and Path(port).is_file()
        self._lockstep = self._file and not self._cfg.realtime
        self._thread: threading.Thread | None = None
        self._running = False
        self._cond = threading.Condition()
        #: The newest frame (BGR), when its packet arrived, and that packet.
        self._frame: tuple[np.ndarray, float, _Arrival | None] | None = None
        self._frames = 0
        self._frames_read = 0
        self._packets: list[_Arrival] = []
        self._keyframe_control = str(port).startswith("/dev/video")

    @property
    def is_connected(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def connect(self):
        if self.is_connected:
            return
        # The first open here, so a wrong URL or device fails the module's
        # start; later ones are the reader's, which retries.
        container = self._open()
        self._running = True
        self._thread = threading.Thread(
            target=self._run, args=(container,), name=f"av-camera-{self._name}", daemon=True
        )
        self._thread.start()

    def disconnect(self):
        self._running = False
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=_STOP_TIMEOUT_S)
            self._thread = None

    def _open(self):
        import av

        cfg = self._cfg
        options = dict(cfg.input_options)
        input_format = cfg.input_format
        port = str(self.port)
        if port.startswith("/dev/video"):
            input_format = input_format or "v4l2"
            options.setdefault("video_size", f"{cfg.width}x{cfg.height}")
            options.setdefault("framerate", str(cfg.fps))
            options.setdefault("input_format", "h264")
        elif port.startswith("rtsp"):
            options.setdefault("rtsp_transport", "tcp")
            options.setdefault("fflags", "nobuffer")
        return av.open(port, format=input_format, options=options, timeout=(_OPEN_TIMEOUT_S, _READ_TIMEOUT_S))

    def _run(self, container) -> None:
        delay = _RECONNECT_MIN_DELAY_S
        while self._running:
            try:
                if container is None:
                    container = self._open()
                self._stream(container)
                delay = _RECONNECT_MIN_DELAY_S
            except Exception as exc:  # noqa: BLE001 - a camera that drops is reopened, whatever the cause
                if not self._running:
                    break
                logger.warning("Camera %s (%s) dropped: %s; reopening in %.1f s", self._name, self.port, exc, delay)
                time.sleep(delay)
                delay = min(delay * 2, _RECONNECT_MAX_DELAY_S)
            finally:
                if container is not None:
                    container.close()
                container = None

    def _stream(self, container) -> None:
        """Demux and decode until the source ends; returns at a file's end."""
        from solarian.core.preview_codec import to_array

        stream = container.streams.video[0]
        ctx = stream.codec_context
        # Frame threads would each hold a frame back.
        ctx.thread_count = 1
        ctx.options = {"flags": "low_delay"}
        codec = ctx.name
        annexb = AnnexB(codec, bytes(ctx.extradata or b"")) if codec in _PASSABLE else None
        frame_s = 1.0 / float(self._cfg.fps)
        start: float | None = None
        for packet in container.demux(stream):
            if not self._running:
                return
            if packet.size == 0:
                continue
            if self._lockstep:
                with self._cond:
                    while self._running and self._frames > self._frames_read:
                        self._cond.wait(0.1)
            elif self._file:
                stamp = packet.dts if packet.dts is not None else packet.pts
                media_s = float(stamp * stream.time_base) if stamp is not None else 0.0
                if start is None:
                    start = time.monotonic() - media_s
                time.sleep(max(0.0, start + media_s - time.monotonic()) if stamp is not None else frame_s)
            arrived = time.monotonic()
            frames = ctx.decode(packet)
            arrival = None
            if annexb is not None:
                arrival = _Arrival(
                    data=annexb.convert(bytes(packet)),
                    key=bool(packet.is_keyframe),
                    arrived=arrived,
                    codec=codec,
                    width=ctx.width,
                    height=ctx.height,
                    parameter_sets=annexb.parameter_sets,
                )
            image = to_array(frames[-1], bgr=True) if frames else None
            with self._cond:
                if arrival is not None:
                    self._packets.append(arrival)
                if image is not None:
                    self._frame = (image, arrived, arrival)
                    self._frames += 1
                    self._cond.notify_all()
        if not self._file:
            raise EOFError("the stream ended")

    def read(self, data_type: type[Data], component_names: list[str], normalize: bool = True) -> Dict[str, Any]:
        if not issubclass(data_type, ImageData):
            raise ValueError(f"AVCameraBus only supports ImageData, got {data_type}")
        with self._cond:
            while self._frames == self._frames_read:
                if not self._running:
                    raise RuntimeError("Camera not connected")
                if not self._cond.wait(_READ_TIMEOUT_S):
                    logger.warning("No frame from camera %s (%s) for %.0f s", self._name, self.port, _READ_TIMEOUT_S)
            image, arrived, frame_packet = self._frame
            packets, self._packets = self._packets, []
            self._frames_read = self._frames
            self._cond.notify_all()
        # Arrival to now. The camera's own pipeline before the packet left it
        # is invisible here, and is the module's receive_latency.
        self.measured_capture_age = time.monotonic() - arrived
        cfg = self._cfg
        if cfg.rotation in _ROTATIONS:
            image = cv2.rotate(image, _ROTATIONS[cfg.rotation])
        processed = self.archive_and_finish(self._name, image, cfg)
        captured_at = self.capture_timestamps[self._name]
        for packet in packets:
            stamp = captured_at
            if packet is not frame_packet:
                stamp = synced_time() - self.capture_latency - (time.monotonic() - packet.arrived)
            self.publish_packet(
                self._name,
                CameraPacket(
                    codec=packet.codec,
                    data=packet.data,
                    key=packet.key,
                    captured_at=stamp,
                    width=packet.width,
                    height=packet.height,
                    matches_observation=shows_capture(cfg, packet.width, packet.height),
                    extradata=packet.parameter_sets if packet.key else b"",
                ),
            )
        return {self._name: processed}

    def request_keyframe(self, name: str) -> None:
        """V4L2's ``force_key_frame`` control, on a device that has it."""
        if self._keyframe_control:
            threading.Thread(target=self._force_key_frame, daemon=True).start()

    def _force_key_frame(self) -> None:
        try:
            subprocess.run(
                ["v4l2-ctl", "-d", str(self.port), "--set-ctrl=force_key_frame=1"],
                check=True,
                capture_output=True,
                timeout=1.0,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            self._keyframe_control = False
            logger.info(
                "Camera %s cannot be asked for a keyframe (%s); receivers wait for its own", self.port, exc
            )

    def is_calibrated(self) -> bool:
        return True


class AVCamera(Camera):
    """A camera opened with FFmpeg. See :class:`AVCameraBus`."""

    bus_class = AVCameraBus

    rgb_image = ImageData()


class AVCameraConfig(ModuleConfig):
    calibration_file: str | None = None
    #: An RTSP source can take seconds to answer and send its first keyframe.
    launch_timeout: float = 15.0
    sensors: dict[str, AVCameraSensorConfig] = {}


class AVCameraModule(Module):
    """A camera module for anything FFmpeg opens: RTSP, V4L2, files."""

    kind: str = "camera"

    config_class = AVCameraConfig

    camera = AVCamera()

    def control_step(self):
        """Sensor-only: frames are published by ``update_observations``."""
