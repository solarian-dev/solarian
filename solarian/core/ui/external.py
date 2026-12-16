"""WebSocket front end: hand the UI to another process, in any language.

``ui=external`` turns a controller into a headless engine with a machine-readable
UI. It serves msgpack over a loopback WebSocket:

* ``hello``    — once per connection: the skills that can be started, the key
  bindings, the observation schema. Enough to build a UI without importing the
  project's Python.
* ``snapshot`` — one per frame. Pictures are rate-limited, and go to each
  viewer in the form it asked for: an H.264 stream of its own, or JPEG (the
  robot's own where the frame arrived as one).
* commands flow the other way as ``{"type": ..., "data": {...}}``, exactly the
  :class:`~solarian.core.ui.base.UICommand` wire form. Three more are the
  viewer's own and never reach the controller: ``frame_ack`` confirms a
  snapshot, ``request_keyframe`` restarts its video after a decode error, and
  ``clock_ping`` is answered with a ``clock_pong`` carrying the controller's
  synced time, so a browser can age a frame from its capture.

Frames are latest-only: a snapshot that a slow client has not picked up is
replaced rather than queued, the same choice ``ZMQ_CONFLATE`` makes on the
observation socket. A UI that stalls falls behind in freshness, never in time.
A viewer that confirms snapshots is also sent no more than ``frames_in_flight``
unconfirmed, which bounds what a slow connection lets pile up in the proxies
between here and the browser.

What a viewer is sent depends on its ``auth`` payload: ``video: ["h264"]`` for
a WebCodecs decoder, and ``frame_acks: true`` for a client that confirms
snapshots, keeps the pictures and agent state of earlier ones, and so is sent
each only when it changed. A client that says neither gets JPEG in every
picture frame and the agent in every snapshot.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import msgpack
import websockets
from websockets.asyncio.server import serve

from solarian.core.clock_sync import synced_time_ns
from solarian.core.data import encode_jpeg
from solarian.core.preview_codec import PreviewEncoder, avc_decoder_config, starts_whole, to_avcc
from solarian.core.ui.base import UICommand, UICommandType, UIImage, UISnapshot
from solarian.core.ui.overlay import mask_rings

logger = logging.getLogger(__name__)

#: How long a viewer at its in-flight limit waits for a confirmation before it
#: is sent frames again. A WebSocket loses nothing, so this only catches a
#: client that stopped confirming.
_ACK_STALL_S = 2.0
#: Encoder threads shared by every viewer. Each viewer encodes one frame at a
#: time, so this is how many viewers can encode at once.
_ENCODE_THREADS = 4
#: Commands that belong to the viewer's connection, not to the controller.
_VIEWER_COMMANDS = {"frame_ack", "request_keyframe", "clock_ping"}


class _Viewer:
    """One subscribed client: its latest-only mailbox and its own streams.

    The mailbox is filled on the event loop thread (via
    ``call_soon_threadsafe``) and emptied by the one task that owns the
    socket; a new frame overwrites a pending one, which is what
    "latest-only" means. Its encoders are only used by that task's encodes,
    one at a time.
    """

    def __init__(self, *, video: bool, frame_acks: bool):
        #: Sent an H.264 stream per camera rather than JPEG.
        self.video = video
        #: Confirms snapshots, and keeps what it was sent before.
        self.frame_acks = frame_acks
        self._pending: tuple[UISnapshot, dict] | None = None
        self.wake = asyncio.Event()
        self.confirmed = asyncio.Event()
        self.seq = 0
        self.acked = 0
        #: label -> the camera's stream for this viewer.
        self.encoders: dict = {}
        #: label -> the array last sent, to send each picture once.
        self.shown: dict[str, object] = {}
        self.agent_version: int | None = None
        self.last_image_ns = 0

    def offer(self, snapshot: UISnapshot, common: dict) -> None:
        self._pending = (snapshot, common)
        self.wake.set()

    def take(self) -> tuple[UISnapshot, dict] | None:
        pending, self._pending = self._pending, None
        return pending

    def confirm(self, seq: int) -> None:
        self.acked = max(self.acked, min(seq, self.seq))
        self.confirmed.set()


class ExternalUI:
    """Serve the UI protocol over a loopback WebSocket.

    Args:
        bind: ``host:port`` to listen on. Loopback by default: the intended peer
            is a bridge in the same container, not the public internet.
        token: Shared secret the client must present in an ``auth`` frame. A
            controller with no token accepts any local connection.
        image_fps: Cap on the frames that carry pictures, per viewer.
        hello: Payload for the one-shot ``hello`` message.
        video: ``h264`` streams video to viewers that decode it; ``jpeg``
            never does.
        video_bitrate_kbps: Ceiling of each viewer's stream of each camera.
        frames_in_flight: Snapshots a confirming viewer may have unconfirmed.
    """

    captures_keys = True

    def __init__(
        self,
        *,
        bind: str = "127.0.0.1:8700",
        token: str | None = None,
        image_fps: int = 15,
        hello: dict | None = None,
        video: str = "h264",
        video_bitrate_kbps: int = 1500,
        frames_in_flight: int = 3,
    ):
        self._token = token
        self._image_fps = image_fps
        self._image_period_ns = int(1e9 / image_fps) if image_fps else 0
        self._hello = hello or {}
        self._video = video
        self._video_bitrate_kbps = video_bitrate_kbps
        self._frames_in_flight = frames_in_flight

        self._commands: deque[UICommand] = deque(maxlen=4096)
        # label -> (width, height) of the frame the client was sent. A click
        # comes back in those pixels, which are the observation's own.
        self._sent_frame: dict[str, tuple[int, int]] = {}
        self._viewers: set[_Viewer] = set()
        self._latest: UISnapshot | None = None
        self._latest_lock = threading.Lock()
        self._broadcast_scheduled = False
        #: label -> (array, its JPEG), so a frame that arrived as pixels is
        #: encoded once for every JPEG viewer.
        self._jpegs: dict[str, tuple[object, bytes]] = {}
        self._encode_pool = ThreadPoolExecutor(_ENCODE_THREADS, thread_name_prefix="solarian-ui-encode")

        host, _, port = bind.rpartition(":")
        #: Where the server actually listens, for whoever has to connect to it.
        self.host = host or "127.0.0.1"
        self.port = int(port)

        self._loop = asyncio.new_event_loop()
        self._started = threading.Event()
        self._error: BaseException | None = None
        self._thread = threading.Thread(
            target=self._run, name="solarian-ui-external", daemon=True
        )
        self._thread.start()
        if not self._started.wait(timeout=15.0):
            raise RuntimeError(f"External UI failed to bind {bind} within 15s")
        if self._error is not None:
            raise self._error

    # -- ControllerUI ------------------------------------------------------
    def poll(self) -> list[UICommand]:
        commands = []
        while self._commands:
            commands.append(self._commands.popleft())
        return commands

    def render(self, snapshot: UISnapshot) -> None:
        with self._latest_lock:
            self._latest = snapshot
            if self._broadcast_scheduled:
                # A broadcast is already queued and will pick up this snapshot,
                # so the control loop never pays for a frame twice.
                return
            self._broadcast_scheduled = True
        self._loop.call_soon_threadsafe(self._broadcast)

    def tick(self, fps: int) -> None:
        # The event loop owns its own timing; this only paces the control loop.
        time.sleep(1.0 / fps if fps else 0.01)

    def close(self) -> None:
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5.0)
        self._encode_pool.shutdown(wait=False, cancel_futures=True)

    # -- event loop thread -------------------------------------------------
    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._start_server())
        except BaseException as exc:  # noqa: BLE001 - reported to the caller
            self._error = exc
            self._started.set()
            return
        self._started.set()
        try:
            self._loop.run_forever()
        finally:
            self._loop.close()

    async def _start_server(self) -> None:
        # compression=None: snapshot payloads are mostly JPEG or H.264, which
        # deflate cannot shrink and would only cost latency to try.
        self._server = await serve(
            self._serve_client,
            self.host,
            self.port,
            compression=None,
            max_size=1 << 20,
        )
        logger.info(
            "External UI listening on ws://%s:%s (token %s)",
            self.host,
            self.port,
            "required" if self._token else "not set",
        )

    async def _serve_client(self, connection) -> None:
        auth = await self._handshake(connection)
        if auth is None:
            return
        try:
            await connection.send(msgpack.packb({"type": "hello", "data": self._hello}))
        except websockets.exceptions.ConnectionClosed:
            # A readiness probe connects, learns the socket is up and hangs up
            # again. Letting that reach the library's handler wrapper would put a
            # traceback in the runner's log for a successful check.
            return

        # A client that only sends — the input stream, which belongs on its own
        # connection so 60 Hz samples never queue behind a picture — asks not
        # to be subscribed rather than receiving snapshots it would discard.
        viewer = None
        sender = None
        if auth.get("snapshots", True):
            viewer = _Viewer(
                video=self._video == "h264" and "h264" in (auth.get("video") or ()),
                frame_acks=bool(auth.get("frame_acks")),
            )
            self._viewers.add(viewer)
            sender = asyncio.create_task(self._send_frames(connection, viewer))
        try:
            async for raw in connection:
                message = self._decode(raw)
                if message is not None and message.get("type") in _VIEWER_COMMANDS:
                    await self._viewer_command(connection, viewer, message)
                else:
                    self._ingest(message)
        except websockets.exceptions.ConnectionClosed:
            pass
        finally:
            if viewer is not None:
                self._viewers.discard(viewer)
                sender.cancel()
            logger.info("External UI client disconnected")

    async def _handshake(self, connection) -> dict | None:
        """The client's ``auth`` payload, or ``None`` if it may not connect.

        With no token configured there is nothing to wait for, and the first
        frame is a command: an empty payload means "default preferences".
        """
        if self._token is None:
            return {}
        try:
            raw = await asyncio.wait_for(connection.recv(), timeout=10.0)
        except (asyncio.TimeoutError, websockets.exceptions.ConnectionClosed):
            return None
        message = self._decode(raw)
        data = (message.get("data") or {}) if message else {}
        if message is None or message.get("type") != "auth" or data.get("token") != self._token:
            await connection.close(code=4401, reason="unauthorized")
            logger.warning("External UI rejected an unauthenticated client")
            return None
        return data

    async def _viewer_command(self, connection, viewer: _Viewer | None, message: dict) -> None:
        data = message.get("data") or {}
        kind = message.get("type")
        if kind == "clock_ping":
            await connection.send(
                msgpack.packb({"type": "clock_pong", "data": {"t": data.get("t"), "server_ns": synced_time_ns()}})
            )
        elif viewer is None:
            return
        elif kind == "frame_ack":
            try:
                viewer.confirm(int(data.get("seq", 0)))
            except (TypeError, ValueError):
                return
        elif kind == "request_keyframe":
            label = data.get("label")
            for name, encoder in viewer.encoders.items():
                if label in (None, name):
                    encoder.request_keyframe()

    async def _send_frames(self, connection, viewer: _Viewer) -> None:
        loop = asyncio.get_running_loop()
        try:
            while True:
                await viewer.wake.wait()
                viewer.wake.clear()
                while viewer.frame_acks and viewer.seq - viewer.acked >= self._frames_in_flight:
                    viewer.confirmed.clear()
                    try:
                        await asyncio.wait_for(viewer.confirmed.wait(), _ACK_STALL_S)
                    except asyncio.TimeoutError:
                        viewer.acked = viewer.seq
                pending = viewer.take()
                if pending is None:
                    continue
                viewer.seq += 1
                payload = await loop.run_in_executor(self._encode_pool, self._payload, viewer, *pending)
                await connection.send(payload)
        except (asyncio.CancelledError, websockets.exceptions.ConnectionClosed):
            pass

    def _broadcast(self) -> None:
        with self._latest_lock:
            snapshot = self._latest
            self._latest = None
            self._broadcast_scheduled = False
        if snapshot is None or not self._viewers:
            return
        common = self._encode_snapshot(snapshot)
        for viewer in self._viewers:
            viewer.offer(snapshot, common)

    def _ingest(self, message: dict | None) -> None:
        if message is None:
            return
        try:
            command = UICommand.from_dict(message)
        except (KeyError, ValueError):
            logger.debug("External UI ignored unknown command %r", message)
            return
        if command.type is UICommandType.CLICK:
            command = self._click_in_capture_pixels(command)
        self._commands.append(command)

    def _click_in_capture_pixels(self, command: UICommand) -> UICommand:
        """Clamp a click to the frame the client was sent.

        The point is already in that frame's pixels: the picture is the
        observation image, not a resized copy of it.
        """
        point = command.data.get("point")
        sent = self._sent_frame.get(str(command.data.get("label") or ""))
        if sent is None or not point:
            return command
        try:
            px, py = float(point[0]), float(point[1])
        except (TypeError, ValueError, IndexError):
            return command
        width, height = sent
        return UICommand(
            type=command.type,
            data={
                **command.data,
                "point": [
                    min(width - 1, max(0, int(round(px)))),
                    min(height - 1, max(0, int(round(py)))),
                ],
            },
        )

    @staticmethod
    def _decode(raw) -> dict | None:
        try:
            message = msgpack.unpackb(raw if isinstance(raw, bytes) else raw.encode())
        except Exception:  # noqa: BLE001 - anything can arrive off a socket
            logger.debug("External UI could not decode a frame", exc_info=True)
            return None
        return message if isinstance(message, dict) else None

    # -- serialization -----------------------------------------------------
    def _encode_snapshot(self, snapshot: UISnapshot) -> dict:
        """What every viewer is sent alike; the pictures and the agent are theirs."""
        return {
            "t_ns": snapshot.t_ns,
            "fps": snapshot.fps,
            "sections": [
                [title, [list(row) for row in rows]] for title, rows in snapshot.sections
            ],
            "key_help": [list(row) for row in snapshot.key_help],
            "skills": {key: list(value) for key, value in snapshot.skills.items()},
            "telemetry": dict(snapshot.telemetry),
            "recording": dict(snapshot.recording),
            "status": snapshot.status,
        }

    def _payload(self, viewer: _Viewer, snapshot: UISnapshot, common: dict) -> bytes:
        """One viewer's snapshot frame. On an encoder thread."""
        data = {**common, "seq": viewer.seq, "images": self._encode_images(viewer, snapshot.images)}
        agent = snapshot.agent
        version = agent.get("version") if agent else None
        # A confirming viewer keeps the agent it was sent; without a version
        # there is no telling it is unchanged.
        if not viewer.frame_acks or version is None or version != viewer.agent_version:
            data["agent"] = agent
            viewer.agent_version = version
        return msgpack.packb({"type": "snapshot", "data": data})

    def _encode_images(self, viewer: _Viewer, images: list[UIImage]) -> list[dict]:
        now_ns = time.monotonic_ns()
        if self._image_period_ns and now_ns - viewer.last_image_ns < self._image_period_ns:
            # Dashboard frames stay at full rate; only the pixels are throttled.
            return []

        encoded = []
        for image in images:
            if viewer.frame_acks and viewer.shown.get(image.label) is image.data:
                continue
            entry = self._picture(viewer, image)
            if entry is None:
                continue
            viewer.shown[image.label] = image.data
            height, width = image.data.shape[:2]
            self._sent_frame[image.label] = (int(width), int(height))
            entry.update(
                {
                    "label": image.label,
                    "width": int(width),
                    "height": int(height),
                    "bboxes": [[float(v) for v in bbox[:4]] for bbox in image.bboxes],
                    "bbox_texts": list(image.bbox_texts),
                    # Flat [x, y, ...] rings, filled even-odd: Solarian Base's TargetOutlines.
                    "outlines": [
                        ring.round().astype(int).reshape(-1).tolist()
                        for mask in image.masks
                        for ring in mask_rings(mask)
                    ],
                }
            )
            if image.timestamp is not None:
                entry["t"] = image.timestamp
            encoded.append(entry)
        if encoded:
            viewer.last_image_ns = now_ns
        return encoded

    def _picture(self, viewer: _Viewer, image: UIImage) -> dict | None:
        """``{"video": ...}`` in the viewer's own stream, or ``{"jpeg": ...}``."""
        if viewer.video:
            try:
                return self._video_chunk(viewer, image)
            except Exception as exc:  # noqa: BLE001 - any encoder failure falls back to JPEG
                viewer.video = False
                logger.error("Cannot stream %s as H.264 (%s); sending JPEG", image.label, exc)
        # The robot's JPEG is the picture. Encoding ``data`` again would be a
        # second generation, at a size and quality the robot did not choose.
        # ``data`` is only encoded when the frame never was a JPEG.
        jpeg = image.jpeg
        if not jpeg:
            cached = self._jpegs.get(image.label)
            if cached is not None and cached[0] is image.data:
                jpeg = cached[1]
            else:
                try:
                    jpeg = encode_jpeg(image.data)
                except RuntimeError:
                    logger.debug("Could not JPEG-encode %s", image.label, exc_info=True)
                    return None
                self._jpegs[image.label] = (image.data, jpeg)
        return {"jpeg": jpeg}

    def _video_chunk(self, viewer: _Viewer, image: UIImage) -> dict | None:
        """The frame as a WebCodecs chunk of this viewer's stream of the camera.

        Only an IDR is a ``key`` chunk: WebCodecs starts a decoder at nothing
        else, and the intra refreshes that renew the picture after it are, to
        a decoder already running, ordinary frames. An IDR carries the
        ``codec`` string and avcC ``description`` to configure one with.
        """
        height, width = image.data.shape[:2]
        encoder = viewer.encoders.get(image.label)
        if encoder is None or (encoder.width, encoder.height) != (width, height):
            encoder = viewer.encoders[image.label] = PreviewEncoder(
                width, height, fps=self._image_fps or 15, bitrate_kbps=self._video_bitrate_kbps
            )
        timestamp = image.timestamp if image.timestamp is not None else time.monotonic()
        frame = encoder.encode(image.data, timestamp)
        if frame is None:
            return None
        chunk = {"data": to_avcc(frame.data), "key": starts_whole(frame.data, "h264")}
        if chunk["key"]:
            chunk["codec"], chunk["description"] = avc_decoder_config(frame.data)
        return {"video": chunk}
