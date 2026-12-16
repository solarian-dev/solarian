"""The encoded packets a camera delivers, on their way to the robot's preview.

An IP camera, a UVC camera in H.264 mode or a board's hardware pipeline hands
its bus packets that are already compressed. Decoding them for the
observation is cheap; encoding the picture again for the wire is not, and
adds a second round of artifacts. So a bus that receives packets publishes
them beside the decoded frame, and the robot puts them on the wire as they
are when the observation is that picture unchanged.

The bus runs in the camera module's process and the robot's sender in the
robot's, so packets cross through a ring in shared memory, handed to the bus
before the module forks the way the archive sink is.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from multiprocessing.managers import SharedMemoryManager

import numpy as np

from solarian.utils.shared_memory.shared_memory_util import SharedAtomicCounter
from solarian.utils.shared_memory.shared_ndarray import SharedNDArray

_CODEC_IDS = {"h264": 1, "hevc": 2}
_CODECS = {v: k for k, v in _CODEC_IDS.items()}

# Columns of a slot's metadata row. SEQ is written last and checked again
# after the copy: a slot the producer reused meanwhile is a lost packet, not
# a corrupted one.
_SEQ, _LENGTH, _EXTRA_LENGTH, _KEY, _CODEC, _WIDTH, _HEIGHT, _MATCHES, _CAPTURED_AT = range(9)

#: Largest packet a slot holds. An H.264 keyframe of a 1080p camera is around
#: 100-300 KB; a larger one is dropped and counted, and receivers wait for the
#: next keyframe.
MAX_PACKET_BYTES = 1 << 20
_MAX_EXTRADATA_BYTES = 1024

#: Slots per camera: half a second of a 30 fps camera, between two drains of
#: a sender that wakes every 5 ms.
_SLOTS = 16

#: Packets waiting for the preview, as seconds of the camera's stream, before
#: they are dropped up to the next keyframe. Reached only when the relay has
#: confirmed nothing for that long: the link cannot carry the camera's bitrate.
_BACKLOG_S = 0.5

#: Window over which a stream's bitrate and keyframe interval are reported.
_STATS_PERIOD_S = 2.0


class AnnexB:
    """A demuxed H.264 or H.265 stream's packets as Annex B, the form the wire carries.

    An mp4 file stores length-prefixed NAL units and keeps the parameter sets
    in an avcC or hvcC record; RTSP and raw elementary streams are Annex B
    already, with any out-of-band parameter sets in the same form. Parsed by
    hand rather than with FFmpeg's ``*_mp4toannexb`` filters, which older PyAV
    releases do not expose.
    """

    def __init__(self, codec: str, extradata: bytes):
        #: Bytes in each NAL unit's length prefix; 0 for a stream that is Annex B.
        self.length_size = 0
        #: The stream's out-of-band parameter sets, Annex B, for keyframes.
        self.parameter_sets = extradata
        if extradata[:1] != b"\x01":
            return
        units: list[bytes] = []
        if codec == "hevc":
            self.length_size = (extradata[21] & 3) + 1
            i = 23
            for _ in range(extradata[22]):
                count = int.from_bytes(extradata[i + 1 : i + 3], "big")
                i += 3
                for _ in range(count):
                    size = int.from_bytes(extradata[i : i + 2], "big")
                    units.append(extradata[i + 2 : i + 2 + size])
                    i += 2 + size
        else:
            self.length_size = (extradata[4] & 3) + 1
            i = 5
            for _ in range(2):
                count = extradata[i] & (0x1F if i == 5 else 0xFF)
                i += 1
                for _ in range(count):
                    size = int.from_bytes(extradata[i : i + 2], "big")
                    units.append(extradata[i + 2 : i + 2 + size])
                    i += 2 + size
        self.parameter_sets = b"".join(b"\x00\x00\x00\x01" + unit for unit in units)

    def convert(self, data: bytes) -> bytes:
        if not self.length_size:
            return data
        out = bytearray()
        i = 0
        while i + self.length_size <= len(data):
            size = int.from_bytes(data[i : i + self.length_size], "big")
            i += self.length_size
            out += b"\x00\x00\x00\x01" + data[i : i + size]
            i += size
        return bytes(out)


@dataclass(frozen=True)
class CameraPacket:
    """One access unit as the camera delivered it."""

    #: ``h264`` or ``hevc``.
    codec: str
    #: Annex B, start codes and all.
    data: bytes
    key: bool
    #: The stamp :meth:`~solarian.core.camera_bus.ArchivesFrames.archive_capture`
    #: gave the frame decoded from this packet, so the robot can tell which
    #: packet an observation shows.
    captured_at: float
    width: int
    height: int
    #: True when the observation is this picture unchanged: no rotation,
    #: resize or remap. Only then can a receiver show the packet in its place.
    matches_observation: bool
    #: Parameter sets (Annex B) of a stream that carries them out of band, as
    #: an RTSP or mp4 source does. Sent with keyframes.
    extradata: bytes = b""


class PacketRing:
    """One camera's packets, from its bus to the robot's sender."""

    def __init__(self, shm_manager: SharedMemoryManager, *, slots: int = _SLOTS, max_bytes: int = MAX_PACKET_BYTES):
        self.slots = slots
        self.max_bytes = max_bytes
        self._data = SharedNDArray.create_from_shape(shm_manager, (slots, max_bytes), np.uint8)
        self._extradata = SharedNDArray.create_from_shape(shm_manager, (slots, _MAX_EXTRADATA_BYTES), np.uint8)
        self._meta = SharedNDArray.create_from_shape(shm_manager, (slots, 9), np.float64)
        self._meta.get()[:, _SEQ] = -1
        self._written = SharedAtomicCounter(shm_manager)
        self._too_large = SharedAtomicCounter(shm_manager)
        self._keyframe_requests = SharedAtomicCounter(shm_manager)
        #: Packets the consumer has read; its process's own count.
        self._read = 0
        #: Keyframe requests the producer has acted on; its process's own count.
        self._keyframes_seen = 0

    # -- producer (the camera bus) ---------------------------------------------

    def put(self, packet: CameraPacket) -> bool:
        """Publish *packet*; False if it is larger than a slot and was dropped."""
        if packet.codec not in _CODEC_IDS:
            raise ValueError(f"Cannot pass {packet.codec!r} through; expected one of {sorted(_CODEC_IDS)}")
        length = len(packet.data)
        extra = packet.extradata[:_MAX_EXTRADATA_BYTES]
        if length > self.max_bytes:
            self._too_large.add(1)
            return False
        n = self._written.load()
        slot = n % self.slots
        meta = self._meta.get()
        meta[slot, _SEQ] = -1
        self._data.get()[slot, :length] = np.frombuffer(packet.data, dtype=np.uint8)
        self._extradata.get()[slot, : len(extra)] = np.frombuffer(extra, dtype=np.uint8)
        meta[slot, _LENGTH:] = (
            length,
            len(extra),
            packet.key,
            _CODEC_IDS[packet.codec],
            packet.width,
            packet.height,
            packet.matches_observation,
            packet.captured_at,
        )
        meta[slot, _SEQ] = n
        self._written.add(1)
        return True

    def take_keyframe_request(self) -> bool:
        """Whether the robot asked for a keyframe since the last call."""
        requests = self._keyframe_requests.load()
        if requests == self._keyframes_seen:
            return False
        self._keyframes_seen = requests
        return True

    # -- consumer (the robot's sender) ----------------------------------------

    @property
    def too_large(self) -> int:
        """Packets dropped because they did not fit a slot."""
        return self._too_large.load()

    def request_keyframe(self) -> None:
        self._keyframe_requests.add(1)

    def drain(self) -> tuple[list[CameraPacket], int]:
        """The packets published since the last drain, and how many were lost
        because the producer lapped the ring before they were read."""
        written = self._written.load()
        # The slot after the newest may be mid-write already; leave it alone.
        start = max(self._read, written - (self.slots - 1))
        lost = start - self._read
        packets = []
        meta = self._meta.get()
        for n in range(start, written):
            slot = n % self.slots
            if meta[slot, _SEQ] != n:
                lost += 1
                continue
            row = meta[slot].copy()
            data = self._data.get()[slot, : int(row[_LENGTH])].tobytes()
            extra = self._extradata.get()[slot, : int(row[_EXTRA_LENGTH])].tobytes()
            if meta[slot, _SEQ] != n:
                lost += 1
                continue
            packets.append(
                CameraPacket(
                    codec=_CODECS[int(row[_CODEC])],
                    data=data,
                    key=bool(row[_KEY]),
                    captured_at=float(row[_CAPTURED_AT]),
                    width=int(row[_WIDTH]),
                    height=int(row[_HEIGHT]),
                    matches_observation=bool(row[_MATCHES]),
                    extradata=extra,
                )
            )
        self._read = written
        return packets, lost


class PassthroughStream:
    """One camera's own packets between its ring and the wire.

    A stream cannot lose a packet and still decode, so packets go out in
    order: several to a message when the preview runs slower than the camera,
    and dropped only from one keyframe to the next. Each packet is numbered as
    it is read, dropped ones too, so receivers see the gap and hold their last
    picture. Used by the robot's sender thread only.
    """

    def __init__(self, ring: PacketRing, *, bgr: bool):
        self.ring = ring
        #: The observation is BGR, and receivers decode the camera's own
        #: packets to RGB; the wire header tells them to swap.
        self.bgr = bgr
        #: The newest packet's codec, and whether it shows the observation.
        self.codec: str | None = None
        self.matches = False
        #: Whether the robot sends this stream. An idle one is still read, to
        #: know its codec, but queues nothing and asks the camera for nothing.
        self.active = False
        self._pending: deque[tuple[int, float, CameraPacket]] = deque()
        self._numbered = 0
        self._until_key = True
        self._window_start = time.monotonic()
        self._window_bytes = 0
        self._last_key_at: float | None = None
        self._key_intervals: deque[float] = deque(maxlen=8)
        self._last_captured_at: float | None = None
        self._frame_interval = 1 / 30

    @property
    def refresh(self) -> int:
        """Frames over which a keyframe that is not an IDR renews the picture,
        taken as a second of the camera's frames: what an encoder's intra
        refresh usually spans."""
        return max(1, round(1 / self._frame_interval))

    def set_active(self, active: bool) -> None:
        if active == self.active:
            return
        self.active = active
        self._pending.clear()
        self._until_key = True
        if active:
            self.ring.request_keyframe()

    def collect(self) -> None:
        """Read what the camera published since the last call."""
        packets, lost = self.ring.drain()
        self._numbered += lost
        if lost:
            self.drop()
        now = time.monotonic()
        for packet in packets:
            self._numbered += 1
            self.codec, self.matches = packet.codec, packet.matches_observation
            self._window_bytes += len(packet.data)
            if self._last_captured_at is not None and packet.captured_at > self._last_captured_at:
                interval = packet.captured_at - self._last_captured_at
                self._frame_interval += 0.1 * (interval - self._frame_interval)
            self._last_captured_at = packet.captured_at
            if packet.key:
                if self._last_key_at is not None:
                    self._key_intervals.append(packet.captured_at - self._last_key_at)
                self._last_key_at = packet.captured_at
            if not self.active or (self._until_key and not packet.key):
                continue
            self._until_key = False
            self._pending.append((self._numbered, now, packet))
        if self._pending and now - self._pending[0][1] > _BACKLOG_S:
            self.drop()

    def drop(self) -> None:
        """Forget what is pending and resume at the camera's next keyframe."""
        self._pending.clear()
        if self.active and not self._until_key:
            self._until_key = True
            self.ring.request_keyframe()

    def take(self, captured_at: float) -> list[tuple[int, CameraPacket]] | None:
        """Pending packets up to the one decoded into the frame captured at
        *captured_at*, numbered; ``None`` if that one is not pending."""
        for i, (_, _, packet) in enumerate(self._pending):
            if packet.captured_at == captured_at:
                return [(seq, p) for seq, _, p in (self._pending.popleft() for _ in range(i + 1))]
        return None

    def status(self, ceiling_kbps: int) -> str | None:
        """A status line every couple of seconds, with what to fix if anything."""
        now = time.monotonic()
        elapsed = now - self._window_start
        if elapsed < _STATS_PERIOD_S or self.codec is None:
            return None
        kbps = self._window_bytes * 8 / 1000 / elapsed
        self._window_start, self._window_bytes = now, 0
        line = f"{self.codec}, {kbps:.0f} kbit/s"
        warnings = []
        if self._key_intervals:
            interval = sum(self._key_intervals) / len(self._key_intervals)
            line += f", keyframe every {interval:.1f} s"
            if interval > 2.0:
                warnings.append("keyframes too far apart: a receiver that loses a packet waits that long")
        if kbps > ceiling_kbps:
            warnings.append(f"above preview_bitrate_kbps ({ceiling_kbps})")
        if self.ring.too_large:
            warnings.append(f"{self.ring.too_large} packets too large to pass")
        if warnings:
            line += " - " + "; ".join(warnings) + " (lower it in the camera, or set preview_passthrough: false)"
        return line
