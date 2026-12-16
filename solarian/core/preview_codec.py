"""Camera previews as low-latency video, and the decoding of H.264 and H.265.

A JPEG per frame costs 40-90 KB at 1014x760; an H.264 stream of the same
camera costs a few KB per frame, because each frame only encodes what changed.
That difference is what lets a robot behind a home upload send a live preview,
and what lets a hosted controller stream to a browser on a slow link.

The state of a stream lives with whoever sends or receives it, one encoder or
decoder per camera: :meth:`ImageData.compress` works on one frame at a time
and cannot hold it.

Packets are Annex B. A keyframe carries its parameter sets inline, so a
receiver that joins late, or lost packets, starts again at the next one.
The encoder uses intra refresh rather than periodic IDRs: each frame carries a
column of intra blocks and the picture is renewed over ``refresh`` frames,
so no single frame is large enough to stall a slow link. Such a refresh
starts at a packet flagged as a keyframe that is not an IDR; a receiver
starting there has a whole picture only ``refresh`` frames later.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from fractions import Fraction

import av
import cv2
import numpy as np

logger = logging.getLogger(__name__)

#: Codecs :class:`PreviewDecoder` reads, by their name on the wire.
DECODABLE = ("h264", "hevc")

# FFmpeg's AVColorSpace values for BT.601, the matrix OpenCV's I420
# conversions use and the one the encoder declares.
_BT601 = (5, 6)
_SMPTE170M = 6


@dataclass(frozen=True)
class EncodedFrame:
    """One frame of a stream: an Annex B access unit."""

    data: bytes
    key: bool
    #: Frames after this keyframe until a receiver starting here has a whole
    #: picture: 0 for an IDR, the refresh period for an intra refresh.
    refresh: int = 0


def nal_units(data: bytes) -> list[bytes]:
    """The NAL units of an Annex B access unit, without their start codes.

    Emulation prevention keeps ``00 00 01`` out of a unit's payload, so the
    start codes can be found without parsing. A unit never ends in a zero
    byte; zeros before a start code are its 4-byte form or padding.
    """
    units = []
    i = data.find(b"\x00\x00\x01")
    while i >= 0:
        start = i + 3
        i = data.find(b"\x00\x00\x01", start)
        unit = data[start:] if i < 0 else data[start:i]
        unit = unit.rstrip(b"\x00")
        if unit:
            units.append(unit)
    return units


def _nal_type(unit: bytes, codec: str) -> int:
    return (unit[0] >> 1) & 0x3F if codec == "hevc" else unit[0] & 0x1F


def starts_whole(data: bytes, codec: str) -> bool:
    """Whether decoding can start at this access unit with nothing before it.

    An H.264 IDR (type 5), or an H.265 IRAP picture (types 16-21).
    """
    for unit in nal_units(data):
        kind = _nal_type(unit, codec)
        if (codec == "hevc" and 16 <= kind <= 21) or (codec != "hevc" and kind == 5):
            return True
    return False


def parameter_sets(data: bytes, codec: str = "h264") -> list[bytes]:
    """The SPS and PPS (and H.265 VPS) an access unit carries, in order."""
    wanted = (32, 33, 34) if codec == "hevc" else (7, 8)
    return [unit for unit in nal_units(data) if _nal_type(unit, codec) in wanted]


def avc_decoder_config(data: bytes) -> tuple[str, bytes] | None:
    """The WebCodecs ``codec`` string and avcC ``description`` of an H.264 keyframe.

    ``None`` when the access unit carries no SPS and PPS.
    """
    sps = [u for u in parameter_sets(data) if _nal_type(u, "h264") == 7]
    pps = [u for u in parameter_sets(data) if _nal_type(u, "h264") == 8]
    if not sps or not pps:
        return None
    s = sps[0]
    description = bytes([1, s[1], s[2], s[3], 0xFF, 0xE0 | len(sps)])
    for unit in sps:
        description += len(unit).to_bytes(2, "big") + unit
    description += bytes([len(pps)])
    for unit in pps:
        description += len(unit).to_bytes(2, "big") + unit
    return f"avc1.{s[1]:02x}{s[2]:02x}{s[3]:02x}", description


def to_avcc(data: bytes) -> bytes:
    """An Annex B access unit as 4-byte length-prefixed NAL units, without
    the parameter sets and delimiters the avcC description carries instead."""
    out = bytearray()
    for unit in nal_units(data):
        if _nal_type(unit, "h264") in (7, 8, 9):
            continue
        out += len(unit).to_bytes(4, "big") + unit
    return bytes(out)


def _even(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    if h % 2 == 0 and w % 2 == 0:
        return image
    return np.pad(image, ((0, h % 2), (0, w % 2), (0, 0)), mode="edge")


class PreviewEncoder:
    """One camera's frames as a low-latency H.264 stream.

    ``encoder`` is an FFmpeg encoder name. With ``libx264`` every frame is one
    packet as soon as it is given, the bitrate never exceeds
    ``bitrate_kbps`` over a frame or two, and keyframes are intra refreshes
    over about a second. Another encoder (a board's hardware one) gets the
    bitrate and a keyframe a second, and its keyframes are IDRs.

    Frames are taken as 3-channel arrays and come back from
    :class:`PreviewDecoder` in the same channel order.
    """

    codec = "h264"

    def __init__(self, width: int, height: int, *, fps: float, bitrate_kbps: int, encoder: str = "libx264"):
        self.width, self.height = width, height
        self.refresh = max(1, round(fps))
        ctx = av.CodecContext.create(encoder, "w")
        ctx.width, ctx.height = width + width % 2, height + height % 2
        ctx.pix_fmt = "yuv420p"
        # Milliseconds, stamped from capture times, so rate control holds
        # when frames are skipped.
        ctx.time_base = Fraction(1, 1000)
        ctx.framerate = Fraction(self.refresh, 1)
        ctx.bit_rate = bitrate_kbps * 1000
        ctx.thread_count = 1
        ctx.gop_size = self.refresh
        ctx.max_b_frames = 0
        if encoder == "libx264":
            # A VBV buffer of two frames: the cap holds over 1/15 s at 30 fps.
            buffer_kbit = max(1, round(bitrate_kbps / self.refresh * 2))
            ctx.options = {
                "preset": "ultrafast",
                "tune": "zerolatency",
                "intra-refresh": "1",
                # A requested keyframe is a true IDR, which a decoder can start
                # at, rather than the start of another refresh.
                "forced-idr": "1",
                "x264-params": (
                    f"keyint={self.refresh}:vbv-maxrate={bitrate_kbps}:vbv-bufsize={buffer_kbit}"
                    ":repeat-headers=1:colormatrix=smpte170m:colorprim=smpte170m:transfer=smpte170m"
                ),
            }
        self._ctx = ctx
        self._intra_refresh = encoder == "libx264"
        self._idr_requested = True
        self._last_pts = -1

    def request_keyframe(self) -> None:
        """Make the next frame an IDR, for a receiver that lost packets or just joined."""
        self._idr_requested = True

    def encode(self, image: np.ndarray, timestamp: float) -> EncodedFrame | None:
        """``image`` captured at ``timestamp`` (s), or ``None`` while the encoder holds it."""
        i420 = cv2.cvtColor(_even(image), cv2.COLOR_RGB2YUV_I420)
        frame = av.VideoFrame.from_ndarray(i420, format="yuv420p")
        frame.pts = self._last_pts = max(self._last_pts + 1, int(timestamp * 1000))
        if self._idr_requested:
            frame.pict_type = av.video.frame.PictureType.I
            self._idr_requested = False
        packets = self._ctx.encode(frame)
        if not packets:
            return None
        data = b"".join(bytes(p) for p in packets)
        key = any(p.is_keyframe for p in packets)
        refresh = 0
        if key and self._intra_refresh and not starts_whole(data, self.codec):
            refresh = self.refresh
        return EncodedFrame(data=data, key=key, refresh=refresh)


class PreviewDecoder:
    """One camera's packets back to frames, in order.

    After a gap in ``seq``, or before the first keyframe, it shows nothing new
    rather than a picture built on missing references: the caller keeps the
    last whole one until a keyframe and its refresh have arrived.
    """

    def __init__(self, codec: str):
        if codec not in DECODABLE:
            raise ValueError(f"No decoder for {codec!r}; expected one of {DECODABLE}")
        self.codec = codec
        ctx = av.CodecContext.create(codec, "r")
        # Frame threads would each hold a frame back.
        ctx.thread_count = 1
        ctx.options = {"flags": "low_delay"}
        self._ctx = ctx
        self._seq: int | None = None
        self._waiting = True
        self._hold = 0

    @property
    def waiting(self) -> bool:
        """True until a keyframe arrives after a gap or the start."""
        return self._waiting

    def decode(
        self,
        data: bytes,
        *,
        seq: int,
        key: bool,
        refresh: int = 0,
        extradata: bytes | None = None,
        bgr: bool = False,
    ) -> np.ndarray | None:
        """The picture after this packet, or ``None`` while there is no whole one.

        RGB, or BGR with *bgr*. *extradata* is parameter sets (Annex B) a
        stream carries out of band, put in front of a keyframe.
        """
        frame = self.feed(data, seq=seq, key=key, refresh=refresh, extradata=extradata)
        return None if frame is None else to_array(frame, bgr=bgr)

    def feed(
        self, data: bytes, *, seq: int, key: bool, refresh: int = 0, extradata: bytes | None = None
    ) -> av.VideoFrame | None:
        """:meth:`decode` without the conversion, for the packets of a batch
        whose pictures nobody will see but the last."""
        if self._seq is not None and seq != self._seq + 1:
            self._waiting = True
        self._seq = seq
        if key:
            if extradata:
                data = extradata + data
            if refresh == 0:
                self._hold = 0
            elif self._waiting:
                self._hold = refresh
            self._waiting = False
        elif self._waiting:
            return None
        try:
            frames = self._ctx.decode(av.Packet(data))
        except av.error.FFmpegError as exc:
            logger.debug("Dropping a %s packet the decoder refused: %s", self.codec, exc)
            self._waiting = True
            return None
        if self._hold > 0:
            self._hold -= 1
            return None
        return frames[-1] if frames else None


def to_array(frame: av.VideoFrame, *, bgr: bool = False) -> np.ndarray:
    """A decoded frame as a 3-channel RGB (or BGR) array."""
    # PyAV before 12 has no colorspace; a stream that does not declare one is
    # BT.601 by FFmpeg's own default. OpenCV's conversion is BT.601 limited
    # range only: full range (yuvj420p) and BT.709 go through swscale.
    colorspace = getattr(frame, "colorspace", _SMPTE170M)
    if frame.format.name == "yuv420p" and int(colorspace) in (*_BT601, 2):
        return cv2.cvtColor(frame.to_ndarray(), cv2.COLOR_YUV2BGR_I420 if bgr else cv2.COLOR_YUV2RGB_I420)
    return frame.to_ndarray(format="bgr24" if bgr else "rgb24")


class VideoReceiver:
    """The decoders of every camera a host receives as video, keyed ``module.field``."""

    def __init__(self):
        self._decoders: dict[str, PreviewDecoder] = {}

    @property
    def waiting_keys(self) -> tuple[str, ...]:
        """Cameras with no whole picture since a gap or the start, which a
        keyframe from the sender would end sooner than its next refresh."""
        return tuple(key for key, decoder in self._decoders.items() if decoder.waiting)

    def decode(self, obs_data: dict, video: dict) -> dict:
        """``obs_data`` with each video field as pixels.

        A module whose camera has no new whole picture is left out: receivers
        replace a module wholesale, so it keeps the frame it already has.
        ``obs_data`` itself is not changed; the message it came from may
        still be forwarded as it arrived.

        A field may hold several access units, consecutive from ``seq``, when
        the sender passes a camera's own stream through at the camera's rate:
        ``sizes`` splits them and ``keys`` flags theirs. ``bgr`` marks an
        observation whose channels are BGR, which a camera's stream decodes
        out of.
        """
        out = dict(obs_data)
        for key, header in video.items():
            module_name, _, field_name = key.partition(".")
            module_data = out.get(module_name)
            if not isinstance(module_data, dict) or field_name not in module_data:
                continue
            codec = str(header.get("codec"))
            decoder = self._decoders.get(key)
            if decoder is None or decoder.codec != codec:
                if codec not in DECODABLE:
                    logger.warning("Camera '%s' arrived as %s, which this host cannot decode", key, codec)
                    out.pop(module_name)
                    continue
                decoder = self._decoders[key] = PreviewDecoder(codec)
            field = module_data[field_name]
            data = bytes(field["value"])
            sizes = header.get("sizes") or [len(data)]
            keys = header.get("keys") or [header.get("key")]
            seq = int(header["seq"])
            frame = None
            offset = 0
            for i, (size, key_unit) in enumerate(zip(sizes, keys)):
                decoded = decoder.feed(
                    data[offset : offset + int(size)],
                    seq=seq + i,
                    key=bool(key_unit),
                    refresh=int(header.get("refresh") or 0),
                    extradata=header.get("extradata"),
                )
                if decoded is not None:
                    frame = decoded
                offset += int(size)
            if frame is None:
                out.pop(module_name)
                continue
            image = to_array(frame, bgr=bool(header.get("bgr")))
            height, width = header.get("shape") or image.shape[:2]
            out[module_name] = {**module_data, field_name: {**field, "value": image[:height, :width]}}
        return out
