"""End-to-end tests for the ``ui=external`` WebSocket bridge."""

from __future__ import annotations

import asyncio
import logging
import socket

import msgpack
import numpy as np
import pytest
import websockets

from solarian.core.ui.base import UICommandType, UIImage, UISnapshot
from solarian.core.ui.external import ExternalUI

HELLO = {"controller": "TestController", "skills": [{"name": "teleop"}]}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def ui():
    served = ExternalUI(
        bind=f"127.0.0.1:{_free_port()}",
        token="s3cret",
        image_fps=1000,
        hello=HELLO,
    )
    yield served
    served.close()


def _snapshot() -> UISnapshot:
    mask = np.zeros((48, 64), dtype=np.uint8)
    mask[4:20, 8:24] = 1
    return UISnapshot(
        t_ns=123,
        fps=30,
        sections=[("obs · arm", [("j0", "0.100"), ("temp", "51.0", (240, 80, 80))])],
        images=[
            UIImage(
                label="cam/rgb",
                data=np.full((48, 64, 3), 7, dtype=np.uint8),
                bboxes=[(2, 4, 6, 8)],
                masks=[mask],
            )
        ],
        key_help=[("space", "stop all skills")],
        skills={"available": ["teleop"], "running": []},
        telemetry={"Obs latency (ms)": "12"},
        status="idle",
    )


def _url(ui: ExternalUI) -> str:
    return f"ws://{ui.host}:{ui.port}"


async def _connect(ui: ExternalUI, token: str = "s3cret"):
    connection = await websockets.connect(_url(ui))
    await connection.send(msgpack.packb({"type": "auth", "data": {"token": token}}))
    return connection


def test_hello_then_snapshot_round_trip(ui):
    async def scenario():
        async with await _connect(ui) as connection:
            hello = msgpack.unpackb(await connection.recv())
            assert hello["type"] == "hello"
            assert hello["data"] == HELLO

            # Snapshots only go out to connected clients, so render after the
            # handshake rather than before it.
            await asyncio.sleep(0.1)
            ui.render(_snapshot())
            frame = msgpack.unpackb(await asyncio.wait_for(connection.recv(), 5))

        assert frame["type"] == "snapshot"
        data = frame["data"]
        assert data["t_ns"] == 123
        assert data["sections"][0][0] == "obs · arm"
        assert data["telemetry"] == {"Obs latency (ms)": "12"}
        assert data["skills"] == {"available": ["teleop"], "running": []}

        image = data["images"][0]
        assert image["label"] == "cam/rgb"
        assert image["width"] == 64, "the frame is sent at the observation's own size"
        assert image["height"] == 48
        assert image["jpeg"][:2] == b"\xff\xd8", "JPEG SOI marker"
        assert image["bboxes"] == [[2.0, 4.0, 6.0, 8.0]], "boxes stay in observation pixels"
        (ring,) = image["outlines"]
        xs, ys = ring[0::2], ring[1::2]
        assert (min(xs), max(xs), min(ys), max(ys)) == (8, 23, 4, 19), "rings stay in observation pixels"

    asyncio.run(scenario())


def test_a_jpeg_from_the_robot_is_forwarded_unchanged(ui):
    """The browser is shown the frame the robot encoded, not a second one."""
    robot_jpeg = b"\xff\xd8" + b"robot-jpeg-q90" + b"\xff\xd9"
    snapshot = _snapshot()
    snapshot.images[0].jpeg = robot_jpeg

    async def scenario():
        async with await _connect(ui) as connection:
            await connection.recv()  # hello
            await asyncio.sleep(0.1)
            ui.render(snapshot)
            frame = msgpack.unpackb(await asyncio.wait_for(connection.recv(), 5))
        image = frame["data"]["images"][0]
        assert image["jpeg"] == robot_jpeg
        assert (image["width"], image["height"]) == (64, 48)

    asyncio.run(scenario())


def test_commands_reach_the_controller(ui):
    async def scenario():
        async with await _connect(ui) as connection:
            await connection.recv()  # hello
            await connection.send(
                msgpack.packb({"type": "key_down", "data": {"key": "t"}})
            )
            await connection.send(
                msgpack.packb(
                    {"type": "input_sample", "data": {"module": "leader_arm"}}
                )
            )
            await connection.send(msgpack.packb({"type": "nonsense", "data": {}}))
            await asyncio.sleep(0.2)

    asyncio.run(scenario())

    commands = ui.poll()
    assert [command.type for command in commands] == [
        UICommandType.KEY_DOWN,
        UICommandType.INPUT_SAMPLE,
    ], "an unknown command type is dropped, not fatal"
    assert commands[0].data == {"key": "t"}
    assert ui.poll() == [], "polling drains"


def test_a_click_is_already_in_image_pixels(ui):
    """The JPEG is the observation image, so a click needs no rescaling."""

    async def scenario():
        async with await _connect(ui) as connection:
            await connection.recv()  # hello
            await asyncio.sleep(0.1)
            ui.render(_snapshot())
            await asyncio.wait_for(connection.recv(), 5)
            await connection.send(
                msgpack.packb(
                    {"type": "click", "data": {"label": "cam/rgb", "point": [16, 12]}}
                )
            )
            await connection.send(
                msgpack.packb(
                    {"type": "click", "data": {"label": "other/image", "point": [16, 12]}}
                )
            )
            await asyncio.sleep(0.2)

    asyncio.run(scenario())

    tracked, unknown = ui.poll()
    assert tracked.data["point"] == [16, 12]
    assert tracked.data["label"] == "cam/rgb"
    assert unknown.data["point"] == [16, 12], "an unseen image has no frame to clamp to"


def test_a_send_only_client_is_not_sent_snapshots(ui):
    """The input stream asks out of the snapshot subscription it would discard."""

    async def scenario():
        connection = await websockets.connect(_url(ui))
        await connection.send(
            msgpack.packb(
                {"type": "auth", "data": {"token": "s3cret", "snapshots": False}}
            )
        )
        async with connection:
            hello = msgpack.unpackb(await connection.recv())
            assert hello["type"] == "hello"

            await asyncio.sleep(0.1)
            ui.render(_snapshot())
            await connection.send(
                msgpack.packb({"type": "input_sample", "data": {"module": "leader_arm"}})
            )
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(connection.recv(), 0.5)

    asyncio.run(scenario())

    assert [command.type for command in ui.poll()] == [UICommandType.INPUT_SAMPLE], (
        "it still sends, which is the whole point of the connection"
    )


def test_a_client_that_hangs_up_mid_handshake_is_not_an_error(ui, caplog):
    """What a readiness probe does: connect, see the socket is up, leave.

    The runner's log is how a failed session gets diagnosed, so a successful
    check must not leave a traceback in it.
    """

    async def scenario():
        connection = await _connect(ui)
        await connection.close()
        await asyncio.sleep(0.2)

    with caplog.at_level(logging.ERROR):
        asyncio.run(scenario())

    assert "connection handler failed" not in caplog.text


def test_bad_token_is_rejected(ui):
    async def scenario():
        connection = await _connect(ui, token="wrong")
        with pytest.raises(websockets.exceptions.ConnectionClosed):
            await asyncio.wait_for(connection.recv(), 5)

    asyncio.run(scenario())


def test_image_frames_are_rate_limited():
    served = ExternalUI(
        bind=f"127.0.0.1:{_free_port()}",
        image_fps=1,
        hello=HELLO,
    )

    async def scenario():
        async with await websockets.connect(_url(served)) as connection:
            await connection.recv()  # hello; no token configured
            await asyncio.sleep(0.1)

            first, second = [], []
            for target in (first, second):
                served.render(_snapshot())
                frame = msgpack.unpackb(await asyncio.wait_for(connection.recv(), 5))
                target.extend(frame["data"]["images"])
                await asyncio.sleep(0.05)
            return first, second

    try:
        first, second = asyncio.run(scenario())
    finally:
        served.close()

    assert len(first) == 1
    assert second == [], "the second frame lands inside the 1 fps image budget"


# --- viewers that confirm frames and decode video ---------------------------


def _frame(t_ns: int, image: np.ndarray | None = None, agent: dict | None = None) -> UISnapshot:
    snapshot = _snapshot()
    snapshot.t_ns = t_ns
    if image is not None:
        snapshot.images[0].data = image
        snapshot.images[0].timestamp = 100.0 + t_ns / 1000
    snapshot.agent = agent
    return snapshot


def _moving(i: int) -> np.ndarray:
    image = np.zeros((48, 64, 3), dtype=np.uint8)
    image[:, :, 0] = np.linspace(0, 255, 64, dtype=np.uint8)
    image[10:30, (i * 3) % 50 : (i * 3) % 50 + 12] = 230
    return image


async def _viewer(ui: ExternalUI, **auth):
    connection = await websockets.connect(_url(ui))
    await connection.send(msgpack.packb({"type": "auth", "data": {"token": "s3cret", **auth}}))
    await connection.recv()  # hello
    await asyncio.sleep(0.1)
    return connection


async def _next(connection, kind="snapshot", timeout=5.0) -> dict:
    while True:
        message = msgpack.unpackb(await asyncio.wait_for(connection.recv(), timeout))
        if message["type"] == kind:
            return message["data"]


def _served(**kwargs) -> ExternalUI:
    """No picture rate cap: a localhost round trip can be shorter than any cap's period."""
    return ExternalUI(bind=f"127.0.0.1:{_free_port()}", token="s3cret", image_fps=0, hello=HELLO, **kwargs)


async def _confirm(connection, seq: int) -> None:
    await connection.send(msgpack.packb({"type": "frame_ack", "data": {"seq": seq}}))


def test_a_confirming_viewer_has_at_most_n_snapshots_unconfirmed():
    ui = _served(frames_in_flight=2)

    async def scenario():
        async with await _viewer(ui, frame_acks=True) as connection:
            received = []
            for t in (1, 2, 3, 4, 5):
                ui.render(_frame(t))
                await asyncio.sleep(0.05)
            received.append(await _next(connection))
            received.append(await _next(connection))
            with pytest.raises(asyncio.TimeoutError):
                await _next(connection, timeout=0.3)
            await _confirm(connection, 1)
            received.append(await _next(connection))
            return received

    try:
        first, second, after_ack = asyncio.run(scenario())
    finally:
        ui.close()
    assert [first["seq"], second["seq"], after_ack["seq"]] == [1, 2, 3]
    assert (first["t_ns"], second["t_ns"]) == (1, 2)
    assert after_ack["t_ns"] == 5, "what arrived while it waited merged into the latest"


def _decoder(chunk: dict):
    """What a browser's VideoDecoder does with the avcC description."""
    import av

    ctx = av.CodecContext.create("h264", "r")
    ctx.extradata = chunk["description"]
    return ctx


def test_a_video_viewer_gets_a_stream_of_its_own_from_an_idr():
    ui = _served()

    async def scenario():
        async with await _viewer(ui, frame_acks=True, video=["h264"]) as first:
            chunks = []
            for i in range(3):
                ui.render(_frame(i + 1, _moving(i)))
                chunks.append((await _next(first))["images"][0])
                await _confirm(first, i + 1)
            await first.send(msgpack.packb({"type": "request_keyframe", "data": {"label": "cam/rgb"}}))
            await asyncio.sleep(0.1)
            ui.render(_frame(4, _moving(3)))
            chunks.append((await _next(first))["images"][0])
            async with await _viewer(ui, frame_acks=True, video=["h264"]) as late:
                ui.render(_frame(5, _moving(4)))
                joined = (await _next(late))["images"][0]
            return chunks, joined

    try:
        chunks, joined = asyncio.run(scenario())
    finally:
        ui.close()
    assert "jpeg" not in chunks[0]
    assert [c["video"]["key"] for c in chunks] == [True, False, False, True], "an IDR first, and on request"
    assert chunks[0]["video"]["codec"].startswith("avc1.") and "description" not in chunks[1]["video"]
    assert chunks[0]["t"] == pytest.approx(100.001), "the capture time, to age the frame by"
    decoder = _decoder(chunks[0]["video"])
    import av

    pictures = [f for c in chunks[:3] for f in decoder.decode(av.Packet(c["video"]["data"]))]
    assert [p.width for p in pictures] == [64, 64, 64], "length-prefixed chunks a WebCodecs decoder reads"
    assert joined["video"]["key"] and joined["video"]["description"], "a new viewer starts at an IDR of its own"


def test_a_viewer_that_does_not_decode_video_gets_jpeg():
    ui = _served()

    async def scenario():
        async with await _viewer(ui, frame_acks=True) as connection:
            ui.render(_frame(1, _moving(0)))
            return (await _next(connection))["images"][0]

    try:
        image = asyncio.run(scenario())
    finally:
        ui.close()
    assert image["jpeg"][:2] == b"\xff\xd8" and "video" not in image


def test_a_jpeg_only_controller_sends_no_video():
    ui = _served(video="jpeg")

    async def scenario():
        async with await _viewer(ui, frame_acks=True, video=["h264"]) as connection:
            ui.render(_frame(1, _moving(0)))
            return (await _next(connection))["images"][0]

    try:
        image = asyncio.run(scenario())
    finally:
        ui.close()
    assert "jpeg" in image and "video" not in image


def test_a_confirming_viewer_is_sent_each_picture_once():
    ui = _served()
    still = _moving(0)

    async def scenario():
        frames = []
        async with await _viewer(ui, frame_acks=True) as confirming, await _viewer(ui) as plain:
            for t, image in ((1, still), (2, still), (3, _moving(1))):
                ui.render(_frame(t, image))
                frames.append(((await _next(confirming))["images"], (await _next(plain))["images"]))
                await _confirm(confirming, t)
        return frames

    try:
        frames = asyncio.run(scenario())
    finally:
        ui.close()
    assert [len(confirming) for confirming, _ in frames] == [1, 0, 1], "the same camera frame goes once"
    assert [len(plain) for _, plain in frames] == [1, 1, 1], "a client that does not keep it gets it every time"


def test_the_agent_goes_to_a_confirming_viewer_only_when_it_changed():
    ui = _served()
    agents = [{"version": 1, "status": "idle"}, {"version": 1, "status": "idle"}, {"version": 2, "status": "acting"}]

    async def scenario():
        frames = []
        async with await _viewer(ui, frame_acks=True) as confirming, await _viewer(ui) as plain:
            for t, agent in enumerate(agents, start=1):
                ui.render(_frame(t, agent=agent))
                frames.append((await _next(confirming), await _next(plain)))
                await _confirm(confirming, t)
        return frames

    try:
        frames = asyncio.run(scenario())
    finally:
        ui.close()
    assert [c.get("agent", "kept") for c, _ in frames] == [agents[0], "kept", agents[2]]
    assert [p["agent"] for _, p in frames] == agents


def test_a_clock_ping_is_answered_with_the_synced_time(ui):
    from solarian.core.clock_sync import synced_time_ns

    async def scenario():
        async with await _viewer(ui) as connection:
            before = synced_time_ns()
            await connection.send(msgpack.packb({"type": "clock_ping", "data": {"t": 12.5}}))
            pong = await _next(connection, "clock_pong")
            return before, pong, synced_time_ns()

    before, pong, after = asyncio.run(scenario())
    assert pong["t"] == 12.5 and before <= pong["server_ns"] <= after
    assert ui.poll() == [], "a viewer's own command never reaches the controller"
