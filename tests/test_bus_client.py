"""BusClient RPC: what reaches the server's bus, and what does not."""

import pytest

from solarian.core.bus_server import BusClient, serve_request
from solarian.core.data import PosData


class _PluginBus:
    speed_cap_unit = "rad/s"

    def set_speed_cap(self, names, rad_per_s):
        pass

    def _private(self):
        pass


class _FakeConn:
    def __init__(self):
        self.sent = []

    def send(self, msg):
        self.sent.append(msg)

    def recv(self):
        return None, None


def test_a_write_is_posted_without_waiting_and_omits_snap():
    conn = _FakeConn()
    bus = BusClient(client_conn=conn, port="/dev/null", components={})
    bus.write({"j": PosData(value=1.0)})
    method, _args, kwargs, reply = conn.sent[0]
    assert method == "write"
    assert "snap" not in kwargs
    assert reply is False


def test_a_snap_write_waits_for_its_reply():
    conn = _FakeConn()
    bus = BusClient(client_conn=conn, port="/dev/null", components={})
    bus.write({"j": PosData(value=1.0)}, snap=True)
    _method, _args, kwargs, reply = conn.sent[0]
    assert kwargs["snap"] is True
    assert reply is True


def test_forwards_a_plugin_bus_method():
    conn = _FakeConn()
    bus = BusClient(client_conn=conn, port="/dev/null", components={}, bus_class=_PluginBus)
    bus.set_speed_cap(["j"], 1.5)
    assert conn.sent == [("set_speed_cap", (["j"], 1.5), {}, True)]


class _Bus:
    def __init__(self):
        self.done = []

    def write(self, value):
        if value == "bad":
            raise ValueError("motor did not confirm")
        self.done.append(value)

    def read(self):
        return list(self.done)


def test_a_failed_post_is_raised_by_the_next_call_and_skips_the_posts_between():
    bus, conn, failed = _Bus(), _FakeConn(), {}

    def serve(method, *args, reply):
        serve_request(conn, lambda m: getattr(bus, m), method, args, {}, reply, failed)

    serve("write", 1, reply=False)
    serve("read", reply=True)
    serve("write", "bad", reply=False)
    serve("write", 2, reply=False)
    serve("read", reply=True)
    serve("read", reply=True)

    assert conn.sent[0] == ([1], None)
    result, error = conn.sent[1]
    assert result is None and isinstance(error, ValueError)
    assert conn.sent[2] == ([1], None)


def test_a_failed_call_is_answered_at_once():
    conn, failed = _FakeConn(), {}
    serve_request(conn, lambda m: getattr(_Bus(), m), "write", ("bad",), {}, True, failed)
    assert isinstance(conn.sent[0][1], ValueError) and not failed


@pytest.mark.parametrize("name", ["drive_to_nowhere", "speed_cap_unit", "_private"])
def test_does_not_claim_what_the_bus_lacks(name):
    bus = BusClient(client_conn=_FakeConn(), port="/dev/null", components={}, bus_class=_PluginBus)
    assert not hasattr(bus, name)


def test_forwards_nothing_without_a_bus_class():
    bus = BusClient(client_conn=_FakeConn(), port="/dev/null", components={})
    assert not hasattr(bus, "set_speed_cap")
