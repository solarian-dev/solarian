"""A robot whose relay moved finds it again: the resolver, and the follower that redials."""

from __future__ import annotations

import threading
import time

import pytest
import requests

from solarian.core import relay_resolver
from solarian.core.configs import ConnectionConfig
from solarian.core.relay_resolver import RelayFollower, resolve, same_endpoint

PORTS = {
    "action_sender_port": 5600,
    "action_receiver_port": 5601,
    "state_sender_port": 5602,
    "state_receiver_port": 5603,
    "clock_sync_port": 5604,
}


def connection(**fields) -> ConnectionConfig:
    return ConnectionConfig(
        ip="r-1.southamerica-east1.relay.solarian.dev", **PORTS,
        resolve_url="https://api.solarian.dev/api/relays/1/endpoint/", resolve_token="tok", **fields,
    )


class Answer:
    def __init__(self, body, status=200):
        self.body, self.status_code = body, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self.body


@pytest.fixture
def base(monkeypatch):
    """What the resolve URL answers, and the requests it got."""
    calls = []
    state = {"answer": Answer({"ip": "r-1.us-east4.relay.solarian.dev", "ports": {**PORTS, "action_sender_port": 6000},
                               "curve_server_key": "k" * 40})}

    def get(url, headers, timeout):
        calls.append((url, headers))
        answer = state["answer"]
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(relay_resolver.requests, "get", get)
    return state, calls


def test_a_connection_with_a_resolver_dials_where_the_relay_is_now(base):
    state, calls = base

    found = resolve(connection())

    assert found.ip == "r-1.us-east4.relay.solarian.dev"
    assert found.action_sender_port == 6000
    assert found.curve_server_key == "k" * 40
    assert calls == [("https://api.solarian.dev/api/relays/1/endpoint/", {"Authorization": "Bearer tok"})]


@pytest.mark.parametrize("answer", [
    requests.ConnectionError("no route"),
    Answer({"detail": "nope"}, status=401),
    Answer({"ip": "", "ports": PORTS}),
    Answer({"ports": PORTS}),
])
def test_without_a_usable_answer_the_last_known_address_is_dialed(base, answer):
    state, _calls = base
    state["answer"] = answer
    original = connection()

    assert resolve(original) is original


def test_a_connection_without_a_resolver_asks_nobody(base):
    _state, calls = base
    plain = ConnectionConfig(ip="10.0.0.2", **PORTS)

    assert resolve(plain) is plain
    assert calls == []


def test_the_follower_moves_the_config_and_tells_the_socket_owners(base, monkeypatch):
    monkeypatch.setattr(relay_resolver, "RETRY_S", 0.01)
    cfg = type("Cfg", (), {"connection": connection()})()
    moved = threading.Event()
    follower = RelayFollower(cfg, still_lost=lambda: True, on_moved=moved.set)

    follower.link_lost()
    follower.link_lost()

    assert moved.wait(2.0)
    assert follower.generation == 1, "asked once at a time"
    assert cfg.connection.ip == "r-1.us-east4.relay.solarian.dev"


def test_the_follower_keeps_asking_while_the_relay_has_not_moved(base, monkeypatch):
    state, calls = base
    monkeypatch.setattr(relay_resolver, "RETRY_S", 0.01)
    unchanged = connection()
    state["answer"] = Answer({"ip": unchanged.ip, "ports": PORTS})
    cfg = type("Cfg", (), {"connection": unchanged})()
    lost = threading.Event()
    lost.set()
    follower = RelayFollower(cfg, still_lost=lost.is_set, on_moved=lambda: None)

    follower.link_lost()
    deadline = time.monotonic() + 2.0
    while len(calls) < 3 and time.monotonic() < deadline:
        time.sleep(0.005)
    lost.clear()
    follower._thread.join(2.0)

    assert follower.generation == 0
    assert same_endpoint(cfg.connection, unchanged)
