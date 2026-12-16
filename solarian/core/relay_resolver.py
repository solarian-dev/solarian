"""Where a relay is now, asked of the service that hosts it.

A hosted relay can move: to another node when its Pod is rescheduled, to
another region, to another cloud. A connection with a ``resolve_url`` asks that
URL for the relay's current address before dialing and again whenever the link
drops, so the file a robot was given keeps working through a move. The address
in the file is the last one known, and it is what gets dialed whenever the
service cannot be reached: a resolver outage must never take a working link
down.

Docs: https://solarian.dev/docs/servers
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable

import requests

from solarian.core.configs import ConnectionConfig

logger = logging.getLogger(__name__)

#: The five sockets, under their ``ConnectionConfig`` names.
PORT_FIELDS = (
    "action_sender_port",
    "action_receiver_port",
    "state_sender_port",
    "state_receiver_port",
    "clock_sync_port",
)
#: Bounded so a robot starting with no internet dials its last known address promptly.
RESOLVE_TIMEOUT_S = 5.0
#: How often to ask again while the link stays down and the relay has not moved.
RETRY_S = 10.0


def resolve(connection: ConnectionConfig) -> ConnectionConfig:
    """``connection`` pointed at where its relay is now.

    ``connection`` itself when it has no resolver, the service cannot be
    reached, or the relay is not placed yet (the answer has no ``ip``).
    """
    if not connection.resolve_url:
        return connection
    headers = {"Authorization": f"Bearer {connection.resolve_token}"} if connection.resolve_token else {}
    try:
        response = requests.get(connection.resolve_url, headers=headers, timeout=RESOLVE_TIMEOUT_S)
        response.raise_for_status()
        found = response.json()
        update = {"ip": str(found["ip"]), **{key: int(found["ports"][key]) for key in PORT_FIELDS}}
    except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
        logger.warning("Could not resolve the relay at %s (%s); dialing %s", connection.resolve_url, exc, connection.ip)
        return connection
    if not update["ip"]:
        logger.warning("The relay at %s is not up yet; dialing %s", connection.resolve_url, connection.ip)
        return connection
    if found.get("curve_server_key"):
        update["curve_server_key"] = str(found["curve_server_key"])
    return connection.model_copy(update=update)


def same_endpoint(a: ConnectionConfig, b: ConnectionConfig) -> bool:
    return all(getattr(a, field) == getattr(b, field) for field in ("ip", *PORT_FIELDS, "curve_server_key"))


class RelayFollower:
    """Asks where the relay is while the link is down, and moves ``cfg.connection`` when it moved.

    Only swaps the config and bumps ``generation``: a ZMQ socket belongs to the
    thread that uses it, so each owner compares ``generation`` with the one its
    socket was built at and rebuilds it on its own thread.
    """

    def __init__(self, cfg, still_lost: Callable[[], bool], on_moved: Callable[[], None]):
        #: Anything with a ``connection`` attribute: a robot's or a controller's config.
        self._cfg = cfg
        self._still_lost = still_lost
        self._on_moved = on_moved
        self.generation = 0
        self._thread: threading.Thread | None = None

    def link_lost(self) -> None:
        """Start asking, unless there is no resolver or it is already asking."""
        if not self._cfg.connection.resolve_url or (self._thread is not None and self._thread.is_alive()):
            return
        self._thread = threading.Thread(target=self._follow, name="relay-follower", daemon=True)
        self._thread.start()

    def _follow(self) -> None:
        while self._still_lost():
            found = resolve(self._cfg.connection)
            if not same_endpoint(found, self._cfg.connection):
                logger.warning(
                    "The relay moved from %s to %s; reconnecting", self._cfg.connection.ip, found.ip,
                )
                self._cfg.connection = found
                self.generation += 1
                self._on_moved()
                return
            time.sleep(RETRY_S)
