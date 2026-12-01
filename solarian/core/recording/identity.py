"""Which physical robot a recording came from.

The robot's class names the code, not the machine: two arms running the same
project are both ``Arm1Robot``. Sessions are filed under a folder per robot
instance on both sides of the link, so the two recordings of one robot line up
and two robots never share a sequence of session numbers.
"""

from __future__ import annotations

import hashlib
import secrets
import socket
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from solarian.core.recording.session import session_name

#: Machine identifiers, most specific first. A Raspberry Pi's CPU serial
#: survives a reflashed SD card; ``/etc/machine-id`` does not.
MACHINE_ID_FILES: tuple[Path, ...] = (
    Path("/sys/firmware/devicetree/base/serial-number"),
    Path("/proc/cpuinfo"),
    Path("/etc/machine-id"),
)
#: Where a robot with no readable machine identifier keeps the one it made up.
ID_FILE = Path.home() / ".solarian" / "robot_id"


@dataclass(frozen=True)
class RobotIdentity:
    robot_id: str
    host: str
    #: The per-robot folder under each side's recordings root.
    dir_name: str

    @staticmethod
    def resolve(robot_class: str, configured_id: str | None = None) -> RobotIdentity:
        """*configured_id* when set, else a short hash of this machine's identifier.

        A configured id is the operator's name for the robot, so the folder
        is ``<class>_<id>``. A derived one means nothing to a reader, so the
        hostname goes beside it.
        """
        host = socket.gethostname().split(".")[0]
        if configured_id:
            return RobotIdentity(
                configured_id, host, session_name(f"{robot_class}_{configured_id}")
            )
        robot_id = derived_robot_id()
        return RobotIdentity(robot_id, host, session_name(f"{robot_class}_{host}_{robot_id}"))

    def to_status(self) -> dict:
        return {"robot_id": self.robot_id, "host": self.host, "robot_dir": self.dir_name}


def derived_robot_id() -> str:
    """Six hex characters, stable across restarts of this machine."""
    source = machine_id()
    if source is not None:
        return hashlib.sha256(source.encode()).hexdigest()[:6]
    if ID_FILE.is_file():
        return ID_FILE.read_text().strip()
    robot_id = secrets.token_hex(3)
    ID_FILE.parent.mkdir(parents=True, exist_ok=True)
    ID_FILE.write_text(robot_id + "\n")
    return robot_id


def machine_id() -> str | None:
    for path in MACHINE_ID_FILES:
        try:
            text = path.read_text(errors="ignore")
        except OSError:
            continue
        if path.name == "cpuinfo":
            text = next(
                (line.split(":", 1)[1] for line in text.splitlines() if line.startswith("Serial")),
                "",
            )
        value = text.strip("\x00 \n\t")
        if value and value.strip("0"):
            return value
    if sys.platform == "darwin":
        return _mac_platform_uuid()
    return None


def _mac_platform_uuid() -> str | None:
    try:
        out = subprocess.check_output(
            ["ioreg", "-rd1", "-c", "IOPlatformExpertDevice"], text=True, timeout=5
        )
    except (subprocess.SubprocessError, OSError):
        return None
    for line in out.splitlines():
        if "IOPlatformUUID" in line:
            return line.split("=", 1)[1].strip().strip('"')
    return None
