"""Robot shutdown must not leave a module process holding the camera."""

from types import SimpleNamespace

import pytest

from solarian.core.execution import ExecutionMode
from solarian.core.robot import (
    _MODULE_KILL_JOIN_S,
    _MODULE_STOP_JOIN_S,
    _MODULE_TERM_JOIN_S,
    Robot,
)


class StubbornModule:
    """Still alive after stop and SIGTERM, the way a stuck camera child is."""

    def __init__(self):
        self.calls = []
        self.alive = True

    def is_alive(self):
        return self.alive

    def stop(self, wait=True):
        self.calls.append("stop")

    def join(self, timeout=None):
        self.calls.append(("join", timeout))

    def terminate(self):
        self.calls.append("terminate")

    def kill(self):
        self.calls.append("kill")
        self.alive = False

    def get_profiling_stats(self):
        return None

    def disconnect(self):
        self.calls.append("disconnect")


def test_disconnect_kills_a_module_that_survives_terminate():
    module = StubbornModule()
    host = SimpleNamespace(
        is_sim=False,
        recorder=None,
        action_socket=None,
        state_socket=None,
        modules={"cam": module},
        _bus_servers=[],
        context=None,
        connected=True,
        running=True,
    )
    host._await_seal = lambda: None

    Robot.disconnect(host)

    assert module.calls == [
        "stop",
        ("join", _MODULE_STOP_JOIN_S),
        "terminate",
        ("join", _MODULE_TERM_JOIN_S),
        "kill",
        ("join", _MODULE_KILL_JOIN_S),
        "disconnect",
    ]
    assert host.connected is False


class StartedModule:
    def __init__(self, execution_mode):
        self.execution_mode = execution_mode
        self.connected = True
        self.started = False

    def disconnect(self):
        self.connected = False

    def start(self, wait=True):
        self.started = True

    def start_wait(self):
        pass


def test_start_releases_only_the_connections_a_child_process_reopens(monkeypatch):
    import solarian.core.robot as robot_module
    from solarian.core.recording.identity import RobotIdentity

    monkeypatch.setattr(robot_module, "setup_process_logging", lambda **kwargs: None)
    monkeypatch.setattr(robot_module.StatusBoard, "start_ui", staticmethod(lambda: None))
    monkeypatch.setattr(RobotIdentity, "resolve", staticmethod(lambda *args: SimpleNamespace(dir_name="test")))
    modules = {mode.value: StartedModule(mode) for mode in ExecutionMode}
    seen = {}

    def control_loop():
        seen.update({name: module.connected for name, module in modules.items()})
        raise KeyboardInterrupt

    host = SimpleNamespace(
        modules=modules,
        is_sim=True,
        _world_server=None,
        cfg=SimpleNamespace(connection=None),
        _assign_own_cores=lambda: None,
        _open_recorder=lambda: None,
        _open_packet_rings=lambda: None,
        _init_sockets=lambda: None,
        on_start=lambda: None,
        _observation_sender=lambda: None,
        control_loop=control_loop,
        disconnect=lambda: None,
    )

    with pytest.raises(KeyboardInterrupt):
        Robot.start(host)

    assert seen == {"process": False, "thread": True, "inline": True}
    assert all(module.started for module in modules.values())


class UncalibratedModule:
    """A module whose actuators have no MotorCalibration, like a camera or the X2's joints."""

    def __init__(self, execution_mode):
        self.execution_mode = execution_mode
        self.connected = False

    def load_calibration(self):
        pass

    def needs_motor_calibration(self):
        return False

    def connect(self, calibration=None):
        self.connected = True


def test_connect_opens_the_modules_no_child_process_will_open():
    modules = {mode.value: UncalibratedModule(mode) for mode in ExecutionMode}
    host = SimpleNamespace(
        modules=modules, is_sim=False, sync_clock=lambda: None, connected=False,
        cfg=SimpleNamespace(connection=SimpleNamespace(resolve_url=None)),
    )

    Robot.connect(host)

    assert {name: module.connected for name, module in modules.items()} == {
        "process": False, "thread": True, "inline": True,
    }
