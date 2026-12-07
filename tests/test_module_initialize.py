"""Where a robot module's initialize() runs: in the process that drives it."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from solarian.core.configs import ActuatorConfig
from solarian.core.execution import ExecutionMode
from solarian.core.module import Module
from solarian.core.robot import Robot


def test_robot_initializes_only_the_modules_it_drives_itself():
    inline = MagicMock(execution_mode=ExecutionMode.INLINE)
    process = MagicMock(execution_mode=ExecutionMode.PROCESS)
    Robot.initialize(SimpleNamespace(modules={"inline": inline, "process": process}))
    inline.initialize_hardware.assert_called_once()
    process.initialize_hardware.assert_not_called()


def _worker(**attrs):
    module = MagicMock(
        _status_mp_q=None,
        _log_queue=None,
        _module_obs_cls=None,
        _clock_sync_connection=None,
        core=None,
    )
    module.get_calibration.return_value = {}
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def test_a_process_module_initializes_after_reconnecting_in_its_own_process():
    module = _worker()
    Module.worker_setup(module, reconnect=True)
    calls = [c[0] for c in module.method_calls]
    assert calls.index("connect") < calls.index("initialize_hardware")


def test_a_module_in_the_host_process_is_not_initialized_twice():
    module = _worker()
    Module.worker_setup(module, reconnect=False)
    module.initialize_hardware.assert_not_called()


class _RecordingModule(Module):
    """Records bus writes; ``applies_itself`` mimics a module that writes
    motor_params inside its own bring-up, before torque-on."""

    def __init__(self, applies_itself=False):
        self.name = "arm"
        self.applies_itself = applies_itself
        self.motor_params_applied = False
        self.calls = []
        self.actuators = {
            "lift": SimpleNamespace(cfg=ActuatorConfig(port="p", motor_params={"loc_kp": 20.0})),
            "pan": SimpleNamespace(cfg=ActuatorConfig(port="p")),
        }

    def configure_components(self, params, component_names=None):
        self.calls.append(("configure", component_names, params))

    def initialize(self):
        self.calls.append(("initialize",))
        if self.applies_itself:
            self.apply_motor_params()
            self.calls.append(("enable",))

    def control_step(self):
        pass


def test_motor_params_are_written_to_their_actuator_after_initialize():
    module = _RecordingModule()
    module.initialize_hardware()
    assert module.calls == [("initialize",), ("configure", ["lift"], {"loc_kp": 20.0})]


def test_a_module_that_writes_motor_params_itself_does_not_get_them_twice():
    module = _RecordingModule(applies_itself=True)
    module.initialize_hardware()
    assert module.calls == [
        ("initialize",),
        ("configure", ["lift"], {"loc_kp": 20.0}),
        ("enable",),
    ]
    module.calls.clear()
    module.initialize_hardware()
    assert module.calls.count(("configure", ["lift"], {"loc_kp": 20.0})) == 1


def test_motor_params_keep_int_and_float_values():
    cfg = ActuatorConfig(port="p", motor_params={"P_Coefficient": 32, "loc_kp": 20.0})
    assert cfg.motor_params == {"P_Coefficient": 32, "loc_kp": 20.0}
    assert isinstance(cfg.motor_params["P_Coefficient"], int)
