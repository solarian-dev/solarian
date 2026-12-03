"""A reading is stamped with when it was true, not when a read returned it.

A Robstride bus answers reads from replies that came in earlier, so each joint
is as old as its last reply, which varies from joint to joint and tick to tick.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from solarian.core.bus_server import BusClient, serve_request
from solarian.core.clock_sync import synced_time
from solarian.core.component_bus import ComponentBus
from solarian.core.configs import ModuleConfig
from solarian.core.data import PosData
from solarian.core.module import Module


class _Obs:
    fields = {"elbow": "elbow", "wrist": "wrist"}

    @classmethod
    def get_sensor_fields_spec(cls):
        return {
            name: SimpleNamespace(data_class=PosData, sensor_name=sensor, data_name="pos")
            for name, sensor in cls.fields.items()
        }

    def __init__(self, data):
        self.data = data


class _Arm(Module):
    def control_step(self):
        pass


def _module(sample_times: dict[str, float]) -> tuple[Module, list]:
    module = _Arm.__new__(_Arm)
    module.cfg = ModuleConfig(frequency=90.0, receive_latency=0.001)
    module._module_obs_cls = _Obs
    module._slow_readings = {}
    module.module_bus = SimpleNamespace(capture_timestamps={}, sample_times=sample_times)
    module.read_sensors = lambda data_class, names: {n: {"value": 1.0} for n in names}
    module.enrich_observation = lambda obs: obs
    published = []
    module.observation_buffer = SimpleNamespace(put=published.append)
    return module, published


def test_a_joint_read_from_an_earlier_reply_is_stamped_when_the_reply_arrived():
    module, published = _module({"elbow": time.monotonic() - 0.011})

    before = synced_time()
    module.update_observations()
    after = synced_time()

    stamps = {name: published[0].data[name]["timestamp"] for name in ("elbow", "wrist")}
    assert before - 0.012 - 1e-3 <= stamps["elbow"] <= after - 0.012 + 1e-3
    assert before - 0.001 <= stamps["wrist"] <= after - 0.001


class _CachedBus(ComponentBus):
    """Answers reads from replies that arrived at a known time."""

    is_connected = True

    def connect(self):
        pass

    def disconnect(self):
        pass

    def read(self, data_type, component_names, normalize=True):
        self.sample_times = {name: 12.5 for name in component_names}
        return {name: 0.3 for name in component_names}


class _ServingConn:
    """Serves each request at once, as the bus server would."""

    def __init__(self, bus):
        self.bus = bus
        self.replies = []

    def send(self, msg):
        method, args, kwargs, reply = msg
        serve_request(_ReplyTo(self), lambda m: getattr(self.bus, m), method, args, kwargs, reply, {})

    def recv(self):
        return self.replies.pop(0)


class _ReplyTo:
    def __init__(self, conn):
        self.conn = conn

    def send(self, answer):
        self.conn.replies.append(answer)


def test_a_bus_client_takes_the_sample_times_from_the_same_reply():
    conn = _ServingConn(_CachedBus(port="/dev/null", components={}))
    client = BusClient(client_conn=conn, port="/dev/null", components={})

    assert client.read(PosData, ["elbow"]) == {"elbow": 0.3}
    assert client.sample_times == {"elbow": 12.5}
    assert conn.replies == []


_MJCF = """\
<mujoco>
  <worldbody>
    <body name="base">
      <joint name="slide" type="slide" axis="1 0 0" range="-1 1"/>
      <geom type="sphere" size="0.01"/>
      <body name="tip" pos="0 0 0">
        <joint name="hinge" type="hinge" axis="0 0 1" range="-1 1"/>
        <geom type="sphere" size="0.01"/>
        <site name="flange" pos="0.1 0 0" quat="1 0 0 0"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

POSE = ["x", "y", "z", "rx", "ry", "rz"]


class _JointBus:
    port = "test"
    is_connected = True
    sample_times: dict[str, float] = {}

    def read(self, data_type, names, normalize=True):
        self.sample_times = {"slide": 10.0, "hinge": 10.004}
        return {name: 0.0 for name in names}


def test_the_pose_is_stamped_at_the_mean_of_its_joints(tmp_path):
    pytest.importorskip("mink")
    from solarian.core.ik.bus import IKActuatorBus
    from solarian.core.ik.mink_backend import MinkBackend

    path = tmp_path / "arm.xml"
    path.write_text(_MJCF)
    backend = MinkBackend(
        mjcf=str(path),
        joint_actuator_names=["slide", "hinge"],
        joint_model_names=["slide", "hinge"],
        frame_name="flange",
    )
    joint_cfg = SimpleNamespace(cfg=SimpleNamespace(mode="range_m100_100"))
    bus = IKActuatorBus(
        _JointBus(),
        {"slide": joint_cfg, "hinge": joint_cfg},
        {name: SimpleNamespace(cfg=SimpleNamespace(id=i)) for i, name in enumerate(POSE)},
        backend,
    )

    bus.read(PosData, ["slide", *POSE])

    assert bus.sample_times["slide"] == 10.0
    assert "hinge" not in bus.sample_times
    assert all(bus.sample_times[name] == pytest.approx(10.002) for name in POSE)
