"""A joint driven by a ``<velocity>`` actuator takes speed writes, in rad/s."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

mujoco = pytest.importorskip("mujoco")

from solarian.core.data import PosData, SpeedData
from solarian.sim import ModuleAttachment, SceneConfig
from solarian.sim.mujoco_world import MujocoWorldServer

MJCF = """\
<mujoco model="cart">
  <compiler angle="radian"/>
  <worldbody>
    <body name="hub">
      <geom type="box" size="0.02 0.02 0.02" contype="0" conaffinity="0"/>
      <body name="wheel">
        <joint name="wheel" type="hinge" axis="0 0 1" armature="0.01"/>
        <geom type="cylinder" size="0.05 0.01" mass="0.1" contype="0" conaffinity="0"/>
      </body>
      <body name="arm">
        <joint name="arm" type="hinge" axis="0 0 1" range="-1 1" armature="0.01"/>
        <geom type="box" size="0.01 0.01 0.01" contype="0" conaffinity="0"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <velocity name="wheel" joint="wheel" kv="1"/>
    <position name="arm" joint="arm" kp="5"/>
  </actuator>
</mujoco>
"""


def joint_spec(joint: str) -> dict:
    return {
        "kind": "joint",
        "joint": f"c/{joint}",
        "actuator": f"c/{joint}",
        "mode": "range_m100_100",
        "range_override": (None, None),
        "drive_mode": 0,
        "followers": [],
    }


@pytest.fixture
def server(tmp_path: Path) -> MujocoWorldServer:
    mjcf = tmp_path / "cart.xml"
    mjcf.write_text(MJCF)
    scene = SceneConfig(
        backdrop=False,
        attachments=[ModuleAttachment(module="cart", mjcf=str(mjcf), prefix="c/")],
    )
    world = MujocoWorldServer(scene, {"cart/wheel": joint_spec("wheel"), "cart/arm": joint_spec("arm")}, {}, {})
    world._build()
    world._lock = threading.Lock()
    return world


def test_actuator_kinds_are_told_apart(server):
    assert server._component_specs["cart/wheel"]["velocity_actuator"] is True
    assert server._component_specs["cart/arm"]["velocity_actuator"] is False


def test_a_speed_write_spins_the_wheel_at_that_speed(server):
    server.write("cart", {"wheel": SpeedData(value=2.0)})
    assert server.data.ctrl[server._component_specs["cart/wheel"]["actuator_id"]] == pytest.approx(2.0)
    for _ in range(2000):
        mujoco.mj_step(server.model, server.data)
    assert server.read("cart", SpeedData, ["wheel"])["wheel"] == pytest.approx(2.0, rel=0.02)


def test_mismatched_writes_are_ignored(server, caplog):
    wheel = server._component_specs["cart/wheel"]["actuator_id"]
    arm = server._component_specs["cart/arm"]["actuator_id"]
    with caplog.at_level("WARNING", logger="mujoco_world"):
        server.write("cart", {"wheel": PosData(value=50.0), "arm": SpeedData(value=3.0)})
        server.write("cart", {"wheel": PosData(value=50.0)})
    assert server.data.ctrl[wheel] == 0.0
    assert server.data.ctrl[arm] == 0.0
    warnings = [r.getMessage() for r in caplog.records]
    assert sum(m.startswith("cart/wheel:") for m in warnings) == 1
    assert any(m.startswith("cart/arm:") for m in warnings)


def test_position_writes_still_drive_position_actuators(server):
    server.write("cart", {"arm": PosData(value=50.0)})
    assert server.data.ctrl[server._component_specs["cart/arm"]["actuator_id"]] == pytest.approx(0.5)
