import msgpack
import zmq
import time
import threading
import os
import sys
from abc import ABC, abstractmethod
from collections import deque
from pathlib import Path
from typing import Any
from multiprocessing.managers import SharedMemoryManager

from solarian.core import curve
from solarian.core.conf_paths import project_path
from solarian.core.configs import RobotConfig
from solarian.core.clock_sync import (
    sync_with_server,
    get_offset,
    synced_time_ns,
    latency_ms_from_stamp_ns,
    LatencyEma,
    format_latency_status,
)
from solarian.core.message import Message
from solarian.core.relay_resolver import RelayFollower, resolve
from solarian.core.action import Action
from solarian.core.data import ImageData, set_image_jpeg_quality
from solarian.core.camera_bus import ArchivesFrames
from solarian.core.camera_packets import PacketRing, PassthroughStream
from solarian.core.preview_codec import PreviewEncoder, starts_whole
from .module import Module
from .bus_server import BusServer, BusClient
from solarian.core import Observation
from solarian.utils import profile, manual_profile, get_class, busy_wait, StatusBoard, setup_process_logging, cpu_governors
from solarian.utils.configs import ConfigError, config_error_in
from solarian.utils.profiling import merge_stats as merge_profiling_stats
from solarian.utils.shared_memory.observation_buffer import ObservationBuffer
from solarian.utils.shared_memory.action_queue import ModuleActionQueue
from solarian.utils.shared_memory.skill_status_buffer import SkillStatusBuffer
from solarian.conf import settings
from solarian.core.action import ActionType, ModuleAction, action_handler
from solarian.core.event import Event, EventHost, EventType, event_inbox_for
from solarian.core.execution import ExecutionMode
from solarian.core.skill import (
    SkillStatus,
    drain_traces,
    failure_reason,
    refuse_disabled_modules,
)
from solarian.core.skill_registry import load_skill_class

import logging
logger = logging.getLogger("robot")

# A command older than this was meant for a session that is already over.
# The relay holds the in-flight send until a robot connects, and the drain
# at control-loop start races that handshake, so the check is on every recv.
_MAX_COMMAND_AGE_S = 1.0

# Messages the state socket queues before it starts dropping, when the relay
# falls behind. A few frames of slack; more would only deliver stale ones.
_STATE_SNDHWM = 16

# How long (s) the preview waits for the relay to confirm a frame before it
# sends more anyway. Confirmations ride the lossless action link, so this fires
# when the relay stopped reading or the link dropped, and keeps a trickle of
# frames going rather than freezing the preview.
_PREVIEW_ACK_STALL_S = 1.0

# Shortest gap (s) between two keyframes forced for one camera. A receiver
# asks on every message until its keyframe arrives a round trip later; one
# per request would be a keyframe per message.
_KEYFRAME_REQUEST_S = 0.5

# How long (s) each event rides on every state message. The state stream drops
# messages when a reader falls behind, which costs an observation nothing (the
# next one replaces it) but would lose an event for good.
_EVENT_RESEND_S = 2.0
# Events repeated at once, at most; beyond it the oldest stop being repeated.
_EVENT_RESEND_MAX = 256

# How often the control loop asks whether a module died or the link dropped.
# Both are judged in seconds, so checking at 20 Hz is already generous.
_SUPERVISION_PERIOD_S = 0.05

# How long the control loop waits for an action before it drains module events
# and ticks inline modules anyway. Each turn reads every module's event queue,
# so 1 ms turns cost about 14% of a Pi 5 core; an action still wakes it at once.
_IDLE_POLL_MS = 5

# A camera child blocked in one capture (1.5s on a Pi CSI camera) still has to
# notice the stop and finish its driver's close, which gives up after 2s.
_MODULE_STOP_JOIN_S = 5.0

# terminate() is a SIGTERM, and the handler's close is the same 2s bound.
_MODULE_TERM_JOIN_S = 3.0

_MODULE_KILL_JOIN_S = 1.0


class RobotSchemaError(Exception):
    """Raised when a robot module has no matching entry in the
    Observation/Action schema.

    Every ``Module`` declared on a ``Robot`` subclass needs a corresponding
    ``ModuleObs``/``ModuleAction`` entry (matched by attribute name) on the
    project's ``Observation``/``Action`` subclasses. When that entry is
    missing the buffers/queues can't be created, so we fail early here with a
    message that points the user at the exact file and change to make.
    """

    def __init__(self, module_name, module_class, schema_cls, schema_kind, base_name):
        try:
            import inspect
            schema_file = inspect.getsourcefile(schema_cls) or "<unknown>"
        except (TypeError, OSError):
            schema_file = "<unknown>"

        schema_name = getattr(schema_cls, "__name__", str(schema_cls))
        module_cls_name = getattr(module_class, "__name__", str(module_class))
        field_cls = f"{module_cls_name.replace('Module', '')}{schema_kind.capitalize()}"

        message = (
            f"Module '{module_name}' ({module_cls_name}) is declared on the robot "
            f"but has no {schema_kind} defined in the '{schema_name}' schema.\n"
            f"\n"
            f"Every module needs a matching '{base_name}' entry (by attribute name) "
            f"on your '{schema_name}' class.\n"
            f"\n"
            f"To fix, edit {schema_file} and add a '{base_name}' for '{module_name}', e.g.:\n"
            f"\n"
            f"    class {field_cls}({base_name}):\n"
            f"        ...  # actuator/sensor fields for '{module_name}'\n"
            f"\n"
            f"    class {schema_name}(...):\n"
            f"        ...\n"
            f"        {module_name} = {field_cls}()\n"
        )
        super().__init__(message)


class ModuleMap(dict):
    """Attribute-accessible mapping of module name → :class:`Module`."""

    def __getattr__(self, name: str):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


class _ModulesDescriptor:
    """``Robot.modules`` on the class (templates) and instance (live modules)."""

    def __get__(self, obj, cls=None):
        cls = cls if cls is not None else type(obj)
        if obj is not None:
            inst_map = obj.__dict__.get("_module_map")
            if inst_map is not None:
                return inst_map
        ns = ModuleMap()
        for name, val in cls.__dict__.items():
            if isinstance(val, Module):
                ns[name] = val
        return ns


def _is_image(value) -> bool:
    return getattr(value, "ndim", None) == 3


def _has_image(observation: Observation) -> bool:
    for _, module_obs in observation.items():
        for _, field in module_obs.items():
            if _is_image(field.value):
                return True
    return False


def _without_images(observation: Observation) -> Observation:
    """Drop every module carrying an image, whole.

    Its other fields (a bbox) describe that frame, and receivers replace a
    module wholesale: a camera module without its image would blank the
    controller's view and zero-fill the image in a server skill's history.
    """
    return Observation(
        {
            name: module_obs.to_dict()
            for name, module_obs in observation.items()
            if not any(_is_image(field.value) for _, field in module_obs.items())
        }
    )


class Robot(EventHost, ABC):

    _instance = None

    # Override in subclasses to use a custom config class (must extend ModuleConfig)
    config_class: type = RobotConfig

    modules = _ModulesDescriptor()

    #: Simulation scene (:class:`~solarian.sim.configs.SceneConfig`). Required
    #: to run with ``solarian run-robot --sim``; describes the environment and
    #: how each module's MJCF attaches. Ignored on hardware.
    scene = None

    
    @classmethod
    def module_names(cls):
        return [name for name in cls.__dict__ if isinstance(getattr(cls, name), Module)]
    
    @classmethod
    def validate_obs(cls, data: dict):
        for module_name, module_data in data.items():
            if module_name not in cls.module_names():
                raise ValueError(f"Invalid module name: '{module_name}'")
            module = getattr(cls, module_name)
            module.validate_obs(module_data)

    @classmethod
    def validate_act(cls, data: dict):
        for module_name, module_data in data.items():
            if module_name not in cls.module_names():
                raise ValueError(f"Invalid module name: '{module_name}'")
            module = getattr(cls, module_name)
            module.validate_act(module_data)

    @classmethod
    def __class_getitem__(cls, item):
        return getattr(cls, item)

    def __getitem__(self, item):
        return getattr(self, item)

    def __new__(cls, *args, **kwargs):
        if Robot._instance is None:
            Robot._instance = super().__new__(cls)
        return Robot._instance   

    """Base class with common robot functionality"""
    def __init__(self, cfg: RobotConfig):
        self.cfg = cfg

        # When true, connect/start/disconnect delegate to solarian.sim.runtime
        # instead of opening hardware. Calibration commands and the shell pass a
        # plain DictConfig that may lack the key.
        self.is_sim = bool(getattr(cfg, "sim", False))
        if self.is_sim and self.scene is None:
            raise ValueError(
                f"Robot '{type(self).__name__}' was asked to run in sim (--sim) "
                f"but declares no `scene`. Set a `scene` (SceneConfig) describing "
                f"the environment and how each module's MJCF attaches."
            )
        #: Draw the scene in a window. Per run, like ``is_sim``; the calibration
        #: commands set it on hardware for their live mirror.
        self.view = bool(getattr(cfg, "view", False))
        if self.view and not self.is_sim:
            raise ValueError(
                "--view draws the simulation, so it needs --sim: "
                "`solarian run-robot --sim --view`."
            )
        # Populated by solarian.sim.runtime when running in simulation.
        self._world_server = None
        self._viewer_proc = None

        # ZMQ is created in ``_init_sockets`` *after* module processes fork.
        # Creating a Context here would start ZMQ I/O threads and make child
        # modules prone to post-fork deadlocks (missing arm/gripper obs).
        self.context = None
        self.action_socket = None
        self.state_socket = None

        #self.control_lock = threading.Lock()
        self.observation_lock = threading.Lock()
        self.last_observation = Observation({})
        self.windows_initialized = False

        self.current_velocity = None
        self.current_arm_state = None
        
        self.running = False
        self.verbose = True
        self.captured_start_pos = False        
        self.connected = False
        #: Built by :meth:`_open_recorder` just before the modules fork.
        #: ``None`` when recording is disabled.
        self.recorder = None
        #: Which robot instance this is, a
        #: :class:`~solarian.core.recording.identity.RobotIdentity` resolved at
        #: :meth:`start`: the calibration commands build a robot that never
        #: records or reports to a controller.
        self.identity = None
        #: The episode currently being sealed, if any. Sealing is slow and
        #: runs off the control loop; see :meth:`_seal_off_the_control_loop`.
        self._seal_thread: threading.Thread | None = None
        #: Id of the last episode boundary acted on, echoed back with the
        #: observation. The controller's action socket is CONFLATE, so a
        #: RECORD_START it sent may never arrive; this is how it learns the
        #: difference and asks again.
        self._record_request = 0
        self._action_latency = LatencyEma()
        self._obs_compress_latency = LatencyEma()
        #: Monotonic stamp of the last message from the controller, action or
        #: heartbeat. ``None`` until one arrives: a robot nothing has commanded
        #: yet has no link to have lost.
        self._last_command_ns: int | None = None
        self._link_lost = False
        #: Asks where a hosted relay went while the link is down; each socket
        #: is redialed on its own thread once the generation it was dialed at
        #: falls behind.
        self._relay = RelayFollower(cfg, lambda: self.running and self._link_lost, self.sync_clock)
        self._action_generation = self._state_generation = 0
        set_image_jpeg_quality(getattr(cfg, "img_compression_quality", None))

        #: Cores this process may use before any reservation narrows it, so
        #: the widening in :meth:`_reserve_encoder_core` has a full set to go
        #: back to. Empty on platforms with no affinity API (macOS).
        self._all_cores: list[int] = (
            sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
        )

        self._module_map = ModuleMap()
        self._bus_servers: list[BusServer] = []
        self.observation_buffers = dict[str, ObservationBuffer]()
        #: Last buffer count included in an observation. ``get_observation``
        #: skips a module whose count has not moved, so a 30 Hz camera frame
        #: is not JPEG-encoded on every 5 ms wake of the sender.
        self._last_obs_count: dict[str, int] = {}
        #: Recording tuple last successfully sent. ``None`` until the first
        #: message, so the controller hears the initial state.
        self._last_recording_sent: tuple | None = None
        #: Skill-status records included in the last successful send.
        self._skill_status_sent = 0
        #: Events the modules emitted, for the next observation message. Bounded
        #: so a robot with no controller listening does not grow without end.
        self._events_to_send: deque[Event] = deque(maxlen=1000)
        #: Numbered wire records repeated on every message for _EVENT_RESEND_S,
        #: with when each was first sent (monotonic s).
        self._events_in_flight: deque[tuple[float, dict]] = deque(maxlen=_EVENT_RESEND_MAX)
        self._event_seq = 0
        #: Tells a controller this robot restarted, and its numbering with it.
        self._event_stream = os.urandom(6).hex()
        #: Last time a camera image was put on the wire. Monotonic.
        self._last_preview_image_s = 0.0
        #: Messages sent with a camera image, numbered so the relay can
        #: confirm them (``obs_ack`` on the action link).
        self._image_seq = 0
        #: Highest ``image_seq`` the relay confirmed. ``None`` until it confirms
        #: one: a relay that never does (an older release) gets images at
        #: ``preview_image_hz`` alone.
        self._image_acked: int | None = None
        #: When the last confirmation arrived. Monotonic.
        self._last_ack_s = 0.0
        #: Codecs the relay said it reads, with its confirmations. Empty until
        #: then, which keeps an older relay on JPEG.
        self._relay_codecs: frozenset[str] = frozenset()
        #: ``module.field`` -> the camera's preview stream, created on its
        #: first frame. Used by the sender thread only.
        self._video_encoders: dict[str, PreviewEncoder] = {}
        self._video_seq: dict[str, int] = {}
        #: Cameras a receiver asked a keyframe for, appended by the control
        #: thread and drained by the sender.
        self._keyframe_requests: deque[str] = deque(maxlen=64)
        #: When each camera was last forced to a keyframe. Monotonic.
        self._last_forced_keyframe: dict[str, float] = {}
        #: Why ``preview_codec`` could not be used, once it failed; JPEG since.
        self._video_failure: str | None = None
        #: ``module.field`` -> the packets of a camera that delivers its own
        #: H.264 or H.265, by :meth:`_open_packet_rings`. Sender thread only.
        self._passthrough: dict[str, PassthroughStream] = {}
        self.action_queues = {}
        #: Modules an action arrived for with no queue here, warned about once.
        self._unrouted_action_modules: set[str] = set()

        # IMPORTANT: Store the manager so it doesn't get garbage collected
        # (which would clean up all shared memory before subprocess can access it)
        self.shm_manager = SharedMemoryManager()
        self.shm_manager.start()

        # Shared-memory buffer skills push status transitions into; the
        # observation-sender thread drains it and forwards records to the
        # controller inside the regular state message.
        self.skills_status_buffer = SkillStatusBuffer(
            shm_manager=self.shm_manager,
            get_max_k=64,
            get_time_budget=0.2,
            put_desired_frequency=60,
        )

        # Phase 1: Create modules from class-level attributes.
        # This must happen before Observation.zeros() / Action.zeros() so that
        # sensor descriptors (e.g. ImageData on cameras) are configured with
        # the correct shapes from their YAML configs.
        declared = {
            name: val
            for name in self.__class__.__dict__
            if isinstance(val := getattr(self, name, None), Module)
        }
        loaded = {name: self.load_module_config(name, type(val)) for name, val in declared.items()}
        #: Modules left out of this run: ``enabled: false`` in their yaml, or,
        #: in sim, mounted on one that is. Reported to the controller with
        #: every observation, so its own copy of the yamls does not decide.
        self.disabled_modules: set[str] = {n for n, cfg in loaded.items() if not cfg.enabled}
        if self.is_sim and self.disabled_modules:
            self._prune_scene(loaded)
        if self.disabled_modules:
            logger.info("Disabled modules: %s", ", ".join(sorted(self.disabled_modules)))
        module_configs: dict[str, tuple[type, Any]] = {}
        for name, val in declared.items():
            if name in self.disabled_modules:
                continue
            module_class = val.__class__
            module_cfg = loaded[name]
            module_configs[name] = (module_class, module_cfg)
            self._module_map[name] = val.bind(module_cfg, name)
            setattr(self, name, self._module_map[name])

        # Phase 2: Build example observations/actions (now with correct shapes).
        example_observation = Observation.zeros()
        example_action = Action.zeros()

        # Phase 3: Create shared-memory buffers and queues and assign to modules.
        action_cls = Action._resolve_class()
        observation_cls = Observation._resolve_class()
        for name, (module_class, module_cfg) in module_configs.items():
            module_obs = example_observation[name]
            if module_obs is None:
                raise RobotSchemaError(
                    module_name=name,
                    module_class=module_class,
                    schema_cls=observation_cls,
                    schema_kind="observation",
                    base_name="ModuleObs",
                )
            try:
                module_act = example_action[name]
            except KeyError:
                raise RobotSchemaError(
                    module_name=name,
                    module_class=module_class,
                    schema_cls=action_cls,
                    schema_kind="action",
                    base_name="ModuleAction",
                ) from None

            self.observation_buffers[name] = ObservationBuffer.create_from_example(
                shm_manager=self.shm_manager,
                example_observation=module_obs,
                get_max_k=module_cfg.get_max_k,
                get_time_budget=0.2,
                put_desired_frequency=200
            )
            self.action_queues[name] = ModuleActionQueue(
                shm_manager=self.shm_manager,
                example_action=module_act,
                buffer_size=1024,
            )
            self.modules[name].observation_buffer = self.observation_buffers[name]
            self.modules[name].action_queue = self.action_queues[name]

        # Build action handler registry from @action_handler decorated methods
        self.action_handlers: dict[int, str] = {}
        for attr_name in dir(self):
            method = getattr(type(self), attr_name, None)
            if callable(method) and hasattr(method, '_handles_action'):
                self.action_handlers[getattr(method, '_handles_action')] = attr_name

        #: Robot-side skills currently running, keyed by skill name. Kept so
        #: each tick's events can reach them.
        self._local_skills: dict[str, Any] = {}
        #: Skills that have been asked to stop but have not exited yet, as
        #: ``name -> (skill, terminate_deadline)``. Reaped from the control
        #: loop rather than joined at the point of stopping.
        self._stopping_skills: dict[str, tuple[Any, float]] = {}
        #: ``START_SKILL`` payloads for skills that arrived while a skill of the
        #: same name was still stopping, launched once the reaper retires it.
        self._deferred_starts: dict[str, dict] = {}
        #: Why a skill never started, by run id, for its FAILED status row.
        self._launch_failures: dict[int, str] = {}
        #: Modules held by the skills the controller runs off this robot, by
        #: skill name, as it last reported them.
        self._remote_holders: dict[str, list[str]] = {}
        #: What the robot-side skills were last told is held; ``None`` makes
        #: the next tick tell them again.
        self._posted_holders: dict[str, list[str]] | None = None
        self._init_events()


    def load_module_config(self, module_name: str, module_class: type):
        """Load module config from YAML using the module's own config class"""
        from solarian.core.conf_paths import module_config_path
        from solarian.utils.configs import load_config_yaml
        yaml_path = str(module_config_path(module_name))
        module_cfg = load_config_yaml(yaml_path, module_class.config_class)
        return module_cfg

    def _prune_scene(self, loaded: dict[str, Any]) -> None:
        """Take the disabled modules out of the sim scene, and the modules that lose their mount.

        A gripper on a disabled arm's flange, or a camera rendering from a
        mount on it, has nothing left to drive or render, so it is disabled
        too, with a warning since its own yaml said otherwise.
        """
        from solarian.sim.scene import scene_without

        full = type(self).scene
        self.scene = scene_without(full, self.disabled_modules)
        kept_attachments = {a.module for a in self.scene.attachments}
        dropped_cameras = {c.name for c in full.cameras} - {c.name for c in self.scene.cameras}
        orphans = {
            a.module for a in full.attachments if a.module not in kept_attachments
        } - self.disabled_modules
        for name, cfg in loaded.items():
            if any(s.sim is not None and s.sim.camera in dropped_cameras for s in cfg.sensors.values()):
                orphans.add(name)
        orphans -= self.disabled_modules
        if orphans:
            logger.warning(
                "Disabling %s in sim: mounted on a disabled module", ", ".join(sorted(orphans))
            )
            self.disabled_modules |= orphans

    def _detect_shared_ports(self) -> dict[str, list[str]]:
        """Return ports that are referenced by two or more modules.

        Returns:
            ``{port: [module_name, ...]}`` for every port used by >1 module.
        """
        port_to_modules: dict[str, list[str]] = {}
        for name, module in self.modules.items():
            for port in module.module_bus.components_by_port:
                port_to_modules.setdefault(port, []).append(name)
        return {p: names for p, names in port_to_modules.items() if len(names) > 1}

    def _start_shared_bus_servers(self):
        """For every port shared by multiple modules, start a ``BusServer``
        and inject ``BusClient`` proxies into the modules' ``ModuleBus``.
        """
        from multiprocessing.connection import Pipe
        from solarian.core.ik.actuator import CartesianIKActuator

        shared_ports = self._detect_shared_ports()
        if not shared_ports:
            return

        for port, module_names in shared_ports.items():
            # Collect every component on this port across all modules
            all_components: dict = {}
            all_calibration: dict = {}
            bus_class = None

            for mod_name in module_names:
                module = self.modules[mod_name]
                # Cartesian IK actuators are not hardware: they are driven by an
                # IK wrapper over the joint bus client-side and have no real
                # motor mode, so they must never reach the hardware BusServer.
                components = {
                    name: comp
                    for name, comp in module.module_bus.components_by_port[port].items()
                    if not isinstance(comp, CartesianIKActuator)
                }
                all_components.update(components)

                if bus_class is None and components:
                    bus_class = next(iter(components.values())).bus_class

                calibration = module.get_calibration() or {}
                if port in calibration:
                    all_calibration.update(calibration[port])

            assert bus_class is not None

            # One Pipe per module: (server_end, client_end)
            pipes: dict[str, tuple] = {}
            for mod_name in module_names:
                server_conn, client_conn = Pipe()
                pipes[mod_name] = (server_conn, client_conn)

            server = BusServer(
                port=port,
                bus_class=bus_class,
                components=all_components,
                calibration=all_calibration or None,
                server_conns={n: p[0] for n, p in pipes.items()},
                nice=min(self.modules[n].cfg.nice for n in module_names),
                core=next(
                    (self.modules[n].core for n in module_names if self.modules[n].core is not None),
                    None,
                ),
            )
            server.start()
            server.ready_event.wait(timeout=30)

            if not server.is_alive():
                err = server.get_error()
                if err:
                    _name, tb_str = err
                    raise RuntimeError(f"BusServer on {port} died during startup:\n{tb_str}")
                raise RuntimeError(f"BusServer on {port} died during startup (check stderr)")

            self._bus_servers.append(server)

            # Hand each module a BusClient proxy for this port
            for mod_name in module_names:
                client = BusClient(
                    client_conn=pipes[mod_name][1],
                    port=port,
                    components=self.modules[mod_name].module_bus.components_by_port[port],
                    bus_class=bus_class,
                )
                self.modules[mod_name].module_bus.override_port_bus(port, client)

            # logger.info(f"BusServer started on {port} serving modules: {module_names}")

    def _verify_connection(self, timeout=5000):
        """Verify that we can connect to the relay server"""
        logger.info(f"Verifying connection to relay server at {self.cfg.connection.ip}...")
        
        # Create a temporary PUSH socket to test connection
        test_socket = self.context.socket(zmq.PUSH)
        test_socket.setsockopt(zmq.LINGER, 0)
        logger.info(f"Attempting to connect to tcp://{self.cfg.connection.ip}:{self.cfg.connection.state_receiver_port}...")
        test_socket.connect(f"tcp://{self.cfg.connection.ip}:{self.cfg.connection.state_receiver_port}")
        
        try:
            # Try to send a message
            logger.info("Attempting to send test message...")
            test_socket.send_string("test", zmq.NOBLOCK)
            logger.info("Test message sent successfully")
            time.sleep(1)  # Give it a moment to ensure the message was sent
            return True
        except zmq.ZMQError as e:
            logger.error(f"ZMQ error occurred: {e}")
            raise ConnectionError(f"ZMQ error while connecting to relay server: {e}")
        finally:
            logger.info("Successfully connected to relay server")
            logger.info("Cleaning up test socket...")
            test_socket.close()

    @profile
    def get_actions(self) -> list[Action]:
        """Every action waiting on the link, oldest first, without blocking.

        The link is lossless, so a chunk the relay sent as several messages
        arrives as several messages and has to be read as all of them. A
        message carries the controller's ``action`` and/or a batch of
        ``actions`` from skills the relay hosts.
        """
        actions: list[Action] = []
        while True:
            try:
                raw = self.action_socket.recv(zmq.NOBLOCK)
            except zmq.Again:
                return actions
            msg = Message.deserialize(raw)

            # The relay's own message: it carries no action, says nothing
            # about the controller's link, and is stamped with the relay's
            # clock, so it stays out of the latency row too. Clamped because
            # a relay that outlived this robot's predecessor confirms its
            # numbering until a frame of ours reaches it.
            if "obs_ack" in msg.data:
                acked = min(int(msg.data["obs_ack"]), self._image_seq)
                self._image_acked = max(acked, self._image_acked or 0)
                self._last_ack_s = time.monotonic()
                self._relay_codecs = frozenset(map(str, msg.data.get("codecs", ())))
                if "keyframe" in msg.data:
                    self._keyframe_requests.extend(map(str, msg.data["keyframe"]))
                continue
            # A controller whose decoder lost packets asks on every message
            # until the keyframe reaches it.
            if "keyframe" in msg.data:
                self._keyframe_requests.extend(map(str, msg.data["keyframe"]))

            latency_ms = latency_ms_from_stamp_ns(msg.controller_timestamp)
            if latency_ms is not None:
                StatusBoard.set(
                    "Action latency (ms)",
                    format_latency_status(self._action_latency, latency_ms),
                )
            if latency_ms is not None and latency_ms > _MAX_COMMAND_AGE_S * 1000.0:
                logger.warning(
                    "Dropping command %.1f s old (limit %.1f s)",
                    latency_ms / 1000.0,
                    _MAX_COMMAND_AGE_S,
                )
                continue

            # Any fresh message from the controller is evidence its link is
            # up, including a heartbeat carrying no action. A batch the relay
            # composed on its own is not: a relay-hosted skill keeps sending
            # after the operator is gone. A command left over from a previous
            # session is not that evidence either.
            if "action" in msg.data or "heartbeat" in msg.data:
                self._last_command_ns = time.monotonic_ns()
            held = msg.data.get("held_modules")
            if isinstance(held, dict):
                self._remote_holders = {str(name): sorted(map(str, modules)) for name, modules in held.items()}

            raw_actions = list(msg.data.get("actions", ()))
            if "action" in msg.data:
                raw_actions.append(msg.data["action"])
            for raw_action in raw_actions:
                actions.append(
                    Action(
                        action_type=ActionType(raw_action["action_type"]),
                        data=raw_action["data"],
                    )
                )

    @profile
    def send_observation(self, observation: Observation):
        if observation is None:
            return
        msg = Message()
        msg.robot_timestamp = synced_time_ns()
        t0 = time.perf_counter()
        video = self._encode_video(observation) if _has_image(observation) else {}
        # After the encode, which may take out a camera whose packet is not
        # to hand, and leaves only JPEG-bound images as arrays.
        carries_image = bool(video) or _has_image(observation)
        observation.compress()
        compress_ms = (time.perf_counter() - t0) * 1000.0
        StatusBoard.set(
            "Obs compress (ms)",
            self._obs_compress_latency.update(compress_ms).status_value(),
        )
        raw_obs = observation.to_dict()
        msg.data = {"observation": raw_obs}
        if video:
            msg.data["video"] = video
        if carries_image:
            self._image_seq += 1
            msg.data["image_seq"] = self._image_seq
            acked = self._image_acked
            StatusBoard.set(
                "Preview in flight",
                "unconfirmed" if acked is None
                else f"{self._image_seq - acked}/{self.cfg.preview_images_in_flight}",
            )

        # The controller displays recording state but does not own it, so it
        # gets told rather than asked. A RECORD_START it sent is not evidence
        # the robot received it; this is. Sent even with recording disabled,
        # because "the robot heard you and is not recording" is the answer a
        # controller retrying a boundary needs.
        sent_recording = self._recording_snapshot()
        enabled, active, episode, request, session, next_session = sent_recording
        msg.data["recording"] = {
            "enabled": enabled,
            "active": active,
            "episode": episode,
            "request": request,
            # The session directory's name, so a controller logging beside the
            # recording files its notes under the same episode.
            "session": session,
            # The lowest session number this robot has not used, which the
            # controller's choice of the next one has to clear.
            "next_session": next_session,
            # The per-robot folder, so the controller files its own copy beside
            # this robot's sessions rather than another robot's.
            **(self.identity.to_status() if self.identity is not None else {}),
        }
        # Every message rather than once: a controller that connects or
        # reconnects later learns at once which of its modules are not here.
        msg.data["disabled_modules"] = sorted(self.disabled_modules)

        # Forward any pending skill status transitions to the controller so
        # that the think process can react to them.  ``drain`` advances a
        # local cursor so records are only sent once. The count is taken
        # before the drain: a record that lands during the send stays
        # pending for the next one.
        skill_seen = self._skill_status_sent
        if self.skills_status_buffer is not None:
            skill_seen = self.skills_status_buffer.count
            records = self.skills_status_buffer.drain()
            if records:
                msg.data["skill_status"] = [
                    {
                        "skill_id": r.skill_id,
                        "status": r.status,
                        "timestamp": r.timestamp,
                        "reason": self._skill_failure_reason(r)
                        if r.status == int(SkillStatus.FAILED)
                        else "",
                    }
                    for r in records
                ]

        # The controller's handlers and skills see the robot's events as their
        # own; its keyboard's never come this way. It posts each number once.
        now = time.monotonic()
        while self._events_to_send:
            event = self._events_to_send.popleft()
            record = event.to_wire()
            try:
                msgpack.packb(record)
            except (TypeError, ValueError):
                logger.warning("%r cannot be sent to the controller: its data is not plain data", event)
                continue
            self._event_seq += 1
            record["seq"] = self._event_seq
            self._events_in_flight.append((now, record))
        while self._events_in_flight and now - self._events_in_flight[0][0] > _EVENT_RESEND_S:
            self._events_in_flight.popleft()
        if self._events_in_flight:
            msg.data["events"] = [record for _, record in self._events_in_flight]
        # On every message, not only with events: it is also how a controller
        # that outlived this robot's predecessor learns to start its skills again.
        msg.data["event_stream"] = self._event_stream

        payload = msg.serialize()
        StatusBoard.set("Obs payload (KB)", round(len(payload) / 1024.0, 1))
        self.state_socket.send(payload)
        self._last_recording_sent = sent_recording
        self._skill_status_sent = skill_seen
    
    def _check_module_health(self):
        """Raise if any module process or bus server has crashed."""
        for module_name, module in self.modules.items():
            err = module.get_error()
            if err is not None:
                mod_name, tb_str = err
                config_error = config_error_in(tb_str)
                if config_error is not None:
                    raise ConfigError(message=f"Module '{mod_name}': {config_error}")
                raise RuntimeError(f"Module '{mod_name}' crashed:\n{tb_str}")
        for srv in self._bus_servers:
            err = srv.get_error()
            if err is not None:
                name, tb_str = err
                raise RuntimeError(f"BusServer '{name}' crashed:\n{tb_str}")

    def _check_action_link(self) -> None:
        """Stop skills and hold safe when the controller has gone quiet.

        On a LAN a lost link is rare and brief. Once the command path crosses
        the internet it is neither, and the failure mode has to be chosen
        rather than inherited: with nothing here, the follower keeps driving
        toward the last waypoint it was given and nobody is left to change its
        mind. The robot is the only side still running when the link drops, so
        the decision has to live on this side of it.
        """
        timeout_s = self.cfg.connection.link_timeout_s
        if timeout_s is None or self._last_command_ns is None:
            return

        silence_s = (time.monotonic_ns() - self._last_command_ns) / 1e9
        if silence_s <= timeout_s:
            if self._link_lost:
                self._link_lost = False
                logger.info("Action link back after %.1f s", silence_s)
                StatusBoard.set("Action link", "up")
            return

        if self._link_lost:
            return
        self._link_lost = True
        logger.error(
            "No action or heartbeat for %.1f s (link_timeout_s=%s): stopping "
            "skills and holding modules safe",
            silence_s,
            timeout_s,
        )
        StatusBoard.set("Action link", f"LOST ({silence_s:.1f}s)")
        self._relay.link_lost()
        self.stop_all_skills(wait=False)
        # Modules mostly run in their own processes, where their bus lives, so
        # the safe state has to be asked for through the action queue like any
        # other command rather than called here. A camera has nothing to hold
        # and no handler for it.
        for name, queue in self.action_queues.items():
            if int(ActionType.HOLD_SAFE) in self.modules[name].action_handlers:
                queue.put(ModuleAction(action_type=ActionType.HOLD_SAFE))

    def _observation_sender(self):
        """Send observations to the server in a dedicated thread.

        Decoupled from the action loop so that image compression on slower
        hardware (e.g. Raspberry Pi) does not block action delivery.
        """
        while self.running:
            try:
                if self._state_generation != self._relay.generation:
                    self._state_generation = self._relay.generation
                    self._dial_state_socket()
                if self.recorder is not None:
                    # Before the row, so a command and the sample that
                    # followed it are stored in that order. Drained even
                    # between episodes, or the tap fills and the producers
                    # start warning.
                    for module_name, queue in self.action_queues.items():
                        for module_action in queue.drain_tap():
                            self.recorder.note_module_action(
                                module_name, module_action
                            )
                    self._drain_traces()
                observation = self.get_observation()
                # After the observation: a bus publishes a frame's packet
                # before the frame.
                for key, stream in self._passthrough.items():
                    stream.collect()
                    line = stream.status(self.cfg.preview_bitrate_kbps)
                    if line is not None:
                        StatusBoard.set(f"{key} stream", line)
                # Before the send, which compresses the observation in place.
                # This is also the event the episode table is keyed on:
                # get_observation returns exactly the modules that advanced.
                # The row keeps every capture; the preview below may drop
                # the image so the Pi is not JPEG-encoding at camera rate.
                if self.recorder is not None:
                    self.recorder.write_row(observation)
                preview = self._preview_observation(observation)
                if self._should_send_observation(preview):
                    self.send_observation(preview)
                    if not preview.is_empty():
                        StatusBoard.set("Observation", preview)
            except Exception as e:
                logger.exception(f"Observation sender error: {e}")
            time.sleep(0.005)

    def _drain_traces(self) -> None:
        """Hand the modules' per-tick rows and this robot's skills' rows to the recorder."""
        for module_name, module in self.modules.items():
            if module.trace_channel is not None:
                rows = module.trace_channel.drain()
                if len(rows):
                    self.recorder.note_trace_rows(
                        module_name, module.trace_channel.columns, rows
                    )
        # Copied first: the main loop starts and reaps skills while this runs.
        stopping = list(self._stopping_skills.values())
        for skill in [*list(self._local_skills.values()), *(s for s, _ in stopping)]:
            for stream, row in drain_traces(skill):
                self.recorder.note_trace_row(stream, row)

    @action_handler(ActionType.TRACE)
    def _handle_trace(self, action, t_now: float) -> bool:
        """A trace row from a skill running on the relay or the controller."""
        if self.recorder is not None:
            stream = str(action.data.get("stream") or "")
            row = action.data.get("row")
            if stream and isinstance(row, dict):
                self.recorder.note_trace_row(stream, row)
        return True

    def _recording_snapshot(self) -> tuple[bool, bool, int, int, str | None, int | None]:
        recorder = self.recorder
        return (
            recorder is not None,
            recorder is not None and recorder.is_recording,
            recorder.episode_count if recorder else 0,
            self._record_request,
            recorder.session_dir_name if recorder else None,
            recorder.next_session if recorder else None,
        )

    def _skill_failure_reason(self, record) -> str:
        """Why the robot-side skill behind a FAILED ``record`` failed, from its crash report."""
        skills = [*self._local_skills.values(), *(s for s, _ in self._stopping_skills.values())]
        for skill in skills:
            if skill.skill_id != record.skill_id:
                continue
            error = skill.get_error()
            if error is not None:
                return failure_reason(error[1])
        return self._launch_failures.pop(record.skill_id, "")

    def _should_send_observation(self, observation: Observation) -> bool:
        """False when this wake would repeat a message the controller has.

        Joint state still goes out, because those modules advance at their
        own rate. An empty observation is sent only when recording state or
        skill status changed: the controller merges by module name, so a
        message with no camera keeps the previous frame.
        """
        if not observation.is_empty():
            return True
        if self._recording_snapshot() != self._last_recording_sent:
            return True
        if self._events_to_send:
            return True
        skill_count = (
            self.skills_status_buffer.count
            if self.skills_status_buffer is not None
            else self._skill_status_sent
        )
        return skill_count != self._skill_status_sent

    def _preview_observation(self, observation: Observation) -> Observation:
        """Drop camera images when the preview already has a recent one, or
        while ``preview_images_in_flight`` of them await the relay.

        Joint fields are unchanged. An image-only wake then sends nothing,
        and the controller keeps the frame it already decoded. Waiting for
        the relay is what keeps a slow upload from queueing frames: the
        socket buffers in front of it hold megabytes, which is seconds at
        home-upload speeds, and joint readings would wait behind them.
        """
        if observation.is_empty() or not _has_image(observation):
            return observation
        now = time.monotonic()
        if now - self._last_preview_image_s < 1.0 / self.cfg.preview_image_hz or self._relay_behind(now):
            return _without_images(observation)
        self._last_preview_image_s = now
        return observation

    def _relay_behind(self, now: float) -> bool:
        acked = self._image_acked
        if acked is None or self._image_seq - acked < self.cfg.preview_images_in_flight:
            return False
        if now - self._last_ack_s < _PREVIEW_ACK_STALL_S:
            return True
        StatusBoard.set("Preview in flight", f"no confirmation for {now - self._last_ack_s:.1f} s")
        self._image_acked = self._image_seq
        self._last_ack_s = now
        # Some of what was in flight may be lost, and a stream cannot be
        # decoded past a lost packet.
        for encoder in self._video_encoders.values():
            encoder.request_keyframe()
        for stream in self._passthrough.values():
            stream.drop()
        return False

    def _encode_video(self, observation: Observation) -> dict:
        """Replace each camera image with packets of that camera's stream.

        In place, like ``compress``. A camera that delivers its own H.264 or
        H.265 sends those packets (``preview_passthrough``); any other is
        encoded with ``preview_codec: h264``. Either only in a codec the relay
        said it reads; an image left an array goes as JPEG. A passed-through
        camera whose packet for this frame is not to hand leaves the
        observation, so receivers keep the frame they have. Returns the
        per-camera headers for ``msg.data["video"]``.
        """
        now = time.monotonic()
        while self._keyframe_requests:
            key = self._keyframe_requests.popleft()
            if now - self._last_forced_keyframe.get(key, 0.0) < _KEYFRAME_REQUEST_S:
                continue
            stream = self._passthrough.get(key)
            encoder = self._video_encoders.get(key)
            if stream is not None and stream.active:
                stream.ring.request_keyframe()
            elif encoder is not None:
                encoder.request_keyframe()
            else:
                continue
            self._last_forced_keyframe[key] = now
        video = {}
        modes = {}
        unsent = set()
        for module_name, module_obs in observation.items():
            for field_name, field in module_obs.items():
                if not _is_image(field.value):
                    continue
                key = f"{module_name}.{field_name}"
                stream = self._passthrough.get(key)
                if stream is not None:
                    passing = stream.matches and stream.codec in self._relay_codecs
                    if stream.active and not passing and key in self._video_encoders:
                        # Its stream until now was the camera's, so receivers
                        # start again at a keyframe of this one.
                        self._video_encoders[key].request_keyframe()
                    stream.set_active(passing)
                    if passing:
                        modes[key] = f"{stream.codec} from the camera"
                        header = self._pass_through(stream, field)
                        if header is None:
                            unsent.add(module_name)
                        else:
                            video[key] = header
                        continue
                header = self._encode_frame(key, field)
                if header is not None:
                    modes[key] = header["codec"]
                    video[key] = header
        for module_name in unsent:
            observation.pop(module_name)
        if self._video_failure is not None:
            jpeg = f"jpeg ({self._video_failure})"
        elif self.cfg.preview_codec != "jpeg" and self.cfg.preview_codec not in self._relay_codecs:
            jpeg = f"jpeg (the relay does not read {self.cfg.preview_codec})"
        else:
            jpeg = "jpeg"
        StatusBoard.set("Preview codec", ", ".join(sorted({*modes.values()})) or jpeg)
        return video

    def _pass_through(self, stream: PassthroughStream, field) -> dict | None:
        """Put the camera's own packets up to this frame in *field*; ``None``
        if the packet of this frame is not pending."""
        batch = stream.take(field.timestamp)
        if batch is None:
            return None
        packets = [packet for _, packet in batch]
        first = packets[0]
        height, width = field.value.shape[:2]
        field.payload = b"".join(packet.data for packet in packets)
        field.is_compressed = True
        field.compression_codec = first.codec
        header = {
            "codec": first.codec,
            "seq": batch[0][0],
            "key": first.key,
            "shape": [height, width],
            "sizes": [len(packet.data) for packet in packets],
            "keys": [packet.key for packet in packets],
            "bgr": stream.bgr,
        }
        key_packet = next((packet for packet in packets if packet.key), None)
        if key_packet is not None:
            header["refresh"] = 0 if starts_whole(key_packet.data, key_packet.codec) else stream.refresh
            if key_packet.extradata:
                header["extradata"] = key_packet.extradata
        return header

    def _encode_frame(self, key: str, field) -> dict | None:
        """Encode *field*'s image into its camera's ``preview_codec`` stream;
        ``None`` leaves it for JPEG."""
        if self.cfg.preview_codec == "jpeg" or self._video_failure is not None:
            return None
        if self.cfg.preview_codec not in self._relay_codecs:
            return None
        image = field.value
        height, width = image.shape[:2]
        encoder = self._video_encoders.get(key)
        try:
            if encoder is None or (encoder.width, encoder.height) != (width, height):
                encoder = self._video_encoders[key] = PreviewEncoder(
                    width,
                    height,
                    fps=self.cfg.preview_image_hz,
                    bitrate_kbps=self.cfg.preview_bitrate_kbps,
                    encoder=self.cfg.preview_encoder,
                )
            frame = encoder.encode(image, field.timestamp)
        except Exception as exc:  # noqa: BLE001 - any encoder failure falls back to JPEG
            self._video_failure = f"{type(exc).__name__}: {exc}"
            logger.error(
                "Cannot encode camera previews with %s (%s); sending JPEG",
                self.cfg.preview_encoder,
                self._video_failure,
            )
            return None
        if frame is None:
            return None
        seq = self._video_seq[key] = self._video_seq.get(key, 0) + 1
        field.payload = frame.data
        field.is_compressed = True
        field.compression_codec = encoder.codec
        header = {"codec": encoder.codec, "seq": seq, "key": frame.key, "shape": [height, width]}
        if frame.key:
            header["refresh"] = frame.refresh
        return header

    def control_loop(self):
        logger.info("Control loop started")

        # Drop any action that was already queued on the link when we
        # connected.  Without this, a stale action from a previous controller
        # session would be dispatched as the very first action of the new
        # session, silently launching skills the operator did not request.
        drained = len(self.get_actions())
        if drained:
            logger.warning(
                "Discarded %d stale action(s) at control-loop start", drained
            )
        # A message from a session that is already over is not evidence of a
        # live link, so it must not arm the watchdog.
        self._last_command_ns = None

        poller = zmq.Poller()
        poller.register(self.action_socket, zmq.POLLIN)

        next_supervision = 0.0
        while self.running:
            # An action wakes the poll below the moment it lands; otherwise
            # the loop turns over every _IDLE_POLL_MS. Health and link checks
            # answer questions measured in seconds, and each one polls a pipe
            # per module, so running them every turn is thousands of syscalls
            # a second buying nothing.
            now = time.monotonic()
            if now >= next_supervision:
                next_supervision = now + _SUPERVISION_PERIOD_S
                self._check_module_health()
                self._check_action_link()
                self._reap_stopping_skills()
                if self._action_generation != self._relay.generation:
                    self._action_generation = self._relay.generation
                    poller.unregister(self.action_socket)
                    self._dial_action_socket()
                    poller.register(self.action_socket, zmq.POLLIN)
            self.update()

            # Same shape as the controller's tick: drain first so handlers run
            # on this thread, then advance the inline modules, whose loop this
            # is. A robot-side skill sees the batch through its inbox.
            events = self._drain_events()
            self._events_to_send.extend(events)
            self._tick_local_modules()
            self._fan_out_events(events)
            self._post_held_modules()

            if poller.poll(timeout=_IDLE_POLL_MS):
                for action in self.get_actions():
                    StatusBoard.set("Action", action)
                    self.process_action(action)
            # actions that are generated by a skill running on the robot are pushed to the action queue directly by the skill itself

    def _tick_local_modules(self) -> None:
        """Advance every inline module once per control-loop iteration.

        An inline module is set up by :meth:`start` and then has no loop of
        its own; without this it would never publish an observation or emit
        an event after startup.
        """
        for module in self.modules.values():
            if module.execution_mode is ExecutionMode.INLINE:
                module.runner.tick()

    # ========= robot-side skills ============
    def start_skill(self, skill):
        """Wire a skill to this robot's shared memory and start it.

        Robot-side skills are launched from :meth:`start_named_skill` when the
        controller asks for one. Going through here rather than starting the
        skill directly is what connects it to the robot's buffers and gives
        it an event inbox, so it sees the same events the robot does.

        Wiring here rather than at construction is what keeps a skill the same
        thing on either side of the link: the controller's ``start_skill``
        takes a skill an operator's key handler built, which knows nothing
        about buffers, so it cannot pass them in — and a skill initialised one
        way on the robot and another way on the controller would be a worse
        trade than four assignments in the one place that owns the buffers.
        """
        refuse_disabled_modules(skill, self.disabled_modules)
        skill.observations = self.observation_buffers
        skill.action_queues = self.action_queues
        skill.skills_status_buffer = self.skills_status_buffer
        skill.event_inbox = event_inbox_for(skill)
        skill.trace_outbox = event_inbox_for(skill)
        self._local_skills[skill.skill_name] = skill
        self._posted_holders = None
        skill.start()
        return skill

    def forget_skill(self, skill) -> None:
        """Drop a stopped skill from the registry so it stops receiving events."""
        self._local_skills.pop(skill.skill_name, None)

    def _post_held_modules(self) -> None:
        """Tell the robot-side skills which modules every running skill writes, when that changes."""
        holders = dict(self._remote_holders)
        for name, skill in self._local_skills.items():
            modules = skill.commanded_module_names()
            if modules:
                holders[name] = sorted(modules)
        if holders == self._posted_holders:
            return
        self._posted_holders = holders
        self._fan_out_events([Event(type=EventType.MODULES_HELD, source="robot", data={"holders": holders})])

    @action_handler(ActionType.START_SKILL)
    def start_named_skill(self, action, t_now: float) -> bool:
        """Start the skill class at the import path the controller sent.

        Generic on purpose: any skill the robot's environment can import can
        run here, with no per-skill action type or handler on either side of
        the link, and nothing to declare on the robot.

        Every read here is a ``.get``: this payload was deserialized off the
        wire, and an unknown or missing skill should log and carry on rather
        than take the control loop down with a ``KeyError``.
        """
        data = action.data
        name = str(data.get("skill") or "")
        path = str(data.get("path") or "")
        run_id = int(data.get("run_id") or 0)
        try:
            load_skill_class(path)
        except Exception as exc:
            logger.warning("Cannot start skill '%s' from %r: %s", name, path, exc)
            self._report_launch_failure(run_id, str(exc))
            return True
        running = self._local_skills.get(name)
        if running is not None and running.is_alive():
            if running.skill_id == run_id:
                # Asked again because the controller has not seen the run's
                # RUNNING row, which the link may have dropped.
                self.skills_status_buffer.put(skill_id=run_id, status=int(SkillStatus.RUNNING), timestamp=time.time())
                return True
            # A newer run whose STOP for the old one was lost on the conflated
            # socket: it replaces the old run rather than being dropped.
            self.stop_skill(name)
        if name in self._stopping_skills:
            # A second process would command the same modules as the one still
            # winding down, and both would own the same hardware.
            logger.info("Skill '%s' is still stopping; starting it once it has", name)
            self._deferred_starts[name] = data
            return True
        self._launch_named_skill(name, data)
        return True

    def _launch_named_skill(self, name: str, data: dict) -> None:
        try:
            skill = self.start_skill(
                load_skill_class(str(data.get("path") or ""))(
                    params=data.get("params", {}),
                    skill_id=int(data.get("run_id") or 0),
                    status_mp_q=StatusBoard.get_mp_queue(),
                )
            )
        except ConfigError as exc:
            logger.error("Could not start skill '%s': %s", name, exc)
            self._report_launch_failure(int(data.get("run_id") or 0), str(exc))
            return
        except Exception as exc:
            logger.exception("Could not start skill '%s'", name)
            self._report_launch_failure(int(data.get("run_id") or 0), str(exc))
            return
        logger.info("Started skill '%s' (pid=%s)", name, skill.pid)
        self._reserve_encoder_core()

    def _report_launch_failure(self, run_id: int, reason: str) -> None:
        """End a run that never started: the controller believes it runs, and asks again, until a row says otherwise."""
        self._launch_failures[run_id] = reason
        self.skills_status_buffer.put(skill_id=run_id, status=int(SkillStatus.FAILED), timestamp=time.time())

    @action_handler(ActionType.STOP_SKILL)
    def stop_named_skill(self, action, t_now: float) -> bool:
        """Stop the run the controller named; a retried stop for a run already gone is ignored.

        Without the run id check, a stop the controller retries for a run
        that has since been replaced would stop its replacement.
        """
        data = action.data
        name = str(data.get("skill") or "")
        run_id = data.get("run_id")
        if run_id is None:
            self.stop_skill(name)
            return True
        deferred = self._deferred_starts.get(name)
        if deferred is not None and int(deferred.get("run_id") or 0) == int(run_id):
            self._deferred_starts.pop(name)
        running = self._local_skills.get(name)
        if running is not None and running.skill_id == int(run_id):
            self.stop_skill(name)
        return True

    @action_handler(ActionType.START_SERVICE)
    def start_service(self, action, t_now: float) -> bool:
        return self._route_service_action(action)

    @action_handler(ActionType.STOP_SERVICE)
    def stop_service(self, action, t_now: float) -> bool:
        return self._route_service_action(action)

    def _route_service_action(self, action) -> bool:
        """Hand a service start/stop to the module whose processor computes it.

        Robot-side processors live in their module's process, so the request
        travels on that module's action queue like any other command.
        """
        module_name = str(action.data.get("module") or "")
        queue = self.action_queues.get(module_name)
        if queue is None:
            logger.warning("Service action for unknown module '%s'", module_name)
            return True
        queue.put(
            ModuleAction(
                action_type=action.action_type,
                params={
                    "field": action.data.get("field"),
                    "params": action.data.get("params") or {},
                },
            )
        )
        return True

    def stop_skill(self, name: str, timeout: float = 5.0) -> None:
        """Ask a robot-side skill to stop; the reaper finishes the job.

        Joining here would hold the control loop for as long as the skill's
        last tick takes — a policy skill mid-inference is hundreds of
        milliseconds — and no action is read meanwhile. The relay queues
        only a bounded backlog toward the robot, so a long stall turns into
        dropped commands rather than late ones.
        """
        self._deferred_starts.pop(name, None)
        skill = self._local_skills.get(name)
        if skill is None:
            return
        logger.info("Stopping skill '%s' (pid=%s)", name, skill.pid)
        skill.request_stop()
        self._stopping_skills[name] = (skill, time.monotonic() + float(timeout))
        self.forget_skill(skill)

    def _reap_stopping_skills(self, force: bool = False) -> None:
        """Retire skills that have finished stopping, and cancel their chunks.

        The waypoints a skill scheduled outlive it, so cancelling them is part
        of stopping it — otherwise the next skill to command those modules
        spends seconds fighting a trajectory whose author is gone. Only once
        the skill is dead: its final tick dispatches one more chunk after the
        stop is requested.
        """
        now = time.monotonic()
        for name, (skill, deadline) in list(self._stopping_skills.items()):
            if skill.is_alive():
                if not (force or now >= deadline):
                    continue
                logger.warning("Skill '%s' did not stop; terminating", name)
                skill.terminate()
                skill.join(timeout=1.0)
            self._stopping_skills.pop(name, None)
            for module_name in skill.commanded_module_names():
                module = self.modules.get(module_name)
                if module is None:
                    continue
                if int(ActionType.CANCEL_TRAJECTORY) in module.action_handlers:
                    self.action_queues[module_name].put(
                        ModuleAction(action_type=ActionType.CANCEL_TRAJECTORY)
                    )
            logger.info("Skill '%s' stopped", name)
            deferred = self._deferred_starts.pop(name, None)
            if deferred is not None:
                self._launch_named_skill(name, deferred)

    def stop_all_skills(self, timeout: float = 5.0, wait: bool = True) -> None:
        """Stop every robot-side skill, waiting for them out unless told not to.

        Shutdown waits, because the shared memory a skill is still reading is
        about to be released. The watchdog does not: a skill finishing an
        inference must not delay the safe hold that follows it, and whatever
        its last tick dispatched is undone by the reaper's cancel.
        """
        self._deferred_starts.clear()
        for name in list(self._local_skills):
            self.stop_skill(name, timeout=timeout)
        if not wait:
            return
        deadline = time.monotonic() + float(timeout)
        while self._stopping_skills and time.monotonic() < deadline:
            self._reap_stopping_skills()
            time.sleep(0.01)
        self._reap_stopping_skills(force=True)

    def connect(self, skip_calibrate: bool = False):
        # Before anything dials the relay, the forked modules' clock sync included.
        self.cfg.connection = resolve(self.cfg.connection)
        # Align wall-clock stamps with the relay before accepting actions.
        self.sync_clock()

        if self.is_sim:
            from solarian.sim.runtime import sim_connect
            sim_connect(self)
            return

        for module_name, module in self.modules.items():
            module.load_calibration()

            if not module.needs_motor_calibration():
                logger.info(f"No calibration required for module {module_name}")
                # A process module opens its devices in its own process; a
                # thread or inline one never gets that chance, so it opens them here.
                if not module.execution_mode.crosses_process_boundary:
                    module.connect()
                continue

            module.connect()

            if module.calibration is None:
                if skip_calibrate:
                    module.disconnect()
                    continue
                module.calibrate()

            calibration = module.require_calibration()
            if not module.is_calibrated():
                module.write_calibration()

            module.disconnect()
            module.connect(calibration)

            logger.info(f"Calibration loaded for module {module_name}")

        self.connected = True
        logger.info("Robot connected")

    def sync_clock(self) -> None:
        """Estimate wall-clock offset vs the relay server (soft-fail)."""
        try:
            # Use a temporary ZMQ context and tear it down — do not touch the
            # robot's long-lived context (created after module fork).
            result = sync_with_server(
                self.cfg.connection.ip,
                self.cfg.connection.clock_sync_port,
                connection=self.cfg.connection,
            )
            StatusBoard.set("Clock offset (ms)", result.offset_s * 1000.0)
            StatusBoard.set("Clock sync RTT (ms)", result.rtt_s * 1000.0)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Clock sync failed (%s); using local wall clock (offset=%.1f ms)",
                exc,
                get_offset() * 1000.0,
            )

    def _init_sockets(self) -> None:
        """Create ZMQ sockets after module processes have been forked."""
        if self.context is not None:
            return
        self.context = zmq.Context()
        self._dial_action_socket()
        self._dial_state_socket()
        if curve.is_enabled(self.cfg.connection):
            logger.info(
                "Robot link is CURVE-encrypted to relay key %s",
                self.cfg.connection.curve_server_key,
            )

    def _dial_action_socket(self) -> None:
        """(Re)open the action socket to the relay ``cfg.connection`` names now."""
        if self.action_socket is not None:
            self.action_socket.close(linger=0)
        self.action_socket = self.context.socket(zmq.PULL)
        curve.apply_client(self.action_socket, self.cfg.connection, "robot actions")
        self.action_socket.connect(
            f"tcp://{self.cfg.connection.ip}:{self.cfg.connection.action_sender_port}"
        )

    def _dial_state_socket(self) -> None:
        """(Re)open the state socket to the relay ``cfg.connection`` names now."""
        if self.state_socket is not None:
            self.state_socket.close(linger=0)
        # Frames queued for the old address are gone with the socket, and the
        # relay at the new one may be a release that never confirms and reads
        # only JPEG.
        self._image_acked = None
        self._relay_codecs = frozenset()
        for encoder in self._video_encoders.values():
            encoder.request_keyframe()
        for stream in self._passthrough.values():
            stream.drop()
        self.state_socket = self.context.socket(zmq.PUB)
        # Not CONFLATE: each message carries only the modules that advanced,
        # so conflating would let a joint-only message replace one carrying
        # a camera frame. PUB drops at the high-water mark instead of
        # blocking, which bounds the backlog when the relay stalls.
        self.state_socket.setsockopt(zmq.SNDHWM, _STATE_SNDHWM)
        curve.apply_client(self.state_socket, self.cfg.connection, "robot state")
        self.state_socket.connect(
            f"tcp://{self.cfg.connection.ip}:{self.cfg.connection.state_receiver_port}"
        )

    def _open_packet_rings(self) -> None:
        """Give each camera whose bus publishes its encoded packets a ring to
        the preview. Before the modules fork, for the reason
        :meth:`_open_recorder` gives."""
        if not self.cfg.preview_passthrough:
            return
        from solarian.core.recording import build_schema

        for camera in build_schema().cameras:
            module = self.modules.get(camera.module)
            if module is None:
                continue
            sensor = module.sensors[camera.sensor]
            if not (issubclass(sensor.bus_class, ArchivesFrames) and sensor.bus_class.publishes_packets):
                continue
            ring = PacketRing(self.shm_manager)
            module.packet_rings[camera.sensor] = ring
            self._passthrough[camera.name] = PassthroughStream(ring, bgr=sensor.cfg.color_mode == "bgr")

    # ========= recording ============
    def _open_recorder(self) -> None:
        """Start one encoder per camera and the session recorder.

        Runs before the modules fork, because a camera bus reaches its encoder
        the same way it reaches its observation buffer: by having been handed
        the shared memory while it was still in this process.
        """
        cfg = self.cfg.recording
        if not cfg.enabled:
            return

        from solarian.core.recording import (
            CameraMeta,
            SessionRecorder,
            VideoWriter,
            build_schema,
            build_structure,
        )

        schema = build_schema()
        fps = float(cfg.fps if cfg.fps is not None else self.cfg.fps)
        writers: dict[str, VideoWriter] = {}
        cameras: dict[str, CameraMeta] = {}

        for camera in schema.cameras:
            module = self.modules.get(camera.module)
            if module is None:
                continue
            sensor_cfg = module.sensors[camera.sensor].cfg
            height, width, _ = self._archive_shape(sensor_cfg)
            writer = VideoWriter(
                name=camera.name,
                fps=fps,
                shape=(height, width, 3),
                codec=cfg.codec,
                crf=cfg.crf,
                keyint=cfg.keyint,
                preset=cfg.preset,
                threads=cfg.threads,
                x264_options=cfg.x264_options,
                input_pix_fmt="bgr24" if sensor_cfg.color_mode == "bgr" else "rgb24",
                buffer_size=cfg.queue_size,
            )
            module.archive_sinks[camera.sensor] = writer.open(self.shm_manager)
            writers[camera.name] = writer
            cameras[camera.name] = CameraMeta(
                width=width,
                height=height,
                color_mode=sensor_cfg.color_mode,
                source_fps=float(sensor_cfg.fps),
                sensor_mode=f"{sensor_cfg.width}x{sensor_cfg.height}",
                # Stored rather than applied: the archive is pre-remap, so
                # export needs to know which calibration to warp it with.
                optical_remap=sensor_cfg.optical_remap,
                observation_resize=(
                    (sensor_cfg.resize_width, sensor_cfg.resize_height)
                    if sensor_cfg.resize_width is not None
                    else None
                ),
                remap_size=(
                    (sensor_cfg.remap_width, sensor_cfg.remap_height)
                    if sensor_cfg.remap_width is not None
                    else None
                ),
            )

        self.recorder = SessionRecorder(
            root=project_path(cfg.root) / self.identity.dir_name,
            # Until a controller names one. `solarian record name=...` does;
            # an ordinary teleop session has no name to give.
            session=None,
            robot_id=self.identity.robot_id,
            host=self.identity.host,
            fps=fps,
            writers=writers,
            robot=build_structure(self),
            cameras=cameras,
            video_options={
                "codec": cfg.codec,
                "crf": cfg.crf,
                "keyint": cfg.keyint,
                "preset": cfg.preset,
                "pix_fmt": "yuv420p",
            },
            max_session_bytes=(
                int(cfg.max_session_gb * 1e9) if cfg.max_session_gb else None
            ),
            schema=schema,
        )

        # Every command a module receives passes through its action queue,
        # whichever process put it there, so that is where they are read back
        # for the table. Opened here, before anything forks, because a copy of
        # the queue is how a robot-side skill reaches the module at all.
        for queue in self.action_queues.values():
            queue.open_tap(self.shm_manager)

        if cfg.trace:
            from solarian.core.recording.trace import TraceChannel

            for module in self.modules.values():
                columns = module.trace_columns()
                if columns:
                    module.trace_channel = TraceChannel(self.shm_manager, columns)

    def _archive_shape(self, sensor_cfg) -> tuple[int, int, int]:
        """``(height, width, 3)`` of the frames this camera will archive."""
        if self.is_sim:
            # MuJoCo renders straight to the observation size, so there is no
            # higher-fidelity source to keep. See sim.runtime._camera_spec.
            if sensor_cfg.resize_width is not None:
                height, width = sensor_cfg.resize_height, sensor_cfg.resize_width
            else:
                height, width = sensor_cfg.height, sensor_cfg.width
        elif sensor_cfg.rotation in (90, -90):
            height, width = sensor_cfg.width, sensor_cfg.height
        else:
            height, width = sensor_cfg.height, sensor_cfg.width

        if sensor_cfg.archive_width is not None and sensor_cfg.archive_height is not None:
            height, width = sensor_cfg.archive_height, sensor_cfg.archive_width
        return int(height), int(width), 3

    def _assign_own_cores(self) -> None:
        """Give each ``own_core`` module a core, and move this process off them.

        Runs before anything forks, so every process and thread started after
        inherits the narrowed set; an own-core module and the bus server on
        its port pin themselves to its core as they start.
        """
        wanting = [
            module for module in self.modules.values()
            if module.cfg.own_core and module.execution_mode is not ExecutionMode.INLINE
        ]
        if not wanting or not self._all_cores:
            return
        # The last core is the encoder's, and the rest of the robot needs two.
        free = self._all_cores[2:-1]
        for module in wanting:
            if not free:
                logger.warning(
                    "Module '%s' asks for a core of its own, but %d cores leave none to "
                    "spare: the encoder keeps one and the rest of the robot needs two. "
                    "It shares them.",
                    module.name,
                    len(self._all_cores),
                )
                continue
            module.core = free.pop()
            logger.info("Module '%s' runs on core %d of its own", module.name, module.core)
        owned = {module.core for module in wanting if module.core is not None}
        if owned:
            os.sched_setaffinity(0, [core for core in self._all_cores if core not in owned])

    def _reserve_encoder_core(self) -> None:
        """Keep the control path off the core the encoder pins itself to.

        ``VideoWriter.run`` confines itself to the last core, which buys
        nothing while the scheduler is still free to put the camera module or
        a policy skill on that same core. Only in force while an episode is
        open: an idle encoder sits blocked on its queue, and a quarter of the
        board is too much to pay for a process that is not running.

        Re-applied whenever a skill starts, because a skill launched after
        the episode opened was forked with the reservation already in place
        on the parent but is not in ``_local_skills`` at that point.

        A process on a core of its own (``own_core``) is left where it is,
        and nothing else is moved onto that core.
        """
        owned = {module.core for module in self.modules.values() if module.core is not None}
        shared = [core for core in self._all_cores if core not in owned]
        # Below three cores, taking one away costs the control path more than
        # the encoder's migrations do. Matches VideoWriter's own threshold.
        if len(shared) < 3:
            return
        _, recording, *_ = self._recording_snapshot()
        cores = set(shared[:-1] if recording else shared)
        pids = [
            os.getpid(),
            *(module.pid for module in self.modules.values() if module.core is None),
            *(skill.pid for skill in self._local_skills.values()),
            *(srv.pid for srv in self._bus_servers if srv.core is None),
        ]
        # Affinity is a thread property, and passing a process id moves only
        # that process's main thread. That is the one that matters in each
        # case here — the control loop, a module's worker body, a bus
        # server's read loop — and threads started afterwards inherit it.
        for pid in pids:
            if pid is None:
                continue
            try:
                os.sched_setaffinity(pid, cores)
            except OSError:
                # Exited between building the list and getting here.
                continue

    @action_handler(ActionType.RECORD_START)
    def start_recording(self, action, t_now: float) -> bool:
        self._record_request = int(action.data.get("request", 0))
        if self.recorder is None:
            logger.warning("Recording is disabled on this robot; ignoring RECORD_START")
            return True
        # An encoder holds one episode at a time, so a take cannot open until
        # the previous one is closed. Usually already true by the time the
        # operator presses r again.
        self._await_seal()
        session = action.data.get("session")
        dir_name = action.data.get("dir_name")
        # Off the wire, and joined onto a path: a separator would file the
        # session outside this robot's folder.
        if dir_name and (Path(dir_name).name != dir_name or dir_name.startswith(".")):
            logger.warning("Ignoring session directory %r from the controller", dir_name)
            dir_name = None
        if dir_name:
            self.recorder.open_session(session, dir_name=dir_name)
        elif session:
            self.recorder.open_session(session)
        cameras = action.data.get("cameras")
        if cameras is not None and not (
            isinstance(cameras, list) and all(isinstance(c, str) for c in cameras)
        ):
            logger.warning("Ignoring camera list %r from the controller", cameras)
            cameras = None
        self.recorder.start_episode(
            task=action.data.get("task"),
            skill=action.data.get("skill"),
            min_index=action.data.get("min_episode"),
            cameras=cameras,
        )
        self._reserve_encoder_core()
        return True

    @action_handler(ActionType.RECORD_STOP)
    def stop_recording(self, action, t_now: float) -> bool:
        self._record_request = int(action.data.get("request", 0))
        if self.recorder is not None:
            self._seal_off_the_control_loop(self.recorder.end_episode)
        return True

    @action_handler(ActionType.RECORD_DROP)
    def drop_recording(self, action, t_now: float) -> bool:
        self._record_request = int(action.data.get("request", 0))
        if self.recorder is not None:
            self._seal_off_the_control_loop(self.recorder.drop_episode)
        return True

    def _seal_off_the_control_loop(self, seal) -> None:
        """Finish an episode on a thread of its own.

        Sealing blocks until every encoder has drained its backlog and closed
        its mux. The backlog is deliberately deep — that is what lets the
        encoder fall behind during a burst of motion instead of dropping
        captures — so on the control loop it would be seconds of frozen arm,
        and the deeper the queue the longer the freeze. Recording itself stops
        immediately either way: the recorder clears its flag before any of the
        blocking work.

        The controller repeats a boundary until it sees it acknowledged, so the
        stop being sealed arrives again while it seals; waiting for that seal
        here would freeze the loop for all of it, and drop every command sent
        meanwhile as stale.
        """
        if self._seal_thread is not None and self._seal_thread.is_alive():
            return
        self._await_seal()

        def seal_then_widen():
            # The encoder keeps its reserved core until its backlog is on
            # disk. Lifting the reservation when recording stops rather than
            # when the encoder goes idle would hand the control path a core
            # the encoder is still working flat out on.
            seal()
            self._reserve_encoder_core()

        self._seal_thread = threading.Thread(
            target=seal_then_widen, name="EpisodeSeal", daemon=True
        )
        self._seal_thread.start()

    def _await_seal(self) -> None:
        """Block until the episode being sealed, if any, is on disk."""
        if self._seal_thread is not None:
            self._seal_thread.join()
            self._seal_thread = None

    def initialize(self):
        # if not self.is_connected():
        #     raise Exception("Robot not connected, cannot initialize, must call connect() first.")
        # initialize modules
        logger.info("Initializing modules")
        for module_name, module in self.modules.items():
            # A process module reconnects in its own process, and what
            # initialize() set up here would not survive that: the bus state
            # lives in this process, and a disconnect may disable its motors.
            # worker_setup() initializes it there instead.
            if module.execution_mode.crosses_process_boundary:
                continue
            module.initialize_hardware()
        logger.info("Robot initialized")

    def on_start(self):
        """Hook method called after observation threads start but before control loop.
        
        Override this in subclasses to start additional threads or perform
        setup that should happen right before the main control loop begins.
        """
        pass

    def start(self):
        self.running = True
        self._bus_servers = []
        setup_process_logging(logger_name=None)

        # Queues only — do not start the UI thread until after module forks.
        StatusBoard(start_ui=False)
        status_mp_q = StatusBoard.get_mp_queue()
        
        try:
            # Release parent-process hardware connections before forking so that
            # child processes can open their own clean handles (required for e.g.
            # macOS AVFoundation cameras which only allow one consumer). In sim
            # this clears the parent-side buses while keeping each module's
            # BusClient override so the forked children re-attach to the world.
            # A thread or inline module runs in this process and is never
            # reconnected, so it keeps its connection.
            for module in self.modules.values():
                module._status_mp_q = status_mp_q
                if module.execution_mode.crosses_process_boundary:
                    module.disconnect()

            self._assign_own_cores()
            if self.is_sim:
                # The single MuJoCo world server (started in connect()) is the
                # sole "bus server"; no hardware ports to share.
                self._bus_servers = [self._world_server] if self._world_server is not None else []
            else:
                # For every port shared by 2+ modules, spin up a BusServer that
                # owns the real serial connection and hand each module a
                # BusClient proxy.  Modules keep their own processes; they just
                # talk to the server instead of opening the port themselves.
                self._start_shared_bus_servers()
                governors = cpu_governors() - {"performance"}
                if governors:
                    logger.warning(
                        "CPU frequency governor is %s: the clock slows between control "
                        "ticks, and ticks run late while it speeds back up. The "
                        "'performance' governor holds it at full speed: "
                        "https://solarian.dev/docs/latency",
                        ", ".join(sorted(governors)),
                    )

            from solarian.core.recording.identity import RobotIdentity

            self.identity = RobotIdentity.resolve(
                type(self).__name__, getattr(self.cfg, "robot_id", None)
            )
            logger.info("Robot instance %s", self.identity.dir_name)
            self._open_recorder()
            self._open_packet_rings()

            # Launched together and only then awaited: each worker spends
            # seconds importing and opening its device before its first tick,
            # and nothing in one module's startup waits on another's.
            for module_name, module in self.modules.items():
                # The whole connection, not just host and port: with CURVE on,
                # the clock port refuses a plaintext peer like every other relay
                # socket, so a forked module needs the keys too.
                module._clock_sync_connection = self.cfg.connection
                module.start(wait=False)
            for module in self.modules.values():
                module.start_wait()

            # Safe to become multithreaded now that children have forked.
            self._init_sockets()
            StatusBoard.start_ui()

            # Hook for subclasses to start additional threads
            self.on_start()

            threading.Thread(target=self._observation_sender, daemon=True).start()
            self.control_loop()
        finally:
            self.running = False
            self.disconnect()
        
    def is_calibrated(self):
        for module_name, module in self.modules.items():
            if not module.is_calibrated():
                return False
        return True

    def is_connected(self):
        return self.connected


    def disconnect(self):
        """Clean shutdown, you can extend this method to do other cleanup"""
        # run-robot's SIGTERM handler raises out of the main thread. Once
        # this has started, a second signal has to be ignored or it aborts
        # the camera close below.
        self._shutdown_started = True
        if self.is_sim:
            # Tear down the live viewer; the world server is terminated below
            # because it is listed in self._bus_servers.
            from solarian.sim.runtime import sim_teardown
            sim_teardown(self)

        self.running = False
        # Before the modules go: an episode still open has to be sealed while
        # its encoders are alive, or its mp4 is left without a footer. That
        # includes one a background seal has not finished with yet.
        self._await_seal()
        if self.recorder is not None:
            self.recorder.close()
            self.recorder = None
        if self.action_socket is not None:
            self.action_socket.close()
            self.action_socket = None
        if self.state_socket is not None:
            self.state_socket.close()
            self.state_socket = None
        for module in self.modules.values():
            # Stop first so the child closes its camera in teardown. SIGTERM
            # still runs that teardown; SIGKILL is only if the process is
            # stuck and would otherwise keep the pipeline locked.
            if module.is_alive():
                module.stop(wait=False)
                module.join(timeout=_MODULE_STOP_JOIN_S)
            if module.is_alive():
                module.terminate()
                module.join(timeout=_MODULE_TERM_JOIN_S)
            if module.is_alive():
                module.kill()
                module.join(timeout=_MODULE_KILL_JOIN_S)
            child_stats = module.get_profiling_stats()
            if child_stats is not None:
                merge_profiling_stats(child_stats)
            module.disconnect()
        for srv in self._bus_servers:
            if srv.is_alive():
                srv.terminate()
                srv.join(timeout=5)
        if self.context is not None:
            self.context.term()
            self.context = None
        self.connected = False

    def display(self):
        pass
        
            
    
    @profile
    def get_observation(self) -> Observation:
        """Create an observation with current robot state.

        Includes only modules that produced a new sample since the last call.

        Returns:
            Observation: Contains ModuleObs readings organized by module
        """
        observation = Observation()
        for module_name, obs_buffer in self.observation_buffers.items():
            # Count first. A sample that lands after this read is sent on
            # the next call; storing the count from after ``get`` would
            # skip it.
            count = obs_buffer.count
            if count == 0 or count == self._last_obs_count.get(module_name):
                continue
            # Every buffer here is in shared memory, so ``get`` builds a new
            # ModuleObs that the in-place compress on send cannot share.
            observation[module_name] = obs_buffer.get()
            self._last_obs_count[module_name] = count
        return observation

    @profile
    def process_action(self, action: Action):
        """Process received action
        Args:
            action (Action): Action to process
        """

        if action.action_type == ActionType.MODULE_ACTION:
            # Not recorded here. The queue below is where these meet the
            # commands a robot-side skill writes directly, and recording at
            # the one place both arrive is what keeps the table complete.
            for module_name, module_action in action.items():
                queue = self.action_queues.get(module_name)
                if queue is None:
                    # A controller that has not heard which modules are
                    # disabled yet, or runs an older version, still sends.
                    if module_name not in self._unrouted_action_modules:
                        self._unrouted_action_modules.add(module_name)
                        logger.warning("Dropping actions for module '%s': not running on this robot", module_name)
                    continue
                queue.put(module_action)
                StatusBoard.set(f"{module_name} Action Queue Size", queue.qsize())
        else:
            self._dispatch_action(action, time.monotonic())

    def update(self):
        """Update robot state"""
        pass

    def __str__(self):
        return f"{self.__class__.__name__}"

    def calibrate(self):
        for module_name, module in self.modules.items():
            module.calibrate()

    def write_calibration(self):
        for module_name, module in self.modules.items():
            module.write_calibration()
        

     # ========= action dispatch system ============
    def _dispatch_action(self, action: Action, t_now: float) -> bool:
        """
        Dispatch an action to its registered handler.
        
        Args:
            action: The Action object from the queue
            t_now: Current monotonic time
            
        Returns:
            bool: True to continue running, False to stop
        """
        handler_name = self.action_handlers.get(int(action.action_type))
        
        if handler_name:
            handler = getattr(self, handler_name)
            return handler(action, t_now)
        else:
            # Unknown action - log warning but continue
            if self.verbose:
                print(f"[Robot] Unknown action type {action.action_type}, ignoring")
            return True