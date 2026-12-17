from pydantic import BaseModel, Field, field_validator, model_validator, ConfigDict
from enum import Enum
from typing import Literal, Any

from solarian.core.execution import ExecutionMode


class SafeState(str, Enum):
    """What a module does when the link to whatever commands it goes quiet.

    Which one is safe is a property of the machine, not of the framework: an arm
    holding a payload must not drop it, and a light arm is safest limp.
    """
    #: Stop where you are: abandon any future waypoint, keep holding position.
    HOLD = "hold"
    #: Release torque, so the arm can be moved by hand.
    RELAX = "relax"

    def __str__(self):
        return self.value


class InterpolatorType(str, Enum):
    """Types of trajectory interpolators for modules."""
    POSE = "pose"       # 6D Cartesian with Slerp for rotation
    JOINT = "joint"     # N-dim joint space, linear interpolation
    SCALAR = "scalar"   # 1D value, linear interpolation
    
    def __str__(self):
        return self.value


class FisheyeDistortionConfig(BaseModel):
    """Calibrated OpenCV fisheye distortion for a simulated camera.

    MuJoCo renders a rectilinear (pinhole) image; these are the real camera's
    OpenCV fisheye intrinsics (``K``) and distortion coefficients (``D``) used to
    warp the pinhole render into an image that matches the real lens (e.g. a
    GoPro with a fisheye mod). ``K``/``D`` are the values produced by
    ``cv2.fisheye.calibrate`` at the ``calib_width`` x ``calib_height``
    resolution; they are rescaled to the render resolution automatically.

    Docs: https://solarian.dev/docs/simulation
    """
    #: 3x3 real-camera intrinsics matrix (row-major).
    K: list[list[float]]
    #: OpenCV fisheye distortion coefficients (k1, k2, k3, k4).
    D: list[float]
    #: Width (px) the ``K``/``D`` were calibrated at.
    calib_width: int
    #: Height (px) the ``K``/``D`` were calibrated at.
    calib_height: int
    #: Supersample factor for the pinhole source render (>1 reduces the heavy
    #: edge-stretch aliasing before the distortion remap downsamples it).
    render_scale: float = 1.0

class SimSensorConfig(BaseModel):
    """Simulation mapping for a sensor (e.g. the MuJoCo camera to render).

    Docs: https://solarian.dev/docs/simulation
    """
    #: Name of the MuJoCo camera to render for this sensor. Required when the
    #: robot runs with ``--sim``.
    camera: str | None = None
    #: Optional calibrated fisheye distortion applied to the rendered frames.
    distortion: FisheyeDistortionConfig | None = None

class ComponentConfig(BaseModel):
    """One addressable piece of hardware on a module: an actuator or a sensor.

    Docs: https://solarian.dev/docs/sensors
    """
    #: Bus address of the component, e.g. a servo's ID on its serial bus.
    id: int = 0
    #: Device the component is reached through: a serial port such as
    #: ``/dev/ttyACM0``, or a camera index or path.
    port: str
    #: Settings ``solarian setup-module`` writes to the component, such as a
    #: servo's ``id`` and ``baudrate``. Not read during normal runs.
    configs: dict[str, Any] = {}

class SensorConfig(ComponentConfig):
    """A camera or other frame-producing sensor.

    Docs: https://solarian.dev/docs/sensors
    """
    #: Frames per second requested from the sensor.
    fps: int
    #: Capture width (px) requested from the sensor.
    width: int
    #: Capture height (px) requested from the sensor.
    height: int
    #: Rotation applied to each frame, in degrees: ``0``, ``90``, ``180`` or
    #: ``-90``. ``0`` leaves the frame as captured.
    rotation: int | None = 0
    #: Channels per pixel in the observation image. ``3`` is color.
    channels: int = 3
    #: Channel order of the observation image: ``rgb`` or ``bgr``.
    color_mode: str = "rgb"
    #: FOURCC code requested from an OpenCV camera. Ignored by the Raspberry
    #: Pi camera.
    video_format: str = "MJPG"
    #: Width (px) the observation image is resized to. ``None`` (with
    #: ``resize_height``) keeps the capture size.
    resize_width: int | None
    #: Height (px) the observation image is resized to. ``None`` (with
    #: ``resize_width``) keeps the capture size.
    resize_height: int | None
    #: Path to a GoPro optical-remap JSON from ``solarian calibrate-umi-camera``.
    #: Relative paths are resolved against the project / conf directory. The
    #: warp is *not* applied on the capture path: a policy needs GoPro optics,
    #: and nothing else does, so whoever needs it applies it to the frames it
    #: reads. See :func:`solarian.core.optical_remap.load_policy_remap`.
    optical_remap: str | None = None
    #: Size of the remapped GoPro plane, for the consumers that build it. Unset
    #: uses the plane the calibration was solved on, which is four times the
    #: pixels a 224 policy crop can use. Only the aspect ratio reaches the
    #: policy, so this is purely how much detail to carry into the crop.
    remap_width: int | None = None
    #: Height of the remapped GoPro plane; see ``remap_width``.
    remap_height: int | None = None
    #: Resolution the recorded archive stream is captured at, before the
    #: optical remap and before the ``resize_*`` the observation path applies.
    #: Unset archives at the sensor's own ``width`` / ``height``. Lowering it
    #: is the knob for encoder CPU on a Raspberry Pi; it does not touch the
    #: sensor mode, so the field of view and the calibration stay valid.
    archive_width: int | None = None
    #: Height of the recorded archive stream; see ``archive_width``.
    archive_height: int | None = None
    #: Optional simulation mapping; used only when the robot runs with is_sim.
    sim: SimSensorConfig | None = None

class CameraConfig(SensorConfig):
    """A camera sensor.

    Docs: https://solarian.dev/docs/sensors
    """


class SimFollower(BaseModel):
    """A second MJCF joint driven by the same normalized servo command.

    URDF exports carry each joint and its limits. They do not carry the mate
    relation that ties two jaws to one servo, so the command is mapped through
    each joint's own range in the model.

    Docs: https://solarian.dev/docs/simulation
    """

    model_config = ConfigDict(extra="ignore")

    #: The MJCF joint the servo also drives.
    joint: str
    #: ``1`` drives this joint against the servo's own direction.
    drive_mode: int = 0


class ActuatorConfig(ComponentConfig):
    """Per-actuator yaml: deployment + measured values.

    The actuator class, default servo model, and continuous-vs-limited live on
    the Module declaration. Yaml ``model:`` / ``mode:`` override those defaults
    when set. ``type:`` in yaml is ignored (bus comes from ``bus_class``). A
    leftover nested ``sim:`` block is flattened on load.

    Docs: https://solarian.dev/docs/actuators
    """

    model_config = ConfigDict(extra="ignore")

    #: Serial port of this actuator's bus. Unset uses the port another
    #: actuator of the same module names, so one entry per bus is enough.
    port: str | None = None
    #: Servo model, e.g. ``sts3215``. Overrides the model the module declares.
    model: str | None = None
    #: How raw positions are normalized: ``range_0_100``, ``range_m100_100``
    #: or ``degrees``. Overrides the mode the module declares.
    mode: str | None = None
    #: MuJoCo joint this actuator drives when the robot runs with ``--sim``.
    #: The normalized range maps onto that joint's limits in the model, or
    #: onto -pi..pi when the joint has none.
    sim_joint: str | None = None
    #: Override, in joint units, for the low end of the normalized range.
    #: Leave unset so the model's limits apply; set it only to remap on purpose,
    #: e.g. to fit a nonlinear linkage the sim drives linearly.
    sim_range_min: float | None = None
    #: Override for the high end. See ``sim_range_min``.
    sim_range_max: float | None = None
    #: ``1`` inverts the direction in simulation, the counterpart of
    #: ``drive_mode`` on hardware.
    sim_drive_mode: int = 0
    #: Other joints this one servo drives in simulation, each through its own
    #: exported limits. Reads still come from ``sim_joint``.
    sim_followers: list[SimFollower] = Field(default_factory=list)
    #: Measured low end of travel, in raw encoder ticks. Written by
    #: ``solarian calibrate``.
    real_range_min: int | None = None
    #: Measured high end of travel, in raw encoder ticks. Written by
    #: ``solarian calibrate``.
    real_range_max: int | None = None
    #: Encoder-zero shift, in ticks, that makes the travel one linear window.
    #: Written by ``solarian calibrate``; legacy ``homing_offset`` is read too.
    center_offset: int | None = None
    #: ``1`` inverts the normalized direction of this actuator. Written by
    #: ``solarian calibrate``.
    drive_mode: int | None = None
    #: Motor settings written to this actuator every time its module
    #: initializes, under the bus's own names: ``loc_kp`` or ``limit_cur`` on
    #: Robstride, ``P_Coefficient`` on Feetech. They are written after the
    #: module's own defaults, so they win, and they are not saved to the
    #: motor's flash.
    motor_params: dict[str, int | float] = {}

    @model_validator(mode="before")
    @classmethod
    def _flatten_legacy_sim(cls, data):
        if not isinstance(data, dict):
            return data
        data = dict(data)
        data.pop("type", None)
        if "center_offset" not in data and "homing_offset" in data:
            data["center_offset"] = data["homing_offset"]
        data.pop("homing_offset", None)
        sim = data.pop("sim", None)
        if isinstance(sim, dict):
            if data.get("sim_joint") is None and sim.get("joint") is not None:
                data["sim_joint"] = sim["joint"]
            if "sim_drive_mode" not in data and "drive_mode" in sim:
                data["sim_drive_mode"] = sim["drive_mode"]
        return data


class ModuleConfig(BaseModel):
    """A module's ``conf/modules/<name>.yaml``: its loop, components and motion limits.

    Docs: https://solarian.dev/docs/modules
    """
    #: Rate of the module's control loop, in Hz.
    frequency: float
    #: False leaves the module out of this run: not bound, opened, observed or
    #: commanded. Its declarations in the robot, observation and action stay,
    #: so code that names it still imports.
    enabled: bool = True
    #: Most recent observations a reader can get at once, i.e. the history a
    #: skill can see: get_max_k / frequency seconds. Each slot costs a full
    #: observation of shared memory, which for a camera is a whole frame.
    get_max_k: int = 32
    #: Seconds the module's worker has to complete its first tick before the
    #: launch fails. A process module connects and runs ``initialize()`` in
    #: that window, which on a CAN arm takes several seconds.
    launch_timeout: float = 15.0
    #: Overrides the module class's ``execution_mode``. Lets the same module
    #: run in a process in production and inline in a test or on a small host.
    execution: ExecutionMode | None = None

    #: Per-actuator config, keyed by the actuator's attribute name on the module.
    actuators: dict[str, ActuatorConfig] = {}
    #: Per-sensor config, keyed by the sensor's attribute name on the module.
    sensors: dict[str, SensorConfig] = {}

    #: Seconds between a reading being physically true and this module
    #: stamping it, subtracted at the point of stamping in
    #: ``update_observations`` so every consumer sees the corrected instant.
    #: On a bus that reports when each value arrived (Robstride), only the
    #: part before it reached this host: the age since is measured per read.
    #: Measured by ``solarian calibrate-arm`` / ``calibrate-gripper``.
    receive_latency: float = 0.0

    #: What this module does when the robot's action-link watchdog fires. See
    #: :class:`SafeState`.
    link_lost: SafeState = SafeState.HOLD

    #: Cut torque once the module is set up, and keep it off until its first
    #: motion command. For an arm left where it rests between runs, whose
    #: motors would otherwise heat holding it there.
    start_relaxed: bool = False

    #: Scheduling niceness of the module's process and of the bus server on
    #: its port, from -20 (first) to 19; a bus server shared by several
    #: modules takes the lowest. Below 0 keeps the loop on time while the
    #: host is busy, and needs permission: see
    #: https://solarian.dev/docs/latency. A module run inline keeps its host's.
    nice: int = Field(default=0, ge=-20, le=19)

    #: Run the module's process, and the bus server on its port, on a CPU
    #: core nothing else is scheduled on. Niceness decides who runs first on
    #: a core; this keeps the loop from waiting for one at all. Takes the
    #: second-to-last core, as the video encoder has the last, and only on a
    #: host with four or more. A module run inline keeps its host's cores.
    own_core: bool = False

    #: Operator-chosen home (normalized joint values), written by ``solarian calibrate``.
    #: Skill poses like ``move.yaml`` ``home`` are a separate vocabulary.
    home: dict[str, float] = {}

    #: Deprecated sidecar JSON. Motor calibration now lives on each actuator
    #: (``real_range_*`` / ``center_offset`` / ``drive_mode``). Still read as a
    #: fallback when those fields are empty.
    calibration_file: str | None = None

    #: Space waypoints are interpolated in: ``joint`` (per joint, linear),
    #: ``pose`` (Cartesian, Slerp for rotation) or ``scalar`` (one value).
    interpolator_type: InterpolatorType = InterpolatorType.JOINT
    #: Speed limit for interpolated moves. One value or per joint on a joint
    #: interpolator; ``[pos m/s, rot rad/s]`` on a pose interpolator.
    max_speed: float | list[float] = 1.0
    #: Acceleration limit for ``moveL`` / ``moveJ`` / ``stopL``, shaped like
    #: ``max_speed`` (``[pos m/s^2, rot rad/s^2]`` on a pose interpolator).
    #: ``None`` keeps go-to moves at constant speed with no ramp.
    max_accel: float | list[float] | None = None
    #: Joint acceleration limit (rad/s^2) for an arm's ``moveJ``; ``max_accel``
    #: is Cartesian there. ``None`` keeps ``moveJ`` at constant speed.
    max_joint_accel: float | None = None
    #: Joint speed limit (rad/s) on an arm: ``moveJ`` never exceeds it, and
    #: Cartesian moves are slowed so no joint has to. ``None`` leaves joints
    #: unlimited and ``moveJ`` at the speed its caller names.
    max_joint_speed: float | None = None
    #: Where an arm's trajectory restarts when scheduled waypoints replace the
    #: unused tail of earlier ones. ``commanded`` continues from the pose it
    #: was commanding, as UMI does, and restarts from the measured pose only
    #: once the arm has stopped following; ``measured`` always restarts there,
    #: which steps the command back by the arm's tracking lag on every chunk.
    splice_from: Literal["commanded", "measured"] = "commanded"
    #: How an arm's trajectory passes through scheduled waypoints. ``linear``
    #: is a straight segment between each pair, so velocity steps at every
    #: waypoint; ``cubic`` is a curve through the same waypoints whose velocity
    #: is continuous, starting from the velocity the arm already has.
    pose_interpolation: Literal["linear", "cubic"] = "linear"
    #: Seconds between commanding a motion and the hardware performing it.
    #: The mirror of :attr:`receive_latency`: that one moves a timestamp
    #: backwards, this one moves a target time earlier, so a waypoint has to be
    #: sent ``action_latency`` before it is due. Read by whoever schedules
    #: waypoints rather than applied here, because the module cannot tell a
    #: deadline it should anticipate from one it should hit exactly.
    action_latency: float = 0.0
    #: Shortest drive horizon (s) for ``SERVO_*`` actions (``servoL`` /
    #: ``servoJ`` / ``drive_to_waypoint``): how far ahead a servo target is
    #: placed, sized from the interval between incoming actions.
    drive_horizon_min_s: float = 1.0 / 30.0
    #: Longest drive horizon (s) for ``SERVO_*`` actions.
    drive_horizon_max_s: float = 0.12
    #: Smoothing factor (0-1) of the moving average of the interval between
    #: ``SERVO_*`` actions. Higher follows rate changes faster.
    drive_horizon_ema_alpha: float = 0.2
    #: Drive horizon as a multiple of that averaged interval, before clamping
    #: to ``drive_horizon_min_s`` / ``drive_horizon_max_s``.
    drive_horizon_multiplier: float = 1.5

class RemoteInputConfig(ModuleConfig):
    """Config for a teleop device sampled off-process.

    Reuses the device's own yaml, so substituting a remote sampler for a local
    module needs no second config file — only the hardware fields stop meaning
    anything, because this process has no bus to reach them with.

    Docs: https://solarian.dev/docs/modules
    """
    #: Publish nothing once the newest sample is older than this. A dropped input
    #: link must stop the follower where it is, not latch the last pose.
    stale_after_s: float = 0.25

    @field_validator("enabled", mode="before")
    @classmethod
    def _requested_by_name(cls, _value):
        """Ignore an ``enabled: false`` from the local module's yaml.

        Naming the module in ``remote_input_modules`` is what asks for it. The
        yaml's flag is about this host's hardware: a profile with no device
        plugged in turns the local driver off, and that is the very host a
        remote sampler stands in on.
        """
        return True

    @field_validator("calibration_file", mode="before")
    @classmethod
    def _calibration_belongs_to_the_sampler(cls, _value):
        """Drop any calibration file the local module's yaml names.

        The sampler owns calibration for a device it is the only one holding, and
        sends normalized values; a controller with no bus cannot read a
        calibration back to compare, so keeping the path would only make
        ``Controller.connect`` try to calibrate hardware that is not there.
        """
        return None


class ConnectionConfig(BaseModel):
    """How the robot and the controller reach the relay server. Usually set per
    host layout in ``conf/deployment/<name>.yaml``.

    Docs: https://solarian.dev/docs/servers
    """
    #: Address of the relay server. The relay itself binds every interface.
    ip: str
    #: Port the relay sends actions to the robot on.
    action_sender_port: int
    #: Port the relay receives the controller's actions on.
    action_receiver_port: int
    #: Port the relay publishes the robot's observations to controllers on.
    state_sender_port: int
    #: Port the relay receives the robot's observations on.
    state_receiver_port: int
    #: ZMQ REP port for application-level clock sync (Cristian / NTP-style).
    #: Controller and robot estimate an offset so ``SCHEDULE_*`` stamps share
    #: the relay server's wall clock without requiring OS NTP/root.
    clock_sync_port: int = 5559
    #: CurveZMQ (see :mod:`solarian.core.curve`). Unset on all three leaves the
    #: link plaintext, which is fine on a LAN and not fine for a relay reachable
    #: from the internet. Generate with ``solarian keygen``.
    #: The relay's public key. Set on the robot and the controller, so each knows
    #: which relay it is willing to talk to.
    curve_server_key: str | None = None
    #: Public half of this peer's own keypair. On the relay, the key the
    #: clients carry as ``curve_server_key``.
    curve_public_key: str | None = None
    #: Secret half of this peer's own keypair. Keep it out of committed yaml,
    #: e.g. with ``${oc.env:...}``.
    curve_secret_key: str | None = None
    #: Seconds of controller silence after which the robot stops its skills and
    #: puts every module in its ``link_lost`` state. ``None`` disables the
    #: watchdog, which is defensible on a LAN and is not once the command path
    #: crosses the internet: without it a dropped link leaves the follower
    #: driving toward the last waypoint it was given with nobody left to change
    #: its mind. Lives on the link rather than on the robot so that switching
    #: connection profile switches the safety behaviour with it.
    link_timeout_s: float | None = None
    #: How often an idle controller tells the robot it is still there. Has to
    #: stay well under ``link_timeout_s``; a third of it is a reasonable rule, so
    #: one lost heartbeat does not trip the watchdog.
    heartbeat_s: float = 0.5
    #: Where to ask for the relay's current address, for a relay that can move
    #: (one Solarian Base hosts). Asked before dialing and again whenever the
    #: link drops; ``ip``, the ports and ``curve_server_key`` above are then the
    #: last known answer, dialed when the URL cannot be reached. The answer is
    #: JSON: ``{"ip": ..., "ports": {<the five port fields>}, "curve_server_key": ...}``.
    resolve_url: str | None = None
    #: Bearer token for ``resolve_url``. A credential, like ``curve_secret_key``.
    resolve_token: str | None = None

class ArchiveConfig(BaseModel):
    """Where a recording side writes its sessions, and how it encodes video.

    Shared by the robot's :class:`RecordingConfig` and the controller's
    :class:`ControllerRecordingConfig`: both write the same session layout.

    Docs: https://solarian.dev/docs/recording
    """

    #: Where sessions are written. Relative paths resolve against the project,
    #: which is only the right default while the project lives on local disk —
    #: point this elsewhere rather than mux an mp4 over a network mount.
    root: str = "recordings/robot"
    #: Grid the archive video is encoded onto. Defaults to the side's ``fps``.
    fps: float | None = None
    #: FFmpeg video encoder for the archive mp4s.
    codec: str = "libx264"
    #: Constant Rate Factor. 18 is near-transparent, 23 is the x264 default;
    #: 20 keeps an archive that survives a later re-encode at policy resolution.
    crf: int = 20
    #: Keyframe interval, in frames. Not, despite appearances, about random
    #: access — nothing seeks an archive, the export decodes each one start to
    #: finish. What a short GOP actually buys is quality, because every
    #: keyframe is a fresh anchor the following frames drift from: measured on
    #: wrist-camera footage, 30 holds 4 dB more luma PSNR than 120 at the same
    #: crf. It also bounds what a killed episode loses, since ``frag_keyframe``
    #: starts a fragment per keyframe. It is paid for in size and a little CPU,
    #: keyframes being the bulky, expensive ones.
    keyint: int = 30
    #: x264 speed preset (``ultrafast`` ... ``veryslow``): faster presets cost
    #: less CPU and make bigger files.
    preset: str = "veryfast"
    #: Raw libx264 knobs, applied over whatever ``preset`` chose. The presets
    #: move a dozen settings together, which is a blunt way to buy CPU; naming
    #: the one that matters is cheaper. Motion estimation is that one, and
    #: ``{"x264-params": "subme=0:me=dia"}`` takes an eighth off the encode for
    #: 0.1 dB and no extra bits, where dropping the preset to ``superfast``
    #: saves the same CPU and doubles the file.
    x264_options: dict[str, str] = {}
    #: Encoder threads per camera. Frame threading trades total CPU for
    #: wall-clock, which is the wrong way round here: on a Pi 5 at 1014x760 a
    #: single thread costs 0.50 of a core against 0.55 for two and 0.63 for
    #: four, and one thread still finishes a frame in half its 33 ms slot.
    #: Raise it only if the encoder starts dropping frames.
    threads: int = 1
    #: Captures buffered per camera before frames are dropped rather than
    #: stalling the camera's loop. This is the encoder's licence to fall
    #: behind: scene motion drives its cost, so a burst of it puts the encoder
    #: over budget for a few seconds, and a queue deep enough to cover the
    #: burst turns dropped captures into a backlog it clears afterwards. Costs
    #: ``width * height * 3`` bytes a slot, so the useful depth is a question
    #: of how much RAM the board has and how long a take runs.
    queue_size: int = 64
    #: Stop recording once the session reaches this size.
    max_session_gb: float | None = 64.0


class RecordingConfig(ArchiveConfig):
    """Episode recording on the robot, at the fidelity only the robot has.

    On by default: a session that was not recorded cannot be recovered, and
    the cost of an mp4 nobody wanted is a deletion. ``max_session_gb`` is the
    counterweight — on-by-default without a cap fills an SD card.

    Docs: https://solarian.dev/docs/recording
    """

    #: Whether the robot starts encoders at all. A controller can only ask a
    #: robot with this on to record.
    enabled: bool = True
    #: Also store, per episode, what each arm and gripper commanded on every
    #: tick and what each skill traced (a policy's chunks and timings), under
    #: ``trace/``. What ``solarian analyze-episode`` reads; about 30 floats a
    #: tick per arm.
    trace: bool = True


class ControllerRecordingConfig(ArchiveConfig):
    """Which sides record an episode, and how the controller stores its own.

    The controller's dataset has the robot's layout, built from what reached
    the controller: the observations as received and the actions it sent.

    Docs: https://solarian.dev/docs/recording
    """

    #: Initial position of the GUI's controller recording switch. Read when an
    #: episode starts, so flipping it mid-episode applies to the next.
    controller: bool = True
    #: Initial position of the GUI's robot recording switch. Read when an
    #: episode starts, so flipping it mid-episode applies to the next.
    robot: bool = True
    #: Where the controller's sessions are written; see ``ArchiveConfig.root``.
    root: str = "recordings/controller"


class RobotConfig(BaseModel):
    """``conf/robot.yaml``, read by ``solarian run-robot``.

    Docs: https://solarian.dev/docs/robots
    """
    #: JPEG quality (1-100) of camera frames sent over the network.
    img_compression_quality: int
    #: Where the relay server is; see ``ConnectionConfig``.
    connection: ConnectionConfig
    #: Grid recorded archive video is encoded onto when ``recording.fps`` is
    #: unset.
    fps: int
    #: Rate camera frames are put on the wire for the preview and for skills
    #: and processors hosted off the robot. Robot-side skills read every
    #: capture from shared memory regardless.
    preview_image_hz: float = 30.0
    #: Camera frames sent that the relay has not confirmed yet. At the limit the
    #: robot skips frames until the relay catches up, so on a link slower than
    #: the preview the frame rate drops rather than the frames arriving late.
    #: Two frames take about a millisecond on a LAN; over the internet the
    #: preview stays about one round trip behind the camera.
    preview_images_in_flight: int = Field(default=2, ge=1)
    #: How camera frames are compressed for the wire. ``h264`` sends each
    #: camera as a video stream, about a seventh of the bytes of a JPEG at the
    #: same quality, once the relay says it reads it; until then, and with a
    #: relay too old to say, the robot sends JPEG. The relay and the controller
    #: decode it, so both need a release that knows it.
    preview_codec: Literal["jpeg", "h264"] = "jpeg"
    #: Ceiling of each camera's ``h264`` stream, in kbit/s. About 1500 keeps a
    #: 1014x760 camera sharp at 15 fps.
    preview_bitrate_kbps: int = Field(default=1500, ge=50)
    #: FFmpeg encoder for ``h264``: ``libx264`` in software (about 11 ms a
    #: frame on a Pi 5), or a board's hardware encoder such as a Pi 4's
    #: ``h264_v4l2m2m``.
    preview_encoder: str = "libx264"
    #: Send the H.264 or H.265 a camera already delivers (an IP camera, a UVC
    #: camera in H.264 mode) as it is, whatever ``preview_codec`` says, when
    #: the observation is that picture unchanged and the relay reads the
    #: codec. Saves the robot an encode and the picture a second generation of
    #: artifacts, at the camera's own frame rate and bitrate. Only for cameras
    #: whose bus publishes its packets.
    preview_passthrough: bool = True
    #: Name of this robot instance, e.g. ``left_station``. Sessions are filed
    #: under ``<RobotClass>_<robot_id>``; unset, the id is derived from the
    #: computer and the folder is ``<RobotClass>_<hostname>_<id>``. When one
    #: project runs on several robots, interpolate it from the deployment
    #: (``robot_id: ${deployment.robot_id}``).
    robot_id: str | None = None
    #: How the robot records episodes; see ``RecordingConfig``.
    recording: RecordingConfig = RecordingConfig()
    #: Run in MuJoCo instead of on hardware; set by ``run-robot --sim``. Older
    #: robot.yaml files carry ``sim: null``, which means hardware.
    sim: bool | None = None
    #: Open a window that draws the simulation; set by ``run-robot --view``.
    #: Only with ``sim``.
    view: bool | None = None

class ModelEndpointConfig(BaseModel):
    """One model behind one API.

    ``provider`` picks the wire format, not the vendor: an OpenAI-compatible
    server (vLLM, a gateway) is ``openai`` with its ``base_url``.

    Docs: https://solarian.dev/docs/agentic_controller
    """

    #: ``anthropic``, ``openai`` (chat completions), ``openai_responses``
    #: (``/v1/responses``: OpenAI reasoning models with tools) or, for the
    #: monitor only, ``openai_decisions`` (``/v1/decisions``).
    provider: str = "openai"
    #: Model name as the provider's API knows it.
    model: str
    #: Environment variable holding the API key, so the key never sits in a
    #: yaml that gets committed.
    api_key_env: str | None = None
    #: API endpoint, for an OpenAI-compatible server or a gateway. ``None``
    #: uses the provider's own.
    base_url: str | None = None
    #: Output token cap per call.
    max_tokens: int = 4096
    #: Anthropic extended thinking budget in tokens; ``None`` disables it.
    thinking_budget: int | None = None
    #: OpenAI ``reasoning_effort`` for reasoning models; ``None`` leaves the default.
    reasoning_effort: str | None = None
    #: The provider's ``service_tier``, passed as is: OpenAI's ``priority``
    #: answers faster at a higher price, Anthropic's are ``auto`` and
    #: ``standard_only``. ``None`` leaves the default.
    service_tier: str | None = None
    #: Seconds a single API call may take before it fails.
    timeout_s: float = 120.0
    #: Give the planner the provider's own web search (``openai_responses``
    #: and ``anthropic`` only). The provider runs the searches, so they skip
    #: the harness's allow-lists and log; a search MCP server does not.
    web_search: bool = False


class MonitorConfig(ModelEndpointConfig):
    """The model that watches a running action and finishes it or wakes the planner.

    Docs: https://solarian.dev/docs/agentic_controller
    """
    #: Seconds between assessments while an agent action runs. A tick whose
    #: previous call is still in flight is skipped, never queued.
    period_s: float = 1.0
    #: Longest side of each frame sent to the monitor, in pixels.
    image_max_side: int = 512
    #: Frames per camera in each assessment, one per tick, newest last: two
    #: or more let the monitor judge motion rather than a still.
    history: int = 2
    #: What the monitor should know about this robot and its cameras, appended
    #: to the generic instructions: which parts are always in view, what a held
    #: object looks like.
    instructions: str = ""
    #: Per camera (``module/field``), a region ``[x0, y0, x1, y1]`` as fractions
    #: of the capture. The monitor sees only that region of the camera, at
    #: capture resolution: where the detail that decides success is small and
    #: always in the same place, such as what the gripper holds. Monitor frames
    #: never carry overlays; a tracker mask that slips would mislead it.
    close_ups: dict[str, tuple[float, float, float, float]] = {}
    #: Also send the frame from the action's start, the planner's point marked
    #: on it, so the monitor knows which object is the target. Off when the
    #: close-ups alone decide, as for a gripper's fingertips.
    reference: bool = True
    #: Mark where the tracker has the target on every monitor frame: a 1 px
    #: box just outside its mask's bounds, not a mask, so the object stays visible.
    #: Nothing is marked on a frame whose camera has no tracker output.
    mark_target: bool = False
    #: Seconds a single monitor call may take before it fails. Short, because
    #: an assessment that arrives late is about a scene that has moved on.
    timeout_s: float = 10.0


class AgentBudgets(BaseModel):
    """Limits that end an agent run.

    Docs: https://solarian.dev/docs/agentic_controller
    """
    #: Planner calls per run.
    max_turns: int = 80
    #: Wall-clock minutes per run.
    max_minutes: float = 20.0
    #: Failed or timed-out runs of one tool in a row before the planner is
    #: told to change approach or ask the user.
    retries_per_step: int = 3


class AgentConfig(BaseModel):
    """The supervising agent: a slow planner and a fast monitor.

    The planner reads the task, plans and calls the controller's tools; the
    monitor watches running actions and finishes them or wakes the planner.
    Different models because they are paid for differently: the planner is
    called a few times a minute, the monitor every ``period_s``.

    Docs: https://solarian.dev/docs/agentic_controller
    """

    #: The model that reads the task, plans and calls the controller's tools.
    planner: ModelEndpointConfig
    #: The model that watches running actions. ``None``: actions run until
    #: they end on their own.
    monitor: MonitorConfig | None = None
    #: Seconds between planner wakes while actions run and nothing else
    #: happened; ``None`` never wakes it on time alone. Actions ending and
    #: the monitor are the fast path; this is a backstop.
    planner_heartbeat_s: float | None = 20.0
    #: Limits that end a run; see ``AgentBudgets``.
    budgets: AgentBudgets = AgentBudgets()
    #: Project instructions appended to the framework's system prompt: the
    #: robot, the workspace, what the tools are good and bad at.
    system_prompt: str = ""
    #: Camera images the agent sees, as ``module/field`` labels. Empty: all.
    cameras: list[str] = []
    #: Longest side of each image sent to the planner, in pixels.
    image_max_side: int = 768
    #: Draw a labelled pixel grid on planner images, to help it point.
    image_grid: bool = True
    #: Draw the controller's overlays (tracker masks, boxes) on planner images.
    #: Off, the planner sees the camera as it is: a tinted mask can hide what
    #: it has to judge, such as an object held between the fingers.
    image_overlays: bool = True
    #: Module readings the agent sees, ``{module: [field, ...]}``. Empty: all.
    state_fields: dict[str, list[str]] = {}
    #: Images kept in the planner's context; older ones become a text stub.
    max_images_in_context: int = 4
    #: A point chosen on an image older than this is refused as stale.
    max_point_age_s: float = 15.0
    #: Open a recording episode per run when the robot can record.
    record_runs: bool = True
    #: Plan and point, but never start a skill.
    dry_run: bool = False
    #: Seconds a function tool (``Controller.function_tools``) may take before
    #: the planner is told it did not answer.
    function_tool_timeout_s: float = 10.0
    #: Characters of a function tool's answer the planner sees; the rest is cut.
    function_tool_max_chars: int = 6000


class ControllerConfig(BaseModel):
    """``conf/controller.yaml``, read by ``solarian run-controller``.

    Docs: https://solarian.dev/docs/controllers
    """
    #: Rate of the control loop, in Hz: how often ``control_step()`` runs and
    #: an action goes out.
    fps: int
    #: The supervising agent (see :class:`AgentConfig`). ``None``: no agent.
    agent: AgentConfig | None = None
    #: Front end that drives this controller: ``gui`` (default, a pygame
    #: window; falls back to ``opencv`` without a display), ``console`` for a
    #: terminal-only status board, ``opencv``, ``external`` or ``null``. See
    #: :mod:`solarian.core.ui`.
    ui: str = "gui"
    #: ``host:port`` the ``external`` UI serves its WebSocket on. Loopback by
    #: default: the intended peer is a bridge beside it, not the internet.
    ui_bind: str = "127.0.0.1:8700"
    #: Shared secret an ``external`` UI client must present. Unset accepts any
    #: connection that can reach ``ui_bind``.
    ui_token: str | None = None
    #: Cap on external-UI frames that carry camera images, per viewer.
    #: Dashboard frames are not throttled; pictures are the expensive part.
    ui_image_fps: int = 15
    #: How an ``external`` UI sends camera pictures to a viewer that decodes
    #: video: ``h264``, a stream of its own per camera at the camera's full
    #: resolution, or ``jpeg``. A viewer that does not decode video gets JPEG
    #: either way, the robot's own where the frame arrived as one.
    ui_video: Literal["h264", "jpeg"] = "h264"
    #: Ceiling of each viewer's ``h264`` stream of each camera, in kbit/s.
    ui_video_bitrate_kbps: int = Field(default=1500, ge=50)
    #: Snapshots a viewer that confirms them may have unconfirmed. At the limit
    #: it is sent nothing until it catches up, so on a slow connection the
    #: frame rate drops rather than frames arriving late. Three allow about
    #: 15 fps over a 200 ms round trip.
    ui_frames_in_flight: int = Field(default=3, ge=1)
    #: Names of declared modules whose device is sampled by the UI instead of by
    #: this process, replaced at construction by a
    #: :class:`~solarian.core.remote_input_module.RemoteInputModule`. The way a
    #: cloud-hosted controller uses a leader arm plugged into the operator's
    #: laptop, without the project's code changing.
    remote_input_modules: list[str] = []
    #: Start an episode as soon as the session is up, on whichever sides
    #: ``recording`` selects. Off: nothing records until an operator presses
    #: ``r`` or the UI asks.
    record: bool = False
    #: Which sides record an episode, and how the controller stores its own;
    #: see ``ControllerRecordingConfig``.
    recording: ControllerRecordingConfig = ControllerRecordingConfig()
    #: Task string stamped on the episodes this session records.
    task: str | None = None
    #: Where the relay server is; see ``ConnectionConfig``.
    connection: ConnectionConfig

class RecordConfig(ControllerConfig):
    """The ``solarian record`` run: an operator collecting a training set.

    Only the shape of the session lives here — how many episodes, how long
    each one runs, how long to reset between them. Everything about *how* an
    episode is stored belongs to the recording sides' configs: the robot's
    :class:`RecordingConfig` and the controller's ``recording``.

    Docs: https://solarian.dev/docs/recording
    """

    #: Name of the session these episodes are filed under. A number and a
    #: hash are prepended, so a rerun gets its own directory rather than
    #: mixing with episodes an older build wrote.
    name: str = "session"
    #: Episodes to record before the session ends.
    num_episodes: int
    #: Cut the episode here. ``null`` records until the operator says stop.
    episode_time_s: float | None
    #: Teleop time between episodes, for putting the scene back.
    reset_time_s: float
    #: Reset every N episodes rather than after each one.
    reset_period: int = 1
    #: Announce episode starts, ends and resets out loud.
    play_sounds: bool = True
    #: Tasks to cycle through, one episode each. Empty records the
    #: controller's own ``task``.
    tasks: list[str] = []


class ServerConfig(BaseModel):
    """``conf/server.yaml``, read by ``solarian run-server``.

    Docs: https://solarian.dev/docs/servers
    """
    #: Ports the relay binds; see ``ConnectionConfig``.
    connection: ConnectionConfig
    #: JPEG quality (1-100) of any camera frame the relay encodes itself.
    img_compression_quality: int
    #: Run skills whose ``execution_place`` is ``server`` here. Needs the
    #: project's robot module configs, to size the observation buffers.
    host_skills: bool = True
    #: CURVE public keys allowed to connect, i.e. this deployment's robot and
    #: controller. Empty means no allowlist: encryption but no authorization, so
    #: anyone holding the relay's public key gets in. A relay on a public address
    #: must set this.
    curve_allowed_client_keys: list[str] = []


class ConfigBaseModel(BaseModel):
    """Base of the training configs, which plugin trainers extend.

    Docs: https://solarian.dev/docs/training
    """


class TrainLoggerConfig(ConfigBaseModel):
    """Where a training run logs its metrics.

    Docs: https://solarian.dev/docs/tracking
    """
    #: A solarian.tracking backend (wandb, solarian_base, none), or a list of
    #: them to log to several. $SOLARIAN_TRACKING overrides it.
    type: str | list[str]
    #: Project the run is filed under in the tracking backend.
    project: str
    #: Free-text notes attached to the run.
    notes: str | None = None

class WandBLoggerConfig(TrainLoggerConfig):
    """Tracking options that map onto a Weights & Biases run.

    Docs: https://solarian.dev/docs/tracking
    """
    #: W&B team or user the project belongs to. ``None``: your default entity.
    entity: str | None = None
    #: ID of an existing run to log into, with the training config's ``resume``.
    run_id: str | None = None
    #: W&B mode: ``online``, ``offline`` or ``disabled``. ``None``: online.
    mode: str | None = None
    #: W&B project to log to. Must not be empty.
    project: str

    @field_validator('project')
    @classmethod
    def validate_project(cls, v):
        if not v:
            raise ValueError("WandB project name cannot be empty")
        return v

class SchedulerConfig(ConfigBaseModel):
    """Learning-rate schedule of a training run.

    Docs: https://solarian.dev/docs/training
    """
    #: Schedule to apply to the learning rate. ``None`` keeps it constant.
    type: Literal['cosine'] | None = None

class PrecisionConfig(ConfigBaseModel):
    """Mixed-precision settings of a training run.

    Docs: https://solarian.dev/docs/training
    """
    #: Train in mixed precision, with a gradient scaler.
    amp_enabled: bool = False
    #: Gradient scaler's starting loss scale.
    init_scale: float = 2 ** 16
    #: Steps without overflow before the gradient scaler grows the scale.
    growth_interval: int = 2000
    #: Factor the gradient scaler grows the scale by.
    growth_factor: float = 2.0

class AdamOptimizerConfig(ConfigBaseModel):
    """Adam optimizer.

    Docs: https://solarian.dev/docs/training
    """
    #: Selects this optimizer: ``adam``.
    type: Literal['adam'] = 'adam'
    #: Learning rate.
    lr: float = 2e-5
    #: Decay rates of the first and second moment estimates.
    betas: tuple[float, float] = (0.9, 0.999)
    #: Term added to the denominator for numerical stability.
    eps: float = 1e-8
    #: L2 penalty added to the gradient.
    weight_decay: float = 0.0001

class AdamWOptimizerConfig(ConfigBaseModel):
    """AdamW optimizer: Adam with decoupled weight decay.

    Docs: https://solarian.dev/docs/training
    """
    #: Selects this optimizer: ``adamw``.
    type: Literal['adamw'] = 'adamw'
    #: Learning rate.
    lr: float = 2e-5
    #: Decay rates of the first and second moment estimates.
    betas: tuple[float, float] = (0.9, 0.999)
    #: Term added to the denominator for numerical stability.
    eps: float = 1e-8
    #: Decoupled weight decay, applied to the weights directly.
    weight_decay: float = 0.0001

class TrainConfig(ConfigBaseModel):
    """Thin, library-agnostic training config.

    The framework only knows these common fields; everything policy- or
    library-specific (model architecture, optimizer, etc.) is carried
    through untouched (``extra='allow'``) and validated by the plugin
    trainer's own :meth:`config_class`.  The ``trainer`` field selects which
    installed trainer (``solarian.trainers`` entry point) runs.

    Docs: https://solarian.dev/docs/training
    """
    model_config = ConfigDict(extra="allow")

    #: Name of the trainer to run (resolved via the ``solarian.trainers``
    #: entry-point group), e.g. ``"diffusion"`` or ``"lerobot_act"``.
    trainer: str

    #: Dataset to train on: a LeRobot repo ID, or ``local@<repo_id>`` for one
    #: on disk. Trainers may read their own dataset fields instead.
    train_dataset: str
    #: Separate validation dataset, in the same form. ``None`` validates on a
    #: split of ``train_dataset`` when ``val_percentage`` is set.
    val_dataset: str | None = None
    #: Where checkpoints and logs go. ``None``: ``models/<job_name>`` in the
    #: project.
    output_dir: str | None = None
    #: Fraction (0-1) of the training episodes held out for validation.
    #: ``None`` holds none out.
    val_percentage: float | None = None

    #: Name of the run, used for the default ``output_dir`` and the tracking run.
    job_name: str
    #: Continue the run in ``output_dir`` from its last checkpoint.
    resume: bool = False
    #: Samples per training step.
    batch_size: int = 64
    #: Training steps to run.
    steps: int = 100000
    #: Data-loader worker processes.
    num_workers: int = 4
    #: Steps between metric logs.
    log_freq: int = 100
    #: Steps between validation passes.
    val_freq: int = 1000
    #: Steps between checkpoints.
    save_freq: int = 10000

    #: Where metrics are logged; see ``TrainLoggerConfig``. ``None``: nowhere.
    logger: TrainLoggerConfig | None = None

    def to_tags(self) -> list[str]:
        """Generic run tags for logging. Plugins may override to add more."""
        return [
            f"trainer:{self.trainer}",
            f"batch_size:{self.batch_size}",
            f"train_dataset:{self.train_dataset}",
            f"val_dataset:{self.val_dataset if self.val_dataset else self.train_dataset}",
        ]
