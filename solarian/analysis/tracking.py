"""The tracking test: UMI-shaped chunks into an arm, scored against the shared marks.

Two ways to run it. :func:`drive_module` holds the module itself, on the robot
host, with no relay: what ``tune-arm`` does between gain candidates.
:class:`TrackingSkill` is the same chunks sent the way a policy's are, through
the relay, so the link and the robot's scheduling are part of what is
measured: what ``analyze-policy`` does.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from solarian.analysis.chunks import ChunkTiming, ReplayChunks, SyntheticChunks, TrackingPath, sendable
from solarian.analysis.limits import REST_JITTER, check
from solarian.analysis.motion import ArmTrace, Kinematics, POSE_FIELDS, arm_metrics, rest_metrics
from solarian.core.action import Action, ActionType
from solarian.core.clock_sync import synced_time
from solarian.core.execution import ExecutionMode
from solarian.core.skill import Skill
from solarian.utils.precise_sleep import precise_wait

#: Seconds at the start of each phase left out of its score: the arm is
#: still settling from the phase before.
_SETTLE_S = 0.3


def score_tracking(trace: ArmTrace, path: TrackingPath, t_start: float, fk: Kinematics | None = None) -> dict:
    """Per-phase metrics of one tracking run, and the checks against the shared marks."""
    out: dict = {"phases": {}}
    for name, a, b in path.phases:
        window = trace.between(t_start + a + _SETTLE_S, t_start + b)
        out["phases"][name] = rest_metrics(window) if name == "rest" else arm_metrics(window, fk)
    out["moving"] = arm_metrics(trace.between(t_start + path.rest_s, t_start + path.duration), fk)
    rest = out["phases"]["rest"]
    out["rest_jitter_deg"] = max((j["jitter_deg"] for j in rest.values()), default=float("nan"))
    out["checks"] = check(out)
    return out


def failed(scored: dict) -> list:
    return [c for c in scored["checks"] if not c.passed]


def tracking_cost(scored: dict) -> float:
    """One number to rank gain candidates by: shape, plus penalties for lag and a tip that overshoots.

    Lowering a position gain always lowers the shape, and always adds lag;
    past some point the arm follows a clean but late copy of the path, which
    a policy that closes its loop through the camera cannot use. 10 ms of
    delay on the worst joint costs as much as 0.05 of shape.

    Shape is per joint; the tip ratio is what the fingers do. A stiffer joint
    can trade a little shape for a tip that moves faster than it was told,
    which is the wiggle that misses a cup handle. Each 0.1 of ratio above 1
    costs as much as 0.05 of shape. Without kinematics there is no ratio,
    and no penalty.
    """
    moving = scored["moving"]
    worst = moving.get("worst_joint")
    if worst is None:
        return float("inf")
    delay = moving["joints"][worst]["delay_ms"]
    rest = scored["rest_jitter_deg"]
    buzz = 10.0 if rest > REST_JITTER.most else 0.0
    tip = moving.get("tip", {}).get("ratio", float("nan"))
    overshoot = 0.5 * max(tip - 1.0, 0.0) if np.isfinite(tip) else 0.0
    return float(moving["worst_shape"] + 0.005 * delay + buzz + overshoot)


def drive_module(
    module,
    source: SyntheticChunks | ReplayChunks,
    *,
    latency: float,
    tail_s: float = 1.0,
) -> tuple[ArmTrace, float]:
    """Feed *source*'s chunks straight into *module* and record every tick.

    The module must already be connected and initialised (``module_running``),
    and standing at the source's start. Returns the trace and the synced
    time the source started at, which the path's phases count from.
    """
    columns = module.trace_columns()
    rows: list[list[float]] = []
    dt = 1.0 / max(float(module.frequency), 1.0)
    t_start = synced_time()
    source.start(t_start)
    next_chunk = t_start
    t_end = t_start + source.duration + tail_s
    t0_mono = time.monotonic()
    tick = 0
    while synced_time() < t_end:
        now = synced_time()
        if now >= next_chunk:
            ts, poses = source.chunk(now, lead=latency)
            keep = sendable(ts, now, latency)
            for t, pose in zip(ts[keep], poses[keep]):
                module.scheduleL(pose, float(t - latency))
            next_chunk += source.timing.period
        module.update_observations()
        module.control_step()
        rows.append(module.trace_values())
        tick += 1
        precise_wait(t_end=t0_mono + dt * tick, time_func=time.monotonic)
    return ArmTrace.from_table(pd.DataFrame(rows, columns=columns)), t_start


class TrackingSkill(Skill):
    """Sends UMI-shaped chunks to an arm the way a policy does, for ``analyze-policy``'s tracking stage.

    Params: ``arm`` (module name); ``action_latency`` (s, the arm's);
    ``disagreement_mm`` (25); ``seed`` (0); ``center`` (the pose to draw the
    path around, default the arm's pose when the skill starts); ``replay``
    (``"<session dir>:<episode>"`` to re-send a recorded policy run's chunks
    instead).

    Each chunk is traced to the ``policy`` stream in ``UMISkill``'s columns,
    so the same report reads either.
    """

    config_name = "tracking-test"
    execution_mode = ExecutionMode.THREAD

    def setup(self) -> None:
        self._latency = float(self.params.get("action_latency", 0.05))
        replay = self.params.get("replay")
        if replay:
            from solarian.analysis.motion import PolicyTrace
            from solarian.core.recording.archive import Session

            session, _, episode = str(replay).rpartition(":")
            table = Session(session).read_trace(int(episode), "policy")
            if table is None:
                self.fail(f"{replay} has no policy trace to replay")
            self.source = ReplayChunks(PolicyTrace.from_table(table))
        else:
            center = self.params.get("center")
            if center is None:
                obs = self.observations[self.params["arm"]].last_k(1)[-1]
                center = [getattr(obs, f).value for f in POSE_FIELDS]
            self.source = SyntheticChunks(
                TrackingPath(np.asarray(center, float)),
                ChunkTiming(),
                disagreement_mm=float(self.params.get("disagreement_mm", 25.0)),
                seed=int(self.params.get("seed", 0)),
            )
        self._t_start: float | None = None
        self._next_chunk = 0.0

    def control_step(self, dt):
        now = synced_time()
        if self._t_start is None:
            self._t_start = now
            self._next_chunk = now
            self.source.start(now)
        if now > self._t_start + self.source.duration + 1.0:
            self.finish()
            return None
        if now < self._next_chunk:
            return None
        self._next_chunk += self.source.timing.period
        ts, poses = self.source.chunk(now, lead=self._latency)
        if not len(ts):
            return None
        keep = sendable(ts, now, self._latency)
        planned = np.hstack([poses, np.full((len(poses), 1), np.nan)])
        self.trace(
            "policy",
            # A plan is anchored at its observation, except a run's first.
            t=now, obs_ts=min(float(ts[0]), now),
            obs_pose=[float("nan")] * 6, obs_width=float("nan"),
            planned=planned, sent_ts=ts[keep], sent=planned[keep],
            dt_exec=self.source.timing.dt, arm_n=int(keep.sum()), gripper_n=0,
            arm_lead_ms=float((ts[keep][0] - now) * 1000) if keep.any() else float("nan"),
            gripper_lead_ms=float("nan"), buffers_ms=0.0, prep_ms=0.0, predict_ms=0.0,
            encode_ms=0.0, transport_ms=0.0, model_ms=0.0,
            tracking_start=self._t_start,
        )
        return [
            Action(
                action_type=ActionType.MODULE_ACTION,
                data={self.params["arm"]: {
                    "action_type": ActionType.SCHEDULE_L,
                    "data": {f: {"value": float(v), "timestamp": float(t - self._latency)}
                             for f, v in zip(POSE_FIELDS, pose)},
                }},
            )
            for t, pose in zip(ts[keep], poses[keep])
        ]
