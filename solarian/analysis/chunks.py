"""Chunks shaped like a UMI policy's, for testing an arm without the policy.

A diffusion policy hands the arm a new plan every second: sixteen waypoints
0.1 s apart, anchored at an observation already about 600 ms old, so the
first several are in the past by the time the plan lands and are dropped.
Consecutive plans disagree by a few centimetres where they overlap. An arm
that follows these cleanly follows the real policy cleanly; one that rings on
each splice or overshoots each stop will wiggle on the real task too.

:class:`SyntheticChunks` draws the plans from a known path. :class:`ReplayChunks`
re-sends a recorded policy run's plans, so a fix can be judged on the exact
chunks that made an arm wiggle.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from solarian.analysis.motion import PolicyTrace

#: Waypoints are this far past ``now`` before they are worth sending.
_SEND_MARGIN_S = 0.01


@dataclass(frozen=True)
class ChunkTiming:
    """How a policy's chunks are timed. The defaults are cup arrange on the EduLites."""

    #: Seconds between plans.
    period: float = 1.0
    #: Seconds between a plan's waypoints.
    dt: float = 0.1
    #: Waypoints per plan.
    horizon: int = 16
    #: How old the observation a plan is anchored at is when the plan lands.
    obs_age: float = 0.6


def _min_jerk(s: np.ndarray) -> np.ndarray:
    s = np.clip(s, 0.0, 1.0)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


class TrackingPath:
    """The motion the synthetic chunks follow, around a centre pose.

    Three phases, each probing something different:

    - ``rest`` holds still: anything the arm does here is its own (a buzz).
    - ``figure8`` sweeps a lifted figure-eight with a wrist twist: continuous
      motion, where ringing and lag show.
    - ``stops`` dashes between four corners and holds at each: where an arm
      that overshoots or hunts gives itself away, and what a pick looks like.

    All offsets are in metres and radians from *center*, the arm's
    ``[x y z rx ry rz]`` at the start.
    """

    def __init__(
        self,
        center: np.ndarray,
        *,
        rest_s: float = 2.0,
        figure8_period_s: float = 6.0,
        figure8_cycles: int = 2,
        size_m: tuple[float, float, float] = (0.06, 0.04, 0.03),
        twist_deg: float = 10.0,
        stop_move_s: float = 0.8,
        stop_hold_s: float = 1.5,
    ):
        self.center = np.asarray(center, float)
        self.size = np.asarray(size_m, float)
        self.twist = np.radians(twist_deg)
        self.period = figure8_period_s
        self.rest_s = rest_s
        self.figure8_s = figure8_period_s * figure8_cycles
        self.stop_move_s = stop_move_s
        self.stop_hold_s = stop_hold_s
        ax, ay, az = self.size
        self.corners = np.array([[ax, ay, az], [ax, -ay, 0.0], [-ax, -ay, az], [-ax, ay, 0.0], [0, 0, 0]])
        self.stops_s = len(self.corners) * (stop_move_s + stop_hold_s)

    @property
    def duration(self) -> float:
        return self.rest_s + self.figure8_s + self.stops_s

    @property
    def phases(self) -> list[tuple[str, float, float]]:
        """``(name, start_s, end_s)`` from the path's start."""
        a = self.rest_s
        b = a + self.figure8_s
        return [("rest", 0.0, a), ("figure8", a, b), ("stops", b, b + self.stops_s)]

    def offsets(self, s: np.ndarray) -> np.ndarray:
        """``(n, 4)``: xyz offset (m) and twist about the tool's z (rad) at *s* seconds in."""
        s = np.asarray(s, float)
        out = np.zeros((len(s), 4))
        ax, ay, az = self.size

        f8 = (s >= self.rest_s) & (s < self.rest_s + self.figure8_s)
        if f8.any():
            u = s[f8] - self.rest_s
            # Ramp the amplitude in over the first quarter period, so the
            # figure starts from rest without a velocity step.
            ramp = _min_jerk(u / (self.period / 4))
            fade = _min_jerk((self.figure8_s - u) / (self.period / 4))
            w = 2 * np.pi * u / self.period
            g = ramp * fade
            out[f8, 0] = g * ax * np.sin(w)
            out[f8, 1] = g * ay * np.sin(2 * w)
            out[f8, 2] = g * az * (1 - np.cos(w)) / 2
            out[f8, 3] = g * self.twist * np.sin(w)

        st = s >= self.rest_s + self.figure8_s
        if st.any():
            u = s[st] - self.rest_s - self.figure8_s
            leg = self.stop_move_s + self.stop_hold_s
            k = np.minimum((u // leg).astype(int), len(self.corners) - 1)
            frm = np.where(k[:, None] == 0, 0.0, self.corners[np.maximum(k - 1, 0)])
            to = self.corners[k]
            a = _min_jerk((u - k * leg) / self.stop_move_s)[:, None]
            out[st, :3] = frm + a * (to - frm)
        return out

    def poses(self, s: np.ndarray) -> np.ndarray:
        """``(n, 6)`` poses at *s* seconds in."""
        off = self.offsets(s)
        poses = np.tile(self.center, (len(off), 1))
        poses[:, :3] += off[:, :3]
        base = Rotation.from_rotvec(self.center[3:])
        poses[:, 3:] = (base * Rotation.from_rotvec(np.outer(off[:, 3], [0, 0, 1]))).as_rotvec()
        return poses


class SyntheticChunks:
    """UMI-timed plans along a :class:`TrackingPath`, each off the path by its own random offset.

    *disagreement_mm* is how far two consecutive plans differ on average,
    which is what the cup arrange policy measured at (25 mm). ``0`` hands the
    arm one consistent path, which separates a splice problem from a
    tracking one. Seeded, so two runs see the same chunks.
    """

    def __init__(
        self,
        path: TrackingPath,
        timing: ChunkTiming = ChunkTiming(),
        disagreement_mm: float = 25.0,
        seed: int = 0,
    ):
        self.path = path
        self.timing = timing
        # Two independent offsets of length m in random directions are
        # 4/3 m apart on average.
        self._offset_m = disagreement_mm / 1000.0 * 0.75
        self._rng = np.random.default_rng(seed)
        self.t0: float | None = None
        self._first = True

    @property
    def duration(self) -> float:
        return self.path.duration

    def start(self, now: float) -> None:
        self.t0 = now
        self._first = True

    def chunk(self, now: float, lead: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """The plan that lands at *now*: ``(timestamps, poses)``, both whole, past steps included.

        *lead* is the arm's action latency. The first plan of a run starts
        after it, as UMISkill's does: the arm stood still through the first
        inference, so none of that plan is behind it.
        """
        timing = self.timing
        anchor = now - timing.obs_age
        if self._first:
            anchor = max(anchor, now + lead + timing.dt)
            self._first = False
        ts = anchor + np.arange(timing.horizon) * timing.dt
        poses = self.path.poses(ts - self.t0)
        direction = self._rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        # Not while resting: the rest phase is the buzz guard, and a step in
        # the command there would be scored as the arm's own motion.
        moving = (ts - self.t0 >= self.path.rest_s)[:, None]
        poses[:, :3] += moving * self._offset_m * direction
        return ts, poses


class ReplayChunks:
    """A recorded policy run's plans, re-sent on the same schedule relative to *now*."""

    def __init__(self, policy: PolicyTrace, arm: int = 0):
        self.chunks = [c for c in policy.chunks if len(c.planned)]
        self.arm = arm
        self.timing = ChunkTiming(
            period=float(np.median(np.diff([c.t for c in self.chunks]))) if len(self.chunks) > 1 else 1.0,
        )
        self.t0: float | None = None
        self._next = 0

    @property
    def duration(self) -> float:
        if not self.chunks:
            return 0.0
        return float(self.chunks[-1].planned_ts[-1] - self.chunks[0].t)

    @property
    def start_pose(self) -> np.ndarray:
        """Where the recorded run's first plan begins; move the arm here before replaying."""
        c = self.chunks[0]
        return c.planned[0, self.arm * 7 : self.arm * 7 + 6]

    def start(self, now: float) -> None:
        self.t0 = now
        self._next = 0

    def chunk(self, now: float, lead: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """The latest recorded plan due by *now*, re-timed to this run; empty when none is due."""
        first = self.chunks[0].t
        due = None
        while self._next < len(self.chunks) and self.chunks[self._next].t - first <= now - self.t0:
            due = self.chunks[self._next]
            self._next += 1
        if due is None:
            return np.empty(0), np.empty((0, 6))
        shift = self.t0 - first
        return due.planned_ts + shift, due.planned[:, self.arm * 7 : self.arm * 7 + 6]


def sendable(ts: np.ndarray, now: float, latency: float) -> np.ndarray:
    """Which waypoints the arm can still reach: due after *now* once *latency* is taken off."""
    return ts - latency > now + _SEND_MARGIN_S
