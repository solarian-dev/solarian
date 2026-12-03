"""How closely and how smoothly an arm followed what it was told, from an episode's traces.

Three sources, all under an episode's ``trace/``:

- an arm's stream, one row per control tick: the pose its interpolator
  commanded, the joints IK wrote and the joints it read back;
- a gripper's stream: the width it commanded each tick;
- a policy skill's stream (``policy`` for ``UMISkill``), one row per
  inference: the whole planned chunk and the part that was sent.

Most measures split a signal into its slow part (a 0.5 s Savitzky-Golay
smoothing, which is the motion anyone meant) and its fast part (the rest,
which is ringing, buzz and splices). A joint that is only late has a small
fast error once its delay is shifted out; one that overshoots does not. That
ratio, the *shape*, is the one number that found the left EduLite's
``loc_kp`` problem.

Angles are reported in degrees, lengths in millimetres, times in
milliseconds; the traces themselves are SI (rad, m, s).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter, welch
from scipy.spatial.transform import Rotation

#: The slow part of a signal: what a 0.5 s smoothing keeps.
SMOOTH_S = 0.5
#: Signals are resampled onto this grid before shifting one against another.
GRID_S = 0.005
#: The longest joint delay searched for.
MAX_DELAY_S = 0.2
#: Below this much commanded fast motion (deg RMS) a joint is holding, and a
#: shape ratio would divide noise by noise.
MIN_FAST_CMD_DEG = 0.05

#: ``q -> pose``: forward kinematics, ``(n, joints)`` rad to ``(n, 6)``
#: ``[x y z rx ry rz]`` in the arm's base frame.
Kinematics = Callable[[np.ndarray], np.ndarray]

POSE_FIELDS = ("x", "y", "z", "rx", "ry", "rz")
#: Where an arm tick's time goes. The tick is drain (actions), step (its
#: control step) and observe (publishing observations); step holds the IK
#: solve and the joint write, observe holds the joint read.
WORK_PHASES = ("drain", "step", "observe", "read", "solve", "write")


# -- traces -------------------------------------------------------------------


def _frame(table) -> pd.DataFrame:
    return table if isinstance(table, pd.DataFrame) else table.to_pandas()


#: Arrivals closer than this are one reply seen by two ticks: each tick
#: converts the same arrival to synced time anew, which jitters by
#: microseconds, while separate replies are a tick apart.
_SAME_REPLY_S = 0.0005


def _new_reply(arrived: np.ndarray) -> np.ndarray:
    """Whether each of *arrived* is a reply no earlier row already read."""
    return np.r_[True, np.diff(arrived) > _SAME_REPLY_S]


def _at_tick_times(t: np.ndarray, arrived: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Each joint of *q*, read at *arrived*, interpolated onto *t*."""
    out = q.copy()
    for j in range(q.shape[1]):
        ok = np.isfinite(arrived[:, j]) & np.isfinite(q[:, j])
        times, values = arrived[ok, j], q[ok, j]
        new = _new_reply(times)
        if new.sum() >= 2:
            out[:, j] = np.interp(t, times[new], values[new])
    return out


@dataclass
class ArmTrace:
    """One arm's per-tick trace."""

    t: np.ndarray
    #: ``(n, 6)`` the interpolator's pose; NaN on ticks a joint move drove the arm.
    target: np.ndarray
    q_cmd: np.ndarray
    #: The measured joints at each tick's time. Where :attr:`q_meas_t` is
    #: known, interpolated between the replies around it rather than the
    #: last reply as the tick saw it.
    q_meas: np.ndarray
    joints: list[str]
    bound: np.ndarray
    replans: np.ndarray
    reseeds: np.ndarray
    #: Each tick's time (ms) per phase of :data:`WORK_PHASES` it recorded;
    #: none in traces from before they were recorded.
    work_ms: dict[str, np.ndarray] = field(default_factory=dict)
    #: ``(n, J)`` synced time the reply each tick read arrived; None where
    #: the bus does not report it.
    q_meas_t: np.ndarray | None = None

    @classmethod
    def from_table(cls, table) -> "ArmTrace":
        df = _frame(table).sort_values("t")
        joints = [c[len("q_cmd."):] for c in df.columns if c.startswith("q_cmd.")]
        t = df["t"].to_numpy(float)
        q_meas = df[[f"q_meas.{j}" for j in joints]].to_numpy(float)
        q_meas_t = None
        if all(f"q_meas_t.{j}" in df for j in joints):
            arrived = df[[f"q_meas_t.{j}" for j in joints]].to_numpy(float)
            if np.isfinite(arrived).any():
                q_meas_t = arrived
                q_meas = _at_tick_times(t, arrived, q_meas)
        return cls(
            t=t,
            target=df[[f"cmd.{f}" for f in POSE_FIELDS]].to_numpy(float),
            q_cmd=df[[f"q_cmd.{j}" for j in joints]].to_numpy(float),
            q_meas=q_meas,
            joints=joints,
            bound=df["joint_speed_bound"].to_numpy(float) > 0.5,
            replans=df["replans"].to_numpy(float),
            reseeds=df["reseeds"].to_numpy(float),
            work_ms={p: df[f"{p}_ms"].to_numpy(float) for p in WORK_PHASES if f"{p}_ms" in df},
            q_meas_t=q_meas_t,
        )

    def between(self, t0: float, t1: float) -> "ArmTrace":
        m = (self.t >= t0) & (self.t < t1)
        return ArmTrace(
            t=self.t[m], target=self.target[m], q_cmd=self.q_cmd[m], q_meas=self.q_meas[m],
            joints=self.joints, bound=self.bound[m], replans=self.replans[m], reseeds=self.reseeds[m],
            work_ms={p: v[m] for p, v in self.work_ms.items()},
            q_meas_t=self.q_meas_t[m] if self.q_meas_t is not None else None,
        )

    def __len__(self) -> int:
        return len(self.t)


@dataclass
class Chunk:
    """One inference's plan: every waypoint it predicted, and which of them went out."""

    t: float
    obs_ts: float
    planned_ts: np.ndarray
    #: ``(n, 7 * arms)``: ``[x y z rx ry rz width]`` per arm.
    planned: np.ndarray
    sent_ts: np.ndarray
    sent: np.ndarray


@dataclass
class PolicyTrace:
    """A policy skill's per-inference trace."""

    chunks: list[Chunk]
    #: The scalar columns (timings, counts), one row per inference.
    table: pd.DataFrame = field(repr=False)

    @classmethod
    def from_table(cls, table) -> "PolicyTrace":
        df = _frame(table).sort_values("t").reset_index(drop=True)
        chunks = []
        for row in df.itertuples(index=False):
            planned = np.asarray([np.asarray(p, float) for p in row.planned]) if len(row.planned) else np.empty((0, 7))
            sent = np.asarray([np.asarray(p, float) for p in row.sent]) if len(row.sent) else np.empty((0, 7))
            sent_ts = np.asarray(row.sent_ts, float)
            # The sent waypoints are the planned chunk's tail, dt_exec apart.
            end = sent_ts[-1] if len(sent_ts) else row.t
            planned_ts = end - (len(planned) - 1 - np.arange(len(planned))) * row.dt_exec
            chunks.append(Chunk(t=row.t, obs_ts=row.obs_ts, planned_ts=planned_ts,
                                planned=planned, sent_ts=sent_ts, sent=sent))
        scalars = [c for c in df.columns if c not in ("planned", "sent", "sent_ts", "obs_pose")]
        return cls(chunks=chunks, table=df[scalars])

    def between(self, t0: float, t1: float) -> "PolicyTrace":
        keep = [i for i, c in enumerate(self.chunks) if t0 <= c.t < t1]
        return PolicyTrace(chunks=[self.chunks[i] for i in keep], table=self.table.iloc[keep])


# -- signal primitives -----------------------------------------------------


def smooth(x: np.ndarray, t: np.ndarray, window_s: float = SMOOTH_S) -> np.ndarray:
    """The slow part of *x*: a quadratic Savitzky-Golay fit over *window_s*."""
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 1.0
    n = max(5, int(window_s / dt) | 1)
    if len(x) <= n:
        return np.asarray(x, float)
    return savgol_filter(x, n, 2, axis=0)


def fast_rms(x: np.ndarray, t: np.ndarray) -> np.ndarray:
    """RMS of what a 0.5 s smoothing removes, per column."""
    return np.sqrt(((x - smooth(x, t)) ** 2).mean(axis=0))


def dominant_hz(x: np.ndarray, t: np.ndarray) -> float:
    """The strongest frequency above 0.5 Hz in *x*; NaN for under 64 samples."""
    if len(x) < 64:
        return float("nan")
    fs = 1.0 / float(np.median(np.diff(t)))
    f, p = welch(x - x.mean(), fs=fs, nperseg=min(256, len(x)))
    keep = f > 0.5
    return float(f[keep][np.argmax(p[keep])]) if keep.any() else float("nan")


def resample(t: np.ndarray, x: np.ndarray, dt: float = GRID_S) -> tuple[np.ndarray, np.ndarray]:
    """*x* on a uniform grid, so a shift by k samples is a shift by k * dt."""
    grid = np.arange(t[0], t[-1], dt)
    x = np.asarray(x, float)
    if x.ndim == 1:
        return grid, np.interp(grid, t, x)
    return grid, np.stack([np.interp(grid, t, x[:, j]) for j in range(x.shape[1])], axis=1)


def jerk(x: np.ndarray, t: np.ndarray, window_s: float = 0.1) -> np.ndarray:
    """Third derivative of *x* on a uniform grid, from a cubic fit over *window_s*.

    The fit is what keeps sensor noise from dominating: a raw third difference
    at 100 Hz amplifies a 0.01 mm quantisation step a million times.
    """
    grid, xg = resample(t, x)
    n = max(7, int(window_s / GRID_S) | 1)
    if len(grid) <= n:
        return np.zeros_like(xg)
    return savgol_filter(xg, n, 3, deriv=3, delta=GRID_S, axis=0)


def lag_and_shape(t: np.ndarray, cmd: np.ndarray, meas: np.ndarray) -> tuple[float, float, float, float]:
    """``(delay_s, shape, ringing_p99, ringing_hz)`` of one signal following another.

    delay: the shift of *cmd* that best explains *meas*'s fast motion.
    shape: the fast error left after that shift over the fast commanded
    motion; 0 follows exactly, ringing and overshoot raise it, NaN while the
    command holds still. ringing_p99 and ringing_hz: that fast error's 99th
    percentile, in the signal's own unit, and its strongest frequency. Taken
    from the error rather than the measurement, so a fast commanded motion is
    not mistaken for the arm's own ringing.
    """
    grid, c = resample(t, cmd)
    _, m = resample(t, meas)
    if len(grid) < 3:
        return float("nan"), float("nan"), float("nan"), float("nan")
    errs = []
    for s in range(min(int(MAX_DELAY_S / GRID_S) + 1, len(grid) - 2)):
        e = m[s:] - c[: len(grid) - s]
        errs.append(e - smooth(e, grid[s:]))
    rms = [float(np.sqrt(np.mean(e ** 2))) for e in errs]
    best = int(np.argmin(rms))
    fast_cmd = float(np.sqrt(np.mean((c - smooth(c, grid)) ** 2)))
    shape = rms[best] / fast_cmd if fast_cmd > np.radians(MIN_FAST_CMD_DEG) else float("nan")
    return (
        best * GRID_S,
        shape,
        float(np.percentile(np.abs(errs[best]), 99)),
        dominant_hz(errs[best], grid[best:]),
    )


def _pct(x: np.ndarray, q: float) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.percentile(x, q)) if len(x) else float("nan")


def _rot_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle between two runs of rotation vectors, in degrees."""
    return np.degrees((Rotation.from_rotvec(a).inv() * Rotation.from_rotvec(b)).magnitude())


# -- arm --------------------------------------------------------------------


def arm_metrics(trace: ArmTrace, fk: Kinematics | None = None) -> dict:
    """Following, smoothness and timing of one arm over *trace*.

    Joint measures need nothing but the trace. Tool-tip measures (lag,
    ringing at the tip, jerk of the measured tip) need *fk*.
    """
    ok = np.all(np.isfinite(trace.q_cmd), axis=1) & np.all(np.isfinite(trace.q_meas), axis=1)
    t, q_cmd, q_meas = trace.t[ok], trace.q_cmd[ok], trace.q_meas[ok]
    dt = np.diff(trace.t)
    out: dict = {
        "duration_s": float(trace.t[-1] - trace.t[0]) if len(trace) > 1 else 0.0,
        "rate_hz": float(1.0 / np.median(dt)) if len(dt) else float("nan"),
        "tick_ms_p50": float(np.median(dt) * 1000) if len(dt) else float("nan"),
        "tick_ms_p99": _pct(dt * 1000, 99),
        "late_pct": float(np.mean(dt > 1.5 * np.median(dt)) * 100) if len(dt) else float("nan"),
        "joint_speed_bound_pct": float(trace.bound.mean() * 100) if len(trace) else float("nan"),
        "replans": int(np.ptp(trace.replans)) if len(trace) else 0,
        "reseeds": int(np.ptp(trace.reseeds)) if len(trace) else 0,
        "work_ms": {p: {"p50": _pct(v, 50), "p90": _pct(v, 90)} for p, v in trace.work_ms.items()},
        "joints": {},
    }
    if len(t) < 20:
        return out

    jerk_cmd = jerk(q_cmd, t)
    jerk_meas = jerk(q_meas, t)
    for j, name in enumerate(trace.joints):
        delay, shape, ringing, ringing_hz = lag_and_shape(t, q_cmd[:, j], q_meas[:, j])
        speed_cmd = np.abs(np.diff(q_cmd[:, j])) / np.diff(t)
        speed_meas = np.abs(np.diff(q_meas[:, j])) / np.diff(t)
        out["joints"][name] = {
            "delay_ms": delay * 1000,
            "shape": shape,
            "ringing_p99_deg": float(np.degrees(ringing)),
            "ringing_hz": ringing_hz,
            "jitter_cmd_deg": float(np.degrees(fast_rms(q_cmd[:, j], t))),
            "jitter_meas_deg": float(np.degrees(fast_rms(q_meas[:, j], t))),
            "error_p99_deg": _pct(np.degrees(np.abs(q_meas[:, j] - q_cmd[:, j])), 99),
            "speed_p99_ratio": _pct(speed_meas, 99) / max(_pct(speed_cmd, 99), 1e-9),
            "jerk_cmd_rms": float(np.sqrt(np.mean(jerk_cmd[:, j] ** 2))),
            "jerk_meas_rms": float(np.sqrt(np.mean(jerk_meas[:, j] ** 2))),
        }
        if trace.q_meas_t is not None:
            arrived = trace.q_meas_t[ok, j]
            age_ms = (t - arrived) * 1000
            out["joints"][name].update({
                "age_ms_p50": _pct(age_ms, 50),
                "age_ms_p90": _pct(age_ms, 90),
                "stale_pct": float(np.mean(~_new_reply(arrived)[1:]) * 100),
            })
    shapes = {n: m["shape"] for n, m in out["joints"].items() if np.isfinite(m["shape"])}
    if shapes:
        out["worst_joint"] = max(shapes, key=shapes.get)
        out["worst_shape"] = shapes[out["worst_joint"]]

    out["splice"] = splice_metrics(trace)
    target_ok = np.all(np.isfinite(trace.target), axis=1)
    if target_ok.sum() >= 20:
        tt, target = trace.t[target_ok], trace.target[target_ok]
        j_target = np.linalg.norm(jerk(target[:, :3], tt), axis=1)
        out["target_jerk_rms"] = float(np.sqrt(np.mean(j_target ** 2)))
        out["target_jerk_p95"] = _pct(j_target, 95)
        out["target_jitter_mm"] = float(np.linalg.norm(fast_rms(target[:, :3], tt)) * 1000)
    if fk is not None:
        out["tip"] = tip_metrics(trace, fk)
    return out


def splice_metrics(trace: ArmTrace) -> dict:
    """How far the commanded pose jumped on the ticks a new chunk replaced the plan.

    A clean splice moves the commanded pose no further than any other tick
    does; a jump well above the median step is the arm being yanked onto the
    new chunk.
    """
    ok = np.all(np.isfinite(trace.target[:, :3]), axis=1)
    if ok.sum() < 3:
        return {}
    step = np.full(len(trace), np.nan)
    step[1:] = np.linalg.norm(np.diff(trace.target[:, :3], axis=0), axis=1) * 1000
    step[1:][~(ok[1:] & ok[:-1])] = np.nan
    at_replan = np.zeros(len(trace), bool)
    at_replan[1:] = np.diff(trace.replans) > 0
    at_reseed = np.zeros(len(trace), bool)
    at_reseed[1:] = np.diff(trace.reseeds) > 0
    return {
        "step_mm_p50": _pct(step, 50),
        "replan_step_mm_p50": _pct(step[at_replan], 50),
        "replan_step_mm_max": float(np.nanmax(step[at_replan])) if np.isfinite(step[at_replan]).any() else float("nan"),
        "reseed_step_mm_max": float(np.nanmax(step[at_reseed])) if np.isfinite(step[at_reseed]).any() else float("nan"),
    }


def tip_metrics(trace: ArmTrace, fk: Kinematics) -> dict:
    """Tool-tip following: lag behind the target, ringing, jitter and jerk."""
    ok = np.all(np.isfinite(trace.q_cmd), axis=1) & np.all(np.isfinite(trace.q_meas), axis=1)
    t = trace.t[ok]
    if len(t) < 20:
        return {}
    meas = fk(trace.q_meas[ok])
    cmd = fk(trace.q_cmd[ok])
    target = trace.target[ok]
    out: dict = {}
    has_target = np.all(np.isfinite(target), axis=1)
    if has_target.any():
        err = np.linalg.norm(target[has_target, :3] - meas[has_target, :3], axis=1) * 1000
        out["lag_mm_mean"] = float(err.mean())
        out["lag_mm_p95"] = _pct(err, 95)
        out["rot_err_deg_mean"] = float(_rot_deg(target[has_target, 3:], meas[has_target, 3:]).mean())
    fast_cmd = np.linalg.norm(fast_rms(cmd[:, :3], t))
    fast_meas = np.linalg.norm(fast_rms(meas[:, :3], t))
    out["ratio"] = float(fast_meas / fast_cmd) if fast_cmd > 1e-5 else float("nan")
    out["jitter_cmd_mm"] = float(fast_cmd * 1000)
    out["jitter_meas_mm"] = float(fast_meas * 1000)
    for name, pose in (("cmd", cmd), ("meas", meas)):
        j = np.linalg.norm(jerk(pose[:, :3], t), axis=1)
        out[f"jerk_{name}_rms"] = float(np.sqrt(np.mean(j ** 2)))
        out[f"jerk_{name}_p95"] = _pct(j, 95)
    return out


def rest_metrics(trace: ArmTrace) -> dict:
    """Measured jitter while the command holds still: the buzz guard.

    A motor whose loop is too stiff hums at rest at tens of hertz, well
    before it rings on a move.
    """
    ok = np.all(np.isfinite(trace.q_meas), axis=1)
    t, q = trace.t[ok], trace.q_meas[ok]
    if len(t) < 64:
        return {}
    out = {}
    for j, name in enumerate(trace.joints):
        residual = q[:, j] - smooth(q[:, j], t)
        out[name] = {
            "jitter_deg": float(np.degrees(np.sqrt(np.mean(residual ** 2)))),
            "hz": dominant_hz(residual, t),
        }
    return out


# -- gripper ----------------------------------------------------------------


def scalar_tracking(t_cmd: np.ndarray, cmd: np.ndarray, t_meas: np.ndarray, meas: np.ndarray) -> dict:
    """How a measured scalar (a gripper's width) followed its command, in the signal's unit."""
    ok_c, ok_m = np.isfinite(cmd), np.isfinite(meas)
    t_cmd, cmd, t_meas, meas = t_cmd[ok_c], cmd[ok_c], t_meas[ok_m], meas[ok_m]
    if len(t_cmd) < 20 or len(t_meas) < 20:
        return {}
    t0, t1 = max(t_cmd[0], t_meas[0]), min(t_cmd[-1], t_meas[-1])
    if t1 - t0 < 1.0:
        return {}
    grid = np.arange(t0, t1, GRID_S)
    c = np.interp(grid, t_cmd, cmd)
    m = np.interp(grid, t_meas, meas)
    delay, _, _, _ = lag_and_shape(grid, c, m)
    shift = int(round(delay / GRID_S))
    err = np.abs(m[shift:] - c[: len(grid) - shift])
    return {
        "delay_ms": delay * 1000,
        "error_p95": _pct(err, 95),
        "error_mean": float(err.mean()),
        # Measured beyond the commanded range, not lag: a gripper squeezing
        # an object stops short of its command and that is not an overshoot.
        "overshoot": float(max(m.max() - c.max(), c.min() - m.min(), 0.0)),
    }


# -- policy -----------------------------------------------------------------


def policy_metrics(trace: PolicyTrace, arm: int = 0) -> dict:
    """Timing of the inference loop and how consecutive chunks agree, for arm *arm*."""
    df = trace.table
    out: dict = {"inferences": len(trace.chunks)}
    if not len(df):
        return out
    period = np.diff(df["t"].to_numpy(float))
    obs_age = (df["t"] - df["obs_ts"]).to_numpy(float) * 1000
    pipeline = (df["buffers_ms"] + df["prep_ms"] + df["predict_ms"]).to_numpy(float)
    n_planned = np.array([len(c.planned) for c in trace.chunks], float)
    out.update({
        "period_s_p50": _pct(period, 50),
        "period_s_max": float(period.max()) if len(period) else float("nan"),
        "obs_age_ms_p50": _pct(obs_age, 50),
        "obs_age_ms_p95": _pct(obs_age, 95),
        "pipeline_ms_p50": _pct(pipeline, 50),
        "predict_ms_p50": _pct(df["predict_ms"], 50),
        "model_ms_p50": _pct(df["model_ms"], 50),
        "transport_ms_p50": _pct(df["transport_ms"], 50),
        "encode_ms_p50": _pct(df["encode_ms"], 50),
        "sent_frac": float(np.mean(df["arm_n"].to_numpy(float) / np.maximum(n_planned, 1))),
        "arm_lead_ms_p50": _pct(df["arm_lead_ms"], 50),
    })
    out.update(chunk_agreement(trace.chunks, arm))
    return out


def chunk_agreement(chunks: list[Chunk], arm: int = 0) -> dict:
    """Where consecutive chunks overlap in time, how far apart their poses are.

    A policy that predicts the same motion twice agrees with itself; one that
    changes its mind every second hands the arm a new path each time, and no
    tuning downstream can make that smooth. ``seam`` is the disagreement at
    the first overlapping waypoint, the one the arm is switched onto.
    """
    pos, rot, seam, zigzag = [], [], [], []
    sl = slice(arm * 7, arm * 7 + 3)
    rl = slice(arm * 7 + 3, arm * 7 + 6)
    for c in chunks:
        p = c.planned[:, sl]
        if len(p) >= 3:
            net = np.linalg.norm(p[-1] - p[0])
            zigzag.append(np.linalg.norm(np.diff(p, axis=0), axis=1).sum() / max(net, 1e-4))
    for prev, cur in zip(chunks, chunks[1:]):
        if len(prev.planned) < 2 or not len(cur.planned):
            continue
        inside = (cur.planned_ts >= prev.planned_ts[0]) & (cur.planned_ts <= prev.planned_ts[-1])
        if not inside.any():
            continue
        ts = cur.planned_ts[inside]
        prev_p = np.stack([np.interp(ts, prev.planned_ts, prev.planned[:, k]) for k in range(sl.start, sl.stop)], 1)
        d = np.linalg.norm(cur.planned[inside, sl] - prev_p, axis=1) * 1000
        pos.append(d.mean())
        seam.append(d[0])
        nearest = np.clip(np.searchsorted(prev.planned_ts, ts), 0, len(prev.planned_ts) - 1)
        rot.append(_rot_deg(prev.planned[nearest, rl], cur.planned[inside, rl]).mean())
    return {
        "disagreement_mm_p50": _pct(pos, 50),
        "disagreement_mm_p90": _pct(pos, 90),
        "disagreement_deg_p50": _pct(rot, 50),
        "seam_mm_p50": _pct(seam, 50),
        "seam_mm_max": float(np.max(seam)) if seam else float("nan"),
        "zigzag_p50": _pct(zigzag, 50),
    }
