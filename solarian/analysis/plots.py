"""Plotly figures over an episode's traces, and the HTML page they are read in.

Each figure is one group of charts on one time axis (seconds since the window
start) with the explanation a reader needs above it: a :class:`Section`.
Charts are SVG rather than WebGL: a browser keeps about sixteen WebGL contexts
per page and silently blanks the oldest, which a report of several trials
exceeds.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.signal import savgol_filter

from solarian.analysis.limits import POLICY_LIMITS, SHAPE
from solarian.analysis.motion import GRID_S, POSE_FIELDS, ArmTrace, Kinematics, PolicyTrace, jerk, resample

_CHUNK_COLORS = ("#d62728", "#9467bd")
_JOINT_COLORS = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf")
_TARGET, _COMMANDED, _MEASURED = "#1f77b4", "#2ca02c", "#ff7f0e"
_CHUNK_LINE = dict(color="#888888", width=1, dash="dot")
_TIME = "time (s)"
_ROW_PX = 190
#: Room under one chart and above the next for its tick labels, axis title and legend.
_GAP_PX = 105
_TOP_PX = 70


@dataclass
class Section:
    """A group of charts and what the reader needs to read them."""

    title: str
    #: HTML: what the charts show, how to read them, what is good and bad.
    about: str
    figure: go.Figure


def _limit(metric: str) -> float:
    return next(lim.most for lim in POLICY_LIMITS if lim.metric == metric)


class _Charts:
    """Rows of charts on one time axis, each row's legend directly above it."""

    def __init__(self, y_titles: list[str]):
        self.rows = len(y_titles)
        self.plot_px = self.rows * _ROW_PX + (self.rows - 1) * _GAP_PX
        self.fig = make_subplots(rows=self.rows, cols=1, shared_xaxes=True,
                                 vertical_spacing=_GAP_PX / self.plot_px if self.rows > 1 else 0)
        for row, title in enumerate(y_titles, 1):
            self.fig.update_yaxes(title_text=title, row=row, col=1)
        self.fig.update_xaxes(showticklabels=True, title_text=_TIME, title_standoff=2)
        self.tips: dict[str, str] = {}
        self.fig.update_layout(
            template="plotly_white", height=self.plot_px + _TOP_PX + 50,
            margin=dict(l=70, r=20, t=_TOP_PX, b=50),
            legend=self._legend_at(1.0),
        )
        self._legends = 1

    @staticmethod
    def _legend_at(y: float) -> dict:
        return dict(orientation="h", x=0, xanchor="left", y=y, yanchor="bottom", yref="paper",
                    font=dict(size=12), tracegroupgap=4)

    def row_legend(self, row: int, title: str) -> str:
        """A legend of its own just above *row*, under a title saying what the chart is."""
        self._legends += 1
        name = f"legend{self._legends}"
        top = self.fig.layout[f"yaxis{'' if row == 1 else row}"].domain[1]
        self.fig.layout[name] = self._legend_at(top + 4 / self.plot_px)
        # An annotation rather than the legend's own title, which would push the
        # entries right and off the edge of the chart.
        self.fig.add_annotation(text=f"<b>{html.escape(title)}</b>", x=0, xref="paper", xanchor="left",
                                y=top + 30 / self.plot_px, yref="paper", yanchor="bottom", showarrow=False)
        return name

    def add(self, trace, row: int, tip: str = "", legend: str = "legend") -> None:
        trace.legend = legend
        if tip and trace.showlegend is not False:
            self.tips[f"{legend}|{trace.name}"] = tip
        self.fig.add_trace(trace, row=row, col=1)

    def chunk_lines(self, policy: PolicyTrace | None, t0: float) -> None:
        """A dotted vertical line where each chunk arrived, on every row."""
        if policy is None or not policy.chunks:
            return
        lines = []
        for k, chunk in enumerate(policy.chunks):
            for row in range(1, self.rows + 1):
                axis = "" if row == 1 else str(row)
                lines.append(dict(
                    type="line", xref=f"x{axis}", yref=f"y{axis} domain",
                    x0=chunk.t - t0, x1=chunk.t - t0, y0=0, y1=1, line=_CHUNK_LINE,
                    name="new chunk", legendgroup="chunk", showlegend=k == 0 and row == 1,
                ))
        self.tips["legend|new chunk"] = ("A new chunk arrived from the policy and replaced the plan from here on. "
                                  "Jumps and jerk spikes on these lines are splices.")
        # One assignment: adding shapes one at a time re-validates every one already there.
        self.fig.update_layout(shapes=[*self.fig.layout.shapes, *lines])

    def done(self) -> go.Figure:
        self.fig.update_layout(meta={"legend_tips": self.tips})
        return self.fig


def _line(x, y, name: str, color: str | None = None, *, group: str | None = None,
          show: bool = True, dash: str | None = None, unit: str = "") -> go.Scatter:
    return go.Scatter(x=x, y=y, name=name, mode="lines", legendgroup=group or name, showlegend=show,
                      line=dict(width=1.2, color=color, dash=dash),
                      hovertemplate=f"%{{y:.3~g}} {unit}<extra>{html.escape(name)}</extra>")


def _rate(x: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(grid, dx/dt)`` of the columns of *x*, from a quadratic fit over 50 ms.

    The fit smooths away encoder quantisation and tick jitter, which a
    tick-to-tick difference turns into spikes: IK sizes each step for the
    average tick period, so a tick that comes early looks too fast.
    """
    grid, xg = resample(t, x)
    n = max(5, int(0.05 / GRID_S) | 1)
    if len(grid) <= n:
        return grid, np.zeros_like(xg)
    return grid, savgol_filter(xg, n, 2, deriv=1, delta=GRID_S, axis=0)


def _speed_and_jerk(xyz: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(t, speed mm/s, jerk m/s³)`` of a path in metres, every other grid point."""
    grid, velocity = _rate(xyz, t)
    speed = np.linalg.norm(velocity, axis=1) * 1000
    return grid[::2], speed[::2], np.linalg.norm(jerk(xyz, t), axis=1)[::2]


def _waypoints(charts: _Charts, policy: PolicyTrace, t0: float, arm: int) -> None:
    """Each chunk's sent and dropped waypoints on the x, y and z rows."""
    for row, axis in enumerate(range(3), 1):
        for parity, color in enumerate(_CHUNK_COLORS):
            chunks = [(k, c) for k, c in enumerate(policy.chunks) if k % 2 == parity]
            sent_t, sent_y, sent_k, drop_t, drop_y, drop_k = [], [], [], [], [], []
            for k, c in chunks:
                n_drop = len(c.planned) - len(c.sent)
                sent_t.append(c.sent_ts - t0)
                sent_y.append(c.sent[:, arm * 7 + axis] * 1000 if len(c.sent) else np.empty(0))
                sent_k.append(np.full(len(c.sent), k + 1))
                drop_t.append(c.planned_ts[:n_drop] - t0)
                drop_y.append(c.planned[:n_drop, arm * 7 + axis] * 1000)
                drop_k.append(np.full(n_drop, k + 1))
            first = row == 1 and parity == 0
            charts.add(go.Scatter(
                x=np.concatenate(sent_t or [[]]), y=np.concatenate(sent_y or [[]]),
                customdata=np.concatenate(sent_k or [[]]), mode="markers", name="sent waypoint",
                legendgroup="sent", showlegend=first, marker=dict(size=4, color=color, opacity=0.6),
                hovertemplate="chunk %{customdata}: %{y:.1f} mm<extra>sent waypoint</extra>",
            ), row, tip=(
                "A waypoint the policy planned and the arm was given, at the time the policy meant it for. "
                "Colours alternate red and purple between consecutive chunks so neighbours can be told apart; "
                "where two chunks cover the same time, the gap between their dots is their disagreement."))
            charts.add(go.Scatter(
                x=np.concatenate(drop_t or [[]]), y=np.concatenate(drop_y or [[]]),
                customdata=np.concatenate(drop_k or [[]]), mode="markers", name="dropped waypoint",
                legendgroup="dropped", showlegend=first,
                marker=dict(size=5, color="rgba(0,0,0,0)", line=dict(width=1, color=color)),
                hovertemplate="chunk %{customdata}: %{y:.1f} mm<extra>dropped waypoint</extra>",
            ), row, tip=(
                "The start of a chunk that was already in the past when the chunk arrived, because the "
                "observation it was planned from was that old; it was never sent."))


def chunks_section(trace: ArmTrace, fk: Kinematics | None = None, policy: PolicyTrace | None = None,
                   arm: int = 0, action_latency: float | None = None, title: str = "") -> Section:
    """The tool tip's x, y and z as asked and as reached, the chunks' waypoints, and the tip error."""
    t0 = float(trace.t[0])
    tt = trace.t - t0
    ok = np.all(np.isfinite(trace.q_meas), axis=1) & np.all(np.isfinite(trace.q_cmd), axis=1)
    meas_pose = fk(trace.q_meas[ok]) if fk is not None and ok.any() else None
    cmd_pose = fk(trace.q_cmd[ok]) if fk is not None and ok.any() else None
    if meas_pose is not None and not np.isfinite(meas_pose).any():
        meas_pose = cmd_pose = None
    charts = _Charts([f"{f} (mm)" for f in POSE_FIELDS[:3]] + (["error (mm)"] if meas_pose is not None else []))
    lead = f" ({action_latency * 1000:.0f} ms)" if action_latency is not None else ""
    # Under the lines, which they would otherwise hide.
    if policy is not None and policy.chunks:
        _waypoints(charts, policy, t0, arm)
    for i in range(3):
        row = i + 1
        charts.add(_line(tt, trace.target[:, i] * 1000, "target", _TARGET, show=i == 0, unit="mm"), row, tip=(
            "The pose the arm's trajectory interpolator asked for on each tick, built from the sent waypoints. "
            f"It runs one action_latency{lead} ahead of the waypoints, so the arm gets there on time."))
        if cmd_pose is not None:
            charts.add(_line(tt[ok], cmd_pose[:, i] * 1000, "commanded", _COMMANDED, show=i == 0, unit="mm"), row,
                       tip=("Where the joint angles IK wrote to the motors put the tool tip (forward kinematics). "
                            "It leaves the target only where IK cannot reach it or the joint speed limit cut the step."))
            charts.add(_line(tt[ok], meas_pose[:, i] * 1000, "measured", _MEASURED, show=i == 0, unit="mm"), row,
                       tip="Where the joint angles the encoders read put the tool tip: where the arm actually was.")

    if meas_pose is not None:
        row = 4
        legend = charts.row_legend(row, "Tool-tip position error")
        target_ok = np.all(np.isfinite(trace.target[ok, :3]), axis=1)
        charts.add(_line(tt[ok][target_ok],
                         np.linalg.norm(trace.target[ok, :3][target_ok] - meas_pose[target_ok, :3], axis=1) * 1000,
                         "target − measured", _TARGET, unit="mm"), row, legend=legend, tip=(
            "Straight-line distance from the target to the measured tool tip: the whole following error, "
            "the arm's delay included."))
        charts.add(_line(tt[ok], np.linalg.norm(cmd_pose[:, :3] - meas_pose[:, :3], axis=1) * 1000,
                         "commanded − measured", _COMMANDED, unit="mm"), row, legend=legend, tip=(
            "Straight-line distance from the commanded to the measured tool tip: what the motors did not follow."))
    charts.chunk_lines(policy, t0)
    disagreement = _limit("policy.disagreement_mm_p50")
    about = f"""
<p><b>What it shows.</b> Where the tool tip was asked to be and where it was, in the robot's base frame, with
every waypoint the policy sent. Hover a legend entry for what each series is.</p>
<p><b>How to read it.</b> Measured should trace commanded a few tens of milliseconds behind it, and commanded
should sit on target. Each chunk's dots are drawn at the time the policy meant them for, alternating red and
purple between chunks; where two chunks cover the same time, the vertical gap between their dots is how much
the policy changed its mind. Hollow dots are the start of a chunk that arrived too late to use.</p>
<p><b>Good:</b> consecutive chunks' dots overlap (disagreement under {disagreement:.0f} mm passes), target is a
smooth curve through the dots, and the error stays at a few millimetres, rising only during fast moves.
<b>Bad:</b> target stepping on the dotted chunk lines (the arm is yanked onto each new plan), measured
oscillating around commanded (ringing), error that stays high (the arm cannot keep up), and many hollow dots
(the observation each chunk was planned from was old).</p>"""
    return Section(title, about, charts.done())


def joints_section(trace: ArmTrace, max_joint_speed: float | None = None, policy: PolicyTrace | None = None,
                   title: str = "") -> Section:
    """Each joint as commanded and measured, every joint's error, and every joint's commanded speed."""
    t0 = float(trace.t[0])
    tt = trace.t - t0
    joints = trace.joints
    charts = _Charts([f"{j} (deg)" for j in joints] + ["error (deg)", "speed (rad/s)"])
    for j, name in enumerate(joints):
        charts.add(_line(tt, np.degrees(trace.q_cmd[:, j]), "commanded", _COMMANDED, show=j == 0, unit="deg"),
                   j + 1, tip="The angle IK wrote to the joint's motor on each tick.")
        charts.add(_line(tt, np.degrees(trace.q_meas[:, j]), "measured", _MEASURED, show=j == 0, unit="deg"),
                   j + 1, tip=("The angle the joint's encoder read, placed at the time its reply arrived. "
                               "It trails commanded by the joint's delay."))

    error_row, speed_row = len(joints) + 1, len(joints) + 2
    error_legend = charts.row_legend(error_row, "Commanded − measured, per joint")
    speed_legend = charts.row_legend(speed_row, "Commanded speed, per joint")
    commanded = np.all(np.isfinite(trace.q_cmd), axis=1)
    grid, rate = _rate(trace.q_cmd[commanded], trace.t[commanded])
    for j, name in enumerate(joints):
        color = _JOINT_COLORS[j % len(_JOINT_COLORS)]
        charts.add(_line(tt, np.degrees(trace.q_cmd[:, j] - trace.q_meas[:, j]), name, color,
                         group=f"joint {name}", unit="deg"), error_row, legend=error_legend,
                   tip=f"How far {name}'s measured angle was from its commanded angle.")
        charts.add(_line(grid[::2] - t0, np.abs(rate[::2, j]), name, color, group=f"joint {name}", unit="rad/s"),
                   speed_row, legend=speed_legend,
                   tip=f"How fast IK moved {name}'s commanded angle, averaged over 50 ms.")
    if max_joint_speed is not None:
        charts.add(_line([tt[0], tt[-1]], [max_joint_speed] * 2, "max_joint_speed", "black", dash="dash",
                         unit="rad/s"), speed_row, legend=speed_legend, tip=(
            f"The module's max_joint_speed ({max_joint_speed:.2f} rad/s). IK scales every step so that no joint "
            "goes faster; the motors themselves cap at 1.5 times this."))
    if trace.bound.any():
        charts.add(go.Scatter(x=tt[trace.bound], y=np.zeros(int(trace.bound.sum())), mode="markers",
                              marker=dict(size=7, color="black", symbol="line-ns-open"),
                              name="limit cut the step", hovertemplate="%{x:.2f} s<extra>limit cut the step</extra>"),
                   speed_row, legend=speed_legend,
                   tip="Ticks where max_joint_speed slowed the commanded path, so the arm fell behind the target.")
    charts.chunk_lines(policy, t0)
    bound_pct = _limit("arm.joint_speed_bound_pct")
    about = f"""
<p><b>What it shows.</b> Each joint's angle as IK commanded it and as its encoder measured it, the gap between
the two for every joint, and how fast each joint's command moved, averaged over 50 ms.</p>
<p><b>How to read it.</b> Measured trails commanded by the joint's delay, a few tens of milliseconds. In the
error chart a fast move shows as a short excursion that returns to zero; colours match between the error and
speed charts, and the dotted lines are where a new chunk arrived.</p>
<p><b>Good:</b> errors of a degree or two that return to zero, and speeds under the dashed max_joint_speed line.
<b>Bad:</b> an error that oscillates at a few hertz (ringing; the worst joint's shape above {SHAPE.most} fails),
an error that stays on one side (sag under load or a current limit), and speeds pinned to the dashed line with
black marks under them (the limit cut the step on more than {bound_pct:.0f}% of ticks fails).</p>"""
    return Section(title, about, charts.done())


def tip_section(trace: ArmTrace, fk: Kinematics | None = None, policy: PolicyTrace | None = None,
                title: str = "") -> Section | None:
    """The tool tip's speed and jerk, as planned and as measured; None without kinematics."""
    t0 = float(trace.t[0])
    ok = np.all(np.isfinite(trace.q_meas), axis=1)
    meas_pose = fk(trace.q_meas[ok]) if fk is not None and ok.sum() > 20 else None
    if meas_pose is None or not np.isfinite(meas_pose).any():
        return None
    target_ok = np.all(np.isfinite(trace.target[:, :3]), axis=1)
    charts = _Charts(["speed (mm/s)", "jerk (m/s³)"])
    series = []
    if target_ok.sum() > 20:
        series.append(("target", _TARGET, _speed_and_jerk(trace.target[target_ok, :3], trace.t[target_ok]),
                       "From the interpolator's target pose: the motion the plan asked for, splices included."))
    series.append(("measured", _MEASURED, _speed_and_jerk(meas_pose[:, :3], trace.t[ok]),
                   "From the measured joints through forward kinematics: the motion the arm made, "
                   "with whatever it added of its own."))
    for name, color, (grid, speed, jerk_), tip in series:
        charts.add(_line(grid - t0, speed, name, color, unit="mm/s"), 1, tip=tip)
        charts.add(_line(grid - t0, jerk_, name, color, show=False, unit="m/s³"), 2)
    charts.chunk_lines(policy, t0)
    ratio = _limit("arm.tip.ratio")
    about = f"""
<p><b>What it shows.</b> How fast the tool tip moved, and its jerk: how quickly its acceleration changed, which
is what makes motion look jerky. Target is what the plan asked for; measured is what the arm did.</p>
<p><b>How to read it.</b> Measured speed should be a slightly delayed copy of target speed. Jerk spikes that
line up with the dotted chunk lines come from the plan itself jumping onto a new chunk (a splice); jerk that
measured shows and target does not is the arm adding motion of its own.</p>
<p><b>Good:</b> measured jerk no higher than target jerk, and few, small spikes on the chunk lines.
<b>Bad:</b> a spike at every chunk line (the chunks disagree where they meet; smoothing the splice or the
policy's disagreement is the fix), and measured jerk well above target throughout (ringing; fast tool-tip motion
more than {ratio} times the commanded fails).</p>"""
    return Section(title, about, charts.done())


_BUDGET = (
    ("buffers_ms", "buffers", "#9edae5",
     "Copying the camera, arm and gripper observation history out of shared memory."),
    ("prep_ms", "prep", "#c5b0d5",
     "Resampling that history onto the timestamps the policy expects and building its input: "
     "image crop and resize, poses relative to the episode start."),
    ("encode_ms", "encode", "#ffbb78", "Compressing the policy's input on the robot to send it over the network."),
    ("transport_ms", "transport", "#98df8a",
     "The network round trip to the policy server and back, the upload of the input included."),
    ("model_ms", "model", "#ff9896", "The policy server's own time: decoding the input and running the model."),
)


def policy_section(policy: PolicyTrace, t0: float | None = None, title: str = "") -> Section:
    """Per inference: where the time went, how old the observation was, and how much of the chunk went out."""
    df = policy.table
    t0 = float(df["t"].iloc[0]) if t0 is None else t0
    tt = df["t"].to_numpy(float) - t0
    charts = _Charts(["time (ms)", "age (ms)", "sent (%)"])
    budget = charts.row_legend(1, "Inference budget")
    for column, name, color, tip in _BUDGET:
        if column in df:
            charts.add(go.Bar(x=tt, y=df[column], name=name, marker_color=color,
                              hovertemplate=f"%{{y:.0f}} ms<br>{html.escape(tip)}<extra>{name}</extra>"),
                       1, legend=budget, tip=tip)
    age = charts.row_legend(2, "Observation age")
    charts.add(go.Scatter(x=tt, y=(df["t"] - df["obs_ts"]) * 1000, mode="lines+markers", name="observation age",
                          hovertemplate="%{y:.0f} ms<extra>observation age</extra>"), 2, legend=age, tip=(
        "How old the newest observation was when the chunk was ready: the camera's latency plus the inference "
        "budget above."))
    most = _limit("policy.obs_age_ms_p50")
    charts.add(_line([tt[0], tt[-1]], [most] * 2, "limit", "black", dash="dash", unit="ms"), 2, legend=age,
               tip=f"The median observation age above which the report fails the run ({most:.0f} ms).")
    sent = charts.row_legend(3, "Waypoints sent / planned")
    planned = np.array([len(c.planned) for c in policy.chunks], float)
    for column, name in (("arm_n", "arm"), ("gripper_n", "gripper")):
        charts.add(go.Scatter(x=tt, y=df[column] / np.maximum(planned, 1) * 100, mode="lines+markers", name=name,
                              hovertemplate="%{y:.0f}%<extra>" + name + "</extra>"), 3, legend=sent, tip=(
            f"The share of each chunk's waypoints still ahead when the chunk reached the {name}, so sent to it. "
            "The rest were already in the past."))
    charts.fig.update_layout(barmode="stack")
    about = f"""
<p><b>What it shows.</b> One point or bar per inference, at the time its chunk was ready.</p>
<p><b>Inference budget</b> splits the time from reading the observations to having the chunk. Hover a legend
entry for each part. <b>Observation age</b> is how old the scene the chunk was planned from was, which is the
camera's latency plus that budget. <b>Waypoints sent / planned</b> is the share of the chunk still in the
future when it arrived: every waypoint period of age deletes one waypoint off the front, and the gripper's
share differs from the arm's because its action_latency does.</p>
<p><b>Good:</b> a steady budget well under the inference period, an age under the dashed line ({most:.0f} ms),
and most of each chunk sent. <b>Bad:</b> spikes in the budget (a slow network or a busy robot), an age near
the limit, and a low or falling share sent (the arm is handed the middle of each motion, never its start).</p>"""
    return Section(title, about, charts.done())


def scalar_section(t_cmd: np.ndarray, cmd: np.ndarray, t_meas: np.ndarray, meas: np.ndarray, t0: float,
                   unit: str, title: str = "", policy: PolicyTrace | None = None) -> Section:
    """A gripper (or any scalar module): commanded against measured."""
    charts = _Charts([f"aperture ({unit})"])
    charts.add(_line(t_cmd - t0, cmd, "commanded", _COMMANDED, unit=unit), 1,
               tip="What the module's trajectory interpolator wrote to the motor on each tick.")
    charts.add(_line(t_meas - t0, meas, "measured", _MEASURED, unit=unit), 1,
               tip="What the gripper's encoder read.")
    charts.chunk_lines(policy, t0)
    about = """
<p><b>What it shows.</b> The gripper's opening as commanded and as measured.</p>
<p><b>Good:</b> measured follows commanded with a short delay and settles on it. <b>Bad:</b> measured
stopping short while commanded keeps closing (the fingers are on an object, which is expected while
grasping, or the speed cap holds them back), and oscillation around commanded.</p>"""
    return Section(title, about, charts.done())


def arm_sections(trace: ArmTrace, fk: Kinematics | None = None, policy: PolicyTrace | None = None, arm: int = 0,
                 label: str = "", max_joint_speed: float | None = None,
                 action_latency: float | None = None) -> list[Section]:
    """The chunks and errors, joints and tool-tip groups of one arm's trace."""
    sections = [
        chunks_section(trace, fk, policy, arm, action_latency, title=f"{label}: chunks and errors"),
        joints_section(trace, max_joint_speed, policy, title=f"{label}: joints"),
    ]
    tip = tip_section(trace, fk, policy, title=f"{label}: end effector")
    if tip is not None:
        sections.append(tip)
    return sections


_CSS = """
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; max-width: 1560px;
       margin: 0 auto; padding: 0 16px 48px; color: #222; }
.trial { display: grid; grid-template-columns: minmax(0, 1fr) 380px; gap: 20px; }
.player { position: sticky; top: 12px; align-self: start; margin-top: 28px; }
.player video, .player img { width: 100%; border-radius: 4px; background: #000; display: block; margin-bottom: 8px; }
.player .clock { font: 600 15px ui-monospace, Menlo, monospace; }
.player .hint { font-size: 13px; color: #666; margin: 4px 0; }
.playhead { position: absolute; width: 2px; margin-left: -1px; background: #e4003a; pointer-events: none;
            z-index: 5; display: none; }
@media (max-width: 1100px) { .trial { grid-template-columns: 1fr; } .player { position: static; } }
h2 { margin-top: 48px; border-bottom: 1px solid #ddd; padding-bottom: 4px; }
h3 { margin: 28px 0 6px; }
code { background: #eef0f3; padding: 1px 4px; border-radius: 3px; font-size: 90%; }
.about { background: #f6f6f8; border-left: 3px solid #999; padding: 4px 14px; font-size: 14px; line-height: 1.45; }
.about p { margin: 8px 0; }
.summary { font-size: 14px; line-height: 1.5; }
.summary h1 { font-size: 26px; margin: 32px 0 4px; }
.summary h2 { font-size: 19px; margin-top: 32px; }
.summary ol, .summary ul { padding-left: 22px; }
.summary ul { list-style: none; padding-left: 0; }
.summary li { margin: 5px 0; }
.summary ol li { background: #fff8e6; border-left: 3px solid #e0a100; padding: 6px 12px; }
.summary table { border-collapse: collapse; margin: 10px 0; }
.summary th { background: #f6f6f8; font-weight: 600; }
.summary th, .summary td { border-bottom: 1px solid #e3e3e8; padding: 5px 12px; text-align: right; }
.summary th:first-child, .summary td:first-child { text-align: left; }
.badge { display: inline-block; min-width: 40px; margin-right: 8px; padding: 0 6px; border-radius: 4px;
         font-size: 12px; font-weight: 600; text-align: center; }
.badge.good { background: #e3f4e6; color: #1b6e2d; }
.badge.bad { background: #fde4e2; color: #a8261b; }
.badge.note { background: #eceef2; color: #555; }
"""

#: The markers summary.md opens a finding or verdict with, as the badge each becomes.
_BADGES = {"pass": "good", "ok": "good", "success": "good", "FAIL": "bad", "failure": "bad", "note": "note"}


def summary_html(markdown: str) -> str:
    """A report's summary.md as HTML, its ``[pass]``/``[FAIL]``-style markers and trial verdicts as badges."""
    from markdown_it import MarkdownIt

    body = MarkdownIt("commonmark").enable("table").render(markdown)
    body = re.sub(r"\[(pass|ok|FAIL|note)\]",
                  lambda m: f"<span class='badge {_BADGES[m[1]]}'>{m[1]}</span>", body)
    body = re.sub(r"<td>(success|failure)</td>",
                  lambda m: f"<td><span class='badge {_BADGES[m[1]]}'>{m[1]}</span></td>", body)
    return f"<div class='summary'>{body}</div>"

# A legend entry has no tooltip of its own; give each an SVG <title> from the
# figure's meta ("<legend id>|<entry name>", the legend's <g> classed by its id),
# again whenever Plotly redraws the legend. The playhead is a div over each
# chart rather than a Plotly shape: relayouting every chart per video frame
# redraws them, which a page of SVG charts cannot keep up with.
_PAGE_JS = """
function solarianLegendTips(gd) {
  const tips = ((gd.layout || {}).meta || {}).legend_tips || {};
  gd.querySelectorAll('g.traces').forEach(function (item) {
    const legend = item.closest('g[class^="legend"]');
    const text = item.querySelector('text[data-unformatted]');
    const tip = legend && text && tips[legend.getAttribute('class').split(' ')[0] + '|' + text.dataset.unformatted];
    if (!tip) return;
    let title = item.querySelector(':scope > title');
    if (!title) {
      title = document.createElementNS('http://www.w3.org/2000/svg', 'title');
      item.appendChild(title);
    }
    title.textContent = tip;
  });
}
function solarianPlayer(trial) {
  const videos = Array.from(trial.querySelectorAll('video'));
  if (!videos.length) return;
  const offset = parseFloat(trial.dataset.videoOffset);
  const clock = trial.querySelector('.clock');
  const graphs = Array.from(trial.querySelectorAll('.plotly-graph-div'));
  const heads = graphs.map(function (gd) {
    const head = document.createElement('div');
    head.className = 'playhead';
    gd.style.position = 'relative';
    gd.appendChild(head);
    return head;
  });
  let lead = videos[0];
  function draw() {
    const x = lead.currentTime - offset;
    clock.textContent = 'chart time ' + x.toFixed(2) + ' s';
    graphs.forEach(function (gd, i) {
      const full = gd._fullLayout, axis = full && full.xaxis, head = heads[i];
      if (!axis || x < Math.min.apply(null, axis.range) || x > Math.max.apply(null, axis.range)) {
        head.style.display = 'none';
        return;
      }
      head.style.display = 'block';
      head.style.left = (full._size.l + axis.l2p(x)) + 'px';
      head.style.top = full._size.t + 'px';
      head.style.height = full._size.h + 'px';
    });
  }
  function follow() {
    draw();
    if (!lead.paused && !lead.ended) requestAnimationFrame(follow);
  }
  function seek(x) {
    videos.forEach(function (v) { v.currentTime = Math.max(0, x + offset); });
  }
  videos.forEach(function (v) {
    v.addEventListener('play', function () { lead = v; follow(); });
    v.addEventListener('seeked', function () { if (v === lead) draw(); });
  });
  // Open on the charts' zero rather than the episode start before it.
  if (lead.readyState >= 1) seek(0);
  else lead.addEventListener('loadedmetadata', function () { seek(0); draw(); }, { once: true });
  graphs.forEach(function (gd) {
    gd.on('plotly_relayout', draw);
    gd.on('plotly_click', function (e) { if (e.points.length) seek(e.points[0].x); });
  });
  draw();
}
window.addEventListener('load', function () {
  document.querySelectorAll('.plotly-graph-div').forEach(function (gd) {
    solarianLegendTips(gd);
    if (gd.on) gd.on('plotly_afterplot', function () { solarianLegendTips(gd); });
  });
  document.querySelectorAll('.trial').forEach(solarianPlayer);
});
"""


def html_page(title: str, parts: list[str]) -> str:
    """A page of HTML fragments, :func:`section_html` among them, loading Plotly from its CDN."""
    from plotly.offline import get_plotlyjs_version

    return "\n".join([
        f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>",
        f"<style>{_CSS}</style>",
        f"<script src='https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js'></script></head><body>",
        *parts,
        f"<script>{_PAGE_JS}</script></body></html>",
    ])


def section_html(section: Section) -> str:
    figure = section.figure.to_html(full_html=False, include_plotlyjs=False,
                                    config={"displaylogo": False, "responsive": True})
    return f"<h3>{html.escape(section.title)}</h3><div class='about'>{section.about}</div>{figure}"


def trial_html(sections: list[Section], videos: list[str], image: str = "", video_offset: float = 0.0) -> str:
    """One episode's sections beside its camera videos, a playhead on every chart following playback.

    *video_offset* is the video time at chart time zero: a video's frame 0 is
    the episode start, the charts' zero the start of their window. Without a
    video, the *image* stands in for it.
    """
    if videos:
        media = "".join(
            f"<video src='{html.escape(v)}' controls muted playsinline preload='metadata'></video>" for v in videos)
        media += ("<div class='clock'></div><p class='hint'>The red line on every chart is this moment of the video. "
                  "Click a point on a chart to jump there.</p>")
    else:
        media = f"<img src='{html.escape(image)}'>" if image else ""
    charts = "".join(section_html(s) for s in sections)
    return (f"<div class='trial' data-video-offset='{video_offset:.4f}'>"
            f"<div class='charts'>{charts}</div><div class='player'>{media}</div></div>")
