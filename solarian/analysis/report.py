"""Score a policy's recorded episodes, and write what was found and what to do about it.

``analyze-policy`` runs the trials from the controller and files each one's
robot episode in ``run.json``; the episodes stay wherever the robot recorded
them. Everything here reads recordings and nothing else, so the report can
be built on the robot host, or on any host the sessions were copied to.
"""

from __future__ import annotations

import json
import logging
import math
from collections import Counter
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from pathlib import Path

import numpy as np

from solarian.analysis.chunks import TrackingPath
from solarian.analysis.limits import POLICY_LIMITS, Check, check
from solarian.analysis.motion import ArmTrace, Kinematics, PolicyTrace, arm_metrics, policy_metrics, scalar_tracking
from solarian.analysis.tracking import score_tracking

logger = logging.getLogger(__name__)

RUN_FILE = "run.json"
METRICS_FILE = "metrics.json"

#: What ``compare`` lines up, as (dotted path into metrics.json, label).
COMPARE_KEYS = (
    ("benchmark.rate", "Success rate"),
    ("tracking.moving.worst_shape", "Tracking test: worst joint's shape"),
    ("tracking.moving.tip.ratio", "Tracking test: tip ratio"),
    ("tracking.moving.late_pct", "Tracking test: late arm ticks (%)"),
    ("policy_median.arm.worst_shape", "Policy: worst joint's shape"),
    ("policy_median.arm.tip.ratio", "Policy: tip ratio"),
    ("policy_median.arm.tip.jerk_meas_rms", "Policy: measured tip jerk RMS (m/s^3)"),
    ("policy_median.arm.target_jerk_rms", "Policy: commanded pose jerk RMS (m/s^3)"),
    ("policy_median.arm.splice.replan_step_mm_max", "Policy: largest jump at a new chunk (mm)"),
    ("policy_median.policy.obs_age_ms_p50", "Policy: observation age (ms)"),
    ("policy_median.policy.model_ms_p50", "Policy: model time (ms)"),
    ("policy_median.policy.disagreement_mm_p50", "Policy: chunk disagreement (mm)"),
    ("policy_median.policy.seam_mm_p50", "Policy: disagreement at the seam (mm)"),
    ("policy_median.gripper.delay_ms", "Policy: gripper delay (ms)"),
)


@dataclass
class EpisodeRef:
    """One robot episode ``analyze-policy`` recorded: the tracking run or a trial."""

    kind: str
    session: str | None
    episode: int | None
    robot_dir: str | None = None
    trial: int = 0
    #: The operator's verdict on the trial's first and only approach.
    success: bool | None = None
    #: From the policy's start to the operator ending the trial.
    duration_s: float = float("nan")
    note: str = ""


@dataclass
class Run:
    """What ``run.json`` holds: everything about the run that is not in a recording."""

    skill: str
    arm: str
    gripper: str | None = None
    gripper_field: str = "gripper"
    object: str = ""
    started: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    preflight: list[dict] = field(default_factory=list)
    # The skill's yaml and the arm's motion settings as the run began: what
    # compare lists beside the metrics, so a change is read with its cause.
    settings: dict = field(default_factory=dict)
    episodes: list[EpisodeRef] = field(default_factory=list)

    def save(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / RUN_FILE).write_text(json.dumps(asdict(self), indent=2, default=_json_default))

    @classmethod
    def load(cls, out_dir: Path) -> "Run":
        raw = json.loads((out_dir / RUN_FILE).read_text())
        # Older runs also filed the vision model's verdict and the wrist frame it judged.
        known = {f.name for f in fields(EpisodeRef)}
        raw["episodes"] = [EpisodeRef(**{k: v for k, v in e.items() if k in known}) for e in raw.get("episodes", [])]
        return cls(**raw)


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """The 95% Wilson interval of a success rate: honest at five trials, where ``k/n`` is not."""
    if n == 0:
        return float("nan"), float("nan")
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def find_session(root: Path, ref: EpisodeRef) -> Path | None:
    """``ref``'s session under a robot recordings root, whether or not it is filed per robot."""
    if ref.session is None:
        return None
    for folder in ([root / ref.robot_dir] if ref.robot_dir else []) + [root]:
        for name in (ref.session, f"{ref.session}.solarian.zip"):
            if (folder / name).exists():
                return folder / name
    return None


def _policy_window(policy: PolicyTrace) -> tuple[float, float]:
    """From the first chunk to the last waypoint any chunk planned."""
    ends = [float(c.planned_ts[-1]) for c in policy.chunks if len(c.planned_ts)]
    return policy.chunks[0].t, max(ends) if ends else policy.chunks[-1].t


@dataclass
class Scored:
    metrics: dict
    arm: ArmTrace | None = None
    policy: PolicyTrace | None = None
    #: The gripper's ``(t_cmd, cmd, t_meas, meas)``.
    gripper: tuple | None = None
    gripper_unit: str = ""
    checks: list[Check] = field(default_factory=list)
    #: The episode's camera videos, copied beside report.html.
    videos: list[str] = field(default_factory=list)
    #: The episode's start on the traces' clock, which is also where its videos' frame 0 is.
    start_ts: float | None = None


def score_episode(session, episode: int, run: Run, fk: Kinematics | None = None) -> Scored:
    """Metrics of one episode: the arm over the policy's span, the policy's chunks, the gripper.

    A tracking run (its policy stream carries ``tracking_start``) is also
    scored phase by phase, against the tracking marks.
    """
    arm_table = session.read_trace(episode, run.arm)
    if arm_table is None:
        return Scored({"missing": f"episode {episode} has no {run.arm} trace; was recording.trace off?"})
    trace = ArmTrace.from_table(arm_table)
    policy_table = session.read_trace(episode, "policy")
    policy = PolicyTrace.from_table(policy_table) if policy_table is not None and policy_table.num_rows else None
    out: dict = {}
    window = trace
    if policy is not None and policy.chunks:
        out["policy"] = policy_metrics(policy)
        window = trace.between(*_policy_window(policy))
    out["arm"] = arm_metrics(window, fk)
    checks: list[Check] = []
    if policy is not None and "tracking_start" in policy.table.columns:
        # The phases depend on the path's timing only, not on where it was drawn.
        tracking = score_tracking(trace, TrackingPath(np.zeros(6)), float(policy.table["tracking_start"].iloc[0]), fk)
        checks = tracking.pop("checks")
        out["tracking"] = tracking

    gripper, gripper_unit = None, ""
    if run.gripper:
        cmd_table = session.read_trace(episode, run.gripper)
        table = session.read_table(episode)
        # A gripper module is commanded in millimetres of aperture and publishes
        # them as aperture_mm; its `gripper` field is the motor's normalised
        # position, which a command cannot be compared against.
        meas_col, ts_col, gripper_unit = f"obs.{run.gripper}.aperture_mm", f"obs.{run.gripper}.ts", "mm"
        if meas_col not in table.column_names:
            meas_col, gripper_unit = f"obs.{run.gripper}.{run.gripper_field}", run.gripper_field
        if cmd_table is not None and meas_col in table.column_names and ts_col in table.column_names:
            cmd = cmd_table.to_pandas()
            t_cmd, values = cmd["t"].to_numpy(float), cmd["cmd"].to_numpy(float)
            act_col = f"act.{run.gripper}.{run.gripper_field}"
            if not np.isfinite(values).any() and act_col in table.column_names:
                # Recorded before the gripper traced its command: the action
                # each frame recorded, in the same unit. `t` is from the
                # episode start; wall_ts is the traces' synced clock.
                t_cmd = table["wall_ts"].to_numpy(zero_copy_only=False).astype(float)
                values = table[act_col].to_numpy(zero_copy_only=False).astype(float)
            t_meas = table[ts_col].to_numpy(zero_copy_only=False).astype(float)
            meas = table[meas_col].to_numpy(zero_copy_only=False).astype(float)
            gripper = (t_cmd, values, t_meas, meas)
            out["gripper"] = scalar_tracking(*gripper)
    return Scored(out, arm=window, policy=policy, gripper=gripper, gripper_unit=gripper_unit, checks=checks)


def _flatten(d: dict, prefix: str = "") -> dict[str, float]:
    flat = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            flat.update(_flatten(v, key + "."))
        elif isinstance(v, (int, float, np.floating, np.integer)) and not isinstance(v, bool):
            flat[key] = float(v)
    return flat


def _unflatten(flat: dict[str, float]) -> dict:
    out: dict = {}
    for key, v in flat.items():
        node = out
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = v
    return out


def median_metrics(runs: list[dict]) -> dict:
    """Each numeric metric's median over *runs*, so one odd trial does not decide a check."""
    flats = [_flatten(r) for r in runs]
    out = {}
    for key in sorted({k for f in flats for k in f}):
        vals = np.array([f.get(key, np.nan) for f in flats])
        out[key] = float(np.nanmedian(vals)) if np.isfinite(vals).any() else float("nan")
    return _unflatten(out)


def _checks_json(checks: list[Check]) -> list[dict]:
    return [{"what": c.limit.what, "metric": c.limit.metric, "value": c.value, "most": c.limit.most,
             "passed": c.passed, "fix": c.limit.fix} for c in checks]


def _json_default(v):
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.bool_):
        return bool(v)
    raise TypeError(f"{type(v).__name__} is not JSON serialisable")


def build_report(out_dir: Path, recordings: Path, fk: Kinematics | None = None) -> dict:
    """Score every episode ``run.json`` names that *recordings* holds, and write the report.

    Writes ``metrics.json``, ``summary.md`` and ``report.html`` into *out_dir*
    and returns the metrics. Episodes not found are listed, not fatal: the
    verdicts and the preflight are worth reading without them.
    """
    from solarian.core.recording.archive import Session

    run = Run.load(out_dir)
    scored: list[tuple[EpisodeRef, Scored]] = []
    missing: list[EpisodeRef] = []
    for ref in run.episodes:
        path = find_session(recordings, ref) if ref.episode is not None else None
        if path is None:
            missing.append(ref)
            continue
        session = Session(path)
        s = score_episode(session, int(ref.episode), run, fk)
        s.videos = _copy_videos(session, int(ref.episode), out_dir,
                                "tracking" if ref.kind == "tracking" else f"trial_{ref.trial}")
        if s.videos:
            s.start_ts = float(session.episode_meta(int(ref.episode))["start_ts"])
        scored.append((ref, s))

    trials = [r for r in run.episodes if r.kind == "trial"]
    judged = [r for r in trials if r.success is not None]
    successes = sum(bool(r.success) for r in judged)
    lo, hi = wilson(successes, len(judged))
    trial_metrics = [s.metrics for ref, s in scored if ref.kind == "trial" and "missing" not in s.metrics]
    policy_median = median_metrics(trial_metrics) if trial_metrics else {}
    policy_checks = check(policy_median, POLICY_LIMITS) if trial_metrics else []
    tracking = next((s for ref, s in scored if ref.kind == "tracking"), None)

    metrics = {
        "skill": run.skill,
        "arm": run.arm,
        "object": run.object,
        "started": run.started,
        "preflight": run.preflight,
        "settings": run.settings,
        "benchmark": {
            "trials": len(trials), "judged": len(judged), "successes": successes,
            "rate": successes / len(judged) if judged else float("nan"), "ci95": [lo, hi],
        },
        "tracking": tracking.metrics.get("tracking", {}) if tracking is not None else {},
        "tracking_checks": _checks_json(tracking.checks) if tracking is not None else [],
        "trials": [{**asdict(ref), "metrics": s.metrics} for ref, s in scored if ref.kind == "trial"],
        "policy_median": policy_median,
        "policy_checks": _checks_json(policy_checks),
        "missing": [asdict(r) for r in missing],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / METRICS_FILE).write_text(json.dumps(metrics, indent=2, default=_json_default))
    lines = summary_lines(metrics, recordings)
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    _write_html(out_dir / "report.html", run, lines, scored, fk)
    return metrics


def _copy_videos(session, episode: int, out_dir: Path, stem: str) -> list[str]:
    """Copy *episode*'s camera videos beside report.html, as ``<stem>.<camera>.mp4``; their names.

    Copied rather than linked so the report survives being moved, and because
    a session can be a zip, which a page cannot play from. The recorder writes
    fragmented mp4s, which survive a crash mid-episode but carry no index, so a
    browser shows them seconds long and cannot seek; each copy is remuxed,
    without re-encoding, into one with its index up front.
    """
    import subprocess

    import imageio_ffmpeg

    from solarian.core.recording.archive import VIDEO_DIR, episode_dir

    names = []
    for member in session.episode_members(episode):
        if not (member.startswith(f"{VIDEO_DIR}/") and member.endswith(".mp4")):
            continue
        name = f"{stem}.{member.rsplit('/', 1)[-1]}"
        out_dir.mkdir(parents=True, exist_ok=True)
        fragmented = out_dir / f".{name}"
        fragmented.write_bytes(session.read_bytes(f"{episode_dir(episode)}/{member}"))
        remux = subprocess.run(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-i", str(fragmented),
             "-c", "copy", "-movflags", "+faststart", str(out_dir / name)],
            capture_output=True, text=True,
        )
        if remux.returncode == 0:
            fragmented.unlink()
        else:
            logger.warning("Could not remux %s (%s); the report plays it as recorded, without seeking.",
                           member, remux.stderr.strip())
            fragmented.replace(out_dir / name)
        names.append(name)
    return names


def _fmt(v, spec: str = ".2f") -> str:
    if v is None:
        return "-"
    try:
        return "-" if not math.isfinite(float(v)) else format(float(v), spec)
    except (TypeError, ValueError):
        return str(v)


def todo(metrics: dict) -> list[str]:
    """What to do, most fundamental first: setup, then the arm, then the policy. Each fix once."""
    fixes: list[str] = []
    arm = metrics["arm"]
    for finding in metrics["preflight"]:
        if finding.get("ok") is False and finding.get("fix"):
            fixes.append(finding["fix"])
    tracking_joint = metrics["tracking"].get("moving", {}).get("worst_joint")
    trial_joints = Counter(t["metrics"].get("arm", {}).get("worst_joint") for t in metrics["trials"])
    trial_joints.pop(None, None)
    policy_joint = trial_joints.most_common(1)[0][0] if trial_joints else None
    for checks, joint in ((metrics["tracking_checks"], tracking_joint), (metrics["policy_checks"], policy_joint)):
        for c in checks:
            if not c["passed"]:
                fixes.append(c["fix"].format(arm=arm, joint=joint or "<joint>"))
    return list(dict.fromkeys(fixes))


#: A preflight finding's ``ok``: None is a note, not wrong by itself.
_MARKS = {True: "ok", False: "FIX", None: "note"}


def preflight_lines(findings: list[dict]) -> list[str]:
    return [f"- [{_MARKS[f.get('ok')]}] {f['what']}: {f.get('value', '')}" for f in findings]


def summary_lines(metrics: dict, recordings: Path | None = None) -> list[str]:
    bench = metrics["benchmark"]
    lines = [f"# analyze-policy {metrics['skill']} ({metrics['arm']})", "", f"Started {metrics['started']}."]
    if metrics["object"]:
        lines.append(f"Object: {metrics['object']}.")

    lines += ["", "## What to do", ""]
    fixes = todo(metrics)
    lines += [f"{i}. {fix}" for i, fix in enumerate(fixes, 1)] or [
        "Nothing analysed so far failed a check; see Not analysed below." if metrics["missing"]
        else "Nothing failed a check."
    ]

    if bench["trials"]:
        lo, hi = bench["ci95"]
        lines += ["", "## Benchmark", ""]
        if bench["judged"]:
            lines += [f"{bench['successes']} of {bench['judged']} trials succeeded "
                      f"(95% interval {_fmt(lo, '.0%')} to {_fmt(hi, '.0%')}).", ""]
        lines += [
            "| trial | verdict | s | shape | tip ratio | obs age ms | disagreement mm |",
            "|---|---|---|---|---|---|---|",
        ]
        for t in metrics["trials"]:
            m = t["metrics"]
            verdict = "-" if t["success"] is None else ("success" if t["success"] else "failure")
            lines.append(
                f"| {t['trial']} | {verdict} "
                f"| {_fmt(t['duration_s'], '.0f')} | {_fmt(m.get('arm', {}).get('worst_shape'))} "
                f"| {_fmt(m.get('arm', {}).get('tip', {}).get('ratio'))} "
                f"| {_fmt(m.get('policy', {}).get('obs_age_ms_p50'), '.0f')} "
                f"| {_fmt(m.get('policy', {}).get('disagreement_mm_p50'), '.1f')} |"
            )

    for title, key in (("Tracking test", "tracking_checks"), ("Policy runs (median over trials)", "policy_checks")):
        if metrics[key]:
            lines += ["", f"## {title}", ""]
            for c in metrics[key]:
                lines.append(f"- [{'pass' if c['passed'] else 'FAIL'}] {c['what']}: {_fmt(c['value'])} (at most {c['most']:g})")

    work = (metrics["tracking"].get("moving", {}).get("work_ms")
            or metrics["policy_median"].get("arm", {}).get("work_ms"))
    if work:
        def ms(phase: str) -> str:
            got = work.get(phase, {})
            return f"{_fmt(got.get('p50'), '.1f')} / {_fmt(got.get('p90'), '.1f')}"

        lines += [
            "", "## Arm tick work (ms, median / 90th percentile)", "",
            f"Draining actions {ms('drain')}; control step {ms('step')}, of which IK solve {ms('solve')} "
            f"and joint write {ms('write')}; observations {ms('observe')}, of which joint read {ms('read')}. "
            "Ticks run late when these add up to more than the arm's period.",
        ]

    timing = metrics["policy_median"].get("policy", {})
    if timing:
        lines += [
            "", "## Inference timing (median ms)", "",
            f"Observation age {_fmt(timing.get('obs_age_ms_p50'), '.0f')}, pipeline "
            f"{_fmt(timing.get('pipeline_ms_p50'), '.0f')}: encode {_fmt(timing.get('encode_ms_p50'), '.0f')}, "
            f"transport {_fmt(timing.get('transport_ms_p50'), '.0f')}, model {_fmt(timing.get('model_ms_p50'), '.0f')}. "
            f"A chunk every {_fmt(timing.get('period_s_p50'))} s.",
        ]

    if metrics["preflight"]:
        lines += ["", "## Preflight", "", *preflight_lines(metrics["preflight"])]

    if metrics["missing"]:
        lines += ["", "## Not analysed", "",
                  f"These episodes were not found under {recordings}. Copy the robot's sessions there, "
                  "or run `solarian analyze-policy report=<this folder>` on the robot host:", ""]
        for r in metrics["missing"]:
            lines.append(f"- {r['kind']} {r['trial'] or ''}: session {r['session']}, episode {r['episode']}")
    return lines


def _write_html(path: Path, run: Run, lines: list[str], scored: list[tuple[EpisodeRef, Scored]],
                fk: Kinematics | None) -> None:
    import html

    from solarian.analysis.plots import (
        arm_sections,
        html_page,
        policy_section,
        scalar_section,
        summary_html,
        trial_html,
    )

    def preflight(key: str) -> float | None:
        """The arm's *key* as the run's preflight found it; None when it was not set."""
        value = next((f["value"] for f in run.preflight if f.get("what") == f"{run.arm}.{key}"), None)
        return float(value) if isinstance(value, (int, float)) else None

    parts = [summary_html("\n".join(lines))]
    for ref, s in scored:
        label = "Tracking test" if ref.kind == "tracking" else f"Trial {ref.trial}"
        verdict = "" if ref.success is None else (": success" if ref.success else ": failure")
        parts.append(f"<h2>{label}{verdict}</h2>")
        if s.arm is None or not len(s.arm):
            parts.append(f"<p>{html.escape(s.metrics.get('missing', 'no arm trace'))}</p>")
            continue
        t0, t1 = float(s.arm.t[0]), float(s.arm.t[-1])
        sections = arm_sections(s.arm, fk=fk, policy=s.policy, label=label,
                                max_joint_speed=preflight("max_joint_speed"),
                                action_latency=preflight("action_latency"))
        if s.policy is not None and s.policy.chunks:
            sections.append(policy_section(s.policy, t0=t0, title=f"{label}: inference"))
        if s.gripper is not None:
            t_cmd, cmd, t_meas, meas = s.gripper
            in_cmd, in_meas = (t_cmd >= t0) & (t_cmd <= t1), (t_meas >= t0) & (t_meas <= t1)
            sections.append(scalar_section(t_cmd[in_cmd], cmd[in_cmd], t_meas[in_meas], meas[in_meas], t0=t0,
                                           unit=s.gripper_unit, title=f"{label}: gripper ({run.gripper})",
                                           policy=s.policy))
        for section in sections:
            section.figure.update_xaxes(range=[0, t1 - t0])
        parts.append(trial_html(sections, videos=s.videos,
                                video_offset=t0 - s.start_ts if s.start_ts is not None else 0.0))
    path.write_text(html_page(f"analyze-policy {run.skill}", parts), encoding="utf-8")


def compare(before: dict, after: dict) -> list[str]:
    """A markdown table of the headline metrics of two reports, ``after`` against ``before``."""
    from solarian.analysis.limits import lookup

    lines = [f"| metric | {before['started']} | {after['started']} | change |", "|---|---|---|---|"]
    for key, label in COMPARE_KEYS:
        a, b = lookup(before, key), lookup(after, key)
        change = b - a if math.isfinite(a) and math.isfinite(b) else float("nan")
        lines.append(f"| {label} | {_fmt(a)} | {_fmt(b)} | {_fmt(change, '+.2f')} |")

    # Reports from before settings were recorded have none to line up.
    old, new = _settings(before.get("settings", {})), _settings(after.get("settings", {}))
    if old or new:
        changed = [k for k in sorted(old.keys() | new.keys()) if old.get(k) != new.get(k)]
        lines += ["", "| setting | before | after |", "|---|---|---|"]
        lines += [f"| {k} | {old.get(k, 'default')} | {new.get(k, 'default')} |" for k in changed]
        if not changed:
            lines.append("| (none changed) | | |")
    return lines


def _settings(d: dict, prefix: str = "") -> dict[str, str]:
    """*d*'s leaves as ``a.b.c: value`` text; a None leaf is a setting left at its default."""
    flat = {}
    for k, v in d.items():
        if isinstance(v, dict):
            flat.update(_settings(v, f"{prefix}{k}."))
        elif v is not None:
            flat[f"{prefix}{k}"] = json.dumps(v, default=_json_default) if isinstance(v, (list, tuple)) else str(v)
    return flat
