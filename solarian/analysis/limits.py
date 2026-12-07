"""The marks a tracking run has to meet, shared by ``tune-arm`` and ``analyze-policy``.

Set from the left EduLite sweep, replaying a cup arrange run: at the vendor
``loc_kp`` 40 the shoulder lift's shape was 1.40 and the tip moved 4.2 times
as fast as commanded, and the arm visibly wiggled; at 20 they were 0.57 and
1.7 and the task succeeded; 30 sat on the line at 0.71 and 2.2. Holding still,
the tip jittered 0.11-0.13 mm at every setting, about 0.03 deg per joint.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Limit:
    #: Dotted path into the metrics dict a check reads.
    metric: str
    #: The largest passing value.
    most: float
    what: str
    fix: str


@dataclass(frozen=True)
class Check:
    limit: Limit
    value: float

    @property
    def passed(self) -> bool:
        # A measure that could not be taken (NaN) does not fail the run.
        return not self.value > self.limit.most

    def line(self) -> str:
        mark = "pass" if self.passed else "FAIL"
        return f"[{mark}] {self.limit.what}: {self.value:.2f} (at most {self.limit.most:g})"


#: A fix may name ``{arm}`` and ``{joint}``, the joint that rang worst.
_TUNE_GAINS = ("Damp or soften {joint}: "
               "`solarian tune-arm tune=true 'joints=[{joint}]'` on the robot host, picking {arm}")
_OVERRUN = ("The arm's tick work is longer or less even than its period, so it updates as fast as the "
            "work allows and unevenly: see which phase dominates under Arm tick work below, compare "
            "the total with the period at `frequency` in conf/modules/{arm}.yaml, and take load off "
            "the robot host (modules sharing the arm's bus, other modules' rates, video encoding)")

SHAPE = Limit(
    "moving.worst_shape", 0.7,
    "Ringing on the worst joint (fast error after its delay, over fast commanded motion)",
    _TUNE_GAINS,
)
REST_JITTER = Limit(
    # Three times what every healthy setting held at.
    "rest_jitter_deg", 0.1,
    "Worst joint's jitter while holding still (deg RMS)",
    "A buzz: the speed-loop gain is too high for this joint. `solarian tune-arm tune=true` on the robot host, picking {arm}",
)

#: In the order their fixes are listed: shape and jitter measured on a loop
#: that overruns say little about the gains.
TRACKING_LIMITS = (
    Limit(
        "moving.late_pct", 2.0,
        "Arm ticks that ran late, past 1.5 times the median tick (%)",
        _OVERRUN,
    ),
    SHAPE,
    Limit(
        "moving.tip.ratio", 2.5,
        "Fast tool-tip motion, measured over commanded",
        "The arm adds motion of its own: `solarian tune-arm tune=true` on the robot host, picking {arm}",
    ),
    REST_JITTER,
)


#: Marks for a policy run, read off the trials' median. The arm marks are the
#: tracking ones; a policy drives the arm harder than the test does, so a
#: miss here with a pass there points at the chunks rather than the motors.
POLICY_LIMITS = (
    Limit(
        "arm.worst_shape", 0.7,
        "Ringing on the worst joint during the policy",
        _TUNE_GAINS,
    ),
    Limit(
        "arm.tip.ratio", 2.5,
        "Fast tool-tip motion during the policy, measured over commanded",
        "The arm adds motion of its own: `solarian tune-arm tune=true` on the robot host, picking {arm}",
    ),
    Limit(
        # Cup arrange at 600 ms succeeded often; past this the scene the plan
        # was made for has moved on by more than half a chunk.
        "policy.obs_age_ms_p50", 500.0,
        "Age of the observation each chunk is planned from (ms)",
        "Cut the inference budget (the report splits it into encode, transport and model): "
        "fewer sampling steps, a smaller image, or a policy server closer to the relay",
    ),
    Limit(
        # The cup arrange runs that wiggled disagreed by about 25 mm.
        "policy.disagreement_mm_p50", 15.0,
        "Disagreement between consecutive chunks where they overlap (mm)",
        "The policy changes its mind every chunk, and the arm is switched onto each new mind: "
        "try the smoothing settings one at a time (`solarian docs show policy_readiness`, Smooth the chunks) "
        "and judge each with `solarian analyze-policy 'compare=[<before>,<after>]'`",
    ),
    Limit(
        "arm.joint_speed_bound_pct", 5.0,
        "Ticks where a joint speed limit slowed the commanded path (%)",
        "The policy asks for more than max_joint_speed: re-measure it with `solarian calibrate-arm`, "
        "or lower the skill's execution_speed_scale",
    ),
    Limit(
        "arm.late_pct", 2.0,
        "Arm ticks that ran late, past 1.5 times the median tick (%)",
        _OVERRUN,
    ),
)


def lookup(metrics: dict, path: str) -> float:
    node = metrics
    for key in path.split("."):
        if not isinstance(node, dict) or key not in node:
            return float("nan")
        node = node[key]
    return float(node)


def check(metrics: dict, limits=TRACKING_LIMITS) -> list[Check]:
    return [Check(limit, lookup(metrics, limit.metric)) for limit in limits]
