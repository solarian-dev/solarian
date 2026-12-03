"""The analyze-policy report for any recorded episode: how the arm followed, how the chunks agreed."""

from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf

from solarian.analysis.report import EpisodeRef, Run
from solarian.cli import BaseCommand, CommandRegistry


@CommandRegistry.register("analyze-episode", "robot")
class AnalyzeEpisodeCommand(BaseCommand):
    category = "Recording"
    help = "Report how an arm followed its commands, and its policy's chunks, in one recorded episode."
    description = """
    Reads one episode of a robot session and writes the motion half of an
    analyze-policy report: tracking (delay, ringing, tool-tip motion), jerk,
    splices at each new chunk, the policy's chunk disagreement and timing, and
    how the gripper followed, each checked against the analyze-policy marks,
    with what to do about the ones that fail.

    The episode needs traces, which the robot records by default
    (recording.trace in conf/robot.yaml). Run it where the session is,
    usually the robot host. The report goes to
    reports/analyze-episode/<session>_<episode>/.
    """
    params = {
        "session": "The robot session folder (or .solarian.zip).",
        "episode": "Episode index (default: 0).",
        "arm": "The arm module whose trace to analyse.",
        "gripper": "The gripper module, to report how it followed (default: none).",
        "gripper_field": "The gripper's observed field (default: gripper).",
    }
    examples = (
        "solarian analyze-episode session=<folder> episode=2 arm=left_arm",
        "solarian analyze-episode session=<folder> arm=left_arm gripper=left_gripper",
    )

    def handle(self, cfg) -> None:
        from solarian.cli.commands.analyze_policy import write_report

        session, arm = OmegaConf.select(cfg, "session"), OmegaConf.select(cfg, "arm")
        if not session or not arm:
            raise SystemExit("Name the session and the arm: solarian analyze-episode session=<folder> arm=<module>")
        path = Path(str(session)).expanduser().resolve()
        if not path.exists():
            raise SystemExit(f"No session at {path}.")
        episode = int(OmegaConf.select(cfg, "episode") or 0)
        name = path.name.removesuffix(".solarian.zip")
        gripper = OmegaConf.select(cfg, "gripper")
        run = Run(skill=f"{name} episode {episode}", arm=str(arm), gripper=str(gripper) if gripper else None,
                  gripper_field=str(OmegaConf.select(cfg, "gripper_field") or "gripper"))
        run.episodes = [EpisodeRef("trial", path.name, episode, trial=episode)]
        out_dir = Path("reports") / "analyze-episode" / f"{name}_{episode}"
        run.save(out_dir)
        write_report(out_dir, path.parent, run.arm)
