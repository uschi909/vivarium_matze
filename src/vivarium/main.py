from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from .archive_analysis import format_archive_analysis
from .config import POLICIES, SimulationConfig, policy_by_name
from .feedback import (
    DEFAULT_ROUND_RATING,
    LiveControlProfile,
    RoundRatingLog,
    apply_live_controls,
    format_controls,
    parse_controls,
    parse_round_rating,
    prompt_for_round_rating,
)
from .metrics import format_metrics
from .persistence import GenomeArchive
from .runlog import RunLogger
from .simulation import Simulation
from .training import reset_training_files

DEFAULT_AGENT_ARCHIVE = Path("data/genomes/best.jsonl")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the Vivarium prototype.")
    parser.add_argument("--headless", action="store_true", help="Run without the pygame renderer.")
    parser.add_argument("--rounds", type=int, default=3, help="Number of rounds for headless mode.")
    parser.add_argument("--ticks", type=int, default=None, help="Ticks per round.")
    parser.add_argument("--profile", choices=sorted(POLICIES), default="balanced", help="Single-player policy profile.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed.")
    parser.add_argument("--population", type=int, default=None, help="Population size.")
    parser.add_argument("--width", type=int, default=None, help="World width.")
    parser.add_argument("--height", type=int, default=None, help="World height.")
    parser.add_argument("--log-dir", type=Path, default=None, help="Write headless round metrics as JSONL.")
    parser.add_argument("--agent-archive", type=Path, default=None, help="Persistent best-agent archive.")
    parser.add_argument("--no-agent-persistence", action="store_true", help="Disable loading and saving best agents.")
    parser.add_argument("--control-profile", type=Path, default=Path("data/preferences/live_controls.json"), help="Persistent live-control slider state.")
    parser.add_argument("--no-control-persistence", action="store_true", help="Disable loading and saving live-control sliders.")
    parser.add_argument("--controls", default=None, help="Initial live controls, e.g. survival=4,exploration=2,settlement=5,social=3,innovation=4.")
    parser.add_argument("--rating-log", type=Path, default=Path("data/ratings/rounds.jsonl"), help="Persistent 0-10 round rating log.")
    parser.add_argument("--no-rating-log", action="store_true", help="Disable saving 0-10 round ratings.")
    parser.add_argument("--round-rating", type=float, default=None, help="Fixed 0-10 rating for each headless round. Default is 5.")
    parser.add_argument("--ask-rating", "--ask-ratings", action="store_true", help="Ask for one 0-10 rating after each headless round.")
    parser.add_argument("--reset-training", action="store_true", help="Delete persistent agent, control, and rating data before starting.")
    parser.add_argument("--analyze-archive", action="store_true", help="Analyze the saved genome archive and exit.")
    parser.add_argument("--analysis-top", type=int, default=3, help="Number of top genomes to show in archive analysis.")
    parser.add_argument("--round-analysis", action="store_true", help="Print genome analysis after each saved round.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    base_config = SimulationConfig(seed=args.seed)
    if args.ticks is not None:
        base_config = replace(base_config, round_ticks=args.ticks)
    if args.population is not None:
        base_config = replace(base_config, population_size=args.population)
    if args.width is not None:
        base_config = replace(base_config, width=args.width)
    if args.height is not None:
        base_config = replace(base_config, height=args.height)
    agent_archive = args.agent_archive or DEFAULT_AGENT_ARCHIVE

    if args.reset_training:
        removed = reset_training_files([agent_archive, args.control_profile, args.rating_log])
        if removed:
            print("reset_training: removed " + ", ".join(str(path) for path in removed))
        else:
            print("reset_training: no persisted training files found")

    if args.analyze_archive:
        print(format_archive_analysis(agent_archive, top_n=args.analysis_top))
        return

    base_policy = policy_by_name(args.profile)
    controls = LiveControlProfile.neutral() if args.no_control_persistence else LiveControlProfile.load(args.control_profile)
    if args.controls is not None:
        controls = parse_controls(args.controls)
        if not args.no_control_persistence:
            controls.save(args.control_profile)

    config, policy = apply_live_controls(base_config, base_policy, controls)
    archive = None if args.no_agent_persistence else GenomeArchive(agent_archive)
    rating_log = None if args.no_rating_log else RoundRatingLog(args.rating_log)
    simulation = Simulation(config=config, policy=policy, archive=archive)

    if args.headless:
        logger = RunLogger(args.log_dir, config, policy) if args.log_dir is not None else None
        for _ in range(args.rounds):
            metrics = simulation.run_round()
            if logger is not None:
                logger.write_round(metrics)
            print(format_metrics(metrics))
            if args.round_analysis and not args.no_agent_persistence:
                print(format_archive_analysis(agent_archive, latest_round=metrics.round_index, top_n=args.analysis_top))
            rating = DEFAULT_ROUND_RATING
            source = "default"
            if args.ask_rating:
                rating = prompt_for_round_rating(DEFAULT_ROUND_RATING)
                source = "player"
            elif args.round_rating is not None:
                rating = parse_round_rating(args.round_rating)
                source = "fixed"
            simulation.record_round_rating(metrics.round_index, rating)
            if rating_log is not None:
                rating_log.write(metrics.round_index, rating, policy.name, metrics=metrics, controls=controls, source=source)
        return

    from .renderer import run_pygame

    control_path = None if args.no_control_persistence else args.control_profile
    run_pygame(
        simulation,
        base_config=base_config,
        base_policy=base_policy,
        controls=controls,
        control_path=control_path,
        rating_log=rating_log,
        round_analysis=args.round_analysis and not args.no_agent_persistence,
        analysis_top=args.analysis_top,
    )
if __name__ == "__main__":
    main()
