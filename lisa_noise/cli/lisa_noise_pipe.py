# Licensed under an apache style license -- see LICENSE.md
from __future__ import annotations
import argparse
import os
import sys
from lisa_noise.cli.schedulers import build_condor, build_slurm
from lisa_noise.config import load_config
from lisa_noise.logging import get_logger, setup_logging

_logger = get_logger("cli")


def _run_segment(config_path: str, segment_idx: int) -> None:
    """Run inference for a single segment."""
    from lisa_noise.cli.pipeline import Pipeline

    pipe = Pipeline.from_config(config_path, segment_idx=segment_idx)
    pipe.initialise()
    pipe.run()
    pipe.save()


def cmd_submit(args: argparse.Namespace) -> None:
    """Build DAG and submit files, then optionally submit to the scheduler."""
    config = load_config(args.config)

    n_segments = int(config["general"]["n_segments"])
    _logger.info(f"Found {n_segments} segments.")

    if n_segments == 0:
        sys.exit("No segments found — check your config and data file.")

    os.makedirs(config["general"]["output_directory"], exist_ok=True)

    if args.scheduler == "condor":
        build_condor(config, args.config, n_segments, submit=args.submit)
    elif args.scheduler == "slurm":
        build_slurm(config, args.config, n_segments, submit=args.submit)


def cmd_run(args: argparse.Namespace) -> None:
    """Run one segment or all segments sequentially."""
    if args.segment is not None:
        _run_segment(args.config, args.segment)
        return

    config = load_config(args.config)
    n_segments = int(config["general"]["n_segments"])
    if n_segments == 0:
        sys.exit("No segments found — check your config and data file.")

    os.makedirs(config["general"]["output_directory"], exist_ok=True)
    for segment_idx in range(n_segments):
        _run_segment(args.config, segment_idx)


def cmd_collect(args: argparse.Namespace) -> None:
    """Collect per-segment PSD summaries into a (3, 3, Nf, Nt) array."""
    return None


def main() -> None:
    SCHEDULERS = ["condor", "slurm"]

    parser = argparse.ArgumentParser(
        prog="lisa-noise-pipe",
        description="LISA noise pipeline orchestrator.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Shared verbose flag added to every subparser so it can appear after the
    # subcommand name (e.g. "run --config ... --verbose").
    _verbose = argparse.ArgumentParser(add_help=False)
    _verbose.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        default=False,
        help="Enable pipeline logging (default: silent).",
    )

    # -- submit ----------------------------------------------------------------
    sp = subparsers.add_parser(
        "submit",
        parents=[_verbose],
        help="Build DAG and submit files for the chosen scheduler.",
    )
    sp.add_argument("--config", required=True, metavar="CONFIG.yaml")
    sp.add_argument(
        "--scheduler",
        choices=SCHEDULERS,
        required=True,
        help="Job scheduler backend.",
    )
    sp.add_argument(
        "--submit",
        action="store_true",
        help="Submit the DAG after writing files (default: write files only).",
    )

    # -- run -------------------------------------------------------------------
    rp = subparsers.add_parser(
        "run",
        parents=[_verbose],
        help="Run all segments sequentially, or one segment in worker mode.",
    )
    rp.add_argument("--config", required=True, metavar="CONFIG.yaml")
    rp.add_argument("--segment", type=int, metavar="N")

    # -- collect ---------------------------------------------------------------
    cp = subparsers.add_parser(
        "collect",
        parents=[_verbose],
        help="Aggregate segment outputs into a (3, 3, Nf, Nt) covariance array.",
    )
    cp.add_argument("--config", required=True, metavar="CONFIG.yaml")

    args = parser.parse_args()
    setup_logging(args.verbose)

    dispatch = {
        "submit": cmd_submit,
        "run": cmd_run,
        "collect": cmd_collect,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
