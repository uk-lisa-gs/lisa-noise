from __future__ import annotations
import argparse
from pathlib import Path

from lisa_noise.config import load_config
from lisa_noise.diagnostics.verify import verify_segment, plot_verification


def _resolve_paths(args: argparse.Namespace, parser: argparse.ArgumentParser):
    """Derive the result file and data file from args (+ optional config)."""
    result, data = args.result, args.data
    if args.config is not None:
        general = load_config(args.config)["general"]
        result = result or general["output_directory"]
        data = data or general["input_file"]

    if result is None:
        parser.error("--result is required (or supply --config to derive it).")
    if data is None:
        parser.error("--data is required (or supply --config to derive it).")

    result = Path(result)
    if result.is_dir():
        if args.segment is None:
            parser.error("--segment N is required when --result is a directory.")
        result = result / f"segment_{args.segment}.h5"
    return str(result), str(data)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="lisa-noise-verify",
        description="Verify noise inference output for one segment.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        metavar="CONFIG.yaml",
        help="Pipeline config; derives --result and --data when they are omitted.",
    )
    parser.add_argument(
        "--result",
        metavar="DIR_OR_FILE",
        help="Results directory (needs --segment) or a single segment HDF5.",
    )
    parser.add_argument(
        "--data",
        metavar="PROCESSED.h5",
        help="Processed segment data HDF5 (MojitoProcessor output).",
    )
    parser.add_argument(
        "--segment",
        type=int,
        metavar="N",
        help="Segment index; required when --result is a directory.",
    )
    parser.add_argument(
        "--output",
        metavar="PLOT.png",
        help="Path for the saved figure. Defaults to "
        "'<result_dir>/segment_<N>_verification.png'.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Also display the figure interactively after saving.",
    )
    args = parser.parse_args()

    result_file, data_file = _resolve_paths(args, parser)

    v = verify_segment(result_file, data_file)
    print(f"Segment:      {v.segment_idx}")
    print(f"Science band: {v.science_band[0]:.2e} – {v.science_band[1]:.2e} Hz")
    print(f"Science bins: {len(v.freq)}")

    fig = plot_verification(v)
    output = args.output or str(
        Path(result_file).parent / f"segment_{v.segment_idx}_verification.png"
    )
    fig.savefig(output, dpi=150, bbox_inches="tight")
    print(f"Saved → {output}")
    if args.show:
        import matplotlib.pyplot as plt

        plt.show()


if __name__ == "__main__":
    main()
