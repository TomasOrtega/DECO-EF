"""Command-line entrypoints for DECO experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .core.config import infer_run_index, load_runs
from .launch.launcher import launch_runs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="deco-exp")
    sub = parser.add_subparsers(dest="command", required=True)

    expand = sub.add_parser("expand", help="Print expanded run specs.")
    expand.add_argument("--config", required=True)
    expand.add_argument("--run-index", type=int, default=None)

    run_one = sub.add_parser("run-one", help="Run one expanded config index.")
    run_one.add_argument("--config", required=True)
    run_one.add_argument("--run-index", type=int, required=True)
    run_one.add_argument("--device", default=None)

    launch = sub.add_parser("launch", help="Launch all independent runs.")
    launch.add_argument("--config", required=True)
    launch.add_argument("--run-index", type=int, default=None)
    launch.add_argument("--max-workers", type=int, default=None)
    launch.add_argument("--no-resume", action="store_true")
    launch.add_argument("--manifest", default=None)
    launch.add_argument("--module", default="deco_experiments.cli")
    launch.add_argument("--force-cpu", action="store_true")
    launch.add_argument("--dry-run", action="store_true")
    launch.add_argument(
        "--command",
        dest="runner_command",
        nargs="+",
        help="custom command tokens; may use {config}, {output_dir}, {device}, {seed}",
    )

    aggregate = sub.add_parser("aggregate", help="Aggregate completed run summaries.")
    aggregate.add_argument("paths", nargs="+")
    aggregate.add_argument("--output", required=True)

    validate = sub.add_parser("validate", help="Validate standard output files for completed runs.")
    validate.add_argument("paths", nargs="+")

    plot = sub.add_parser("plot", help="Plot from saved results.")
    plot.add_argument("paths", nargs="+")
    plot.add_argument("--output-dir", required=True)
    plot.add_argument("--kind", default="loss_bits")

    smoke = sub.add_parser("smoke", help="Run the tiny CPU smoke experiment.")
    smoke.add_argument("--output-dir", default="outputs/smoke")

    download = sub.add_parser("download-libsvm", help="Download registered LIBSVM regression datasets.")
    download.add_argument("names", nargs="+")
    download.add_argument("--cache-dir", default="data/libsvm")
    download.add_argument("--force", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "expand":
        specs = [spec.to_dict() for spec in load_runs(args.config, run_index=infer_run_index(args.run_index))]
        print(json.dumps(specs, indent=2, sort_keys=True))
        return 0
    if args.command == "run-one":
        from .runners.online import run_spec

        spec = load_runs(args.config, run_index=args.run_index)[0]
        run_spec(spec, device=args.device)
        return 0
    if args.command == "launch":
        return launch_runs(
            args.config,
            run_index=args.run_index,
            max_workers=args.max_workers,
            resume=not args.no_resume,
            manifest_path=args.manifest,
            module=args.module,
            force_cpu=args.force_cpu,
            dry_run=args.dry_run,
            command=args.runner_command,
        )
    if args.command == "aggregate":
        from .io.results import aggregate_summaries

        aggregate_summaries(args.paths, args.output)
        return 0
    if args.command == "validate":
        from .io.results import validate_run_outputs

        failures = 0
        reports = []
        for raw in args.paths:
            path = Path(raw)
            if path.is_dir():
                candidates = path.rglob("summary.json")
            elif path.name == "summary.json":
                candidates = [path]
            else:
                candidates = [path / "summary.json"]
            for summary_path in candidates:
                report = validate_run_outputs(summary_path.parent)
                reports.append(report)
                failures += 0 if report["ok"] else 1
        print(json.dumps(reports, indent=2, sort_keys=True))
        return failures
    if args.command == "plot":
        from .io.plotting import plot_from_results

        plot_from_results(args.paths, Path(args.output_dir), kind=args.kind)
        return 0
    if args.command == "smoke":
        from .runners.online import run_smoke

        run_smoke(Path(args.output_dir))
        return 0
    if args.command == "download-libsvm":
        from .data import download_libsvm_dataset

        paths = [str(download_libsvm_dataset(name, cache_dir=args.cache_dir, force=args.force)) for name in args.names]
        print(json.dumps(paths, indent=2))
        return 0
    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main(sys.argv[1:]))
