"""Command-line interface for the offline demo and CSV-based compute path."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from training_load_dashboard import __version__
from training_load_dashboard.pipeline import analyse
from training_load_dashboard.plots import write_all_figures
from training_load_dashboard.report import write_html, write_tables
from training_load_dashboard.synthetic import demo_bundle


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="training-load-dashboard",
        description=(
            "Compute session load, acute/chronic ratios, Foster monotony and "
            "strain, and a Banister fitness–fatigue series, then write a local "
            "static dashboard."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"training-load-dashboard {__version__}",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser(
        "demo",
        help="Run the bundled 16-week synthetic diary (no download) and write figures plus a report.",
    )
    _add_output_args(p_demo)

    p_compute = sub.add_parser(
        "compute",
        help="Compute the dashboard from session, recovery, and profile CSV files.",
    )
    p_compute.add_argument("--sessions", type=Path, required=True, help="Session diary CSV.")
    p_compute.add_argument("--daily", type=Path, required=True, help="Daily recovery CSV.")
    p_compute.add_argument("--profile", type=Path, required=True, help="Athlete profile CSV (one row).")
    _add_output_args(p_compute)

    args = parser.parse_args(argv)

    if args.command == "demo":
        bundle = demo_bundle()
        print("Synthetic demonstration diary (MIT-licensed, not a recording of a person).")
        return _run(
            bundle.sessions,
            bundle.daily,
            bundle.profile,
            output_dir=args.output_dir,
            figure_dir=args.figure_dir,
        )

    if args.command == "compute":
        sessions = pd.read_csv(args.sessions)
        daily = pd.read_csv(args.daily)
        profile = pd.read_csv(args.profile)
        return _run(
            sessions,
            daily,
            profile,
            output_dir=args.output_dir,
            figure_dir=args.figure_dir,
        )

    parser.print_help()
    return 1


def _add_output_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="Directory for CSV / Markdown tables and dashboard.html (default: ./results).",
    )
    parser.add_argument(
        "--figure-dir",
        type=Path,
        default=Path("figures"),
        help="Directory for PNG figures (default: ./figures).",
    )


def _run(
    sessions: pd.DataFrame,
    daily: pd.DataFrame,
    profile: pd.DataFrame,
    *,
    output_dir: Path,
    figure_dir: Path,
) -> int:
    analysis = analyse(sessions, daily, profile)
    table_paths = write_tables(analysis, output_dir)
    figure_paths = write_all_figures(analysis, figure_dir)
    html_path = write_html(analysis, Path(output_dir) / "dashboard.html", figure_dir=figure_dir)
    s = analysis.summary
    print(
        f"Period {s['start']} to {s['end']}: "
        f"{s['n_days']} days, {s['n_sessions']} sessions, {s['n_rest_days']} rest days."
    )
    print(
        f"Total sRPE={s['total_srpe']:.1f} AU, "
        f"Edwards TRIMP={s['total_edwards_trimp']:.1f}, "
        f"Banister TRIMP={s['total_banister_trimp']:.1f}."
    )
    print(
        f"Mean weekly sRPE={s['mean_weekly_srpe']:.1f} AU. "
        f"Peak coupled ACWR={s['peak_coupled_acwr']:.3f} on {s['peak_coupled_acwr_date']}; "
        f"peak EWMA ratio={s['peak_ewma_acwr']:.3f} on {s['peak_ewma_acwr_date']} "
        f"(after 28 days: {s['peak_ewma_acwr_post28']:.3f} on {s['peak_ewma_acwr_post28_date']})."
    )
    print(
        f"Peak monotony={s['peak_monotony']:.3f} (week {s['peak_monotony_week']}), "
        f"peak strain={s['peak_strain']:.1f} (week {s['peak_strain_week']})."
    )
    print(
        f"Banister status on sRPE: min={s['min_status_srpe']:.1f} on {s['min_status_srpe_date']}, "
        f"max={s['max_status_srpe']:.1f} on {s['max_status_srpe_date']}; "
        f"peak fitness={s['max_fitness_srpe']:.1f} on {s['max_fitness_srpe_date']}."
    )
    print(f"Wrote {html_path}")
    print(f"Wrote {table_paths['summary_md']}")
    for path in figure_paths:
        print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
