"""Markdown and self-contained HTML reports for a completed analysis."""

from __future__ import annotations

import html
from pathlib import Path

import pandas as pd

from training_load_dashboard.pipeline import Analysis


FIGURE_SPECS: tuple[tuple[str, str], ...] = (
    ("daily_load.png", "Daily sRPE (bars) with Edwards and Banister TRIMP overlays."),
    ("acute_chronic.png", "7-day and 28-day rolling means next to EWMA acute and chronic load."),
    ("acwr.png", "Coupled ACWR, uncoupled ACWR, and the EWMA ratio. Cited 0.8–1.5 bands are not gold-standard thresholds."),
    ("monotony_strain.png", "Foster weekly monotony (mean/SD) and strain (monotony × weekly load)."),
    ("banister_ff.png", "Banister fitness–fatigue impulse–response on daily sRPE (τ1=45 d, τ2=15 d, k1=1, k2=2)."),
    ("recovery.png", "Synthetic resting HR, rMSSD, sleep, and wellness. Demonstration covariates only."),
)


def write_tables(analysis: Analysis, output_dir: Path) -> dict[str, Path]:
    """Write session, daily, weekly, and summary CSV/Markdown tables."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    sessions_path = output_dir / "synthetic_sessions.csv"
    daily_path = output_dir / "daily_metrics.csv"
    weekly_path = output_dir / "weekly_monotony.csv"
    profile_path = output_dir / "synthetic_profile.csv"
    recovery_cols = [c for c in ("date", "rhr_bpm", "rmssd_ms", "sleep_h", "wellness", "data_source") if c in analysis.daily.columns]
    recovery_path = output_dir / "synthetic_recovery.csv"
    analysis.sessions.to_csv(sessions_path, index=False)
    analysis.daily.to_csv(daily_path, index=False)
    analysis.weekly.to_csv(weekly_path, index=False)
    analysis.profile.to_csv(profile_path, index=False)
    analysis.daily.loc[:, recovery_cols].to_csv(recovery_path, index=False)
    paths.update(
        {
            "sessions": sessions_path,
            "daily": daily_path,
            "weekly": weekly_path,
            "profile": profile_path,
            "recovery": recovery_path,
        }
    )
    md_path = output_dir / "summary.md"
    md_path.write_text(render_markdown(analysis), encoding="utf-8")
    paths["summary_md"] = md_path
    return paths


def write_html(analysis: Analysis, dest: Path, *, figure_dir: Path) -> Path:
    """Write a local HTML dashboard that links to the PNG figures."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(render_html(analysis, figure_dir=figure_dir, html_path=dest), encoding="utf-8")
    return dest


def render_markdown(analysis: Analysis) -> str:
    s = analysis.summary
    weekly = analysis.weekly.copy()
    weekly_fmt = weekly.copy()
    if "week_start" in weekly_fmt.columns:
        weekly_fmt["week_start"] = pd.to_datetime(weekly_fmt["week_start"]).dt.strftime("%Y-%m-%d")
    for col in ("weekly_load", "daily_mean", "daily_std", "monotony", "strain"):
        if col in weekly_fmt.columns:
            weekly_fmt[col] = weekly_fmt[col].map(lambda x: "" if pd.isna(x) else f"{float(x):.2f}")
    table = _markdown_table(weekly_fmt)
    return f"""# Training-load dashboard — demo summary

**Data source: synthetic demonstration diary. Not recordings from a real athlete.**

Period: {s['start']} to {s['end']} ({s['n_days']} days, {s['n_weeks']} weeks).
Sessions: {s['n_sessions']}. Rest days (zero sRPE): {s['n_rest_days']}.

## Totals and weekly load

- Total sRPE: {_num(s['total_srpe'], 1)} AU
- Total Edwards TRIMP: {_num(s['total_edwards_trimp'], 1)}
- Total Banister TRIMP: {_num(s['total_banister_trimp'], 1)}
- Mean weekly sRPE: {_num(s['mean_weekly_srpe'], 1)} AU

## Load ratios (sRPE)

Coupled ACWR is shown for comparison only; it is not a gold standard. See the README for the coupling and threshold controversy.

- Peak coupled ACWR: {_num(s['peak_coupled_acwr'], 3)} on {s['peak_coupled_acwr_date']}
- Peak uncoupled ACWR: {_num(s['peak_uncoupled_acwr'], 3)} on {s['peak_uncoupled_acwr_date']}
- Peak EWMA ratio: {_num(s['peak_ewma_acwr'], 3)} on {s['peak_ewma_acwr_date']}
- Peak EWMA ratio after 28 days: {_num(s['peak_ewma_acwr_post28'], 3)} on {s['peak_ewma_acwr_post28_date']}

## Foster monotony and strain

- Peak monotony: {_num(s['peak_monotony'], 3)} (week starting {s['peak_monotony_week']})
- Peak strain: {_num(s['peak_strain'], 1)} (week starting {s['peak_strain_week']})

## Banister fitness–fatigue (daily sRPE; τ1=45 d, τ2=15 d, k1=1, k2=2)

- Peak fitness: {_num(s['max_fitness_srpe'], 1)} on {s['max_fitness_srpe_date']}
- Lowest status: {_num(s['min_status_srpe'], 1)} on {s['min_status_srpe_date']}
- Highest status: {_num(s['max_status_srpe'], 1)} on {s['max_status_srpe_date']}

## Recovery covariates (synthetic)

- Mean resting HR: {_num(s['mean_rhr'], 1)} bpm
- Mean rMSSD: {_num(s['mean_rmssd'], 1)} ms
- Mean sleep: {_num(s['mean_sleep_h'], 2)} h
- Mean wellness: {_num(s['mean_wellness'], 2)}

These series were generated to co-vary with recent load. They are not a clinical assessment.

## Weekly table

{table}
"""


def render_html(analysis: Analysis, *, figure_dir: Path, html_path: Path) -> str:
    s = analysis.summary
    rel = _relative(figure_dir, html_path.parent)
    figures = []
    for name, caption in FIGURE_SPECS:
        src = f"{rel}/{name}" if rel != "." else name
        figures.append(
            f'<figure><img src="{html.escape(src)}" alt="{html.escape(caption)}">'
            f"<figcaption>{html.escape(caption)}</figcaption></figure>"
        )
    figure_html = "\n".join(figures)
    weekly = analysis.weekly.copy()
    weekly["week_start"] = pd.to_datetime(weekly["week_start"]).dt.strftime("%Y-%m-%d")
    table = _html_table(weekly)
    cards = [
        (_num(s["total_srpe"], 1), "Total sRPE (AU)"),
        (_num(s["mean_weekly_srpe"], 1), "Mean weekly sRPE"),
        (_num(s["peak_coupled_acwr"], 3), f"Peak coupled ACWR ({s['peak_coupled_acwr_date']})"),
        (_num(s["peak_ewma_acwr"], 3), f"Peak EWMA ratio ({s['peak_ewma_acwr_date']})"),
        (_num(s["peak_monotony"], 3), f"Peak monotony ({s['peak_monotony_week']})"),
        (_num(s["min_status_srpe"], 1), f"Lowest Banister status ({s['min_status_srpe_date']})"),
    ]
    card_html = "\n".join(
        f'<div class="card"><div class="value">{html.escape(val)}</div>'
        f'<div class="label">{html.escape(label)}</div></div>'
        for val, label in cards
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Training-load dashboard (synthetic demo)</title>
  <style>
    :root {{
      --fg: #1b1f23;
      --muted: #4b5563;
      --line: #e5e7eb;
      --bg: #f7f5f0;
      --card: #ffffff;
      --accent: #0072B2;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: "DejaVu Sans", "Segoe UI", system-ui, sans-serif;
      color: var(--fg);
      background: var(--bg);
      line-height: 1.5;
    }}
    header {{
      background: #16324f;
      color: #fff;
      padding: 1.6rem 1.4rem 1.4rem;
    }}
    header p {{ margin: 0.35rem 0 0; color: #dbeafe; max-width: 52rem; }}
    main {{ max-width: 1100px; margin: 0 auto; padding: 1.4rem; }}
    .banner {{
      background: #fde68a;
      color: #78350f;
      border-radius: 8px;
      padding: 0.75rem 1rem;
      margin: 0 0 1.2rem;
      font-weight: 600;
    }}
    .cards {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
      gap: 0.75rem;
      margin-bottom: 1.4rem;
    }}
    .card {{
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: 10px;
      padding: 0.85rem 0.9rem;
    }}
    .card .value {{ font-size: 1.35rem; font-weight: 700; color: var(--accent); }}
    .card .label {{ font-size: 0.82rem; color: var(--muted); }}
    figure {{
      margin: 0 0 1.4rem;
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: 10px;
      padding: 0.6rem 0.6rem 0.8rem;
    }}
    figure img {{ width: 100%; height: auto; display: block; }}
    figcaption {{ color: var(--muted); font-size: 0.88rem; padding: 0.45rem 0.3rem 0; }}
    h2 {{ font-size: 1.15rem; margin: 1.6rem 0 0.6rem; }}
    table {{
      width: 100%;
      border-collapse: collapse;
      background: var(--card);
      font-size: 0.9rem;
    }}
    th, td {{ border: 1px solid var(--line); padding: 0.4rem 0.5rem; text-align: right; }}
    th:first-child, td:first-child {{ text-align: left; }}
    th {{ background: #eef3f8; }}
    footer {{ color: var(--muted); font-size: 0.85rem; margin-top: 1.5rem; }}
  </style>
</head>
<body>
  <header>
    <h1>Training-load dashboard</h1>
    <p>Period {html.escape(str(s['start']))}–{html.escape(str(s['end']))}:
       {s['n_days']} days, {s['n_sessions']} sessions, {s['n_rest_days']} rest days.
       Local static report; no server required.</p>
  </header>
  <main>
    <div class="banner">Demonstration data (synthetic). Not recordings from a real athlete.</div>
    <div class="cards">
      {card_html}
    </div>
    {figure_html}
    <h2>Weekly monotony and strain</h2>
    {table}
    <footer>
      Coupled ACWR is included for comparison and is not treated as a gold standard.
      Recovery series are synthetic covariates, not a clinical assessment.
      Banister status uses τ_fitness=45 d, τ_fatigue=15 d, k1=1, k2=2 on daily sRPE.
    </footer>
  </main>
</body>
</html>
"""


def _relative(figure_dir: Path, html_dir: Path) -> str:
    try:
        return Path(os_rel(figure_dir, html_dir)).as_posix()
    except ValueError:
        return Path(figure_dir).resolve().as_posix()


def os_rel(target: Path, start: Path) -> str:
    import os

    return os.path.relpath(Path(target).resolve(), start=Path(start).resolve())


def _num(value: object, digits: int) -> str:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return "—"
    if pd.isna(x):
        return "—"
    return f"{x:.{digits}f}"


def _markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_No weekly rows._"
    cols = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in frame.columns) + " |")
    return "\n".join(lines)


def _html_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "<p>No weekly rows.</p>"
    fmt_cols = {"weekly_load", "daily_mean", "daily_std", "monotony", "strain"}
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in frame.columns)
    body_rows = []
    for _, row in frame.iterrows():
        cells = []
        for col in frame.columns:
            val = row[col]
            if col in fmt_cols and pd.notna(val):
                text = f"{float(val):.2f}"
            else:
                text = "" if pd.isna(val) else str(val)
            cells.append(f"<td>{html.escape(text)}</td>")
        body_rows.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body_rows)}</tbody></table>"
