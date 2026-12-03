"""Publication-style figures for the local training-load dashboard."""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib
import pandas as pd

# These modules only write PNG files. Use a non-interactive backend unless
# the caller already chose one (e.g. MPLBACKEND=TkAgg).
if os.environ.get("MPLBACKEND") is None:
    matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.dates import DateFormatter

from training_load_dashboard.pipeline import Analysis
from training_load_dashboard.rolling import CITED_ACWR_HIGH, CITED_ACWR_LOWER, CITED_ACWR_UPPER

COLOR_SRPE = "#0072B2"
COLOR_EDWARDS = "#E69F00"
COLOR_BANISTER = "#009E73"
COLOR_ACUTE = "#0072B2"
COLOR_CHRONIC = "#D55E00"
COLOR_EWMA = "#009E73"
COLOR_COUPLED = "#0072B2"
COLOR_UNCOUPLED = "#CC79A7"
COLOR_FITNESS = "#0072B2"
COLOR_FATIGUE = "#D55E00"
COLOR_STATUS = "#009E73"
COLOR_RHR = "#D55E00"
COLOR_HRV = "#0072B2"
COLOR_SLEEP = "#56B4E9"
COLOR_WELLNESS = "#009E73"
REST_COLOR = "#EEEEEE"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "figure.dpi": 120,
            "savefig.dpi": 200,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def write_all_figures(analysis: Analysis, figure_dir: Path) -> list[Path]:
    """Write the six dashboard figures and return their paths."""
    figure_dir = Path(figure_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)
    writers = [
        ("daily_load.png", plot_daily_load),
        ("acute_chronic.png", plot_acute_chronic),
        ("acwr.png", plot_acwr),
        ("monotony_strain.png", plot_monotony_strain),
        ("banister_ff.png", plot_banister),
        ("recovery.png", plot_recovery),
    ]
    paths = []
    for name, fn in writers:
        dest = figure_dir / name
        fn(analysis, dest)
        paths.append(dest)
    return paths


def plot_daily_load(analysis: Analysis, dest: Path) -> Path:
    """Daily sRPE bars with Edwards and Banister TRIMP overlays."""
    _apply_style()
    daily = analysis.daily
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    ax.bar(daily["date"], daily["srpe"], width=0.9, color=COLOR_SRPE, alpha=0.85, label="sRPE (AU)")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(
        daily["date"],
        daily["edwards_trimp"],
        color=COLOR_EDWARDS,
        lw=1.6,
        label="Edwards TRIMP",
    )
    ax2.plot(
        daily["date"],
        daily["banister_trimp"],
        color=COLOR_BANISTER,
        lw=1.6,
        label="Banister TRIMP",
    )
    if daily["edwards_trimp"].notna().any() or daily["banister_trimp"].notna().any():
        ax2.set_ylabel("TRIMP")
        legend_axes = (ax, ax2)
    else:
        ax2.set_visible(False)
        legend_axes = (ax,)
    _shade_deloads(ax, daily)
    ax.set_ylabel("sRPE (AU)")
    ax.set_title("Daily training load (synthetic demonstration diary)")
    handles, labels = [], []
    for axis in legend_axes:
        h, lab = axis.get_legend_handles_labels()
        handles.extend(h)
        labels.extend(lab)
    ax.legend(handles, labels, loc="upper left", frameon=False, ncol=3)
    _format_dates(ax)
    fig.tight_layout()
    return _save(fig, dest)


def plot_acute_chronic(analysis: Analysis, dest: Path) -> Path:
    """Rolling and EWMA acute/chronic sRPE means."""
    _apply_style()
    daily = analysis.daily
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    ax.plot(daily["date"], daily["acute_7"], color=COLOR_ACUTE, lw=1.8, label="Acute (7-day mean)")
    ax.plot(daily["date"], daily["chronic_28"], color=COLOR_CHRONIC, lw=1.8, label="Chronic (28-day mean)")
    ax.plot(
        daily["date"],
        daily["ewma_acute_7"],
        color=COLOR_ACUTE,
        lw=1.4,
        ls="--",
        label="EWMA acute (λ=2/8)",
    )
    ax.plot(
        daily["date"],
        daily["ewma_chronic_28"],
        color=COLOR_CHRONIC,
        lw=1.4,
        ls="--",
        label="EWMA chronic (λ=2/29)",
    )
    _shade_deloads(ax, daily)
    ax.set_ylabel("sRPE (AU / day)")
    ax.set_title("Acute and chronic load: rolling means vs EWMA")
    ax.legend(loc="upper left", frameon=False, ncol=2)
    _format_dates(ax)
    fig.tight_layout()
    return _save(fig, dest)


def plot_acwr(analysis: Analysis, dest: Path) -> Path:
    """Coupled, uncoupled, and EWMA load ratios, with cited bands as controversy context."""
    _apply_style()
    daily = analysis.daily
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    ax.axhspan(CITED_ACWR_LOWER, CITED_ACWR_UPPER, color="#009E73", alpha=0.10, zorder=0)
    ax.axhline(CITED_ACWR_HIGH, color="#D55E00", ls=":", lw=1.2, zorder=1)
    ax.plot(daily["date"], daily["coupled_acwr"], color=COLOR_COUPLED, lw=1.8, label="Coupled ACWR")
    ax.plot(
        daily["date"],
        daily["uncoupled_acwr"],
        color=COLOR_UNCOUPLED,
        lw=1.6,
        label="Uncoupled ACWR",
    )
    ax.plot(daily["date"], daily["ewma_acwr"], color=COLOR_EWMA, lw=1.8, label="EWMA ratio")
    ax.text(
        0.99,
        0.04,
        "Shaded 0.8–1.3 and dotted 1.5 line are commonly cited bands,\n"
        "not validated injury thresholds. See README.",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        color="#333333",
    )
    _shade_deloads(ax, daily)
    ax.set_ylabel("Acute / chronic ratio")
    ax.set_title("Load ratios (sRPE). Coupled ACWR is not a gold standard.")
    ax.legend(loc="upper left", frameon=False, ncol=3)
    _format_dates(ax)
    fig.tight_layout()
    return _save(fig, dest)


def plot_monotony_strain(analysis: Analysis, dest: Path) -> Path:
    """Weekly Foster monotony and strain."""
    _apply_style()
    weekly = analysis.weekly.copy()
    fig, ax1 = plt.subplots(figsize=(10.5, 4.2))
    x = weekly["week_start"]
    width = 4.0
    ax1.bar(
        x,
        weekly["weekly_load"],
        width=width,
        color=COLOR_SRPE,
        alpha=0.35,
        label="Weekly sRPE",
        zorder=1,
    )
    ax1.set_ylabel("Weekly sRPE (AU)")
    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x, weekly["monotony"], color=COLOR_EDWARDS, marker="o", lw=1.8, label="Monotony")
    ax2.plot(x, weekly["strain"] / 1000.0, color=COLOR_FATIGUE, marker="s", lw=1.8, label="Strain / 1000")
    ax2.set_ylabel("Monotony  ·  strain / 1000")
    ax1.set_title("Foster monotony and strain (calendar weeks, rest days as 0)")
    _format_dates(ax1)
    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, loc="upper left", frameon=False, ncol=3)
    fig.tight_layout()
    return _save(fig, dest)


def plot_banister(analysis: Analysis, dest: Path) -> Path:
    """Fitness, fatigue, and status from daily sRPE impulses."""
    _apply_style()
    daily = analysis.daily
    ff = analysis.banister_srpe
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    ax.fill_between(
        daily["date"],
        0.0,
        daily["srpe"],
        color=COLOR_SRPE,
        alpha=0.18,
        label="Daily sRPE",
        zorder=1,
    )
    ax.plot(daily["date"], ff.fitness, color=COLOR_FITNESS, lw=1.8, label="Fitness (τ=45 d)")
    ax.plot(daily["date"], ff.fatigue, color=COLOR_FATIGUE, lw=1.8, label="Fatigue (τ=15 d)")
    ax.plot(
        daily["date"],
        ff.status,
        color=COLOR_STATUS,
        lw=2.0,
        label="Status (1·fitness − 2·fatigue)",
    )
    ax.axhline(0.0, color="#888888", lw=0.8)
    _shade_deloads(ax, daily)
    ax.set_ylabel("Impulse–response units (sRPE)")
    ax.set_title("Banister fitness–fatigue model on daily sRPE")
    ax.legend(loc="upper left", frameon=False, ncol=2)
    _format_dates(ax)
    fig.tight_layout()
    return _save(fig, dest)


def plot_recovery(analysis: Analysis, dest: Path) -> Path:
    """Resting HR, rMSSD, sleep, and wellness, when those columns exist."""
    _apply_style()
    daily = analysis.daily
    series = [
        (col, label, color)
        for col, label, color in (
            ("rhr_bpm", "Resting HR (bpm)", COLOR_RHR),
            ("rmssd_ms", "rMSSD (ms)", COLOR_HRV),
            ("sleep_h", "Sleep (hours)", COLOR_SLEEP),
            ("wellness", "Wellness (1–10)", COLOR_WELLNESS),
        )
        if col in daily.columns and daily[col].notna().any()
    ]
    if not series:
        fig, ax = plt.subplots(figsize=(10.5, 3.2))
        ax.set_axis_off()
        ax.set_title("No recovery covariates were provided in the daily diary.")
        fig.tight_layout()
        return _save(fig, dest)
    fig, axes = plt.subplots(len(series), 1, figsize=(10.5, 1.85 * len(series) + 0.6), sharex=True)
    if len(series) == 1:
        axes = [axes]
    for ax, (col, ylabel, color) in zip(axes, series):
        ax.plot(daily["date"], daily[col], color=color, lw=1.5)
        ax.set_ylabel(ylabel)
        _shade_deloads(ax, daily)
        _format_dates(ax)
    axes[0].set_title(
        "Recovery covariates. In the bundled demo these series are synthetic and co-vary with load by construction, not as a clinical score."
    )
    fig.tight_layout()
    return _save(fig, dest)


def _shade_deloads(ax, daily: pd.DataFrame) -> None:
    """Shade calendar weeks whose sRPE is below 80% of the preceding week."""
    load = daily.set_index("date")["srpe"]
    monday = load.index - pd.to_timedelta(load.index.day_of_week, unit="D")
    week_sum = load.groupby(monday).sum()
    if week_sum.empty:
        return
    previous = None
    for start, total in week_sum.items():
        is_deload = previous is not None and previous > 0 and float(total) < 0.80 * float(previous)
        previous = float(total)
        if is_deload:
            end = pd.Timestamp(start) + pd.Timedelta(days=6)
            ax.axvspan(pd.Timestamp(start), end, color=REST_COLOR, zorder=0, lw=0)


def _format_dates(ax) -> None:
    ax.xaxis.set_major_formatter(DateFormatter("%b %d"))
    for label in ax.get_xticklabels():
        label.set_rotation(0)
        label.set_ha("center")


def _save(fig, dest: Path) -> Path:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, bbox_inches="tight")
    plt.close(fig)
    return dest
