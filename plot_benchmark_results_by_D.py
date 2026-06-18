#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Plot benchmark results from benchmark_ert_vs_qutip_by_D.csv.

This script is intended to be run directly from PyCharm with the Run button.
No command-line arguments are required.

Just set CSV_PATH below and run.
"""

from pathlib import Path
import csv
import math
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# USER SETTINGS
# ============================================================

# Put here the path to your CSV file.
# If this plotting script is in the same project folder as benchmark_results_by_D,
# this default path should work.
CSV_PATH = Path("benchmark_results_by_D") / "benchmark_ert_vs_qutip_by_D.csv"

# If you put the CSV in the same folder as this plotting script, use:
# CSV_PATH = Path("benchmark_ert_vs_qutip_by_D.csv")

# Show figures on screen.
SHOW_FIGURES = True

# Save figures to files as well.
SAVE_FIGURES = False

# Folder where figures will be saved if SAVE_FIGURES = True.
OUTPUT_DIR = Path("benchmark_results_by_D") / "plots"

# Save formats.
SAVE_FORMATS = ("png", "pdf")

# Use logarithmic Y scale for time and error plots.
LOG_Y = True

# Use logarithmic X scale for dimension D.
LOG_X = True

# Error components will be plotted only for these ranks.
# Set to None to plot error components for all available ERT ranks.
COMPONENT_RANKS = None
# Example:
# COMPONENT_RANKS = [4, 8, 16]

# Matplotlib figure size.
FIGSIZE = (9.0, 5.6)

# DPI for saved PNG files.
DPI = 220


# ============================================================
# CSV HELPERS
# ============================================================

def read_csv_rows(csv_path: Path):
    if not csv_path.exists():
        raise FileNotFoundError(
            f"CSV file not found:\n{csv_path.resolve()}\n\n"
            f"Change CSV_PATH at the top of this script."
        )

    with csv_path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise ValueError(f"CSV file is empty: {csv_path}")

    return rows


def as_float(value, default=np.nan):
    try:
        if value is None:
            return default
        if value == "":
            return default
        return float(value)
    except Exception:
        return default


def as_int(value, default=None):
    try:
        if value is None:
            return default
        if value == "":
            return default
        if value == "None":
            return default
        return int(float(value))
    except Exception:
        return default


def is_finite(x):
    return math.isfinite(float(x))


def get_ok_rows(rows):
    return [row for row in rows if row.get("status") == "ok"]


def get_qutip_rows(ok_rows):
    qutip = [row for row in ok_rows if row.get("method") == "QuTiP"]
    qutip.sort(key=lambda r: as_float(r.get("dim_hilbert")))
    return qutip


def get_ert_rows(ok_rows):
    ert = [row for row in ok_rows if row.get("method") == "ERT"]
    ert.sort(key=lambda r: (as_int(r.get("rank"), -1), as_float(r.get("dim_hilbert"))))
    return ert


def get_available_ranks(ok_rows):
    ranks = set()
    for row in ok_rows:
        if row.get("method") != "ERT":
            continue
        rank = as_int(row.get("rank"))
        if rank is not None:
            ranks.add(rank)
    return sorted(ranks)


def rows_for_rank(ok_rows, rank):
    rr = [
        row for row in ok_rows
        if row.get("method") == "ERT" and as_int(row.get("rank")) == rank
    ]
    rr.sort(key=lambda r: as_float(r.get("dim_hilbert")))
    return rr


def extract_xy(rows, x_key, y_key):
    x = []
    y = []

    for row in rows:
        xi = as_float(row.get(x_key))
        yi = as_float(row.get(y_key))

        if is_finite(xi) and is_finite(yi):
            x.append(xi)
            y.append(yi)

    return np.asarray(x, dtype=float), np.asarray(y, dtype=float)


# ============================================================
# PLOTTING HELPERS
# ============================================================

def setup_axes(
    title,
    xlabel,
    ylabel,
    *,
    log_x=False,
    log_y=False,
):
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)

    if log_x:
        plt.xscale("log")

    if log_y:
        plt.yscale("log")

    plt.grid(True, which="both", alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()


def maybe_save_current_figure(name):
    if not SAVE_FIGURES:
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for fmt in SAVE_FORMATS:
        path = OUTPUT_DIR / f"{name}.{fmt}"
        plt.savefig(path, dpi=DPI, bbox_inches="tight")
        print(f"Saved: {path.resolve()}")


# ============================================================
# MAIN PLOTS
# ============================================================

def plot_time_per_step(ok_rows):
    plt.figure(figsize=FIGSIZE)

    qutip = get_qutip_rows(ok_rows)
    if qutip:
        x, y = extract_xy(qutip, "dim_hilbert", "time_per_step_sec")
        if len(x):
            plt.plot(x, y, marker="s", linewidth=2.0, label="QuTiP")

    for rank in get_available_ranks(ok_rows):
        rr = rows_for_rank(ok_rows, rank)
        x, y = extract_xy(rr, "dim_hilbert", "time_per_step_sec")
        if len(x):
            plt.plot(x, y, marker="o", linewidth=1.4, label=f"ERT rank={rank}")

    setup_axes(
        title="",
        xlabel=r"Hilbert-space dimension $D=N_{cav}(2J+1)$",
        ylabel="Median time per output step, s",
        log_x=LOG_X,
        log_y=LOG_Y,
    )
    maybe_save_current_figure("benchmark_time_per_step_by_D")


def plot_total_time(ok_rows):
    plt.figure(figsize=FIGSIZE)

    qutip = get_qutip_rows(ok_rows)
    if qutip:
        x, y = extract_xy(qutip, "dim_hilbert", "total_time_sec")
        if len(x):
            plt.plot(x, y, marker="s", linewidth=2.0, label="QuTiP")

    for rank in get_available_ranks(ok_rows):
        rr = rows_for_rank(ok_rows, rank)
        x, y = extract_xy(rr, "dim_hilbert", "total_time_sec")
        if len(x):
            plt.plot(x, y, marker="o", linewidth=1.4, label=f"ERT rank={rank}")

    setup_axes(
        title="Total runtime",
        xlabel=r"Hilbert-space dimension $D=N_{cav}(2J+1)$",
        ylabel="Total runtime, s",
        log_x=LOG_X,
        log_y=LOG_Y,
    )
    maybe_save_current_figure("benchmark_total_time_by_D")


def plot_relative_error(ok_rows):
    plt.figure(figsize=FIGSIZE)

    for rank in get_available_ranks(ok_rows):
        rr = rows_for_rank(ok_rows, rank)
        x, y = extract_xy(rr, "dim_hilbert", "relative_error_rms")
        if len(x):
            plt.plot(x, y, marker="o", linewidth=1.4, label=f"ERT rank={rank}")

    setup_axes(
        title="",
        xlabel=r"Hilbert-space dimension $D=N_{cav}(2J+1)$",
        ylabel="Integrated relative error, RMS over observables",
        log_x=LOG_X,
        log_y=LOG_Y,
    )
    maybe_save_current_figure("benchmark_relative_error_by_D")


def plot_error_components(ok_rows):
    available_ranks = get_available_ranks(ok_rows)

    if COMPONENT_RANKS is None:
        ranks_to_plot = available_ranks
    else:
        ranks_to_plot = [rank for rank in COMPONENT_RANKS if rank in available_ranks]

    component_keys = [
        ("err_VarX", r"$\mathrm{Var}(X)$"),
        ("err_VarP", r"$\mathrm{Var}(P)$"),
        ("err_n_cav", r"$n_{cav}$"),
        ("err_Jz", r"$J_z$"),
    ]

    for rank in ranks_to_plot:
        rr = rows_for_rank(ok_rows, rank)
        if not rr:
            continue

        plt.figure(figsize=FIGSIZE)

        for key, label in component_keys:
            x, y = extract_xy(rr, "dim_hilbert", key)
            if len(x):
                plt.plot(x, y, marker="o", linewidth=1.4, label=label)

        setup_axes(
            title=f"Error components for ERT rank={rank}",
            xlabel=r"Hilbert-space dimension $D=N_{cav}(2J+1)$",
            ylabel="Integrated relative error",
            log_x=LOG_X,
            log_y=LOG_Y,
        )
        maybe_save_current_figure(f"benchmark_error_components_rank_{rank}_by_D")


def plot_speedup(ok_rows):
    qutip = get_qutip_rows(ok_rows)

    if not qutip:
        print("Speedup plot skipped: no successful QuTiP rows in CSV.")
        return

    qutip_time_by_D = {}
    for row in qutip:
        D = as_float(row.get("dim_hilbert"))
        t = as_float(row.get("time_per_step_sec"))
        if is_finite(D) and is_finite(t) and t > 0:
            qutip_time_by_D[D] = t

    if not qutip_time_by_D:
        print("Speedup plot skipped: no finite QuTiP timings.")
        return

    plt.figure(figsize=FIGSIZE)

    plotted_anything = False

    for rank in get_available_ranks(ok_rows):
        rr = rows_for_rank(ok_rows, rank)

        x = []
        y = []

        for row in rr:
            D = as_float(row.get("dim_hilbert"))
            ert_t = as_float(row.get("time_per_step_sec"))

            if not (is_finite(D) and is_finite(ert_t) and ert_t > 0):
                continue

            if D not in qutip_time_by_D:
                continue

            speedup = qutip_time_by_D[D] / ert_t
            if is_finite(speedup):
                x.append(D)
                y.append(speedup)

        if x:
            plotted_anything = True
            plt.plot(x, y, marker="o", linewidth=1.4, label=f"ERT rank={rank}")

    if not plotted_anything:
        plt.close()
        print("Speedup plot skipped: no matching D values for QuTiP and ERT.")
        return

    plt.axhline(1.0, linestyle="--", linewidth=1.0, label="same speed")

    setup_axes(
        title="Speedup relative to QuTiP",
        xlabel=r"Hilbert-space dimension $D=N_{cav}(2J+1)$",
        ylabel=r"Speedup = $t_{QuTiP} / t_{ERT}$",
        log_x=LOG_X,
        log_y=LOG_Y,
    )
    maybe_save_current_figure("benchmark_speedup_by_D")


def plot_rank_used(ok_rows):
    plt.figure(figsize=FIGSIZE)

    plotted_anything = False

    for rank in get_available_ranks(ok_rows):
        rr = rows_for_rank(ok_rows, rank)

        x, y_max = extract_xy(rr, "dim_hilbert", "rank_used_max")
        _, y_final = extract_xy(rr, "dim_hilbert", "rank_used_final")

        if len(x) and len(y_max):
            plotted_anything = True
            plt.plot(
                x,
                y_max,
                marker="o",
                linewidth=1.4,
                label=f"max used, rank={rank}",
            )

        if len(x) and len(y_final):
            plt.plot(
                x,
                y_final,
                marker="x",
                linewidth=1.0,
                linestyle="--",
                label=f"final used, rank={rank}",
            )

    if not plotted_anything:
        plt.close()
        print("Rank-used plot skipped: no rank_used_max data.")
        return

    setup_axes(
        title="Actual ERT rank used",
        xlabel=r"Hilbert-space dimension $D=N_{cav}(2J+1)$",
        ylabel="Rank used",
        log_x=LOG_X,
        log_y=False,
    )
    maybe_save_current_figure("benchmark_rank_used_by_D")


def print_summary(rows, ok_rows):
    print("\nLoaded CSV:")
    print(CSV_PATH.resolve())

    print("\nRows:")
    print(f"  total rows: {len(rows)}")
    print(f"  ok rows:    {len(ok_rows)}")

    ranks = get_available_ranks(ok_rows)
    print(f"  ERT ranks:  {ranks}")

    qutip = get_qutip_rows(ok_rows)
    print(f"  QuTiP rows: {len(qutip)}")

    dimensions = sorted({
        int(as_float(row.get("dim_hilbert")))
        for row in ok_rows
        if is_finite(as_float(row.get("dim_hilbert")))
    })
    print(f"  D values:   {dimensions}")

    failed_or_skipped = [
        row for row in rows
        if row.get("status") != "ok"
    ]

    if failed_or_skipped:
        print("\nNon-ok rows:")
        for row in failed_or_skipped:
            print(
                f"  method={row.get('method')}, "
                f"D={row.get('dim_hilbert')}, "
                f"rank={row.get('rank')}, "
                f"status={row.get('status')}, "
                f"message={row.get('message')}"
            )


def main():
    rows = read_csv_rows(CSV_PATH)
    ok_rows = get_ok_rows(rows)

    if not ok_rows:
        raise ValueError(
            "No rows with status='ok' found in the CSV. "
            "Check whether the benchmark finished successfully."
        )

    print_summary(rows, ok_rows)

    plot_time_per_step(ok_rows)
    plot_total_time(ok_rows)
    plot_relative_error(ok_rows)
    plot_error_components(ok_rows)
    plot_speedup(ok_rows)
    plot_rank_used(ok_rows)

    if SHOW_FIGURES:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()