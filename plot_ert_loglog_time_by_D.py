#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Plot ERT runtime scaling from benchmark CSV in log-log scale.

Expected input: CSV produced by benchmark_ert_only_physical_grid_by_D.py.
The script reads the CSV, groups points by ERT rank, plots time vs Hilbert
space dimension D, adds a linear fit in log-log scale, and prints fitted slopes.

Default plotted value:
    time_per_physical_step_sec

That is the pure trajectory runtime divided by Nt-1 physical propagation steps.
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt


# =========================
# User settings for PyCharm
# =========================

# You can either edit this path or pass CSV path as the first command-line argument.
CSV_PATH = "benchmark_ert_only_physical_grid_by_D/benchmark_ert_only_physical_grid_by_D.csv"

# Main y-column. For physical-grid benchmark this is usually what you want.
# Other useful options: "trajectory_time_median_sec", "setup_time_median_sec".
Y_COLUMN = "time_per_physical_step_sec"

# Fit range. Leave None to use all available positive points.
FIT_MIN_D: Optional[float] = None
FIT_MAX_D: Optional[float] = None

# If True, each rank's fit is drawn only over its own D range.
DRAW_FIT_LINES = True

# If True, show markers connected by lines for raw benchmark points.
DRAW_DATA_LINES = False


# =========================
# Implementation
# =========================


def _to_float(value: str) -> float:
    try:
        return float(value)
    except Exception:
        return float("nan")


def _to_int(value: str) -> int:
    try:
        return int(float(value))
    except Exception:
        return -1


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def choose_y_column(rows: List[Dict[str, str]], requested: str) -> str:
    if not rows:
        raise ValueError("CSV file is empty")

    columns = set(rows[0].keys())
    if requested in columns:
        return requested

    fallbacks = [
        "time_per_physical_step_sec",
        "time_per_step_sec",
        "total_trajectory_time_sec",
        "trajectory_time_median_sec",
    ]
    for col in fallbacks:
        if col in columns:
            print(f"WARNING: requested Y_COLUMN={requested!r} not found. Using {col!r} instead.")
            return col

    raise ValueError(
        f"Could not find a valid runtime column. Requested {requested!r}. "
        f"Available columns: {sorted(columns)}"
    )


def group_points_by_rank(
    rows: List[Dict[str, str]],
    y_column: str,
    fit_min_D: Optional[float] = None,
    fit_max_D: Optional[float] = None,
) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    grouped: Dict[int, List[Tuple[float, float]]] = {}

    for row in rows:
        status = row.get("status", "ok")
        if status and status.lower() != "ok":
            continue

        D = _to_float(row.get("dim_hilbert", "nan"))
        rank = _to_int(row.get("rank", "-1"))
        y = _to_float(row.get(y_column, "nan"))

        if not (math.isfinite(D) and math.isfinite(y)):
            continue
        if D <= 0.0 or y <= 0.0 or rank <= 0:
            continue
        if fit_min_D is not None and D < fit_min_D:
            continue
        if fit_max_D is not None and D > fit_max_D:
            continue

        grouped.setdefault(rank, []).append((D, y))

    result: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for rank, pts in grouped.items():
        pts = sorted(pts, key=lambda p: p[0])
        D_arr = np.array([p[0] for p in pts], dtype=float)
        y_arr = np.array([p[1] for p in pts], dtype=float)
        result[rank] = (D_arr, y_arr)

    return result


def fit_loglog(D: np.ndarray, y: np.ndarray) -> Tuple[float, float, float, float]:
    """
    Fit y = C * D^alpha.

    Returns:
        alpha, C, intercept_log, r2
    where log(y) = alpha*log(D) + intercept_log and C=exp(intercept_log).
    """
    if D.size < 2:
        return float("nan"), float("nan"), float("nan"), float("nan")

    lx = np.log(D)
    ly = np.log(y)
    alpha, intercept = np.polyfit(lx, ly, 1)
    ly_fit = alpha * lx + intercept

    ss_res = float(np.sum((ly - ly_fit) ** 2))
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else float("nan")
    C = float(np.exp(intercept))

    return float(alpha), C, float(intercept), float(r2)


def print_slope_table(grouped: Dict[int, Tuple[np.ndarray, np.ndarray]], y_column: str) -> None:
    print("\n=== Log-log fit: y = C * D^alpha ===")
    print(f"Y column: {y_column}")
    print("-" * 94)
    print(f"{'rank':>6} | {'points':>6} | {'D_min':>10} | {'D_max':>10} | {'alpha':>10} | {'R^2':>10} | {'C':>14}")
    print("-" * 94)

    for rank in sorted(grouped):
        D, y = grouped[rank]
        alpha, C, _, r2 = fit_loglog(D, y)
        D_min = float(np.min(D)) if D.size else float("nan")
        D_max = float(np.max(D)) if D.size else float("nan")
        print(
            f"{rank:6d} | {D.size:6d} | {D_min:10.4g} | {D_max:10.4g} | "
            f"{alpha:10.4f} | {r2:10.4f} | {C:14.6e}"
        )

    print("-" * 94)
    print("alpha is the growth degree: time ~ D^alpha")


def plot_loglog_with_fits(grouped: Dict[int, Tuple[np.ndarray, np.ndarray]], y_column: str) -> None:
    if not grouped:
        raise ValueError("No valid benchmark rows found for plotting")

    plt.figure(figsize=(9.5, 6.2))

    for rank in sorted(grouped):
        D, y = grouped[rank]
        if D.size == 0:
            continue

        alpha, C, _, r2 = fit_loglog(D, y)

        color = None
        if DRAW_DATA_LINES:
            line, = plt.plot(D, y, marker="o", linewidth=1.5, label=f"rank={rank} data")
            color = line.get_color()
        else:
            line = plt.scatter(D, y, label=f"rank={rank} data")
            color = line.get_facecolor()[0]

        if DRAW_FIT_LINES and D.size >= 2 and math.isfinite(alpha) and math.isfinite(C):
            D_fit = np.logspace(np.log10(np.min(D)), np.log10(np.max(D)), 200)
            y_fit = C * D_fit ** alpha
            plt.plot(
                D_fit,
                y_fit,
                linestyle="--",
                linewidth=1.4,
                color=color,
                label=f"rank={rank} fit: slope={alpha:.3f}, R²={r2:.3f}",
            )

    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel(r"Hilbert-space dimension $D=N_{cav}(2J+1)$")

    if y_column == "time_per_physical_step_sec":
        ylabel = "Time per physical propagation step, s"
        title = "ERT runtime scaling per physical step"
    elif y_column in {"trajectory_time_median_sec", "total_trajectory_time_sec"}:
        ylabel = "Total physical trajectory time, s"
        title = "ERT total physical trajectory runtime scaling"
    elif y_column == "setup_time_median_sec":
        ylabel = "Setup time, s"
        title = "ERT setup-time scaling"
    else:
        ylabel = y_column
        title = f"ERT runtime scaling: {y_column}"

    plt.ylabel(ylabel)
    plt.grid(True, which="both", alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.show()


def main() -> None:
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(CSV_PATH)
    rows = read_csv_rows(csv_path)
    y_column = choose_y_column(rows, Y_COLUMN)
    grouped = group_points_by_rank(rows, y_column, fit_min_D=FIT_MIN_D, fit_max_D=FIT_MAX_D)

    print(f"Loaded CSV: {csv_path.resolve()}")
    print_slope_table(grouped, y_column)
    plot_loglog_with_fits(grouped, y_column)


if __name__ == "__main__":
    main()
