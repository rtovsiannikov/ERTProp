#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ERT-only benchmark on a physical time grid.

This script measures only our ERT algorithm, without QuTiP and without observable
recording. For each system and rank it constructs the solver, initializes the
thermal state, and then times exactly Nt-1 physical propagation steps:

    for _ in range(Nt - 1):
        ert.single_step()

There are no independent measure_steps and no warmup_steps. The number of timed
steps is always fixed by the physical time grid:

    dt = tmax / (Nt - 1)
    trajectory_steps = Nt - 1

Setup time is measured separately and is not included in trajectory runtime.
"""

from __future__ import annotations

import os as _os
_os.environ.setdefault("OMP_NUM_THREADS", "1")
_os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
_os.environ.setdefault("MKL_NUM_THREADS", "1")
_os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import csv
import gc
import importlib
import math
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


@dataclass(frozen=True)
class SystemSpec:
    target_dim: int
    J: float
    N_cav: int
    dim_hilbert: int
    dim_rel_error: float
    N_over_J: float


@dataclass
class BenchmarkRow:
    status: str
    solver_module: str
    solver_version: str
    target_dim: int
    N_cav: int
    J: float
    dim_hilbert: int
    dim_rel_error: float
    N_over_J: float
    rank: int
    kraus_mode: str
    tmax: float
    Nt: int
    dt: float
    trajectory_steps: int
    repeats: int
    setup_time_median_sec: float
    trajectory_time_median_sec: float
    time_per_physical_step_sec: float
    steps_per_second: float
    time_per_D_sec: float
    final_rank_used: float
    final_trace: float
    final_t: float
    message: str = ""


@dataclass
class SlopeRow:
    rank: int
    n_points: int
    D_min: float
    D_max: float
    slope_loglog_time_per_step_vs_D: float
    intercept_loglog_time_per_step_vs_D: float
    r2_loglog_time_per_step_vs_D: float


def load_solver(module_name: str):
    module = importlib.import_module(module_name)
    if not hasattr(module, "DissipativeERTPropagator"):
        raise ImportError(f"Module {module_name!r} has no DissipativeERTPropagator")
    return module.DissipativeERTPropagator, str(getattr(module, "__version__", "unknown"))


def parse_pairs(pairs_str: str) -> List[SystemSpec]:
    specs: List[SystemSpec] = []
    for item in pairs_str.split(","):
        item = item.strip()
        if not item:
            continue
        j_str, n_str = item.split(":")
        J = float(j_str)
        N_cav = int(n_str)
        if J <= 0.0:
            raise ValueError("J must be positive in --pairs")
        if N_cav < 2:
            raise ValueError("N_cav must be >= 2 in --pairs")
        spin_dim = int(round(2.0 * J + 1.0))
        if not np.isclose(spin_dim, 2.0 * J + 1.0):
            raise ValueError(f"J={J} is not integer or half-integer")
        dim = int(N_cav * spin_dim)
        specs.append(SystemSpec(dim, J, N_cav, dim, 0.0, float(N_cav / J)))
    if not specs:
        raise ValueError("No valid pairs parsed from --pairs")
    return specs


def choose_pair_for_target_dim(
    target_dim: int,
    *,
    N_over_J_target: float = 3.0,
    integer_J_only: bool = True,
    min_N_cav: int = 2,
) -> SystemSpec:
    target_dim = int(target_dim)
    if target_dim < 6:
        raise ValueError("target dimensions below 6 are too small")
    if N_over_J_target <= 0.0:
        raise ValueError("--N-over-J must be positive")

    alpha = float(N_over_J_target)
    J_guess = max(1.0, (-alpha + math.sqrt(alpha * alpha + 8.0 * alpha * target_dim)) / (4.0 * alpha))
    spin_guess = max(3, int(round(2.0 * J_guess + 1.0)))
    max_spin_dim = max(7, int(4 * spin_guess + 100))
    max_spin_dim = min(max_spin_dim, max(3, target_dim // min_N_cav + 2))

    best: Optional[Tuple[float, float, float, int, float, int]] = None
    for spin_dim in range(2, max_spin_dim + 1):
        if integer_J_only and (spin_dim % 2 == 0):
            continue
        J = 0.5 * (spin_dim - 1)
        if J <= 0.0:
            continue
        n_float = target_dim / spin_dim
        for N_cav in {int(math.floor(n_float)), int(round(n_float)), int(math.ceil(n_float))}:
            if N_cav < min_N_cav:
                continue
            actual_dim = int(N_cav * spin_dim)
            rel_D = abs(actual_dim - target_dim) / target_dim
            actual_ratio = float(N_cav / J)
            rel_ratio = abs(actual_ratio - alpha) / alpha
            score = rel_ratio + 10.0 * rel_D
            candidate = (score, rel_D, rel_ratio, actual_dim, J, N_cav)
            if best is None or candidate < best:
                best = candidate
    if best is None:
        raise RuntimeError(f"Could not choose (J, N_cav) for target_dim={target_dim}")

    _, rel_D, _, actual_dim, J, N_cav = best
    return SystemSpec(target_dim, float(J), int(N_cav), int(actual_dim), float(rel_D), float(N_cav / J))


def build_system_specs(args: argparse.Namespace) -> List[SystemSpec]:
    if args.pairs.strip():
        return parse_pairs(args.pairs)
    return [
        choose_pair_for_target_dim(
            D,
            N_over_J_target=args.N_over_J,
            integer_J_only=not args.allow_half_integer_J,
            min_N_cav=args.min_N_cav,
        )
        for D in args.D_list
    ]


def build_model_parameters(J: float) -> Dict[str, float]:
    omega_c = 2.4 * 2.0 * np.pi
    omega_s0 = 3.6 * 2.0 * np.pi
    Lambda = 0.50 * 2.0 * np.pi
    omega_mod = 6.0 * 2.0 * np.pi
    phase = 0.0
    g = 0.01 / np.sqrt(2.0 * float(J)) * 2.0 * np.pi
    return {
        "omega_c": float(omega_c),
        "omega_s0": float(omega_s0),
        "Lambda": float(Lambda),
        "omega_mod": float(omega_mod),
        "phase": float(phase),
        "g": float(g),
    }


def make_delta(omega_s0: float, Lambda: float, omega_mod: float, phase: float) -> Callable[[float], float]:
    def Delta(t: float) -> float:
        return omega_s0 + Lambda * np.sin(omega_mod * t + phase)
    return Delta


def make_solver(Propagator, *, J: float, N_cav: int, p: Dict[str, float], Delta, dt: float, rank: int, args: argparse.Namespace):
    ert = Propagator(
        J=J,
        N=N_cav,
        omega_c=p["omega_c"],
        g=p["g"],
        Delta=Delta,
        dt=dt,
        gamma_cav=args.gamma_cav,
        kappa_spin=args.kappa_spin,
        nT=args.nT,
        ns=args.ns,
        rank=rank,
        kraus_mode=args.kraus_mode,
        normalize_trace=True,
    )
    ert.set_thermal_initial_state(nT_initial=args.nT, ns_initial=args.ns)
    return ert


def get_rank_used(ert) -> float:
    try:
        return float(ert._rank_used())
    except Exception:
        try:
            return float(len(ert.ensemble))
        except Exception:
            return float("nan")


def get_trace(ert) -> float:
    try:
        return float(ert.density_trace())
    except Exception:
        return float("nan")


def get_time(ert) -> float:
    try:
        return float(ert.t)
    except Exception:
        return float("nan")


def time_one_physical_trajectory(make_solver_fn: Callable[[], object], trajectory_steps: int) -> Tuple[float, float, float, float, float]:
    """
    Return setup_time, trajectory_time, final_rank, final_trace, final_t.

    Timed trajectory contains exactly trajectory_steps calls of single_step().
    No warmup. No observables. No QuTiP.
    """
    gc.collect()

    setup_t0 = time.perf_counter()
    ert = make_solver_fn()
    setup_t1 = time.perf_counter()

    traj_t0 = time.perf_counter()
    for _ in range(trajectory_steps):
        ert.single_step()
    traj_t1 = time.perf_counter()

    return (
        setup_t1 - setup_t0,
        traj_t1 - traj_t0,
        get_rank_used(ert),
        get_trace(ert),
        get_time(ert),
    )


def write_csv(rows: List[BenchmarkRow], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(BenchmarkRow.__dataclass_fields__.keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def finite_float(x: str) -> float:
    try:
        return float(x)
    except Exception:
        return float("nan")


def format_table(rows: List[BenchmarkRow]) -> str:
    headers = ["D_target", "D", "N", "J", "rank", "dt", "steps", "traj_time", "time/step", "setup", "status"]
    table_rows = []
    for r in rows:
        table_rows.append([
            str(r.target_dim),
            str(r.dim_hilbert),
            str(r.N_cav),
            f"{r.J:g}",
            str(r.rank),
            f"{r.dt:.3e}",
            str(r.trajectory_steps),
            f"{r.trajectory_time_median_sec:.3e}" if math.isfinite(r.trajectory_time_median_sec) else "nan",
            f"{r.time_per_physical_step_sec:.3e}" if math.isfinite(r.time_per_physical_step_sec) else "nan",
            f"{r.setup_time_median_sec:.3e}" if math.isfinite(r.setup_time_median_sec) else "nan",
            r.status,
        ])
    widths = [len(h) for h in headers]
    for row in table_rows:
        widths = [max(w, len(c)) for w, c in zip(widths, row)]
    line = " | ".join(h.ljust(w) for h, w in zip(headers, widths))
    sep = "-+-".join("-" * w for w in widths)
    body = [" | ".join(c.ljust(w) for c, w in zip(row, widths)) for row in table_rows]
    return "\n".join([line, sep, *body])


def compute_slopes(rows: List[BenchmarkRow]) -> List[SlopeRow]:
    slopes: List[SlopeRow] = []
    ok_rows = [r for r in rows if r.status == "ok" and r.time_per_physical_step_sec > 0 and r.dim_hilbert > 0]
    for rank in sorted({r.rank for r in ok_rows}):
        rr = sorted([r for r in ok_rows if r.rank == rank], key=lambda r: r.dim_hilbert)
        x = np.array([r.dim_hilbert for r in rr], dtype=float)
        y = np.array([r.time_per_physical_step_sec for r in rr], dtype=float)
        if x.size < 2:
            slopes.append(SlopeRow(rank, int(x.size), float(np.min(x)) if x.size else np.nan, float(np.max(x)) if x.size else np.nan, np.nan, np.nan, np.nan))
            continue
        lx = np.log(x)
        ly = np.log(y)
        slope, intercept = np.polyfit(lx, ly, 1)
        pred = slope * lx + intercept
        ss_res = float(np.sum((ly - pred) ** 2))
        ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
        slopes.append(SlopeRow(rank, int(x.size), float(np.min(x)), float(np.max(x)), float(slope), float(intercept), float(r2)))
    return slopes


def write_slopes_csv(slopes: List[SlopeRow], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(SlopeRow.__dataclass_fields__.keys()))
        writer.writeheader()
        for row in slopes:
            writer.writerow(asdict(row))


def plot_results(csv_path: Path, output_dir: Path, *, no_log_y: bool = False, log_x: bool = True):
    rows = [r for r in read_csv_rows(csv_path) if r.get("status") == "ok"]
    ranks = sorted({int(r["rank"]) for r in rows})

    outputs = []

    def plot_metric(filename: str, y_key: str, ylabel: str, title: str, *, yscale_log: bool = True):
        path = output_dir / filename
        plt.figure(figsize=(9.2, 5.8))
        for rank in ranks:
            rr = sorted([r for r in rows if int(r["rank"]) == rank], key=lambda r: finite_float(r["dim_hilbert"]))
            x = [finite_float(r["dim_hilbert"]) for r in rr]
            y = [finite_float(r[y_key]) for r in rr]
            plt.plot(x, y, marker="o", linewidth=1.4, label=f"ERT rank={rank}")
        plt.xlabel(r"Hilbert-space dimension $D=N_{cav}(2J+1)$")
        plt.ylabel(ylabel)
        if log_x:
            plt.xscale("log")
        if yscale_log and not no_log_y:
            plt.yscale("log")
        plt.title(title)
        plt.grid(True, which="both", alpha=0.3)
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(path, dpi=220)
        plt.close()
        outputs.append(path)

    plot_metric(
        "benchmark_ert_only_time_by_D.png",
        "time_per_physical_step_sec",
        "Time per physical propagation step, s",
        "ERT-only: physical trajectory step runtime",
    )
    plot_metric(
        "benchmark_ert_only_time_over_D_by_D.png",
        "time_per_D_sec",
        r"Time per physical step divided by $D$, s",
        r"ERT-only: $T_{step}/D$",
    )
    plot_metric(
        "benchmark_ert_only_total_trajectory_time_by_D.png",
        "trajectory_time_median_sec",
        "Total physical trajectory time, s",
        "ERT-only: total time for Nt-1 physical steps",
    )
    plot_metric(
        "benchmark_ert_only_setup_time_by_D.png",
        "setup_time_median_sec",
        "Setup time, s",
        "ERT-only: setup time, not included in trajectory timing",
    )
    return outputs


def run_benchmark(args: argparse.Namespace) -> List[BenchmarkRow]:
    Propagator, solver_version = load_solver(args.solver_module)
    specs = build_system_specs(args)

    dt = float(args.tmax) / float(args.Nt - 1)
    trajectory_steps = int(args.Nt - 1)
    rows: List[BenchmarkRow] = []

    print("\nERT-only physical-grid benchmark")
    print(f"solver_module={args.solver_module}, solver_version={solver_version}")
    print(f"tmax={args.tmax}, Nt={args.Nt}, dt={dt:.8g}, trajectory_steps=Nt-1={trajectory_steps}")
    print(f"No QuTiP. No observables. No warmup. Timed loop is exactly Nt-1 calls of ert.single_step().")

    print("\nSystem grid:")
    for spec in specs:
        print(
            f"  D_target={spec.target_dim:>8}, D={spec.dim_hilbert:>8}, "
            f"N_cav={spec.N_cav:>5}, J={spec.J:g}, N/J={spec.N_over_J:.3g}, relD={spec.dim_rel_error:.2%}"
        )

    for spec in specs:
        p = build_model_parameters(spec.J)
        Delta = make_delta(p["omega_s0"], p["Lambda"], p["omega_mod"], p["phase"])

        print(f"\n=== D={spec.dim_hilbert}, N_cav={spec.N_cav}, J={spec.J:g} ===")
        for rank in args.ranks:
            def make_solver_fn(rank=rank, spec=spec, p=p, Delta=Delta):
                return make_solver(
                    Propagator,
                    J=spec.J,
                    N_cav=spec.N_cav,
                    p=p,
                    Delta=Delta,
                    dt=dt,
                    rank=rank,
                    args=args,
                )

            try:
                setup_times: List[float] = []
                traj_times: List[float] = []
                final_rank = np.nan
                final_trace = np.nan
                final_t = np.nan

                for _ in range(args.repeats):
                    setup_time, traj_time, final_rank, final_trace, final_t = time_one_physical_trajectory(
                        make_solver_fn,
                        trajectory_steps=trajectory_steps,
                    )
                    setup_times.append(setup_time)
                    traj_times.append(traj_time)

                setup_median = float(np.median(setup_times))
                traj_median = float(np.median(traj_times))
                time_per_step = traj_median / trajectory_steps
                steps_per_second = trajectory_steps / traj_median if traj_median > 0 else np.nan
                time_per_D = time_per_step / spec.dim_hilbert

                row = BenchmarkRow(
                    status="ok",
                    solver_module=args.solver_module,
                    solver_version=solver_version,
                    target_dim=spec.target_dim,
                    N_cav=spec.N_cav,
                    J=spec.J,
                    dim_hilbert=spec.dim_hilbert,
                    dim_rel_error=spec.dim_rel_error,
                    N_over_J=spec.N_over_J,
                    rank=int(rank),
                    kraus_mode=args.kraus_mode,
                    tmax=float(args.tmax),
                    Nt=int(args.Nt),
                    dt=dt,
                    trajectory_steps=trajectory_steps,
                    repeats=int(args.repeats),
                    setup_time_median_sec=setup_median,
                    trajectory_time_median_sec=traj_median,
                    time_per_physical_step_sec=time_per_step,
                    steps_per_second=float(steps_per_second),
                    time_per_D_sec=float(time_per_D),
                    final_rank_used=float(final_rank),
                    final_trace=float(final_trace),
                    final_t=float(final_t),
                )
                rows.append(row)
                print(
                    f"rank={rank:>3}: trajectory={traj_median:.4g} s, "
                    f"time/step={time_per_step:.4e} s, setup={setup_median:.4g} s, "
                    f"final_t={final_t:.6g}, trace={final_trace:.6g}"
                )
            except Exception as exc:
                rows.append(BenchmarkRow(
                    status="failed",
                    solver_module=args.solver_module,
                    solver_version=solver_version,
                    target_dim=spec.target_dim,
                    N_cav=spec.N_cav,
                    J=spec.J,
                    dim_hilbert=spec.dim_hilbert,
                    dim_rel_error=spec.dim_rel_error,
                    N_over_J=spec.N_over_J,
                    rank=int(rank),
                    kraus_mode=args.kraus_mode,
                    tmax=float(args.tmax),
                    Nt=int(args.Nt),
                    dt=dt,
                    trajectory_steps=trajectory_steps,
                    repeats=int(args.repeats),
                    setup_time_median_sec=np.nan,
                    trajectory_time_median_sec=np.nan,
                    time_per_physical_step_sec=np.nan,
                    steps_per_second=np.nan,
                    time_per_D_sec=np.nan,
                    final_rank_used=np.nan,
                    final_trace=np.nan,
                    final_t=np.nan,
                    message=repr(exc),
                ))
                print(f"rank={rank:>3}: failed: {exc!r}")

    return rows


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ERT-only benchmark of a physical trajectory: exactly Nt-1 timed single_step() calls."
    )
    parser.add_argument("--solver-module", type=str, default="ert_linear_prop_evol_optv8_safe", help="Python module containing DissipativeERTPropagator.")
    # parser.add_argument("--D-list", nargs="+", type=int, default=[50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000], help="Target total Hilbert dimensions D to test. Ignored if --pairs is non-empty.")
    parser.add_argument("--pairs",
                        type=str,
                        default="10:30,20:60,30:90,40:120,50:150,60:180,70:210,80:240,90:270,100:300",
                        help="Optional manual pairs J:N_cav, e.g. '2:6,3:9,4:12'. If given, --D-list is ignored.")
    parser.add_argument("--N-over-J", type=float, default=3.0, help="Aspect-ratio target N_cav/J for automatic D-list mode.")
    parser.add_argument("--allow-half-integer-J", action="store_true", help="Allow half-integer J in automatic D-list mode.")
    parser.add_argument("--min-N-cav", type=int, default=2, help="Minimum N_cav in automatic D-list mode.")
    parser.add_argument("--ranks", nargs="+", type=int, default=[2, 4, 8, 16], help="ERT ranks to test.")
    parser.add_argument("--tmax", type=float, default=3.0, help="Final physical time.")
    parser.add_argument("--Nt", type=int, default=361, help="Number of physical time-grid points. Timed steps are always Nt-1.")
    parser.add_argument("--nT", type=float, default=0.05, help="Cavity thermal occupation.")
    parser.add_argument("--ns", type=float, default=0.02, help="Spin thermal occupation.")
    parser.add_argument("--gamma-cav", type=float, default=2.0e-4, help="Cavity bath coupling.")
    parser.add_argument("--kappa-spin", type=float, default=2.0e-4, help="Spin bath coupling.")
    parser.add_argument("--kraus-mode", choices=["split_cayley", "paper_expm"], default="split_cayley", help="ERT Kraus branch implementation.")
    parser.add_argument("--repeats", type=int, default=3, help="Repeat full physical trajectory timing and use median.")
    parser.add_argument("--no-log-y", action="store_true", help="Use linear Y scale for plots.")
    parser.add_argument("--linear-x", action="store_true", help="Use linear X scale instead of log X scale.")
    parser.add_argument("--output-dir", type=str, default="benchmark_ert_only_physical_grid_by_D", help="Directory for CSV and figures.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.Nt < 2:
        raise ValueError("--Nt must be at least 2")
    if args.tmax <= 0.0:
        raise ValueError("--tmax must be positive")
    if args.repeats < 1:
        raise ValueError("--repeats must be positive")
    if any(rank < 1 for rank in args.ranks):
        raise ValueError("all ranks must be positive")

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "benchmark_ert_only_physical_grid_by_D.csv"
    slopes_path = output_dir / "benchmark_ert_only_physical_grid_slopes.csv"

    rows = run_benchmark(args)
    write_csv(rows, csv_path)
    slopes = compute_slopes(rows)
    write_slopes_csv(slopes, slopes_path)
    figures = plot_results(csv_path, output_dir, no_log_y=args.no_log_y, log_x=not args.linear_x)

    print("\n=== Console summary ===")
    print(format_table(rows))

    print("\n=== Log-log slopes: time_per_physical_step ~ D^slope ===")
    for s in slopes:
        print(
            f"rank={s.rank}: slope={s.slope_loglog_time_per_step_vs_D:.3f}, "
            f"R^2={s.r2_loglog_time_per_step_vs_D:.4f}, "
            f"D range=[{s.D_min:g}, {s.D_max:g}], points={s.n_points}"
        )

    print(f"\nSaved CSV:    {csv_path}")
    print(f"Saved slopes: {slopes_path}")
    for fig in figures:
        print(f"Saved figure: {fig}")


if __name__ == "__main__":
    main()
