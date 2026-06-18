#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Benchmark dissipative ERT against QuTiP as a function of total Hilbert dimension D.

This version is oriented toward benchmarks where the x-axis is the total
Hilbert-space dimension

    D = N_cav * (2*J + 1),

rather than N_cav or J separately.

For each requested target dimension D_target, the script automatically chooses
an integer-spin pair (J, N_cav) close to D_target while keeping approximately

    N_cav / J ~= --N-over-J

which follows the style of compare_time_new.py from NewPropagators, where the
benchmark scans pairs (J, N) but plots against D=N(2J+1).

Outputs:
    benchmark_ert_vs_qutip_by_D.csv
    benchmark_time_per_step_by_D.png
    benchmark_relative_error_by_D.png

Example:
    python benchmark_ert_vs_qutip_by_D.py --D-list 50 100 200 400 800 --ranks 2 4 8 16

Manual pairs are also possible:
    python benchmark_ert_vs_qutip_by_D.py --pairs 2:8,3:12,4:16 --ranks 2 4 8

Here --pairs means J:N_cav.
"""

from __future__ import annotations

import os as _os
# Reduce timing noise from multi-threaded BLAS/OpenMP where possible.
_os.environ.setdefault("OMP_NUM_THREADS", "1")
_os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
_os.environ.setdefault("MKL_NUM_THREADS", "1")
_os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import csv
import gc
import math
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import matplotlib.pyplot as plt

# Make imports work when this script is placed in the same folder as the solvers.
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from ert_linear_prop_evol_optv8_safe import (DissipativeERTPropagator, integrated_relative_error)
from qutip_realization_thermal import run_qutip_reference


ERROR_KEYS = ("VarX", "VarP", "n_cav", "Jz")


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
    method: str
    status: str
    target_dim: int
    N_cav: int
    J: float
    dim_hilbert: int
    dim_rel_error: float
    N_over_J: float
    rank: Optional[int]
    kraus_mode: str
    tmax: float
    Nt: int
    dt: float
    total_time_sec: float
    time_per_step_sec: float
    relative_error_rms: float
    relative_error_max: float
    err_VarX: float
    err_VarP: float
    err_n_cav: float
    err_Jz: float
    rank_used_final: float
    rank_used_max: float
    message: str = ""


def median_timed_run(fn: Callable[[], Dict[str, np.ndarray]], repeats: int) -> Tuple[Dict[str, np.ndarray], float, List[float]]:
    """Run fn several times and return (last_result, median_time, all_times)."""
    repeats = max(1, int(repeats))
    times: List[float] = []
    result: Optional[Dict[str, np.ndarray]] = None
    for _ in range(repeats):
        gc.collect()
        t0 = time.perf_counter()
        result = fn()
        t1 = time.perf_counter()
        times.append(t1 - t0)
    assert result is not None
    return result, float(np.median(times)), times


def median_timed_single_step_loop(
    make_solver: Callable[[], DissipativeERTPropagator],
    *,
    measure_steps: int,
    warmup_steps: int,
    repeats: int,
) -> Tuple[float, List[float]]:
    """
    Measure only ert.single_step() calls.

    The solver constructor, matrix/operator setup, thermal initialization, and warmup
    steps are all outside the timed region.  The measured time is only the loop

        for _ in range(measure_steps):
            ert.single_step()

    repeated `repeats` times with a fresh solver for each repeat.
    """
    repeats = max(1, int(repeats))
    measure_steps = max(1, int(measure_steps))
    warmup_steps = max(0, int(warmup_steps))
    times: List[float] = []
    for _ in range(repeats):
        gc.collect()

        # Everything above t0 is intentionally excluded from the benchmarked time:
        # object construction, operator/matrix creation, thermal initialization,
        # and lazy cache creation during warmup.
        ert = make_solver()
        for _ in range(warmup_steps):
            ert.single_step()

        t0 = time.perf_counter()
        for _ in range(measure_steps):
            ert.single_step()
        t1 = time.perf_counter()
        times.append(t1 - t0)
    return float(np.median(times)), times


def parse_pairs(pairs_str: str) -> List[SystemSpec]:
    """Parse manual pairs like '2:8,3:12', where each item is J:N_cav."""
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
        specs.append(
            SystemSpec(
                target_dim=dim,
                J=J,
                N_cav=N_cav,
                dim_hilbert=dim,
                dim_rel_error=0.0,
                N_over_J=float(N_cav / J),
            )
        )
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
    """
    Choose (J, N_cav) for a requested total D.

    We minimize a score that keeps both
        actual D = N_cav*(2J+1)
    close to target_dim and the aspect ratio N_cav/J close to N_over_J_target.

    For integer_J_only=True, spin_dim=2J+1 is restricted to odd integers.
    """
    target_dim = int(target_dim)
    if target_dim < 6:
        raise ValueError("target dimensions below 6 are too small for integer J>=1 and N_cav>=2")
    if N_over_J_target <= 0.0:
        raise ValueError("--N-over-J must be positive")

    # With N ~= alpha*J and spin_dim=2J+1, D ~= alpha*J*(2J+1).
    # This gives a useful center for the search.
    alpha = float(N_over_J_target)
    J_guess = max(1.0, (-alpha + math.sqrt(alpha * alpha + 8.0 * alpha * target_dim)) / (4.0 * alpha))
    spin_guess = max(3, int(round(2.0 * J_guess + 1.0)))

    # Search a broad window around the aspect-ratio solution. This keeps the
    # search cheap even for large D, but still flexible enough for small systems.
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
        candidate_N = {
            int(math.floor(n_float)),
            int(round(n_float)),
            int(math.ceil(n_float)),
        }
        for N_cav in candidate_N:
            if N_cav < min_N_cav:
                continue
            actual_dim = int(N_cav * spin_dim)
            rel_D = abs(actual_dim - target_dim) / target_dim
            actual_ratio = float(N_cav / J)
            rel_ratio = abs(actual_ratio - alpha) / alpha

            # Ratio should matter, but not at the price of a wildly wrong D.
            # The factor 10 makes a 10% dimension error roughly as bad as a
            # 100% aspect-ratio error.
            score = rel_ratio + 10.0 * rel_D

            candidate = (score, rel_D, rel_ratio, actual_dim, J, N_cav)
            if best is None or candidate < best:
                best = candidate

    if best is None:
        raise RuntimeError(f"Could not choose (J, N_cav) for target_dim={target_dim}")

    _, rel_D, _, actual_dim, J, N_cav = best
    return SystemSpec(
        target_dim=target_dim,
        J=float(J),
        N_cav=int(N_cav),
        dim_hilbert=int(actual_dim),
        dim_rel_error=float(rel_D),
        N_over_J=float(N_cav / J),
    )


def build_system_specs(args: argparse.Namespace) -> List[SystemSpec]:
    if args.pairs.strip():
        return parse_pairs(args.pairs)

    specs = [
        choose_pair_for_target_dim(
            D,
            N_over_J_target=args.N_over_J,
            integer_J_only=not args.allow_half_integer_J,
            min_N_cav=args.min_N_cav,
        )
        for D in args.D_list
    ]
    return specs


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


def error_summary(reference: Dict[str, np.ndarray], approximate: Dict[str, np.ndarray], tlist: np.ndarray) -> Tuple[Dict[str, float], float, float]:
    errors = {
        key: integrated_relative_error(reference[key], approximate[key], tlist)
        for key in ERROR_KEYS
    }
    vals = np.array(list(errors.values()), dtype=float)
    rms = float(np.sqrt(np.mean(vals ** 2)))
    max_err = float(np.max(vals))
    return errors, rms, max_err


def format_table(rows: List[BenchmarkRow]) -> str:
    """Pretty console table without a mandatory pandas dependency."""
    headers = [
        "method", "D_target", "D", "relD", "N", "J", "N/J", "rank", "time/step", "err_rms", "err_max", "status"
    ]
    table_rows = []
    for r in rows:
        table_rows.append([
            r.method,
            str(r.target_dim),
            str(r.dim_hilbert),
            f"{r.dim_rel_error:.2%}",
            str(r.N_cav),
            f"{r.J:g}",
            f"{r.N_over_J:.3g}",
            "-" if r.rank is None else str(r.rank),
            f"{r.time_per_step_sec:.3e}" if math.isfinite(r.time_per_step_sec) else "nan",
            f"{r.relative_error_rms:.3e}" if math.isfinite(r.relative_error_rms) else "nan",
            f"{r.relative_error_max:.3e}" if math.isfinite(r.relative_error_max) else "nan",
            r.status,
        ])
    widths = [len(h) for h in headers]
    for row in table_rows:
        widths = [max(w, len(cell)) for w, cell in zip(widths, row)]
    line = " | ".join(h.ljust(w) for h, w in zip(headers, widths))
    sep = "-+-".join("-" * w for w in widths)
    body = [" | ".join(cell.ljust(w) for cell, w in zip(row, widths)) for row in table_rows]
    return "\n".join([line, sep, *body])


def write_csv(rows: List[BenchmarkRow], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(BenchmarkRow.__dataclass_fields__.keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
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


def plot_results(csv_path: Path, output_dir: Path, *, no_log_y: bool = False) -> Tuple[Path, Path]:
    rows = read_csv_rows(csv_path)
    ok_rows = [r for r in rows if r.get("status") == "ok"]

    time_png = output_dir / "benchmark_time_per_step_by_D.png"
    err_png = output_dir / "benchmark_relative_error_by_D.png"

    # --- Time plot: QuTiP line + ERT curves grouped by rank.
    plt.figure(figsize=(8.8, 5.6))

    qutip_rows = sorted(
        [r for r in ok_rows if r["method"] == "QuTiP"],
        key=lambda r: finite_float(r["dim_hilbert"]),
    )
    if qutip_rows:
        x = [finite_float(r["dim_hilbert"]) for r in qutip_rows]
        y = [finite_float(r["time_per_step_sec"]) for r in qutip_rows]
        plt.plot(x, y, marker="s", linewidth=1.8, label="QuTiP")

    ranks = sorted({int(r["rank"]) for r in ok_rows if r["method"] == "ERT" and r["rank"] not in {"", "None"}})
    for rank in ranks:
        rr = sorted(
            [r for r in ok_rows if r["method"] == "ERT" and int(r["rank"]) == rank],
            key=lambda r: finite_float(r["dim_hilbert"]),
        )
        x = [finite_float(r["dim_hilbert"]) for r in rr]
        y = [finite_float(r["time_per_step_sec"]) for r in rr]
        plt.plot(x, y, marker="o", linewidth=1.2, label=f"ERT rank={rank}")

    plt.xlabel(r"Hilbert-space dimension $D=N_{cav}(2J+1)$")
    plt.ylabel("Median time per output step, s")
    if not no_log_y:
        plt.yscale("log")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(time_png, dpi=220)
    plt.close()

    # --- Error plot: ERT only, grouped by rank.
    plt.figure(figsize=(8.8, 5.6))
    for rank in ranks:
        rr = sorted(
            [r for r in ok_rows if r["method"] == "ERT" and int(r["rank"]) == rank],
            key=lambda r: finite_float(r["dim_hilbert"]),
        )
        x = [finite_float(r["dim_hilbert"]) for r in rr]
        y = [finite_float(r["relative_error_rms"]) for r in rr]
        plt.plot(x, y, marker="o", linewidth=1.2, label=f"ERT rank={rank}")

    plt.xlabel(r"Hilbert-space dimension $D=N_{cav}(2J+1)$")
    plt.ylabel("Integrated relative error, RMS over observables")
    if not no_log_y:
        plt.yscale("log")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(err_png, dpi=220)
    plt.close()

    return time_png, err_png


def make_failed_row(spec: SystemSpec, method: str, args: argparse.Namespace, *, rank: Optional[int], message: str, status: str = "failed") -> BenchmarkRow:
    return BenchmarkRow(
        method=method,
        status=status,
        target_dim=spec.target_dim,
        N_cav=spec.N_cav,
        J=spec.J,
        dim_hilbert=spec.dim_hilbert,
        dim_rel_error=spec.dim_rel_error,
        N_over_J=spec.N_over_J,
        rank=rank,
        kraus_mode="-" if method == "QuTiP" else args.kraus_mode,
        tmax=args.tmax,
        Nt=args.Nt,
        dt=float("nan"),
        total_time_sec=float("nan"),
        time_per_step_sec=float("nan"),
        relative_error_rms=float("nan"),
        relative_error_max=float("nan"),
        err_VarX=float("nan"),
        err_VarP=float("nan"),
        err_n_cav=float("nan"),
        err_Jz=float("nan"),
        rank_used_final=float("nan"),
        rank_used_max=float("nan"),
        message=message,
    )


def run_benchmark(args: argparse.Namespace) -> List[BenchmarkRow]:
    tlist = np.linspace(0.0, args.tmax, args.Nt)
    dt = float(tlist[1] - tlist[0])
    rows: List[BenchmarkRow] = []
    specs = build_system_specs(args)

    print("\nSystem grid:")
    for spec in specs:
        print(
            f"  D_target={spec.target_dim:>7}, D={spec.dim_hilbert:>7}, "
            f"N_cav={spec.N_cav:>5}, J={spec.J:g}, "
            f"N/J={spec.N_over_J:.3g}, relD={spec.dim_rel_error:.2%}"
        )

    # Pay the QuTiP import cost outside timed calls, because we want solver runtime,
    # not first-import overhead. The actual qutip import also happens inside
    # run_qutip_reference, so this warning is only informative.
    try:
        import qutip  # noqa: F401
    except Exception as exc:
        print(f"WARNING: QuTiP import failed before benchmark: {exc}")

    for spec in specs:
        J = spec.J
        N_cav = spec.N_cav
        p = build_model_parameters(J)
        Delta = make_delta(p["omega_s0"], p["Lambda"], p["omega_mod"], p["phase"])

        print(
            f"\n=== Benchmark: D_target={spec.target_dim}, D={spec.dim_hilbert}, "
            f"N_cav={N_cav}, J={J:g}, Nt={args.Nt}, dt={dt:.6g} ==="
        )

        qutip_data: Optional[Dict[str, np.ndarray]] = None
        qutip_time = float("nan")

        if args.skip_qutip:
            rows.append(make_failed_row(spec, "QuTiP", args, rank=None, message="Skipped by --skip-qutip", status="skipped"))
            print("QuTiP skipped by --skip-qutip")
        elif args.qutip_max_D > 0 and spec.dim_hilbert > args.qutip_max_D:
            msg = f"Skipped because D={spec.dim_hilbert} > --qutip-max-D={args.qutip_max_D}"
            rows.append(make_failed_row(spec, "QuTiP", args, rank=None, message=msg, status="skipped"))
            print(f"QuTiP skipped: {msg}")
        else:
            try:
                def qutip_run() -> Dict[str, np.ndarray]:
                    return run_qutip_reference(
                        N_cav=N_cav,
                        J=J,
                        omega_c=p["omega_c"],
                        omega_s0=p["omega_s0"],
                        Lambda=p["Lambda"],
                        omega_mod=p["omega_mod"],
                        phase=p["phase"],
                        g=p["g"],
                        gamma_cav=args.gamma_cav,
                        kappa_spin=args.kappa_spin,
                        nT=args.nT,
                        ns=args.ns,
                        tlist=tlist,
                        nsteps=args.qutip_nsteps,
                        atol=args.qutip_atol,
                        rtol=args.qutip_rtol,
                        make_plots=False,
                    )

                print("Running QuTiP reference...")
                qutip_data, qutip_time, _ = median_timed_run(qutip_run, args.repeats)
                rows.append(BenchmarkRow(
                    method="QuTiP",
                    status="ok",
                    target_dim=spec.target_dim,
                    N_cav=N_cav,
                    J=J,
                    dim_hilbert=spec.dim_hilbert,
                    dim_rel_error=spec.dim_rel_error,
                    N_over_J=spec.N_over_J,
                    rank=None,
                    kraus_mode="-",
                    tmax=args.tmax,
                    Nt=args.Nt,
                    dt=dt,
                    total_time_sec=qutip_time,
                    time_per_step_sec=qutip_time / max(1, args.Nt - 1),
                    relative_error_rms=0.0,
                    relative_error_max=0.0,
                    err_VarX=0.0,
                    err_VarP=0.0,
                    err_n_cav=0.0,
                    err_Jz=0.0,
                    rank_used_final=float("nan"),
                    rank_used_max=float("nan"),
                ))
                print(f"QuTiP: total={qutip_time:.4g} s, per_step={qutip_time / max(1, args.Nt - 1):.4e} s")
            except Exception as exc:
                msg = repr(exc)
                rows.append(make_failed_row(spec, "QuTiP", args, rank=None, message=msg, status="failed"))
                print(f"QuTiP failed: {msg}")

        for rank in args.ranks:
            try:
                def make_ert_solver() -> DissipativeERTPropagator:
                    ert = DissipativeERTPropagator(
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

                def ert_run_for_data() -> Dict[str, np.ndarray]:
                    # Full propagation is used only for error curves.
                    # Its runtime is not used in ERT timing columns.
                    return make_ert_solver().propagate(tlist, show_progress=False)

                print(f"Running ERT rank={rank}...")
                ert_data = ert_run_for_data()

                measure_steps = max(1, args.Nt - 1)
                # A few warmup steps build lazy Cayley caches and move the state away
                # from very sparse initial vectors.  Warmup is not timed.
                warmup_steps = min(5, max(0, args.Nt - 2))
                ert_time, _ = median_timed_single_step_loop(
                    make_ert_solver,
                    measure_steps=measure_steps,
                    warmup_steps=warmup_steps,
                    repeats=args.repeats,
                )

                if qutip_data is None:
                    errors = {key: float("nan") for key in ERROR_KEYS}
                    err_rms = float("nan")
                    err_max = float("nan")
                else:
                    errors, err_rms, err_max = error_summary(qutip_data, ert_data, tlist)

                rank_used = ert_data.get("rank_used", np.array([np.nan]))
                row = BenchmarkRow(
                    method="ERT",
                    status="ok",
                    target_dim=spec.target_dim,
                    N_cav=N_cav,
                    J=J,
                    dim_hilbert=spec.dim_hilbert,
                    dim_rel_error=spec.dim_rel_error,
                    N_over_J=spec.N_over_J,
                    rank=rank,
                    kraus_mode=args.kraus_mode,
                    tmax=args.tmax,
                    Nt=args.Nt,
                    dt=dt,
                    total_time_sec=ert_time,
                    time_per_step_sec=ert_time / measure_steps,
                    relative_error_rms=err_rms,
                    relative_error_max=err_max,
                    err_VarX=errors["VarX"],
                    err_VarP=errors["VarP"],
                    err_n_cav=errors["n_cav"],
                    err_Jz=errors["Jz"],
                    rank_used_final=float(rank_used[-1]) if len(rank_used) else float("nan"),
                    rank_used_max=float(np.nanmax(rank_used)) if len(rank_used) else float("nan"),
                )
                rows.append(row)
                print(
                    f"ERT rank={rank}: measured_single_step_loop={ert_time:.4g} s, "
                    f"single_step={row.time_per_step_sec:.4e} s, "
                    f"err_rms={err_rms:.4e}, err_max={err_max:.4e}"
                )
            except Exception as exc:
                msg = repr(exc)
                rows.append(make_failed_row(spec, "ERT", args, rank=rank, message=msg, status="failed"))
                print(f"ERT rank={rank} failed: {msg}")

    return rows


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark ERT vs QuTiP as a function of total Hilbert dimension D."
    )
    """
    parser.add_argument(
        "--D-list",
        nargs="+",
        type=int,
        default=[50, 100, 200, 400, 800],
        help="Target total Hilbert dimensions D to test. Actual D may differ slightly because D=N_cav*(2J+1).",
    )
    """
    parser.add_argument(
        "--pairs",
        type=str,
        default="2:6,3:9,4:12,5:15,6:18,7:21,8:24,9:27",
        help="Optional manual pairs J:N_cav, e.g. '2:8,3:12,4:16'. If given, --D-list is ignored.",
    )
    parser.add_argument(
        "--N-over-J",
        type=float,
        default=3.0,
        help="Aspect-ratio target N_cav/J used when converting target D into (J, N_cav). Default: 3.0.",
    )
    parser.add_argument(
        "--allow-half-integer-J",
        action="store_true",
        help="Allow half-integer J when choosing (J, N_cav). Default: integer J only.",
    )
    parser.add_argument(
        "--min-N-cav",
        type=int,
        default=2,
        help="Minimum allowed cavity truncation N_cav when auto-choosing pairs.",
    )
    parser.add_argument("--ranks", nargs="+", type=int, default=[2, 4, 8, 16], help="ERT ranks to test.")
    parser.add_argument("--tmax", type=float, default=3.0, help="Final propagation time.")
    parser.add_argument("--Nt", type=int, default=361, help="Number of time points including t=0.")
    parser.add_argument("--nT", type=float, default=0.05, help="Cavity thermal occupation.")
    parser.add_argument("--ns", type=float, default=0.02, help="Spin thermal occupation.")
    parser.add_argument("--gamma-cav", type=float, default=2.0e-4, help="Cavity bath coupling.")
    parser.add_argument("--kappa-spin", type=float, default=2.0e-4, help="Spin bath coupling.")
    parser.add_argument(
        "--kraus-mode",
        choices=["split_cayley", "paper_expm"],
        default="split_cayley",
        help="ERT Kraus branch implementation.",
    )
    parser.add_argument("--qutip-nsteps", type=int, default=10000, help="QuTiP integrator nsteps option.")
    parser.add_argument("--qutip-atol", type=float, default=1e-9, help="QuTiP integrator absolute tolerance.")
    parser.add_argument("--qutip-rtol", type=float, default=1e-8, help="QuTiP integrator relative tolerance.")
    parser.add_argument("--qutip-max-D", type=int, default=0, help="If >0, skip QuTiP for actual D above this value.")
    parser.add_argument("--skip-qutip", action="store_true", help="Benchmark ERT only. Errors will be NaN.")
    parser.add_argument("--repeats", type=int, default=1, help="Repeat each run and use median runtime.")
    parser.add_argument("--no-log-y", action="store_true", help="Use linear Y scale for plots.")
    parser.add_argument("--output-dir", type=str, default="benchmark_results_by_D", help="Directory for CSV and figures.")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.Nt < 2:
        raise ValueError("Nt must be at least 2")
    if any(rank < 1 for rank in args.ranks):
        raise ValueError("All ranks must be positive")

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "benchmark_ert_vs_qutip_by_D.csv"

    rows = run_benchmark(args)
    write_csv(rows, csv_path)

    print("\n=== Console summary ===")
    print(format_table(rows))
    print(f"\nSaved CSV: {csv_path}")

    time_png, err_png = plot_results(csv_path, output_dir, no_log_y=args.no_log_y)
    print(f"Saved time plot:  {time_png}")
    print(f"Saved error plot: {err_png}")


if __name__ == "__main__":
    main()
