#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Compare the ERT linear propagator with a QuTiP master-equation reference.

Run:
    python compare_ert_with_qutip.py

The script generates:
    ert_qutip_comparison.png
    ert_qutip_comparison_data.npz
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from ert_linear_prop_evol_optv6_safeplus import DissipativeERTPropagator, integrated_relative_error
from qutip_realization_thermal import run_qutip_reference, bose_occupation


def main() -> None:
    # -----------------------------
    # 1) Model parameters
    # -----------------------------
    N_cav = 15
    J = 5

    omega_c = 2.4 * 2.0 * np.pi
    omega_s0 = 3.6 * 2.0 * np.pi
    Lambda = 0.50 * 2.0 * np.pi
    omega_mod = 6.0 * 2.0 * np.pi
    phase = 0.0
    g = 0.01 / np.sqrt(2.0 * J) * 2.0 * np.pi

    # The notation follows WhatIsToBeDone.pdf:
    # gamma_cav is the cavity thermal bath coupling, kappa_spin is the spin bath coupling.
    gamma_cav = 2.0e-4
    kappa_spin = 2.0e-4

    # You can either set nT/ns directly or compute them from temperature.
    # Example for temperature usage:
    # temperature_cav = 0.0
    # temperature_spin = 0.0
    # nT = bose_occupation(omega_c, temperature_cav)
    # ns = bose_occupation(omega_s0, temperature_spin)
    nT = 0.05
    ns = 0.02

    # ERT settings.
    rank = 8
    kraus_mode = "split_cayley"   # use "paper_expm" for a slower debugging mode

    # Use a small enough dt because the ERT Kraus map is an infinitesimal map.
    tmax = 30
    Nt = 3601
    tlist = np.linspace(0.0, tmax, Nt)
    dt = tlist[1] - tlist[0]

    def Delta(t: float) -> float:
        return omega_s0 + Lambda * np.sin(omega_mod * t + phase)

    # -----------------------------
    # 2) QuTiP reference
    # -----------------------------
    print("Running QuTiP reference...")
    qutip_data = run_qutip_reference(
        N_cav=N_cav,
        J=J,
        omega_c=omega_c,
        omega_s0=omega_s0,
        Lambda=Lambda,
        omega_mod=omega_mod,
        phase=phase,
        g=g,
        gamma_cav=gamma_cav,
        kappa_spin=kappa_spin,
        nT=nT,
        ns=ns,
        tlist=tlist,
        nsteps=10000,
        atol=1e-9,
        rtol=1e-8,
        make_plots=False,
    )

    # -----------------------------
    # 3) ERT propagation
    # -----------------------------
    print("Running ERT propagator...")
    ert = DissipativeERTPropagator(
        J=J,
        N=N_cav,
        omega_c=omega_c,
        g=g,
        Delta=Delta,
        dt=dt,
        gamma_cav=gamma_cav,
        kappa_spin=kappa_spin,
        nT=nT,
        ns=ns,
        rank=rank,
        kraus_mode=kraus_mode,
        normalize_trace=True,
    )
    ert.set_thermal_initial_state(nT_initial=nT, ns_initial=ns)
    ert_data = ert.propagate(tlist, show_progress=True)

    # -----------------------------
    # 4) Error diagnostics
    # -----------------------------
    keys_for_error = ["VarX", "VarP", "n_cav", "Jz"]
    print("\nIntegrated relative errors:")
    errors = {}
    for key in keys_for_error:
        err = integrated_relative_error(qutip_data[key], ert_data[key], tlist)
        errors[key] = err
        print(f"  {key:>6s}: {err:.4e}")

    # -----------------------------
    # 5) Plots
    # -----------------------------
    fig, axes = plt.subplots(1, 1, figsize=(8.0, 5.0), sharex=True)

    axes.plot(tlist, qutip_data["VarX"], label="QuTiP Var(X)", linewidth=1.4)
    axes.plot(tlist, ert_data["VarX"], "--", label="ERT Var(X)", linewidth=1.2)
    #axes[0].plot(tlist, qutip_data["VarP"], label="QuTiP Var(P)", linewidth=1.4)
    #axes[0].plot(tlist, ert_data["VarP"], "--", label="ERT Var(P)", linewidth=1.2)
    axes.set_ylabel("Quadrature variance")
    axes.set_xlabel("t, [$2 \pi / \omega$]")
    axes.legend(loc="best", fontsize=8)
    """
    axes[1].plot(tlist, qutip_data["n_cav"], label=r"QuTiP $\langle n\rangle$", linewidth=1.4)
    axes[1].plot(tlist, ert_data["n_cav"], "--", label=r"ERT $\langle n\rangle$", linewidth=1.2)
    axes[1].set_ylabel(r"$\langle a^\dagger a\rangle$")
    axes[1].legend(loc="best", fontsize=8)

    axes[2].plot(tlist, qutip_data["Jz"], label=r"QuTiP $\langle J_z\rangle$", linewidth=1.4)
    axes[2].plot(tlist, ert_data["Jz"], "--", label=r"ERT $\langle J_z\rangle$", linewidth=1.2)
    axes[2].plot(tlist, ert_data["trace"], ":", label="ERT trace", linewidth=1.0)
    axes[2].set_xlabel("t")
    axes[2].set_ylabel(r"Spin / trace")
    axes[2].legend(loc="best", fontsize=8)
    """

    fig.tight_layout()
    fig.savefig("ert_qutip_comparison.png", dpi=180)
    print("\nSaved figure: ert_qutip_comparison.png")

    save_dict = {}
    for key, value in qutip_data.items():
        save_dict[f"qutip_{key}"] = value
    for key, value in ert_data.items():
        save_dict[f"ert_{key}"] = value
    for key, value in errors.items():
        save_dict[f"error_{key}"] = np.array(value)
    np.savez("ert_qutip_comparison_data.npz", **save_dict)
    print("Saved data:   ert_qutip_comparison_data.npz")

    plt.show()


if __name__ == "__main__":
    main()
