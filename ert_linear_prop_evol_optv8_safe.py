#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ERT + linear split-operator propagator for the dissipative Tavis-Cummings/Rabi model.

The code extends the user's unitary linear propagator by adding the Ensemble Rank
Truncation (ERT) construction from Phys. Rev. Research 3, 013017 (2021).

Master equation implemented here, in hbar = 1 units:

    d rho / dt = -i[H(t), rho]
        + gamma_cav/2 * (1+nT) * (2 a rho a^dag - {a^dag a, rho})
        + gamma_cav/2 * nT     * (2 a^dag rho a - {a a^dag, rho})
        + kappa_spin/2 * (1+ns) * (2 J_- rho J_+ - {J_+ J_-, rho})
        + kappa_spin/2 * ns     * (2 J_+ rho J_- - {J_- J_+, rho})

with

    H(t) = omega_c a^dag a + Delta(t) J_z
           + g (a + a^dag) (J_- + J_+).

The Hamiltonian part is propagated by the same Cayley/Thomas tridiagonal split as
in new_linear_prop_eval.py.  For the ERT Kraus branches, the dissipative/noise
operator uses the original non-Strang ordering from the first implementation:
exp[-K dt A_k^dag A_k / 2], then exp[K dt A_k^2 / 2], then
exp(+- i sqrt(K dt) A_k).  The ladder part exp(+- i sqrt(K dt) A_k) is still
applied by a Cayley transform in a basis in which the ladder operator is
tridiagonal.  The weak-damping factors exp[-K dt A_k^dag A_k / 2] and
exp[K dt A_k^2 / 2] can be evaluated either exactly/Cayley or by a small-rate
linear/quadratic polynomial approximation.  The default is an automatic safe
choice based on eta = max(K*dt*A^dag*A/2).  Version 8 additionally moves the
common final Hamiltonian half-step after ERT truncation and avoids recomputing
the sign-independent damping/A^2 block for the two noise signs.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import eigh, norm, solve_banded
from scipy.sparse import csc_matrix, diags, identity
from scipy.sparse.linalg import expm_multiply, spsolve
from tqdm import tqdm

ComplexArray = NDArray[np.complex128]
RealArray = NDArray[np.float64]

__version__ = "optv6_safeplus_scratch"


def _as_2d_columns(wf: ComplexArray) -> Tuple[ComplexArray, bool]:
    """Return wf as a (dim, nrhs) complex array and whether the input was 1D."""
    arr = np.asarray(wf, dtype=complex)
    was_1d = (arr.ndim == 1)
    if was_1d:
        return arr.reshape(-1, 1), True
    if arr.ndim != 2:
        raise ValueError("wavefunction array must be one- or two-dimensional")
    return arr, False


def _restore_shape(out: ComplexArray, was_1d: bool) -> ComplexArray:
    return out[:, 0].copy() if was_1d else out


def _tridiagonal_matmul(dl: NDArray, d0: NDArray, du: NDArray, wf: ComplexArray) -> ComplexArray:
    """Matrix product with a tridiagonal operator represented by its diagonals."""
    W, was_1d = _as_2d_columns(wf)
    Y = d0[:, None] * W
    if du.size:
        Y[:-1, :] += du[:, None] * W[1:, :]
    if dl.size:
        Y[1:, :] += dl[:, None] * W[:-1, :]
    return _restore_shape(Y, was_1d)


def _second_banded_matmul(
    dl2: NDArray,
    dl1: NDArray,
    d0: NDArray,
    du1: NDArray,
    du2: NDArray,
    wf: ComplexArray,
) -> ComplexArray:
    """Matrix product with a banded operator with offsets -2,-1,0,+1,+2."""
    W, was_1d = _as_2d_columns(wf)
    Y = d0[:, None] * W
    if du1.size:
        Y[:-1, :] += du1[:, None] * W[1:, :]
    if du2.size:
        Y[:-2, :] += du2[:, None] * W[2:, :]
    if dl1.size:
        Y[1:, :] += dl1[:, None] * W[:-1, :]
    if dl2.size:
        Y[2:, :] += dl2[:, None] * W[:-2, :]
    return _restore_shape(Y, was_1d)


def tridiag_to_ab(dl: NDArray, d0: NDArray, du: NDArray) -> NDArray:
    """Convert lower/main/upper diagonals to scipy.linalg.solve_banded format."""
    d0 = np.asarray(d0)
    n = d0.size
    ab = np.zeros((3, n), dtype=np.result_type(dl, d0, du, complex))
    ab[0, 1:] = du
    ab[1, :] = d0
    ab[2, :-1] = dl
    return ab


def second_band_to_ab(dl2: NDArray, dl1: NDArray, d0: NDArray, du1: NDArray, du2: NDArray) -> NDArray:
    """Convert -2,-1,0,+1,+2 diagonals to solve_banded((2,2), ...) format."""
    d0 = np.asarray(d0)
    n = d0.size
    ab = np.zeros((5, n), dtype=np.result_type(dl2, dl1, d0, du1, du2, complex))
    ab[0, 2:] = du2
    ab[1, 1:] = du1
    ab[2, :] = d0
    ab[3, :-1] = dl1
    ab[4, :-2] = dl2
    return ab


def extract_tridiag_diags(op) -> Tuple[NDArray, NDArray, NDArray]:
    """Return lower/main/upper diagonals of a tridiagonal sparse operator."""
    op = op.tocsr()
    return (
        np.asarray(op.diagonal(-1), dtype=complex),
        np.asarray(op.diagonal(0), dtype=complex),
        np.asarray(op.diagonal(1), dtype=complex),
    )


def extract_second_band_diags(op) -> Tuple[NDArray, NDArray, NDArray, NDArray, NDArray]:
    """Return -2,-1,0,+1,+2 diagonals of a sparse operator."""
    op = op.tocsr()
    return (
        np.asarray(op.diagonal(-2), dtype=complex),
        np.asarray(op.diagonal(-1), dtype=complex),
        np.asarray(op.diagonal(0), dtype=complex),
        np.asarray(op.diagonal(1), dtype=complex),
        np.asarray(op.diagonal(2), dtype=complex),
    )


def cayley_tridiagonal_diags_apply(
    dl: NDArray,
    d0: NDArray,
    du: NDArray,
    coeff: complex,
    wf: ComplexArray,
) -> ComplexArray:
    """
    Apply Cayley approximation to exp(coeff * op), where op is tridiagonal.

    Supports both a single RHS vector with shape (dim,) and a batch of RHS
    vectors with shape (dim, nrhs).  The batched path is the main optimized ERT
    path and avoids Python loops over the ERT rank.
    """
    W, was_1d = _as_2d_columns(wf)
    alpha = 0.5 * coeff
    OW = _tridiagonal_matmul(dl, d0, du, W)
    rhs = W + alpha * OW
    ab = tridiag_to_ab(-alpha * dl, 1.0 - alpha * d0, -alpha * du)
    out = solve_banded((1, 1), ab, rhs, check_finite=False)
    return _restore_shape(out, was_1d)


def cayley_second_banded_diags_apply(
    dl2: NDArray,
    dl1: NDArray,
    d0: NDArray,
    du1: NDArray,
    du2: NDArray,
    coeff: complex,
    wf: ComplexArray,
) -> ComplexArray:
    """
    Apply Cayley approximation to exp(coeff * op), where op has bandwidth 2.

    Supports a vector or a matrix of RHS columns.  This is used for A^2 in the
    ERT hot loop.
    """
    W, was_1d = _as_2d_columns(wf)
    alpha = 0.5 * coeff
    OW = _second_banded_matmul(dl2, dl1, d0, du1, du2, W)
    rhs = W + alpha * OW
    ab = second_band_to_ab(-alpha * dl2, -alpha * dl1, 1.0 - alpha * d0, -alpha * du1, -alpha * du2)
    out = solve_banded((2, 2), ab, rhs, check_finite=False)
    return _restore_shape(out, was_1d)


def cayley_tridiagonal_cached_ab_apply(
    dl: NDArray,
    d0: NDArray,
    du: NDArray,
    coeff: complex,
    ab_lhs: NDArray,
    wf: ComplexArray,
) -> ComplexArray:
    """Apply tridiagonal Cayley using a prebuilt banded LHS matrix."""
    W, was_1d = _as_2d_columns(wf)
    alpha = 0.5 * coeff
    rhs = W + alpha * _tridiagonal_matmul(dl, d0, du, W)
    out = solve_banded((1, 1), ab_lhs, rhs, check_finite=False)
    return _restore_shape(out, was_1d)


def cayley_second_banded_cached_ab_apply(
    dl2: NDArray,
    dl1: NDArray,
    d0: NDArray,
    du1: NDArray,
    du2: NDArray,
    coeff: complex,
    ab_lhs: NDArray,
    wf: ComplexArray,
) -> ComplexArray:
    """Apply bandwidth-2 Cayley using a prebuilt banded LHS matrix."""
    W, was_1d = _as_2d_columns(wf)
    alpha = 0.5 * coeff
    rhs = W + alpha * _second_banded_matmul(dl2, dl1, d0, du1, du2, W)
    out = solve_banded((2, 2), ab_lhs, rhs, check_finite=False)
    return _restore_shape(out, was_1d)


def cayley_tridiagonal_apply(op, coeff: complex, wf: ComplexArray) -> ComplexArray:
    """
    Compatibility wrapper: apply Cayley approximation to exp(coeff * op) for a
    tridiagonal sparse operator.  Supports vector and batch RHS.
    """
    dl, d0, du = extract_tridiag_diags(op)
    return cayley_tridiagonal_diags_apply(dl, d0, du, coeff=coeff, wf=wf)


def cayley_sparse_apply(op, coeff: complex, wf: ComplexArray) -> ComplexArray:
    """Sparse Cayley approximation to exp(coeff * op), kept as a generic fallback."""
    op = op.tocsc()
    dim = op.shape[0]
    W, was_1d = _as_2d_columns(wf)
    if W.shape[0] != dim:
        raise ValueError("wf has incompatible shape")
    I = identity(dim, dtype=complex, format="csc")
    lhs = I - 0.5 * coeff * op
    rhs = (I + 0.5 * coeff * op) @ W
    if was_1d:
        return spsolve(lhs, rhs[:, 0])
    cols = [spsolve(lhs, rhs[:, k]) for k in range(rhs.shape[1])]
    return np.column_stack(cols)


def cayley_banded_second_apply(op, coeff: complex, wf: ComplexArray) -> ComplexArray:
    """
    Apply the Cayley approximation to exp(coeff * op) for a second-neighbour
    ladder-square operator in its natural ordering.  Supports vector and batch RHS.
    """
    op = op.tocsr()
    n = op.shape[0]
    if n != op.shape[1]:
        raise ValueError("op must be square")
    W, was_1d = _as_2d_columns(wf)
    if W.shape[0] != n:
        raise ValueError("wf has incompatible shape")
    if op.nnz == 0:
        return np.asarray(wf, dtype=complex).copy()

    coo = op.tocoo()
    if np.any(np.abs(coo.row - coo.col) > 2):
        return cayley_sparse_apply(op, coeff=coeff, wf=wf)

    dl2, dl1, d0, du1, du2 = extract_second_band_diags(op)
    return cayley_second_banded_diags_apply(dl2, dl1, d0, du1, du2, coeff=coeff, wf=wf)


def bose_occupation(omega: float, temperature: float, *, hbar: float = 1.0, kB: float = 1.0) -> float:
    """
    Bose occupation nbar = 1 / (exp(hbar*omega/(kB*T)) - 1).

    Use temperature=0 for vacuum.  If you already want to specify nbar directly,
    do not call this helper; pass n_thermal explicitly to the propagator.
    """
    if temperature <= 0.0:
        return 0.0
    x = hbar * abs(float(omega)) / (kB * float(temperature))
    if x > 700.0:
        return 0.0
    return float(1.0 / np.expm1(x))


def truncated_bose_probabilities(dim: int, nbar: float) -> RealArray:
    """Thermal oscillator probabilities, normalized after Fock truncation."""
    if dim <= 0:
        raise ValueError("dim must be positive")
    if nbar <= 0.0:
        p = np.zeros(dim, dtype=float)
        p[0] = 1.0
        return p
    q = nbar / (1.0 + nbar)
    p = (1.0 - q) * q ** np.arange(dim, dtype=float)
    p /= p.sum()
    return p


def spin_thermal_probabilities(J: Union[int, float], nbar: float) -> Tuple[RealArray, RealArray]:
    """
    Diagonal thermal-like spin-J probabilities in the |J,m> basis.

    The excitation number is q_m = m + J, so at nbar=0 all weight is in m=-J.
    This matches the finite ladder used by the J_- / J_+ thermal Lindblad terms.

    Returns
    -------
    m_values : array in ascending order -J, ..., J
    probs    : probabilities in the same order.
    """
    J2 = int(round(2.0 * float(J)))
    if not np.isclose(J2, 2.0 * float(J)):
        raise ValueError("J must be integer or half-integer")
    m2_values = np.arange(-J2, J2 + 1, 2, dtype=int)
    m_values = 0.5 * m2_values.astype(float)
    if nbar <= 0.0:
        p = np.zeros_like(m_values, dtype=float)
        p[0] = 1.0
        return m_values, p
    r = nbar / (1.0 + nbar)
    excitations = (m_values + float(J)).astype(float)
    p = r ** excitations
    p /= p.sum()
    return m_values, p


class LinearHamiltonianPropagator:
    """
    The user's unitary linear split-operator propagator as a reusable object.

    The basis is sorted so that the RWA part H0 and the counter-rotating part V
    are tridiagonal in two different orderings.  Both Cayley factors are solved
    by scipy.linalg.solve_banded, i.e. the Thomas algorithm for tridiagonal
    systems.
    """

    def __init__(
        self,
        *,
        J: Union[int, float],
        N: int,
        omega_c: float,
        g: float,
        Delta: Callable[[float], float],
        dt: float,
        t: float = 0.0,
        semi_hpl_pri_approx: bool = False,
    ) -> None:
        self.J = float(J)
        self.J2 = int(round(2.0 * self.J))
        if not np.isclose(self.J2, 2.0 * self.J):
            raise ValueError("J must be integer or half-integer")
        self.N = int(N)
        self.omega_c = float(omega_c)
        self.g = float(g)
        self.Delta = Delta
        self.dt = float(dt)
        self.t = float(t)
        self.semi_hpl_pri_approx = bool(semi_hpl_pri_approx)

        self.m2_values = np.arange(-self.J2, self.J2 + 1, 2, dtype=int)
        self.m_values = 0.5 * self.m2_values.astype(float)

        n_grid, m2_grid = np.meshgrid(np.arange(self.N, dtype=int), self.m2_values)
        n = n_grid.reshape(-1)
        m2 = m2_grid.reshape(-1)
        m = 0.5 * m2.astype(float)

        # H0 ordering: n + m is conserved by a J_+ + a^dag J_-.
        primary_key = 2 * n + m2 + self.J2
        secondary_key = m2
        sorted_indices = np.lexsort((secondary_key, primary_key))
        self.n = np.ascontiguousarray(n[sorted_indices])
        self.m2 = np.ascontiguousarray(m2[sorted_indices])
        self.m = 0.5 * self.m2.astype(float)
        self.dim = self.n.size
        self.basis_H0: List[Tuple[int, int]] = list(zip(self.n.tolist(), self.m2.tolist()))
        self.index_H0: Dict[Tuple[int, int], int] = {state: i for i, state in enumerate(self.basis_H0)}

        self.H0 = self._build_H0_tridiagonal()

        # V ordering: n - m is conserved by a J_- + a^dag J_+.
        primary_key_v = 2 * self.n - self.m2
        secondary_key_v = self.m2
        sorted_indices_v = np.lexsort((secondary_key_v, primary_key_v))
        n_v = np.ascontiguousarray(self.n[sorted_indices_v])
        m2_v = np.ascontiguousarray(self.m2[sorted_indices_v])
        self.basis_V: List[Tuple[int, int]] = list(zip(n_v.tolist(), m2_v.tolist()))
        self.index_V: Dict[Tuple[int, int], int] = {state: i for i, state in enumerate(self.basis_V)}
        self.perm_H0_to_V = np.array([self.index_H0[state] for state in self.basis_V], dtype=int)
        self.perm_V_to_H0 = np.array([self.index_V[state] for state in self.basis_H0], dtype=int)
        self.V = self._build_V_tridiagonal(n_v, m2_v)

        # Cached tridiagonal data for batched Cayley solves in the hot loop.
        self.H0_diags = extract_tridiag_diags(self.H0)
        self.V_diags = extract_tridiag_diags(self.V)
        # Cache LHS banded matrices (I - coeff*O/2) for repeated fixed-dt Cayley solves.
        self._tri_cayley_ab_cache: Dict[Tuple[str, complex], NDArray] = {}

        self.wavefunction = np.zeros(self.dim, dtype=complex)
        self._build_basic_operators()

    def _spin_lower_amp(self, m: float) -> float:
        return float(np.sqrt(max(self.J * (self.J + 1.0) - m * (m - 1.0), 0.0)))

    def _spin_raise_amp(self, m: float) -> float:
        return float(np.sqrt(max(self.J * (self.J + 1.0) - m * (m + 1.0), 0.0)))

    def _build_H0_tridiagonal(self):
        n = self.n
        m = self.m
        diagonal = np.zeros_like(n, dtype=float)
        off = np.zeros(n.size - 1, dtype=float)

        idx = np.where((n[1:] == n[:-1] - 1) & (self.m2[1:] == self.m2[:-1] + 2))[0]
        if not self.semi_hpl_pri_approx:
            off[idx] = self.g * np.sqrt(n[idx] * (self.J * (self.J + 1.0) - m[idx] * (m[idx] + 1.0)))
        else:
            off[idx] = self.g * np.sqrt(n[idx] * self.J * (self.J + 1.0))

        idx = np.where((n[1:] == n[:-1] + 1) & (self.m2[1:] == self.m2[:-1] - 2))[0]
        if not self.semi_hpl_pri_approx:
            off[idx] = self.g * np.sqrt((n[idx] + 1) * (self.J * (self.J + 1.0) - m[idx] * (m[idx] - 1.0)))
        else:
            off[idx] = self.g * np.sqrt((n[idx] + 1) * self.J * (self.J + 1.0))

        return diags([off, diagonal, off], offsets=[-1, 0, 1], format="csr", dtype=complex)

    def _build_V_tridiagonal(self, n_v: NDArray[np.int_], m2_v: NDArray[np.int_]):
        m_v = 0.5 * m2_v.astype(float)
        off = np.zeros(n_v.size - 1, dtype=float)

        idx = np.where((n_v[1:] == n_v[:-1] - 1) & (m2_v[1:] == m2_v[:-1] - 2))[0]
        off[idx] = self.g * np.sqrt(n_v[idx] * (self.J * (self.J + 1.0) - m_v[idx] * (m_v[idx] - 1.0)))

        idx = np.where((n_v[1:] == n_v[:-1] + 1) & (m2_v[1:] == m2_v[:-1] + 2))[0]
        off[idx] = self.g * np.sqrt((n_v[idx] + 1) * (self.J * (self.J + 1.0) - m_v[idx] * (m_v[idx] + 1.0)))

        return diags([off, off], offsets=[-1, 1], format="csr", dtype=complex)

    def _build_sparse_from_transitions(self, transitions: Iterable[Tuple[int, int, complex]]):
        rows, cols, data = [], [], []
        for row, col, value in transitions:
            rows.append(row)
            cols.append(col)
            data.append(value)
        return csc_matrix((data, (rows, cols)), shape=(self.dim, self.dim), dtype=complex)

    def _build_basic_operators(self) -> None:
        trans_a = []
        trans_adag = []
        trans_Jm = []
        trans_Jp = []

        for col, (n, m2) in enumerate(self.basis_H0):
            m = 0.5 * m2
            if n > 0:
                row = self.index_H0[(n - 1, m2)]
                trans_a.append((row, col, np.sqrt(n)))
            if n < self.N - 1:
                row = self.index_H0[(n + 1, m2)]
                trans_adag.append((row, col, np.sqrt(n + 1)))
            if m2 > -self.J2:
                row = self.index_H0[(n, m2 - 2)]
                trans_Jm.append((row, col, self._spin_lower_amp(m)))
            if m2 < self.J2:
                row = self.index_H0[(n, m2 + 2)]
                trans_Jp.append((row, col, self._spin_raise_amp(m)))

        self.a = self._build_sparse_from_transitions(trans_a)
        self.adag = self._build_sparse_from_transitions(trans_adag)
        self.Jm = self._build_sparse_from_transitions(trans_Jm)
        self.Jp = self._build_sparse_from_transitions(trans_Jp)

        # Fast observable metadata.  These arrays let record_observables() compute
        # X, P, X^2 and P^2 without sparse matrix-vector products.  The sparse
        # operators are still kept for compatibility and generic expectation(op).
        self.a_rows = np.asarray([r for r, _, _ in trans_a], dtype=int)
        self.a_cols = np.asarray([c for _, c, _ in trans_a], dtype=int)
        self.a_vals = np.asarray([v for _, _, v in trans_a], dtype=complex)
        trans_a2 = []
        for col, (n, m2) in enumerate(self.basis_H0):
            if n > 1:
                row = self.index_H0[(n - 2, m2)]
                trans_a2.append((row, col, np.sqrt(n * (n - 1))))
        self.a2_rows = np.asarray([r for r, _, _ in trans_a2], dtype=int)
        self.a2_cols = np.asarray([c for _, c, _ in trans_a2], dtype=int)
        self.a2_vals = np.asarray([v for _, _, v in trans_a2], dtype=complex)
        self.n_diag = self.n.astype(float)
        self.m_diag = self.m.astype(float)
        # For the truncated oscillator a a^dag is diag(n+1) except at the top
        # cutoff level, where truncated a^dag has no outgoing state.
        self.aadag_diag = np.where(self.n < self.N - 1, self.n + 1.0, 0.0).astype(float)

        self.Jz = diags(self.m, 0, format="csc", dtype=complex)
        self.n_op = diags(self.n.astype(float), 0, format="csc", dtype=complex)
        self.X = 0.5 * (self.a + self.adag)
        self.P = (self.a - self.adag) / (1j * 2.0)
        self.X2 = self.X @ self.X
        self.P2 = self.P @ self.P
        self.H_static_no_detuning = self.omega_c * self.n_op + self.g * ((self.a + self.adag) @ (self.Jm + self.Jp))

    def _get_tridiag_cayley_ab(self, which: str, coeff: complex) -> NDArray:
        """Return cached banded LHS for Cayley solve with H0 or V."""
        c = complex(coeff)
        key = (which, c)
        ab = self._tri_cayley_ab_cache.get(key)
        if ab is None:
            if which == "H0":
                dl, d0, du = self.H0_diags
            elif which == "V":
                dl, d0, du = self.V_diags
            else:
                raise ValueError(f"Unknown tridiagonal operator {which!r}")
            alpha = 0.5 * c
            ab = tridiag_to_ab(-alpha * dl, 1.0 - alpha * d0, -alpha * du)
            self._tri_cayley_ab_cache[key] = ab
        return ab

    def _cayley_tridiagonal_cached_apply(self, which: str, coeff: complex, wf: ComplexArray) -> ComplexArray:
        if which == "H0":
            dl, d0, du = self.H0_diags
        elif which == "V":
            dl, d0, du = self.V_diags
        else:
            raise ValueError(f"Unknown tridiagonal operator {which!r}")
        ab = self._get_tridiag_cayley_ab(which, coeff)
        return cayley_tridiagonal_cached_ab_apply(dl, d0, du, coeff=coeff, ab_lhs=ab, wf=wf)

    def full_hamiltonian_sparse(self, t_mid: float):
        """Sparse H(t_mid), used only for optional exact expm_multiply Kraus mode."""
        return self.H_static_no_detuning + self.Delta(t_mid) * self.Jz

    def apply_batch(self, wf: ComplexArray, *, dt: Optional[float] = None, t: Optional[float] = None, normalize: bool = False) -> ComplexArray:
        """Apply one split-operator Hamiltonian step to one vector or a matrix of RHS vectors."""
        dt = self.dt if dt is None else float(dt)
        t0 = self.t if t is None else float(t)
        t_mid = t0 + 0.5 * dt

        W, was_1d = _as_2d_columns(wf)
        out = np.asarray(W, dtype=complex).copy()

        expD = np.exp(-0.25j * dt * (self.omega_c * self.n + self.Delta(t_mid) * self.m))
        out *= expD[:, None]

        alpha = 1j * dt / 4.0
        out = self._cayley_tridiagonal_cached_apply("H0", coeff=-2.0 * alpha, wf=out)

        out *= expD[:, None]

        out_v = out[self.perm_H0_to_V, :]
        out_v = self._cayley_tridiagonal_cached_apply("V", coeff=-1j * dt, wf=out_v)
        out = out_v[self.perm_V_to_H0, :]

        out *= expD[:, None]

        out = self._cayley_tridiagonal_cached_apply("H0", coeff=-2.0 * alpha, wf=out)

        out *= expD[:, None]

        if normalize:
            norms = np.sqrt(np.sum(np.abs(out) ** 2, axis=0))
            nz = norms > 0
            out[:, nz] /= norms[nz][None, :]

        return _restore_shape(out, was_1d)

    def apply(self, wf: ComplexArray, *, dt: Optional[float] = None, t: Optional[float] = None, normalize: bool = False) -> ComplexArray:
        """Apply one split-operator Hamiltonian step to an arbitrary wavefunction."""
        return self.apply_batch(wf, dt=dt, t=t, normalize=normalize)

    def single_step_propagation(self) -> ComplexArray:
        """Compatibility wrapper reproducing the original mutable API."""
        self.wavefunction = self.apply(self.wavefunction, dt=self.dt, t=self.t, normalize=True)
        self.t += self.dt
        return self.wavefunction

    def set_wavefunction(self, wavefunc: Union[ComplexArray, Callable[[NDArray, NDArray], NDArray]]):
        if isinstance(wavefunc, np.ndarray):
            if wavefunc.shape != self.wavefunction.shape:
                raise ValueError("The grid size does not match the wavefunction")
            self.wavefunction = wavefunc.astype(complex).copy()
        else:
            self.wavefunction = np.asarray(wavefunc(self.n, self.m), dtype=complex)
        nrm = norm(self.wavefunction)
        if nrm == 0:
            raise ValueError("Initial wavefunction has zero norm")
        self.wavefunction /= nrm
        return self

    def get_qutip_index(self) -> NDArray[np.int_]:
        """Array such that psi_qutip = psi_H0[get_qutip_index()]."""
        qutip_states = [(n, m2) for n in range(self.N) for m2 in range(self.J2, -self.J2 - 1, -2)]
        return np.array([self.index_H0[state] for state in qutip_states], dtype=int)


@dataclass
class CollapseChannel:
    name: str
    op: csc_matrix
    natural_order: str
    perm_H0_to_order: NDArray[np.int_]
    perm_order_to_H0: NDArray[np.int_]
    op_in_order: csc_matrix
    op2: csc_matrix
    op2_in_order: csc_matrix
    adag_a_diag: RealArray
    op_diags: Tuple[NDArray, NDArray, NDArray]
    op2_diags: Tuple[NDArray, NDArray, NDArray, NDArray, NDArray]
    op2_has_terms: bool


class DissipativeERTPropagator:
    """
    ERT solver for dissipative Tavis-Cummings/Rabi evolution.

    Internally, the ensemble is stored as a dense matrix Psi with shape
    (dim, rank_used), where each column is one unnormalised ERT vector.  The
    public ``ensemble`` attribute is preserved as a compatibility property that
    returns/accepts a list of vectors.
    """

    def __init__(
        self,
        *,
        J: Union[int, float],
        N: int,
        omega_c: float,
        g: float,
        Delta: Callable[[float], float],
        dt: float,
        gamma_cav: float = 0.0,
        kappa_spin: float = 0.0,
        nT: float = 0.0,
        ns: float = 0.0,
        rank: int = 8,
        t: float = 0.0,
        semi_hpl_pri_approx: bool = False,
        kraus_mode: str = "split_cayley",
        normalize_trace: bool = True,
        weak_damping_approx: str = "auto",
        weak_damping_linear_eta: float = 1.0e-4,
        weak_damping_quadratic_eta: float = 1.0e-2,
    ) -> None:
        self.ham = LinearHamiltonianPropagator(
            J=J,
            N=N,
            omega_c=omega_c,
            g=g,
            Delta=Delta,
            dt=dt,
            t=t,
            semi_hpl_pri_approx=semi_hpl_pri_approx,
        )
        self.J = self.ham.J
        self.N = self.ham.N
        self.dt = float(dt)
        self.t = float(t)
        self.rank = int(rank)
        self.gamma_cav = float(gamma_cav)
        self.kappa_spin = float(kappa_spin)
        self.nT = float(nT)
        self.ns = float(ns)
        self.kraus_mode = kraus_mode
        self.normalize_trace = bool(normalize_trace)
        self.weak_damping_approx = str(weak_damping_approx).lower()
        self.weak_damping_linear_eta = float(weak_damping_linear_eta)
        self.weak_damping_quadratic_eta = float(weak_damping_quadratic_eta)
        if self.weak_damping_approx not in {"exact", "linear", "quadratic", "auto"}:
            raise ValueError("weak_damping_approx must be 'exact', 'linear', 'quadratic', or 'auto'")
        if self.weak_damping_linear_eta < 0.0 or self.weak_damping_quadratic_eta < 0.0:
            raise ValueError("weak_damping eta thresholds must be non-negative")
        if self.rank < 1:
            raise ValueError("rank must be positive")
        if self.kraus_mode not in {"split_cayley", "paper_expm"}:
            raise ValueError("kraus_mode must be 'split_cayley' or 'paper_expm'")

        self.channels: List[CollapseChannel] = []
        self._build_collapse_channels()
        self._Psi: ComplexArray = np.zeros((self.dim, 0), dtype=complex)
        self.history: Dict[str, List[float]] = {}
        # Caches for fixed-dt ERT hot-loop factors.  Keys include id(channel) and coeff/dt,
        # so these remain safe if propagate() later uses another uniform dt.
        self._channel_damping_cache: Dict[Tuple[int, int, float, str], RealArray] = {}
        self._channel_op_ab_cache: Dict[Tuple[int, complex], NDArray] = {}
        self._channel_op2_ab_cache: Dict[Tuple[int, complex], NDArray] = {}
        # Reusable work buffers. This avoids allocating the large branch matrix
        # at every ERT step; it does not change any numerical operation.
        self._scratch_complex: Dict[str, ComplexArray] = {}

    @property
    def dim(self) -> int:
        return self.ham.dim

    @property
    def ensemble(self) -> List[ComplexArray]:
        """Compatibility view of the internal matrix ensemble as a list of vectors."""
        return [self._Psi[:, k].copy() for k in range(self._Psi.shape[1])]

    @ensemble.setter
    def ensemble(self, value: Sequence[ComplexArray]) -> None:
        if value is None or len(value) == 0:
            self._Psi = np.zeros((self.dim, 0), dtype=complex)
            return
        cols = [np.asarray(v, dtype=complex).reshape(-1) for v in value]
        for v in cols:
            if v.shape != (self.dim,):
                raise ValueError("Ensemble vector has wrong dimension")
        self._Psi = np.column_stack(cols)

    def _rank_used(self) -> int:
        return int(self._Psi.shape[1])

    def _has_ensemble(self) -> bool:
        return self._Psi.shape[1] > 0

    def _get_complex_scratch(self, name: str, shape: Tuple[int, int]) -> ComplexArray:
        """Return a reusable complex work array of the requested shape."""
        arr = self._scratch_complex.get(name)
        if arr is None or arr.shape != shape:
            arr = np.empty(shape, dtype=complex)
            self._scratch_complex[name] = arr
        return arr

    def _make_ordering(self, natural_order: str) -> Tuple[NDArray[np.int_], NDArray[np.int_], List[Tuple[int, int]]]:
        states = self.ham.basis_H0.copy()
        if natural_order == "cavity":
            states.sort(key=lambda s: (s[1], s[0]))
        elif natural_order == "spin":
            states.sort(key=lambda s: (s[0], s[1]))
        else:
            raise ValueError(f"Unknown natural_order={natural_order!r}")
        index_order = {state: i for i, state in enumerate(states)}
        perm_H0_to_order = np.array([self.ham.index_H0[state] for state in states], dtype=int)
        perm_order_to_H0 = np.array([index_order[state] for state in self.ham.basis_H0], dtype=int)
        return perm_H0_to_order, perm_order_to_H0, states

    @staticmethod
    def _transform_operator_to_order(op: csc_matrix, perm_H0_to_order: NDArray[np.int_]) -> csc_matrix:
        return op[perm_H0_to_order, :][:, perm_H0_to_order].tocsc()

    def _add_channel(self, name: str, op: csc_matrix, natural_order: str) -> None:
        perm_to, perm_from, _ = self._make_ordering(natural_order)
        op = op.tocsc()
        op_order = self._transform_operator_to_order(op, perm_to)
        op2 = (op @ op).tocsc()
        op2_order = self._transform_operator_to_order(op2, perm_to)
        adag_a = (op.conjugate().transpose() @ op).tocsc()

        op_diags = extract_tridiag_diags(op_order)
        op2_diags = extract_second_band_diags(op2_order)
        op2_has_terms = bool(op2.nnz > 0)

        # Safety check: optimized A^2 path assumes no entries outside bandwidth 2.
        if op2_has_terms:
            coo = op2_order.tocoo()
            if np.any(np.abs(coo.row - coo.col) > 2):
                # Keep generic sparse fallback possible through op2_in_order.
                pass

        self.channels.append(
            CollapseChannel(
                name=name,
                op=op,
                natural_order=natural_order,
                perm_H0_to_order=perm_to,
                perm_order_to_H0=perm_from,
                op_in_order=op_order,
                op2=op2,
                op2_in_order=op2_order,
                adag_a_diag=np.asarray(adag_a.diagonal().real, dtype=float),
                op_diags=op_diags,
                op2_diags=op2_diags,
                op2_has_terms=op2_has_terms,
            )
        )

    def _build_collapse_channels(self) -> None:
        if self.gamma_cav > 0.0:
            rate_down = self.gamma_cav * (1.0 + self.nT)
            if rate_down > 0.0:
                self._add_channel("sqrt(gamma_cav*(1+nT))*a", np.sqrt(rate_down) * self.ham.a, "cavity")
            rate_up = self.gamma_cav * self.nT
            if rate_up > 0.0:
                self._add_channel("sqrt(gamma_cav*nT)*adag", np.sqrt(rate_up) * self.ham.adag, "cavity")
        if self.kappa_spin > 0.0:
            rate_down = self.kappa_spin * (1.0 + self.ns)
            if rate_down > 0.0:
                self._add_channel("sqrt(kappa_spin*(1+ns))*Jm", np.sqrt(rate_down) * self.ham.Jm, "spin")
            rate_up = self.kappa_spin * self.ns
            if rate_up > 0.0:
                self._add_channel("sqrt(kappa_spin*ns)*Jp", np.sqrt(rate_up) * self.ham.Jp, "spin")

    def set_ensemble_from_pure_state(self, wavefunc: Union[ComplexArray, Callable[[NDArray, NDArray], NDArray]]):
        if isinstance(wavefunc, np.ndarray):
            psi = wavefunc.astype(complex).copy()
            if psi.shape != (self.dim,):
                raise ValueError("Initial vector has wrong dimension")
        else:
            psi = np.asarray(wavefunc(self.ham.n, self.ham.m), dtype=complex)
        nrm = norm(psi)
        if nrm == 0.0:
            raise ValueError("Initial wavefunction has zero norm")
        self._Psi = (psi / nrm).reshape(self.dim, 1)
        return self

    def set_thermal_initial_state(self, *, nT_initial: Optional[float] = None, ns_initial: Optional[float] = None, cutoff: float = 0.0):
        """
        Initialise rho(0) as a diagonal product thermal state using top-rank components.

        This avoids constructing the full diagonal ensemble of O(dim) dense vectors.
        The selected components are renormalized to unit trace, as in the previous
        implementation after rank truncation.
        """
        nT0 = self.nT if nT_initial is None else float(nT_initial)
        ns0 = self.ns if ns_initial is None else float(ns_initial)
        p_cav = truncated_bose_probabilities(self.N, nT0)
        _, p_spin = spin_thermal_probabilities(self.J, ns0)

        spin_indices = ((self.ham.m2 + self.ham.J2) // 2).astype(int)
        probs = p_cav[self.ham.n] * p_spin[spin_indices]

        candidate_indices = np.flatnonzero(probs > float(cutoff))
        if candidate_indices.size == 0:
            raise ValueError("Thermal initial ensemble is empty; lower cutoff")

        R = min(self.rank, int(candidate_indices.size))
        candidate_probs = probs[candidate_indices]
        if candidate_indices.size > R:
            local_top = np.argpartition(candidate_probs, -R)[-R:]
            selected = candidate_indices[local_top]
        else:
            selected = candidate_indices

        selected = selected[np.argsort(probs[selected])[::-1]]
        retained_trace = float(np.sum(probs[selected]))
        total_trace_after_cutoff = float(np.sum(candidate_probs))

        Psi = np.zeros((self.dim, selected.size), dtype=complex)
        Psi[selected, np.arange(selected.size)] = np.sqrt(probs[selected])
        self._Psi = Psi

        self.history["thermal_retained_trace"] = [retained_trace]
        self.history["thermal_discarded_trace"] = [max(0.0, 1.0 - retained_trace)]
        self.history["thermal_trace_after_cutoff"] = [total_trace_after_cutoff]
        self._renormalize_trace()
        return self

    def density_trace(self) -> float:
        return float(np.sum(np.abs(self._Psi) ** 2))

    def _renormalize_trace(self) -> None:
        tr = self.density_trace()
        if tr <= 0.0:
            raise FloatingPointError("ERT ensemble trace became non-positive")
        self._Psi *= 1.0 / np.sqrt(tr)

    def truncate(self, *, force: bool = False) -> None:
        """PCA/rank truncation step of ERT, operating directly on the Psi matrix."""
        L = self._rank_used()
        if L == 0:
            raise ValueError("The ensemble is empty")
        if (not force) and L <= self.rank:
            return
        R = min(self.rank, L)
        Psi = self._Psi
        S = Psi.conjugate().T @ Psi
        # Hermitize to suppress tiny round-off anti-Hermitian parts.
        S = 0.5 * (S + S.conjugate().T)
        try:
            # Only request the largest R eigenpairs. scipy returns ascending order.
            evals, evecs = eigh(S, subset_by_index=[L - R, L - 1], check_finite=False)
        except TypeError:
            evals, evecs = eigh(S, check_finite=False)
            idx = np.argsort(evals)[-R:]
            evecs = evecs[:, idx]
            evals = evals[idx]
        order = np.argsort(evals)[::-1]
        evecs = evecs[:, order]
        self._Psi = Psi @ evecs

    def _weak_damping_mode_for_channel(self, channel: CollapseChannel, K: int, dt: float) -> str:
        """Choose exact/linear/quadratic handling of O(dt*rate) damping factors."""
        requested = self.weak_damping_approx
        if requested != "auto":
            return requested
        eta = 0.5 * float(K) * float(dt) * float(np.max(channel.adag_a_diag)) if channel.adag_a_diag.size else 0.0
        # Keep diagnostics lightweight and overwrite each call; useful for sanity checks.
        self.history["weak_damping_eta_max"] = [max(eta, self.history.get("weak_damping_eta_max", [0.0])[-1])]
        if eta <= self.weak_damping_linear_eta:
            return "linear"
        if eta <= self.weak_damping_quadratic_eta:
            return "quadratic"
        return "exact"

    def _get_channel_damping(self, channel: CollapseChannel, K: int, dt: float, mode: Optional[str] = None) -> RealArray:
        """Return exp[-K dt A^dag A/2] or its weak-damping polynomial approximation."""
        if mode is None:
            mode = self._weak_damping_mode_for_channel(channel, K, dt)
        key = (id(channel), int(K), float(dt), str(mode))
        val = self._channel_damping_cache.get(key)
        if val is None:
            x = 0.5 * K * dt * channel.adag_a_diag
            if mode == "exact":
                val = np.exp(-x)
            elif mode == "linear":
                val = 1.0 - x
            elif mode == "quadratic":
                val = 1.0 - x + 0.5 * x * x
            else:
                raise ValueError(f"Unknown weak damping mode {mode!r}")
            self._channel_damping_cache[key] = val
        return val

    def _apply_A2_weak_batch(self, wf: ComplexArray, channel: CollapseChannel, coeff: complex, mode: str) -> ComplexArray:
        """Apply exp(coeff*A^2) exactly/Cayley or by weak-damping polynomial approximation."""
        if not channel.op2_has_terms:
            return np.asarray(wf, dtype=complex).copy()
        if mode == "exact":
            return self._apply_A2_cayley_banded_batch(wf, channel, coeff=coeff)

        out_order = wf[channel.perm_H0_to_order, :]
        dl2, dl1, d0, du1, du2 = channel.op2_diags
        A2W = _second_banded_matmul(dl2, dl1, d0, du1, du2, out_order)
        out_order = out_order + coeff * A2W
        if mode == "quadratic":
            A4W = _second_banded_matmul(dl2, dl1, d0, du1, du2, A2W)
            out_order = out_order + 0.5 * (coeff * coeff) * A4W
        elif mode != "linear":
            raise ValueError(f"Unknown weak damping mode {mode!r}")
        return out_order[channel.perm_order_to_H0, :]

    def _get_channel_op_ab(self, channel: CollapseChannel, coeff: complex) -> NDArray:
        key = (id(channel), complex(coeff))
        ab = self._channel_op_ab_cache.get(key)
        if ab is None:
            dl, d0, du = channel.op_diags
            alpha = 0.5 * complex(coeff)
            ab = tridiag_to_ab(-alpha * dl, 1.0 - alpha * d0, -alpha * du)
            self._channel_op_ab_cache[key] = ab
        return ab

    def _get_channel_op2_ab(self, channel: CollapseChannel, coeff: complex) -> NDArray:
        key = (id(channel), complex(coeff))
        ab = self._channel_op2_ab_cache.get(key)
        if ab is None:
            dl2, dl1, d0, du1, du2 = channel.op2_diags
            alpha = 0.5 * complex(coeff)
            ab = second_band_to_ab(-alpha * dl2, -alpha * dl1, 1.0 - alpha * d0, -alpha * du1, -alpha * du2)
            self._channel_op2_ab_cache[key] = ab
        return ab

    def _cayley_channel_op_cached_apply(self, wf_order: ComplexArray, channel: CollapseChannel, coeff: complex) -> ComplexArray:
        dl, d0, du = channel.op_diags
        ab = self._get_channel_op_ab(channel, coeff)
        return cayley_tridiagonal_cached_ab_apply(dl, d0, du, coeff=coeff, ab_lhs=ab, wf=wf_order)

    def _cayley_channel_op2_cached_apply(self, wf_order: ComplexArray, channel: CollapseChannel, coeff: complex) -> ComplexArray:
        dl2, dl1, d0, du1, du2 = channel.op2_diags
        ab = self._get_channel_op2_ab(channel, coeff)
        return cayley_second_banded_cached_ab_apply(dl2, dl1, d0, du1, du2, coeff=coeff, ab_lhs=ab, wf=wf_order)

    def _apply_A2_cayley_banded_batch(self, wf: ComplexArray, channel: CollapseChannel, coeff: complex) -> ComplexArray:
        """Apply exp(coeff * A^2) by a five-banded Cayley solve in natural order."""
        if not channel.op2_has_terms:
            return np.asarray(wf, dtype=complex).copy()
        out_order = wf[channel.perm_H0_to_order, :]
        # Use cached diagonals and cached banded LHS; solve all RHS columns at once.
        out_order = self._cayley_channel_op2_cached_apply(out_order, channel, coeff=coeff)
        return out_order[channel.perm_order_to_H0, :]

    def _apply_A2_cayley_banded(self, wf: ComplexArray, channel: CollapseChannel, coeff: complex) -> ComplexArray:
        """Compatibility wrapper for a single vector."""
        W, was_1d = _as_2d_columns(wf)
        out = self._apply_A2_cayley_banded_batch(W, channel, coeff=coeff)
        return _restore_shape(out, was_1d)

    def _apply_channel_split_cayley_batch(self, Psi_half: ComplexArray, channel: CollapseChannel, sign: int) -> ComplexArray:
        """
        Apply the non-Strang ERT channel branch to a whole rank block.

        The input is already U_H(dt/2) applied to the current ensemble.  The final
        U_H(dt/2) is deliberately applied outside this function to all branches at
        once.
        """
        K = len(self.channels)
        dt = self.dt
        weak_mode = self._weak_damping_mode_for_channel(channel, K, dt)
        out = self._get_channel_damping(channel, K, dt, mode=weak_mode)[:, None] * Psi_half

        if channel.op2_has_terms:
            out = self._apply_A2_weak_batch(out, channel, coeff=0.5 * K * dt, mode=weak_mode)

        out_order = out[channel.perm_H0_to_order, :]
        out_order = self._cayley_channel_op_cached_apply(
            out_order,
            channel,
            coeff=sign * 1j * np.sqrt(K * dt),
        )
        return out_order[channel.perm_order_to_H0, :]

    def _apply_channel_split_cayley(self, psi: ComplexArray, channel: CollapseChannel, sign: int) -> ComplexArray:
        """Compatibility wrapper for a single-vector ERT branch."""
        K = len(self.channels)
        dt = self.dt
        out = self.ham.apply_batch(psi, dt=0.5 * dt, t=self.t, normalize=False)
        out2 = self._apply_channel_split_cayley_batch(out.reshape(self.dim, 1), channel, sign)
        out2 = self.ham.apply_batch(out2, dt=0.5 * dt, t=self.t + 0.5 * dt, normalize=False)
        return out2[:, 0]

    def _apply_channel_paper_expm(self, psi: ComplexArray, channel: CollapseChannel, sign: int) -> ComplexArray:
        K = len(self.channels)
        dt = self.dt
        H_mid = self.ham.full_hamiltonian_sparse(self.t + 0.5 * dt).tocsc()
        adag_a = channel.op.conjugate().transpose() @ channel.op
        D = 0.5 * K * (channel.op2 - adag_a)
        exponent = dt * (-1j * H_mid + D) + sign * 1j * np.sqrt(K * dt) * channel.op
        return expm_multiply(exponent, psi)

    def single_step(self) -> None:
        if not self._has_ensemble():
            raise ValueError("Initial ensemble was not set")

        if len(self.channels) == 0:
            self._Psi = self.ham.apply_batch(self._Psi, dt=self.dt, t=self.t, normalize=False)
            self.t += self.dt
            if self.normalize_trace:
                self._renormalize_trace()
            return

        K = len(self.channels)
        weight = 1.0 / np.sqrt(2.0 * K)

        if self.kraus_mode != "split_cayley":
            new_cols: List[ComplexArray] = []
            for r in range(self._rank_used()):
                psi = self._Psi[:, r]
                for channel in self.channels:
                    for sign in (-1, +1):
                        new_cols.append(weight * self._apply_channel_paper_expm(psi, channel, sign))
            self._Psi = np.column_stack(new_cols)
            self.truncate(force=False)
            if self.normalize_trace:
                self._renormalize_trace()
            self.t += self.dt
            return

        # First Hamiltonian half-step is common to all channels/signs.
        Psi_half = self.ham.apply_batch(self._Psi, dt=0.5 * self.dt, t=self.t, normalize=False)
        R0 = Psi_half.shape[1]
        branches = self._get_complex_scratch("branches", (self.dim, 2 * K * R0))

        block = 0
        sqrt_Kdt = np.sqrt(K * self.dt)
        a2_coeff = 0.5 * K * self.dt

        for channel in self.channels:
            # The damping and A^2 factors are sign-independent.  Compute them
            # once per channel and reuse for sign=-1 and sign=+1.
            weak_mode = self._weak_damping_mode_for_channel(channel, K, self.dt)
            base = self._get_channel_damping(channel, K, self.dt, mode=weak_mode)[:, None] * Psi_half

            if channel.op2_has_terms:
                base = self._apply_A2_weak_batch(
                    base,
                    channel,
                    coeff=a2_coeff,
                    mode=weak_mode,
                )

            base_order = base[channel.perm_H0_to_order, :]
            for sign in (-1, +1):
                B_order = self._cayley_channel_op_cached_apply(
                    base_order,
                    channel,
                    coeff=sign * 1j * sqrt_Kdt,
                )
                branches[:, block:block + R0] = weight * B_order[channel.perm_order_to_H0, :]
                block += R0

        # The final Hamiltonian half-step is common and unitary.  ERT truncation
        # is invariant under such a common rotation because (U Psi)^dag(U Psi) =
        # Psi^dag Psi.  Therefore we truncate first, reducing 2*K*R columns to R
        # columns, and only then apply the final half-step.
        self._Psi = branches
        self.truncate(force=False)
        self._Psi = self.ham.apply_batch(self._Psi, dt=0.5 * self.dt, t=self.t + 0.5 * self.dt, normalize=False)
        if self.normalize_trace:
            self._renormalize_trace()
        self.t += self.dt

    def expectation(self, op) -> complex:
        if not self._has_ensemble():
            return 0.0 + 0.0j
        OPsi = op @ self._Psi
        return np.vdot(self._Psi, OPsi)

    def _diag_expectation_from_weights(self, diag: NDArray, weights: RealArray) -> float:
        return float(np.dot(np.asarray(diag, dtype=float), weights).real)

    def _transition_expectation(self, rows: NDArray, cols: NDArray, vals: NDArray) -> complex:
        """Compute sum_r <psi_r|T|psi_r> for a sparse transition list."""
        if rows.size == 0 or self._Psi.shape[1] == 0:
            return 0.0 + 0.0j
        # This creates two compact (nnz x rank) views/copies by advanced indexing,
        # but avoids much slower generic sparse matvecs for X/P/X2/P2 observables.
        left = np.conjugate(self._Psi[rows, :])
        right = self._Psi[cols, :]
        return np.sum(vals[:, None] * left * right)

    def record_observables(self) -> Dict[str, float]:
        # Fast path specialized to cavity quadratures.  It is algebraically
        # equivalent to expectation(self.ham.X/P/X2/P2), including the finite
        # Fock cutoff convention used by the truncated a and a^dag matrices.
        abs2 = np.abs(self._Psi) ** 2
        weights = np.sum(abs2, axis=1)
        trace = float(np.sum(weights))

        a_mean = self._transition_expectation(self.ham.a_rows, self.ham.a_cols, self.ham.a_vals)
        a2_mean = self._transition_expectation(self.ham.a2_rows, self.ham.a2_cols, self.ham.a2_vals)
        n_cav = self._diag_expectation_from_weights(self.ham.n_diag, weights)
        Jz = self._diag_expectation_from_weights(self.ham.m_diag, weights)
        aadag = self._diag_expectation_from_weights(self.ham.aadag_diag, weights)

        X = float(a_mean.real)
        P = float(a_mean.imag)
        common = 0.25 * (n_cav + aadag)
        X2 = float(common + 0.5 * a2_mean.real)
        P2 = float(common - 0.5 * a2_mean.real)

        return {
            "t": self.t,
            "X": X,
            "P": P,
            "X2": X2,
            "P2": P2,
            "VarX": X2 - X * X,
            "VarP": P2 - P * P,
            "n_cav": n_cav,
            "Jz": Jz,
            "trace": trace,
            "rank_used": float(self._rank_used()),
        }

    def propagate(self, tlist: Sequence[float], *, show_progress: bool = True) -> Dict[str, RealArray]:
        t_arr = np.asarray(tlist, dtype=float)
        if t_arr.ndim != 1 or t_arr.size < 2:
            raise ValueError("tlist must be a one-dimensional array with at least two points")
        dts = np.diff(t_arr)
        if not np.allclose(dts, dts[0], rtol=1e-10, atol=1e-14):
            raise ValueError("This simple ERT driver expects a uniform tlist")
        self.dt = float(dts[0])
        self.ham.dt = self.dt
        self.t = float(t_arr[0])
        self.ham.t = self.t

        keys = ("t", "X", "P", "X2", "P2", "VarX", "VarP", "n_cav", "Jz", "trace", "rank_used")
        out = {key: np.empty(t_arr.size, dtype=float) for key in keys}

        def store(i: int, rec: Dict[str, float]) -> None:
            for key in keys:
                out[key][i] = rec[key]

        store(0, self.record_observables())
        iterator = range(t_arr.size - 1)
        if show_progress:
            iterator = tqdm(iterator, desc="ERT")
        for i in iterator:
            self.single_step()
            store(i + 1, self.record_observables())

        return out


def _integrate_trapezoid(y: NDArray, x: NDArray) -> float:
    """Compatibility wrapper for NumPy 1.x/2.x trapezoidal integration."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


def integrated_relative_error(reference: NDArray, approximate: NDArray, tlist: NDArray, eps: float = 1e-30) -> float:
    """Integrated relative L2 error used for comparing curves."""
    reference = np.asarray(reference, dtype=float)
    approximate = np.asarray(approximate, dtype=float)
    tlist = np.asarray(tlist, dtype=float)
    numerator = _integrate_trapezoid((reference - approximate) ** 2, tlist)
    denominator = _integrate_trapezoid(reference ** 2, tlist) + eps
    return float(np.sqrt(numerator / denominator))
