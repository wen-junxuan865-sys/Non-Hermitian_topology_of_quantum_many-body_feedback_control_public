"""Hard-wall limit of the two-particle feedback channel.

In the dilute limit the configuration matrix is block diagonal in the
center-of-mass momentum k.  Each block X_s(k) acts on the separation
q = 1, 2, ... of the two particles; its Fourier coefficients in the
displacement ell of the rear particle follow from the one-particle
propagators on a half-line and on an open segment.  The close-pair block
A_s(k) is the restriction of X_s(k) to q <= s.

Conventions: columns are initial configurations, rows are final
configurations, and the Bloch transform uses exp(-i k ell).

The module also contains an independent construction of the finite-ring
transition matrix T_2(0) at finite barrier height.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations, permutations
from typing import Dict, List, Tuple

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import expm_multiply
from scipy.special import jv


# ---------------------------------------------------------------------------
# One-particle propagators and hard-wall kernels
# ---------------------------------------------------------------------------

def g_halfline(y: int, x: int, tau: float, J: float = 1.0) -> complex:
    """Propagator on the half-line {1,2,...} with a hard wall at 0."""
    return (1j ** (y - x)) * (
        jv(y - x, 2.0 * J * tau) - ((-1) ** x) * jv(y + x, 2.0 * J * tau)
    )


def g_open_chain(M: int, y: int, x: int, tau: float, J: float = 1.0) -> complex:
    """Propagator on an open chain of length M, with sites 1,...,M."""
    r = np.arange(1, M + 1, dtype=float)
    p = np.pi * r / (M + 1)
    return (2.0 / (M + 1)) * np.sum(
        np.sin(p * y) * np.sin(p * x) * np.exp(2j * J * tau * np.cos(p))
    )


def halfline_probabilities(nmax: int, tau: float, J: float = 1.0) -> np.ndarray:
    return np.array([abs(g_halfline(a + 1, 1, tau, J)) ** 2 for a in range(nmax)])


@dataclass
class HardWallBlochFamily:
    """Fourier coefficients X(k) = sum_ell coeff[ell] exp(-i k ell)."""

    s: int
    qmax: int
    tau: float
    J: float
    coeff: Dict[int, np.ndarray]

    def matrix(self, k: float) -> np.ndarray:
        out = np.zeros((self.qmax, self.qmax), dtype=complex)
        for ell, mat in self.coeff.items():
            out += mat * np.exp(-1j * k * ell)
        return out

    def excitation_block(self, k: float) -> np.ndarray:
        if self.s <= 0:
            raise ValueError("s=0 has no one-barrier excitation block")
        return self.matrix(k)[: self.s, : self.s]


def precompute_hardwall_family(
    s: int,
    qmax: int = 60,
    tau: float = 1.0,
    J: float = 1.0,
    ell_max: int = 30,
) -> HardWallBlochFamily:
    """Construct hard-wall Fourier coefficients for s=0,1,2.

    For s=0 and q=1, the measured state occupies one of the two barrier
    sites.  The V -> infinity dynamics therefore lives in the N_B=1
    high-energy sector.  Its leading graph is a dimer times a half-line,
    yielding the special first column implemented below.
    """

    coeff: Dict[int, np.ndarray] = {}

    def add(ell: int, row: int, col: int, value: float) -> None:
        if abs(value) < 1.0e-20:
            return
        coeff.setdefault(ell, np.zeros((qmax, qmax), dtype=float))[row, col] += value

    h = halfline_probabilities(qmax + ell_max + 8, tau, J)

    for q in range(1, qmax + 1):
        col = q - 1

        if s == 0 and q == 1:
            # High-energy N_B=1 sector: dimer site 2 either stays (ell=0)
            # or moves to site 1 (ell=-1), while the other particle moves
            # b sites on a half-line.
            c2 = math.cos(J * tau) ** 2
            s2 = math.sin(J * tau) ** 2
            for qp in range(1, qmax + 1):
                add(0, qp - 1, col, c2 * h[qp - 1])
                if qp >= 2:
                    add(-1, qp - 1, col, s2 * h[qp - 2])
            continue

        if q <= s:
            # One-barrier cluster column.  Initial positions are (1,q+1)
            # and final positions are (ell+1, ell+qp+1) on a half-line.
            for ell in range(ell_max + 1):
                a11 = g_halfline(ell + 1, 1, tau, J)
                a12 = g_halfline(ell + 1, q + 1, tau, J)
                for qp in range(1, qmax + 1):
                    a21 = g_halfline(ell + qp + 1, 1, tau, J)
                    a22 = g_halfline(ell + qp + 1, q + 1, tau, J)
                    amp = a11 * a22 - a12 * a21
                    add(ell, qp - 1, col, abs(amp) ** 2)
            continue

        # Two-barrier scattering column.  The rear particle moves a sites
        # in an open interval of length q-1; the front particle moves b sites
        # on a half-line.  Then qp = q+b-a and the cluster origin moves ell=a.
        M = q - 1
        for a in range(q - 1):
            p_rear = abs(g_open_chain(M, a + 1, 1, tau, J)) ** 2
            if p_rear < 1.0e-20:
                continue
            qp_min = max(1, q - a)
            for qp in range(qp_min, qmax + 1):
                b = qp - q + a
                add(a, qp - 1, col, p_rear * h[b])

    return HardWallBlochFamily(s=s, qmax=qmax, tau=tau, J=J, coeff=coeff)


def characteristic_f(theta: np.ndarray, tau: float, J: float = 1.0, amax: int = 100) -> np.ndarray:
    theta = np.asarray(theta)
    h = halfline_probabilities(amax, tau, J)
    a = np.arange(amax)
    return np.sum(h * np.exp(-1j * theta[..., None] * a), axis=-1)


def scattering_union(
    tau: float,
    J: float = 1.0,
    nk: int = 260,
    np_rel: int = 260,
) -> np.ndarray:
    k = np.linspace(0.0, 2.0 * np.pi, nk, endpoint=False)
    p = np.linspace(0.0, 2.0 * np.pi, np_rel, endpoint=False)
    kk, pp = np.meshgrid(k, p, indexing="ij")
    return (
        characteristic_f(kk - pp, tau, J) * characteristic_f(pp, tau, J)
    ).ravel()


# ---------------------------------------------------------------------------
# Close-pair block A_s(k)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AnalyticSpectrum:
    """Spectrum of the close-pair block in the hard-wall limit."""

    s: int
    k: np.ndarray
    eigenvalues: np.ndarray


def _track_matrix_spectrum(matrices: np.ndarray) -> np.ndarray:
    """Order the eigenvalues of consecutive small matrices continuously."""
    if matrices.ndim != 3 or matrices.shape[1] != matrices.shape[2]:
        raise ValueError("matrices must have shape (num_k, n, n).")

    dimension = matrices.shape[1]
    tracked = np.empty((matrices.shape[0], dimension), dtype=complex)
    first = np.linalg.eigvals(matrices[0])
    tracked[0] = first[np.argsort(first.real)]

    branch_permutations = tuple(permutations(range(dimension)))
    for index in range(1, matrices.shape[0]):
        values = np.linalg.eigvals(matrices[index])
        order = min(
            branch_permutations,
            key=lambda candidate: np.sum(
                np.abs(values[list(candidate)] - tracked[index - 1]) ** 2
            ),
        )
        tracked[index] = values[list(order)]
    return tracked


def analytic_excitation_spectrum(
    s: int,
    J: float,
    tau: float,
    *,
    num_k: int = 721,
    ell_max: int = 30,
) -> AnalyticSpectrum:
    r"""Compute a_0, a_1(k), or spec A_2(k) for s = 0, 1, or 2.

    ``ell_max`` truncates the rapidly convergent sum over the displacement.
    """
    if s not in (0, 1, 2):
        raise ValueError("s must be 0, 1, or 2.")
    if num_k < 2:
        raise ValueError("num_k must be at least 2.")
    if ell_max < 0:
        raise ValueError("ell_max must be nonnegative.")

    if s == 0:
        g11 = g_halfline(1, 1, tau, J)
        a0 = (np.cos(J * tau) ** 2) * abs(g11) ** 2
        return AnalyticSpectrum(
            s=s,
            k=np.array([0.0]),
            eigenvalues=np.array([[a0]], dtype=complex),
        )

    k = np.linspace(0.0, 2.0 * np.pi, num_k)
    coefficients = np.empty((ell_max + 1, s, s), dtype=float)
    for ell in range(ell_max + 1):
        for q in range(1, s + 1):
            for qp in range(1, s + 1):
                amplitude = (
                    g_halfline(ell + 1, 1, tau, J)
                    * g_halfline(ell + qp + 1, q + 1, tau, J)
                    - g_halfline(ell + 1, q + 1, tau, J)
                    * g_halfline(ell + qp + 1, 1, tau, J)
                )
                coefficients[ell, qp - 1, q - 1] = abs(amplitude) ** 2

    phases = np.exp(-1j * np.outer(k, np.arange(ell_max + 1)))
    matrices = np.einsum("kl,lij->kij", phases, coefficients)
    if s == 1:
        eigenvalues = matrices[:, 0, 0, np.newaxis]
    else:
        eigenvalues = _track_matrix_spectrum(matrices)
    return AnalyticSpectrum(s=s, k=k, eigenvalues=eigenvalues)


# ---------------------------------------------------------------------------
# Tracking of the localized s = 2 pair branch
# ---------------------------------------------------------------------------

def normalize_columns(vectors: np.ndarray) -> np.ndarray:
    nrm = np.linalg.norm(vectors, axis=0)
    nrm[nrm == 0.0] = 1.0
    return vectors / nrm


def track_full_s2_branch(
    family: HardWallBlochFamily,
    ks: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
    values: List[complex] = []
    weights: List[float] = []
    vectors: List[np.ndarray] = []
    prev_value: complex | None = None
    prev_vector: np.ndarray | None = None

    for k in ks:
        X = family.matrix(float(k))
        vals, vecs = np.linalg.eig(X)
        vecs = normalize_columns(vecs)
        w = np.sum(np.abs(vecs[:2, :]) ** 2, axis=0)

        if prev_value is None:
            candidates = np.where(w > 0.5)[0]
            j = int(candidates[np.argmin(vals[candidates].real)])
        else:
            overlap = np.abs(np.conj(prev_vector) @ vecs)
            score = np.abs(vals - prev_value) / (overlap + 1.0e-5)
            score /= (w + 1.0e-3)
            j = int(np.argmin(score))

        v = vecs[:, j]
        if prev_vector is not None:
            phase = np.vdot(prev_vector, v)
            if abs(phase) > 0.0:
                v = v * np.exp(-1j * np.angle(phase))

        values.append(vals[j])
        weights.append(float(np.sum(np.abs(v[:2]) ** 2)))
        vectors.append(v)
        prev_value = vals[j]
        prev_vector = v

    return np.asarray(values), np.asarray(weights), vectors


def track_bare_s2_branch(
    family: HardWallBlochFamily,
    ks: np.ndarray,
) -> np.ndarray:
    values: List[complex] = []
    prev: complex | None = None
    for k in ks:
        A = family.excitation_block(float(k))
        vals = np.linalg.eigvals(A)
        if prev is None:
            j = int(np.argmin(vals.real))
        else:
            j = int(np.argmin(np.abs(vals - prev)))
        values.append(vals[j])
        prev = vals[j]
    return np.asarray(values)


# ---------------------------------------------------------------------------
# Finite-ring transition matrix at finite barrier height
# ---------------------------------------------------------------------------

def fixed_particle_basis(L: int, N: int = 2) -> List[int]:
    return [sum(1 << x for x in occ) for occ in combinations(range(L), N)]


def apply_annihilation(state: int, x: int) -> Tuple[int, int] | None:
    if not ((state >> x) & 1):
        return None
    sign = -1 if (state & ((1 << x) - 1)).bit_count() % 2 else 1
    return state ^ (1 << x), sign


def apply_creation(state: int, x: int) -> Tuple[int, int] | None:
    if (state >> x) & 1:
        return None
    sign = -1 if (state & ((1 << x) - 1)).bit_count() % 2 else 1
    return state | (1 << x), sign


def hopping_result(state: int, x_from: int, x_to: int) -> Tuple[int, int] | None:
    first = apply_annihilation(state, x_from)
    if first is None:
        return None
    intermediate, sign1 = first
    second = apply_creation(intermediate, x_to)
    if second is None:
        return None
    final, sign2 = second
    return final, sign1 * sign2


def hopping_hamiltonian(L: int, J: float = 1.0, phi: float = 0.0) -> Tuple[csr_matrix, List[int], Dict[int, int]]:
    states = fixed_particle_basis(L, 2)
    index = {state: i for i, state in enumerate(states)}
    rows: List[int] = []
    cols: List[int] = []
    data: List[complex] = []

    for col, state in enumerate(states):
        for x in range(L):
            y = (x + 1) % L
            forward = hopping_result(state, x, y)
            if forward is not None:
                final, sign = forward
                rows.append(index[final])
                cols.append(col)
                data.append(-J * np.exp(1j * phi / L) * sign)
            backward = hopping_result(state, y, x)
            if backward is not None:
                final, sign = backward
                rows.append(index[final])
                cols.append(col)
                data.append(-J * np.exp(-1j * phi / L) * sign)

    H = csr_matrix((data, (rows, cols)), shape=(len(states), len(states)), dtype=complex)
    return H, states, index


def state_occupations(state: int, L: int) -> Tuple[int, int]:
    occ = tuple(i for i in range(L) if (state >> i) & 1)
    assert len(occ) == 2
    return occ  # type: ignore[return-value]


def barrier_sites(occ: Tuple[int, int], L: int, s: int) -> Tuple[int, ...]:
    i, j = occ
    d = j - i
    if d <= s:
        return ((i - 1) % L,)
    if d >= L - s:
        return ((j - 1) % L,)
    return tuple(sorted({(i - 1) % L, (j - 1) % L}))


def exact_transition_matrix(L: int, s: int, V: float, J: float = 1.0, tau: float = 1.0) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    HJ, states, _ = hopping_hamiltonian(L, J, 0.0)
    occupations = [state_occupations(state, L) for state in states]
    dimension = len(states)
    T = np.zeros((dimension, dimension), dtype=float)

    for mu, occ in enumerate(occupations):
        barriers = barrier_sites(occ, L, s)
        potential = np.array(
            [V * sum((state >> b) & 1 for b in barriers) for state in states],
            dtype=float,
        )
        H = HJ + diags(potential, 0, format="csr")
        initial = np.zeros(dimension, dtype=complex)
        initial[mu] = 1.0
        final = expm_multiply((-1j * tau) * H, initial)
        T[:, mu] = np.abs(final) ** 2

    return T, occupations

