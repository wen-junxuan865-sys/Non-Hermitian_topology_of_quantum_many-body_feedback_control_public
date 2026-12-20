"""Two-particle feedback channel on a finite chain.

The occupation basis is |i,j> with 1 <= i < j <= L.  A measurement outcome
m = (i,j) is followed by evolution under

    H_m(phi) = J sum_x (exp(i phi/L) c_{x+1}^dag c_x + H.c.) + V sum_{b in B_m} n_b,

where the barrier set B_m is fixed by the protocol index s = 0, 1, 2:

    separation q <= s:  one barrier at the site left of the rear particle;
    separation q >  s:  one barrier at the site left of each particle.

With u_m(phi) = exp(-i H_m(phi) tau)|m>, the nonzero spectrum of the
flux-twisted channel equals that of the configuration matrix

    T_2(phi)[a, m] = u_m(phi)[a] conj(u_m(0)[a]).

Both periodic ("pbc") and open ("obc") boundary conditions are supported.
For open boundaries the periodic branch of the barrier rule is dropped and
barrier sites outside the chain are omitted.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from typing import Iterable

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import expm_multiply


PROTOCOLS = (0, 1, 2)


@dataclass(frozen=True)
class LatticeData:
    """Cached basis and hopping data for one boundary condition."""

    basis: tuple[tuple[int, int], ...]
    state_to_index: dict[tuple[int, int], int]
    occupancy: np.ndarray
    left_hop: csr_matrix
    right_hop: csr_matrix
    pair_distances: np.ndarray
    pair_shifts: np.ndarray
    representative_indices: np.ndarray
    shift_inverse_permutations: np.ndarray
    shift_signs: np.ndarray

    @property
    def dim(self) -> int:
        return len(self.basis)


def _validate_protocol(s: int) -> int:
    if s not in PROTOCOLS:
        raise ValueError(f"Unknown protocol s={s!r}; choose 0, 1, or 2.")
    return int(s)


def _validate_boundary(boundary: str) -> str:
    normalized = boundary.lower()
    if normalized not in ("pbc", "obc"):
        raise ValueError("boundary must be 'pbc' or 'obc'.")
    return normalized


def _validate_system_size(L: int) -> None:
    if L < 3:
        raise ValueError("L must be at least 3 for two particles.")


def two_particle_basis(L: int) -> list[tuple[int, int]]:
    """Return the canonical basis |i,j>, 1 <= i < j <= L."""
    _validate_system_size(L)
    return list(lattice_data(L, "pbc").basis)


def periodic_site(site: int, L: int) -> int:
    """Map any one-based site label to 1,...,L."""
    return (site - 1) % L + 1


def translate_pair(pair: tuple[int, int], shift: int, L: int) -> tuple[int, int]:
    """Translate an unordered pair by ``shift`` sites and sort it."""
    translated = sorted(periodic_site(site + shift, L) for site in pair)
    return translated[0], translated[1]


def _unique_valid_sites(
    candidates: Iterable[int],
    L: int,
    boundary: str,
) -> tuple[int, ...]:
    if boundary == "pbc":
        sites = (periodic_site(site, L) for site in candidates)
    else:
        sites = (site for site in candidates if 1 <= site <= L)
    return tuple(dict.fromkeys(sites))


def feedback_sites(
    s: int,
    i: int,
    j: int,
    L: int,
    boundary: str = "pbc",
) -> tuple[int, ...]:
    """Return the barrier sites for the measurement outcome (i,j).

    Each returned site carries strength V; coincident barriers count once.
    With d = j - i, the periodic rule is

        d <= s      -> i-1,
        d >= L - s  -> j-1,
        otherwise   -> i-1 and j-1.

    For open boundaries the second branch is absent and site 0 is omitted.
    """
    s = _validate_protocol(s)
    boundary = _validate_boundary(boundary)
    _validate_system_size(L)
    if not (1 <= i < j <= L):
        raise ValueError("Require 1 <= i < j <= L.")

    d = j - i
    if d <= s:
        candidates: tuple[int, ...] = (i - 1,)
    elif boundary == "pbc" and d >= L - s:
        candidates = (j - 1,)
    else:
        candidates = (i - 1, j - 1)
    return _unique_valid_sites(candidates, L, boundary)


def _hop_one_particle(
    state: tuple[int, int],
    particle_position: int,
    direction: int,
    L: int,
    boundary: str,
) -> tuple[tuple[int, int], complex] | None:
    if direction not in (-1, 1):
        raise ValueError("direction must be -1 or +1.")

    positions = list(state)
    old_site = positions[particle_position]
    new_site = old_site + direction
    if boundary == "pbc":
        new_site = periodic_site(new_site, L)
    elif not 1 <= new_site <= L:
        return None

    if new_site == positions[1 - particle_position]:
        return None

    # In the ordered Fock basis, c_dest^dag c_source contributes one
    # Jordan-Wigner parity from annihilation and one from creation.
    amplitude = 1.0
    annihilation_parity = sum(site < old_site for site in positions)
    remaining_site = positions[1 - particle_position]
    creation_parity = int(remaining_site < new_site)
    if (annihilation_parity + creation_parity) % 2:
        amplitude = -1.0

    positions[particle_position] = new_site
    positions.sort()
    return (positions[0], positions[1]), complex(amplitude)


@lru_cache(maxsize=None)
def lattice_data(L: int, boundary: str) -> LatticeData:
    """Return the basis, hopping matrices, and translation tables."""
    boundary = _validate_boundary(boundary)
    _validate_system_size(L)

    basis = tuple(combinations(range(1, L + 1), 2))
    state_to_index = {state: index for index, state in enumerate(basis)}
    dim = len(basis)
    occupancy = np.zeros((L, dim), dtype=float)
    pair_distances = np.empty(dim, dtype=int)
    pair_shifts = np.empty(dim, dtype=int)

    left_rows: list[int] = []
    left_columns: list[int] = []
    left_values: list[complex] = []
    right_rows: list[int] = []
    right_columns: list[int] = []
    right_values: list[complex] = []

    for column, state in enumerate(basis):
        i, j = state
        pair_distances[column] = j - i
        pair_shifts[column] = i - 1
        occupancy[i - 1, column] = 1.0
        occupancy[j - 1, column] = 1.0

        for particle_position in (0, 1):
            left_state = _hop_one_particle(
                state, particle_position, -1, L, boundary
            )
            if left_state is not None:
                target, amplitude = left_state
                left_rows.append(state_to_index[target])
                left_columns.append(column)
                left_values.append(amplitude)

            right_state = _hop_one_particle(
                state, particle_position, +1, L, boundary
            )
            if right_state is not None:
                target, amplitude = right_state
                right_rows.append(state_to_index[target])
                right_columns.append(column)
                right_values.append(amplitude)

    left_hop = csr_matrix(
        (left_values, (left_rows, left_columns)),
        shape=(dim, dim),
    )
    right_hop = csr_matrix(
        (right_values, (right_rows, right_columns)),
        shape=(dim, dim),
    )

    representative_indices = np.array(
        [state_to_index[(1, distance + 1)] for distance in range(1, L)],
        dtype=int,
    )
    shift_inverse_permutations = np.empty((L, dim), dtype=int)
    shift_signs = np.ones((L, dim), dtype=float)
    if boundary == "pbc":
        for shift in range(L):
            translated_pairs = []
            for index, state in enumerate(basis):
                raw_pair = tuple(
                    periodic_site(site + shift, L) for site in state
                )
                if raw_pair[0] > raw_pair[1]:
                    shift_signs[shift, index] = -1.0
                translated_pairs.append(tuple(sorted(raw_pair)))
            permutation = np.array(
                [state_to_index[pair] for pair in translated_pairs],
                dtype=int,
            )
            inverse = np.empty(dim, dtype=int)
            inverse[permutation] = np.arange(dim)
            shift_inverse_permutations[shift] = inverse
    else:
        shift_inverse_permutations[:] = np.arange(dim)

    return LatticeData(
        basis=basis,
        state_to_index=state_to_index,
        occupancy=occupancy,
        left_hop=left_hop,
        right_hop=right_hop,
        pair_distances=pair_distances,
        pair_shifts=pair_shifts,
        representative_indices=representative_indices,
        shift_inverse_permutations=shift_inverse_permutations,
        shift_signs=shift_signs,
    )


@lru_cache(maxsize=64)
def kinetic_matrix(L: int, J: float, phi: float, boundary: str) -> csr_matrix:
    """Return the hopping term; right hopping carries exp(+i phi/L)."""
    boundary = _validate_boundary(boundary)
    data = lattice_data(L, boundary)
    right_amplitude = J * np.exp(1j * phi / L)
    left_amplitude = J * np.exp(-1j * phi / L)
    return left_amplitude * data.left_hop + right_amplitude * data.right_hop


def onsite_mask(
    s: int,
    i: int,
    j: int,
    L: int,
    boundary: str,
) -> np.ndarray:
    """Return the barrier occupation of every basis state for outcome (i,j)."""
    boundary = _validate_boundary(boundary)
    data = lattice_data(L, boundary)
    sites = feedback_sites(s, i, j, L, boundary)
    if not sites:
        return np.zeros(data.dim, dtype=float)
    return data.occupancy[np.array(sites) - 1].sum(axis=0)


def hamiltonian(
    s: int,
    L: int,
    i: int,
    j: int,
    J: float,
    V: float,
    phi: float = 0.0,
    boundary: str = "pbc",
) -> csr_matrix:
    """Construct H_(i,j)(phi) in the canonical two-particle basis."""
    s = _validate_protocol(s)
    boundary = _validate_boundary(boundary)
    _validate_system_size(L)
    if not (1 <= i < j <= L):
        raise ValueError("Require 1 <= i < j <= L.")

    kinetic = kinetic_matrix(L, J, phi, boundary)
    potential = V * onsite_mask(s, i, j, L, boundary)
    return kinetic + diags(potential, offsets=0, format="csr")


def _unit_vector(size: int, index: int) -> np.ndarray:
    vector = np.zeros(size, dtype=complex)
    vector[index] = 1.0
    return vector


@lru_cache(maxsize=32)
def _pbc_kraus_columns(
    s: int,
    L: int,
    J: float,
    V: float,
    tau: float,
    phi: float,
) -> np.ndarray:
    """Use translation covariance to evaluate only L-1 representative pairs."""
    data = lattice_data(L, "pbc")
    representative_columns = np.empty((data.dim, L - 1), dtype=complex)

    for distance in range(1, L):
        pair = (1, distance + 1)
        pair_index = data.representative_indices[distance - 1]
        H = hamiltonian(s, L, *pair, J, V, phi, boundary="pbc")
        representative_columns[:, distance - 1] = expm_multiply(
            (-1j * tau) * H,
            _unit_vector(data.dim, pair_index),
        )

    columns = np.empty((data.dim, data.dim), dtype=complex)
    for pair_index in range(data.dim):
        distance = data.pair_distances[pair_index]
        shift = data.pair_shifts[pair_index]
        inverse = data.shift_inverse_permutations[shift]
        representative_index = data.representative_indices[distance - 1]
        input_sign = data.shift_signs[shift, representative_index]
        output_signs = data.shift_signs[shift, inverse]
        columns[:, pair_index] = (
            input_sign
            * output_signs
            * representative_columns[inverse, distance - 1]
        )
    return columns


@lru_cache(maxsize=16)
def _obc_kraus_columns(
    s: int,
    L: int,
    J: float,
    V: float,
    tau: float,
    phi: float,
) -> np.ndarray:
    data = lattice_data(L, "obc")
    columns = np.empty((data.dim, data.dim), dtype=complex)
    for pair_index, pair in enumerate(data.basis):
        H = hamiltonian(s, L, *pair, J, V, phi, boundary="obc")
        columns[:, pair_index] = expm_multiply(
            (-1j * tau) * H,
            _unit_vector(data.dim, pair_index),
        )
    return columns


def kraus_columns(
    s: int,
    L: int,
    J: float,
    V: float,
    tau: float,
    phi: float = 0.0,
    boundary: str = "pbc",
    *,
    copy: bool = True,
) -> np.ndarray:
    """Return the columns u_m(phi) = exp(-i H_m(phi) tau)|m> for every m.

    The shape is (D,D) with D = binom(L,2).  By default a copy is returned
    because the internally cached array must not be mutated.
    """
    s = _validate_protocol(s)
    boundary = _validate_boundary(boundary)
    _validate_system_size(L)

    if boundary == "pbc":
        columns = _pbc_kraus_columns(s, L, J, V, tau, phi)
    else:
        columns = _obc_kraus_columns(s, L, J, V, tau, phi)
    return columns.copy() if copy else columns


def configuration_matrix(
    s: int,
    L: int,
    J: float,
    V: float,
    tau: float,
    phi: float = 0.0,
    boundary: str = "pbc",
) -> np.ndarray:
    """Construct T_2(phi)[a,m] = u_m(phi)[a] conj(u_m(0)[a])."""
    flux_columns = kraus_columns(s, L, J, V, tau, phi, boundary, copy=False)
    zero_columns = kraus_columns(s, L, J, V, tau, 0.0, boundary, copy=False)
    return flux_columns * zero_columns.conj()


def spectrum(
    s: int,
    L: int,
    J: float,
    V: float,
    tau: float,
    phi: float = 0.0,
    boundary: str = "pbc",
    mp_dps: int | None = None,
) -> np.ndarray:
    """Return the eigenvalues of T_2(phi).

    Set ``mp_dps`` to at least 15 to diagonalize the double-precision matrix
    with mpmath at that many decimal digits.  This is needed for the strongly
    nonnormal open-boundary matrix.  The matrix itself is built in double
    precision.
    """
    matrix = configuration_matrix(s, L, J, V, tau, phi, boundary)
    if mp_dps is None or mp_dps == 0:
        return np.linalg.eigvals(matrix)
    if mp_dps < 15:
        raise ValueError("mp_dps must be 0/None or at least 15.")

    import mpmath as mp

    with mp.workdps(mp_dps):
        mp_matrix = mp.matrix(matrix.shape[0], matrix.shape[1])
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                value = matrix[row, column]
                mp_matrix[row, column] = mp.mpc(
                    float(value.real),
                    float(value.imag),
                )
        values = mp.eig(mp_matrix, left=False, right=False)
    return np.array([complex(value) for value in values], dtype=complex)


def calculate_chi(
    s: int,
    basis: Iterable[tuple[int, int]],
    pair_eigenvectors: np.ndarray,
    L: int,
) -> np.ndarray:
    r"""Return the close-pair weight chi of each eigenvector.

    The periodic separation of |i,j> is q = min(j-i, L-(j-i)), and

        chi = sum_{q <= max(1,s)} |psi|^2 / sum |psi|^2.

    Columns of ``pair_eigenvectors`` are eigenvectors in the canonical pair
    basis; one value is returned per column.
    """
    s = _validate_protocol(s)
    _validate_system_size(L)

    basis = tuple(basis)
    expected_basis = tuple(two_particle_basis(L))
    if basis != expected_basis:
        raise ValueError(
            "basis must be the canonical two-particle basis returned by "
            "two_particle_basis(L)."
        )

    vectors = np.asarray(pair_eigenvectors)
    if vectors.ndim == 1:
        vectors = vectors[:, np.newaxis]
    if vectors.ndim != 2:
        raise ValueError(
            "pair_eigenvectors must be a vector or a column-vector matrix."
        )
    if vectors.shape[0] != len(basis):
        raise ValueError(
            "The eigenvector dimension does not match the pair basis."
        )

    periodic_distances = np.array(
        [min(j - i, L - (j - i)) for i, j in basis],
        dtype=int,
    )
    selected = periodic_distances <= max(1, s)
    probabilities = np.abs(vectors) ** 2
    denominator = probabilities.sum(axis=0)
    if np.any(denominator <= 0.0):
        raise ValueError("Cannot calculate chi for a zero eigenvector.")

    chi = probabilities[selected].sum(axis=0) / denominator
    return np.clip(np.real_if_close(chi).real, 0.0, 1.0)


def pbc_spectra(
    s: int,
    L: int,
    J: float,
    V: float,
    tau: float,
    num_phi: int = 9,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate the periodic spectrum on an endpoint-free uniform flux grid."""
    if num_phi < 1:
        raise ValueError("num_phi must be positive.")
    phi = np.linspace(0.0, 2.0 * np.pi, num_phi, endpoint=False)
    eigenvalues = np.empty((num_phi, len(two_particle_basis(L))), dtype=complex)
    for index, flux in enumerate(phi):
        eigenvalues[index] = spectrum(s, L, J, V, tau, flux, boundary="pbc")
    return phi, eigenvalues


def translation_bases(L: int) -> list[np.ndarray]:
    """Orthonormal Fourier bases |k,q> = sum_R exp(+ikR)|R,q>/sqrt(L).

    One block of basis vectors is returned for each momentum k_n = 2 pi n/L.
    The blocks reduce T_2(phi), whose translation covariance involves no
    fermion sign because the signs of ket and bra cancel.
    """
    basis = two_particle_basis(L)
    lookup = {pair: index for index, pair in enumerate(basis)}
    # An antipodal pair on an even ring repeats after L/2 translations.
    orbits = []
    for q in range(1, L // 2 + 1):
        period = L // 2 if 2 * q == L else L
        orbits.append([lookup[translate_pair((1, 1 + q), R, L)]
                       for R in range(period)])
    blocks = []
    for n in range(L):
        momentum = 2 * np.pi * n / L
        compatible = [orbit for orbit in orbits if n * len(orbit) % L == 0]
        block = np.zeros((len(basis), len(compatible)), complex)
        for column, orbit in enumerate(compatible):
            block[orbit, column] = np.exp(1j * momentum * np.arange(len(orbit))) / np.sqrt(len(orbit))
        blocks.append(block)
    transform = np.hstack(blocks)
    assert np.max(abs(transform.conj().T @ transform - np.eye(len(basis)))) < 1e-12
    return blocks


def compare_spectra(first: np.ndarray, second: np.ndarray) -> float:
    """Return the largest distance in the optimal pairing of two spectra."""
    distances = abs(first[:, None] - second[None, :])
    row, column = linear_sum_assignment(distances)
    return float(distances[row, column].max())
