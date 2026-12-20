"""Feedback channel of spinless fermions with occupation-dependent barriers.

On a periodic chain of L sites with N particles, all site occupations are
measured and a barrier is placed at every empty site immediately to the
left of an occupied site. The particles then evolve for a time tau under
nearest-neighbor hopping J and the barrier potential V (``hardwall=True``
is the limit V -> infinity).

All site labels start at zero. Matrices act on column probability vectors:
``P[a,m] = abs(<a|U_m|m>)**2``. The auxiliary one-sided flux matrix is
``F(phi)[a,m] = A_phi[a,m] * conj(A_0[a,m])``; it is not a CPTP map at
nonzero flux. Right hopping has phase ``exp(+1j*phi/L)``.

The NumPy backend is a small-system reference. The torch backend performs
propagators, determinants, general eigendecompositions, LU and SVD on the
requested device in float64/complex128. There is no silent CPU fallback.
Only diagnostic arrays and eigenvector matching are moved to the CPU.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations, combinations_with_replacement, product
import math
import time
from typing import Callable, Any

import numpy as np
import scipy.linalg
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components


def _validate_size(L: int, N: int) -> None:
    if not isinstance(L, (int, np.integer)) or L < 4:
        raise ValueError("L must be an integer >= 4.")
    if not isinstance(N, (int, np.integer)) or not 1 <= N < L:
        raise ValueError("N must satisfy 1 <= N < L.")


@dataclass(frozen=True)
class Basis:
    """A sorted fixed-N configuration basis (possibly only a closed subset).

    ``occupations`` holds occupied site indices, shape (D,N); ``occupancy``
    and ``barriers`` are boolean arrays of shape (D,L). ``rec_mask`` means
    maximum wall count M=N, rather than the lambda=1 stationary eigenspace.
    Python integer masks support L larger than machine integer width.
    """

    L: int
    N: int
    occupations: np.ndarray
    occupancy: np.ndarray
    masks: np.ndarray
    barriers: np.ndarray
    walls: np.ndarray
    rec_mask: np.ndarray
    state_to_index: dict[tuple[int, ...], int] = field(repr=False)
    complete: bool = True

    @property
    def D(self) -> int:
        return len(self.occupations)

    @property
    def dim(self) -> int:
        return self.D

    @property
    def basis(self) -> tuple[tuple[int, ...], ...]:
        return tuple(self.state_to_index)

    @property
    def site_sums(self) -> np.ndarray:
        return self.occupations.sum(axis=1)


def _basis_from_states(L: int, N: int, states: list[tuple[int, ...]], *,
                       complete: bool) -> Basis:
    _validate_size(L, N)
    positions = np.asarray(sorted(states), dtype=np.int64).reshape(-1, N)
    occupancy = np.zeros((len(positions), L), dtype=bool)
    occupancy[np.arange(len(positions))[:, None], positions] = True
    barriers = (~occupancy) & np.roll(occupancy, -1, axis=1)
    walls = barriers.sum(axis=1)
    masks = np.asarray([sum(1 << int(j) for j in row) for row in positions],
                       dtype=np.uint64 if L <= 64 else object)
    mapping = {tuple(row): i for i, row in enumerate(positions)}
    return Basis(L, N, positions, occupancy, masks, barriers, walls,
                 walls == N, mapping, complete)


def make_basis(L: int, N: int, *, max_dimension: int = 250_000) -> Basis:
    """Enumerate the full fixed-N basis, with an explicit size guard."""
    _validate_size(L, N)
    D = math.comb(L, N)
    if D > max_dimension:
        raise MemoryError(f"Full basis has D={D:,}; use recurrent_basis or "
                          "explicitly increase max_dimension.")
    return _basis_from_states(L, N, list(combinations(range(L), N)), complete=True)


def recurrent_basis(L: int, N: int | None = None, *,
                    max_dimension: int = 250_000,
                    max_candidates: int = 2_000_000) -> Basis:
    """Generate the hard-wall maximum-wall block without full enumeration.

    The default N=(L-1)//2 is the largest integer strictly below L/2:
    L/2-1 for even L and (L-1)/2 for odd L. Every
    cyclic empty gap is g_i=1+eta_i, with total excess E=L-2*N. For E>0,
    mark one excess gap as the origin and enumerate weak compositions of
    E-1 into N gaps. This visits at most E copies of each configuration,
    without traversing the full fixed-N Hilbert space. E=0 gives the two
    alternating configurations and is possible only for even L.

    The exact dimension is L*comb(L-N,N)/(L-N): L**2/4 for E=2,
    L for E=1, and L*(L**2-1)/24 for odd-L N=(L-3)/2 (E=3).
    Explicit guards also limit cases with a large excess.
    """
    N = (L - 1) // 2 if N is None else N
    _validate_size(L, N)
    excess = L - 2 * N
    if excess < 0:
        raise ValueError("A maximum-wall M=N block requires 2*N <= L.")
    dimension = L * math.comb(L - N, N) // (L - N)
    if dimension > max_dimension:
        raise MemoryError(f"Maximum-wall basis has D={dimension:,}; explicitly "
                          "increase max_dimension if this is intended.")
    if excess == 0:
        states = [tuple(range(offset, L, 2)) for offset in (0, 1)]
    else:
        candidates = L * math.comb(N + excess - 2, excess - 1)
        if candidates > max_candidates:
            raise MemoryError(f"Cyclic-gap enumeration has {candidates:,} candidates; "
                              "explicitly increase max_candidates if this is intended.")
        states_set: set[tuple[int, ...]] = set()
        origins = np.arange(L)
        for extra_gaps in combinations_with_replacement(range(N), excess - 1):
            eta = np.bincount(np.asarray(extra_gaps, dtype=np.int64), minlength=N)
            eta[0] += 1
            relative = np.concatenate(([0], np.cumsum(2 + eta[:-1])))
            for origin in origins:
                states_set.add(tuple(np.sort((relative + origin) % L)))
        states = sorted(states_set)
    if len(states) != dimension:
        raise AssertionError("Cyclic-gap recurrent basis count failed.")
    return _basis_from_states(L, N, states, complete=False)


def _torch_device(device: str):
    import torch
    target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; choose an explicit backend/device.")
    if target.type not in ("cpu", "cuda"):
        raise ValueError("Only torch CPU/CUDA support the required complex128 computation.")
    return torch, target


def to_numpy(array: Any) -> np.ndarray:
    """Copy a NumPy/torch result to a host NumPy array."""
    if hasattr(array, "detach"):
        return array.detach().cpu().resolve_conj().numpy()
    return np.asarray(array)


def _synchronize(backend: str, device: str) -> None:
    if backend == "torch" and str(device).startswith("cuda"):
        import torch
        torch.cuda.synchronize(device)


def _one_body_batch(basis: Basis, columns: np.ndarray, J: float, V: float,
                    hardwall: bool, phi: float) -> np.ndarray:
    L = basis.L
    h = np.zeros((len(columns), L, L), dtype=np.complex128)
    phase = J * np.exp(1j * phi / L)
    for j in range(L):
        k = (j + 1) % L
        allowed = ~(basis.barriers[columns, j] | basis.barriers[columns, k])
        h[:, k, j] += phase * (allowed if hardwall else 1)
        h[:, j, k] += np.conj(phase) * (allowed if hardwall else 1)
    if not hardwall:
        h[:, np.arange(L), np.arange(L)] = V * basis.barriers[columns]
    return h


def one_body_hamiltonian(basis: Basis, column: int, *, J: float = 1.,
                         V: float = 20., hardwall: bool = False,
                         phi: float = 0.) -> np.ndarray:
    """Return a single L×L conditional Hamiltonian for independent checks."""
    return _one_body_batch(basis, np.array([column]), J, V, hardwall, phi)[0]


@dataclass
class BuildResult:
    matrix: Any
    amplitudes: Any | None
    amplitudes_zero: Any | None
    diagnostics: dict[str, Any]
    timing: dict[str, float]


def build_matrix(basis: Basis, *, J: float = 1., tau: float = 1., V: float = 20.,
                 hardwall: bool = False, phi: float = 0., backend: str = "numpy",
                 device: str = "cuda", input_batch: int = 16,
                 output_batch: int = 256, memory_budget_mb: float = 256.,
                 return_amplitudes: bool = False,
                 max_matrix_gib: float = 8.) -> BuildResult:
    """Construct P (phi=0) or one-sided F(phi) from Slater determinants.

    Both source and destination configurations are chunked. The temporary
    determinant buffer uses at most approximately ``memory_budget_mb``;
    matrix storage itself is separately guarded by ``max_matrix_gib``.
    ``amplitudes`` is A_phi; ``amplitudes_zero`` is A_0 when requested.
    No column renormalization, probability cutoff, or CPU eig fallback is
    performed. Exact hard-wall selection rules remove roundoff amplitudes;
    their raw discarded probability is measured before applying the mask.

    Full probability conservation assumes ``basis.complete`` or a closed
    supplied subset. A finite-barrier compressed subset is not normalized.
    """
    if backend not in ("numpy", "torch"):
        raise ValueError("backend must be 'numpy' or 'torch'.")
    if input_batch < 1 or output_batch < 1 or memory_budget_mb <= 0:
        raise ValueError("Batch sizes and memory budget must be positive.")
    if not np.isfinite([J, tau, V, phi]).all():
        raise ValueError("J,tau,V,phi must be finite; use hardwall=True for infinite barriers.")
    D, L, N = basis.D, basis.L, basis.N
    tilted = phi != 0
    output_bytes = D * D * (16 if tilted else 8)
    amplitude_bytes = D * D * 16 * (2 if tilted else 1) if return_amplitudes else 0
    if (output_bytes + amplitude_bytes) / 2**30 > max_matrix_gib:
        raise MemoryError("Requested matrix/amplitude storage exceeds max_matrix_gib.")
    torch = target = None
    if backend == "torch":
        torch, target = _torch_device(device)
        if target.type == "cuda":
            available, _ = torch.cuda.mem_get_info(target)
            if output_bytes + amplitude_bytes + memory_budget_mb * 2**20 > .85 * available:
                raise MemoryError("Requested output and batch buffers exceed 85% of free GPU memory.")
            torch.cuda.reset_peak_memory_stats(target)
        matrix = torch.empty((D, D), dtype=torch.complex128 if tilted else torch.float64,
                             device=target)
        amplitude = torch.empty((D, D), dtype=torch.complex128, device=target) if return_amplitudes else None
        amplitude0 = torch.empty_like(amplitude) if return_amplitudes and tilted else amplitude
        positions = torch.as_tensor(basis.occupations, dtype=torch.long, device=target)
    else:
        matrix = np.empty((D, D), dtype=np.complex128 if tilted else np.float64)
        amplitude = np.empty((D, D), dtype=np.complex128) if return_amplitudes else None
        amplitude0 = np.empty_like(amplitude) if return_amplitudes and tilted else amplitude
        positions = basis.occupations
    raw_discarded_max = 0.
    raw_discarded_total = 0.
    propagator_seconds = determinant_seconds = 0.
    maximum_unitarity_error = 0.
    _synchronize(backend, device)
    start = time.perf_counter()
    actual_output_batch = output_batch
    for begin in range(0, D, input_batch):
        stop = min(begin + input_batch, D)
        columns = np.arange(begin, stop)
        B = len(columns)
        # Factor four covers source/reference determinants and LU workspace.
        chunk = max(1, min(output_batch, int(memory_budget_mb * 2**20 //
                                            (4 * B * max(N * N, 1) * 16))))
        actual_output_batch = min(actual_output_batch, chunk)
        source_occupied = positions[begin:stop]
        occupied_columns = []
        _synchronize(backend, device)
        t0 = time.perf_counter()
        for flux in ([phi, 0.] if tilted else [0.]):
            h = _one_body_batch(basis, columns, J, V, hardwall, flux)
            if backend == "torch":
                h = torch.as_tensor(h, device=target)
                # Batched eigh on CUDA can return nonorthogonal eigenvectors
                # for degenerate hard-wall Hamiltonians (including exactly
                # zero h). A direct matrix exponential avoids that ambiguity.
                u = torch.linalg.matrix_exp(-1j * tau * h)
                unitarity = float((u.mH @ u - torch.eye(L, dtype=torch.complex128,
                                                      device=target)).abs().max().item())
                selected = torch.gather(u, 2, source_occupied[:, None, :].expand(B, L, N))
            else:
                energies, orbitals = np.linalg.eigh(h)
                u = (orbitals * np.exp(-1j * tau * energies)[:, None, :]) @ orbitals.conj().swapaxes(-1, -2)
                unitarity = float(np.max(abs(u.conj().swapaxes(-1, -2) @ u - np.eye(L))))
                selected = np.take_along_axis(u, source_occupied[:, None, :], axis=2)
            maximum_unitarity_error = max(maximum_unitarity_error, unitarity)
            if not np.isfinite(unitarity) or unitarity > 1e-9:
                raise ArithmeticError(f"Conditional one-body propagator is nonunitary: {unitarity:g}.")
            occupied_columns.append(selected)
        _synchronize(backend, device)
        propagator_seconds += time.perf_counter() - t0
        t0 = time.perf_counter()
        for out_begin in range(0, D, chunk):
            out_stop = min(D, out_begin + chunk)
            y = positions[out_begin:out_stop]
            values = []
            for selected in occupied_columns:
                minors = selected[:, y, :]
                determinant = (torch.linalg.det(minors) if backend == "torch" else np.linalg.det(minors)).T
                if hardwall:
                    blocked = basis.barriers[columns][:, basis.occupations[out_begin:out_stop]].any(axis=-1).T
                    forbidden = blocked | (basis.walls[out_begin:out_stop, None] < basis.walls[None, columns])
                    if backend == "torch":
                        mask = torch.as_tensor(forbidden, device=target)
                        discarded = determinant.abs().square().masked_select(mask)
                        if discarded.numel():
                            raw_discarded_max = max(raw_discarded_max, float(discarded.max().item()))
                            raw_discarded_total += float(discarded.sum().item())
                        determinant = determinant.masked_fill(mask, 0.)
                    else:
                        discarded = np.abs(determinant[forbidden]) ** 2
                        if discarded.size:
                            raw_discarded_max = max(raw_discarded_max, float(discarded.max()))
                            raw_discarded_total += float(discarded.sum())
                        determinant[forbidden] = 0.
                values.append(determinant)
            v, v0 = values[0], values[-1]
            matrix[out_begin:out_stop, begin:stop] = v * v0.conj() if tilted else abs(v) ** 2
            if return_amplitudes:
                amplitude[out_begin:out_stop, begin:stop] = v
                amplitude0[out_begin:out_stop, begin:stop] = v0
        _synchronize(backend, device)
        determinant_seconds += time.perf_counter() - t0
    _synchronize(backend, device)
    total_seconds = time.perf_counter() - start
    host = to_numpy(matrix)
    rec = basis.rec_mask
    diagnostics: dict[str, Any] = {
        "backend": backend, "device": str(target) if target is not None else "cpu",
        "dtype": str(matrix.dtype), "dimension": D, "L": L, "N": N,
        "J": J, "tau": tau, "V": V, "hardwall": hardwall, "phi": phi,
        "statistics": "fermion", "boundary": "PBC", "gauge": "uniform",
        "flux_convention": "right hop exp(+i phi/L); one-sided",
        "one_body_method": "torch.linalg.matrix_exp" if backend == "torch" else "numpy.linalg.eigh",
        "max_onebody_unitarity_error": maximum_unitarity_error,
        "full_basis": basis.complete, "input_batch": input_batch,
        "output_batch_actual": actual_output_batch, "memory_budget_mb": memory_budget_mb,
        "matrix_bytes": output_bytes, "amplitude_bytes": amplitude_bytes,
        "raw_forbidden_probability_max": raw_discarded_max,
        "raw_forbidden_probability_total": raw_discarded_total,
        "hardwall_structural_zero_mask": hardwall,
    }
    if not tilted:
        sums = host.sum(axis=0)
        diagnostics.update(column_sum_error=float(np.max(abs(sums - 1))),
                           minimum_probability=float(host.min()),
                           maximum_probability=float(host.max()))
        if rec.any():
            leakage = 1 - host[np.ix_(rec, rec)].sum(axis=0)
            diagnostics["recurrent_leakage_max"] = float(max(0., leakage.max()))
        # This mask is O(D^2), so accumulate without a second full-sized copy.
        decrease = np.zeros(D)
        for wall in np.unique(basis.walls):
            selected = basis.walls == wall
            decrease[selected] = host[np.ix_(basis.walls < wall, selected)].sum(axis=0)
        diagnostics["wall_decrease_probability_max"] = float(decrease.max())
    if backend == "torch" and target.type == "cuda":
        diagnostics["peak_cuda_allocated_bytes"] = int(torch.cuda.max_memory_allocated(target))
    return BuildResult(matrix, amplitude, amplitude0, diagnostics,
                       {"propagator_seconds": propagator_seconds,
                        "determinant_seconds": determinant_seconds,
                        "build_seconds": total_seconds})


@dataclass(frozen=True)
class RecurrentTransitions:
    """Exact hard-wall transitions inside the maximum-wall block.

    At most 2**(L-2*N) outcomes per input: four for the even-L default,
    two for the odd-L default, and eight for odd-L N=(L-3)/2.
    """

    basis: Basis
    rows: np.ndarray
    columns: np.ndarray
    probabilities: np.ndarray
    displacements: np.ndarray
    J: float
    tau: float

    def sparse(self, phi: float = 0.) -> csr_matrix:
        values = self.probabilities
        if phi != 0:
            values = values * np.exp(1j * phi * self.displacements / self.basis.L)
        return coo_matrix((values, (self.rows, self.columns)),
                          shape=(self.basis.D, self.basis.D)).tocsr()

    def dense(self, phi: float = 0., *, backend: str = "numpy", device: str = "cuda"):
        if backend == "numpy":
            return self.sparse(phi).toarray()
        if backend != "torch":
            raise ValueError("backend must be 'numpy' or 'torch'.")
        torch, target = _torch_device(device)
        values = self.probabilities.astype(np.complex128 if phi != 0 else np.float64)
        if phi != 0:
            values *= np.exp(1j * phi * self.displacements / self.basis.L)
        matrix = torch.zeros((self.basis.D, self.basis.D),
                             dtype=torch.complex128 if phi != 0 else torch.float64,
                             device=target)
        rows = torch.as_tensor(self.rows, dtype=torch.long, device=target)
        cols = torch.as_tensor(self.columns, dtype=torch.long, device=target)
        vals = torch.as_tensor(values, device=target)
        matrix.index_put_((rows, cols), vals, accumulate=True)
        return matrix


def recurrent_transitions(basis: Basis, *, J: float = 1., tau: float = 1.,
                          max_transitions: int = 2_000_000,
                          max_chain_length: int = 64) -> RecurrentTransitions:
    """Exact hard-wall short-chain probabilities and lifted right displacement.

    A particle followed by g empty sites evolves on an open chain of g
    sites: its final barrier site is excluded. Independent chains factor.
    Lengths 1--3 use closed forms; longer chains use their small Hermitian
    eigensystem. Resource guards precede construction or diagonalization.
    """
    if not basis.rec_mask.all() or 2 * basis.N > basis.L:
        raise ValueError("Pass the closed maximum-wall M=N basis from recurrent_basis(L,N).")
    if not np.isfinite([J, tau]).all():
        raise ValueError("J and tau must be finite.")
    chain_lengths: set[int] = set()
    transition_count = 0
    for x in basis.occupations:
        gaps = np.diff(np.concatenate((x, [x[0] + basis.L]))) - 1
        if np.any(gaps < 1):
            raise AssertionError("Invalid maximum-wall gap pattern.")
        chain_lengths.update(int(gap) for gap in gaps)
        transition_count += math.prod(int(gap) for gap in gaps)
        if transition_count > max_transitions:
            raise MemoryError("Exact maximum-wall transitions exceed max_transitions; "
                              "explicitly increase the limit if this is intended.")
    if max(chain_lengths, default=0) > max_chain_length:
        raise MemoryError("Local hard-wall chain exceeds max_chain_length; explicitly "
                          "increase the limit if this is intended.")
    s = J * tau
    local = {1: np.array([1.]),
             2: np.array([np.cos(s)**2, np.sin(s)**2]),
             3: np.array([(1 + np.cos(np.sqrt(2) * s))**2 / 4,
                          np.sin(np.sqrt(2) * s)**2 / 2,
                          (1 - np.cos(np.sqrt(2) * s))**2 / 4])}
    for length in sorted(chain_lengths - local.keys()):
        energies, vectors = scipy.linalg.eigh_tridiagonal(
            np.zeros(length), np.ones(length - 1))
        amplitudes = (vectors * np.exp(-1j * s * energies)) @ vectors[0].conj()
        local[length] = np.abs(amplitudes)**2
    rows, cols, probs, shifts = [], [], [], []
    for column, x in enumerate(basis.occupations):
        gaps = np.diff(np.concatenate((x, [x[0] + basis.L]))) - 1
        active = np.flatnonzero(gaps > 1)
        for moves in product(*(range(int(gaps[i])) for i in active)):
            output = x.copy()
            probability = 1.
            for i, displacement in zip(active, moves):
                output[i] += displacement
                probability *= local[int(gaps[i])][displacement]
            row = basis.state_to_index[tuple(np.sort(output % basis.L))]
            rows.append(row)
            cols.append(column)
            probs.append(probability)
            shifts.append(sum(moves))
    return RecurrentTransitions(basis, np.asarray(rows, dtype=np.int64),
                                np.asarray(cols, dtype=np.int64), np.asarray(probs),
                                np.asarray(shifts, dtype=np.int64), J, tau)


def communication_classes(matrix: Any, *, tolerance: float = 1e-13) -> dict[str, Any]:
    """Strongly connected components and closed classes of column-stochastic P.

    A positive tolerance changes the graph; this diagnostic reports it.
    Diagonal self-loops are sufficient for aperiodicity of a strongly
    connected class. Their absence is reported as inconclusive.
    """
    host = to_numpy(matrix)
    graph = matrix if isinstance(matrix, csr_matrix) else csr_matrix(host > tolerance)
    if isinstance(matrix, csr_matrix):
        graph = matrix.copy()
        graph.data = (graph.data > tolerance).astype(np.int8)
        graph.eliminate_zeros()
    count, labels = connected_components(graph, directed=True, connection="strong")
    closed, self_loops = [], []
    for group in range(count):
        members = np.flatnonzero(labels == group)
        outgoing_rows = graph[:, members].nonzero()[0]
        if np.all(labels[outgoing_rows] == group):
            closed.append(members)
            self_loops.append(bool(np.any(graph.diagonal()[members] > 0)))
    return {"component_count": count, "labels": labels, "closed_classes": closed,
            "closed_class_count": len(closed), "closed_has_self_loop": self_loops,
            "graph_tolerance": tolerance}


def _eigenvalue_clusters(values: np.ndarray, tolerance: float) -> list[np.ndarray]:
    remaining = np.ones(len(values), dtype=bool)
    groups = []
    for seed in np.argsort(values.real):
        if remaining[seed]:
            members = np.flatnonzero(remaining & (abs(values - values[seed]) <= tolerance))
            remaining[members] = False
            groups.append(members)
    return groups


def spectral_diagnostics(matrix: Any, basis: Basis, *, backend: str | None = None,
                         device: str = "cuda", stationary_tolerance: float = 1e-8,
                         degeneracy_tolerance: float = 1e-8,
                         left_pairing_tolerance: float = 1e-8,
                         amplitudes: Any | None = None,
                         hs_max_dimension: int = 512,
                         cluster_weight_limit: int = 256) -> dict[str, Any]:
    """Full left/right eigensystem, projection weights and sensitivity.

    Results are host NumPy arrays, with columns of ``right``/``left``
    normalized in Euclidean norm. CUDA solves A and A† independently and
    pairs their eigenvalues by minimal total distance. ``left_evals`` are
    the conjugated native A† eigenvalues, ``left_residual`` uses these
    native values, and ``paired_left_residual`` tests the proposed match to
    ``evals``. For very nonnormal matrices the two solves can differ beyond
    floating-point backward error; such matches are explicitly unresolved.
    ``condition`` is only defined for isolated, resolved pairs.
    Repeated/near-degenerate modes have NaN condition numbers and
    ``individual_weight_basis_dependent=True``. Orthogonalized subspace
    averages are supplied for manageable clusters.

    ``chi_ss`` projects onto ker(P-I) in configuration space. Optional
    ``chi_ss_hs`` uses the Gram matrix of rank-one output projectors and
    therefore measures Hilbert--Schmidt projection of lifted quantum
    eigenoperators. It is undefined at lambda=0 and guarded for small D.
    """
    backend = ("torch" if hasattr(matrix, "detach") else "numpy") if backend is None else backend
    if matrix.shape != (basis.D, basis.D):
        raise ValueError("Matrix shape and basis dimension disagree.")
    start = time.perf_counter()
    if backend == "torch":
        torch, target = _torch_device(device)
        A = matrix.to(device=target, dtype=torch.complex128) if hasattr(matrix, "to") else torch.as_tensor(matrix, dtype=torch.complex128, device=target)
        _synchronize(backend, device)
        values_t, right_t = torch.linalg.eig(A)
        left_values_t, left_t = torch.linalg.eig(A.mH)
        values, left_values = to_numpy(values_t), to_numpy(left_values_t)
        _, permutation = linear_sum_assignment(abs(values[:, None] - left_values.conj()[None, :]))
        left_t = left_t[:, torch.as_tensor(permutation, device=target)]
        matched_left_values_t = left_values_t[torch.as_tensor(permutation, device=target)]
        left_evals = to_numpy(matched_left_values_t.conj())
        right_t = right_t / torch.linalg.vector_norm(right_t, dim=0)
        left_t = left_t / torch.linalg.vector_norm(left_t, dim=0)
        normA = torch.linalg.matrix_norm(A, ord="fro")
        scale = normA + values_t.abs()
        right_residual = to_numpy(torch.linalg.vector_norm(A @ right_t - right_t * values_t, dim=0) / scale)
        adjoint_left = A.mH @ left_t
        left_residual = to_numpy(torch.linalg.vector_norm(adjoint_left - left_t * matched_left_values_t, dim=0) /
                                 (normA + matched_left_values_t.abs()))
        paired_left_residual = to_numpy(torch.linalg.vector_norm(adjoint_left - left_t * values_t.conj(), dim=0) / scale)
        right, left = to_numpy(right_t), to_numpy(left_t)
        _synchronize(backend, device)
    elif backend == "numpy":
        A = np.asarray(matrix, dtype=np.complex128)
        values, left, right = scipy.linalg.eig(A, left=True, right=True, check_finite=True)
        right /= np.linalg.norm(right, axis=0)
        left /= np.linalg.norm(left, axis=0)
        scale = np.linalg.norm(A, ord="fro") + abs(values)
        right_residual = np.linalg.norm(A @ right - right * values, axis=0) / scale
        left_residual = np.linalg.norm(A.conj().T @ left - left * values.conj(), axis=0) / scale
        paired_left_residual = left_residual.copy()
        left_evals = values.copy()
    else:
        raise ValueError("backend must be 'numpy' or 'torch'.")
    eig_seconds = time.perf_counter() - start
    pairing_error = abs(values - left_evals)
    pairing_unresolved = pairing_error > left_pairing_tolerance * (1 + abs(values))
    weights = abs(right)**2
    weights /= weights.sum(axis=0)
    wall_values = np.unique(basis.walls)
    chi_s = np.stack([weights[basis.walls == s].sum(axis=0) for s in wall_values])
    chi_rec = weights[basis.rec_mask].sum(axis=0)
    stationary = abs(values - 1) <= stationary_tolerance
    Qss = scipy.linalg.orth(right[:, stationary]) if stationary.any() else np.empty((basis.D, 0), dtype=complex)
    chi_ss = np.sum(abs(Qss.conj().T @ right)**2, axis=0)
    clusters = _eigenvalue_clusters(values, degeneracy_tolerance)
    cluster_index = np.empty(len(values), dtype=int)
    basis_dependent = np.zeros(len(values), dtype=bool)
    cluster_reports = []
    cluster_chi_rec = np.empty(len(values))
    overlap = np.sum(left.conj() * right, axis=0)
    condition = np.divide(1., abs(overlap), out=np.full(len(values), np.inf), where=abs(overlap) > 0)
    for i, group in enumerate(clusters):
        cluster_index[group] = i
        basis_dependent[group] = len(group) > 1
        if len(group) > cluster_weight_limit:
            cluster_chi_rec[group] = np.nan
            cluster_reports.append({"indices": group, "size": len(group), "rank": None,
                                    "chi_rec_average": np.nan, "reason": "cluster_weight_limit"})
            continue
        Q = scipy.linalg.orth(right[:, group])
        weight = float(np.linalg.norm(Q[basis.rec_mask], "fro")**2 / max(Q.shape[1], 1))
        cluster_chi_rec[group] = weight
        cluster_reports.append({"indices": group, "size": len(group), "rank": Q.shape[1],
                                "chi_rec_average": weight,
                                "chi_ss_average": float(np.linalg.norm(Qss.conj().T @ Q, "fro")**2 / max(Q.shape[1], 1))})
    condition[basis_dependent] = np.nan
    condition[pairing_unresolved] = np.nan
    nonstationary = ~stationary
    result: dict[str, Any] = {
        "evals": values, "right": right, "left": left, "left_evals": left_evals,
        "chi_rec": chi_rec, "chi_s": chi_s, "wall_weights": chi_s,
        "wall_values": wall_values, "mean_wall": wall_values @ chi_s,
        "chi_ss": np.clip(chi_ss, 0., 1.), "Q_ss": Qss,
        "ipr": np.sum(weights**2, axis=0), "condition": condition,
        "right_residual": right_residual, "left_residual": left_residual,
        "left_self_residual": left_residual,
        "paired_left_residual": paired_left_residual,
        "left_pairing_error": pairing_error,
        "left_pairing_unresolved": pairing_unresolved,
        "left_pairing_tolerance": left_pairing_tolerance,
        "unresolved_left_pairing_count": int(pairing_unresolved.sum()),
        "max_left_pairing_error": float(pairing_error.max()),
        "max_paired_left_residual": float(paired_left_residual.max()),
        "max_right_residual": float(right_residual.max()),
        "max_left_residual": float(left_residual.max()),
        "max_isolated_condition": float(np.nanmax(condition)) if np.isfinite(condition).any() else np.nan,
        "residual_norm_convention": "Frobenius matrix norm",
        "stationary_multiplicity": int(stationary.sum()),
        "stationary_subspace_rank": Qss.shape[1],
        "spectral_radius": float(abs(values).max()),
        "relaxation_gap": float(1 - abs(values[nonstationary]).max()) if nonstationary.any() else np.nan,
        "degeneracy_cluster_index": cluster_index,
        "individual_weight_basis_dependent": basis_dependent,
        "cluster_chi_rec": cluster_chi_rec, "cluster_reports": cluster_reports,
        "stationary_tolerance": stationary_tolerance,
        "degeneracy_tolerance": degeneracy_tolerance,
        "eig_seconds": eig_seconds, "backend": backend,
        "device": device if backend == "torch" else "cpu",
        "extra_liouville_zero_count": basis.D**2 - basis.D,
    }
    if amplitudes is not None:
        if basis.D > hs_max_dimension:
            result["chi_ss_hs_skipped"] = f"D exceeds hs_max_dimension={hs_max_dimension}"
        else:
            if backend == "torch":
                amp = amplitudes.to(device=target, dtype=torch.complex128) if hasattr(amplitudes, "to") else torch.as_tensor(amplitudes, dtype=torch.complex128, device=target)
                gram_t = (amp.mH @ amp).abs().square().to(torch.complex128)
                gram_right = to_numpy(gram_t @ right_t)
                gram = to_numpy(gram_t)
            else:
                amp = to_numpy(amplitudes)
                gram = abs(amp.conj().T @ amp)**2
                gram_right = gram @ right
            H = Qss.conj().T @ gram @ Qss
            coupling = Qss.conj().T @ gram_right
            denominator = np.sum(right.conj() * gram_right, axis=0).real
            numerator = np.sum(coupling.conj() * (np.linalg.pinv(H, rcond=1e-12) @ coupling), axis=0).real if len(H) else np.zeros(basis.D)
            valid = (abs(values) > 1e-10) & (denominator > 1e-14)
            hs = np.full(basis.D, np.nan)
            hs[valid] = np.clip(numerator[valid] / denominator[valid], 0., 1.)
            result["chi_ss_hs"] = hs
            result["hs_projection_method"] = "Gram matrix of output rank-one projectors"
    return result


def winding_scan(matrix_factory: Callable[[float], Any], xi: complex, *,
                  nphi: int = 128, backend: str = "numpy", device: str = "cuda",
                  compute_eigenvalues: bool = True, basis: Basis | None = None,
                  gap_tolerance: float = 1e-10) -> dict[str, Any]:
    """Sample a complete one-sided-flux loop using slogdet and singular gaps.

    Uses nphi intervals and nphi+1 samples, including both endpoints.
    ``winding`` is the sampled phase sum; a reliable integer additionally
    requires an open gap and convergence under doubling nphi. Endpoint
    similarity is checked with G_mm=exp(2pi i sum_j x_j/L) if basis is given.
    The returned finite sampled minimum is not a continuous-gap proof.
    """
    if nphi < 4:
        raise ValueError("nphi must be >=4.")
    if backend not in ("numpy", "torch"):
        raise ValueError("backend must be 'numpy' or 'torch'.")
    phi = np.linspace(0., 2 * np.pi, nphi + 1)
    phases, logabs, gaps, evals = [], [], [], []
    first = last = None
    _synchronize(backend, device)
    start = time.perf_counter()
    for index, flux in enumerate(phi):
        A = matrix_factory(float(flux))
        if backend == "torch":
            torch, target = _torch_device(device)
            A = A.to(dtype=torch.complex128, device=target) if hasattr(A, "to") else torch.as_tensor(A, dtype=torch.complex128, device=target)
            shifted = A - xi * torch.eye(A.shape[0], dtype=torch.complex128, device=target)
            sign, logdet = torch.linalg.slogdet(shifted)
            phases.append(float(torch.angle(sign).item()))
            logabs.append(float(logdet.item()))
            gaps.append(float(torch.linalg.svdvals(shifted)[-1].item()))
            if compute_eigenvalues:
                evals.append(to_numpy(torch.linalg.eigvals(A)))
        else:
            A = to_numpy(A).astype(np.complex128, copy=False)
            shifted = A - xi * np.eye(len(A))
            sign, logdet = np.linalg.slogdet(shifted)
            phases.append(float(np.angle(sign)))
            logabs.append(float(logdet))
            gaps.append(float(scipy.linalg.svdvals(shifted)[-1]))
            if compute_eigenvalues:
                evals.append(scipy.linalg.eigvals(A))
        if index == 0:
            first = to_numpy(A).copy()
        if index == nphi:
            last = to_numpy(A).copy()
    _synchronize(backend, device)
    elapsed = time.perf_counter() - start
    phases = np.asarray(phases)
    differences = np.angle(np.exp(1j * np.diff(phases)))
    winding = float(differences.sum() / (2 * np.pi))
    det_endpoint_error = float(abs(np.angle(np.exp(1j * (phases[-1] - phases[0])))))
    endpoint_error = np.nan
    if basis is not None:
        G = np.exp(2j * np.pi * basis.site_sums / basis.L)
        predicted = G[:, None] * first * G.conj()[None, :]
        endpoint_error = float(np.linalg.norm(last - predicted) / max(np.linalg.norm(first), 1e-300))
    result = {"xi": complex(xi), "phi": phi, "det_phase": phases,
              "determinant_phase": phases, "unwrapped_phase": np.r_[phases[0], phases[0] + np.cumsum(differences)],
              "logabsdet": np.asarray(logabs), "sigma_min": np.asarray(gaps),
              "winding": winding, "rounded_winding": int(round(winding)),
              "rounding_error": abs(winding - round(winding)),
              "max_phase_step": float(abs(differences).max()),
              "min_gap": float(min(gaps)), "minimum_singular_gap": float(min(gaps)),
              "sampled_gap_open": bool(min(gaps) > gap_tolerance),
              "endpoint_error": endpoint_error,
              "determinant_endpoint_phase_error": det_endpoint_error,
              "endpoint_logabs_error": float(abs(logabs[-1] - logabs[0])),
              "nphi": nphi, "seconds": elapsed, "backend": backend,
              "device": device if backend == "torch" else "cpu"}
    result["sampled_phase_resolved"] = bool(result["max_phase_step"] < np.pi / 2)
    result["sampled_integer_reliable"] = bool(result["sampled_gap_open"] and
                                               result["sampled_phase_resolved"] and
                                               result["rounding_error"] < 1e-7 and
                                               det_endpoint_error < 1e-7)
    result["winding_status"] = ("sampled_integer; mesh_doubling_required"
                                 if result["sampled_integer_reliable"] else
                                 "unresolved_gap_or_phase; do_not_interpret_as_integer")
    if compute_eigenvalues:
        result["evals"] = np.asarray(evals)
    return result


def translation_sectors(basis: Basis) -> dict[int, np.ndarray]:
    """Orthonormal configuration-space momentum bases Q_n, k=2pi*n/L.

    Short translation orbits are handled explicitly: an orbit of length
    ell contributes only if n*ell is divisible by L. These vectors apply
    to P/F in uniform gauge, where fermionic translation signs cancel
    between the ket and bra amplitudes.
    """
    visited: set[int] = set()
    orbits = []
    for index, positions in enumerate(basis.occupations):
        if index in visited:
            continue
        orbit, current = [], tuple(positions)
        while True:
            try:
                target = basis.state_to_index[current]
            except KeyError as error:
                raise ValueError("Basis is not closed under translation.") from error
            if target in orbit:
                break
            orbit.append(target)
            current = tuple(np.sort((np.asarray(current) + 1) % basis.L))
        visited.update(orbit)
        orbits.append(orbit)
    sectors = {}
    for n in range(basis.L):
        compatible = [orbit for orbit in orbits if (n * len(orbit)) % basis.L == 0]
        Q = np.zeros((basis.D, len(compatible)), dtype=np.complex128)
        for column, orbit in enumerate(compatible):
            Q[orbit, column] = np.exp(-2j * np.pi * n * np.arange(len(orbit)) / basis.L) / np.sqrt(len(orbit))
        sectors[n] = Q
    return sectors


def momentum_blocks(matrix: Any, basis: Basis, *, backend: str = "numpy",
                     device: str = "cuda") -> dict[int, Any]:
    """Compress a translation-invariant P/F to all allowed momentum blocks."""
    sectors = translation_sectors(basis)
    if backend == "numpy":
        A = to_numpy(matrix)
        return {n: Q.conj().T @ A @ Q for n, Q in sectors.items()}
    if backend != "torch":
        raise ValueError("backend must be 'numpy' or 'torch'.")
    torch, target = _torch_device(device)
    A = matrix.to(dtype=torch.complex128, device=target) if hasattr(matrix, "to") else torch.as_tensor(matrix, dtype=torch.complex128, device=target)
    result = {}
    for n, Q in sectors.items():
        q = torch.as_tensor(Q, device=target)
        result[n] = q.mH @ A @ q
    return result
