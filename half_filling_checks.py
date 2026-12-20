"""Independent small-system checks of ``half_filling_core``.

Nothing is executed on import.  Call ``validation_report`` or run
``python half_filling_checks.py --backend torch --device cuda``.
The signed Fock-space reference below deliberately does not use the Slater
construction, barrier helper, or recurrent-transition code being tested.
All references use canonical fermions, periodic boundaries, and right-hop
phase ``exp(+1j * phi / L)``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from typing import Any

import numpy as np
from scipy.linalg import expm
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def _numpy(array: Any) -> np.ndarray:
    """Explicit transfer for references; numerical construction may use a GPU."""
    if hasattr(array, "detach"):
        return array.detach().cpu().resolve_conj().numpy()
    if hasattr(array, "get"):
        return array.get()
    return np.asarray(array)


def _occupations(basis: Any) -> list[tuple[int, ...]]:
    return [tuple(int(site) for site in row) for row in _numpy(basis.occupations)]


def _walls(configuration: tuple[int, ...], L: int) -> tuple[int, ...]:
    occupied = set(configuration)
    return tuple(j for j in range(L) if j not in occupied and (j + 1) % L in occupied)


def direct_fock_amplitudes(
    occupations: list[tuple[int, ...]],
    L: int,
    *,
    J: float = 1.0,
    tau: float = 1.0,
    V: float = 7.0,
    hardwall: bool = False,
    phi: float = 0.0,
) -> np.ndarray:
    """Dense reference from explicit creation/annihilation operators.

    The many-body Hamiltonian is built separately for every measurement
    outcome.  Hard walls cut all incident links; the initial empty-wall
    sector is invariant under this full Fock-space Hamiltonian.
    """
    D = len(occupations)
    masks = [sum(1 << j for j in state) for state in occupations]
    index = {mask: row for row, mask in enumerate(masks)}
    amplitude = np.empty((D, D), dtype=np.complex128)
    for column, initial in enumerate(occupations):
        barriers = set(_walls(initial, L))
        hamiltonian = np.zeros((D, D), dtype=np.complex128)
        for source_column, mask in enumerate(masks):
            if not hardwall:
                hamiltonian[source_column, source_column] = V * sum(
                    bool(mask & (1 << site)) for site in barriers
                )
            for j in range(L):
                k = (j + 1) % L
                if hardwall and (j in barriers or k in barriers):
                    continue
                for source, target, phase in (
                    (j, k, np.exp(1j * phi / L)),
                    (k, j, np.exp(-1j * phi / L)),
                ):
                    if not (mask & (1 << source)) or mask & (1 << target):
                        continue
                    annihilation_parity = (mask & ((1 << source) - 1)).bit_count()
                    removed = mask ^ (1 << source)
                    creation_parity = (removed & ((1 << target) - 1)).bit_count()
                    sign = (-1) ** (annihilation_parity + creation_parity)
                    destination = removed | (1 << target)
                    hamiltonian[index[destination], source_column] += J * phase * sign
        amplitude[:, column] = expm(-1j * tau * hamiltonian)[:, column]
    return amplitude


def direct_short_chain_matrix(
    occupations: list[tuple[int, ...]],
    L: int,
    *,
    J: float = 1.0,
    tau: float = 1.0,
    phi: float = 0.0,
) -> np.ndarray:
    """Closed hard-wall block from independent open-chain exponentials.

    Unlike a displacement inferred from final occupations, the lifted
    nonnegative displacement retains a right hop across the PBC seam.
    This reference accepts any independent-set configuration basis.
    """
    D = len(occupations)
    index = {state: row for row, state in enumerate(occupations)}
    matrix = np.zeros((D, D), dtype=np.complex128)
    local_probabilities: dict[int, np.ndarray] = {}
    for column, initial in enumerate(occupations):
        if len(_walls(initial, L)) != len(initial):
            raise ValueError("Short-chain reference requires maximal-wall configurations.")
        next_sites = initial[1:] + (initial[0] + L,)
        gaps = [next_site - site - 1 for site, next_site in zip(initial, next_sites)]
        for gap in gaps:
            if gap not in local_probabilities:
                h = np.zeros((gap, gap), dtype=np.float64)
                for j in range(gap - 1):
                    h[j + 1, j] = h[j, j + 1] = J
                local_probabilities[gap] = np.abs(expm(-1j * tau * h)[:, 0]) ** 2
        for displacement in itertools.product(*(range(gap) for gap in gaps)):
            final = tuple(sorted((site + d) % L for site, d in zip(initial, displacement)))
            probability = math.prod(local_probabilities[gap][d] for gap, d in zip(gaps, displacement))
            matrix[index[final], column] += probability * np.exp(1j * phi * sum(displacement) / L)
    return matrix


def sampled_slater_amplitudes(
    occupations: list[tuple[int, ...]],
    L: int,
    source_indices: np.ndarray,
    *,
    J: float = 1.0,
    tau: float = 1.0,
    V: float = 7.0,
    hardwall: bool = False,
    phi: float = 0.0,
) -> np.ndarray:
    """Independent CPU expm/Slater reference for selected source columns.

    Only L×L Hamiltonians and D×N×N minors are needed; no full many-body
    exponential or D×D CPU reference is built.  The conditional one-body
    Hamiltonian is assembled here without calling implementation helpers.
    """
    positions = np.asarray(occupations, dtype=np.int64)
    result = np.empty((len(occupations), len(source_indices)), dtype=np.complex128)
    for sample, column in enumerate(source_indices):
        initial = occupations[int(column)]
        barriers = set(_walls(initial, L))
        h = np.zeros((L, L), dtype=np.complex128)
        for j in range(L):
            k = (j + 1) % L
            if hardwall and (j in barriers or k in barriers):
                continue
            h[k, j] += J * np.exp(1j * phi / L)
            h[j, k] += J * np.exp(-1j * phi / L)
        if not hardwall:
            for j in barriers:
                h[j, j] = V
        propagator = expm(-1j * tau * h)
        minors = propagator[positions[:, :, None], np.asarray(initial)[None, None, :]]
        result[:, sample] = np.linalg.det(minors)
    return result


def _spectral_matching_error(first: np.ndarray, second: np.ndarray) -> float:
    if len(first) != len(second):
        return float("inf")
    distance = np.abs(first[:, None] - second[None, :])
    rows, columns = linear_sum_assignment(distance)
    return float(np.max(distance[rows, columns], initial=0.0))


def _closed_communication_classes(matrix: np.ndarray, tolerance: float = 1e-12) -> list[list[int]]:
    adjacency = matrix > tolerance
    count, labels = connected_components(csr_matrix(adjacency.T), directed=True, connection="strong")
    closed: list[list[int]] = []
    for label in range(count):
        vertices = np.flatnonzero(labels == label)
        outside = np.flatnonzero(labels != label)
        if not np.any(adjacency[np.ix_(outside, vertices)]):
            closed.append(vertices.tolist())
    return closed


def validation_report(
    backend: str = "numpy",
    device: str = "cuda",
    *,
    include_winding: bool = True,
    assert_checks: bool = True,
) -> dict[str, Any]:
    """Run independent protocol/physics checks, returning a JSON-safe report.

    ``backend`` selects the implementation under test; CPU SciPy references
    are intentionally retained even when construction runs on CUDA.  Dense
    references never exceed ``L=10``.  Set ``assert_checks=False`` to collect
    failures for diagnosis instead of raising an assertion at completion.
    """
    import half_filling_core as core

    started = time.perf_counter()
    checks: dict[str, dict[str, Any]] = {}

    def check(name: str, passed: bool, **measurements: Any) -> None:
        checks[name] = {"passed": bool(passed), **measurements}

    def build(basis: Any, **kwargs: Any) -> Any:
        return core.build_matrix(
            basis,
            backend=backend,
            device=device,
            input_batch=16,
            output_batch=256,
            memory_budget_mb=128,
            **kwargs,
        )

    expected_propagator_method = "torch.linalg.matrix_exp" if backend == "torch" else "numpy.linalg.eigh"

    # A seam-crossing example fixes the classical feedback rule independently.
    example_basis = core.make_basis(8, 4)
    example_states = _occupations(example_basis)
    example_column = example_states.index((0, 1, 2, 6))
    expected_barriers = np.array([False, False, False, False, False, True, False, True])
    actual_barriers = _numpy(example_basis.barriers)[example_column].astype(bool)
    check("empty_left_wall_rule", np.array_equal(actual_barriers, expected_barriers),
          barriers=np.flatnonzero(actual_barriers).tolist(), expected=[5, 7])
    all_barriers_correct = all(
        tuple(np.flatnonzero(row)) == _walls(state, 8)
        for row, state in zip(_numpy(example_basis.barriers), example_states)
    )
    check("all_feedback_masks_L8N4", all_barriers_correct)

    # The selected odd-L convention is the nearest integer below half
    # filling; explicit three-excess-hole coverage below remains useful.
    odd_default_matches = True
    odd_default_sizes = []
    for odd_L in (5, 7, 9):
        default_basis = core.recurrent_basis(odd_L)
        selected_N = (odd_L - 1) // 2
        explicit_basis = core.recurrent_basis(odd_L, selected_N)
        odd_default_matches = odd_default_matches and default_basis.N == selected_N \
            and _occupations(default_basis) == _occupations(explicit_basis)
        odd_default_sizes.append({"L": odd_L, "N": default_basis.N, "dimension": default_basis.D})
    check("odd_default_nearest_below_half", odd_default_matches, cases=odd_default_sizes)

    # Phase-sensitive tests catch fermion PBC signs, missing conjugation and
    # a reversed flux convention, which probability-only tests would miss.
    # The odd-L reference has even N: it catches the minus sign for a
    # fermion crossing the PBC seam that is absent in the L=6,N=3 case.
    for L, N in ((6, 3), (5, 2)):
        basis = core.make_basis(L, N)
        occupations = _occupations(basis)
        for hardwall in (False, True):
            zero_reference = direct_fock_amplitudes(occupations, L, V=7.0, hardwall=hardwall)
            for phi in (0.0, 0.73):
                result = build(basis, V=7.0, hardwall=hardwall, phi=phi, return_amplitudes=True)
                reference = direct_fock_amplitudes(occupations, L, V=7.0, hardwall=hardwall, phi=phi)
                amplitude_error = float(np.max(np.abs(_numpy(result.amplitudes) - reference)))
                matrix_error = float(np.max(np.abs(_numpy(result.matrix) - reference * zero_reference.conj())))
                size_prefix = "" if L == 6 else f"L{L}N{N}_"
                label = f"{size_prefix}{'hardwall' if hardwall else 'finiteV7'}_phi{phi:g}"
                check(f"fock_vs_slater_{label}", max(amplitude_error, matrix_error) < 1e-10,
                      amplitude_max_error=amplitude_error, reduced_matrix_max_error=matrix_error)
                if phi == 0:
                    matrix = _numpy(result.matrix)
                    column_error = float(np.max(np.abs(matrix.sum(axis=0) - 1)))
                    check(f"stochastic_{label}", column_error < 1e-10 and matrix.real.min() >= -1e-12,
                          max_column_error=column_error, smallest_entry=float(matrix.real.min()))

    # Independent explicit Liouville construction, with vec_F(K rho K†).
    small_basis = core.make_basis(4, 2)
    small_occupations = _occupations(small_basis)
    amplitudes = direct_fock_amplitudes(small_occupations, 4, V=7.0)
    D = len(small_occupations)
    channel = np.zeros((D * D, D * D), dtype=np.complex128)
    kraus_completeness = np.zeros((D, D), dtype=np.complex128)
    for m in range(D):
        kraus = np.zeros((D, D), dtype=np.complex128)
        kraus[:, m] = amplitudes[:, m]
        channel += np.kron(kraus.conj(), kraus)
        kraus_completeness += kraus.conj().T @ kraus
    reduced = _numpy(build(small_basis, V=7.0).matrix)
    expected_eigenvalues = np.concatenate((np.linalg.eigvals(reduced), np.zeros(D * D - D)))
    channel_eigenvalues = np.linalg.eigvals(channel)
    channel_spectrum_error = _spectral_matching_error(channel_eigenvalues, expected_eigenvalues)
    completeness_error = float(np.max(np.abs(kraus_completeness - np.eye(D))))
    check("direct_Liouville_reduction_L4N2", channel_spectrum_error < 1e-9 and completeness_error < 1e-10,
          eigenvalue_matching_error=channel_spectrum_error, kraus_completeness_error=completeness_error,
          extra_zero_eigenvalues=D * D - D,
          measured_zero_eigenvalues=int(np.count_nonzero(np.abs(channel_eigenvalues) < 1e-10)))

    # The same product identity also holds for the one-sided-flux family,
    # whose right factor is K_m(0)* rather than K_m(phi)*.
    twisted_amplitudes = direct_fock_amplitudes(small_occupations, 4, V=7.0, phi=0.73)
    twisted_channel = np.zeros_like(channel)
    for m in range(D):
        left_kraus = np.zeros((D, D), dtype=np.complex128)
        right_kraus = np.zeros((D, D), dtype=np.complex128)
        left_kraus[:, m] = twisted_amplitudes[:, m]
        right_kraus[:, m] = amplitudes[:, m]
        twisted_channel += np.kron(right_kraus.conj(), left_kraus)
    twisted_reduced = _numpy(build(small_basis, V=7.0, phi=0.73).matrix)
    twisted_expected = np.concatenate((np.linalg.eigvals(twisted_reduced), np.zeros(D * D - D)))
    twisted_error = _spectral_matching_error(np.linalg.eigvals(twisted_channel), twisted_expected)
    check("direct_twisted_Liouville_reduction_L4N2", twisted_error < 1e-9,
          eigenvalue_matching_error=twisted_error, phi=0.73)

    # Each full hard-wall matrix is compared to two independent constructions
    # of its closed block; recurrence is also checked as a directed graph.
    # Odd L includes both N=(L-1)/2 (one excess hole) and explicit
    # N=floor(L/2)-1 coverage (three excess holes). The latter needs
    # four-site local chains.
    for L in (5, 6, 7, 8, 9, 10):
        for N in (L // 2, L // 2 - 1):
            label = f"L{L}N{N}"
            basis = core.make_basis(L, N)
            states = _occupations(basis)
            result = build(basis, hardwall=True)
            matrix = _numpy(result.matrix).real
            walls = np.array([len(_walls(state, L)) for state in states])
            rec_rows = np.flatnonzero(walls == N)
            check(f"basis_wall_metadata_{label}",
                  np.array_equal(_numpy(basis.walls), walls)
                  and np.array_equal(_numpy(basis.rec_mask).astype(bool), walls == N))
            expected_count = L * math.comb(L - N, N) // (L - N)
            rec_basis = core.recurrent_basis(L, N)
            rec_states = _occupations(rec_basis)
            rec_index = {state: i for i, state in enumerate(rec_states)}
            order = [rec_index[states[row]] for row in rec_rows]
            rec_matrix = _numpy(core.recurrent_transitions(rec_basis).dense(
                backend=backend, device=device))
            short_reference = direct_short_chain_matrix(rec_states, L)
            direct_block = matrix[np.ix_(rec_rows, rec_rows)]
            rec_error = float(np.max(np.abs(direct_block - rec_matrix[np.ix_(order, order)])))
            short_error = float(np.max(np.abs(rec_matrix - short_reference)))
            count_correct = len(rec_rows) == len(rec_states) == expected_count
            excess_holes = L - 2 * N
            if excess_holes == 2:
                count_correct = count_correct and expected_count == L * L // 4
            maximum_outputs = int(np.count_nonzero(np.abs(rec_matrix) > 1e-12, axis=0).max())
            maximum_gap = max(
                next_site - site - 1
                for state in rec_states
                for site, next_site in zip(state, state[1:] + (state[0] + L,))
            )
            check(f"closed_short_chain_{label}",
                  count_correct and max(rec_error, short_error) < 1e-10
                  and maximum_outputs <= 2 ** excess_holes and maximum_gap == excess_holes + 1,
                  recurrent_dimension=len(rec_rows), expected_dimension=expected_count,
                  full_block_max_error=rec_error, short_chain_max_error=short_error,
                  maximum_nonzero_outputs=maximum_outputs,
                  excess_holes=excess_holes, maximum_local_chain_sites=maximum_gap)

            if L % 2:
                phi = 0.73
                flux_matrix = _numpy(build(basis, hardwall=True, phi=phi).matrix)
                rec_flux = _numpy(core.recurrent_transitions(rec_basis).dense(
                    phi=phi, backend=backend, device=device))
                reference_flux = direct_short_chain_matrix(rec_states, L, phi=phi)
                flux_block_error = float(np.max(np.abs(
                    flux_matrix[np.ix_(rec_rows, rec_rows)] - rec_flux[np.ix_(order, order)])))
                flux_reference_error = float(np.max(np.abs(rec_flux - reference_flux)))
                check(f"odd_flux_full_vs_short_chain_{label}",
                      max(flux_block_error, flux_reference_error) < 1e-10,
                      phi=phi, full_block_max_error=flux_block_error,
                      independent_short_chain_max_error=flux_reference_error)

            decreasing = walls[:, None] < walls[None, :]
            decrease_probability = float(np.max(np.sum(np.where(decreasing, matrix, 0.0), axis=0)))
            leakage = float(np.max(np.sum(matrix[np.ix_(walls < N, rec_rows)], axis=0), initial=0.0))
            column_error = float(np.max(np.abs(matrix.sum(axis=0) - 1)))
            classes = _closed_communication_classes(matrix)
            expected_class_sizes = [1, 1] if 2 * N == L else [expected_count]
            class_sizes = sorted(len(vertices) for vertices in classes)
            all_classes_maximal = all(np.all(walls[vertices] == N) for vertices in classes)
            check(f"hardwall_monotonicity_and_graph_{label}",
                  decrease_probability < 1e-12 and leakage < 1e-12 and column_error < 1e-10
                  and class_sizes == expected_class_sizes and all_classes_maximal,
                  maximum_M_decrease_probability=decrease_probability,
                  maximum_recurrent_leakage=leakage, maximum_column_error=column_error,
                  closed_class_sizes=class_sizes, expected_closed_class_sizes=expected_class_sizes)

            values = np.linalg.eigvals(matrix)
            stationary_count = int(np.count_nonzero(np.abs(values - 1) < 1e-8))
            expected_stationary = 2 if 2 * N == L else 1
            absorbing_count = int(np.count_nonzero(np.all(np.abs(matrix - np.eye(len(states))) < 1e-10, axis=0)))
            spectral_radius = float(np.max(np.abs(values)))
            expected_absorbing = 2 if 2 * N == L else 0
            check(f"stationary_spectrum_{label}", stationary_count == expected_stationary
                  and absorbing_count == expected_absorbing and spectral_radius < 1 + 1e-10,
                  stationary_multiplicity=stationary_count, expected_multiplicity=expected_stationary,
                  absorbing_configuration_count=absorbing_count,
                  expected_absorbing_configuration_count=expected_absorbing,
                  spectral_radius=spectral_radius)

    # Uniform-gauge endpoints close by similarity, not elementwise equality.
    basis = core.make_basis(6, 3)
    states = _occupations(basis)
    zero = _numpy(build(basis, V=7.0, phi=0).matrix)
    endpoint = _numpy(build(basis, V=7.0, phi=2 * np.pi).matrix)
    gauge = np.exp(2j * np.pi * np.array([sum(state) for state in states]) / 6)
    expected_endpoint = gauge[:, None] * zero * gauge[None, :].conj()
    gauge_error = float(np.max(np.abs(endpoint - expected_endpoint)))
    check("uniform_gauge_endpoint_finite_L6N3", gauge_error < 1e-10, maximum_error=gauge_error)

    # Finite barriers must not inherit exact absorption from hard walls.
    basis = core.make_basis(6, 3)
    matrix = _numpy(build(basis, V=20.0).matrix).real
    rec_mask = np.array([len(_walls(state, 6)) == 3 for state in _occupations(basis)])
    leakage = 1 - matrix[np.ix_(rec_mask, rec_mask)].sum(axis=0)
    expected_leakage = 0.0254063
    leakage_error = float(np.max(np.abs(leakage - expected_leakage)))
    check("finite_barrier_absorbing_state_leakage", leakage_error < 2e-6 and float(leakage.min()) > 0,
          minimum_leakage=float(leakage.min()), maximum_leakage=float(leakage.max()),
          reference_leakage=expected_leakage, maximum_reference_error=leakage_error)

    # A batched eigensolver can return nonorthogonal eigenvectors for an
    # exactly degenerate conditional H, which corrupts the reconstructed
    # propagator. Check both repeated zero-H inputs and repeated
    # disconnected dimers.
    alternating_basis = core.recurrent_basis(10, 5)
    alternating_result = build(alternating_basis, hardwall=True, return_amplitudes=True)
    zero_h_error = float(np.max(np.abs(_numpy(alternating_result.amplitudes) - np.eye(2))))
    repeated_basis = core.recurrent_basis(10, 4)
    repeated_result = build(repeated_basis, hardwall=True)
    repeated_reference = direct_short_chain_matrix(_occupations(repeated_basis), 10)
    repeated_error = float(np.max(np.abs(_numpy(repeated_result.matrix) - repeated_reference)))
    degenerate_unitarity = max(float(result.diagnostics["max_onebody_unitarity_error"])
                               for result in (alternating_result, repeated_result))
    degenerate_methods = [result.diagnostics["one_body_method"]
                          for result in (alternating_result, repeated_result)]
    check("degenerate_batched_propagator_L10",
          max(zero_h_error, repeated_error, degenerate_unitarity) < 1e-10
          and all(method == expected_propagator_method for method in degenerate_methods),
          alternating_zero_H_amplitude_max_error=zero_h_error,
          repeated_disconnected_block_probability_max_error=repeated_error,
          maximum_onebody_unitarity_error=degenerate_unitarity,
          one_body_methods=degenerate_methods,
          expected_one_body_method=expected_propagator_method)
    del alternating_result, repeated_result

    # Larger-L regression with phase-sensitive independent CPU references
    # only for selected columns.  Anchors include both alternating states,
    # a contiguous cluster and a cluster crossing the periodic seam.
    large_basis = core.make_basis(12, 6)
    large_states = _occupations(large_basis)
    anchors = [(0, 2, 4, 6, 8, 10), (1, 3, 5, 7, 9, 11),
               (0, 1, 2, 3, 4, 5), (0, 1, 2, 3, 4, 11)]
    anchor_indices = [large_basis.state_to_index[state] for state in anchors]
    remaining = np.setdiff1d(np.arange(large_basis.D), anchor_indices)
    random_indices = np.random.default_rng(20261019).choice(remaining, size=6, replace=False)
    source_indices = np.array(sorted(anchor_indices + random_indices.tolist()), dtype=np.int64)
    for hardwall in (False, True):
        result = build(large_basis, V=7.0, hardwall=hardwall, return_amplitudes=True)
        reference = sampled_slater_amplitudes(large_states, 12, source_indices,
                                             V=7.0, hardwall=hardwall)
        amplitude_error = float(np.max(np.abs(_numpy(result.amplitudes)[:, source_indices] - reference)))
        probability_error = float(np.max(np.abs(_numpy(result.matrix)[:, source_indices] - np.abs(reference) ** 2)))
        column_error = float(np.max(np.abs(_numpy(result.matrix).sum(axis=0) - 1)))
        unitarity_error = float(result.diagnostics["max_onebody_unitarity_error"])
        forbidden_raw_probability = float(result.diagnostics["raw_forbidden_probability_total"])
        method = result.diagnostics["one_body_method"]
        label = "hardwall" if hardwall else "finiteV7"
        check(f"sampled_CPU_expm_vs_backend_L12N6_{label}",
              max(amplitude_error, probability_error, column_error, unitarity_error) < 1e-10
              and forbidden_raw_probability < 1e-20 and method == expected_propagator_method,
              sampled_source_indices=source_indices.tolist(), sampled_source_count=len(source_indices),
              destination_count=large_basis.D, amplitude_max_error=amplitude_error,
              probability_max_error=probability_error, full_maximum_column_error=column_error,
              maximum_onebody_unitarity_error=unitarity_error,
              raw_forbidden_probability_total=forbidden_raw_probability,
              one_body_method=method, expected_one_body_method=expected_propagator_method,
              reference="Independent SciPy expm of L×L one-body H and selected Slater determinants.")
        del result

    if include_winding:
        # With one excess hole, exactly one particle can hop right by one
        # site per feedback step. The L recurrent configurations form one
        # directed cycle, giving an independent analytic odd-L loop.
        odd_L = 7
        odd_N = (odd_L - 1) // 2
        odd_basis = core.recurrent_basis(odd_L, odd_N)
        odd_transitions = core.recurrent_transitions(odd_basis)
        hop_probability = math.sin(1.0) ** 2
        stay_probability = math.cos(1.0) ** 2
        odd_phi = 0.73
        odd_family = _numpy(odd_transitions.dense(
            phi=odd_phi, backend=backend, device=device))
        analytic_eigenvalues = stay_probability + hop_probability * np.exp(
            1j * (odd_phi + 2 * np.pi * np.arange(odd_L)) / odd_L)
        odd_spectrum_error = _spectral_matching_error(np.linalg.eigvals(odd_family), analytic_eigenvalues)
        check("odd_single_defect_analytic_spectrum_L7N3", odd_spectrum_error < 1e-10,
              eigenvalue_matching_error=odd_spectrum_error, phi=odd_phi,
              recurrent_dimension=odd_basis.D,
              loop_center=stay_probability, loop_radius=hop_probability)

        odd_xi = -0.2
        expected_odd_gap = abs(hop_probability - abs(stay_probability - odd_xi))
        odd_winding_data = []
        odd_determinant_error = 0.0
        for intervals in (32, 64, 128):
            signs = []
            minimum_gap = float("inf")
            for phi in np.linspace(0, 2 * np.pi, intervals + 1):
                family = _numpy(odd_transitions.dense(
                    phi=float(phi), backend=backend, device=device))
                shifted = family - odd_xi * np.eye(odd_L)
                sign, logabs = np.linalg.slogdet(shifted)
                signs.append(sign)
                analytic_determinant = (stay_probability - odd_xi) ** odd_L + hop_probability ** odd_L * np.exp(1j * phi)
                odd_determinant_error = max(odd_determinant_error, float(abs(
                    sign * np.exp(logabs) - analytic_determinant)))
                minimum_gap = min(minimum_gap, float(np.linalg.svd(shifted, compute_uv=False)[-1]))
            signs = np.asarray(signs)
            phase_steps = np.angle(signs[1:] * signs[:-1].conj())
            odd_winding_data.append({
                "intervals": intervals,
                "winding": float(phase_steps.sum() / (2 * np.pi)),
                "minimum_sampled_singular_gap": minimum_gap,
                "maximum_phase_step": float(np.max(np.abs(phase_steps))),
            })
        check("odd_single_defect_analytic_winding_L7N3",
              odd_determinant_error < 1e-10
              and all(abs(data["winding"] - 1) < 1e-9
                      and abs(data["minimum_sampled_singular_gap"] - expected_odd_gap) < 1e-10
                      and data["maximum_phase_step"] < np.pi / 2
                      for data in odd_winding_data),
              xi=odd_xi, expected_winding=1, expected_continuous_singular_gap=expected_odd_gap,
              analytic_determinant_max_error=odd_determinant_error, convergence=odd_winding_data)

        basis = core.recurrent_basis(10, 4)
        states = _occupations(basis)
        transitions = core.recurrent_transitions(basis)
        xi = -0.2
        gauge = np.exp(2j * np.pi * np.array([sum(state) for state in states]) / 10)
        initial = _numpy(transitions.dense(phi=0, backend=backend, device=device))
        endpoint = _numpy(transitions.dense(phi=2 * np.pi, backend=backend, device=device))
        endpoint_error = float(np.max(np.abs(endpoint - gauge[:, None] * initial * gauge[None, :].conj())))
        # A nonzero flux also checks that seam-crossing displacements were lifted.
        reference = direct_short_chain_matrix(states, 10, phi=0.73)
        nonzero = _numpy(transitions.dense(phi=0.73, backend=backend, device=device))
        flux_reference_error = float(np.max(np.abs(nonzero - reference)))
        check("recurrent_uniform_gauge_and_lifted_displacement", max(endpoint_error, flux_reference_error) < 1e-10,
              endpoint_similarity_max_error=endpoint_error, independent_flux_matrix_max_error=flux_reference_error)

        winding_data = []
        for intervals in (64, 128, 256):
            determinant_signs = []
            minimum_gap = float("inf")
            for phi in np.linspace(0, 2 * np.pi, intervals + 1):
                family = _numpy(transitions.dense(phi=float(phi), backend=backend, device=device))
                shifted = family - xi * np.eye(len(states))
                sign, _ = np.linalg.slogdet(shifted)
                determinant_signs.append(sign)
                minimum_gap = min(minimum_gap, float(np.linalg.svd(shifted, compute_uv=False)[-1]))
            signs = np.array(determinant_signs)
            phase_steps = np.angle(signs[1:] * signs[:-1].conj())
            winding = float(phase_steps.sum() / (2 * np.pi))
            winding_data.append({"intervals": intervals, "winding": winding,
                                 "minimum_sampled_singular_gap": minimum_gap,
                                 "maximum_phase_step": float(np.max(np.abs(phase_steps)))})
        winding_correct = all(abs(data["winding"] - 2) < 1e-9 for data in winding_data)
        gaps_correct = all(abs(data["minimum_sampled_singular_gap"] - 0.032994) < 2e-5 for data in winding_data)
        steps_resolved = all(data["maximum_phase_step"] < np.pi / 2 for data in winding_data)
        check("reference_point_gap_winding_L10N4", winding_correct and gaps_correct and steps_resolved,
              xi=xi, expected_winding=2, convergence=winding_data,
              interpretation="Hard-wall recurrent block; sampled gaps are not a proof of a continuous gap.")

    report = {
        "passed": all(item["passed"] for item in checks.values()),
        "backend_under_test": backend,
        "device_under_test": device if backend != "numpy" else "cpu",
        "independent_reference_backend": "numpy/scipy CPU; explicit signed Fock operators",
        "elapsed_seconds": time.perf_counter() - started,
        "check_count": len(checks),
        "checks": checks,
    }
    if assert_checks:
        failures = [name for name, item in checks.items() if not item["passed"]]
        assert not failures, "Validation failed: " + ", ".join(failures)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("numpy", "torch"), default="numpy")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip-winding", action="store_true")
    args = parser.parse_args()
    result = validation_report(args.backend, args.device, include_winding=not args.skip_winding, assert_checks=False)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)
