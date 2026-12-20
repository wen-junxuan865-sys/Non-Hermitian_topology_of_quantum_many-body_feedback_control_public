"""Flux dependence of the full hard-wall spectrum.

The one-sided family is F(phi)[a,m] = A_phi[a,m] conj(A_0[a,m]). It agrees
with the reduced CPTP channel only at phi=0. Eigenvalue arrays are unordered
samples; no branch assignment or winding inference is made here.
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np


def _json(path: Path, data: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def _nearest_summary(left: np.ndarray, right: np.ndarray) -> dict:
    distance = np.abs(left[:, None] - right[None, :]).min(axis=1)
    return {"median": float(np.median(distance)), "maximum": float(distance.max())}


def scan_flux_spectrum(L, N, zero_flux_archive, destination, *, J=1., tau=1.,
                       nphi=32, device="cuda", split_wall_blocks=False) -> dict:
    """Compute all hard-wall eigenvalues at nphi+1 flux samples with torch.

    ``zero_flux_archive`` supplies the full zero-flux matrix P, its
    eigenvalues and the basis ordering. Translation sectors give an exact
    reduction of each full matrix. Hard-wall amplitudes acquire an integer
    lifted displacement phase on each source's open segments; this
    acceleration is checked against a direct construction at an independent
    nonzero flux. ``split_wall_blocks`` also resolves the diagonal blocks of
    the wall-count triangular form before taking eigenvalues. The spectra are
    written to ``destination`` (.npz) with a .json file of diagnostics.
    """
    if isinstance(L, (bool, np.bool_)) or not isinstance(L, (int, np.integer)) or L < 4:
        raise ValueError("L must be an integer >=4.")
    if isinstance(N, (bool, np.bool_)) or not isinstance(N, (int, np.integer)) or not 1 <= N < L:
        raise ValueError("N must be an integer satisfying 1<=N<L.")
    if isinstance(nphi, (bool, np.bool_)) or not isinstance(nphi, (int, np.integer)) or nphi < 4:
        raise ValueError("nphi must be an integer >=4.")
    if not np.isfinite([J, tau]).all():
        raise ValueError("J and tau must be finite.")
    L, N, nphi = int(L), int(N), int(nphi)
    source = Path(zero_flux_archive)
    destination = Path(destination)
    tag = f"L{L}_N{N}_hardwall"

    def progress(stage, **extra):
        print(f"Flux {tag}: {stage}" + (f" {extra}" if extra else ""), flush=True)

    import torch
    from half_filling_core import build_matrix, make_basis, translation_sectors

    target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; choose the device explicitly.")
    if target.type == "cuda":
        torch.cuda.synchronize(target)
    started = time.perf_counter()
    basis = make_basis(L, N)
    with np.load(source, allow_pickle=False) as archive:
        P = archive["P"]
        original_eigenvalues = archive["evals"]
        saved_occupations = archive["occupations"]
        saved_parameters = {key: archive[key].item() for key in ("J", "tau", "hardwall", "phi")}
    if saved_parameters != dict(J=J, tau=tau, hardwall=True, phi=0.):
        raise ValueError("Requested J/tau differ from the saved zero-flux matrix.")
    if P.shape != (basis.D, basis.D) or P.dtype != np.float64 or not np.isfinite(P).all():
        raise ValueError("Saved P must be a finite float64 matrix in the full fixed-N basis.")
    if not np.array_equal(saved_occupations, basis.occupations):
        raise ValueError("Saved source occupations differ from the current basis ordering.")
    zero = torch.as_tensor(P, dtype=torch.complex128, device=target)
    sectors = translation_sectors(basis)
    q_gpu = [torch.as_tensor(q, dtype=torch.complex128, device=target) for q in sectors.values()]
    dimensions = [q.shape[1] for q in q_gpu]
    if sum(dimensions) != basis.D:
        raise ArithmeticError("Translation-block dimensions do not sum to the full dimension.")
    combined = torch.cat(q_gpu, dim=1)
    orthogonality_error = float((combined.mH @ combined - torch.eye(basis.D,
        dtype=torch.complex128, device=target)).abs().max().item())
    del combined
    if orthogonality_error > 1e-11:
        raise ArithmeticError("Translation bases are not complete and orthonormal.")
    spectral_bases = q_gpu
    if split_wall_blocks:
        # F(phi) has the same zeros as P. A Fourier column translates one
        # configuration and therefore has a unique wall count on its support.
        if np.any(P[basis.walls[:, None] < basis.walls[None, :]] != 0.):
            raise ArithmeticError("A transition decreases the wall count.")
        spectral_bases = []
        for host_q, q in zip(sectors.values(), q_gpu):
            support = host_q != 0.
            labels = basis.walls[np.argmax(support, axis=0)]
            if np.any(support & (basis.walls[:, None] != labels[None, :])):
                raise ArithmeticError("Translation mixes wall counts.")
            for wall in np.unique(labels):
                columns = torch.as_tensor(np.flatnonzero(labels == wall), device=target)
                spectral_bases.append(q.index_select(1, columns))
    if np.any(~basis.barriers.any(axis=1)):
        raise ValueError("The hard-wall lift requires a barrier in every source configuration.")
    cuts = np.argmax(basis.barriers, axis=1) + 1
    unwrapped = (np.arange(L)[None, :] - cuts[:, None]) % L
    source_sums = np.take_along_axis(unwrapped, basis.occupations, axis=1).sum(axis=1)
    displacements = unwrapped[:, basis.occupations].sum(axis=2).T - source_sums[None, :]
    lift = torch.as_tensor(displacements, dtype=torch.float64, device=target)
    del displacements

    def direct(phi):
        return build_matrix(basis, J=J, tau=tau, hardwall=True, phi=float(phi),
            backend="torch", device=str(target), input_batch=32, output_batch=512,
            memory_budget_mb=1024).matrix.to(torch.complex128)

    def matrix(phi):
        return zero * torch.exp(1j * float(phi) * lift / L)

    progress("validating", dimension=basis.D, momentum_dimensions=dimensions)
    test_phi = .73
    reference = direct(test_phi)
    probe = matrix(test_phi)
    direct_lift_error = float((probe - reference).abs().max().item())
    direct_zero_error = float((direct(0.) - zero).abs().max().item())
    reconstruction = torch.zeros_like(probe)
    for q in q_gpu:
        block = q.mH @ probe @ q
        reconstruction += q @ block @ q.mH
    reconstruction_error = float((torch.linalg.norm(probe - reconstruction) /
                                  torch.linalg.norm(probe)).item())
    del reconstruction
    if max(orthogonality_error, direct_lift_error, direct_zero_error, reconstruction_error) > 1e-10:
        raise ArithmeticError("Flux construction or translation reduction failed independent validation.")
    del probe, reference

    phi = np.linspace(0., 2 * np.pi, nphi + 1)
    eigenvalues = np.empty((nphi + 1, basis.D), dtype=np.complex128)
    first = last = None
    for index, flux in enumerate(phi):
        current = matrix(float(flux))
        pieces = [torch.linalg.eigvals(q.mH @ current @ q) for q in spectral_bases]
        values = torch.cat(pieces).detach().cpu().numpy()
        if values.shape != (basis.D,) or not np.isfinite(values).all():
            raise ArithmeticError("Flux eigenvalue output is incomplete or nonfinite.")
        eigenvalues[index] = values
        if index == 0:
            first = current.clone()
        if index == nphi:
            last = current.clone()
        del pieces, current
        progress("scanning", flux_index=index, flux_intervals=nphi, phi=float(flux))
    gauge = torch.exp(2j * np.pi * torch.as_tensor(basis.site_sums,
        dtype=torch.float64, device=target) / L)
    expected_last = gauge[:, None] * first * gauge.conj()[None, :]
    endpoint_error = float((torch.linalg.norm(last - expected_last) /
                            torch.linalg.norm(first)).item())
    if endpoint_error > 1e-10:
        raise ArithmeticError("Uniform-gauge endpoint similarity failed.")
    if target.type == "cuda":
        torch.cuda.synchronize(target)
    diagnostics = dict(dimension=basis.D, flux_samples=nphi + 1, momentum_dimensions=dimensions,
        translation_orthogonality_max_error=orthogonality_error,
        translation_reconstruction_relative_error_at_test_flux=reconstruction_error,
        validation_phi=test_phi, direct_hardwall_lift_max_error=direct_lift_error,
        saved_zero_flux_matrix_max_error=direct_zero_error,
        endpoint_similarity_relative_error=endpoint_error,
        zero_flux_block_to_full_nearest=_nearest_summary(eigenvalues[0], original_eigenvalues),
        zero_flux_full_to_block_nearest=_nearest_summary(original_eigenvalues, eigenvalues[0]),
        eigenvalue_comparison_note="Nearest distances diagnose nonnormal sensitivity; they are not multiplicity matching or forward-error bounds.",
        all_checks_passed=True, seconds=time.perf_counter() - started,
        backend="torch", dtype="complex128", device=str(target),
        gpu=torch.cuda.get_device_name(target) if target.type == "cuda" else None)
    if split_wall_blocks:
        diagnostics["momentum_wall_block_dimensions"] = [q.shape[1] for q in spectral_bases]
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, phi=phi, evals=eigenvalues)
    temporary.replace(destination)
    method = "complex128 torch eigvals; exact translation sectors; hardwall lifted displacement"
    if split_wall_blocks:
        method += "; diagonal blocks of the wall-count triangular form"
    metadata = dict(L=L, N=N, hardwall=True, J=float(J), tau=float(tau), nphi=nphi,
        convention="F_phi=A_phi*conj(A_0); right hop exp(+i phi/L)", method=method,
        spectral_family="F_phi=A_phi*conj(A_0); auxiliary, generally not CPTP for phi!=0",
        diagnostics=diagnostics)
    _json(destination.with_suffix(".json"), metadata)
    progress("completed", seconds=diagnostics["seconds"])
    del zero, q_gpu, spectral_bases, first, last, expected_last, lift
    if target.type == "cuda":
        torch.cuda.empty_cache()
    return dict(metadata, phi=phi, evals=eigenvalues)
