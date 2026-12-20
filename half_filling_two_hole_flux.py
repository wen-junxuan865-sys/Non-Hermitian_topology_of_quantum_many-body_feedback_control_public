#!/usr/bin/env python3
"""Flux scans of the two-excess-hole sector at the reference point xi = 0.

For (L, N) = (10, 4), (20, 9) and (40, 19) with hard walls and J tau = 1,
the spectrum, the determinant phase and the smallest singular value of the
invariant block T_R(phi) are computed on meshes of 64 and 128 flux
intervals from the exact relative-coordinate blocks. The winding is
compared with the number of roots inside the unit circle, and five flux
samples per size are checked against the independent cyclic-gap transition
builder. The full Liouville matrix has permanent measurement-induced zero
modes, so the winding about the origin belongs only to the reduced
configuration sector.

Outputs:
    data/two_hole_flux_spectra.npz, data/two_hole_flux_validation.json
    figures/two_hole_flux.pdf/.png

``--plot-only`` redraws the figure from two_hole_flux_spectra.npz.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
from scipy.linalg import eigvals, svdvals
from scipy.optimize import linear_sum_assignment

from figure_style import FONT_RC, configure_plot_style, set_tick_label_font
from half_filling_core import recurrent_basis, recurrent_transitions
from half_filling_two_hole import two_hole_blocks, winding_roots


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FIGURES = ROOT / "figures"
XI = 0.0
CASES = [(10, 4), (20, 9), (40, 19)]


def compute_scan(L, nphi):
    """Compute the spectrum, determinant, and singular gap at every flux.

    The backward blocks are obtained by a unitary configuration Fourier
    transform and phase gauge; transpose preserves singular values. Their
    union therefore gives both the spectrum and singular values of T_R.
    """
    phi = np.linspace(0., 2*np.pi, nphi+1)
    values, signs, logarithms, gaps = [], [], [], []
    for flux in phi:
        blocks = two_hole_blocks(L, tau=1., J=1., phi=float(flux))
        shifted = [block-XI*np.eye(len(block)) for block in blocks]
        determinants = [np.linalg.slogdet(block) for block in shifted]
        values.append(np.concatenate([eigvals(block) for block in blocks]))
        signs.append(np.prod([item[0] for item in determinants]))
        logarithms.append(sum(item[1] for item in determinants))
        gaps.append(min(svdvals(block)[-1] for block in shifted))
    signs = np.asarray(signs)
    increments = np.angle(signs[1:]*signs[:-1].conj())
    relative_phase = np.r_[0., np.cumsum(increments)]/(2*np.pi)
    return dict(phi=phi, evals=np.asarray(values), det_phase=np.angle(signs),
                logabsdet=np.asarray(logarithms), sigma_min=np.asarray(gaps),
                relative_phase=relative_phase, winding=float(relative_phase[-1]),
                max_phase_step=float(max(abs(increments))))


def compute_and_validate():
    """Check root counts, two flux meshes, and independent physical matrices."""
    cases, checks = [], []
    for L, N in CASES:
        basis = recurrent_basis(L, N)
        graph = recurrent_transitions(basis, J=1., tau=1.)
        roots = winding_roots(L, XI, tau=1., J=1.)
        expected_winding = int(np.count_nonzero(abs(roots) < 1))
        root_gap = float(np.min(abs(abs(roots)-1)))
        assert root_gap > 1e-5
        meshes, mesh_checks = {}, []
        for nphi in [64, 128]:
            scan = compute_scan(L, nphi)
            assert scan["evals"].shape == (nphi + 1, L * L // 4)
            assert np.allclose(scan["phi"], np.linspace(0., 2*np.pi, nphi+1))
            winding = scan["winding"]
            gap = float(scan["sigma_min"].min())
            assert abs(winding - expected_winding) < 1e-10
            assert gap > 0.
            assert scan["max_phase_step"] < np.pi
            meshes[nphi] = scan
            mesh_checks.append(dict(nphi=nphi, winding=winding, sampled_gap=gap,
                                    max_phase_step=scan["max_phase_step"]))
        assert np.allclose(meshes[64]["relative_phase"], meshes[128]["relative_phase"][::2], atol=1e-10)
        assert np.allclose(meshes[64]["sigma_min"], meshes[128]["sigma_min"][::2], atol=1e-12)
        scan = meshes[128]
        eigen_sign = np.prod((scan["evals"]-XI)/abs(scan["evals"]-XI), axis=1)
        spectral_phase_error = float(np.max(abs(np.angle(eigen_sign*np.exp(-1j*scan["det_phase"])))))
        spectral_logabs_error = float(np.max(abs(np.log(abs(scan["evals"]-XI)).sum(axis=1)-scan["logabsdet"])))
        assert max(spectral_phase_error, spectral_logabs_error) < 1e-9
        errors = dict(eigenvalues=0., determinant_phase=0., logabsdet=0., sigma_min=0.)
        for index in [0, 32, 64, 96, 128]:
            matrix = graph.dense(float(scan["phi"][index]))
            shifted = matrix - XI*np.eye(basis.D)
            values = eigvals(matrix)
            distances = abs(values[:, None] - scan["evals"][index][None, :])
            rows, cols = linear_sum_assignment(distances)
            sign, logabs = np.linalg.slogdet(shifted)
            probes = dict(
                eigenvalues=float(distances[rows, cols].max()),
                determinant_phase=float(abs(np.angle(sign*np.exp(-1j*scan["det_phase"][index])))),
                logabsdet=float(abs(logabs - scan["logabsdet"][index])),
                sigma_min=float(abs(svdvals(shifted)[-1] - scan["sigma_min"][index])),
            )
            errors = {key: max(errors[key], probes[key]) for key in errors}
        assert max(errors.values()) < 1e-9, errors
        G = np.exp(2j*np.pi*basis.site_sums/L)
        endpoint_error = float(np.max(abs(graph.dense(2*np.pi) - G[:, None]*graph.dense()*G.conj()[None, :])))
        assert endpoint_error < 1e-12
        checks.append(dict(L=L, N=N, dimension=basis.D, xi=XI, J=1., tau=1.,
                           meshes=mesh_checks,
                           calculation_origin="exact relative-coordinate blocks at xi=0",
                           analytic_root_count=expected_winding,
                           minimum_root_distance_to_unit_circle=root_gap,
                           winding_roots=[[float(z.real), float(z.imag)] for z in roots],
                           all_flux_spectral_determinant_phase_error=spectral_phase_error,
                           all_flux_spectral_logabsdet_error=spectral_logabs_error,
                           flux_probe_indices=[0, 32, 64, 96, 128],
                           probe_max_errors=errors, endpoint_similarity_error=endpoint_error))
        cases.append((L, N, meshes))
    metadata = dict(
        reference_point=XI,
        scope="Exact hard-wall configuration sector M=N; full Liouville origin winding undefined",
        gap_scope="Minimum over flux samples; root distance independently excludes continuous point-gap closure",
        checks=checks,
        numpy=np.__version__, matplotlib=matplotlib.__version__,
    )
    return cases, metadata


def plot(cases):
    configure_plot_style()
    plt.rcParams.update({**FONT_RC, "font.size": 8, "axes.titlesize": 9,
                         "axes.labelsize": 9,
                         "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "legend.fontsize": 7})
    fig = plt.figure(figsize=(7.15, 2.5), constrained_layout=True)
    grid = fig.add_gridspec(2, 4, height_ratios=[1., .055])
    spectral_axes = [fig.add_subplot(grid[0, j]) for j in range(3)]
    phase_ax = fig.add_subplot(grid[0, 3])
    colorbar_ax = fig.add_subplot(grid[1, :3])
    norm = Normalize(0., 1.)
    cmap = "twilight"
    colors = ["#355f8d", "#239788", "#c47b11"]
    theta = np.linspace(0., 2*np.pi, 500)
    for j, (L, N, meshes) in enumerate(cases):
        scan = meshes[128]
        ax = spectral_axes[j]
        values = scan["evals"][:-1].reshape(-1)
        flux = np.repeat(scan["phi"][:-1]/(2*np.pi), scan["evals"].shape[1])
        ax.plot(np.cos(theta), np.sin(theta), color=".78", lw=.55, zorder=0)
        ax.axhline(0., color=".9", lw=.45, zorder=0)
        ax.axvline(0., color=".9", lw=.45, zorder=0)
        ax.scatter(values.real, values.imag, c=flux, norm=norm, cmap=cmap,
                   s=2.5 if L == 10 else 1.2, lw=0, rasterized=True)
        ax.plot(XI, 0., marker="x", color="black", ms=5, mew=1.2, zorder=5)
        ax.set(xlim=(-.6, 1.08), ylim=(-.82, .82), aspect="equal",
               xlabel=r"$\operatorname{Re}\lambda$", xticks=[-.5, 0., .5, 1.],
               yticks=[-.5, 0., .5], title=rf"({'abc'[j]}) $L={L},\ N={N}$")
        if j == 0:
            ax.set_ylabel(r"$\operatorname{Im}\lambda$")
        color = colors[j]
        phase_ax.plot(scan["phi"]/(2*np.pi), scan["relative_phase"], color=color,
                      lw=1.15, label=rf"$L={L}$")
        coarse = meshes[64]
        phase_ax.plot(coarse["phi"][::4]/(2*np.pi), coarse["relative_phase"][::4],
                      color=color, marker="o", ms=3, mfc="white", mew=.65, lw=0)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=colorbar_ax,
                      orientation="horizontal", ticks=[0., .5, 1.])
    cb.set_label(r"One-sided flux $\phi/(2\pi)$", fontsize=8, labelpad=1)
    windings = [round(meshes[128]["winding"]) for _, _, meshes in cases]
    phase_ax.set(title=r"(d) $\xi=0$", xlabel=r"$\phi/(2\pi)$",
                 ylabel=r"$\Delta\arg\det T_{\mathcal{R}}(\phi)/(2\pi)$",
                 xlim=(0., 1.), ylim=(-.3, max(windings)+.8), xticks=[0., .5, 1.],
                 yticks=[0, *windings])
    # Match the spectral panels' physical height while keeping the phase scale.
    phase_ax.set_box_aspect(1.64/1.68)
    phase_ax.legend(loc="upper left", frameon=False, handlelength=1.3,
                    handletextpad=.4, labelspacing=.2, borderaxespad=.3)
    phase_ax.grid(axis="y", color=".9", lw=.45)
    set_tick_label_font(fig)
    FIGURES.mkdir(exist_ok=True)
    for extension in ["pdf", "png"]:
        fig.savefig(FIGURES / f"two_hole_flux.{extension}", dpi=320, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIGURES / 'two_hole_flux'}.pdf and .png", flush=True)


def load_cases():
    """Load the plotted scans from the data written by main()."""
    cases = []
    with np.load(DATA / "two_hole_flux_spectra.npz") as data:
        assert float(data["xi"]) == XI and float(data["J"]) == float(data["tau"]) == 1.
        for L, N in CASES:
            meshes = {nphi: {key: data[f"L{L}_N{N}_nphi{nphi}_{key}"]
                             for key in ["phi", "relative_phase", "winding"]}
                      for nphi in [64, 128]}
            for scan in meshes.values():
                scan["winding"] = float(scan["winding"])
            meshes[128]["evals"] = data[f"L{L}_N{N}_evals"]
            cases.append((L, N, meshes))
    return cases


def main(plot_only=False):
    if plot_only:
        plot(load_cases())
        return
    cases, metadata = compute_and_validate()
    plot(cases)
    spectra = {f"L{L}_N{N}_evals": meshes[128]["evals"] for L, N, meshes in cases}
    scans = {f"L{L}_N{N}_nphi{nphi}_{key}": value
             for L, N, meshes in cases for nphi, scan in meshes.items()
             for key, value in scan.items() if key != "evals"}
    DATA.mkdir(exist_ok=True)
    np.savez_compressed(DATA / "two_hole_flux_spectra.npz", phi=cases[0][2][128]["phi"],
                        J=1., tau=1., xi=XI, **spectra, **scans)
    (DATA / "two_hole_flux_validation.json").write_text(json.dumps(metadata, indent=2) + "\n")
    for check in metadata["checks"]:
        print(json.dumps(check), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plot-only", action="store_true")
    main(plot_only=parser.parse_args().plot_only)
