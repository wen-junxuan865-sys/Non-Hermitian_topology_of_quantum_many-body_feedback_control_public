#!/usr/bin/env python3
"""Skin effect of the two-particle feedback channel (s = 1).

The flux-inserted periodic spectrum of T_2(phi) is compared with the
open-boundary spectrum, and every right eigenvector is characterized by
its site-resolved profile.  For a right eigenvector v_alpha in the pair
basis |i,j>,

    n_alpha(x) = sum_{i<j} |v_alpha(i,j)|^2 (delta_{x,i} + delta_{x,j})
                 / sum_{i<j} |v_alpha(i,j)|^2,

so that sum_x n_alpha(x) = 2.  The matrix elements are evaluated in double
precision.  The open-boundary matrix is strongly nonnormal and its
eigensystem is computed with ``--mp-dps`` decimal digits.

Outputs:
    data/n2_skin_effect_data.npz, data/n2_skin_effect_diagnostics.json
    figures/n2_skin_effect_manuscript.pdf/.png

``--plot-only`` redraws the figure from the saved data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from figure_style import FONT_RC, set_tick_label_font
from n2_channel import (
    compare_spectra,
    configuration_matrix,
    pbc_spectra,
    two_particle_basis,
)


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/n2_skin_effect_data.npz"
DIAGNOSTICS = DATA.with_name("n2_skin_effect_diagnostics.json")
OUTPUT = ROOT / "figures/n2_skin_effect_manuscript"
S = 1


def diagonalize_right(matrix: np.ndarray, mp_dps: int) -> tuple[np.ndarray, np.ndarray]:
    """Return right eigenpairs, optionally using mpmath high precision."""
    if mp_dps == 0:
        return np.linalg.eig(matrix)
    if mp_dps < 15:
        raise ValueError("--mp-dps must be 0 or at least 15.")

    import mpmath as mp

    rows, columns = matrix.shape
    with mp.workdps(mp_dps):
        mp_matrix = mp.matrix(rows, columns)
        for row in range(rows):
            for column in range(columns):
                value = matrix[row, column]
                mp_matrix[row, column] = mp.mpc(float(value.real), float(value.imag))
        mp_values, mp_vectors = mp.eig(mp_matrix)

    values = np.array([complex(value) for value in mp_values], dtype=complex)
    vectors = np.empty((rows, columns), dtype=complex)
    for row in range(rows):
        for column in range(columns):
            vectors[row, column] = complex(mp_vectors[row, column])
    return values, vectors


def occupation_matrix(L: int) -> np.ndarray:
    """Matrix that maps probabilities in the pair basis to site densities."""
    basis = two_particle_basis(L)
    occupations = np.zeros((L, len(basis)), dtype=float)
    for pair_index, (i, j) in enumerate(basis):
        occupations[i - 1, pair_index] = 1.0
        occupations[j - 1, pair_index] = 1.0
    return occupations


def particle_densities(right_vectors: np.ndarray, L: int) -> np.ndarray:
    """Return n_alpha(x), arranged as ``density[x, alpha]``."""
    probabilities = np.abs(right_vectors) ** 2
    norms = probabilities.sum(axis=0)
    if np.any(norms == 0.0):
        raise ValueError("A zero right eigenvector was returned.")
    probabilities /= norms[np.newaxis, :]
    return occupation_matrix(L) @ probabilities


def eigenpair_residuals(
    matrix: np.ndarray,
    values: np.ndarray,
    vectors: np.ndarray,
) -> np.ndarray:
    """Relative residual of every computed right eigenpair."""
    residual = matrix @ vectors - vectors * values[np.newaxis, :]
    numerator = np.linalg.norm(residual, axis=0)
    vector_norm = np.linalg.norm(vectors, axis=0)
    denominator = (
        np.linalg.norm(matrix, ord=2) * vector_norm
        + np.abs(values) * vector_norm
    )
    return numerator / denominator


def compute(args: argparse.Namespace) -> None:
    if not 1 <= args.edge_sites <= args.L:
        raise ValueError("--edge-sites must lie between 1 and L.")

    pbc_phi, pbc_values = pbc_spectra(
        S,
        args.L,
        args.J,
        args.V,
        args.tau,
        num_phi=args.num_phi,
    )
    obc_matrix = configuration_matrix(
        S,
        args.L,
        args.J,
        args.V,
        args.tau,
        phi=0.0,
        boundary="obc",
    )
    obc_values, obc_vectors = diagonalize_right(obc_matrix, args.mp_dps)
    order = np.argsort(np.abs(obc_values))[::-1]
    obc_values = obc_values[order]
    obc_vectors = obc_vectors[:, order]

    densities = particle_densities(obc_vectors, args.L)
    residuals = eigenpair_residuals(obc_matrix, obc_values, obc_vectors)
    sites = np.arange(1, args.L + 1, dtype=float)
    centers = (sites[:, np.newaxis] * densities).sum(axis=0) / 2.0
    right_edge_weights = densities[-args.edge_sites :, :].sum(axis=0) / 2.0
    center_threshold = 0.75 * args.L
    center_count = int(np.count_nonzero(centers > center_threshold))
    edge_count = int(np.count_nonzero(right_edge_weights > 0.5))

    DATA.parent.mkdir(exist_ok=True)
    np.savez(
        DATA,
        s=S,
        L=args.L,
        J=args.J,
        V=args.V,
        tau=args.tau,
        pbc_phi=pbc_phi,
        pbc_eigenvalues=pbc_values,
        obc_matrix=obc_matrix,
        obc_eigenvalues=obc_values,
        obc_right_densities=densities,
        obc_centers=centers,
        obc_right_edge_weights=right_edge_weights,
        eigenpair_residuals=residuals,
        center_threshold=center_threshold,
        center_count=center_count,
        edge_sites=args.edge_sites,
        edge_count=edge_count,
        mp_dps=args.mp_dps,
    )

    print(f"OBC modes: {obc_values.size}")
    print(
        f"center of mass > 3L/4: {center_count}/{obc_values.size} "
        f"(minimum = {centers.min():.6f})"
    )
    print(
        f"weight in rightmost {args.edge_sites} sites > 1/2: "
        f"{edge_count}/{obc_values.size}"
    )
    print(f"median center of mass: {np.median(centers):.6f}")
    print(f"maximum relative eigenpair residual: {residuals.max():.3e}")
    print(f"saved data: {DATA}")


def plot() -> None:
    with np.load(DATA) as data:
        saved = {key: data[key].copy() for key in data.files}
    L = int(saved["L"])
    J, V, tau = float(saved["J"]), float(saved["V"]), float(saved["tau"])
    dimension = L * (L - 1) // 2
    obc_density = saved["obc_right_densities"]
    assert obc_density.shape == (L, dimension)
    assert np.allclose(obc_density.sum(axis=0), 2.0, rtol=0, atol=1e-13)

    pbc_matrix = configuration_matrix(S, L, J, V, tau, phi=0.0, boundary="pbc")
    pbc_values, pbc_vectors = np.linalg.eig(pbc_matrix)
    pbc_density = particle_densities(pbc_vectors, L)
    pbc_residual = eigenpair_residuals(pbc_matrix, pbc_values, pbc_vectors)
    assert np.allclose(pbc_density.sum(axis=0), 2.0, rtol=0, atol=1e-13)
    assert pbc_residual.max() < 1e-12
    assert compare_spectra(pbc_values, saved["pbc_eigenvalues"][0]) < 1e-10

    # Double-precision diagonalization of the open-boundary matrix, for
    # comparison with the multiprecision eigenvalues that are plotted.
    obc_matrix = saved["obc_matrix"]
    double_values, double_vectors = np.linalg.eig(obc_matrix)
    obc_condition = float(np.linalg.cond(double_vectors))
    double_difference = compare_spectra(double_values, saved["obc_eigenvalues"])
    matrix_norm = np.linalg.norm(obc_matrix, 2)
    nonnormality = float(np.linalg.norm(
        obc_matrix.conj().T @ obc_matrix - obc_matrix @ obc_matrix.conj().T, 2
    ) / matrix_norm**2)

    plt.rcParams.update({
        **FONT_RC, "font.size": 9,
        "axes.labelsize": 9, "axes.titlesize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 7.3, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.linewidth": 0.7, "savefig.dpi": 240,
    })
    fig, axes = plt.subplots(
        1, 3, figsize=(7.12, 2.65), constrained_layout=True,
        gridspec_kw={"width_ratios": (1.08, 1, 1)},
    )
    blue, orange, gray = "#2878b5", "#d55e00", "#8394a4"
    ax = axes[0]
    points = saved["pbc_eigenvalues"].ravel()
    ax.scatter(points.real, points.imag, s=6, color=blue, alpha=0.55,
               linewidths=0, rasterized=True,
               label=f"PBC ({len(saved['pbc_phi'])} fluxes)")
    values = saved["obc_eigenvalues"]
    ax.scatter(values.real, values.imag, s=15, marker="x", color=orange,
               linewidths=0.8, label="OBC", zorder=3)
    ax.axhline(0, color="0.8", linewidth=0.5, zorder=0)
    ax.axvline(0, color="0.8", linewidth=0.5, zorder=0)
    all_values = np.concatenate((points, values))
    real_midpoint = (all_values.real.max() + all_values.real.min()) / 2
    imag_midpoint = (all_values.imag.max() + all_values.imag.min()) / 2
    half_span = 0.56 * max(np.ptp(all_values.real), np.ptp(all_values.imag))
    ax.set(xlabel=r"$\mathrm{Re}\,\lambda$", ylabel=r"$\mathrm{Im}\,\lambda$",
           xlim=(real_midpoint - half_span, real_midpoint + half_span),
           ylim=(imag_midpoint - half_span, imag_midpoint + half_span))
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([-0.5, 0, 0.5])
    ax.set_title("(a) Spectra", loc="left", pad=7)
    ax.legend(loc="upper right", frameon=True, facecolor="white",
              framealpha=0.92, edgecolor="none", handlelength=1.2,
              borderpad=0.25, labelspacing=0.35)

    # Sites are numbered j = 0, ..., L-1.
    sites = np.arange(L)
    for ax, density, title, color in zip(
        axes[1:], (pbc_density, obc_density),
        ("(b) PBC profiles", "(c) OBC profiles"), (blue, orange),
    ):
        for mode in density.T:
            ax.plot(sites, mode, color=gray, alpha=0.14, linewidth=0.6,
                    zorder=1)
        ax.plot(sites, density.mean(axis=1), color=color, linewidth=1.65,
                marker="o", markersize=2.5, label="Mean", zorder=3)
        # Draw the uniform reference last, so the exactly uniform PBC
        # profiles and their average remain distinguishable beneath it.
        ax.axhline(2 / L, color="0.2", linestyle=(0, (3, 2)),
                   linewidth=0.95, label=r"$2/L$", zorder=4)
        ax.set(xlabel=r"Site $j$", xlim=(-0.35, L - 0.65), ylim=(-0.025, 1.06))
        ax.set_xticks(np.arange(0, L, 2))
        ax.set_yticks([0, 0.5, 1])
        ax.set_ylabel(r"$n_\alpha^R(j)$")
        ax.set_title(title, loc="left", pad=7)
        handles = [
            Line2D([0], [0], color=gray, linewidth=1, label=f"All {dimension} modes"),
            Line2D([0], [0], color=color, linewidth=1.65, marker="o",
                   markersize=2.5, label="Mean"),
            Line2D([0], [0], color="0.2", linestyle=(0, (3, 2)),
                   linewidth=0.95, label=r"Uniform $2/L$"),
        ]
        ax.legend(handles=handles, loc="upper left", frameon=False,
                  handlelength=1.4, borderpad=0.15, labelspacing=0.35)
    for ax in axes:
        ax.tick_params(direction="out", length=3, width=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    set_tick_label_font(fig)
    OUTPUT.parent.mkdir(exist_ok=True)
    for suffix in (".pdf", ".png"):
        fig.savefig(OUTPUT.with_suffix(suffix))
    plt.close(fig)
    print(f"Saved {OUTPUT}.pdf and .png", flush=True)

    diagnostics = {
        "parameters": {"s": S, "L": L, "V/J": V / J, "Jtau": J * tau},
        "profile_definition": "sum of normalized squared right-vector components over configurations containing site j",
        "profile_modes_per_boundary": dimension,
        "profile_flux": 0.0,
        "pbc_spectrum_fluxes": saved["pbc_phi"].tolist(),
        "obc_eigensolver_decimal_digits": int(saved["mp_dps"]),
        "obc_matrix_precision": "complex128",
        "obc_maximum_relative_eigenpair_residual": float(saved["eigenpair_residuals"].max()),
        "obc_double_eigenvector_condition_number": obc_condition,
        "obc_double_vs_multiprecision_matched_spectrum_difference": double_difference,
        "obc_normalized_commutator_norm": nonnormality,
        "obc_maximum_profile_normalization_error": float(abs(obc_density.sum(axis=0) - 2).max()),
        "obc_minimum_mode_center": float(saved["obc_centers"].min()),
        "obc_minimum_weight_in_last_sites": float(saved["obc_right_edge_weights"].min()),
        "pbc_maximum_eigenpair_residual": float(pbc_residual.max()),
        "pbc_eigenvector_condition_number": float(np.linalg.cond(pbc_vectors)),
        "pbc_maximum_profile_nonuniformity": float(abs(pbc_density - 2 / L).max()),
        "pbc_maximum_profile_normalization_error": float(abs(pbc_density.sum(axis=0) - 2).max()),
    }
    DIAGNOSTICS.write_text(json.dumps(diagnostics, indent=2) + "\n")
    print(json.dumps(diagnostics, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--L", type=int, default=15)
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--V", type=float, default=1000.0)
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--num-phi", type=int, default=21)
    parser.add_argument("--edge-sites", type=int, default=3)
    parser.add_argument(
        "--mp-dps",
        type=int,
        default=50,
        help="Decimal digits of the OBC eigensolver; use 0 for double precision.",
    )
    args = parser.parse_args()
    if not args.plot_only:
        compute(args)
    plot()


if __name__ == "__main__":
    main()
