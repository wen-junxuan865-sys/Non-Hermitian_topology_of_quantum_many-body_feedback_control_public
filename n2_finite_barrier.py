#!/usr/bin/env python3
r"""Finite-barrier spectra of the two-particle feedback channel.

For s = 0, 1, 2 the configuration matrix T_2(phi) of a ring of L sites is
diagonalized on a uniform flux grid, and the matrix with open boundaries
is diagonalized at phi = 0.  Every periodic eigenvalue is assigned the
close-pair weight of its right and of its left eigenvector,

    T_2(phi) r_alpha = lambda_alpha r_alpha,
    l_alpha^dag T_2(phi) = lambda_alpha l_alpha^dag,

    chi_alpha = sum_{m: q(m) <= max(1,s)} |v_alpha(m)|^2 / sum_m |v_alpha(m)|^2,

with v = r or l.  The matrix elements are evaluated in double precision.
The open-boundary matrix is strongly nonnormal and is diagonalized with
``--obc-mp-dps`` decimal digits.

Outputs:
    data/n2_finite_s{s}_data.npz, data/n2_finite_diagnostics.json
    figures/n2_finite_spectra_flux.pdf/.png     spectra colored by the flux
    figures/n2_finite_chi_right_left.pdf/.png   spectra colored by the weights

``--plot-only`` redraws the figures from the saved data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
from matplotlib.lines import Line2D
import numpy as np
import scipy
import scipy.linalg

import n2_channel as channel
from figure_style import FONT_RC, set_tick_label_font
from n2_channel import compare_spectra, translation_bases
from n2_hardwall import analytic_excitation_spectrum
from n2_hardwall_spectra import (
    ANALYTIC_COLOR, ANALYTIC_LINEWIDTH, ANALYTIC_OUTLINE, plot_analytic)


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FIGURES = ROOT / "figures"

# Reference points of the pair-loop windings at J tau = 1:
# s -> (xi, label, label position in data coordinates).
REFERENCE_POINTS = {
    1: (0.35, r"$\xi_+$", (0.90, -0.63)),
    2: (-0.30, r"$\xi_-$", (-0.30, -0.42)),
}
REFERENCE_COLOR = "#d6006f"


def mark_reference_point(axis, xi: float, label: str, label_xy: tuple[float, float]) -> None:
    """Mark a real reference point and label it away from the crowded real axis."""
    outline = [path_effects.Stroke(linewidth=2.0, foreground="white"),
               path_effects.Normal()]
    axis.plot(xi, 0, marker="+", ms=6.5, mew=1.15, color=REFERENCE_COLOR,
              path_effects=outline, zorder=9)
    axis.annotate(label, xy=(xi, 0), xytext=label_xy, fontsize=9,
                  color=REFERENCE_COLOR, ha="center", va="center", zorder=9,
                  path_effects=[path_effects.Stroke(linewidth=1.6, foreground="white"),
                                path_effects.Normal()],
                  arrowprops={"arrowstyle": "-", "lw": 0.7, "color": REFERENCE_COLOR,
                              "shrinkA": 1.5, "shrinkB": 3.5,
                              "path_effects": outline})


def metadata(args: argparse.Namespace) -> dict:
    return {
        "J": args.J, "tau": args.tau, "L": args.L, "V": args.V,
        "num_phi": args.num_phi, "obc_mp_dps": args.obc_mp_dps,
        "python": platform.python_version(), "numpy": np.__version__,
        "scipy": scipy.__version__, "matplotlib": matplotlib.__version__,
    }


def short_distance_weight(vectors: np.ndarray, selected: np.ndarray) -> np.ndarray:
    weights = abs(vectors) ** 2
    return weights[selected].sum(axis=0) / weights.sum(axis=0)


def compute(args: argparse.Namespace) -> dict:
    L, J, V, tau = args.L, args.J, args.V, args.tau
    phi = 2 * np.pi * np.arange(args.num_phi) / args.num_phi
    basis = channel.two_particle_basis(L)
    blocks = translation_bases(L)
    D = len(basis)
    metrics = {}
    for s in channel.PROTOCOLS:
        ds = max(1, s)
        selected = np.array([min(j - i, L - (j - i)) <= ds for i, j in basis])
        eigenvalues = np.empty((len(phi), D), complex)
        chi_left = np.empty(eigenvalues.shape, float)
        chi_right = np.empty(eigenvalues.shape, float)
        condition = np.empty(eigenvalues.shape, float)
        left_residual = right_residual = 0.0
        block_spectrum_error = block_chi_error = 0.0
        block_covariance_error = 0.0
        column_error = None
        minimum_gap = np.inf
        for index, flux in enumerate(phi):
            print(f"finite s={s}: flux {index + 1}/{len(phi)}", flush=True)
            matrix = channel.configuration_matrix(
                s, L, J, V, tau, float(flux), boundary="pbc")
            # scipy convention: left[:, a]^H @ matrix = values[a] * left[:, a]^H.
            values, left, right = scipy.linalg.eig(matrix, left=True, right=True)
            eigenvalues[index] = values
            chi_left[index] = channel.calculate_chi(s, basis, left, L)
            chi_right[index] = channel.calculate_chi(s, basis, right, L)
            # Independent mask verification protects the color scale.
            np.testing.assert_allclose(
                chi_left[index], short_distance_weight(left, selected), atol=1e-14)
            np.testing.assert_allclose(
                chi_right[index], short_distance_weight(right, selected), atol=1e-14)
            # Columns of left and right have unit 2-norm, so this is the
            # eigenvalue condition number 1 / |l^H r|.
            condition[index] = 1 / abs(np.einsum("ma,ma->a", left.conj(), right))
            left_residual = max(left_residual, float(np.max(np.linalg.norm(
                left.conj().T @ matrix - values[:, None] * left.conj().T, axis=1))))
            right_residual = max(right_residual, float(np.max(np.linalg.norm(
                matrix @ right - right * values[None, :], axis=0))))
            distances = abs(values[:, None] - values[None, :])
            minimum_gap = min(minimum_gap, float(distances[~np.eye(D, dtype=bool)].min()))
            if index == 0:
                column_error = float(np.max(abs(matrix.sum(axis=0) - 1)))
            # Momentum-resolved cross-check: left eigenvectors of each Bloch
            # block X_{s,L}(k_n, phi) must give the same weights, which rules
            # out mixing of momentum sectors by the dense eigensolver.
            block_values, block_chi = [], []
            for block in blocks:
                reduced = block.conj().T @ matrix @ block
                block_covariance_error = max(block_covariance_error, float(
                    np.max(abs(matrix @ block - block @ reduced))))
                reduced_values, reduced_left = scipy.linalg.eig(
                    reduced, left=True, right=False)
                block_values.extend(reduced_values)
                block_chi.extend(short_distance_weight(
                    reduced_left, np.arange(block.shape[1]) < ds))
            block_values, block_chi = np.asarray(block_values), np.asarray(block_chi)
            nearest = np.argmin(abs(values[:, None] - block_values[None, :]), axis=1)
            assert len(set(nearest)) == D, "ambiguous full/Bloch eigenvalue matching"
            block_spectrum_error = max(block_spectrum_error, float(
                np.max(abs(values - block_values[nearest]))))
            block_chi_error = max(block_chi_error, float(
                np.max(abs(chi_left[index] - block_chi[nearest]))))
        print(f"finite s={s}: OBC ({args.obc_mp_dps} digit eigensolver)", flush=True)
        obc_matrix = channel.configuration_matrix(s, L, J, V, tau, boundary="obc")
        obc_eigenvalues = channel.spectrum(
            s, L, J, V, tau, boundary="obc", mp_dps=args.obc_mp_dps)
        record = {
            "dimension": D, "eigenvalues_per_flux": D,
            "liouville_dimension": D * D,
            "additional_measurement_zero_modes": D * D - D,
            "bloch_blocks": len(blocks),
            "bloch_block_dimensions": [b.shape[1] for b in blocks],
            "chi_definition": f"sum of eigenvector weights at q <= {ds}",
            "left_eigenvector_convention": "l^H T_2(phi) = lambda l^H",
            "maximum_left_eigenpair_residual": left_residual,
            "maximum_right_eigenpair_residual": right_residual,
            "maximum_full_vs_Bloch_spectrum_error": block_spectrum_error,
            "maximum_full_vs_Bloch_left_chi_difference": block_chi_error,
            "maximum_translation_block_covariance_error": block_covariance_error,
            "zero_flux_column_sum_error": column_error,
            "minimum_eigenvalue_separation": minimum_gap,
            "maximum_eigenvalue_condition_number": float(condition.max()),
            "chi_left_range": [float(chi_left.min()), float(chi_left.max())],
            "chi_right_range": [float(chi_right.min()), float(chi_right.max())],
            "obc_column_sum_error": float(np.max(abs(obc_matrix.sum(axis=0) - 1))),
            "obc_double_vs_multiprecision_spectrum_difference": compare_spectra(
                np.linalg.eigvals(obc_matrix), obc_eigenvalues),
            "obc_matrix_construction": "complex128; eigensolver at specified decimal precision",
        }
        assert max(left_residual, right_residual) < 1e-10, record
        assert block_spectrum_error < 1e-8 and block_chi_error < 1e-8, record
        assert block_covariance_error < 1e-8, record
        assert column_error < 1e-8, record
        np.savez_compressed(
            DATA / f"n2_finite_s{s}_data.npz", phi=phi,
            eigenvalues=eigenvalues, chi_left=chi_left, chi_right=chi_right,
            condition=condition, obc_eigenvalues=obc_eigenvalues,
            obc_matrix=obc_matrix, s=s, L=L, J=J, V=V, tau=tau,
            metadata=json.dumps(metadata(args)), diagnostics=json.dumps(record),
        )
        metrics[f"s{s}"] = record
        print(json.dumps(record), flush=True)
    return metrics


def plot(args: argparse.Namespace, rows: tuple[str, ...], stem: str, *,
         mark_references: bool = False) -> None:
    """Draw one row of spectra for each of "chi_left", "chi_right" and "phi".

    ``mark_references`` marks the reference points xi_+ (s=1) and xi_- (s=2)
    of the pair-loop windings.
    """
    plt.rcParams.update({
        **FONT_RC, "font.size": 8,
        "axes.labelsize": 9, "axes.titlesize": 10,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "pdf.fonttype": 42,
        "figure.constrained_layout.use": False,
    })
    data = []
    for s in channel.PROTOCOLS:
        with np.load(DATA / f"n2_finite_s{s}_data.npz") as loaded:
            data.append({key: loaded[key] for key in loaded.files})
    L, J = int(data[0]["L"]), float(data[0]["J"])
    V, tau = float(data[0]["V"]), float(data[0]["tau"])
    analytic_args = argparse.Namespace(J=J, tau=tau, ell_max=args.ell_max)

    # A single row keeps the panel size and margins, in inches, of the
    # two-row layout.
    nrows = len(rows)
    height, bottom, top = 5.13, 0.085, 0.84
    panel = height * (top - bottom) / (2 + 0.43)
    bottom_inch, top_inch = height * bottom, height * (1 - top)
    # The heading is the same for every row and is printed once, above the
    # first row, so the rows only need room for tick labels and panel titles.
    hspace = 0.30
    figure_height = bottom_inch + top_inch + panel * (nrows + hspace * (nrows - 1))
    fig, axes = plt.subplots(nrows, 3, figsize=(7.12, figure_height),
                             sharex=True, sharey=True, squeeze=False)
    fig.subplots_adjust(left=0.075, right=0.90, bottom=bottom_inch / figure_height,
                        top=1 - top_inch / figure_height, wspace=0.15, hspace=hspace)

    all_values = [d[key].ravel() for d in data for key in ("eigenvalues", "obc_eigenvalues")]
    for s in channel.PROTOCOLS:
        analytic = analytic_excitation_spectrum(
            s, J, tau, num_k=721, ell_max=args.ell_max)
        all_values.append(analytic.eigenvalues.ravel())
    all_values = np.concatenate(all_values)
    xlim = (float(all_values.real.min()) - 0.045,
            float(all_values.real.max()) + 0.045)
    ymax = float(abs(all_values.imag).max()) + 0.045
    labels = {"chi_left": r"$\chi_\alpha^{\mathrm{L}}$",
              "chi_right": r"$\chi_\alpha^{\mathrm{R}}$",
              "phi": r"Flux $\phi$"}
    heading = rf"Finite barrier: $T_2(\phi)$, $L={L}$, $V/J={V / J:g}$"
    for row, coloring in enumerate(rows):
        weight_coloring = coloring != "phi"
        for s, axis in zip(channel.PROTOCOLS, axes[row]):
            values = data[s]["eigenvalues"].ravel()
            if weight_coloring:
                colors = data[s][coloring].ravel()
                order = np.argsort(colors)
            else:
                colors = np.broadcast_to(
                    data[s]["phi"][:, None], data[s]["eigenvalues"].shape).ravel()
                order = np.arange(values.size)
            points = axis.scatter(
                values.real[order], values.imag[order], c=colors[order],
                cmap="viridis" if weight_coloring else "hsv", vmin=0,
                vmax=1 if weight_coloring else 2 * np.pi,
                s=4.5, edgecolors="none", alpha=0.90, zorder=3)
            values_obc = data[s]["obc_eigenvalues"]
            axis.scatter(values_obc.real, values_obc.imag, marker="x",
                         s=12, linewidth=0.65, color="#151515", zorder=6)
            plot_analytic(axis, s, analytic_args)
            if mark_references and s in REFERENCE_POINTS:
                mark_reference_point(axis, *REFERENCE_POINTS[s])
            axis.axhline(0, color="0.82", lw=0.4, zorder=0)
            axis.axvline(0, color="0.82", lw=0.4, zorder=0)
            axis.set(xlim=xlim, ylim=(-ymax, ymax),
                     xlabel=r"$\mathrm{Re}\,\lambda$" if row == nrows - 1 else "")
            axis.set_title(f"({chr(97 + 3 * row + s)})  $s={s}$")
            axis.set_aspect("equal", adjustable="box")
            axis.set_xticks([0, 0.5, 1])
            axis.set_yticks([-0.5, 0, 0.5])
            axis.tick_params(direction="in", length=3, width=0.6, labelbottom=True)
            for spine in axis.spines.values():
                spine.set_linewidth(0.65)
        axes[row, 0].set_ylabel(r"$\mathrm{Im}\,\lambda$")
        position = axes[row, -1].get_position()
        color_axis = fig.add_axes([0.923, position.y0, 0.014, position.height])
        colorbar = fig.colorbar(points, cax=color_axis,
                                ticks=[0, 0.5, 1] if weight_coloring else [0, np.pi, 2 * np.pi])
        colorbar.set_label(labels[coloring], labelpad=2)
        if not weight_coloring:
            colorbar.ax.set_yticklabels(["0", "π", "2π"])
        colorbar.ax.tick_params(labelsize=7, length=2)
        if row == 0:
            # The heading sits 0.359 in above the panels of the first row.
            fig.text(0.49, position.y1 + 0.359 / figure_height, heading,
                     ha="center", va="center", fontsize=9)
    handles = [
        Line2D([], [], marker="o", ms=3, ls="none", color="#33638d",
               label="Numerical spectrum (finite barrier)"),
        Line2D([], [], color=ANALYTIC_COLOR, lw=ANALYTIC_LINEWIDTH, ls="-",
               path_effects=ANALYTIC_OUTLINE, label=r"Analytic $A_s(k)$ (hard wall)"),
        Line2D([], [], marker="x", ms=4, ls="none", color="#151515",
               label=r"OBC, $\phi=0$"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.50, 1.005),
               ncols=len(handles), frameon=False, handlelength=1.7, columnspacing=1.6)
    set_tick_label_font(fig)
    base = FIGURES / stem
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.025)
    fig.savefig(base.with_suffix(".png"), dpi=260, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)
    print(f"Saved {base}.pdf and .png", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--L", type=int, default=15)
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--V", type=float, default=1000.0)
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--num-phi", type=int, default=21)
    parser.add_argument("--ell-max", type=int, default=30)
    parser.add_argument("--obc-mp-dps", type=int, default=50)
    args = parser.parse_args()
    DATA.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    if not args.plot_only:
        started = time.perf_counter()
        metrics = compute(args)
        (DATA / "n2_finite_diagnostics.json").write_text(
            json.dumps({"parameters": metadata(args), "results": metrics,
                        "elapsed_seconds": time.perf_counter() - started}, indent=2) + "\n")
    plot(args, ("phi",), "n2_finite_spectra_flux", mark_references=True)
    plot(args, ("chi_right", "chi_left"), "n2_finite_chi_right_left")


if __name__ == "__main__":
    main()
