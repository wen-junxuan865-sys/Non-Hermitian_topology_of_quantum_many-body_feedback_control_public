#!/usr/bin/env python3
"""Hard-wall spectra of the two-particle feedback channel.

Two calculations are performed for s = 0, 1, 2:

* the truncated Bloch matrices X_s(k) of the dilute limit, including all
  scattering separations q <= qmax, with the close-pair weight of every
  right eigenvector;
* the configuration matrix T_2(phi) of a finite ring with hard walls, as a
  function of the inserted flux.

The spectra of the close-pair blocks A_s(k) are overlaid.

Outputs:
    data/n2_hardwall_s{s}_data.npz, data/n2_hardwall_diagnostics.json
    data/n2_hardwall_flux_s{s}_data.npz, data/n2_hardwall_flux_diagnostics.json
    figures/n2_hardwall_spectra.pdf/.png

``--plot-only`` redraws the figure from the saved data.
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
from scipy.linalg import expm
from scipy.sparse.linalg import expm_multiply

import n2_channel as channel
from figure_style import FONT_RC, set_tick_label_font
from n2_channel import compare_spectra, translation_bases
from n2_hardwall import (
    analytic_excitation_spectrum, precompute_hardwall_family,
    track_full_s2_branch,
)


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FIGURES = ROOT / "figures"

ANALYTIC_COLOR = "#303030"
ANALYTIC_LINEWIDTH = 0.75
ANALYTIC_OUTLINE = [path_effects.Stroke(linewidth=1.3, foreground="white"),
                    path_effects.Normal()]


def metadata(args: argparse.Namespace) -> dict:
    return {
        "J": args.J, "tau": args.tau, "L": args.L, "V": "infinity",
        "qmax": args.qmax, "num_k": args.num_k,
        "num_phi": args.num_phi, "ell_max": args.ell_max,
        "python": platform.python_version(), "numpy": np.__version__,
        "scipy": scipy.__version__, "matplotlib": matplotlib.__version__,
    }


def compute_hardwall(args: argparse.Namespace) -> dict:
    k = np.linspace(0.0, 2.0 * np.pi, args.num_k, endpoint=False)
    metrics = {}
    for s in channel.PROTOCOLS:
        print(f"hard-wall s={s}: full {args.qmax}x{args.qmax} X(k)", flush=True)
        family = precompute_hardwall_family(
            s, args.qmax, args.tau, args.J, args.ell_max)
        eigenvalues = np.empty((len(k), args.qmax), complex)
        chi = np.empty(eigenvalues.shape, float)
        residual = 0.0
        block_error = 0.0
        pair_values = []
        pair_weights = []
        prev_vector = None
        prev_value = None
        ds = max(1, s)
        analytic = analytic_excitation_spectrum(
            s, args.J, args.tau, num_k=args.num_k + 1, ell_max=args.ell_max)
        for index, momentum in enumerate(k):
            matrix = family.matrix(float(momentum))
            values, vectors = np.linalg.eig(matrix)
            weights = abs(vectors) ** 2
            weights /= weights.sum(axis=0)
            eigenvalues[index] = values
            chi[index] = weights[:ds].sum(axis=0)
            residual = max(residual, float(np.max(np.linalg.norm(
                matrix @ vectors - vectors * values[None, :], axis=0))))
            expected = analytic.eigenvalues[0 if s == 0 else index]
            block_error = max(block_error, compare_spectra(
                np.linalg.eigvals(matrix[:ds, :ds]), expected))
            if s == 2:
                if prev_vector is None:
                    eligible = np.where(chi[index] > 0.5)[0]
                    selected = int(eligible[np.argmin(values[eligible].real)])
                else:
                    overlap = abs(prev_vector.conj() @ vectors)
                    score = abs(values - prev_value) / (overlap + 1e-5)
                    score /= chi[index] + 1e-3
                    selected = int(np.argmin(score))
                prev_value = values[selected]
                prev_vector = vectors[:, selected]
                pair_values.append(prev_value)
                pair_weights.append(chi[index, selected])

        matrix0 = family.matrix(0.0)
        record = {
            "dimension": args.qmax,
            "eigenvalues_per_k": args.qmax,
            "maximum_eigenpair_residual": residual,
            "maximum_A_block_vs_independent_analytic_error": block_error,
            "maximum_column_sum": float(matrix0.real.sum(axis=0).max()),
            "first_three_column_sum_error": float(np.max(abs(
                matrix0.real.sum(axis=0)[:3] - 1))),
            "return_block_maximum_entry": float(abs(matrix0[:ds, ds:]).max()),
            "chi_definition": f"sum of right-eigenvector weights at q <= {ds}",
        }
        if s == 2:
            # Test the localized pair branch, not the nonnormal continuum.
            small_qmax = max(6, args.qmax // 2)
            small = precompute_hardwall_family(
                s, small_qmax, args.tau, args.J, args.ell_max)
            pair_small, _, _ = track_full_s2_branch(small, k)
            record["pair_qmax_comparison"] = [small_qmax, args.qmax]
            record["maximum_pair_cutoff_difference"] = float(np.max(abs(
                pair_small - np.asarray(pair_values))))
            record["minimum_pair_chi"] = float(np.min(pair_weights))
            record["maximum_pair_distance_from_A_spectrum"] = float(np.max(
                np.min(abs(np.asarray(pair_values)[:, None]
                           - analytic.eigenvalues[:-1]), axis=1)))
        assert residual < 1e-10, record
        assert block_error < 1e-12, record
        assert record["maximum_column_sum"] <= 1 + 1e-12, record
        if s < 2:
            assert record["return_block_maximum_entry"] == 0.0, record
        np.savez_compressed(
            DATA / f"n2_hardwall_s{s}_data.npz",
            k=k, eigenvalues=eigenvalues, chi=chi, s=s, qmax=args.qmax,
            analytic_k=analytic.k, analytic_eigenvalues=analytic.eigenvalues,
            coefficient_ell=np.array(sorted(family.coeff)),
            coefficients=np.array([family.coeff[ell] for ell in sorted(family.coeff)]),
            pair_eigenvalues=np.asarray(pair_values),
            pair_chi=np.asarray(pair_weights),
            metadata=json.dumps(metadata(args)), diagnostics=json.dumps(record),
        )
        metrics[f"s{s}"] = record
        print(json.dumps(record), flush=True)
    return metrics


def hardwall_columns(s: int, L: int, J: float, tau: float,
                     phi: float) -> np.ndarray:
    """Exact V -> infinity Kraus columns with the divergent phase removed.

    For each measured configuration m, retain its eigenspace of the barrier
    occupation operator B_m. The limiting Hamiltonian there is P_m H_0 P_m.
    The common exp(-i V tau B_m(m)) phase cancels in A_phi * conj(A_0).
    In particular, the occupied barrier for an adjacent s=0 pair is retained.
    Translation covariance reconstructs all columns from L-1 representatives.
    """
    data = channel.lattice_data(L, "pbc")
    kinetic = channel.kinetic_matrix(L, J, phi, "pbc")
    representatives = np.zeros((data.dim, L - 1), complex)
    for distance in range(1, L):
        index = data.representative_indices[distance - 1]
        occupation = channel.onsite_mask(s, 1, distance + 1, L, "pbc")
        selected = np.flatnonzero(occupation == occupation[index])
        projected = kinetic[selected][:, selected]
        initial = np.zeros(len(selected), complex)
        initial[np.flatnonzero(selected == index)[0]] = 1
        representatives[selected, distance - 1] = expm_multiply(
            (-1j * tau) * projected, initial)
    columns = np.empty((data.dim, data.dim), complex)
    for index in range(data.dim):
        distance = data.pair_distances[index]
        shift = data.pair_shifts[index]
        inverse = data.shift_inverse_permutations[shift]
        representative = data.representative_indices[distance - 1]
        signs = data.shift_signs[shift, representative] * data.shift_signs[shift, inverse]
        columns[:, index] = signs * representatives[inverse, distance - 1]
    return columns


def hardwall_slater_column(s: int, L: int, J: float, tau: float,
                           phi: float, pair: tuple[int, int]) -> np.ndarray:
    """Independent one-body/Slater check of the projected many-body kernel."""
    barrier = np.zeros(L, bool)
    barrier[np.asarray(channel.feedback_sites(s, *pair, L)) - 1] = True
    h = np.zeros((L, L), complex)
    for j in range(L):
        k = (j + 1) % L
        if barrier[j] == barrier[k]:
            h[k, j] = J * np.exp(1j * phi / L)
            h[j, k] = h[k, j].conjugate()
    u = expm(-1j * tau * h)
    i, j = np.asarray(pair) - 1
    return np.asarray([u[a-1, i] * u[b-1, j] - u[a-1, j] * u[b-1, i]
                       for a, b in channel.two_particle_basis(L)])


def compute_hardwall_flux(args: argparse.Namespace) -> dict:
    phi = 2 * np.pi * np.arange(args.num_phi) / args.num_phi
    basis = channel.two_particle_basis(args.L)
    blocks = translation_bases(args.L)
    D = len(basis)
    metrics = {}
    for s in channel.PROTOCOLS:
        print(f"hard-wall flux s={s}: L={args.L}, {len(phi)} fluxes", flush=True)
        eigenvalues = np.empty((len(phi), D), complex)
        chi = np.empty(eigenvalues.shape, float)
        zero = hardwall_columns(s, args.L, args.J, args.tau, 0.0)
        residual = covariance_error = norm_error = 0.0
        for index, flux in enumerate(phi):
            columns = hardwall_columns(s, args.L, args.J, args.tau, float(flux))
            norm_error = max(norm_error, float(np.max(abs((abs(columns)**2).sum(axis=0)-1))))
            matrix = columns * zero.conj()
            values, vectors = np.linalg.eig(matrix)
            eigenvalues[index] = values
            chi[index] = channel.calculate_chi(s, basis, vectors, args.L)
            residual = max(residual, float(np.max(np.linalg.norm(
                matrix @ vectors - vectors * values[None, :], axis=0))))
            if index in (0, len(phi) // 2, len(phi) - 1):
                for block in blocks:
                    reduced = block.conj().T @ matrix @ block
                    covariance_error = max(covariance_error, float(np.max(abs(
                        matrix @ block - block @ reduced))))
        # Independent Slater determinant validation includes the occupied-wall
        # s=0 configuration and configurations crossing the periodic cut.
        sample_flux = 0.73
        sample = hardwall_columns(s, args.L, args.J, args.tau, sample_flux)
        slater_error = 0.0
        for pair in ((1, 2), (1, 3), (1, args.L), (3, args.L-1)):
            expected = hardwall_slater_column(s, args.L, args.J,
                                              args.tau, sample_flux, pair)
            slater_error = max(slater_error, float(np.max(abs(sample[:, basis.index(pair)] - expected))))
        endpoint = hardwall_columns(s, args.L, args.J, args.tau, 2*np.pi) * zero.conj()
        gauge = np.exp(2j*np.pi*np.asarray([sum(pair) for pair in basis])/args.L)
        gauge_error = float(np.max(abs(endpoint - gauge[:, None] * abs(zero)**2 / gauge[None, :])))
        record = {
            "dimension": D, "eigenvalues_per_flux": D,
            "hardwall_construction": "P_m H_0(phi) P_m at the initial barrier occupation, including occupied barriers",
            "maximum_column_normalization_error": norm_error,
            "maximum_eigenpair_residual": residual,
            "maximum_translation_block_covariance_error": covariance_error,
            "independent_slater_column_error": slater_error,
            "flux_endpoint_gauge_covariance_error": gauge_error,
        }
        assert max(residual, covariance_error, norm_error, slater_error, gauge_error) < 1e-11, record
        np.savez_compressed(DATA / f"n2_hardwall_flux_s{s}_data.npz",
                            phi=phi, eigenvalues=eigenvalues, chi=chi,
                            s=s, L=args.L, J=args.J, tau=args.tau,
                            metadata=json.dumps(metadata(args)), diagnostics=json.dumps(record))
        metrics[f"s{s}"] = record
        print(json.dumps(record), flush=True)
    return metrics


def plot_analytic(axis, s: int, args: argparse.Namespace) -> None:
    """Overlay the spectrum of the close-pair block A_s(k)."""
    analytic = analytic_excitation_spectrum(
        s, args.J, args.tau, num_k=721, ell_max=args.ell_max)
    if analytic.s == 0:
        value = analytic.eigenvalues[0, 0]
        axis.scatter(value.real, value.imag, marker="D", s=32,
                     facecolor="white", edgecolor=ANALYTIC_COLOR, linewidth=0.9, zorder=7)
    else:
        for values in analytic.eigenvalues.T:
            # A thin neutral line and narrow white outline remain legible
            # against both the viridis weights and the cyclic HSV flux colors.
            axis.plot(values.real, values.imag, color=ANALYTIC_COLOR,
                      lw=ANALYTIC_LINEWIDTH, ls="-",
                      path_effects=ANALYTIC_OUTLINE, zorder=5)


def plot_figure(args: argparse.Namespace) -> None:
    """Plot the pair-weight row X_s(k) above the inserted-flux row T_2(phi)."""
    plt.rcParams.update({
        **FONT_RC, "font.size": 8,
        "axes.labelsize": 9, "axes.titlesize": 10,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "pdf.fonttype": 42,
        "figure.constrained_layout.use": False,
    })
    nrows = 2
    fig, axes = plt.subplots(nrows, 3, figsize=(7.12, 5.13),
                             sharex=True, sharey=True)
    fig.subplots_adjust(left=0.075, right=0.90, bottom=0.085,
                        top=0.84, wspace=0.15, hspace=0.43)
    all_values = []
    rows = ("hardwall", "hardwall_flux")
    for source in rows:
        for s in channel.PROTOCOLS:
            with np.load(DATA / f"n2_{source}_s{s}_data.npz") as data:
                all_values.append(data["eigenvalues"].ravel())
    for s in channel.PROTOCOLS:
        analytic = analytic_excitation_spectrum(
            s, args.J, args.tau, num_k=721, ell_max=args.ell_max)
        all_values.append(analytic.eigenvalues.ravel())
    all_values = np.concatenate(all_values)
    xlim = (float(all_values.real.min()) - 0.045,
            float(all_values.real.max()) + 0.045)
    ymax = float(abs(all_values.imag).max()) + 0.045
    for row, source in enumerate(rows):
        weight_coloring = row % 2 == 0
        for s, axis in zip(channel.PROTOCOLS, axes[row]):
            with np.load(DATA / f"n2_{source}_s{s}_data.npz") as data:
                values = data["eigenvalues"].ravel()
                if weight_coloring:
                    colors = data["chi"].ravel()
                    order = np.argsort(colors)
                else:
                    colors = np.broadcast_to(data["phi"][:, None], data["eigenvalues"].shape).ravel()
                    order = np.arange(values.size)
                points = axis.scatter(
                    values.real[order], values.imag[order], c=colors[order],
                    cmap="viridis" if weight_coloring else "hsv", vmin=0,
                    vmax=1 if weight_coloring else 2*np.pi,
                    s=2.0 if source == "hardwall" else 4.5,
                    edgecolors="none", alpha=0.90, zorder=3)
            plot_analytic(axis, s, args)
            axis.axhline(0, color="0.82", lw=0.4, zorder=0)
            axis.axvline(0, color="0.82", lw=0.4, zorder=0)
            axis.set(xlim=xlim, ylim=(-ymax, ymax),
                     xlabel=r"$\mathrm{Re}\,\lambda$" if row == nrows - 1 else "")
            axis.set_title(f"({chr(97+3*row+s)})  $s={s}$")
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
                                ticks=[0, 0.5, 1] if weight_coloring else [0, np.pi, 2*np.pi])
        colorbar.set_label(r"$\chi_\alpha^{\mathrm{R}}$" if weight_coloring else r"Flux $\phi$", labelpad=2)
        if not weight_coloring:
            colorbar.ax.set_yticklabels(["0", "π", "2π"])
        colorbar.ax.tick_params(labelsize=7, length=2)
    top_label = rf"Hard wall (dilute): $X_s(k)$, $q_{{\max}}={args.qmax}$"
    bottom_label = rf"Hard wall (finite ring): $T_2(\phi)$, $L={args.L}$"
    fig.text(0.49, 0.91, top_label, ha="center", va="center", fontsize=9)
    fig.text(0.49, 0.465, bottom_label, ha="center", va="center", fontsize=9)
    handles = [
        Line2D([], [], marker="o", ms=3, ls="none", color="#33638d",
               label="Numerical spectrum (hard wall)"),
        Line2D([], [], color=ANALYTIC_COLOR, lw=ANALYTIC_LINEWIDTH, ls="-",
               path_effects=ANALYTIC_OUTLINE, label=r"Analytic $A_s(k)$ (hard wall)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.50, 1.005),
               ncols=len(handles), frameon=False, handlelength=1.7, columnspacing=1.6)
    set_tick_label_font(fig)
    base = FIGURES / "n2_hardwall_spectra"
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
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--qmax", type=int, default=60)
    parser.add_argument("--num-k", type=int, default=241)
    parser.add_argument("--num-phi", type=int, default=21)
    parser.add_argument("--ell-max", type=int, default=30)
    args = parser.parse_args()
    DATA.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    if not args.plot_only:
        for kind, calculation in (("hardwall_flux", compute_hardwall_flux),
                                  ("hardwall", compute_hardwall)):
            started = time.perf_counter()
            metrics = calculation(args)
            payload = {"parameters": metadata(args), "results": metrics,
                       "elapsed_seconds": time.perf_counter() - started}
            (DATA / f"n2_{kind}_diagnostics.json").write_text(
                json.dumps(payload, indent=2) + "\n")
    plot_figure(args)


if __name__ == "__main__":
    main()
