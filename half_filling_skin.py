#!/usr/bin/env python3
"""Skin effect of the occupation-dependent barrier protocol near half filling.

For L = 9, N = 4, V/J = 4 and J tau = 1 the full configuration matrix is
built and diagonalized with periodic and with open boundaries, and every
right eigenvector is characterized by its site-resolved profile. The
occupation measurement and conditional Hamiltonian are reconstructed
separately for both boundary conditions. Both expm and Hermitian
diagonalization construct every conditional propagator independently, to
assess nonnormal sensitivity. The hard-wall chain of configurations is
checked on small open chains.

Outputs:
    data/half_filled_skin.npz, data/half_filled_skin_summary.json
    figures/half_filled_skin.pdf/.png

``--plot-only`` redraws the figure from half_filled_skin.npz.
"""

from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg as la
from scipy.optimize import linear_sum_assignment

from figure_style import FONT_RC, set_tick_label_font


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FIGURES = ROOT / "figures"


def configuration_basis(L, N):
    states = np.asarray(list(combinations(range(L), N)), dtype=int)
    occupations = np.zeros((len(states), L))
    occupations[np.arange(len(states))[:, None], states] = 1
    return states, occupations


def conditional_column(states, occupations, column, *, tau=1., V=4.,
                       periodic=False, hardwall=False, method="expm"):
    """Exact free-fermion amplitudes for the physical measured configuration."""
    L = occupations.shape[1]
    occupied = occupations[column]
    next_occupied = np.roll(occupied, -1)
    if not periodic:
        next_occupied[-1] = 0
    barriers = (1 - occupied) * next_occupied
    h = np.zeros((L, L)) if hardwall else np.diag(V * barriers)
    for j in range(L if periodic else L - 1):
        k = (j + 1) % L
        if not hardwall or not (barriers[j] or barriers[k]):
            h[j, k] = h[k, j] = 1.
    if method == "expm":
        u = la.expm(-1j * tau * h)
    elif method == "eigh":
        energies, vectors = la.eigh(h)
        u = (vectors * np.exp(-1j * tau * energies)) @ vectors.T
    else:
        raise ValueError(method)
    submatrices = u[states[:, :, None], states[column][None, None, :]]
    return np.abs(np.linalg.det(submatrices))**2


def transition_matrix(states, occupations, **kwargs):
    return np.column_stack([
        conditional_column(states, occupations, column, **kwargs)
        for column in range(len(states))
    ])


def spectral_data(matrix, occupations):
    values, left, right = la.eig(matrix, left=True, right=True)
    weights = np.abs(right)**2
    weights /= weights.sum(axis=0)
    density = occupations.T @ weights
    residual = np.linalg.norm(matrix @ right - right * values, axis=0)
    residual /= np.linalg.norm(matrix, 2) * np.linalg.norm(right, axis=0)
    condition = 1 / np.abs(np.sum(left.conj() * right, axis=0))
    return dict(values=values, density=density, residual=residual,
                eigenvalue_condition=condition, right=right)


def check_hardwall_chain():
    """Compare every proposed chain column to its full physical output."""
    reports = []
    for L, N in [(7, 3), (9, 4)]:
        states, occupations = configuration_basis(L, N)
        lookup = {tuple(state): i for i, state in enumerate(states)}
        chain = [lookup[tuple(2*i - (i <= j) for i in range(1, N + 1))]
                 for j in range(N + 1)]
        open_sector = np.all(np.diff(states, axis=1) >= 2, axis=1)
        assert open_sector.sum() == (N + 1) * (N + 2) // 2
        for tau in [.7, 1., 1.4]:
            p, q = np.sin(tau)**2, np.cos(tau)**2
            a = (1 + np.cos(np.sqrt(2)*tau))**2 / 4
            sector_indices = np.flatnonzero(open_sector)
            sector_columns = np.column_stack([
                conditional_column(states, occupations, c, tau=tau, hardwall=True)
                for c in sector_indices
            ])
            leakage = float(sector_columns[~open_sector].sum(axis=0).max())
            position_sums = states.sum(axis=1)
            forbidden = position_sums[:, None] < position_sums[sector_indices][None, :]
            leftward = float(sector_columns[forbidden].max(initial=0))
            expected_diagonal = np.r_[1, np.full(N, q), np.full(N, a),
                                      np.full(N*(N - 1)//2, q*q)]
            diagonal_error = float(np.max(abs(
                np.sort(np.diag(sector_columns[sector_indices])) -
                np.sort(expected_diagonal))))
            assert leakage < 1e-12 and leftward < 1e-12 and diagonal_error < 1e-12
            observed = np.column_stack([
                conditional_column(states, occupations, c, tau=tau, hardwall=True)
                for c in chain
            ])
            expected = np.zeros_like(observed)
            expected[chain[0], 0] = 1
            for j in range(1, N + 1):
                expected[chain[j], j] = q
                expected[chain[j - 1], j] = p
            error = float(np.max(abs(observed - expected)))
            assert error < 1e-12
            transient = expected[np.ix_(chain[1:], np.arange(1, N + 1))]
            nilpotent = transient - q * np.eye(N)
            assert np.linalg.matrix_rank(nilpotent, tol=1e-12) == N - 1
            assert np.max(abs(np.linalg.matrix_power(nilpotent, N))) == 0
            reports.append(dict(L=L, N=N, tau=tau, full_column_error=error,
                                chain_dimension=N + 1,
                                open_invariant_dimension=int(open_sector.sum()),
                                full_open_sector_leakage=leakage,
                                full_open_sector_leftward_error=leftward,
                                full_open_sector_diagonal_error=diagonal_error))
    return reports


def main():
    L, N, V, tau = 9, 4, 4., 1.
    states, occupations = configuration_basis(L, N)
    reports = dict(parameters=dict(L=L, N=N, V_over_J=V, Jtau=tau),
                   hardwall_chain_checks=check_hardwall_chain(),
                   profile_definition="Normalized squared right-eigenvector components, not probabilities of positive density matrices")
    data = dict(states=states, occupations=occupations, L=L, N=N, V=V, tau=tau)
    for tag, periodic in [("pbc", True), ("obc", False)]:
        matrix = transition_matrix(states, occupations, periodic=periodic, V=V, tau=tau)
        independent = transition_matrix(states, occupations, periodic=periodic,
                                        V=V, tau=tau, method="eigh")
        spec = spectral_data(matrix, occupations)
        other = spectral_data(independent, occupations)
        rows, columns = linear_sum_assignment(abs(spec["values"][:, None] - other["values"][None, :]))
        spectral_error = float(np.max(abs(spec["values"][rows] - other["values"][columns])))
        profile_error = float(np.max(abs(spec["density"][:, rows] - other["density"][:, columns])))
        centers = np.arange(L) @ spec["density"] / N
        report = dict(
            dimension=len(states), column_sum_error=float(abs(matrix.sum(axis=0) - 1).max()),
            independent_matrix_error=float(abs(matrix - independent).max()),
            independent_matched_spectrum_error=spectral_error,
            independent_matched_profile_error=profile_error,
            max_right_residual=float(spec["residual"].max()),
            max_eigenvalue_condition=float(spec["eigenvalue_condition"].max()),
            mean_particle_center=float(centers.mean()),
            minimum_particle_center=float(centers.min()),
            maximum_particle_center=float(centers.max()),
            stationary_multiplicity=int(np.count_nonzero(abs(spec["values"] - 1) < 1e-8)),
        )
        assert report["column_sum_error"] < 1e-12
        assert report["independent_matrix_error"] < 1e-12
        assert report["max_right_residual"] < 1e-12
        assert spectral_error < 1e-7 and profile_error < 1e-6
        assert report["stationary_multiplicity"] == 1
        assert np.max(abs(spec["density"].sum(axis=0) - N)) < 1e-12
        if periodic:
            assert np.max(abs(spec["density"] - N/L)) < 1e-8
        else:
            assert centers.min() > (L - 1)/2
        reports[tag] = report
        data.update({f"{tag}_{key}": value for key, value in spec.items() if key != "right"})
        data[f"{tag}_matrix"] = matrix

    plot(data)
    DATA.mkdir(exist_ok=True)
    np.savez_compressed(DATA / "half_filled_skin.npz", **data)
    (DATA / "half_filled_skin_summary.json").write_text(json.dumps(reports, indent=2) + "\n")
    print(json.dumps(reports, indent=2))


def plot(data):
    L, N = int(data["L"]), int(data["N"])
    plt.rcParams.update({**FONT_RC, "font.size": 9,
                         "axes.labelsize": 9, "axes.titlesize": 9,
                         "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "legend.fontsize": 7.4, "pdf.fonttype": 42,
                         "axes.linewidth": .7, "savefig.dpi": 240})
    fig, axes = plt.subplots(1, 3, figsize=(7.12, 2.45), constrained_layout=True)
    blue, orange = "#2878b5", "#d55e00"
    for tag, color, marker, name in [("pbc", blue, "o", "PBC"), ("obc", orange, "x", "OBC")]:
        values = data[f"{tag}_values"]
        axes[0].scatter(values.real, values.imag, s=12, color=color, marker=marker,
                        linewidths=.65, alpha=.8, label=name)
    axes[0].axhline(0, color=".85", lw=.5, zorder=0)
    axes[0].axvline(0, color=".85", lw=.5, zorder=0)
    axes[0].set(xlabel=r"$\mathrm{Re}\,\lambda$", ylabel=r"$\mathrm{Im}\,\lambda$",
                xlim=(-.45, 1.06), ylim=(-.76, .76), aspect="equal")
    axes[0].set_title("(a) Full configuration spectra", loc="left")
    axes[0].legend(frameon=False)
    sites = np.arange(L)
    for ax, tag, color, title in zip(axes[1:], ["pbc", "obc"], [blue, orange],
                                    ["(b) PBC right modes", "(c) OBC right modes"]):
        density = data[f"{tag}_density"]
        ax.plot(sites, density, color="#8394a4", alpha=.18, lw=.55)
        ax.plot(sites, density.mean(axis=1), color=color, lw=1.7,
                marker="o", ms=2.6, label=f"Mean of all {density.shape[1]} modes")
        ax.axhline(N/L, color=".25", lw=.8, ls="--", label=r"Uniform $N/L$")
        ax.set(xlabel=r"Site $j$", ylabel=r"$n_\alpha^R(j)$", xlim=(-.2, L-.8), ylim=(-.03, 1.03))
        ax.set_xticks([0, 2, 4, 6, 8])
        ax.set_title(title, loc="left")
        ax.legend(loc="upper left", frameon=False, handlelength=1.3)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=3, width=.6)
    set_tick_label_font(fig)
    FIGURES.mkdir(exist_ok=True)
    for suffix in ["pdf", "png"]:
        fig.savefig(FIGURES / f"half_filled_skin.{suffix}")
    plt.close(fig)
    print(f"Saved {FIGURES / 'half_filled_skin'}.pdf and .png", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plot-only", action="store_true")
    if parser.parse_args().plot_only:
        with np.load(DATA / "half_filled_skin.npz") as archive:
            plot({key: archive[key] for key in archive.files})
    else:
        main()
