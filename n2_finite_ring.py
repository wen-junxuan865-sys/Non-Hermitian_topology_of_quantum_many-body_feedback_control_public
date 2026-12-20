#!/usr/bin/env python3
"""Pair modes of the s = 2 protocol on finite rings and their winding.

Two calculations are performed at J tau = 1:

* the configuration matrix T_2 at V/J = 100 is diagonalized for L = 12, 16
  and 20, and its L pair modes are compared with the pair loop of the
  hard-wall Bloch matrix X_2(k);
* the phase of det[T_2(phi) + 0.3] is followed over one flux period for the
  full 105 x 105 matrix at L = 15 and V/J = 1000, on meshes of 64 and 128
  flux intervals.

Outputs:
    data/n2_finite_flux_data.npz, data/n2_finite_flux_diagnostics.json
    figures/n2_finite_flux_manuscript.pdf/.png

``--plot-only`` redraws the figure from the saved data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy

import n2_channel as channel
from figure_style import FONT_RC, set_tick_label_font
from n2_hardwall import (
    exact_transition_matrix, precompute_hardwall_family, track_full_s2_branch,
)


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/n2_finite_flux_data.npz"
METRICS = ROOT / "data/n2_finite_flux_diagnostics.json"
FIGURE = ROOT / "figures/n2_finite_flux_manuscript"


def compute() -> None:
    start = time.perf_counter()
    family = precompute_hardwall_family(2, qmax=60, tau=1.0, J=1.0, ell_max=30)
    k = np.linspace(0, 2 * np.pi, 721)
    pair, pair_chi, _ = track_full_s2_branch(family, k)
    saved = {"hardwall_k": k, "hardwall_pair": pair,
             "hardwall_pair_chi": pair_chi}
    results = {"finite_size": {}}
    for L in (12, 16, 20):
        print(f"Finite V/J=100, L={L}", flush=True)
        matrix = channel.configuration_matrix(2, L, 1., 100., 1.)
        values, vectors = np.linalg.eig(matrix)
        weights = channel.calculate_chi(
            2, channel.two_particle_basis(L), vectors, L)
        select = (weights > 0.85) & (values.real < -0.05)
        assert select.sum() == L
        record = {
            "dimension": len(matrix), "pair_modes": int(select.sum()),
            "minimum_pair_chi": float(weights[select].min()),
            "maximum_eigenpair_residual": float(np.max(np.linalg.norm(
                matrix @ vectors - vectors * values, axis=0))),
            "column_sum_error": float(np.max(abs(matrix.sum(axis=0) - 1))),
        }
        if L == 12:
            # Compare with an independently assembled transition matrix that
            # does not use translation covariance.
            check, occupations = exact_transition_matrix(L, 2, 100.)
            check_order = {p: i for i, p in enumerate(occupations)}
            permutation = [check_order[(i - 1, j - 1)]
                           for i, j in channel.two_particle_basis(L)]
            record["independent_transition_matrix_error"] = float(np.max(abs(
                matrix - check[np.ix_(permutation, permutation)])))
            assert record["independent_transition_matrix_error"] < 1e-10
        assert record["maximum_eigenpair_residual"] < 1e-10
        assert record["column_sum_error"] < 1e-9
        results["finite_size"][str(L)] = record
        saved.update({f"finite_L{L}_eigenvalues": values,
                      f"finite_L{L}_chi": weights,
                      f"finite_L{L}_pair_mask": select})

    phi = np.linspace(0, 2 * np.pi, 129)
    phase = np.empty(len(phi))
    logabs = np.empty(len(phi))
    sigma_min = np.empty(len(phi))
    sigma_max = np.empty(len(phi))
    eigenvalues = np.empty((len(phi), 105), complex)
    identity = np.eye(105)
    for i, flux in enumerate(phi):
        matrix = channel.configuration_matrix(
            2, 15, 1., 1000., 1., float(flux), boundary="pbc")
        shifted = matrix + 0.3 * identity
        # Some LAPACK builds leave floating-point flags set despite returning
        # a finite factorization; reject invalid outputs explicitly below.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            sign, logabs[i] = np.linalg.slogdet(shifted)
        assert abs(sign) > 0.99 and np.isfinite(logabs[i])
        phase[i] = np.angle(sign)
        sigma = np.linalg.svd(shifted, compute_uv=False)
        sigma_min[i], sigma_max[i] = sigma[-1], sigma[0]
        eigenvalues[i] = np.linalg.eigvals(matrix)
        if i == 0:
            initial_matrix = matrix.copy()
        if i % 16 == 0:
            print(f"Full 105x105 flux matrix: {i}/128, elapsed {time.perf_counter()-start:.1f}s", flush=True)
    fine_phase = np.unwrap(phase)
    fine_phase -= fine_phase[0]
    coarse_phase = np.unwrap(phase[::2])
    coarse_phase -= coarse_phase[0]
    positions = np.array([i + j for i, j in channel.two_particle_basis(15)])
    gauge = np.exp(2j * np.pi * positions / 15)
    endpoint_error = float(np.max(abs(
        matrix - gauge[:, None] * initial_matrix * gauge.conj()[None, :])))
    winding128 = float(fine_phase[-1] / (2 * np.pi))
    winding64 = float(coarse_phase[-1] / (2 * np.pi))
    results["flux"] = {
        "dimension": 105, "xi": -0.3, "L": 15, "V_over_J": 1000,
        "mesh_intervals": [64, 128], "winding_64": winding64,
        "winding_128": winding128,
        "phase_increase": float(fine_phase[-1]),
        "maximum_phase_step_128": float(np.max(abs(np.diff(fine_phase)))),
        "maximum_phase_step_64": float(np.max(abs(np.diff(coarse_phase)))),
        "maximum_phase_difference_at_common_fluxes": float(np.max(abs(fine_phase[::2] - coarse_phase))),
        "minimum_singular_value_128": float(sigma_min.min()),
        "minimum_singular_value_64": float(sigma_min[::2].min()),
        "minimum_relative_singular_value": float(np.min(sigma_min / sigma_max)),
        "minimum_gap_phi": float(phi[sigma_min.argmin()]),
        "endpoint_gauge_covariance_error": endpoint_error,
        "endpoint_logabsdet_error": float(abs(logabs[-1] - logabs[0])),
        "zero_flux_column_sum_error": float(np.max(abs(initial_matrix.sum(axis=0) - 1))),
        "mesh_comparison": "64 intervals are every other sample of the 128-interval run; phases unwrapped independently",
        "matrix": "Full 105x105 T_2(phi), with no pair or Bloch projection",
    }
    assert abs(winding128 - 2) < 1e-8
    assert abs(winding64 - 2) < 1e-8
    assert endpoint_error < 1e-9
    assert sigma_min.min() > 1e-6
    saved.update(phi=phi, determinant_phase=phase, determinant_logabs=logabs,
                 unwrapped_phase_128=fine_phase, unwrapped_phase_64=coarse_phase,
                 smallest_singular_value=sigma_min, largest_singular_value=sigma_max,
                 flux_eigenvalues=eigenvalues)
    results["hardwall"] = {"qmax": family.qmax, "num_k": len(k),
                           "minimum_pair_chi": float(pair_chi.min())}
    results["parameters"] = {
        "J": 1, "tau": 1, "s": 2,
        "finite_size_V_over_J": 100,
        "flux_convention": "right hopping exp(+i phi/L)",
        "python": platform.python_version(), "numpy": np.__version__,
        "scipy": scipy.__version__, "matplotlib": matplotlib.__version__,
        "elapsed_seconds": time.perf_counter() - start,
    }
    DATA.parent.mkdir(exist_ok=True)
    np.savez_compressed(DATA, **saved)
    METRICS.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results["flux"], indent=2), flush=True)


def plot() -> None:
    plt.rcParams.update({
        **FONT_RC, "font.size": 8,
        "axes.labelsize": 9, "axes.titlesize": 9,
        "legend.fontsize": 7, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "figure.constrained_layout.use": False,
    })
    data = np.load(DATA)
    results = json.loads(METRICS.read_text())
    fig, axis = plt.subplots(figsize=(3.4, 3.25))
    fig.subplots_adjust(left=0.18, right=0.98, bottom=0.16, top=0.79)
    pair = data["hardwall_pair"]
    axis.plot(pair.real, pair.imag, color="#202020", lw=1.6,
              label=r"$V/J\to\infty$: $X_2(k)$")
    colors = ("#0072b2", "#d55e00", "#009e73")
    markers = ("o", "s", "^")
    for L, color, marker in zip((12, 16, 20), colors, markers):
        values = data[f"finite_L{L}_eigenvalues"][data[f"finite_L{L}_pair_mask"]]
        axis.scatter(values.real, values.imag, s=18, marker=marker,
                     facecolors="none", edgecolors=color, linewidths=0.85,
                     label=rf"$L={L}$", zorder=4)
    axis.plot(-0.3, 0, marker="x", ms=5, mew=1, color="#555555")
    axis.text(-0.288, 0.006, r"$\xi_-$", fontsize=8)
    axis.set(xlim=(-0.405, -0.11), ylim=(-0.135, 0.135),
             xlabel=r"$\mathrm{Re}\,\lambda$", ylabel=r"$\mathrm{Im}\,\lambda$",
             title=r"Finite rings: $V/J=100$")
    axis.set_xticks([-0.4, -0.3, -0.2, -0.1])
    axis.set_yticks([-0.1, 0, 0.1])
    axis.set_aspect("equal", adjustable="box")
    fig.legend(*axis.get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(0.55, 1.01), ncols=2, frameon=False,
               handlelength=1.5, columnspacing=1.0, fontsize=7.5)
    chi_min = min(r["minimum_pair_chi"] for r in results["finite_size"].values())
    axis.text(0.04, 0.04, rf"$\min\chi_{{\rm pair}}^{{(2)}}={chi_min:.4f}$",
              transform=axis.transAxes, fontsize=7.5,
              bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8})

    axis.tick_params(direction="in", length=3, width=0.6)
    for spine in axis.spines.values():
        spine.set_linewidth(0.65)
    set_tick_label_font(fig)
    FIGURE.parent.mkdir(exist_ok=True)
    fig.savefig(FIGURE.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.03)
    fig.savefig(FIGURE.with_suffix(".png"), dpi=240, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"Saved {FIGURE}.pdf and .png", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if not args.plot_only:
        compute()
    plot()
