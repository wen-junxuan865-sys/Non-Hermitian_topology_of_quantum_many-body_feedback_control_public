#!/usr/bin/env python3
"""Point-gap transitions of the close-pair blocks A_s(k) as J tau is varied.

For (s, xi) = (1, 0.35) and (2, -0.3) the winding number of
det[A_s(k) - xi] around the Brillouin zone and the point gap
min_k sigma_min[A_s(k) - xi] are evaluated for 0 <= J tau <= 2, and the
critical values of J tau at which the gap closes are located by root
finding.  The half-line propagator is checked against an independently
diagonalized finite open chain.

Outputs:
    data/n2_transition_data.npz, data/n2_transition_diagnostics.json
    figures/n2_transition_manuscript.pdf/.png

``--plot-only`` redraws the figure from the saved data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq

from figure_style import FONT_RC, set_tick_label_font
from n2_hardwall import g_halfline


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/n2_transition_data.npz"
DIAGNOSTICS = DATA.with_name("n2_transition_diagnostics.json")
FIGURE = ROOT / "figures/n2_transition_manuscript"
# (s, xi, closing momenta, brackets of the two critical times).
SPECIFICATIONS = ((1, 0.35, (np.pi, 0.0), ((0.9, 1.0), (1.4, 1.5))),
                  (2, -0.3, (np.pi, np.pi), ((0.9, 1.0), (1.2, 1.3))))


def coefficients(s: int, theta: float, cutoff: int) -> np.ndarray:
    """Return P[ell, q'-1, q-1] from the Slater determinant kernel."""
    ell = np.arange(cutoff + 1)
    result = np.empty((cutoff + 1, s, s))
    for qp in range(1, s + 1):
        for q in range(1, s + 1):
            amplitude = (
                g_halfline(ell + 1, 1, theta)
                * g_halfline(ell + qp + 1, q + 1, theta)
                - g_halfline(ell + 1, q + 1, theta)
                * g_halfline(ell + qp + 1, 1, theta)
            )
            result[:, qp - 1, q - 1] = abs(amplitude) ** 2
    return result


def matrices(coeff: np.ndarray, momentum: np.ndarray) -> np.ndarray:
    phase = np.exp(-1j * momentum[:, None] * np.arange(len(coeff)))
    return np.einsum("kl,lij->kij", phase, coeff)


def winding_and_gap(a: np.ndarray, xi: float) -> tuple[float, float]:
    shifted = a - xi * np.eye(a.shape[-1])
    determinant = np.linalg.det(shifted)
    winding = np.angle(determinant[1:] / determinant[:-1]).sum() / (2 * np.pi)
    gap = np.linalg.svd(shifted, compute_uv=False)[:, -1].min()
    return float(winding), float(gap)


def open_chain_check() -> float:
    """Check the probability kernels without using the Bessel formula."""
    size = 100
    energies, vectors = eigh_tridiagonal(np.zeros(size), np.ones(size - 1))
    error = 0.0
    for theta in (0.5, 1.0, 1.5, 2.0):
        propagator = (vectors * np.exp(-1j * theta * energies)) @ vectors.T
        exact = coefficients(2, theta, 40)
        for ell in range(41):
            for qp in range(1, 3):
                for q in range(1, 3):
                    amplitude = np.linalg.det(propagator[np.ix_([ell, ell + qp], [0, q])])
                    error = max(error, abs(abs(amplitude) ** 2 - exact[ell, qp - 1, q - 1]))
    return float(error)


def compute() -> None:
    # Endpoint-inclusive meshes allow direct comparison at every second point.
    momentum = np.linspace(0, 2 * np.pi, 2049)
    theta = np.linspace(0, 2, 401)
    specifications = SPECIFICATIONS
    winding = np.empty((2, len(theta)))
    gap = np.empty_like(winding)
    critical = np.empty((2, 2))
    records = []
    max_tail_bound = 0.0
    max_mesh_winding_error = 0.0
    max_critical_cutoff_error = 0.0
    for row, (s, xi, momenta, brackets) in enumerate(specifications):
        closures = []
        for column, (k, bracket) in enumerate(zip(momenta, brackets)):
            roots = []
            for cutoff in (30, 40):
                def determinant(t: float) -> float:
                    a = matrices(coefficients(s, t, cutoff), np.array([k]))[0]
                    return float(np.linalg.det(a - xi * np.eye(s)).real)
                roots.append(brentq(determinant, *bracket, xtol=1e-14))
            critical[row, column] = roots[-1]
            max_critical_cutoff_error = max(max_critical_cutoff_error, abs(roots[0] - roots[1]))
            a = matrices(coefficients(s, roots[-1], 40), np.array([k]))[0]
            residual = float(np.linalg.svd(a - xi * np.eye(s), compute_uv=False)[-1])
            assert residual < 1e-12
            closures.append({"theta": roots[-1], "k_over_pi": k / np.pi,
                             "smallest_singular_value": residual})
        for index, t in enumerate(theta):
            coeff = coefficients(s, float(t), 40)
            a = matrices(coeff, momentum)
            w, delta = winding_and_gap(a, xi)
            coarse_w, _ = winding_and_gap(a[::2], xi)
            max_mesh_winding_error = max(max_mesh_winding_error, abs(w - coarse_w))
            # Triangle inequality bounds the omitted Fourier tail uniformly in k.
            tail = float(np.linalg.norm(coeff[31:], axis=(1, 2)).sum())
            max_tail_bound = max(max_tail_bound, tail)
            assert tail < delta
            winding[row, index], gap[row, index] = round(w), delta
            assert abs(w - round(w)) < 1e-10
            expected = -int(critical[row, 0] < t < critical[row, 1])
            assert round(w) == expected
        records.append({"s": s, "xi": xi, "closures": closures,
                        "winding_between_closures": -1,
                        "winding_outside_closures_in_theta_0_to_2": 0})
    independent_error = open_chain_check()
    assert independent_error < 1e-12
    assert max_mesh_winding_error < 1e-10
    diagnostics = {
        "scope": "Dilute hard-wall close-pair blocks A_s(k), not full channel",
        "theta_range": [0, 2], "theta_points": len(theta),
        "momentum_intervals_checked": [1024, 2048],
        "displacement_cutoffs_checked": [30, 40],
        "maximum_winding_mesh_difference": max_mesh_winding_error,
        "maximum_critical_time_cutoff_difference": max_critical_cutoff_error,
        "maximum_omitted_displacement_31_to_40_bound": max_tail_bound,
        "minimum_sampled_gap_away_from_critical_times": float(gap.min()),
        "open_chain_100_site_kernel_maximum_error": independent_error,
        "sectors": records,
    }
    DATA.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DATA, theta=theta, winding=winding, gap=gap, critical=critical)
    DIAGNOSTICS.write_text(json.dumps(diagnostics, indent=2) + "\n")
    print(json.dumps(diagnostics, indent=2), flush=True)


def plot() -> None:
    with np.load(DATA) as data:
        theta, gap, critical = data["theta"], data["gap"], data["critical"]
    specifications = SPECIFICATIONS
    plt.rcParams.update({**FONT_RC, "font.size": 8,
                         "axes.labelsize": 9, "axes.titlesize": 9,
                         "pdf.fonttype": 42,
                         "figure.constrained_layout.use": False})
    fig, axes = plt.subplots(2, 2, figsize=(7.12, 3.6), sharex="col",
                             gridspec_kw={"height_ratios": [0.8, 2.0]})
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.14, top=0.90,
                        hspace=0.11, wspace=0.34)
    for col, ((s, xi, _, _), color) in enumerate(zip(specifications, ["#0072B2", "#D55E00"])):
        left, right = critical[col]
        # The invariant is undefined at the closures, represented by open markers.
        ax = axes[0, col]
        for lower, upper, value in ((0, left, 0), (left, right, -1), (right, 2, 0)):
            ax.plot([lower, upper], [value, value], color=color, lw=1.7)
        ax.plot([left, left, right, right], [0, -1, -1, 0], "o",
                color=color, mfc="white", ms=3.8, mew=0.9)
        ax.set(ylim=(-1.3, 0.3), yticks=[-1, 0], ylabel=rf"$\nu_{{A_{s}}}$",
               title=rf"({chr(97 + col)})  $s={s}$, $\xi={xi:g}$")
        ax = axes[1, col]
        combined_theta = np.r_[theta, left, right]
        combined_gap = np.r_[gap[col], 0, 0]
        ordering = np.argsort(combined_theta)
        ax.plot(combined_theta[ordering], combined_gap[ordering], color=color, lw=1.5)
        ax.plot([left, right], [0, 0], "o", ms=3.2, color=color)
        ax.set(xlim=(0, 2), ylim=(0, 0.7 if s == 1 else 1.4),
               xticks=[0, 0.5, 1, 1.5, 2], xlabel=r"$J\tau$",
               ylabel=rf"$\delta_{{A_{s}}}$")
        for index, critical_time in enumerate((left, right)):
            ax.text(critical_time + 0.05,
                    0.20 if s == 1 else 0.35, f"{critical_time:.4f}",
                    ha="left", fontsize=7,
                    rotation=90, va="bottom", color=color)
        for ax in axes[:, col]:
            ax.axvspan(left, right, color=color, alpha=0.08, zorder=-2)
            ax.axvline(left, color="0.6", ls=":", lw=0.7, zorder=-1)
            ax.axvline(right, color="0.6", ls=":", lw=0.7, zorder=-1)
            ax.tick_params(direction="in", length=3, width=0.6)
            for spine in ax.spines.values():
                spine.set_linewidth(0.65)
    set_tick_label_font(fig)
    FIGURE.parent.mkdir(exist_ok=True)
    fig.savefig(FIGURE.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.035)
    fig.savefig(FIGURE.with_suffix(".png"), dpi=250, bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)
    print(f"Saved {FIGURE}.pdf and .png", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plot-only", action="store_true")
    if not parser.parse_args().plot_only:
        compute()
    plot()
