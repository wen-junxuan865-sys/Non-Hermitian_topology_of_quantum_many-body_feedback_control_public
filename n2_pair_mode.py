#!/usr/bin/env python3
"""Localized pair mode of the s = 2 protocol in the hard-wall limit.

The isolated eigenvalue of the truncated Bloch matrix X_2(k) is followed
around the Brillouin zone for the separation cutoffs q_max = 30 and 60 and
compared with the corresponding eigenvalue of the close-pair block A_2(k).
The close-pair weight and the separation profile of the right eigenvector
quantify its localization.

Outputs:
    data/n2_pair_data.npz, data/n2_pair_diagnostics.json
    figures/n2_pair_loops_manuscript.pdf/.png          loops of A_2(k) and X_2(k)
    figures/n2_pair_localization_manuscript.pdf/.png   weight and profiles

``--plot-only`` redraws the figures from the saved data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
import numpy as np

import n2_hardwall as hardwall
from figure_style import FONT_RC, power_of_ten, set_tick_label_font

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/n2_pair_data.npz"
DIAGNOSTICS = DATA.with_name("n2_pair_diagnostics.json")
FIGURES = ROOT / "figures"


def compute() -> None:
    full_family = hardwall.precompute_hardwall_family(2, qmax=60, ell_max=30)
    small_family = hardwall.precompute_hardwall_family(2, qmax=30, ell_max=30)
    coeff = full_family.coeff
    coefficient_error = max(float(np.max(abs(
        small_family.coeff.get(ell, np.zeros((30, 30)))
        - coeff.get(ell, np.zeros((60, 60)))[:30, :30])))
        for ell in set(coeff) | set(small_family.coeff))
    assert coefficient_error < 1e-15
    # Endpoint-inclusive momentum mesh.
    k = np.linspace(0.0, 2.0 * np.pi, 241)
    branch60, chi60, vectors60 = hardwall.track_full_s2_branch(full_family, k)
    branch30, chi30, vectors30 = hardwall.track_full_s2_branch(small_family, k)
    bare = hardwall.track_bare_s2_branch(full_family, k)
    vectors60 = np.asarray(vectors60)
    vectors30 = np.asarray(vectors30)
    indices = np.array([0, 60, 120])
    profiles60 = abs(vectors60[indices]) ** 2
    profiles30 = abs(vectors30[indices]) ** 2
    cloud = hardwall.scattering_union(1.0, 1.0, nk=260, np_rel=260)
    residual = max(float(np.linalg.norm(
        full_family.matrix(float(momentum)) @ vector - value * vector))
        for momentum, vector, value in zip(k, vectors60, branch60))
    record = {
        "J": 1.0, "tau": 1.0, "s": 2,
        "qmax": [30, 60], "ell_max": 30,
        "num_k_including_endpoint": len(k),
        "scattering_mesh": [260, 260],
        "coefficient_cutoff_consistency_max_error": coefficient_error,
        "maximum_full_eigenpair_residual": residual,
        "maximum_pair_cutoff_difference": float(max(abs(branch60 - branch30))),
        "maximum_chi_cutoff_difference": float(max(abs(chi60 - chi30))),
        "maximum_profile_cutoff_difference_q_le_30": float(np.max(abs(
            profiles60[:, :30] - profiles30))),
        "minimum_pair_chi": float(min(chi60)),
        "bloch_winding_at_minus_0p3": float(np.sum(np.angle(
            (branch60[1:] + 0.3) / (branch60[:-1] + 0.3))) / (2 * np.pi)),
        "profile_k": [0.0, float(np.pi / 2), float(np.pi)],
        "profile_display_range": {"q": [1, 16], "probability": [1e-16, 1.0]},
        "profile_normalization": "sum_q |r_q|^2 = 1 at each cutoff",
        "representative": [],
    }
    for index in indices:
        record["representative"].append({
            "k": float(k[index]),
            "full_eigenvalue": [float(branch60[index].real), float(branch60[index].imag)],
            "chi": float(chi60[index]),
        })
    assert record["maximum_pair_cutoff_difference"] < 1e-12
    assert record["maximum_profile_cutoff_difference_q_le_30"] < 1e-12
    assert residual < 1e-12
    DATA.parent.mkdir(exist_ok=True)
    np.savez_compressed(DATA, k=k, bare=bare, full=branch60, full30=branch30,
                        chi=chi60, chi30=chi30, profiles60=profiles60,
                        profiles30=profiles30, profile_k=k[indices],
                        scattering_cloud=cloud, diagnostics=json.dumps(record))
    DIAGNOSTICS.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2), flush=True)


def plot() -> None:
    with np.load(DATA) as data:
        k, bare, full, chi = (data[name] for name in ["k", "bare", "full", "chi"])
        profiles60, profiles30 = data["profiles60"], data["profiles30"]
        cloud = data["scattering_cloud"]
    plt.rcParams.update({
        **FONT_RC, "font.size": 8,
        "axes.labelsize": 9, "axes.titlesize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 7, "pdf.fonttype": 42,
        "figure.constrained_layout.use": False,
    })
    fig, axes = plt.subplots(1, 3, figsize=(7.12, 3.15),
                            gridspec_kw={"width_ratios": [1.07, 0.9, 1.1]})
    fig.subplots_adjust(left=0.075, right=0.989, bottom=0.19, top=0.88, wspace=0.53)
    blue, orange = "#0072B2", "#D55E00"
    ax = axes[0]
    ax.plot(bare.real, bare.imag, color=orange, ls="--", lw=1.25)
    ax.plot(full.real, full.imag, color=blue, lw=1.55)
    ax.plot(-0.3, 0, marker="x", ms=5.5, mew=1.1, color="black")
    ax.plot(bare[0].real, bare[0].imag, "o", ms=3.3, color=orange,
            markerfacecolor="white", zorder=5)
    ax.plot(full[0].real, full[0].imag, "o", ms=3.3, color=blue, zorder=6)
    ax.annotate(r"$k=0$", xy=(full[0].real, full[0].imag),
                xytext=(-0.24, 0.023), fontsize=7.5,
                arrowprops={"arrowstyle": "-", "lw": 0.6, "color": "0.3"})
    ax.text(-0.31, -0.026, r"$\xi_-$", fontsize=8)
    for curve, color, first, last in [(full, blue, 61, 72), (bare, orange, 172, 183)]:
        ax.annotate("", xy=(curve[last].real, curve[last].imag),
                    xytext=(curve[first].real, curve[first].imag),
                    arrowprops={"arrowstyle": "-|>", "lw": 1.1, "color": color,
                                "mutation_scale": 9})
    ax.set(xlim=(-0.41, -0.095), ylim=(-0.145, 0.26),
           xlabel=r"$\mathrm{Re}\,\lambda$", ylabel=r"$\mathrm{Im}\,\lambda$",
           title="Pair loops")
    ax.set_xticks([-0.4, -0.3, -0.2, -0.1])
    ax.set_yticks([-0.1, 0, 0.1, 0.2])
    ax.set_aspect("equal", adjustable="box")
    # The overview includes the complete scattering continuum; the main axes
    # resolve the isolated negative pair loop and its direction.
    inset = ax.inset_axes([0.45, 0.72, 0.53, 0.26])
    inset.scatter(cloud.real, cloud.imag, s=0.18, color="0.55", alpha=0.18,
                  rasterized=True, edgecolors="none")
    inset.plot(full.real, full.imag, color=blue, lw=0.65)
    inset.plot(bare.real, bare.imag, color=orange, lw=0.6, ls="--")
    inset.plot(-0.3, 0, "x", ms=2.3, color="black", mew=0.55)
    inset.set(xlim=(-0.45, 1.04), ylim=(-0.78, 0.78))
    inset.set_aspect("equal", adjustable="box")
    inset.set_xticks([0, 1])
    inset.set_yticks([-0.5, 0.5])
    inset.tick_params(labelsize=5.5, pad=1, length=1.5)
    ax.legend(handles=[Line2D([], [], color=orange, ls="--", lw=1.25,
                              label=r"$A_2(k)$"),
                       Line2D([], [], color=blue, lw=1.55, label=r"$X_2(k)$")],
              loc="upper left", frameon=False, borderpad=0.05, handlelength=1.7)

    ax = axes[1]
    ax.plot(k / np.pi, chi, color=blue, lw=1.45)
    ax.axhline(1, color="0.6", lw=0.6, ls=":")
    ax.set(xlim=(0, 2), ylim=(0.955, 1.002), xlabel=r"$k$",
           ylabel=r"$\chi_{\mathrm{pair}}^{(2)}(k)$", title="(a)  Pair weight")
    ax.set_xticks([0, 1, 2], ["0", "π", "2π"])
    ax.set_yticks([0.96, 0.98, 1.0])
    ax.text(0.5, 0.04, rf"$\min_k\chi={min(chi):.4f}$", transform=ax.transAxes,
            ha="center", fontsize=7.2)

    ax = axes[2]
    colors = [blue, orange, "#009E73"]
    labels = [r"$k=0$", r"$k=\pi/2$", r"$k=\pi$"]
    for color, label, p60, p30 in zip(colors, labels, profiles60, profiles30):
        ax.semilogy(np.arange(1, 61), p60, color=color, lw=1.15, label=label)
        ax.semilogy(np.arange(1, 31), p30, color=color, ls="none", marker="o",
                    ms=2.7, mfc="white", mew=0.65)
    ax.axvspan(0.5, 2.5, color="0.92", zorder=-2)
    ax.set(xlim=(0.5, 16.5), ylim=(1e-16, 1.1), xlabel=r"Separation $q$",
           ylabel=r"$|r_q(k)|^2/\sum_{q'}|r_{q'}(k)|^2$", title="(b)  Relative profiles")
    ax.set_xticks([1, 5, 10, 15])
    exponents = [0, -4, -8, -12, -16]
    ax.set_yticks([10.0 ** e for e in exponents], [power_of_ten(e) for e in exponents])
    ax.legend(loc="upper right", frameon=False, handlelength=1.3,
              borderpad=0, labelspacing=0.25)
    ax.text(0.04, 0.055, "$q_{\\max}=60$: lines\n$q_{\\max}=30$: circles",
            transform=ax.transAxes, fontsize=6.8, linespacing=1.35)
    for ax in [*axes, inset]:
        ax.tick_params(direction="in", length=3, width=0.6)
        for spine in ax.spines.values():
            spine.set_linewidth(0.65)
    set_tick_label_font(fig)
    FIGURES.mkdir(exist_ok=True)
    # The loop and the localization diagnostics are exported separately.
    for indices, name in [((0,), "n2_pair_loops_manuscript"),
                          ((1, 2), "n2_pair_localization_manuscript")]:
        for index, ax in enumerate(axes):
            ax.set_visible(index in indices)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        bounds = Bbox.union([axes[index].get_tightbbox(renderer)
                             for index in indices])
        bounds = bounds.transformed(fig.dpi_scale_trans.inverted()).padded(0.035)
        output = FIGURES / name
        fig.savefig(output.with_suffix(".pdf"), bbox_inches=bounds)
        fig.savefig(output.with_suffix(".png"), dpi=300, bbox_inches=bounds)
        print(f"Saved {output}.pdf and .png", flush=True)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if not args.plot_only:
        compute()
    plot()
