#!/usr/bin/env python3
"""Point-gap transitions of the hard-wall sectors as J tau is varied.

At the reference point xi = 0 the script evaluates, for 0 <= J tau <= pi,

* the winding of the single-defect sector (odd L),
* the winding of the M = N - 1 block at exact half filling, (L, N) = (12, 6),
* the winding of the two-defect sector, (L, N) = (12, 5), from the number
  of roots inside the unit circle,

and locates the critical values of J tau by root finding. The root counts
are checked against the independent cyclic-gap transition matrix at two
flux resolutions. At the origin these are reduced configuration-sector
invariants: measurement-induced zero modes close the full Liouville gap.

Outputs:
    data/half_filled_phase_transitions.npz
    data/half_filled_phase_validation.json
    figures/half_filled_phase_transitions.pdf/.png

``--plot-only`` redraws the figure from the saved data.
"""
import argparse
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from figure_style import FONT_RC, set_tick_label_font
from half_filling_core import recurrent_basis, recurrent_transitions
from half_filling_two_hole import winding_roots


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FIGURES = ROOT / "figures"
XI = 0.


def probabilities(theta):
    p = np.sin(theta)**2
    q = np.cos(theta)**2
    c = np.cos(np.sqrt(2)*theta)
    return p, q, (1+c)**2/4, (1-c*c)/2, (1-c)**2/4


def transient_difference(theta, N=6):
    p, q, a, _, b = probabilities(theta)
    return p**(N-2)*b - abs(q-XI)**(N-2)*abs(a-XI)


def two_hole_boundaries(theta):
    """Track each conjugate root pair, retaining closely spaced crossings."""
    radii = np.array([np.sort(abs(winding_roots(12, XI, tau=t))) for t in theta])
    boundaries = []
    for index in (0, 2, 4):
        for i in range(len(theta)-1):
            if (radii[i, index] < 1) != (radii[i+1, index] < 1):
                boundary = brentq(
                    lambda t: np.sort(abs(winding_roots(12, XI, tau=t)))[index]-1,
                    theta[i], theta[i+1], xtol=1e-14)
                boundaries.append(boundary)
    boundaries = sorted(boundaries)
    assert len(boundaries) == 5
    checks = []
    for boundary in boundaries:
        roots = winding_roots(12, XI, tau=boundary)
        root = roots[np.argmin(abs(abs(roots)-1))]
        phi = float(np.angle(root**6) % (2*np.pi))
        graph = recurrent_transitions(recurrent_basis(12, 5), tau=boundary)
        gap = float(np.linalg.svd(graph.dense(phi)-XI*np.eye(36),
                                 compute_uv=False)[-1])
        assert gap < 1e-12
        checks.append(dict(theta=boundary, phi=phi, singular_gap=gap))
    return boundaries, checks


def plot_phases(ax, boundaries, winding_at, *, color, label=None, linestyle="-"):
    """Draw constant phases with excluded critical endpoints, without aliasing."""
    edges = [0., *boundaries, np.pi]
    values = [winding_at((a+b)/2) for a, b in zip(edges[:-1], edges[1:])]
    for i, (a, b, value) in enumerate(zip(edges[:-1], edges[1:], values)):
        ax.plot([a, b], [value, value], color=color, ls=linestyle, lw=1.5,
                label=label if i == 0 else None)
    for i, boundary in enumerate(boundaries):
        ax.plot([boundary, boundary], values[i:i+2], linestyle="none", marker="o",
                ms=3.1, mfc="white", mec=color, mew=.9)


def validate():
    checks = []
    for L, N in [(11, 5), (12, 5)]:
        basis = recurrent_basis(L, N)
        for theta in [.5, .85, .95, 1., 1.2, 2.3, 2.8]:
            graph = recurrent_transitions(basis, tau=theta)
            p, q, *_ = probabilities(theta)
            if L % 2:
                expected = int(abs(q-XI) < p)
                gap_margin = abs(abs(q-XI)-p)
            else:
                roots = winding_roots(L, XI, tau=theta)
                expected = int(np.count_nonzero(abs(roots) < 1))
                gap_margin = float(np.min(abs(abs(roots)-1)))
            assert gap_margin > 1e-5
            for nphi in [64, 128]:
                signs = [np.linalg.slogdet(graph.dense(phi)-XI*np.eye(basis.D))[0]
                         for phi in np.linspace(0, 2*np.pi, nphi+1)]
                steps = np.angle(np.asarray(signs[1:])*np.conj(signs[:-1]))
                measured = float(steps.sum()/(2*np.pi))
                assert abs(measured-expected) < 1e-10
                assert max(abs(steps)) < np.pi/2
                checks.append(dict(L=L, N=N, theta=theta, nphi=nphi,
                                   winding=measured, analytic_winding=expected,
                                   maximum_phase_step=float(max(abs(steps)))))
    # The origin introduces a narrow phase near 3*pi/4 and degree-loss
    # points; check them with the independent physical transition graph.
    for theta in [np.pi/2, np.pi/np.sqrt(2), 2.357, 2.358, np.pi]:
        basis = recurrent_basis(12, 5)
        graph = recurrent_transitions(basis, tau=theta)
        expected = int(np.count_nonzero(abs(winding_roots(12, XI, tau=theta)) < 1))
        for nphi in [1024, 2048]:
            signs = [np.linalg.slogdet(graph.dense(phi)-XI*np.eye(basis.D))[0]
                     for phi in np.linspace(0, 2*np.pi, nphi+1)]
            steps = np.angle(np.asarray(signs[1:])*np.conj(signs[:-1]))
            measured = float(steps.sum()/(2*np.pi))
            assert abs(measured-expected) < 1e-10
            assert max(abs(steps)) < np.pi/2
            checks.append(dict(L=12, N=5, theta=float(theta), nphi=nphi,
                               winding=measured, analytic_winding=expected,
                               maximum_phase_step=float(max(abs(steps)))))
    theta_c = np.arcsin(np.sqrt((1-XI)/2))
    theta_b = np.pi/(2+np.sqrt(2))
    p, q, _, r, _ = probabilities(theta_b)
    assert abs(r-2*p*q) < 1e-14
    # Both single-defect transitions close the gap at phi=pi for odd L.
    critical_gap = 0.
    for critical in [theta_c, np.pi-theta_c]:
        graph = recurrent_transitions(recurrent_basis(11, 5), tau=critical)
        gap = float(np.linalg.svd(graph.dense(np.pi)-XI*np.eye(11),
                                 compute_uv=False)[-1])
        critical_gap = max(critical_gap, gap)
        assert gap < 1e-13
    return checks, float(theta_c), float(theta_b), critical_gap


def compute():
    DATA.mkdir(exist_ok=True)
    checks, theta_c, theta_b, critical_gap = validate()
    base_theta = np.linspace(0, np.pi, 1601)
    boundaries = [brentq(transient_difference, a, b, xtol=1e-14)
                  for a, b in zip(base_theta[:-1], base_theta[1:])
                  if transient_difference(a)*transient_difference(b) < 0]
    two_boundaries, two_critical_checks = two_hole_boundaries(base_theta)
    theta = np.unique(np.r_[base_theta, theta_c, np.pi-theta_c, boundaries,
                            two_boundaries, np.linspace(2.3564, 2.3584, 101)])
    single = (np.sin(theta)**2 > (1-XI)/2).astype(float)
    # Do not assign a winding where the sector point gap closes.
    single[np.isclose(abs(np.cos(theta)**2-XI), np.sin(theta)**2,
                      atol=1e-12, rtol=0)] = np.nan
    transient = 6*(transient_difference(theta) > 0).astype(float)
    two = np.array([np.count_nonzero(abs(winding_roots(12, XI, tau=t)) < 1)
                    for t in theta], dtype=float)
    for values, critical in [(transient, boundaries), (two, two_boundaries)]:
        for boundary in critical:
            values[np.isclose(theta, boundary, atol=1e-12, rtol=0)] = np.nan
    np.savez_compressed(DATA / "half_filled_phase_transitions.npz", theta=theta,
                        single_winding=single, transient_winding=transient,
                        two_hole_winding=two, xi=XI,
                        single_critical=[theta_c, np.pi-theta_c],
                        transient_critical=boundaries, two_hole_critical=two_boundaries)
    report = dict(reference_point=XI,
                  scope="Reduced configuration-sector determinants; full Liouville winding undefined at zero",
                  single_defect_critical_times=[theta_c, np.pi-theta_c],
                  transient_L12_N6_critical_times=boundaries,
                  two_hole_L12_N5_critical_times=two_boundaries,
                  two_hole_critical_gap_checks=two_critical_checks,
                  first_relative_bound_mode_threshold=theta_b,
                  single_defect_critical_singular_gap=critical_gap,
                  flux_checks=checks)
    (DATA / "half_filled_phase_validation.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps({key: value for key, value in report.items()
                      if key != "flux_checks"}, indent=2))
    print(f"Passed {len(checks)} independent flux checks.")


def draw_phase_diagram(theta, theta_c, boundaries, two_boundaries):
    plt.rcParams.update({**FONT_RC, "font.size": 9, "axes.labelsize": 10,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig = plt.figure(figsize=(7.1, 3.1), layout="constrained")
    outer = fig.add_gridspec(1, 2, width_ratios=[1., 1.08])
    left = outer[0, 0].subgridspec(2, 1, height_ratios=[.7, 2.6])
    right = outer[0, 1].subgridspec(2, 1, height_ratios=[1.65, 1.])
    legend_ax = fig.add_subplot(left[0, 0])
    winding_ax = fig.add_subplot(left[1, 0])
    single_ax = fig.add_subplot(right[0, 0])
    detail = fig.add_subplot(right[1, 0])
    winding_panel, single_panel, detail_title = "(a)", "(b)", "(c) Two-defect detail"
    ax = single_ax
    edge = np.cos(2*theta)
    ax.fill_between(theta, -1, edge, color="#ededed")
    ax.fill_between(theta, edge, 1, color="#f5cf9e")
    ax.plot(theta, edge, color="#a05214", lw=1.3)
    ax.axhline(XI, color=".3", ls=":", lw=1)
    ax.plot([theta_c, np.pi-theta_c], [XI, XI], "o", color=".2", ms=3)
    ax.text(1.57, .35, r"$W_{\mathcal{R}}=1$", ha="center")
    ax.text(.25, -.6, r"$0$", ha="center")
    ax.text(2.9, -.6, r"$0$", ha="center")
    ax.set(xlim=(0, np.pi), ylim=(-1, 1), xlabel=r"$J\tau$",
           ylabel=r"Real reference point $\xi$", title=f"{single_panel} Single-defect sector, odd $L$")
    ax = winding_ax
    transient_label = r"Exact half filling, $M=5$, $(L,N)=(12,6)$"
    plot_phases(ax, boundaries, lambda t: 6*int(transient_difference(t) > 0),
                color="#7955a1", label=transient_label)
    two_winding = lambda t: int(np.count_nonzero(abs(winding_roots(12, XI, tau=t)) < 1))
    plot_phases(ax, two_boundaries, two_winding, color="#237b9e",
                label=r"Two defects, $(L,N)=(12,5)$")
    plot_phases(ax, [theta_c, np.pi-theta_c],
                lambda t: int(np.sin(t)**2 > (1-XI)/2),
                color="#be681d", linestyle="--", label="Single defect, odd $L$")
    ax.set(xlim=(0, np.pi), ylim=(-.2, 6.4), yticks=range(7),
           xlabel=r"$J\tau$", ylabel="Sector winding")
    legend_ax.axis("off")
    legend_ax.set_title(winding_panel + r" Fixed reference point $\xi=0$")
    handles, labels = ax.get_legend_handles_labels()
    # The dashed single-defect curve is drawn last, on top wherever windings
    # coincide, and is listed second.
    handles = [handles[0], handles[2], handles[1]]
    labels = [line.get_label() for line in handles]
    legend_ax.legend(handles, labels, loc="center left", fontsize=7,
                     frameon=False, borderaxespad=0.)
    # Give the zoom its own grid cell: it cannot obscure the main curves.
    plot_phases(detail, two_boundaries, two_winding, color="#237b9e")
    detail.set(xlim=(2.3564, 2.3584), ylim=(1.5, 6.5),
               xticks=[2.3565, 2.357, 2.3575, 2.358], yticks=[2, 4, 6],
               xlabel=r"$J\tau$", ylabel=r"$W_{\mathcal{R}}(0)$")
    detail.set_xticklabels(["2.3565", "2.3570", "2.3575", "2.3580"])
    detail.set_title(detail_title, fontsize=8, pad=4)
    detail.tick_params(labelsize=7, length=3)
    detail.spines[["top", "right"]].set_visible(False)
    for ax in (single_ax, winding_ax):
        ax.set_xticks([0, np.pi/4, np.pi/2, 3*np.pi/4, np.pi],
                      ["0", "π/4", "π/2", "3π/4", "π"])
        ax.spines[["top", "right"]].set_visible(False)
    set_tick_label_font(fig)
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "half_filled_phase_transitions.pdf")
    fig.savefig(FIGURES / "half_filled_phase_transitions.png", dpi=180)
    plt.close(fig)
    print(f"Saved {FIGURES / 'half_filled_phase_transitions'}.pdf and .png", flush=True)


def plot():
    with np.load(DATA / "half_filled_phase_transitions.npz") as data:
        draw_phase_diagram(data["theta"], data["single_critical"][0],
                           data["transient_critical"], data["two_hole_critical"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plot-only", action="store_true")
    if not parser.parse_args().plot_only:
        compute()
    plot()
