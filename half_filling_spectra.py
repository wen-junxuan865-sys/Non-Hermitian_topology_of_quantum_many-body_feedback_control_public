#!/usr/bin/env python3
"""Full spectra of T_N near half filling.

For (L, N) = (12, 6), (13, 6) and (14, 6) at J tau = 1 the script computes

* the full zero-flux spectrum for hard walls and for V/J = 20, with the
  weight chi_R of every right eigenvector on the invariant sector R of
  configurations with the maximal number of barriers;
* the full hard-wall spectrum at 33 fluxes, 0 <= phi <= 2 pi.

The spectrum of the hard-wall block T_R(0) is overlaid. The matrices are
built and diagonalized with PyTorch in complex128 on ``--device`` (default
"cuda"); the independent checks of half_filling_checks.py are run first.

Outputs:
    data/half_filling_spectra/   zero-flux matrices and spectra, flux scans,
                                 comparison_spectra.npz (plotted data),
                                 validation reports
    figures/half_filled_comparison.pdf/.png

``--plot-only`` redraws the figure from comparison_spectra.npz.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import numpy as np
import scipy
from scipy.linalg import eigvals
from scipy.optimize import linear_sum_assignment

from half_filling_checks import sampled_slater_amplitudes, validation_report
from half_filling_core import (
    build_matrix, make_basis, recurrent_basis, recurrent_transitions,
    spectral_diagnostics, to_numpy,
)
from half_filling_flux import scan_flux_spectrum
from half_filling_two_hole import two_hole_spectrum


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "half_filling_spectra"
DATA = OUT / "comparison_spectra.npz"
FIGURES = ROOT / "figures"

SIZES = [(12, 6), (13, 6), (14, 6)]
# Whether the flux scan diagonalizes the diagonal blocks of the wall-count
# triangular form separately.
SPLIT_WALL_BLOCKS = {(12, 6): False, (13, 6): False, (14, 6): True}
# Reference point of the full-channel windings (see half_filling_winding.py).
XI_PG = -0.2
# Seeds of the drawing order of the flux-sweep panels, by excess holes L-2N.
SHUFFLE_SEEDS = {0: 1729, 1: 1731, 2: 1730}


def closed_spectrum(L, N):
    """Spectrum of the hard-wall block T_R(0) at J tau = 1."""
    if L == 2 * N:
        return np.ones(2, dtype=complex)
    if L == 2 * N + 1:
        return (np.cos(1.)**2 + np.sin(1.)**2
                * np.exp(2j * np.pi * np.arange(L) / L))
    if L == 2 * N + 2:
        return two_hole_spectrum(L, J=1., tau=1.)
    raise ValueError("Only zero, one, or two excess holes are supported.")


def add_block_spectra(arrays):
    values, walls = [], []
    for M in np.unique(arrays["walls"]):
        mask = arrays["walls"] == M
        ev = eigvals(arrays["P"][np.ix_(mask, mask)])
        values.extend(ev)
        walls.extend([M] * len(ev))
    arrays.update(block_evals=np.asarray(values), block_walls=np.asarray(walls))


def write_json(path, value):
    def convert(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x).__name__)
    path.write_text(json.dumps(value, indent=2, default=convert) + "\n")


def compute_zero_flux(sizes, outdir, device):
    """Build and diagonalize the full zero-flux matrices for both barriers."""
    import torch
    cuda = torch.device(device).type == "cuda"
    environment = dict(
        started_utc=datetime.now(timezone.utc).isoformat(),
        python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
        torch=torch.__version__, cuda=torch.version.cuda if cuda else None,
        gpu=torch.cuda.get_device_name(device) if cuda else None,
        backend="torch", device=device,
    )
    write_json(outdir / "environment.json", environment)
    validation = validation_report(backend="torch", device=device, include_winding=False)
    write_json(outdir / "validation.json", validation)
    summaries = []
    for L, N in sizes:
        basis = make_basis(L, N)
        rec = recurrent_basis(L, N)
        exact_rec = recurrent_transitions(rec, J=1., tau=1.).dense()
        analytic = closed_spectrum(L, N)
        for hardwall in [True, False]:
            tag = f"L{L}_N{N}_{'hardwall' if hardwall else 'V20'}"
            start = time.perf_counter()
            print(f"Building {tag}, D={basis.D}", flush=True)
            built = build_matrix(basis, J=1., tau=1., V=20., hardwall=hardwall,
                                 backend="torch", device=device, input_batch=16,
                                 output_batch=256, memory_budget_mb=1024.)
            spec = spectral_diagnostics(built.matrix, basis, backend="torch", device=device)
            P = to_numpy(built.matrix)
            samples = np.unique(np.r_[np.linspace(0, basis.D - 1, 8, dtype=int),
                                      np.flatnonzero(basis.rec_mask)[[0, -1]]])
            reference = sampled_slater_amplitudes(basis.basis, L, samples, J=1., tau=1.,
                                                V=20., hardwall=hardwall)
            sample_error = float(np.max(abs(P[:, samples] - abs(reference)**2)))
            nearest_rows, nearest_cols = linear_sum_assignment(abs(analytic[:, None] - spec["evals"][None, :]))
            summary = dict(tag=tag, **built.diagnostics, **built.timing,
                           dimension_recurrent=rec.D,
                           stationary_multiplicity=spec["stationary_multiplicity"],
                           max_right_residual=spec["max_right_residual"],
                           max_left_residual=spec["max_left_residual"],
                           spectral_radius=spec["spectral_radius"],
                           extra_liouville_zero_count=spec["extra_liouville_zero_count"],
                           independent_sample_columns=samples,
                           independent_probability_error=sample_error,
                           nearest_hardwall_sector_max_displacement=float(np.max(
                               abs(analytic[nearest_rows] - spec["evals"][nearest_cols]))),
                           nearest_hardwall_sector_min_chi_rec=float(spec["chi_rec"][nearest_cols].min()),
                           eig_seconds=spec["eig_seconds"])
            arrays = dict(P=P, evals=spec["evals"], chi_rec=spec["chi_rec"],
                          right_residual=spec["right_residual"],
                          individual_weight_basis_dependent=spec["individual_weight_basis_dependent"],
                          occupations=basis.occupations, walls=basis.walls,
                          recurrent_mask=basis.rec_mask, analytic_rec=analytic,
                          L=L, N=N, J=1., tau=1., V=20., hardwall=hardwall, phi=0.)
            if hardwall:
                add_block_spectra(arrays)
                sector_values = arrays["block_evals"]
                dist = abs(sector_values[:, None] - spec["evals"][None, :])
                summary["block_union_symmetric_nearest_distance"] = float(max(
                    dist.min(axis=0).max(), dist.min(axis=1).max()))
                summary["hardwall_recurrent_matrix_error"] = float(np.max(abs(
                    P[np.ix_(basis.rec_mask, basis.rec_mask)] - exact_rec)))
                summary["exact_recurrent_dimension"] = rec.D
                assert summary["hardwall_recurrent_matrix_error"] < 1e-11
                assert built.diagnostics["wall_decrease_probability_max"] == 0.
            assert sample_error < 1e-10
            assert built.diagnostics["column_sum_error"] < 1e-10
            assert spec["max_right_residual"] < 1e-10
            assert spec["spectral_radius"] < 1 + 1e-10
            assert spec["stationary_multiplicity"] == (2 if hardwall and L == 2 * N else 1)
            np.savez_compressed(outdir / f"{tag}.npz", **arrays)
            summary["total_seconds"] = time.perf_counter() - start
            summaries.append(summary)
            write_json(outdir / "summary.json", summaries)
            print(json.dumps(summary, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x), flush=True)
            del built, spec, P
            if cuda:
                torch.cuda.empty_cache()
    environment["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(outdir / "environment.json", environment)


def read_zero(source, basis, hardwall, transitions):
    """Load a zero-flux spectrum and check it against independent references."""
    L, N, D = basis.L, basis.N, basis.D
    expected = dict(L=L, N=N, hardwall=hardwall, J=1., tau=1., V=20., phi=0.)
    with np.load(source) as z:
        assert all(z[k].item() == v for k, v in expected.items())
        mask = z["recurrent_mask"]
        np.testing.assert_array_equal(mask, basis.rec_mask)
        np.testing.assert_array_equal(z["occupations"], basis.occupations)
        ev, chi, P = z["evals"], z["chi_rec"], z["P"]
        assert ev.shape == chi.shape == (D,) and P.shape == (D, D)
        assert np.isfinite(ev).all() and np.isfinite(chi).all()
        assert np.min(chi) >= -1e-12 and np.max(chi) <= 1+1e-12
        residual = float(z["right_residual"].max())
    sample = np.unique(np.r_[np.linspace(0, D-1, 8, dtype=int), np.flatnonzero(mask)[[0,-1]]])
    ref = sampled_slater_amplitudes(basis.basis, L, sample, V=20., hardwall=hardwall)
    report = dict(source=source.name,
                  dimension=D, recurrent_dimension=int(mask.sum()), max_right_residual=residual,
                  column_sum_error=float(abs(P.sum(0)-1).max()),
                  sampled_probability_error=float(abs(P[:, sample]-abs(ref)**2).max()),
                  independent_sample_columns=sample,
                  stationary_multiplicity=int((abs(ev-1) < 1e-8).sum()))
    assert max(residual, report["column_sum_error"], report["sampled_probability_error"]) < 1e-10
    assert report["stationary_multiplicity"] == (2 if hardwall and L == 2*N else 1)
    if hardwall:
        np.testing.assert_allclose(P[np.ix_(mask, mask)], transitions.dense(),
                                   atol=1e-11, rtol=0.)
        assert np.max(abs(P[np.ix_(~mask, mask)])) == 0.
    return ev, chi, report


def compute(device):
    OUT.mkdir(parents=True, exist_ok=True)
    compute_zero_flux(SIZES, OUT, device)
    arrays, reports = {}, {}
    for L, N in SIZES:
        tag = f"L{L}_N{N}"
        basis = make_basis(L, N)
        rec = recurrent_transitions(recurrent_basis(L, N))
        analytic = closed_spectrum(L, N)
        reference = eigvals(rec.dense())
        a, b = linear_sum_assignment(abs(analytic[:, None] - reference[None, :]))
        np.testing.assert_allclose(analytic[a], reference[b], rtol=0., atol=1e-10)
        arrays[f"{tag}_analytic_rec"] = analytic
        for barrier in ("hardwall", "V20"):
            key = f"{tag}_{barrier}"
            ev, chi, reports[key] = read_zero(OUT / f"{key}.npz", basis,
                                              barrier == "hardwall", rec)
            arrays[f"{key}_evals"], arrays[f"{key}_chi_rec"] = ev, chi
        scan = scan_flux_spectrum(L, N, OUT / f"{tag}_hardwall.npz",
                                  OUT / f"{tag}_hardwall_nphi32.npz", nphi=32,
                                  device=device, split_wall_blocks=SPLIT_WALL_BLOCKS[L, N])
        phi, values = scan["phi"], scan["evals"]
        np.testing.assert_allclose(phi, np.linspace(0., 2*np.pi, 33), rtol=0., atol=1e-14)
        assert values.shape == (33, basis.D) and np.isfinite(values).all()
        assert scan["diagnostics"]["all_checks_passed"] and abs(values).max() < 1+1e-9
        # The closed-sector eigenvalues must occur in the full spectrum, with multiplicity.
        max_error = 0.
        for angle, full in zip(phi, values):
            closed = eigvals(rec.dense(float(angle)))
            distance = abs(closed[:, None] - full[None, :])
            a, b = linear_sum_assignment(distance)
            max_error = max(max_error, float(distance[a, b].max()))
        assert max_error < 1e-8, (tag, max_error)
        arrays["phi"], arrays[f"{tag}_flux_evals"] = phi, values
        reports[f"{tag}_flux"] = dict(scan["diagnostics"],
                                      max_closed_spectrum_error=max_error)
    with DATA.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f, **arrays)
    DATA.with_suffix(".tmp").replace(DATA)
    write_json(OUT / "comparison_validation.json", reports)


def load_plot_data(sizes=SIZES):
    cases, flux_cases = {}, {}
    with np.load(DATA) as data:
        for L, N in sizes:
            tag = f"L{L}_N{N}"
            for barrier in ("hardwall", "V20"):
                key = f"{tag}_{barrier}"
                cases[L, N, barrier] = dict(evals=data[f"{key}_evals"],
                    chi_rec=data[f"{key}_chi_rec"], analytic_rec=data[f"{tag}_analytic_rec"])
            flux_cases[L, N] = dict(phi=data["phi"], evals=data[f"{tag}_flux_evals"])
    return cases, flux_cases


def draw_comparison(sizes, cases, flux_cases, outdir):
    """Rows: zero-flux hard walls, hard-wall flux sweep, zero-flux V/J = 20."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as path_effects
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D
    from figure_style import FONT_RC, configure_plot_style, set_tick_label_font

    configure_plot_style()
    plt.rcParams.update({**FONT_RC, "font.size": 7, "axes.titlesize": 7.5,
                         "axes.labelsize": 8,
                         "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7})
    halo = [path_effects.Stroke(linewidth=2.2, foreground="white"), path_effects.Normal()]
    fig, axes = plt.subplots(3, 3, figsize=(7.15, 6.3), sharex=True, sharey=True)
    fig.subplots_adjust(left=.077, right=.895, top=.925, bottom=.115,
                        hspace=.27, wspace=.14)
    theta = np.linspace(0., 2*np.pi, 600)
    chi_norm, flux_norm = Normalize(0., 1.), Normalize(0., 2*np.pi)
    for row in range(3):
        for column, (L, N) in enumerate(sizes):
            ax = axes[row, column]
            ax.axhline(0, color=".88", lw=.4, zorder=0)
            ax.axvline(0, color=".88", lw=.4, zorder=0)
            ax.plot(np.cos(theta), np.sin(theta), color=".79", lw=.55, zorder=0)
            if row == 1:
                flux = flux_cases[(L, N)]
                values = flux["evals"].ravel()
                color = np.repeat(flux["phi"], flux["evals"].shape[1])
                # Shuffling avoids painting coincident spectra with only the
                # final flux color, while retaining every sampled eigenvalue.
                order = np.random.default_rng(SHUFFLE_SEEDS[L - 2*N]).permutation(len(values))
                points = ax.scatter(values.real[order], values.imag[order],
                                    c=color[order], cmap="hsv", norm=flux_norm,
                                    s=2.4, linewidths=0, alpha=.75,
                                    zorder=2, rasterized=True)
                assert points.cmap.name == "hsv"
                # Reference point of the full-channel windings.
                ax.plot(XI_PG, 0., marker="x", color="black", ms=5, mew=1.2,
                        path_effects=halo, zorder=5)
                ax.annotate(r"$\xi_{\mathrm{PG}}$", xy=(XI_PG, 0.), xytext=(-.47, -.70),
                            fontsize=8, ha="center", va="center", zorder=5,
                            arrowprops={"arrowstyle": "-", "lw": .6, "color": "black",
                                        "shrinkA": 1.5, "shrinkB": 3.5,
                                        "path_effects": halo})
                title = r"$V/J\to\infty$, flux sweep"
            else:
                barrier = "hardwall" if row == 0 else "V20"
                data = cases[(L, N, barrier)]
                values, color = data["evals"], data["chi_rec"]
                order = np.argsort(color)
                ax.scatter(values.real[order], values.imag[order], c=color[order],
                           cmap="viridis", norm=chi_norm, s=8, linewidths=0,
                           alpha=.90, zorder=2, rasterized=True)
                if L % 2:
                    circle = np.cos(1.)**2 + np.sin(1.)**2 * np.exp(1j*theta)
                    ax.plot(circle.real, circle.imag, color="#d35400", lw=.6,
                            alpha=.65, zorder=1)
                analytic = data["analytic_rec"]
                ax.scatter(analytic.real, analytic.imag, s=24, facecolors="none",
                           edgecolors="#d35400", linewidths=.7, zorder=3)
                title = (r"$V/J\to\infty$, $\phi=0$" if row == 0
                         else r"$V/J=20$, $\phi=0$")
            ax.set(xlim=(-.57, 1.08), ylim=(-.82, .82), aspect="equal")
            ax.set_xticks([-.5, 0., .5, 1.])
            ax.set_yticks([-.5, 0., .5])
            ax.set_title(f"({chr(97 + row*3 + column)})  " + title, pad=5)
            if column == 0:
                ax.set_ylabel(r"$\mathrm{Im}\,\lambda$")
            if row == 2:
                ax.set_xlabel(r"$\mathrm{Re}\,\lambda$")
    fig.canvas.draw()
    for column, (L, N) in enumerate(sizes):
        bounds = axes[0, column].get_position()
        fig.text((bounds.x0 + bounds.x1)/2, .973, rf"$L={L},\ N={N}$",
                 ha="center", va="top", fontsize=9)
    for row in range(3):
        bounds = axes[row, -1].get_position()
        cax = fig.add_axes([.915, bounds.y0 + .025, .013, bounds.height - .05])
        is_flux = row == 1
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=flux_norm if is_flux else chi_norm,
                                               cmap="hsv" if is_flux else "viridis"),
                          cax=cax, ticks=[0, np.pi, 2*np.pi] if is_flux else [0, .5, 1])
        if is_flux:
            cb.ax.set_yticklabels(["0", "π", "2π"])
        cb.set_label(r"$\phi$" if is_flux else r"$\chi_{\mathcal{R}}$", labelpad=3)
        cb.ax.tick_params(length=2, labelsize=7)
    handles = [
        Line2D([], [], color="#31688e", marker="o", ls="none", ms=3,
               label=r"Full $T_N$: all eigenvalues"),
        Line2D([], [], color="#d35400", marker="o", mfc="none", ls="none", ms=4.5,
               mew=.8, label=r"Hard-wall $T_{\mathcal{R}}(0)$"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .006),
               ncols=2, frameon=False)
    set_tick_label_font(fig)
    outdir.mkdir(exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(outdir / f"half_filled_comparison.{extension}", dpi=320,
                    bbox_inches="tight", pad_inches=.025)
    plt.close(fig)
    print(f"Saved {outdir / 'half_filled_comparison'}.pdf and .png", flush=True)


def plot():
    cases, flux_cases = load_plot_data()
    draw_comparison(SIZES, cases, flux_cases, FIGURES)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--device", default="cuda",
                        help='torch device of the computation: "cuda" (default) or "cpu"')
    args = parser.parse_args()
    if not args.plot_only:
        compute(args.device)
    plot()
