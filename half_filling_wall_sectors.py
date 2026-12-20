#!/usr/bin/env python3
"""Hard-wall spectra of the three highest wall-count sectors near half filling.

With hard walls the number M of barriers never decreases, so T_N(phi) is
block triangular in M and its spectrum is the union of the spectra of the
diagonal blocks. For (L, N) = (20, 10), (21, 10), (22, 10), (22, 11),
(23, 11) and (24, 11) at J tau = 1, the blocks M = N, N-1, N-2 are built in
the basis of translation orbits and diagonalized momentum by momentum at
33 fluxes, 0 <= phi <= 2 pi, with PyTorch in complex128 on ``--device``
(default "cuda"). Selected columns are checked against an independent
Slater-determinant calculation on the full ring.

Outputs:
    data/hardwall_top3_L20_L24.npz
    figures/hardwall_top3_L20_L24.pdf   page 1: zero flux; page 2: flux cycle

``--plot-only`` redraws the figure from the saved spectra.
"""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
from itertools import combinations, product
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

import numpy as np
from scipy.linalg import expm
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from half_filling_checks import sampled_slater_amplitudes
from half_filling_two_hole import two_hole_spectrum


ROOT = Path(__file__).resolve().parent
CASES = [(20, 10), (21, 10), (22, 10), (22, 11), (23, 11), (24, 11)]
PHI = np.linspace(0., 2 * np.pi, 33)
DATA = ROOT / "data/hardwall_top3_L20_L24.npz"
FIGURE = ROOT / "figures/hardwall_top3_L20_L24.pdf"


def dimension(L, N, M):
    return L * math.comb(N - 1, M - 1) * math.comb(L - N - 1, M - 1) // M


def compositions(total, parts):
    for dividers in combinations(range(1, total), parts - 1):
        boundaries = (0, *dividers, total)
        yield tuple(b - a for a, b in zip(boundaries, boundaries[1:]))


def wall_orbits(L, N, M):
    # Anchor one occupied cluster at zero, then identify all its translations.
    lookup = {}
    intervals, lengths, words = [], [], []
    full_mask = (1 << L) - 1
    all_gaps = list(compositions(L - N, M))
    for runs in compositions(N, M):
        word = min(runs[i:] + runs[:i] for i in range(M))
        for gaps in all_gaps:
            start = mask = 0
            segments = []
            for n, h in zip(runs, gaps):
                occupied = ((1 << n) - 1) << start
                mask |= occupied
                segments.append((occupied, n, h))
                start += n + h
            if mask in lookup:
                continue
            a = len(intervals)
            translated, period = mask, 0
            while translated not in lookup:
                lookup[translated] = (a, period)
                translated = ((translated << 1) & full_mask) | (translated >> (L - 1))
                period += 1
            assert translated == mask
            intervals.append(segments)
            lengths.append(period)
            words.append(word)
    assert len(lookup) == sum(lengths) == dimension(L, N, M)
    return lookup, intervals, np.asarray(lengths), words


def wall_transitions(lookup, intervals):
    # Each open interval conserves particle number. Remaining at M walls
    # requires its n particles to finish in one contiguous cluster.
    kernels = {}
    source, target, translation, displacement, weight = [], [], [], [], []
    for a, segments in enumerate(intervals):
        for _, n, h in segments:
            if (n, h) not in kernels:
                hopping = np.ones(n + h - 2)
                u = expm(-1j * (np.diag(hopping, 1) + np.diag(hopping, -1)))
                kernels[n, h] = [abs(np.linalg.det(u[s:s+n, :n]))**2 for s in range(h)]
        for shifts in product(*(range(h) for _, _, h in segments)):
            out = sum(mask << s for s, (mask, _, _) in zip(shifts, segments))
            b, t = lookup[out]
            source.append(a)
            target.append(b)
            translation.append(t)
            displacement.append(sum(n*s for s, (_, n, _) in zip(shifts, segments)))
            weight.append(math.prod(kernels[n, h][s] for s, (_, n, h) in zip(shifts, segments)))
    return tuple(map(np.asarray, (source, target, translation, displacement, weight)))


def check_transitions(L, N, M, lookup, lengths, words, edges):
    source, target, shift, disp, weight = edges
    assert all(words[a] == words[b] for a, b in zip(source, target))
    column_sums = np.bincount(source, weights=weight, minlength=len(lengths))
    assert weight.min() >= 0 and column_sums.max() < 1 + 1e-11
    if M == N:
        np.testing.assert_allclose(column_sums, 1., atol=1e-12, rtol=0.)
    site_sums = np.zeros(len(lengths), dtype=int)
    row = {}
    occupations = []
    for mask, (a, t) in lookup.items():
        sites = tuple(j for j in range(L) if mask & (1 << j))
        row[a, t] = len(occupations)
        occupations.append(sites)
        if t == 0:
            site_sums[a] = sum(sites)
    # This congruence gives F(2*pi) = G F(0) G^dagger, entry by entry.
    assert np.all((disp - site_sums[target] - N*shift + site_sums[source]) % L == 0)

    # An independent full-ring Slater calculation checks all target rows for
    # selected source columns, with at least one source per cyclic cluster word.
    first_of_word = {}
    for a, word in enumerate(words):
        first_of_word.setdefault(word, a)
    reps = sorted(set(first_of_word.values()) | {len(lengths)//2, len(lengths)-1})
    columns = [row[a, 0] for a in reps]
    probe = .73
    tilted = sampled_slater_amplitudes(occupations, L, columns, hardwall=True, phi=probe)
    zero = sampled_slater_amplitudes(occupations, L, columns, hardwall=True)
    reference = tilted * zero.conj()
    observed = np.zeros_like(reference)
    for i, a in enumerate(reps):
        chosen = source == a
        rows = [row[b, t] for b, t in zip(target[chosen], shift[chosen])]
        np.add.at(observed[:, i], rows, weight[chosen] * np.exp(1j*probe*disp[chosen]/L))
    error = float(abs(reference - observed).max())
    if error > 1e-11:
        raise ArithmeticError(f"L={L} N={N} M={M}: Slater column error {error}")
    return dict(columns_checked=len(columns), direct_slater_max_error=error)


@dataclass
class FourierGroup:
    momenta: list
    active: tuple
    indices: object
    amplitudes: object
    displacements: object

    def matrices(self, phi):
        import torch
        d = len(self.active)
        out = torch.zeros(len(self.momenta) * d*d, dtype=torch.complex128,
                          device=self.amplitudes.device)
        values = self.amplitudes * torch.exp(1j*phi*self.displacements)
        out.index_add_(0, self.indices, values.ravel())
        return out.reshape(len(self.momenta), d, d)


def fourier_groups(L, lengths, words, edges, device):
    import torch
    source, target, shift, disp, weight = edges
    orbits_by_word = defaultdict(list)
    for a, word in enumerate(words):
        orbits_by_word[word].append(a)
    groups = []
    for indices in orbits_by_word.values():
        orbits = np.array(indices)
        momenta = defaultdict(list)
        for k in range(L):
            active = tuple(orbits[k * lengths[orbits] % L == 0])
            if active:
                momenta[active].append(k)
        for active, ks in momenta.items():
            d = len(active)
            remap = np.full(len(lengths), -1, dtype=int)
            remap[list(active)] = np.arange(d)
            keep = (remap[source] >= 0) & (remap[target] >= 0)
            a, b = source[keep], target[keep]
            entry = (d * remap[b] + remap[a])[None, :] + np.arange(len(ks))[:, None] * d*d
            angle = 2j*np.pi*np.asarray(ks)[:, None]*shift[keep][None, :] / L
            amp = (weight[keep] * np.sqrt(lengths[a] / lengths[b])) * np.exp(angle)
            groups.append(FourierGroup(ks, active, torch.as_tensor(entry.ravel(), device=device),
                          torch.as_tensor(amp, device=device),
                          torch.as_tensor(disp[keep]/L, device=device)))
    assert sum(len(g.momenta)*len(g.active) for g in groups) == sum(lengths)
    return groups


def check_fourier_projection(device):
    from half_filling_core import make_basis, build_matrix
    maximum = 0.
    # Also exercise short-period orbits and the two possible cyclic words
    # with two excess particles. Q is built explicitly in the full basis.
    for L, N in [(8, 4), (9, 4)]:
        basis = make_basis(L, N)
        phi = .73
        full = build_matrix(basis, hardwall=True, phi=phi).matrix
        for M in range(N-2, N+1):
            lookup, intervals, lengths, words = wall_orbits(L, N, M)
            groups = fourier_groups(L, lengths, words, wall_transitions(lookup, intervals), device)
            for group in groups:
                col = {a: j for j, a in enumerate(group.active)}
                for k, block in zip(group.momenta, group.matrices(phi).cpu().numpy()):
                    q = np.zeros((basis.D, len(col)), dtype=complex)
                    for i, mask in enumerate(basis.masks):
                        loc = lookup.get(int(mask))
                        if loc is not None and loc[0] in col:
                            a, t = loc
                            q[i, col[a]] = np.exp(-2j*np.pi*k*t/L) / np.sqrt(lengths[a])
                    maximum = max(maximum, float(abs(q.conj().T @ full @ q - block).max()))
    if maximum > 1e-11:
        raise ArithmeticError(f"Explicit Fourier projection error {maximum}")
    return maximum


def check_highest_sector(L, N, values):
    max_error = 0.
    for phi, observed in zip(PHI, values):
        if L == 2*N:
            reference = np.ones(2)
        elif L == 2*N+1:
            reference = np.cos(1.)**2 + np.sin(1.)**2 * np.exp(1j*(2*np.pi*np.arange(L)+phi)/L)
        else:
            reference = two_hole_spectrum(L, phi=phi)
        dist = abs(reference[:, None] - observed[None, :])
        i, j = linear_sum_assignment(dist)
        max_error = max(max_error, float(dist[i, j].max()))
    if max_error > 1e-9:
        raise ArithmeticError(f"Independent M=N spectrum error {max_error}")
    return max_error


def compute_sector(L, N, M, device):
    import torch
    started = time.perf_counter()
    lookup, intervals, lengths, words = wall_orbits(L, N, M)
    edges = wall_transitions(lookup, intervals)
    checks = check_transitions(L, N, M, lookup, lengths, words, edges)
    groups = fourier_groups(L, lengths, words, edges, device)
    size = dimension(L, N, M)
    values = np.empty((len(PHI), size), dtype=np.complex128)
    trace_error = torch.zeros((), dtype=torch.float64, device=device)
    for i, phi in enumerate(PHI):
        pieces = []
        for group in groups:
            blocks = group.matrices(float(phi))
            d = len(group.active)
            ev = blocks[:, 0, :] if d == 1 else torch.linalg.eigvals(blocks)
            error = (ev.sum(-1) - blocks.diagonal(dim1=-2, dim2=-1).sum(-1)).abs().max()/d
            trace_error = torch.maximum(trace_error, error)
            pieces.append(ev.reshape(-1))
        values[i] = torch.cat(pieces).cpu().numpy()
    assert np.isfinite(values).all() and abs(values).max() < 1+1e-9
    checks["max_trace_error_per_dimension"] = trace_error.item()
    assert checks["max_trace_error_per_dimension"] < 1e-10
    if M == N:
        checks["analytic_highest_sector_max_error"] = check_highest_sector(L, N, values)
    ends = [np.column_stack((v.real, v.imag)) for v in values[[0, -1]]]
    checks["endpoint_symmetric_nearest_distance"] = float(max(
        cKDTree(a).query(b)[0].max() for a, b in (ends, ends[::-1])))
    checks.update(L=L, N=N, M=M, dimension=size, cyclic_cluster_words=len(set(words)),
                  largest_fourier_block=max(len(g.active) for g in groups),
                  seconds=time.perf_counter()-started)
    return values, checks


def save_npz(path, **data):
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as f:
        name = Path(f.name)
    try:
        np.savez_compressed(name, **data)
        name.replace(path)
    finally:
        name.unlink(missing_ok=True)


def compute(work, device, cases=CASES, output=DATA):
    import torch
    if torch.device(device).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; choose the device explicitly.")
    work.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Checkpoints of finished sectors are tied to this version of the script.
    stamp = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    meta = dict(J=1., tau=1., boundary="PBC", hardwall=True, phi_samples=len(PHI),
                device=device, torch=str(torch.__version__),
                gpu=torch.cuda.get_device_name(device) if torch.device(device).type == "cuda" else None,
                full_projection_max_error=check_fourier_projection(device),
                sectors={})
    print("Direct Fourier projection check", meta["full_projection_max_error"], flush=True)
    arrays = {"phi": PHI}
    for L, N in cases:
        for M in range(N, N-3, -1):
            key = f"L{L}_N{N}_M{M}"
            checkpoint = work / f"{key}-{stamp[:12]}.npz"
            if checkpoint.is_file():
                with np.load(checkpoint) as data:
                    values = data["evals"]
                    checks = json.loads(str(data["validation"]))
            else:
                print("Computing", key, flush=True)
                values, checks = compute_sector(L, N, M, device)
                save_npz(checkpoint, evals=values, validation=json.dumps(checks))
            assert values.shape == (len(PHI), dimension(L, N, M))
            arrays[key], meta["sectors"][key] = values, checks
            print(f"{key}: {checks['dimension']} eigenvalues/flux, {checks['seconds']:.2f} s", flush=True)
    save_npz(output, **arrays, metadata=json.dumps(meta))


def plot(cases=CASES, figure=FIGURE, *, archives=(DATA,)):
    figure.parent.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.lines import Line2D

    spectra = {}
    for path in archives:
        with np.load(path) as archive:
            np.testing.assert_array_equal(archive["phi"], PHI)
            for L, N in cases:
                if f"L{L}_N{N}_M{N}" in archive:
                    spectra[L, N] = [archive[f"L{L}_N{N}_M{N-r}"] for r in range(3)]
    if missing := set(cases) - spectra.keys():
        raise ValueError(f"Missing wall-sector spectra for {sorted(missing)}")
    all_sectors = [v for sectors in spectra.values() for v in sectors]
    for (L, N), sectors in spectra.items():
        for r, v in enumerate(sectors):
            assert v.shape == (len(PHI), dimension(L, N, N-r)) and np.isfinite(v).all()
    xmin = min(-.57, min(v.real.min() for v in all_sectors) - .045)
    xmax = max(1.075, max(v.real.max() for v in all_sectors) + .045)
    ymax = max(.82, max(abs(v.imag).max() for v in all_sectors) + .045)
    plt.rcParams.update({"font.family":"DejaVu Sans", "mathtext.fontset":"stix",
                         "axes.spines.top":False, "axes.spines.right":False,
                         "axes.linewidth":.65, "font.size":9, "pdf.fonttype":42})
    colors = ["#C44E00", "#2067A0", "#399681"]
    theta = np.linspace(0, 2*np.pi, 601)
    handles = [Line2D([], [], linestyle="none", marker="o", markersize=6,
                      markerfacecolor="none" if r == 0 else colors[r],
                      markeredgecolor=colors[r], markeredgewidth=1.25 if r == 0 else 0,
                      label=label) for r, label in enumerate((r"$M=N$", r"$M=N-1$", r"$M=N-2$"))]
    temporary = figure.with_suffix(".tmp.pdf")
    with PdfPages(temporary, metadata={"Title":"Three highest wall-count sectors near half filling",
                                      "Subject":"Hard-wall spectra on periodic chains at J tau = 1"}) as pdf:
        for sweep in (False, True):
            fig, axes = plt.subplots(2, 3, figsize=(10.2, 7.25), sharex=True, sharey=True)
            fig.subplots_adjust(left=.085, right=.975, top=.82, bottom=.09, wspace=.18, hspace=.32)
            title = "Hard-wall spectra at zero flux" if not sweep else "Hard-wall spectra over one flux cycle"
            fig.text(.50, .958, title, ha="center", fontsize=17)
            condition = (r"$\phi=0$" if not sweep else r"33 equally spaced fluxes, $0\leq\phi\leq 2\pi$")
            fig.text(.50, .917, r"Periodic boundary conditions,  $J\tau=1$    |    " + condition,
                     ha="center", fontsize=10)
            fig.legend(handles=handles, loc="center", bbox_to_anchor=(.50, .872),
                       frameon=False, ncol=3, columnspacing=2.3, handletextpad=.45)
            for i, ((L, N), ax) in enumerate(zip(cases, axes.flat)):
                ax.plot(np.cos(theta), np.sin(theta), color=".82", lw=.65, zorder=0)
                ax.axhline(0, color=".88", lw=.55, zorder=0)
                ax.axvline(0, color=".88", lw=.55, zorder=0)
                # Draw from lowest to highest wall count so the sparse top
                # sector, including coincident eigenvalues at 1, stays visible.
                for r in (2, 1, 0):
                    v = spectra[L, N][r]
                    z = v.ravel() if sweep else v[0]
                    if r == 0:
                        ax.scatter(z.real, z.imag, s=8 if sweep else 20, facecolors="none",
                                   edgecolors=colors[r], linewidths=.48 if sweep else .9,
                                   alpha=.86, rasterized=True)
                    else:
                        sz = (2.2 if r == 1 else 1.5) if sweep else (5.8 if r == 1 else 3.4)
                        ax.scatter(z.real, z.imag, s=sz, color=colors[r], linewidths=0,
                                   alpha=.86 if r == 1 else .70, rasterized=True)
                ax.set(xlim=(xmin, xmax), ylim=(-ymax, ymax), aspect="equal",
                       xticks=[-.5, 0, .5, 1.], yticks=[-.5, 0, .5])
                ax.set_title(rf"$L={L},\quad N={N}$", fontsize=12, pad=5)
                ax.tick_params(length=3.2, width=.65)
                if i >= 3:
                    ax.set_xlabel(r"$\mathrm{Re}\,\lambda$", fontsize=11)
                if i % 3 == 0:
                    ax.set_ylabel(r"$\mathrm{Im}\,\lambda$", fontsize=11)
            pdf.savefig(fig, dpi=320)
            plt.close(fig)
    temporary.replace(figure)
    print("Saved", figure, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--plot-only", action="store_true")
    modes.add_argument("--compute-only", action="store_true")
    parser.add_argument("--device", default="cuda",
                        help='torch device of the computation: "cuda" (default) or "cpu"')
    parser.add_argument("--work", type=Path, default=ROOT / "data/wall_sectors_work",
                        help="directory for checkpoints of finished sectors")
    args = parser.parse_args()
    if not args.plot_only:
        compute(args.work, args.device)
    if not args.compute_only:
        plot()
