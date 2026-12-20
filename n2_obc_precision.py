#!/usr/bin/env python3
r"""Arbitrary-precision check of the two-particle open-boundary spectra.

The open-boundary eigenvalues of n2_finite_barrier.py and the profiles of
n2_skin.py come from a multiprecision eigensolver applied to a matrix
whose entries are double-precision numbers.  The open-boundary matrix is
strongly nonnormal, so here the whole calculation is repeated in arbitrary
precision for L = 15 and V/J = 1000:

  one-body propagator u_m = exp(-i h_m tau)   (mpmath, 'dps' digits)
  T[n,m] = |u_m[a,i] u_m[b,j] - u_m[a,j] u_m[b,i]|^2,  m=(i,j), n=(a,b)
  eigenvalues by Hessenberg + shifted QR at the same precision.

Tasks (--task):
  precision  s = 0, 1, 2 at dps = 50, 100, 200, compared with each other
             and with the matrix and eigenvalues saved by
             n2_finite_barrier.py
  condition  eigenvalue condition numbers for s = 0, 1, 2
  profiles   site profiles of all right eigenvectors for s = 1 at
             dps = 50, 100, 200, compared with those saved by n2_skin.py

Outputs:
    data/n2_obc_precision.json, data/n2_obc_precision.npz
    data/n2_obc_condition.json
    data/n2_obc_profiles.json

Run n2_finite_barrier.py before the task ``precision`` and n2_skin.py
before the task ``profiles``.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

import mpmath as mp
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
L, V = 15, 1000
S = (0, 1, 2)


def barriers(s, i, j, L):
    sites = {i - 1} if j - i <= s else {i - 1, j - 1}
    return sorted(b for b in sites if 1 <= b <= L)


def propagator(L, walls, V, tau, cache):
    key = tuple(walls)
    if key in cache:
        return cache[key]
    h = mp.zeros(L)
    for x in range(1, L):
        h[x - 1, x] = h[x, x - 1] = mp.mpf(1)
    for b in walls:
        h[b - 1, b - 1] = mp.mpf(V)
    e, q = mp.eigsy(h)
    phase = [mp.expj(-e[k] * tau) for k in range(L)]
    u = [[mp.fsum(q[a, k] * q[b, k] * phase[k] for k in range(L))
          for b in range(L)] for a in range(L)]
    cache[key] = u
    return u


def transition_matrix(s, L, V, tau, dps):
    """Real D x D matrix (list of rows), J = 1, entries good to ~dps digits."""
    with mp.workdps(dps + 25):
        tau = mp.mpf(tau)
        V = mp.mpf(V)
        basis = list(combinations(range(1, L + 1), 2))
        T = [[None] * len(basis) for _ in basis]
        cache = {}
        for m, (i, j) in enumerate(basis):
            u = propagator(L, barriers(s, i, j, L), V, tau, cache)
            for n, (a, b) in enumerate(basis):
                amp = u[a-1][i-1] * u[b-1][j-1] - u[a-1][j-1] * u[b-1][i-1]
                T[n][m] = amp.real ** 2 + amp.imag ** 2
        column_error = max(abs(mp.fsum(row[m] for row in T) - 1) for m in range(len(basis)))
    return T, float(column_error)


def eigenvalues(T, dps):
    with mp.workdps(dps):
        return mp.eig(mp.matrix(T), left=False, right=False)


def summarize(E, tol):
    im = [abs(mp.im(z)) for z in E]
    return {"max_abs_im": float(max(im)), "n_complex": int(sum(x > tol for x in im)),
            "largest_im_treated_as_real": float(max([x for x in im if x <= tol], default=0)),
            "smallest_im_treated_as_complex": float(min([x for x in im if x > tol], default=0))}


def match(a, b):
    from scipy.optimize import linear_sum_assignment
    d = abs(np.asarray(a)[:, None] - np.asarray(b)[None, :])
    r, c = linear_sum_assignment(d)
    return float(d[r, c].max())


def to_complex(E):
    return np.array([complex(z) for z in E])


def job_spectrum(p):
    s, L, V, dps = p
    start = time.perf_counter()
    T, column_error = transition_matrix(s, L, V, 1, dps)
    E = eigenvalues(T, dps)
    tol = mp.mpf(10) ** (-dps // 5)
    rec = {"s": s, "L": L, "V": V, "dps": dps, "D": len(T), "column_sum_error": column_error,
           "tol": float(tol), **summarize(E, tol)}
    double = np.array([[float(x) for x in row] for row in T])
    ed = np.linalg.eigvals(double)
    rec["double_eig_max_abs_im"] = float(abs(ed.imag).max())
    rec["double_eig_error"] = match(ed, to_complex(E))
    rec["seconds"] = time.perf_counter() - start
    return rec, to_complex(E), double


def job_condition(p):
    s, L, V, dps = p
    T, _ = transition_matrix(s, L, V, 1, dps)
    with mp.workdps(dps):
        M = mp.matrix(T)
        E, EL, ER = mp.eig(M, left=True, right=True)
        n = M.rows
        kappa, residual = [], mp.mpf(0)
        for k in range(n):
            r = [ER[a, k] for a in range(n)]
            l = [EL[k, a] for a in range(n)]     # row vector: l T = lambda l
            nr = mp.sqrt(mp.fsum(abs(x)**2 for x in r))
            nl = mp.sqrt(mp.fsum(abs(x)**2 for x in l))
            kappa.append(nr * nl / abs(mp.fsum(x * y for x, y in zip(l, r))))
            res = mp.sqrt(mp.fsum(abs(mp.fsum(T[a][b] * r[b] for b in range(n)) - E[k]*r[a])**2
                                  for a in range(n))) / nr
            residual = max(residual, res)
        im = [abs(mp.im(z)) for z in E]
        bound = [k * residual for k in kappa]
        tol = mp.mpf(10) ** (-dps // 5)
        cplx = [k for k in range(n) if im[k] > tol]
        return {"s": s, "L": L, "V": V, "dps": dps,
                "log10_kappa_max": float(mp.log10(max(kappa))),
                "log10_kappa_median": float(mp.log10(sorted(kappa)[n // 2])),
                "log10_kappa_of_max_im": float(mp.log10(kappa[max(range(n), key=lambda k: im[k])])),
                "log10_max_residual": float(mp.log10(residual)),
                "n_complex": len(cplx),
                "log10_worst_error_over_im": float(max([mp.log10(bound[k] / im[k]) for k in cplx],
                                                       default=mp.mpf("-inf")))}


def job_profiles(p):
    """Eigenvalues and normalized site profiles of all right eigenvectors."""
    s, L, V, dps = p
    T, _ = transition_matrix(s, L, V, 1, dps)
    with mp.workdps(dps):
        E, ER = mp.eig(mp.matrix(T), left=False, right=True)
        basis = list(combinations(range(1, L + 1), 2))
        density = np.zeros((L, len(basis)))
        for k in range(len(basis)):
            w = [abs(ER[n, k]) ** 2 for n in range(len(basis))]
            total = mp.fsum(w)
            for n, (a, b) in enumerate(basis):
                density[a-1, k] += float(w[n] / total)
                density[b-1, k] += float(w[n] / total)
    return dps, to_complex(E), density


def run_precision(pool):
    records = []
    arrays = {}
    jobs = [(s, L, V, d) for d in (200, 100, 50) for s in S]
    for rec, E, T in pool.imap_unordered(job_spectrum, jobs):
        arrays[f"E_s{rec['s']}_dps{rec['dps']}"] = E
        saved = np.load(DATA / f"n2_finite_s{rec['s']}_data.npz")
        assert int(saved["L"]) == L and float(saved["V"] / saved["J"]) == V
        rec["saved_matrix_max_abs_error"] = float(abs(saved["obc_matrix"] - T).max())
        rec["saved_obc_eigenvalue_max_error"] = match(saved["obc_eigenvalues"], E)
        rec["saved_max_abs_im"] = float(abs(saved["obc_eigenvalues"].imag).max())
        records.append(rec)
        print(json.dumps(rec), flush=True)
    for s in S:
        ref = arrays[f"E_s{s}_dps200"]
        for d in (50, 100):
            rec = {"s": s, "V": V, "compare": [d, 200],
                   "max_eigenvalue_difference": match(arrays[f"E_s{s}_dps{d}"], ref)}
            records.append(rec)
            print(json.dumps(rec), flush=True)
    (DATA / "n2_obc_precision.json").write_text(json.dumps(records, indent=1) + "\n")
    np.savez_compressed(DATA / "n2_obc_precision.npz", **arrays)


def run_condition(pool):
    records = []
    for rec in pool.imap_unordered(job_condition, [(s, L, V, 150) for s in S]):
        records.append(rec)
        print(json.dumps(rec), flush=True)
    (DATA / "n2_obc_condition.json").write_text(json.dumps(records, indent=1) + "\n")


def run_profiles(pool):
    from scipy.optimize import linear_sum_assignment
    saved = np.load(DATA / "n2_skin_effect_data.npz")
    assert int(saved["s"]) == 1 and int(saved["L"]) == L
    assert float(saved["V"] / saved["J"]) == V
    runs = {d: (E, n) for d, E, n in pool.imap_unordered(job_profiles, [(1, L, V, d) for d in (200, 100, 50)])}
    runs["saved"] = (saved["obc_eigenvalues"], saved["obc_right_densities"])
    records = []
    for a in (50, 100, "saved"):
        (Ea, na), (Eb, nb) = runs[a], runs[200]
        r, c = linear_sum_assignment(abs(Ea[:, None] - Eb[None, :]))
        records.append({"s": 1, "L": L, "V": V, "compare": [a, 200],
                        "max_eigenvalue_difference": float(abs(Ea[r] - Eb[c]).max()),
                        "max_profile_difference": float(abs(na[:, r] - nb[:, c]).max()),
                        "minimum_eigenvalue_separation": float(np.sort(abs(Eb[:, None] - Eb[None, :]) + 9*np.eye(len(Eb)), None)[0])})
        print(json.dumps(records[-1]), flush=True)
    (DATA / "n2_obc_profiles.json").write_text(json.dumps(records, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=("all", "precision", "condition", "profiles"), default="all")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    DATA.mkdir(exist_ok=True)
    tasks = {"precision": run_precision, "condition": run_condition, "profiles": run_profiles}
    with Pool(a.workers) as pool:
        for name, run in tasks.items():
            if a.task in ("all", name):
                run(pool)


if __name__ == "__main__":
    main()
