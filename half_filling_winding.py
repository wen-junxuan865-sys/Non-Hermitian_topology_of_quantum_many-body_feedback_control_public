#!/usr/bin/env python3
r"""Full-channel flux windings near half filling in the hard-wall limit.

The configuration matrix

    T_N(phi)[n,m] = <n|U_m(phi)|m> <n|U_m(0)|m>^*

on a ring (J tau = 1, rightward hop exp(+i phi/L)) is built directly from
the one-body propagators with Slater determinants, independently of
half_filling_core.py.  Hard walls remove every hop that involves a barrier
site.

For (L, N) = (12, 6), (13, 6) and (14, 6) and xi = -0.2 the script records
  W             winding of det[T_N(phi) - xi] from slogdet on the flux mesh
  W_half_mesh   the same winding on every second flux of the mesh
  gap           min over the mesh of sigma_min[T_N(phi) - xi]

Output:
    data/half_filling_winding.json
"""
from __future__ import annotations

import argparse
import json
import os
import warnings
from functools import lru_cache
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import scipy.linalg as la

ROOT = Path(__file__).resolve().parent
XI = -0.2
CASES = [(12, 6), (13, 6), (14, 6)]


@lru_cache(maxsize=8)
def basis(L, N):
    states = np.array(list(combinations(range(L), N)))
    index = {tuple(s): i for i, s in enumerate(states)}
    shift = np.array([index[tuple(sorted((s + 1) % L))] for s in states])
    return states, shift


def barriers(state, L):
    occupied = set(state.tolist())
    return [j for j in range(L) if j not in occupied and (j + 1) % L in occupied]


def one_body(state, L, phi):
    walls = barriers(state, L)
    h = np.zeros((L, L), complex)
    for j in range(L):
        k = (j + 1) % L
        if not (j in walls or k in walls):
            h[k, j] += np.exp(1j * phi / L)
            h[j, k] += np.exp(-1j * phi / L)
    e, q = la.eigh(h)
    return (q * np.exp(-1j * e)) @ q.conj().T


def matrix(L, N, phi):
    states, shift = basis(L, N)
    D = len(states)
    T = np.full((D, D), np.nan, complex)
    done = np.zeros(D, bool)
    for m in range(D):
        if done[m]:
            continue
        amp = [np.linalg.det(one_body(states[m], L, f)[states[:, :, None], states[m][None, None, :]])
               for f in (phi, 0.0)]
        column = amp[0] * amp[1].conj()
        rows, c = np.arange(D), m
        while not done[c]:               # translate initial and final states together
            T[rows, c] = column
            done[c] = True
            rows, c = shift[rows], shift[c]
    return T


def sigma_min(A):
    if len(A) <= 1000:
        return float(la.svdvals(A)[-1])
    lu = la.lu_factor(A)
    v = np.random.default_rng(0).normal(size=len(A)) + 0j
    old = 0.0
    for _ in range(500):
        v = la.lu_solve(lu, la.lu_solve(lu, v), trans=2)
        new = np.linalg.norm(v)
        v /= new
        if abs(new - old) < 1e-10 * new:
            break
        old = new
    return float(new ** -0.5)


def job(p):
    case, phi = p
    L, N = CASES[case]
    T = matrix(L, N, phi)
    A = T - XI * np.eye(len(T))
    # Some LAPACK builds leave floating-point flags set despite returning a
    # finite factorization; invalid outputs are rejected explicitly.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sign, logabs = np.linalg.slogdet(A)
    assert abs(sign) > 0.99 and np.isfinite(logabs)
    out = {"case": case, "phi": phi, "sign": complex(sign), "logabs": float(logabs), "gap": sigma_min(A)}
    if phi == 0:
        out["column_error"] = float(abs(T.sum(0) - 1).max())
    return out


def winding(signs):
    step = np.angle(signs[1:] / signs[:-1])
    return float(step.sum() / (2 * np.pi)), float(abs(step).max())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--nphi", type=int, default=256, help="number of flux intervals (even)")
    ap.add_argument("--output", type=Path, default=ROOT / "data/half_filling_winding.json")
    a = ap.parse_args()
    phis = 2 * np.pi * np.arange(a.nphi + 1) / a.nphi
    jobs = [(c, f) for c in range(len(CASES)) for f in phis]
    data = {}
    with Pool(a.workers) as pool:
        for r in pool.imap_unordered(job, jobs):
            data[r["case"], r["phi"]] = r
    records = []
    for c, (L, N) in enumerate(CASES):
        rows = [data[c, f] for f in phis]
        signs = np.array([r["sign"] for r in rows])
        W, step = winding(signs)
        rec = {"L": L, "N": N, "xi": XI, "V": "inf", "nphi": a.nphi,
               "W": W, "max_phase_step": step, "W_half_mesh": winding(signs[::2])[0],
               "gap": min(r["gap"] for r in rows),
               "endpoint_error": abs(signs[-1] - signs[0]),
               "column_error": rows[0]["column_error"]}
        records.append(rec)
        print(json.dumps(rec), flush=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(records, indent=1) + "\n")


if __name__ == "__main__":
    main()
