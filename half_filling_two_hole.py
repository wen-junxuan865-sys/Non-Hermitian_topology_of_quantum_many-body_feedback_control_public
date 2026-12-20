"""Exact two-excess-hole reduction for hard walls, N=L/2-1.

The two 00 bonds have coordinates e=2x and o=2(x+d)+1 modulo L.
Fourier transformation in x reduces the backward transition operator to
L/2 tridiagonal matrices of dimension L/2. Their spectra also give the
forward operator spectrum. Right particle displacement carries exp(i phi/L).
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigvals


def _parameters(L, J, tau):
    if not isinstance(L, (int, np.integer)) or L < 4 or L % 2:
        raise ValueError("L must be an even integer >= 4.")
    if not np.isfinite([J, tau]).all():
        raise ValueError("J and tau must be finite.")
    theta = J * tau
    p, q = np.sin(theta)**2, np.cos(theta)**2
    cosine = np.cos(np.sqrt(2.) * theta)
    a, r, b = (1 + cosine)**2 / 4, (1 - cosine**2) / 2, (1 - cosine)**2 / 4
    return L // 2, p, q, a, r, b


def two_hole_blocks(L, *, J=1., tau=1., phi=0.):
    """Return the exact relative-coordinate backward blocks (no divisions).

    For ell=2 there is no interior row: both off-diagonal elements are C.
    This also handles revival times p*q*r=0 without singular formulas.
    """
    ell, p, q, a, r, b = _parameters(L, J, tau)
    if not np.isfinite(phi):
        raise ValueError("phi must be finite.")
    blocks = []
    for n in range(ell):
        zeta = np.exp(1j * (np.pi * n / ell + phi / L))
        A, D, B, C = a + b*zeta**2, q*q + p*p*zeta**2, p*q*zeta, r*zeta
        block = np.diag(np.full(ell, D, dtype=complex))
        block[0, 0] = block[-1, -1] = A
        for d in range(ell - 1):
            block[d, d+1] = C if d == 0 else B
            block[d+1, d] = C if d+1 == ell-1 else B
        blocks.append(block)
    return blocks


def two_hole_spectrum(L, *, J=1., tau=1., phi=0.):
    """All (L/2)**2 eigenvalues, including algebraic multiplicity."""
    return np.concatenate([eigvals(block) for block in
                           two_hole_blocks(L, J=J, tau=tau, phi=phi)])


def winding_roots(L, xi=-.2, *, J=1., tau=1.):
    """Roots u of P_ell(xi;u), with multiplicity; infinity at degree loss.

    In the ungauged relative basis H(u)=H0+u H1. Solving the generalized
    eigenproblem (xi I-H0)v=u H1 v gives these roots stably. If no root
    lies on |u|=1, the closed-sector winding is the number inside it.
    """
    ell, p, q, a, r, b = _parameters(L, J, tau)
    H0, H1 = np.diag(np.full(ell, q*q)), np.diag(np.full(ell, p*p))
    H0[0, 0] = H0[-1, -1] = a
    H1[0, 0] = H1[-1, -1] = b
    for d in range(ell-1):
        H1[d, d+1] = r if d == 0 else p*q
        H0[d+1, d] = r if d+1 == ell-1 else p*q
    return eigvals(xi*np.eye(ell) - H0, H1)
