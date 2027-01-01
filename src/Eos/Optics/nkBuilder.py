# -*- coding: utf-8 -*-
"""
Created on Thu Oct  1 15:43:45 2026

@author: adamalfieri
"""
import numpy as np
from scipy.special import expit, dawsn, erfcx
from pathlib import Path
import os

_ACOSH_SQRT2 = np.arccosh(np.sqrt(2.0))   # FWHM of sech^2 = 4*sigma*acosh(sqrt2)
_SLOPE = 1.0 / 58.0                       # Soufiani linear Sommerfeld ramp, slope/R*

# =============================================================================
# Helpers
# =============================================================================
def alpha2k(alpha, E): return alpha / (4.0 * np.pi) * 1.23984e-4/E

def _prep_direct(E, n_quad, **params):
    """
    Broadcast params to (N,1,1) [convolution] and (N,1) [direct]; E to
    (1,M,1)/(1,M); dimensionless quadrature nodes x in [-1, 1] to (1,1,Q).

    Used for the broadened square-root continua of alpha_continuum
    The convolution is done over the kernel offset u = E - E' (u = x * half-width,
    scaled per sample), so it is not truncated by the ends of the E grid.
    Returns E2, E3, x, p2, p3.
    """
    E = np.atleast_1d(np.asarray(E, float))
    p = {k: np.atleast_1d(np.asarray(v, float)) for k, v in params.items()}
    N = max(v.size for v in p.values())
    p = {k: np.broadcast_to(v, (N,)).copy() for k, v in p.items()}
    x = np.linspace(-1.0, 1.0, n_quad)
    p3 = {k: v[:, None, None] for k, v in p.items()}
    p2 = {k: v[:, None] for k, v in p.items()}
    return E[None, :], E[None, :, None], x[None, None, :], p2, p3

def _prep_alpha_ebf(E, n_max, **params):
    """Broadcast params to (N,1,1) [discrete] and (N,1) [continuum]; E to (1,M,1)/(1,M)."""
    E = np.atleast_1d(np.asarray(E, float))
    p = {k: np.atleast_1d(np.asarray(v, float)) for k, v in params.items()}
    N = max(v.size for v in p.values())
    p = {k: np.broadcast_to(v, (N,)).copy() for k, v in p.items()}
    n = np.arange(1, n_max + 1, dtype=float)
    p3 = {k: v[:, None, None] for k, v in p.items()}
    p2 = {k: v[:, None] for k, v in p.items()}
    return E[None, :], E[None, :, None], n[None, None, :], p2, p3

def _prep_indirect(E, **params):
    """
    Broadcast params to (N,1); E to (1,M). No third axis: the indirect edge is
    evaluated directly, with no sum or convolution. Returns E2, p2.
    """
    E = np.atleast_1d(np.asarray(E, float))
    p = {k: np.atleast_1d(np.asarray(v, float)) for k, v in params.items()}
    N = max(v.size for v in p.values())
    p = {k: np.broadcast_to(v, (N,)).copy() for k, v in p.items()}
    p2 = {k: v[:, None] for k, v in p.items()}
    return E[None, :], p2


# =============================================================================
# Generic models
# =============================================================================
def tail(E, Eg, gamma, theta): 
    return np.exp(-np.abs( (E-Eg) /gamma)**theta )

def gaussian(E, E0, A0, C0):
    return A0 * (np.exp(-((E - E0) / C0) ** 2) - np.exp(-((E + E0) / C0) ** 2))
        
def pole(E, E0, A):
    return A / (E0**2 - E**2)          # broadcasts: E (1,M), E0/A (N,1)

# =============================================================================
# Band edge models
# =============================================================================
def alpha_continuum(E, A, Eg, gamma, theta=2.0, n_quad=201, tol=1e-8):
    """
    Broadened 3D square-root absorption edge, vectorized over N samples
    A, Eg, gamma, theta : scalars or (N,) arrays
    Returns (N, M)
    """
    E2, E3, x, p2, p3 = _prep_direct(E, n_quad, A=A, Eg=Eg, g=gamma, th=theta)
    span = (-np.log(tol)) ** (1.0 / p3["th"])                      # (N,1,1)
    w = np.ones(n_quad)
    w[[0, -1]] = 0.5                                                # trapezoid weights
    K = w * np.exp(-np.abs(span * x) ** p3["th"])                   # (N,1,Q)
    K /= K.sum(axis=-1, keepdims=True)                              # discrete norm = 1
    d = E3 - p3["Eg"] - p3["g"] * span * x                          # (N,M,Q)
    return p2["A"] * (K * np.sqrt(np.clip(d, 0.0, None))).sum(axis=-1)

def _urbach_edge(t):
    """
    sqrt(t) for t > 0 convolved with the kernel exp(-|t|)/2 (closed form of alpha_continuum
    with theta = 1, in units of the Urbach energy): sqrt(pi)/4 exp(t) for t < 0.
    """
    r = np.sqrt(np.clip(t, 0.0, None))
    return np.where(t < 0, 0.25 * np.sqrt(np.pi) * np.exp(np.minimum(t, 0.0)),
                    r + 0.25 * np.sqrt(np.pi) * erfcx(r) - 0.5 * dawsn(r))

def alpha_continuum_urbach(E, A, Eg, sc, gap_spread=0.0):
    """
    3D square-root absorption edge with an Urbach tail: below the gap exactly exp((E - Eg)/sc).
    gap_spread: standard deviation [eV] of a Gaussian distribution of local gaps around Eg
    (alloy or compositional disorder), each with this edge; 0: one gap.
    A, Eg, sc, gap_spread : scalars or (N,) arrays
    Returns (N, M)
    """
    E = np.atleast_1d(np.asarray(E, float))
    P = np.broadcast_arrays(*(np.atleast_1d(np.asarray(v, float)) for v in (A, Eg, sc, gap_spread)))
    if (P[2] <= 0).any() or (P[3] < 0).any():
        raise ValueError("sc must be > 0 and gap_spread >= 0")
    out = np.empty((P[0].size, E.size))
    for i, (a, eg, s, sg) in enumerate(zip(*P)):
        u, w = _gap_nodes(sg, s, 0.5) if sg > 0 else (np.zeros(1), np.ones(1))
        out[i] = a * np.sqrt(s) * (w @ _urbach_edge((E - eg - u[:, None]) / s))
    return out

def _gap_nodes(sg, s_min, step=0.75):
    """
    Offsets u = Eg' - Eg and weights of the average over a Gaussian distribution of gaps with
    standard deviation sg. An edge with the tail exp(E/s) weights the low gaps by exp(-u/s),
    which moves the integrand by -sg^2/s: the range follows it. Trapezoid rule, converged once
    the step resolves both the Gaussian and the broadening s_min.
    """
    h = step * min(sg, s_min)
    lo = 6.0 * sg + min(sg**2 / s_min, 10.0 * sg)
    u = h * np.arange(-np.ceil(lo / h), np.ceil(6.0 * sg / h) + 1)
    w = np.exp(-0.5 * (u / sg)**2)
    return u, w / w.sum()

def alpha_ebf(E, A1, A2, sigma_d, sigma_c, Eg, Rstar, n_max=50, gap_spread=0.0):
    """
    K. Lizarraga et al., J. Phys. D: Appl. Phys. 58 (2025) 065102
    Eq. 39
    Below the gap this is exponential (Urbach) with the energy sigma, not Gaussian.
    gap_spread: standard deviation [eV] of a Gaussian distribution of local gaps around Eg
    (inhomogeneous broadening), each with this absorption edge. Scalar or (N,); 0: one gap.
    Returns (N, nE)
    """
    if np.any(np.asarray(gap_spread) != 0.0):
        return _alpha_ebf_spread(E, A1, A2, sigma_d, sigma_c, Eg, Rstar, n_max, gap_spread)
    E2, E3, n, p2, p3 = _prep_alpha_ebf(E, n_max, A1=A1, A2=A2, sd=sigma_d, sc=sigma_c,
                              Eg=Eg, R=Rstar)
    # discrete excitons, Toyozawa broadening (eq. 40): sigma_n = sc - (sc - sd)/n^2
    sig_n = p3["sc"] - (p3["sc"] - p3["sd"]) / n**2
    x = E3 - p3["Eg"] + p3["R"] / n**2
    e = np.exp(-abs(x) / sig_n)                    # stable e^{-x/s}/(1+e^{-x/s})^2
    disc = (e / (1.0 + e) ** 2 / (n**3 * sig_n)).sum(axis=-1)       # (N, M)
    disc = 2.0 * p2["R"] * disc

    # continuum: Fermi step + Sommerfeld term (zero below the gap)
    d = E2 - p2["Eg"]
    step = expit(d / p2["sc"])
    pos = d > 0
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        u = 2.0 * np.pi * np.sqrt(p2["R"] / np.where(pos, d, 1.0))
        somm = np.where(pos, 1.0 / np.expm1(u), 0.0)
    cont = step + somm

    return p2["A1"] * np.sqrt(p2["R"]) / E2 * (disc + p2["A2"] * cont)

def _alpha_ebf_spread(E, A1, A2, sigma_d, sigma_c, Eg, Rstar, n_max, gap_spread):
    """alpha_ebf averaged over the gaps. E*alpha depends on E - Eg only, so a gap Eg + u is a shift of E."""
    E = np.atleast_1d(np.asarray(E, float))
    P = np.broadcast_arrays(*(np.atleast_1d(np.asarray(v, float))
                              for v in (A1, A2, sigma_d, sigma_c, Eg, Rstar, gap_spread)))
    if (P[-1] < 0).any():
        raise ValueError("gap_spread must be >= 0")
    out = np.empty((P[0].size, E.size))
    for i, (a1, a2, sd, sc, eg, r, sg) in enumerate(zip(*P)):
        if sg == 0.0:
            out[i] = alpha_ebf(E, a1, a2, sd, sc, eg, r, n_max)[0]
            continue
        u, w = _gap_nodes(sg, min(sd, sc))
        x = (E - u[:, None]).ravel()                    # every energy, for every gap
        ea = alpha_ebf(x, a1, a2, sd, sc, eg, r, n_max)[0] * x
        out[i] = w @ ea.reshape(u.size, E.size) / E
    return out

# =============================================================================
# Indirect transition models
# =============================================================================
def indirect(hv, Egid, Aid):
    """
    Indirect absorption edge, vectorized over N samples:

        alpha(E) = Aid * (E - Egid)^2  for E > Egid, else 0

    hv : (M,) photon energies
    Egid, Aid : scalars or (N,) arrays
    Returns (N, M)
    """
    E2, p2 = _prep_indirect(hv, Eg=Egid, A=Aid)
    return p2["A"] * np.clip(E2 - p2["Eg"], 0.0, None) ** 2
    
# =============================================================================
# Kramers Kronig transform utilities
# =============================================================================
def kk_gauss(E, E0, A0, C0):
    return 2.0 * A0 / np.sqrt(np.pi) * (dawsn((E + E0) / C0) - dawsn((E - E0) / C0))

def onset(E, Eg, w):
    """
    C2-smooth absorption onset: 0 for E <= Eg, 1 for E >= Eg + w, and the quintic
    smootherstep 6t^5 - 15t^4 + 10t^3 (t = (E - Eg)/w) in between. Value, first
    and second derivatives are continuous everywhere.
    """
    t = np.clip((E - Eg) / w, 0.0, 1.0)
    return t**3 * (t * (6.0 * t - 15.0) + 10.0)

def gauss_onset(hv, Ei, Ai, Ci, Eg, w):
    """
    Gaussian oscillators whose eps2 is switched on smoothly above the gap,
    eps2 = S(E) * G(E) with S = onset(E, Eg, w), so they add no sub-gap absorption.

    eps1 stays KK-consistent with the windowed eps2: the analytic KK of the full
    Gaussians (kk_gauss) minus a numerical KK of the removed piece (1 - S) * G,
    which is confined to E < Eg + w and so lies on the hv grid.

    hv : (M,);  Ei, Ai, Ci : (N, K);  Eg, w : (N,)
    Returns eps1, eps2, each (N, M).
    """
    E3 = hv[None, :, None]                                          # (1, M, 1)
    E0, A0, C0 = Ei[:, None, :], Ai[:, None, :], Ci[:, None, :]     # (N, 1, K)
    G = gaussian(E3, E0, A0, C0).sum(axis=-1)                       # (N, M)
    S = onset(hv[None, :], Eg[:, None], w[:, None])                 # (N, M)
    eps1 = kk_gauss(E3, E0, A0, C0).sum(axis=-1) \
           - brute_force_kk(hv, (1.0 - S) * G, n_inf=0.0, axis=1)
    return eps1, S * G

def brute_force_kk(hv, k, n_inf=1.0, axis=0):
    """
    Kramers-Kronig transform of the extinction coefficient k(E) into n(E):

        n(E) = n_inf + (2/pi) P int_a^b E' k(E') / (E'^2 - E^2) dE'

    Brute-force O(M^2) discretisation using the singularity-subtraction form

        P int f(E')/(E'^2-E^2) dE'
            = int [f(E') - f(E)] / (E'^2-E^2) dE'  +  f(E) * P int dE'/(E'^2-E^2)

    with f = E k. The first integrand is regular at E'=E (limit f'(E)/(2E)); the
    second integral is done analytically over the cell edges [a, b], so no point of
    the grid sits on a log singularity. Works for non-uniform grids.

    Parameters
    ----------
    hv    : (M,) photon energies, ascending, > 0
    k     : (M,) or (M, N) extinction coefficient; energy on `axis` (default 0)
    n_inf : constant added to the integral (1.0 -> returns n, 0.0 -> returns n - 1)

    Returns n with the same shape as k.
    """
    hv = np.asarray(hv, float)
    k = np.moveaxis(np.asarray(k, float), axis, 0)
    shp = k.shape
    k2 = k.reshape(shp[0], -1)                        # (M, N)
    M = hv.size

    # cell edges at midpoints (hv[i] is always strictly inside its own cell)
    edges = np.empty(M + 1)
    edges[1:-1] = 0.5 * (hv[1:] + hv[:-1])
    edges[0] = hv[0] - 0.5 * (hv[1] - hv[0])
    edges[-1] = hv[-1] + 0.5 * (hv[-1] - hv[-2])
    edges[0] = max(edges[0], 0.0)
    a, b = edges[0], edges[-1]
    dE = np.diff(edges)                               # (M,)

    f = hv[:, None] * k2                              # (M, N)

    #---off-diagonal kernel D_ij = dE_j / (E_j^2 - E_i^2), zero diagonal-------
    W = hv[None, :] ** 2 - hv[:, None] ** 2
    np.fill_diagonal(W, np.inf)
    D = dE[None, :] / W                               # (M, M)

    sub = D @ f - f * D.sum(axis=1, keepdims=True)    # sum_j D_ij (f_j - f_i)
    # diagonal cell: limit of the regular integrand, f'(E)/(2E) * dE_i
    fp = np.gradient(f, hv, axis=0)
    sub += fp / (2.0 * hv[:, None]) * dE[:, None]

    # analytic principal value of int_a^b dE'/(E'^2-E^2)
    with np.errstate(divide="ignore"):
        I = np.log(np.abs((b - hv) * (a + hv) / ((b + hv) * (a - hv)))) / (2.0 * hv)
    I = np.where(np.isfinite(I), I, 0.0)              # a == 0 limit handled by log(1)=0

    n = n_inf + (2.0 / np.pi) * (sub + f * I[:, None])
    return np.moveaxis(n.reshape(shp), 0, axis)

# =============================================================================
# Complete models
# =============================================================================
def elliott_gauss(hv, p, BF = 1, onset_width = 0.1, gap_spread = 0.0):
    """
    Kramers-Kronig consistent model for direct bandgap semiconductors with 
    excitonic contributions to absorption. 
    
    Uses the Elliott-Sommerfield model for the band edge (alpha_ebf: Fermi-step and
    sech^2 broadening, so an exponential tail exp(E/sc) below the gap), then Gaussian oscillators for higher energy transitions. Real part of
    refractive index is taken through KK transforms with an added pole.
    
    Code is written for vectorization with N samples of nP model parameters,
    calculated at M photon energy values.

    Parameters
    ----------
    hv : 1D array shape (M,)
        photon energy values.
    p : 2D array shape (N, nP), nP = 9 + 3 * n_osc
        Parameters including 6 parameters for the Elliott Sommerfield
        model, 3 values for pole and epsilon infinity, and then 3 values 
        (Ei, Ai, Ci) for each Gaussian oscillator.
    BF: bandfilling term, either = 1 or is (N,M) array. Useful for power series
        calculations to avoid extra KK transform.
    onset_width: width (eV) over which the Gaussian oscillators switch on above
        Eg (see onset). Scalar or (N,); defaults to the continuum broadening sc.
    gap_spread: standard deviation (eV) of a Gaussian distribution of gaps around
        Eg, scalar or (N,). See elliott_gauss_disorder.

    Returns
    -------
    Refractive index n + ik, (N,M) array of type complex

    """
    hv = np.asarray(hv, float)                                      # (M,)
    p = np.atleast_2d(np.asarray(p, float))                         # (N, nP)
    N, nP = p.shape

    if nP < 9 or (nP - 9) % 3 != 0:
        raise ValueError("p needs 9 + 3*n_osc columns")

    Eg, Ax, Ac, sx, sc, Ry, Ap, Ep, ef = (p[:,i] for i in range(9)) # each (N,)
    Ei, Ai, Ci = p[:, 9::3], p[:, 10::3], p[:, 11::3]               # each (N, K)

    #----band edge: EBF absorption -> k -> KK n--------------------------------
    alpha_ = alpha_ebf(hv, Ax, Ac, sx, sc, Eg, Ry, n_max=50, gap_spread=gap_spread)        # (N, M)
    k = BF * 1e4*alpha2k(alpha_, hv[None, :])                       # (N, M)
    n = brute_force_kk(hv, k, axis=1)                               # (N, M)

    epsilon = (n + 1j * k) ** 2
    eps1, eps2 = epsilon.real, epsilon.imag                         # (N, M)

    #---Gaussian oscillators: (N, M, K) summed over K--------------------------
    w = sc if onset_width is None else np.broadcast_to(onset_width, sc.shape)
    eps1_g, eps2_g = gauss_onset(hv, Ei, Ai, Ci, Eg, w)
    eps1, eps2 = eps1 + eps1_g, eps2 + eps2_g                       # (N, M)

    #---pole + eps_inf---------------------------------------------------------
    eps1 = eps1 + pole(hv[None, :], Ep[:, None], Ap[:, None]) + ef[:, None]

    return np.sqrt(eps1 + 1j * eps2)                                # (N, M)

def elliott_gauss_disorder(hv, p, BF = 1, onset_width = 0.1):
    """
    elliott_gauss for a film with a Gaussian distribution of band gaps (inhomogeneous
    broadening), each gap with its own Urbach tail. The columns of p are those of
    elliott_gauss with sg [eV], the standard deviation of the gap, after ef:

        Eg, Ax, Ac, sx, sc, Ry, Ap, Ep, ef, sg, then (Ei, Ai, Ci) per oscillator

    Eg is the mean gap. sg = 0 is elliott_gauss.
    """
    p = np.atleast_2d(np.asarray(p, float))
    if p.shape[1] < 10 or (p.shape[1] - 10) % 3 != 0:
        raise ValueError("p needs 10 + 3*n_osc columns")
    return elliott_gauss(hv, np.delete(p, 9, axis=1), BF, onset_width, gap_spread=p[:, 9])

def _direct(hv, p, BF = 1, onset_width=None, zb_iiiv = True, gap_spread = None):
    """
    model for direct bandgap semiconductors with continuum transition(s), 
    gaussian oscillators at higher energy, and pole
    
    use zb_iiiv for zinc blende III-Vs
    
    gap_spread: None: Gaussian broadening exp(-(E/sc)^2) of the continua. A number or
    (N,): sc is their Urbach energy and gap_spread the standard deviation of the gap
    (_direct_disorder)
    """
    hv = np.asarray(hv, float)                                      # (M,)
    p = np.atleast_2d(np.asarray(p, float))                         # (N, nP)
    N, nP = p.shape
    
    N_params_0 = 12 if zb_iiiv else 6
    if nP < N_params_0 or (nP - N_params_0) % 3 != 0:
        raise ValueError(f"p needs {N_params_0} + 3*n_osc columns")
        
    if gap_spread is None:
        edge = alpha_continuum
    else:
        edge = lambda *a: alpha_continuum_urbach(*a, gap_spread=gap_spread)
        
    if zb_iiiv:
        #---get parameters from p----------------------------------------------
        Eg, AK, sc, Eso, Aso, EL, AL, EX, AX, Ep, Ap, ef = (p[:,i] for i in range(12)) # each (N,)
        #---need continuum for Eg and Eg+delta, also indirect transitions------
        alpha_ = edge(hv, AK, Eg, sc) + edge(hv, Aso, Eso, sc)\
                 + indirect(hv, EL, AL) + indirect(hv, EX, AX)          # (N, M)
    else:
        #---get parameters from p----------------------------------------------
        Eg, A0, sc, Ep, Ap, ef = (p[:,i] for i in range(6))  # each (N,)
        #---continuum only at bandgap, no indirect transitions-----------------
        alpha_ = edge(hv, A0, Eg, sc)
    
    Ei, Ai, Ci = p[:, N_params_0::3], p[:, N_params_0+1::3], p[:, N_params_0+2::3]
    
    #---apply bandfilling, convert to k, perform Kramers-Kronig----------------
    k = BF * 1e4*alpha2k(alpha_, hv[None, :])                       # (N, M)
    n = brute_force_kk(hv, k, axis=1)                               # (N, M)
    epsilon = (n + 1j * k) ** 2
    eps1, eps2 = epsilon.real + ef[:, None] + \
                 pole(hv[None,:], Ep[:,None],Ap[:,None]), epsilon.imag # (N, M)
    
    #---Gaussian oscillators: (N, M, K) summed over K--------------------------
    if onset_width is None:                                         # the width of the edge
        w = sc if gap_spread is None else np.sqrt(4 * sc**2 + 2 * np.asarray(gap_spread)**2)
    else:
        w = np.broadcast_to(onset_width, sc.shape)
    eps1_g, eps2_g = gauss_onset(hv, Ei, Ai, Ci, Eg, w)
    eps1, eps2 = eps1 + eps1_g, eps2 + eps2_g                       # (N, M)

    return np.sqrt(eps1 + 1j * eps2)                                # (N, M)

def _direct_disorder(hv, p, BF = 1, onset_width=None, zb_iiiv = True):
    """
    _direct with an Urbach tail and a Gaussian distribution of band gaps, for tin halide
    perovskites and III-V alloys. The columns of p are those of _direct with sg after ef:

        zb_iiiv:     Eg, AK, sc, Eso, Aso, EL, AL, EX, AX, Ep, Ap, ef, sg
        not zb_iiiv: Eg, A0, sc, Ep, Ap, ef, sg
        then (Ei, Ai, Ci) per oscillator

    sc [eV] is the Urbach energy: each gap absorbs as exp((E - Eg)/sc) below it. sg [eV] is
    the standard deviation of the gap and Eg its mean; sg = 0 is one gap. The split-off edge
    has the same sc and sg; the indirect L and X edges are not broadened.
    """
    p = np.atleast_2d(np.asarray(p, float))
    n0 = 12 if zb_iiiv else 6
    if p.shape[1] < n0 + 1 or (p.shape[1] - n0 - 1) % 3 != 0:
        raise ValueError(f"p needs {n0 + 1} + 3*n_osc columns")
    return _direct(hv, np.delete(p, n0, axis=1), BF, onset_width, zb_iiiv, gap_spread=p[:, n0])

# =============================================================================
# Batching function to avoid excessive memory use during KK integrals
# =============================================================================
def batch_call(hv, p, fun, batch = 256, bandfilling = 1, **kw):
    if np.isscalar(bandfilling):
        return np.concatenate([fun(hv, p[i:i + batch,:], **kw)
                               for i in range(0, len(p), batch)], axis=0)
    else:
        return np.concatenate([fun(hv, p[i:i + batch,:], BF = bandfilling[i:i + batch],
                                   **kw)for i in range(0, len(p), batch)], axis=0)

# =============================================================================
# Synthetic data creation
# =============================================================================
def generate_random_EG(fun, hv, N, p0, sigma, bounds, savepath = '', **kw):
    
    nP = len(p0)
    p  = np.zeros((N, nP))
    lo = bounds[:,0]
    hi = bounds[:,1]
    
    #---generate parameters----------------------------------------------------
    for i, (p_, sig, lo_, hi_) in enumerate( zip( p0, sigma, lo, hi ) ):
        p[:,i] = np.clip( np.random.normal( p_, sig, N ), lo_, hi_  )
    
    #---calculate n + ik-------------------------------------------------------
    nk = batch_call( hv, p, fun, **kw)
    
    #---reject nan and any negative k------------------------------------------
    nan_mask = ~np.isnan(nk).any(axis = 1)
    nk = nk[nan_mask]
    p  = p[nan_mask]
    
    mask  = np.min(np.imag(nk), axis = 1) >= 0 
    nk = nk[mask]
    p  = p[mask]
    
    #---save files-------------------------------------------------------------
    if savepath != '':
        np.savetxt( savepath + '_params.txt',  p, fmt = '%.5e' )
        np.savetxt( savepath +     '_nk.txt', nk, fmt = '%.5e' )
        np.savetxt( savepath +     '_hv.txt', hv, fmt = '%.3f' )
        
    return nk

# =============================================================================
# Fitting nk model to experimental nk (nk_x) 
# =============================================================================
def fit_(hv, nk_x, model, p0, bounds, save_fit = True, fit_name = None, fit_path = '.', **mod_kw):
    from scipy.optimize import least_squares as lsq
    n_, k_ = np.real(nk_x), np.imag(nk_x)
    def r(p):
        nk_mod = np.reshape(model(hv, p, **mod_kw), (len(hv),))
        return np.abs(np.real(nk_mod) - n_) + np.abs(np.imag(nk_mod) - k_)
    
    res = lsq(r, p0, bounds=bounds, loss = 'soft_l1')
    
    if save_fit and fit_name is not None:
        np.savetxt( os.path.join(fit_path, f"{fit_name}.txt"), res.x, fmt = "%.6f")
        np.savetxt( os.path.join(fit_path, f"{fit_name}_bounds.txt"), 
                    np.column_stack(bounds), fmt = "%.5f")
    return res.x
