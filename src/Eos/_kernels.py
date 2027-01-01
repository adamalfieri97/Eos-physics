# -*- coding: utf-8 -*-
"""
numba kernels for carrierStats: the Fermi-Dirac integrals.

Nothing here is called unless ``Eos._numba.ENABLED`` is True; without numba the
decorators are no-ops and carrierStats uses its numpy implementations.
"""
import numpy as np
from Eos import _numba as _nb

# =============================================================================
# Dilogarithm (Cephes spence, the algorithm scipy.special.spence uses)
# =============================================================================
_PI2_6 = np.pi**2 / 6.0

_SPENCE_A = np.array([4.65128586073990045278E-5, 7.31589045238094711071E-3,
                      1.33847639578309018650E-1, 8.79691311754530315341E-1,
                      2.71149851196553469920E0,  4.25697156008121755724E0,
                      3.29771340985225106936E0,  1.00000000000000000126E0])
_SPENCE_B = np.array([6.90990488912553276999E-4, 2.54043763932544379113E-2,
                      2.82974860602568089943E-1, 1.41172597751831069617E0,
                      3.63800533345137075418E0,  5.03278880143316990390E0,
                      3.54771340985225096217E0,  9.99999999999999998740E-1])

@_nb.njit(inline='always')
def _polevl(x, coef):
    ans = coef[0]
    for i in range(1, coef.shape[0]):
        ans = ans * x + coef[i]
    return ans

@_nb.njit
def spence(x):
    """Scalar spence(x) = Li2(1 - x)."""
    if x < 0.0 or x != x:
        return np.nan
    if x == 1.0:
        return 0.0
    if x == 0.0:
        return _PI2_6
    flag = 0
    if x > 2.0:
        x = 1.0 / x
        flag |= 2
    if x > 1.5:
        w = 1.0 / x - 1.0
        flag |= 2
    elif x < 0.5:
        w = -x
        flag |= 1
    else:
        w = x - 1.0
    y = -w * _polevl(w, _SPENCE_A) / _polevl(w, _SPENCE_B)
    if flag & 1:
        y = _PI2_6 - np.log(x) * np.log(1.0 - x) - y
    if flag & 2:
        z = np.log(x)
        y = -0.5 * z * z - y
    return y

# =============================================================================
# Fermi-Dirac antiderivatives (carrierStats)
# =============================================================================
@_nb.njit
def fd_antiderivative(E, mu, kT):
    """-kT*ln(1 + exp(-(E-mu)/kT)), evaluated without overflow."""
    x = (E - mu) / kT
    if x >= 0.0:
        return -kT * np.log1p(np.exp(-x))
    return (E - mu) - kT * np.log1p(np.exp(x))

@_nb.njit
def e_mu_fd_antiderivative(E, mu, kT):
    """Antiderivative of (E-mu)*f_FD(E, mu, kT)."""
    x = (E - mu) / kT
    if x >= 0.0:
        ex = np.exp(-x)
        out = -x * np.log1p(ex) + spence(1.0 + ex)
    else:
        ex = np.exp(x)
        out = -x * np.log1p(ex) - spence(1.0 + ex) + 0.5 * x * x - _PI2_6
    return kT * kT * out

_SIG3 = ['float64(float64, float64, float64)']

@_nb.vectorize(_SIG3)
def fd_antiderivative_ufunc(E, mu, kT):
    return fd_antiderivative(E, mu, kT)

@_nb.vectorize(_SIG3)
def e_mu_fd_antiderivative_ufunc(E, mu, kT):
    return e_mu_fd_antiderivative(E, mu, kT)

# =============================================================================
# Normalized Fermi-Dirac integral of order 1/2 (carrierStats.get_n)
# =============================================================================
# F_1/2(eta) = 2/sqrt(pi) * int_0^inf sqrt(x) / (1 + exp(x - eta)) dx
#            = -Li_{3/2}(-exp(eta)),
# normalized so F_1/2(eta) -> exp(eta) for eta << 0 (n = Nc * F_1/2).
# Three branches, each accurate to ~1e-15 relative against mpmath:
#   eta <  FDH_SERIES_MAX : alternating series sum (-1)^(k+1) e^(k eta)/k^1.5
#   eta >= FDH_ASYM_MIN   : Sommerfeld expansion. For order 1/2 the
#                           exponentially small term cos(pi/2)*F(-eta) is zero.
#   otherwise             : piecewise Chebyshev polynomials (FDH_CHEB). F_1/2
#                           is analytic with nearest singularities at eta = +-i*pi,
#                           so degree 15 on unit-width pieces is at round-off.
#                           The coefficients are fitted at import from a
#                           Gauss-Legendre quadrature in t = sqrt(x) (no sqrt
#                           singularity at x = 0):
#                           F = 4/sqrt(pi) * int_0^tmax t^2/(1+exp(t^2-eta)) dt
FDH_SERIES_MAX = -1.5
FDH_ASYM_MIN   = 30.0
FDH_NSERIES    = 20
_FDH_G52       = 0.75 * np.sqrt(np.pi)                      # Gamma(5/2)

def _fdh_asym_coefs(n):
    """c_k = 2(1 - 2^(1-2k)) zeta(2k) Gamma(5/2)/Gamma(5/2-2k), k = 1..n."""
    from scipy.special import zeta, gamma
    k = np.arange(1, n + 1)
    return 2.0 * (1.0 - 2.0**(1 - 2*k)) * zeta(2.0*k) \
        * gamma(2.5) / gamma(2.5 - 2.0*k)

def fd_half_quad(eta, npanel = 8, ngauss = 32, tail = 45.0):
    """Normalized F_1/2 by Gauss-Legendre quadrature (numpy, vectorized).
    Accurate to ~1e-15 for -2 < eta < 30; used to fit FDH_CHEB."""
    eta = np.asarray(eta, dtype=np.float64)[..., None, None]
    xg, wg = np.polynomial.legendre.leggauss(ngauss)
    h  = np.sqrt(np.maximum(eta, 0.0) + tail) / npanel   # integrand < e^-tail beyond
    t  = (np.arange(npanel)[:, None] + 0.5) * h + 0.5 * h * xg
    t2 = t * t
    f  = wg * t2 / (1.0 + np.exp(np.minimum(t2 - eta, 700.0)))
    return 4.0 / np.sqrt(np.pi) * 0.5 * h[..., 0, 0] * f.sum(axis=(-2, -1))

def _fdh_cheb_table(npiece, deg):
    """Chebyshev coefficients of F_1/2 on npiece equal pieces of
    [FDH_SERIES_MAX, FDH_ASYM_MIN], shape (npiece, deg+1)."""
    n  = deg + 1
    th = np.pi * (np.arange(n) + 0.5) / n
    w  = (FDH_ASYM_MIN - FDH_SERIES_MAX) / npiece
    a  = FDH_SERIES_MAX + w * np.arange(npiece)
    f  = fd_half_quad(a[:, None] + 0.5 * w * (np.cos(th) + 1.0))  # (npiece, n)
    c  = 2.0 / n * f @ np.cos(np.outer(th, np.arange(n)))
    c[:, 0] *= 0.5
    return c, w

FDH_ASYM_C           = _fdh_asym_coefs(10)
FDH_CHEB, FDH_CHEB_W = _fdh_cheb_table(32, 15)

@_nb.njit
def fd_half(eta):
    """Normalized F_1/2(eta), scalar."""
    if eta < FDH_SERIES_MAX:
        z = np.exp(eta)
        zk = z
        s = 0.0
        for k in range(1, FDH_NSERIES + 1):
            term = zk / (k * np.sqrt(k))
            s += term if k % 2 == 1 else -term
            zk *= z
        return s
    if eta >= FDH_ASYM_MIN:
        r = 1.0 / (eta * eta)
        s = 0.0
        for i in range(FDH_ASYM_C.shape[0] - 1, -1, -1):
            s = (s + FDH_ASYM_C[i]) * r
        return eta * np.sqrt(eta) / _FDH_G52 * (1.0 + s)
    if eta != eta:
        return np.nan
    u = (eta - FDH_SERIES_MAX) / FDH_CHEB_W
    i = min(int(u), FDH_CHEB.shape[0] - 1)
    x = 2.0 * (u - i) - 1.0
    b1 = 0.0
    b2 = 0.0
    for k in range(FDH_CHEB.shape[1] - 1, 0, -1):         # Clenshaw
        b1, b2 = 2.0 * x * b1 - b2 + FDH_CHEB[i, k], b1
    return x * b1 - b2 + FDH_CHEB[i, 0]

@_nb.vectorize(['float64(float64)'])
def fd_half_ufunc(eta):
    return fd_half(eta)
