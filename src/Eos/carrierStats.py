# -*- coding: utf-8 -*-
"""
Created on Tue Jul 28 09:55:02 2026

@author: adamalfieri
"""
import numpy as np
import mpmath as mp
from Eos.Constants import h, hbar, ke, q, m0
from scipy.special import spence
from Eos import _numba as _nb
from Eos import _kernels as _k

def Li2(z): return spence(1.0 - z)
mp.mp.dps = 30

def get_ni(Eg, Nc, Nv, T):
    return np.sqrt(Nc*Nv) * np.exp( -0.5*Eg/(ke*T))

#%% numba dispatch helper (kernels in Eos/_kernels.py)
def _ufunc_call(ufunc, *args):
    out = ufunc(*args)
    return float(out) if np.ndim(out) == 0 else out
#%% Boltzmann and Fermi-Dirac function and important integrals
def boltzmann(x): 
    if np.isscalar(x):
        if x > 700.0:
            return 0.0
        elif x < -700.0:
            return 1.0
    else:
        x = np.clip(x, -700, 700)
    return np.exp(x)
    
def FD(E, mu, kT):
    """
    Fermi Dirac distribution function with added numerical stabilization
    
    Parameters
    ----------
    E : float
        energy values (units eV).
    mu : float, 1D, or 2D array
        (quasi)-Fermi level of e referenced to Ei (units eV).
    kT : float, 1D, or 2D array
        thermal energy (units eV).
    """
    x = (E - mu)/kT
    if np.isscalar(x):
        if x > 700.0:
            return 0.0
        elif x < -700.0:
            return 1.0
    else:
        x = np.clip(x, -700, 700)
    return 1.0/(1.0 + np.exp(x))

def FD_integral_half_scalar(eta):
    """
    Polylog implementation of the F_1/2(eta) integral used in 3D DOS carrier
        concentration calculations. Uses mpmath polylog which has excellent
        precision but does not support vectorization and is thus slow.
    Parameters
    ----------
    eta : float
        (mu - E)/kT
    """
    eta = mp.mpf(eta)
    return float(np.real(-mp.polylog(1.5, -mp.exp(eta))))

def FD_integral_half_fast(eta):
    """
    Normalized Fermi-Dirac integral of order 1/2, used in 3D DOS carrier
        concentration calculations (n = Nc * F_1/2(eta)):

        F_1/2(eta) = 2/sqrt(pi) * int_0^inf sqrt(x)/(1 + exp(x - eta)) dx
                   = -Li_{3/2}(-exp(eta))

    Same normalization as FD_integral_half_scalar, and F_1/2 -> exp(eta) for
    eta << 0, matching the Boltzmann branch of get_n. Agrees with mpmath to
    ~1e-15 relative. Uses a compiled numba ufunc when numba is available,
    otherwise numpy.

    Parameters
    ----------
    eta : float or np.ndarray
        (mu - E)/kT
    Returns
    ----------
    F_1/2(eta) : float or np.ndarray
    """
    if _nb.ENABLED:
        return _ufunc_call(_k.fd_half_ufunc, np.asarray(eta, dtype=np.float64))
    return _FD_integral_half_numpy(eta)

def _FD_integral_half_numpy(eta):
    """numpy implementation of FD_integral_half_fast (fallback without numba).
    Same three branches as _kernels.fd_half."""
    eta = np.asarray(eta, dtype=np.float64)
    scalar = eta.ndim == 0
    e   = eta.reshape(-1)
    out = np.full_like(e, np.nan)

    #---series, eta < FDH_SERIES_MAX-------------------------------------------
    ser = e < _k.FDH_SERIES_MAX
    z   = np.exp(e[ser])
    k   = np.arange(1, _k.FDH_NSERIES + 1)
    sgn = np.where(k % 2 == 1, 1.0, -1.0)
    out[ser] = (sgn / k**1.5 * z[:, None]**k).sum(axis=1)

    #---Sommerfeld expansion, eta >= FDH_ASYM_MIN-------------------------------
    asy = e >= _k.FDH_ASYM_MIN
    ea  = e[asy]
    r   = 1.0 / ea**2
    s   = np.zeros_like(ea)
    for c in _k.FDH_ASYM_C[::-1]:
        s = (s + c) * r
    out[asy] = ea**1.5 / _k._FDH_G52 * (1.0 + s)

    #---piecewise Chebyshev (Clenshaw) in between-------------------------------
    mid = ~(ser | asy | np.isnan(e))
    u   = (e[mid] - _k.FDH_SERIES_MAX) / _k.FDH_CHEB_W
    i   = np.minimum(u.astype(np.int64), _k.FDH_CHEB.shape[0] - 1)
    x   = 2.0 * (u - i) - 1.0
    C   = _k.FDH_CHEB[i]
    b1  = np.zeros_like(x); b2 = np.zeros_like(x)
    for kk in range(C.shape[1] - 1, 0, -1):
        b1, b2 = 2.0 * x * b1 - b2 + C[:, kk], b1
    out[mid] = x * b1 - b2 + C[:, 0]

    return float(out[0]) if scalar else out.reshape(eta.shape)

def FD_2D_integrals(E_levels, mu, kT):
    """
    Integrals used for calculating carrier concentration in quantum well.
    
    Parameters
    ----------
    E_levels : TYPE
        DESCRIPTION.
    mu : TYPE
        DESCRIPTION.
    kT : TYPE
        DESCRIPTION.

    Returns
    -------
    None.

    """
    # Sum over levels of the integral from Ei to inf of f(E), which is
    # 0 - FD_antiderivative(Ei). E_levels is either 1D (levels shared by every
    # (T, mu) point) or has shape T.shape + (n_levels,).
    n = 0.0
    if np.ndim(E_levels) == 1:
        for Ei in E_levels:
            n = n - FD_antiderivative(Ei, mu, kT)
    else:
        E_levels = np.asarray(E_levels, dtype=np.float64)
        for i in range(E_levels.shape[-1]):
            n = n - FD_antiderivative(E_levels[..., i], mu, kT)
    return n

def FD_antiderivative(E, mu, kT):
    """
    Antiderivative of the Fermi-Dirac Function:
        -kT*ln(1+exp( -(E-mu)/kT))

    Uses a compiled numba ufunc when numba is available (inputs broadcast
    against each other like any numpy ufunc), otherwise numpy.

    Parameters
    ----------
    E : TYPE
        DESCRIPTION.
    mu : TYPE
        DESCRIPTION.
    kT : TYPE
        DESCRIPTION.

    Returns
    -------
    TYPE
        DESCRIPTION.

    """
    if _nb.ENABLED:
        return _ufunc_call(_k.fd_antiderivative_ufunc, E, mu, kT)
    return _FD_antiderivative_numpy(E, mu, kT)

def _FD_antiderivative_numpy(E, mu, kT):
    """numpy implementation of FD_antiderivative (fallback without numba)."""
    x = (E - mu) / kT
    
    if np.isscalar(x):
        if x > 700:  return 0.0
        elif x >= 0: return -kT * np.log1p(np.exp(-x))
        else: return (E - mu) - kT * np.log1p(np.exp(x))
    
    else:
        
        out = np.empty_like(x, dtype=np.float64)
        pos = x >= 0
        neg = ~pos
        
        kTscalar = np.isscalar(kT)
        muscalar = np.isscalar(mu)
        
        if not kTscalar and not muscalar:
            assert np.shape(kT) == np.shape(mu)
        
        if kTscalar:
            kTpos = kTneg = kT
        else:
            kTpos = kT[pos]
            kTneg = kT[neg]
            
        muneg = mu if muscalar else mu[neg]
        Eneg  = E  if np.isscalar(E) else E[neg]
            
        out[pos] = -kTpos * np.log1p( np.exp(-x[pos]) )
        out[neg] = (Eneg - muneg) - kTneg * np.log1p(np.exp(x[neg]))

        return out

def E_mu_FD_antiderivative(E, mu, kT):
    """
    Antiderivative of (E-mu)*fd(E,mu,kT)
        Used for calculating power flux through contacts.

    Uses a compiled numba ufunc when numba is available, otherwise numpy.
    
    Parameters
    ----------
    E : TYPE
        DESCRIPTION.
    mu : TYPE
        DESCRIPTION.
    kT : TYPE
        DESCRIPTION.

    Returns
    -------
    TYPE
        DESCRIPTION.

    """
    if _nb.ENABLED:
        return _ufunc_call(_k.e_mu_fd_antiderivative_ufunc, E, mu, kT)
    return _E_mu_FD_antiderivative_numpy(E, mu, kT)

def _E_mu_FD_antiderivative_numpy(E, mu, kT):
    """numpy implementation of E_mu_FD_antiderivative (fallback without numba)."""
    E = np.asarray(E, dtype=np.float64)
    x = (E - mu) / kT
    
    if np.isscalar(x):
        if x >= 700: return 0.0
        elif x >= 0: 
            return kT**2 * (-x * np.log1p( np.exp(-x) ) + Li2( -np.exp(-x) ))
        else:
            # x < 0: use reflection identity so exp() only sees non-positive args
            ln_term  = -x*np.log1p(np.exp(x))
            li2_term = -Li2(-np.exp(x)) + x**2/2 - np.pi**2/6
            return kT**2 * (ln_term + li2_term)

    else:
        out = np.empty_like(x)
        pos = x >= 0
        neg = ~pos

        # x >= 0: safe to use directly, exp(-x) <= 1
        out[pos] = -x[pos]*np.log1p(np.exp(-x[pos])) + Li2(-np.exp(-x[pos]))
    
        # x < 0: use reflection identity so exp() only sees non-positive args
        xn = x[neg]       
        ln_term  = -xn*np.log1p(np.exp(xn))
        li2_term = -Li2(-np.exp(xn)) + xn**2/2 - np.pi**2/6
        out[neg] = ln_term + li2_term
        
        return kT**2 * out

#%% Density of states
def getNc(meff, kT):
    """
    

    Parameters
    ----------
    meff : TYPE
        DESCRIPTION.
    T : TYPE
        DESCRIPTION.

    Returns
    -------
    TYPE
        DESCRIPTION.

    """
    return 2e-6 * (2.0 * np.pi * meff * m0 * kT * q/h**2)**1.5

def dos3D(E, m_eff):
    """
    Parameters
    ----------
    E : float
        energy referenced to conduction band edge (E is actually E - Ec).
    m_eff : float
        effective mass of electron as fraction of electron rest mass m0.

    Returns
    -------
    float
        DOS(E) in cm^-3 * eV^-1.

    """
    return 5e-7/np.pi**2 * (2 * m_eff * m0 * q / hbar**2)**1.5  * np.sqrt(E)


def dos2D(m_eff):
    """
    Returns the DOS per energy level of a QW. To convert into a DOS(E) one must
        sum the heavyside step function over all energy levels. It is convenvient
        for calculation of carrier density to do this in other methods.
        
    Parameters
    ----------
    m_eff : float
        effective mass of electron as fraction of electron rest mass m0.

    Returns
    -------
    float
        DOS per energy level in cm^-2 * eV^-1.

    """
    return 1e-4 * m_eff * m0 * q / (np.pi * hbar**2)
#%% Main methods for getting carrier densities
def get_n(T, mu, Ec, mdos, force_boltz = False,no_inversion = False, 
          fd_method = 'fast', holes = False):
    """
    Calculate carrier density (in cm^-3) of a 3D material with parabolic bands.
    This is written for electrons but can be used to calculate hole density.

    Parameters
    ----------
    T : TYPE
        Carrier temperature (units K).
    mu : TYPE
        Carrier chemical potential (units eV).
    Ec : TYPE
        Energy level of CBM relative to center of bandgap (units of eV).
        Call with Ev (VBM) for holes.
    mdos : TYPE
        reduced density of states effective mass. Call with mh for holes.
    force_boltz : bool, optional
        Force the Boltzmann approx to be made always. The default is False.
    no_inversion : bool, ptional
        Leave values where mu_n > Ec uncomputed as these represent population
        inversion and lasing. The default is True.
    fd_method : str, optional
        'mp' evaluates F_1/2 with mpmath (slow, reference). Anything else uses
        FD_integral_half_fast. The default is 'fast'.
    holes: bool,
        Used to calculate p. This simply changes the sign of eta.

    Raises
    ------
    ValueError
        DESCRIPTION.

    Returns
    -------
    TYPE
        DESCRIPTION.

    """
    kT      = ke*T
    flag    = False
    sgn     = -1.0 if holes         else 1.0
    eta_max =  0.0 if no_inversion  else 700.0
    
    #---Handle different input shapes------------------------------------------
    if np.isscalar(T) and np.isscalar(mu) and np.isscalar(Ec):
        eta =  sgn * (mu - Ec) / kT
        Nc  = getNc(mdos, kT)
        if force_boltz or (eta <= -3): return Nc * np.exp(eta)
        else:                          return Nc * FD_integral_half_fast([eta])[0]
    
    elif np.ndim(T) >= 1:
        if np.isscalar(mu): mu = np.full_like(kT,mu)
        elif np.shape(mu) != np.shape(T): flag = True 
    
        if np.isscalar(Ec): Ec = np.full_like(kT, Ec)
        elif np.shape(Ec) != np.shape(T): flag = True
        
    elif np.ndim(mu) >= 1:
        if np.isscalar(T): kT = np.full_like(mu,kT)
        elif np.shape(T) != np.shape(mu): flag = True 
    
        if np.isscalar(Ec): Ec = np.full_like(mu, Ec)
        elif np.shape(Ec) != np.shape(mu): flag = True
    
    else: flag = True
        
    if flag: 
        errormessage = 'Case for shapes of T, mu_n, and Ec not recognized.'
        errormessage += '\nTry using np.meshgrid to reshape your input.'
        raise ValueError(errormessage)
    
    output_shape = np.shape(kT)
    
    kT1D = np.ravel(kT)
    mu1D = np.ravel(mu) 
    Ec1D = np.ravel(Ec)
    n = np.zeros(np.shape(kT1D))

    #---Calculate Nc, used for both Boltzmann and FD---------------------------
    Nc  = getNc(mdos,kT1D)
    
    #---Form eta, clipping to prevent overflow---------------------------------
    eta = np.clip( sgn * (mu1D - Ec1D) / kT1D , -700, eta_max)
    
    #---Form boolean mask to set use of Boltzmann approximation----------------
    if force_boltz:  boltz = np.ones(np.shape(kT1D),dtype = bool)
    else:            boltz = -eta >= 3 #Ec more than 3kT above mu_n
    
    n[boltz]   = np.exp(eta[boltz])
 
    if fd_method   == 'mp':
        FD_half    = np.vectorize( FD_integral_half_scalar )
        n[~boltz] = FD_half( eta[~boltz] )
    else:
        n[~boltz] = FD_integral_half_fast( eta[~boltz] )
    
    n *= Nc
    if np.shape(n) != output_shape:  n = np.reshape(n, shape=output_shape)
    
    return n

def get_p(T, mu_h, Ev, mdos, dim=3,force_boltz = False,no_inversion = True):
    return get_n(T,mu_h,Ev,mdos,holes = True)

def get_n_BoltzErr(n, T,dT,mu_n,dmn,Ec,dEc,mdos,dm = 0.01):
    kT   = ke*T
    sum_ = (dEc/kT)**2 + (dmn/kT)**2 + (1.5 * dm/mdos)**2 + \
            ((1.5/(T) + (Ec-mu_n)/(ke*T**2))*dT)**2
            
    return n * np.sqrt(sum_)


def get_nQW(E_levels, me, mu_n, T, th = 1e7):
    """
    Calculates carrier concentration of a QW system with arbitrarily many
    energy levels.

    Parameters
    ----------
    E_levels : array like
        array or list of E levels, referenced to Eg/2 in eV.
        
    me : float
        DESCRIPTION.
    mu_n : float or np array
        DESCRIPTION.
    T : float or np array
        DESCRIPTION.
    th : float, optional
        thickness of QW in nm. The default is 1e7 (1 cm), which returns n
        in 1/cm^2 as default.

    Raises
    ------
    ValueError
        DESCRIPTION.

    Returns
    -------
    TYPE
        DESCRIPTION.

    """
    kT = ke*T
    flag = False
    
    DOS = dos2D(me)/(1e-7*th)
    
    if np.isscalar(T) and np.isscalar(mu_n):
        return DOS * FD_2D_integrals(E_levels, mu_n, kT)
        
    elif np.ndim(T) == 1:
        if np.isscalar(mu_n): mu_n = np.full_like(kT,mu_n)
        elif np.shape(mu_n) != np.shape(T): flag = True
        
    elif np.ndim(T) > 1:
        if np.isscalar(mu_n): mu_n = np.full_like(kT, mu_n)
        elif np.shape(mu_n) != np.shape(T): flag = True
        
    else: flag = True
        
    if flag: 
        errormessage = 'Case for shapes of T and mu_n not recognized.'
        errormessage += '\nTry using np.meshgrid to reshape your input.'
        raise ValueError(errormessage)
    
    nde = np.ndim(E_levels)
    if nde > 1:
        if nde - 1 != np.ndim(T):
            raise ValueError('E_levels must be 1D or have 1 dimension more than T')
        
        if np.shape(E_levels[...,0]) != np.shape(T):
            raise ValueError

    return DOS * FD_2D_integrals(E_levels, mu_n, kT)

        
#%% Band filling
def getBFsym(E, dmu, kT):
    return 1 - 2 * FD(E, dmu, 2*kT)

def getBF_stable(E, dmu, kT): 
    return np.tanh( (E-dmu) / (4*kT))

def getBF2T(E, mu_e, mu_h, Te, Th, zeta, Eg):
    Ee = Eg/2 + (1-zeta)*(E-Eg)
    Eh = Eg/2 + zeta * (E-Eg)
    return 1 - FD(Ee, mu_e, ke*Te) - FD(Eh, mu_h, ke*Th)


if __name__ == '__main__':
    #test 
    pass
