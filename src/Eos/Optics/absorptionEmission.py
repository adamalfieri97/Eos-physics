# -*- coding: utf-8 -*-
"""
Created on Tue Jul 28 11:05:56 2026

@author: adamalfieri
"""

import numpy as np
from Eos.carrierStats import getBF_stable
from Eos.Constants import h3c2, h3c2_eV, ke, q, fac
C = 2.0/h3c2

def BE(E,kT,dmu): return 1/np.expm1( (E - dmu)/kT )
def boltzmann(E,kT,dmu): return np.exp((dmu-E)/kT)
# %% Absorptivity functions
def const_A(E, A0):
    if np.isscalar(E):      return A0
    else:                   return A0 * np.ones(len(E))
def urbach(E, A0, Eg, Eu):  return A0 / (1 + np.exp((Eg - E)/Eu))
def beer(alpha, d, F=1):    return 1-np.exp(-d*alpha*F)

# %% Generalized Planck law emission functions
def GPL(E,T,dmu,A = 1, A_params = [],BF = False):
    """Generalized Planck Law"""
    T_, dmu_ = np.atleast_1d(T, dmu)
    Ipl = C * (q*E[:,None])**2.0 * BE(E[:,None], ke*T_[None,:], dmu_[None,:])

    if np.isscalar(A):          Ipl *= A
    elif callable(A):           Ipl*= A(E,*A_params)[:,None] #assumes shape (nE,)
    elif A.shape == E.shape:    Ipl *= A[:,None]
    elif A.shape == Ipl.shape:  Ipl *= A
    
    if BF:   Ipl *= getBF_stable(E[:,None], dmu_[None,:], ke*T_[None,:])
    return Ipl

def GPL_A_spec_vectorized(E, T, dmu, A):
    """
    Vectorized version of GPL for N values of T, dmu where A contains N
    precalculated absorbance spectra
    """
    E   = np.asarray(E)
    T   = np.asarray(T)
    dmu = np.asarray(dmu)
    assert len(T) == len(dmu)
    N, nE = len(T), len(E)

    A_ = np.asarray(A)
    if A_.shape != (nE, N):
        if A_.shape == (N, nE):
            A_ = A_.T
        else:
            raise ValueError(f"A has shape {A_.shape}, expected {(nE, N)} or {(N, nE)}")

    ee = np.broadcast_to(E[:, None],        (nE, N))
    kt = np.broadcast_to(ke * T[None, :],   (nE, N))
    uu = np.broadcast_to(dmu[None, :],      (nE, N))


    Ipl= 2.0/h3c2 * (q*ee)**2 * A_ * BE(ee, kt, uu)
    return Ipl

def GPL_A_spec_vectorized_series(hv, T, dmu, A):
    nE = len(hv)
    if np.ndim(T) != 2 or np.ndim(dmu) != 2: raise ValueError
    N, M = T.shape
    
    if A.shape != (N,M,nE): raise ValueError
    
    ee = np.broadcast_to( hv[None, None,:],   (N,M,nE))
    kt = np.broadcast_to(   ke*T[:,:,None],   (N,M,nE))
    uu = np.broadcast_to(    dmu[:,:,None],   (N,M,nE))
    
    return 2.0/h3c2 * (q*ee)**2 * A * BE(ee,kt,uu)

def alphaGPL(E,T,dmu, alpha0, F = 1, d = 100,A = 1, A_params=[]):
    idx = E >= dmu+0.01
    Ipl = np.zeros(len(E))
    Ei = E[idx]
    
    Ipl[idx] = 2.0/h3c2 * (q*Ei)**2 * BE(Ei,ke*T,dmu)
    
    if np.isscalar(A): Ipl *= A
    elif callable(A):  Ipl[idx] *= A(Ei,*A_params)
    Ipl[idx] *= np.exp(-alpha0 * F * d * getBF_stable(Ei, dmu, ke*T))
    return Ipl
    
# def GPL2T(E, Te,Th, μe, μh, me,mh,Eg,A = 1, A_params = []):
#     ξ = u2.getZeta(me,mh)
#     Teff = u2.getTeff(ξ, Te, Th)
#     μeff = u2.getMueff(ξ, Teff, Te, Th, μe, μh, Eg)

#     return GPL(E,Teff,μeff,A,A_params) * getBF2T(E, μe, μh, Te, Th, ξ, Eg)

def GPL_Boltz(E, A0, dmu, T, args=None):
    a = A0
    if callable(A0):
        a = A0(E, *args)

    return C*(q*E)**2 * a * np.exp((dmu - E)/(ke*T))

# =============================================================================
# 
# =============================================================================
def get_vRS(hv, nk, ni, T = 293.0):
    """
    van Roosbroeck-Shockley model-based expression for spontaneous emission

    hv: photon energies [eV], ascending or descending (any order)
    nk: complex refractive index n + ik on the hv grid
    ni: intrinsic carrier density [cm^-3]
    T:  temperature [K]

    returns (sE in the same order as hv):
        k2: internal radiative recombination rate [cm^3/s]
        sE: internal emission profile normalized to 1 over energy [1/eV]
    """
    hv = np.asarray(hv, dtype = float)
    nk = np.asarray(nk)
    alpha = 4*np.pi*np.imag(nk) * hv / (fac*1e2)                        # [1/cm]
    r = 8*np.pi * hv**2 * np.real(nk)**2 * BE(hv, ke*T, 0.0) * alpha \
        / (h3c2_eV*1e4)                                                  # [1/(cm^3 s eV)]
    order = np.argsort(hv)                                               # integrate on ascending hv
    r_int = np.trapezoid(r[order], x = hv[order])
    return r_int/ni**2, r/r_int
