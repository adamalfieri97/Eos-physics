# -*- coding: utf-8 -*-
"""
Created on Thu Oct  1 15:47:54 2026

@author: adamalfieri
"""

import numpy as np
from scipy.signal import hilbert

def KKRI(E,n,k,k_prime, method = 'dense'):
    dk = k_prime - k
    dn = None
    
    if method == "dense":   
        #Singly-subtractive KK transform (dense, O(N^2)), arbitrary grid spacing.
        Ep = E[None, :]
        Ei = E[:, None]
        dkp = dk[None, :]

        with np.errstate(divide='ignore', invalid='ignore'):
            kernel = Ep * dkp / (Ep**2 - Ei**2)

        # Analytic diagonal (E' -> E) via L'Hopital on E'*dk(E') / (E'^2 - E^2):
        # limit = 0.5 * d(dk)/dE + dk/(2E)
        ddk_dE = np.gradient(dk, E)
        with np.errstate(divide='ignore', invalid='ignore'):
            diag = 0.5 * ddk_dE + np.where(E != 0, dk / (2 * E), 0.0)

        np.fill_diagonal(kernel, diag)
        dn = (2.0 / np.pi) * np.trapezoid(kernel, E, axis=1)

    elif method == "fft":   
        dE = E[1] - E[0]
        N  = len(E)
        if not np.allclose(np.diff(E), dE, rtol=1e-6):
            
            print('Warning: fft requires uniform energy grid. Interpolating '+
                  'n, k, BF on uniform energy grid and calling BF_KKRI() '+
                  'recursively.')
            raise NotImplementedError
            #interpolate n, k, BF on uniform E grid
            
            #call function recursively with uniform E grid
            
            #interpolate results on original energy grid
            print('Function called recursively. Interpolating resursive results '+
                  'on original non-uniform E grid.')
            #return
        #----------------------------------------------------------------------
        """
        1.) Odd extend dk to include negative values dk(-E) = -dk(E)
        2.) Hilbert transform
        3.) extract positive energy branch
        """
        dk_ext = np.concatenate((-dk[::-1], [0.0], dk))  # length 2N+1, ascending E
        dn_ext = -np.imag( hilbert(dk_ext) )
        dn = dn_ext[N + 1:]
        #----------------------------------------------------------------------
    else: 
        raise ValueError("method must be 'dense' or 'fft'")

    n_prime = n + dn
    return np.asarray(n_prime+1j*k_prime, dtype = np.complex128)

def BF_KKRI(E, nk, BF, method="dense"):
    """
    Apply a band-filling correction to k(E) and recover a KK-consistent n(E).
    
    This only performs the KK transform on the perturbation to minimize error
    and instability of the calculation.
    
    k'(E) = k(E) * BF(E)
    n'(E) = n(E) + KK[k'(E) - k(E)]
    
    Parameters
    ----------
    E   : energy axis (eV), ascending
    nk  : original complex refractive index n + ik
    BF  : band-filling factor BF(E)
    method : "dense" (default, any grid) or "fft" (uniform grid, faster, more
                            sensitive to windowing and edge artifacts)

    Returns
    -------
    n' + ik' complex np array
    """
    
    n, k = np.real(nk), np.imag(nk)
    k_prime = k * BF    
    return KKRI(E, n, k, k_prime, method)

