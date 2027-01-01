# -*- coding: utf-8 -*-
"""
Created on Sun Dec 13 22:17:23 2026

@author: adamalfieri

Wavelength-resolved optical constants that can be evaluated on any grid.

nk_data:             tabulated n + ik (material file or array), linear interpolation,
                     error outside the tabulated range (no extrapolation)
nk_parametric_model: n + ik from a model function of photon energy or wavelength

Both are callables nk(wls) -> complex array, which nkLoader.get_material and
construct_n accept as a layer material. Wavelengths are in nm.
"""

import numpy as np
from Eos.Optics.nkLoader import get_index

HC_EVNM = 1239.84193   #h c / q [eV nm]


class nk_data:
    """
    Tabulated complex refractive index n + ik.

    nk_data(wls, mat)
        wls: wavelengths [nm] of `mat` when it is an array; ignored for a
             material name (may be None)
        mat: material name (key of nkLoader.MatDict): the file's own wavelength
             grid and range are used, not `wls`;
             or an array of n + ik on `wls` (any order, no duplicate wavelengths)

    Calling it on wavelengths outside [wl_min, wl_max] raises ValueError.
    """
    _rtol = 1e-9   #relative tolerance on the range ends (round-off from E <-> wl)

    def __init__(self, wls, mat):
        if isinstance(mat, str):
            wl, nk = get_index(mat, None, interp = False)
            self.source = mat
        else:
            if wls is None:
                raise ValueError("nk_data: wls is needed when mat is an array")
            wl, nk = wls, mat
            self.source = 'array'
            
        wl = np.asarray(wl, dtype = float).ravel()
        nk = np.asarray(nk, dtype = np.complex128).ravel()
        
        if wl.shape != nk.shape:
            raise ValueError(f"nk_data: {len(nk)} nk values for {len(wl)} wavelengths")
        if len(wl) < 2:
            raise ValueError("nk_data: need at least 2 points (use a scalar for a constant nk)")
        
        order = np.argsort(wl)
        wl, nk = wl[order], nk[order]
        
        if np.any(np.diff(wl) <= 0):
            raise ValueError("nk_data: duplicate wavelengths")
        
        self.wl, self.nk = wl, nk            #kept for saving / inspection
        self.wl_min, self.wl_max = wl[0], wl[-1]

    def __call__(self, wls):
        wls = np.asarray(wls, dtype = float)
        tol = self._rtol * self.wl_max
        if wls.size and (wls.min() < self.wl_min - tol or wls.max() > self.wl_max + tol):
            raise ValueError(f"nk_data ({self.source}): wavelengths {wls.min():.4g}-{wls.max():.4g} nm "
                             f"are outside the range where nk is defined "
                             f"({self.wl_min:.4g}-{self.wl_max:.4g} nm)")
        w = np.clip(wls, self.wl_min, self.wl_max)
        return np.interp(w, self.wl, self.nk.real) + 1j*np.interp(w, self.wl, self.nk.imag)

    def __repr__(self):
        return f"nk_data({self.source}, {self.wl_min:.4g}-{self.wl_max:.4g} nm)"


class nk_parametric_model:
    """
    n + ik from a model: fun(x, *params), with x the photon energy [eV]
    (use_E = True) or the wavelength [nm] (use_E = False).

    wl_range: optional (wl_min, wl_max) [nm] where the model is valid; calls
              outside it raise ValueError. None: no check.
    """
    def __init__(self, fun, params = (), use_E = True, wl_range = None):
        if not callable(fun):
            raise TypeError("nk_parametric_model: fun must be callable")
        self.fun      = fun
        self.params   = tuple(params)
        self.use_E    = use_E
        self.wl_range = None if wl_range is None else (float(min(wl_range)), 
                                                       float(max(wl_range)))

    def __call__(self, wls):
        wls = np.asarray(wls, dtype = float)
        if self.wl_range is not None and wls.size and \
           (wls.min() < self.wl_range[0] or wls.max() > self.wl_range[1]):
            raise ValueError(f"nk_parametric_model ({getattr(self.fun, '__name__', 'model')}): "
                             f"wavelengths outside the valid range {self.wl_range} nm")
        x = HC_EVNM/wls if self.use_E else wls
        nk = np.asarray(self.fun(x, *self.params), dtype = np.complex128)
        return np.broadcast_to(nk, wls.shape).copy()

    def __repr__(self):
        return f"nk_parametric_model({getattr(self.fun, '__name__', 'model')}, {self.params})"
