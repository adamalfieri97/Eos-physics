# -*- coding: utf-8 -*-
"""
Created on Wed Aug 26 11:46:57 2026

@author: adamalfieri
"""
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from pathlib import Path
import os
import json
oc_fol = Path(__file__).resolve().parents[1] / 'MatData' / 'Optical Constants'

def E2Lambda(u): return 1239.84/u #u is wl (nm) or energy (eV) to convert to other
def n2eps(n,k): return n**2-k**2+2j*n*k
def linearAverage_nk(x,x1,x2,y1,y2): return y1 + (y2 - y1) * (x-x1)/(x2-x1)
def eps2n(re,im):
    cmod = np.sqrt(re**2.0+im**2.0)
    return np.sqrt((cmod+re)/2),np.sqrt((cmod-re)/2)

#%% Builds the n matrix used in TMM and SM simulation
def construct_n(lamb, mats, n_inc, n_sub, N_wl, N):
    """
    complex index matrix (N_wl, N + 1): column 0 = n_inc, columns 1..len(mats) =
    mats, column N = n_sub (N = len(mats) + 1). Each entry is anything
    get_material accepts.
    """
    #------form n matrix by getting refractive indices for each layer----------
    n = np.zeros((N_wl,N+1),dtype = np.complex128)
    n[:,0] = get_material(n_inc, lamb, 'n_inc')
    for i,mat in enumerate(mats):  n[:,i+1] = get_material(mat, lamb, f'mats[{i}]')
    n[:,-1] = get_material(n_sub, lamb, 'n_sub')
    return n

def get_material(mat, lamb, name = 'material'):
    """
    n + ik of `mat` on the wavelengths lamb [nm], shape (len(lamb),). mat can be
        str        key of MatDict (file interpolated on lamb)
        scalar     wavelength-independent index
        callable   mat(lamb) -> n + ik (e.g. nkDataclass.nk_data / nk_parametric_model)
        ndarray    length 1 (constant) or len(lamb) (already on lamb)
    """
    lamb = np.atleast_1d(np.asarray(lamb, dtype = float))
    if isinstance(mat, str):            return get_index(mat, lamb)
    elif np.isscalar(mat):              return np.full(len(lamb), mat, dtype = np.complex128)
    elif callable(mat):                 return np.broadcast_to(mat(lamb), lamb.shape)
    elif isinstance(mat, np.ndarray):
        mat = mat.ravel()
        if len(mat) in (1, len(lamb)):  return np.broadcast_to(mat, lamb.shape)
        raise ValueError(f"{name}: nk array of length {len(mat)} cannot be used on {len(lamb)} "
                         "wavelengths; give it as nkDataclass.nk_data(wls, nk) so it can be "
                         "evaluated on other grids")
    else: raise TypeError(f"{name}: unsupported nk type {type(mat).__name__}")

def _read_refractiveindex_info(path):
    """(wl [nm], n, k) from a refractiveindex.info 'tabulated nk' YAML file (wl in um)"""
    with open(path, 'r') as f:
        lines = f.readlines()
    start = next(i for i, line in enumerate(lines) if line.strip().startswith('data: |')) + 1
    rows = []
    for line in lines[start:]:
        parts = line.split()
        if len(parts) < 3:
            break
        try:
            rows.append([float(v) for v in parts[:3]])
        except ValueError:
            break
    data = np.asarray(rows)
    return data[:,0]*1000, data[:,1], data[:,2]
    
#%%
def readData_refractiveIndexInfo(fl):
    data = []
    file = os.path.join(oc_fol, fl)
    
    with open(file,'r') as f:
        lines = f.readlines()
        start_idx = next(i for i, line in enumerate(lines) if 'data: |' in line) + 1
        data = np.asarray( [l.split() for l in lines[start_idx:]],
                          dtype = float)
    data[:,0] *= 1000 # in nm
    return data

#%% Functions and dictionary for getting optical constants (n and k values)
#  Convenient to store III-V and pero values as composition dependent functions
def AlGaAs(x,lam = [],get_alpha = False, alpha_interp_E = True):
    """
    reads optical data from AlxGa1-xAs. Currently uses linear averages but
    will expand this to include band bowing later on.
    
    K. Papatryfonos, T. Angelova, A. Brimont, B. Reid, S. Guldin, P. R. Smith, 
    M. Tang, K. Li, A. J. Seeds, H. Liu, D. R. Selviah.Refractive indices of 
    MBE-grown Al<sub>x</sub>Ga<sub>1-x</sub>As ternary alloys in the transparent 
    wavelength region. [AIP Adv. 11, 025327 (2021)](doi:10.1063/5.0039631)
    
    x : float
        x in AlxGa1-xAs ( 0 <= x <= 0.45 )
    lam : 1D array
        wavelengths over which to interpolate (in nm)
    """
    if x > 0.5:
        raise ValueError('x should be < 0.45. Values of 0.45< x <0.5 will return '+ 
                         'values for x = 0.45. Values greater than 0.5 '+
                             'will not be calculated.')
    
    d = []
    alloys = [10,22,34,41,45]
    
    if np.abs(x)<0.01:
        file = 'GaAs_Papatryfonos.txt'
        d = readData_refractiveIndexInfo(file)
    elif x > 0.449:
        file = 'AlGaAs_Papatryfonos-45.txt'
        d = readData_refractiveIndexInfo(file)
    elif np.any(np.abs(x - np.asarray(alloys)/100) < 0.01):
        i0 = np.argmin(np.abs(x - np.asarray(alloys)/100))
        f0 = 'AlGaAs_Papatryfonos-%i.txt'%alloys[i0]
        d = readData_refractiveIndexInfo(f0)
    else:
        f0 = ''
        f1 = ''
        x0 = 0
        x1 = 0
        if x < 0.1:
            f0 = 'GaAs_Papatryfonos.txt'
            f1 = 'AlGaAs_Papatryfonos-10.txt'
            x0 = 0.0
            x1 = 0.1
        else:
            
            i0 = next(i for i in range(len(alloys)) if (int(100*x) > alloys[i] and\
                      int(100*x) < alloys[i+1]))
            f0 = 'AlGaAs_Papatryfonos-%i.txt'%alloys[i0]
            f1 = 'AlGaAs_Papatryfonos-%i.txt'%alloys[i0+1]
            x0 = float(alloys[i0])/100
            x1 = float(alloys[i0+1])/100

        d0 = readData_refractiveIndexInfo(f0)
        d1 = readData_refractiveIndexInfo(f1)
        d  = np.copy(d0)
        
        d[:,1] = linearAverage_nk(x, x0, x1, d0[:,1],d1[:,1])
        d[:,2] = linearAverage_nk(x, x0, x1, d0[:,2],d1[:,2])
    
    if get_alpha: 
        alpha = 4 * np.pi * d[:,2]/d[:,0]
        
        if alpha_interp_E:  return interp1d( E2Lambda(d[:,0]), alpha)
        elif len(lam) > 0:  return interp1d( d[:,0], alpha )(lam)
        else:               return d[:,0], alpha
        
    if len(lam) > 0: 
        fn = interp1d(d[:,0],d[:,1])
        fk = interp1d(d[:,0],d[:,2])
        return np.array(fn(lam)+1j*fk(lam),dtype = np.complex128)
    else:
        return d
    
#%% Loading refractive indices from files
"""
Dictionary for other optical constants from MatDict.json

A great place to go for stuff is refractiveindex.info
Save all optical constant data in the optical constants folder as .csv or .txt
Data should have 3 columns, wavelength, n, and k 
(can also use epsilon 1 and 2 but requires conversion with eps2n and rewrite functions)
"""
with open(os.path.join(oc_fol, 'MatDict.json')) as json_file:
    MatDict = json.load(json_file)

def get_index(mat, lamb, microns = False,kind = 'linear',interp = True):
    file = MatDict[mat]
    path = os.path.join(oc_fol,file)
    data = None
    n = None
    k = None
    lam = None
    
    delim = ','
    with open(path, 'r', errors = 'ignore') as f:
        rii = 'refractiveindex.info' in f.readline()
    if rii:
        lam, n, k = _read_refractiveindex_info(path)
    elif '.csv' in file or '.txt' in file:
        if '.txt' in file: delim = '\t'
        data = np.loadtxt(path, delimiter = delim)
        lam  = data[:,0]
        n    = data[:,1]
        k    = data[:,2]
        if lam.min()<1: lam *= 1000 #IF 
    elif '.xls' in file:
        df = pd.read_excel(path)
        lam = df['lambda']
        n   = df['n']
        k   = df['k']
    if interp:
        #interpolate
        fn = interp1d(lam,n,kind=kind)
        fk = interp1d(lam,k,kind=kind)
        
        return np.array(fn(lamb)+1j*fk(lamb),dtype = np.complex128)
    else:
        return lam, np.array(n+1j*k,dtype = np.complex128)

def get_alpha(mat,interpolate_E = True):
    
    lam, idx = get_index(mat,None,interp = False)
    alpha = 4 * np.pi * np.imag(idx)/lam
    
    if interpolate_E: return interp1d(E2Lambda(lam), alpha)
    else: return lam, alpha

def rewrite_index(mat):
    
    file = MatDict[mat]    
    delim = ','
    if '.txt' in file: delim = '\t'
    path = path = os.path.join(oc_fol,file)
    data = np.loadtxt(path, delimiter = delim)
    lam  = data[:,0]
    if lam.min()<1: 
        lam *= 1000
        data[:,0] = lam
        
    np.savetxt(path, data,delimiter = '\t')

def EMA(mi,f,lam,mm = 1.0):
    """
    Maxwell-Garnett effective medium approximation

    Parameters
    ----------
    mi : 1d np array of length nl, string, or float
        DESCRIPTION.
    f : float
        geometric fill factor, 0 <= f <= 1
    lam : 1d np array of length nl
        DESCRIPTION.
    mm : matrix material
        DESCRIPTION. The default is 1.0.

    Returns
    -------
    n_eff : TYPE
        DESCRIPTION.

    """
    ei = np.ones(len(lam))
    em = np.ones(len(lam))
    
    if isinstance(mi,np.ndarray): ei = mi
    elif isinstance(mi,str):  ei = (get_index(mi,lam))**2.0
    else: ei *= mi
    
    if isinstance(mm,np.ndarray): em = mm
    elif isinstance(mm,str):  em = (get_index(mi,lam))**2.0
    else: em *= mm

    return np.sqrt(em*(2*f*(ei-em)+ei+2*em)/(ei+2*em-f*(ei-em)))
