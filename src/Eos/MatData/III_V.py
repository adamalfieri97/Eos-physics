# -*- coding: utf-8 -*-
"""
Created on Fri Jul 24 10:06:27 2026

@author: Adam Alfieri, Anthropic Claude AI (Sonnet 5 model)
"""

import numpy as np
import pandas as pd
import math
import re
from itertools import product
from pathlib import Path

f0 = str(Path(__file__).parent) + '/'
fBinary  = f0+'binary_compound_300K.csv'
fTernary = f0+'ternary_bowing.csv'

group_III = ['Al', 'In', 'Ga']
group_V = ['N', 'P', 'As', 'Sb']

df_bi = pd.read_csv(fBinary)
df_te = pd.read_csv(fTernary)

def ZincBlendeIIIV(material : str, composition = 0, T = 300, substrate = None):
    """
    Main method to get band parameters of III-V compounds and their alloys

    Parameters
    ----------
    material : str
        DESCRIPTION.
    composition : TYPE, optional
        DESCRIPTION. The default is 0.
    T : TYPE, optional
        DESCRIPTION. The default is 300.
    substrate : TYPE, optional
        DESCRIPTION. The default is None.

    Raises
    ------
    ValueError
        DESCRIPTION.
    NotImplementedError
        DESCRIPTION.

    Returns
    -------
    TYPE
        DESCRIPTION.

    """
    if material in df_bi.columns:
        return get_binary_params(material,T)
    elif material in df_te.columns:
        x = 0
        if np.isscalar(composition):
            x = composition
        else:
            if len(composition) >= 1:
                print('Composition input for ternary paramter should be scalar.')
                print('Taking first value as x.')
                x = composition[0]
            
        [m1,m2] = get_binary_compounds(material)
        p1, p2  = get_binary_params(m1,T), get_binary_params(m2,T)
        bowing  = np.asarray(np.nan_to_num(df_te[material],nan = 0),dtype = np.complex128)
        bf3     = np.real(bowing) + x * np.imag(bowing)
        return  p1 * x + p2 * (1-x) - bf3 * x*(1-x)
    else:
        elementIIIcount, elementVcount, alloy = getAlloyType(material)
        alloyType = f"{elementIIIcount}{elementVcount}"
        totalpoints = 1
        
        if alloyType == '11':
            if composition is not None or substrate is not None:
                raise ValueError(f"{alloy} - incorrect input! input parameters"+
                                 " include material and T only")
                
                return []
        
        elif alloyType in ['12', '21']:
            if composition is None:
                raise ValueError(f"{alloy} - incorrect input! composition is"+
                                 " required for ternary alloys")
            composition = np.atleast_1d(np.array(composition, dtype=float))
            if composition.ndim == 1:
                composition = composition.reshape(-1, 1)
            if composition.shape[1] != 1:
                raise ValueError(f"{alloy} - incorrect input! composition must"+
                        " be a scalar or column vector for A(x)B(1-x)C or AB(x)C(1-x)")
            totalpoints = composition.shape[0]
        
        elif alloyType == '22':
            if composition is None:
                raise ValueError(f"{alloy} - incorrect input! composition is required")
            composition = np.atleast_1d(np.array(composition, dtype=float))
            
            if substrate is not None:
                if composition.ndim == 1:
                    composition = composition.reshape(-1, 1)
                if composition.shape[1] != 1 or not isinstance(substrate, str):
                    raise ValueError(f"{alloy} - incorrect input! Only a "+
                                     "lattice-matched case has 4 input parameters")
                alloyType = 'lattice matched'
                totalpoints = composition.shape[0]
            else:
                if composition.ndim == 1:
                    composition = composition.reshape(1, -1)
                if composition.shape[1] != 2:
                    raise ValueError(f"{alloy} - incorrect input! composition"+
                                     " must be an nx2 array for [X,Y]")
                totalpoints = composition.shape[0]
        
        elif (elementIIIcount, elementVcount) in [(3, 1), (1, 3)]:
            if composition is None:
                raise ValueError(f"{alloy} - incorrect input! composition"+
                                 " is required")
            composition = np.atleast_1d(np.array(composition, dtype=float))
            
            if substrate is not None:
                if composition.ndim == 1:
                    composition = composition.reshape(-1, 1)
                if composition.shape[1] != 1 or not isinstance(substrate, str):
                    raise ValueError(f"{alloy} - incorrect input! Only a "+
                                     "lattice-matched case has 4 input parameters")
                alloyType = 'lattice matched'
                totalpoints = composition.shape[0]
            else:
                if composition.ndim == 1:
                    composition = composition.reshape(1, -1)
                if composition.shape[1] == 1:
                    raise ValueError(f"{alloy} - incorrect input! composition"+
                                     " must be an nx2 array for [X,Y]")
                totalpoints = composition.shape[0]
        
        # Elements in the order the user actually typed them (this fixes which
        # element gets the free composition variable x / y for that alloy).
        elems_in_order = parse_elements(material)
        iii_found = [e for e in elems_in_order if e in group_III]
        v_found   = [e for e in elems_in_order if e in group_V]

        if elementIIIcount == 2 and elementVcount == 2:
            A, B = iii_found
            C, D = v_found
            if substrate is not None:
                out = [quaternary_22_lattice_matched(A, B, C, D, composition[i, 0],
                         substrate, T) for i in range(totalpoints)]
                params = np.stack([o[0] for o in out])
                y_solved = np.array([o[1] for o in out])
                return (params, y_solved) if totalpoints > 1 else (params[0], y_solved[0])
            else:
                params = np.stack([quaternary_22(A, B, C, D, composition[i, 0], 
                        composition[i, 1], T) for i in range(totalpoints)])
                return params if totalpoints > 1 else params[0]

        elif (elementIIIcount, elementVcount) in ((3, 1), (1, 3)):
            # Whichever group has 3 members supplies the two free composition
            # variables (x,y); the group with 1 member is the fixed element.
            if len(iii_found) == 3:
                A, B, C = iii_found
                D = v_found[0]
            else:
                A, B, C = v_found
                D = iii_found[0]
            if substrate is not None:
                out = [quaternary_31_lattice_matched(A, B, C, D, composition[i, 0], substrate, T)
                       for i in range(totalpoints)]
                params = np.stack([o[0] for o in out])
                y_solved = np.array([o[1] for o in out])
                return (params, y_solved) if totalpoints > 1 else (params[0], y_solved[0])
            else:
                params = np.stack([quaternary_31(A, B, C, D, composition[i, 0], composition[i, 1], T)
                                    for i in range(totalpoints)])
                return params if totalpoints > 1 else params[0]

        raise NotImplementedError('Material not recognized, or is a penta-/hexanary compound, '+
                                  'the treatment of which has yet to be implemented.')

def get_binary_params(material,T = 300):
    if T == 300:
        return df_bi[material]
    else:
        if T == 300:
            return df_bi[material]
        else:
            return binaryT_recompute(df_bi[material], T,
                                     is_GaP = (material == 'GaP'),
                                     is_InP = (material == 'InP'))
#%% parsing and string manipulation routines
def getAlloyType(material):
    alloy = ''
    elementIIIcount = 0
    elementVcount = 0
    elementIIIposition = []
    elementVposition = []
            
    for ielement, sym in enumerate(group_III):
        start = 0
        while True:
            pos = material.find(sym, start)
            if pos == -1:
                break
            alloy += sym
            elementIIIcount += 1
            elementIIIposition.append(pos)
            start = pos + len(sym)
    
    for ielement, sym in enumerate(group_V):
        start = 0
        while True:
            pos = material.find(sym, start)
            if pos == -1:
                break
            alloy += sym
            elementVcount += 1
            elementVposition.append(pos)
            start = pos + len(sym)
    
    if elementIIIcount == 0 or elementVcount == 0:
        raise ValueError(f"{alloy} - material formula error"+
                         " - missing either group III or V element!")
    elif elementIIIcount + elementVcount >= 5:
        raise ValueError(f"{alloy} - pentanary and hexanary alloys are"+
                         " not included in this program.")
    return elementIIIcount, elementVcount, alloy


#%% ---- Quaternary support -------------------------------------------------
#
# Two structurally different quaternary alloys exist for a zinc-blende III-V:
#
#   "2+2" (two cations, two anions), e.g. Al(x)Ga(1-x)As(y)Sb(1-y):
#       P(x,y) = [ x(1-x){y*P_ABC(x) + (1-y)*P_ABD(x)}
#                + y(1-y){x*P_ACD(y) + (1-x)*P_BCD(y)} ]
#                / [ x(1-x) + y(1-y) ]
#       where A,B are the two cations, C,D the two anions, and P_ABC(x) etc.
#       are the ordinary TERNARY values at composition x (Vurgaftman et al.,
#       J. Appl. Phys. 89, 5815 (2001), quaternary interpolation scheme).
#
#   "3+1" / "1+3" (three cations one anion, or one cation three anions),
#   e.g. Al(x)Ga(y)In(1-x-y)As:
#       P(x,y,z) = [ xy*P_ABD(x,y) + yz*P_BCD(y,z) + xz*P_ACD(x,z) ]
#                  / [ xy + yz + xz ],           z = 1-x-y
#       where P_ABD(x,y) = x*P_AD + y*P_BD - C_ABD*x*y  is a *bilinear*
#       (not renormalized) edge term - it only equals the ternary formula
#       when x+y=1.

def _match_compound(df, elements):
    """Return the df column whose parsed elements exactly match `elements`,
    regardless of order (e.g. matches 'AlGaAs' for {'Ga','Al','As'})."""
    target = frozenset(elements)
    for col in df.columns[1:]:          # skip the label column ('Parameter'/'Compound')
        if frozenset(parse_elements(col)) == target:
            return col
    return None

def _binary_param(elemA, elemB, T=300):
    name = _match_compound(df_bi, [elemA, elemB])
    if name is None:
        raise ValueError(f"No binary data for {elemA}{elemB}")
    return get_binary_params(name, T)

def _bowing_coeff(pair, fixed_elem, u, T=300):
    """Composition-dependent ternary bowing C(u) = Cre + u*Cim for the mixed
    pair (A,B) against a fixed third element, oriented so `u` is the
    fraction of pair[0]=A (matches the '(real) + x*(imag)' convention
    already used for ordinary ternaries elsewhere in this file)."""
    A, B = pair
    colname = _match_compound(df_te, [A, B, fixed_elem])
    if colname is None:
        raise ValueError(f"No ternary bowing data for {A}{B}{fixed_elem}")
    bowing = np.asarray(np.nan_to_num(df_te[colname], nan=0), dtype=np.complex128)
    first_elem = parse_elements(colname)[0]     # element the CSV column's own x refers to
    uu = u if first_elem == A else (1 - u)
    return np.real(bowing) + uu * np.imag(bowing)

def _ternary_param(pair, fixed_elem, x, T=300):
    """Ordinary ternary A_xB_(1-x)fixed_elem, built from binaries + bowing."""
    A, B = pair
    pA, pB = _binary_param(A, fixed_elem, T), _binary_param(B, fixed_elem, T)
    C = _bowing_coeff(pair, fixed_elem, x, T)
    return x * pA + (1 - x) * pB - C * x * (1 - x)

def quaternary_22(A, B, C, D, x, y, T=300):
    """A(x)B(1-x)C(y)D(1-y): A,B group-III (cations), C,D group-V (anions)."""
    x, y = float(x), float(y)
    wx, wy = x * (1 - x), y * (1 - y)
    denom = wx + wy
    if denom == 0:
        # x,y both at a corner (0 or 1) -> alloy degenerates to a binary
        cat = A if x >= 0.5 else B
        an  = C if y >= 0.5 else D
        return _binary_param(cat, an, T)
    P_ABC = _ternary_param((A, B), C, x, T)
    P_ABD = _ternary_param((A, B), D, x, T)
    P_ACD = _ternary_param((C, D), A, y, T)
    P_BCD = _ternary_param((C, D), B, y, T)
    return (wx * (y * P_ABC + (1 - y) * P_ABD)
            + wy * (x * P_ACD + (1 - x) * P_BCD)) / denom

def quaternary_31(A, B, C, D, x, y, T=300):
    """A(x)B(y)C(1-x-y)D: A,B,C group-III (cations), D group-V (anion, fixed).
    Also covers the 1+3 case (three anions, one fixed cation) by symmetry -
    just pass the fixed element as `D` regardless of which sublattice it's on.

    Vegard's-law linear term plus one pairwise bowing correction per edge of
    the composition triangle - this form is exact (matches the ordinary
    ternary formula) on every edge (x, y, or z = 0) and reduces exactly to
    plain linear (no-bowing) interpolation when all three C's are zero."""
    x, y = float(x), float(y)
    z = 1 - x - y
    pAD, pBD, pCD = _binary_param(A, D, T), _binary_param(B, D, T), _binary_param(C, D, T)
    L = x * pAD + y * pBD + z * pCD

    def edge_u(a, b):
        s = a + b
        return a / s if s != 0 else 0.0

    C_ABD = _bowing_coeff((A, B), D, edge_u(x, y), T)
    C_BCD = _bowing_coeff((B, C), D, edge_u(y, z), T)
    C_ACD = _bowing_coeff((A, C), D, edge_u(x, z), T)
    return L - x * y * C_ABD - y * z * C_BCD - x * z * C_ACD

def _substrate_alc(substrate, T=300):
    """substrate: a binary compound name ('GaAs','InP',...) or a bare
    lattice constant in Angstrom."""
    if isinstance(substrate, str):
        return get_binary_params(substrate, T)[33]
    return float(substrate)

def quaternary_22_lattice_matched(A, B, C, D, x, substrate, T=300):
    """Fix x (cation fraction), solve for the anion fraction y that lattice-
    matches the alloy to `substrate`. Returns (param_vector, y_solved)."""
    from scipy.optimize import fsolve
    target = _substrate_alc(substrate, T)
    f = lambda y: quaternary_22(A, B, C, D, x, y[0], T)[33] - target
    y = float(np.clip(fsolve(f, np.asarray([0.5]))[0], 0.0, 1.0))
    return quaternary_22(A, B, C, D, x, y, T), y

def quaternary_31_lattice_matched(A, B, C, D, x, substrate, T=300):
    """Fix x (fraction of the first cation), solve for y (fraction of the
    second) in [0, 1-x] that lattice-matches the alloy to `substrate`.
    Returns (param_vector, y_solved)."""
    from scipy.optimize import fsolve
    target = _substrate_alc(substrate, T)
    f = lambda y: quaternary_31(A, B, C, D, x, y[0], T)[33] - target
    y0 = min(0.5, max(1e-6, (1 - x) / 2))
    y = float(np.clip(fsolve(f, np.asarray([y0]))[0], 0.0, 1 - x))
    return quaternary_31(A, B, C, D, x, y, T), y

def parse_elements(formula):
    """
    Split a concatenated element string like 'AlGaAsP' into its individual
    element symbols, e.g. ['Al', 'Ga', 'As', 'P'].
    Assumes each symbol starts with an uppercase letter, optionally
    followed by one lowercase letter (standard chemical symbol format).
    """
    return re.findall(r'[A-Z][a-z]?', formula)

#%% Binary compounds
def get_binary_compounds(formula):
    elements = parse_elements(formula)

    iii_elements = [e for e in elements if e in group_III]
    v_elements = [e for e in elements if e in group_V]

    if not iii_elements or not v_elements:
        raise ValueError(f"Could not identify both group-III and group-V "
                          f"elements in '{formula}' (parsed: {elements})")

    # Every group-III element pairs with every group-V element
    binaries = [f"{iii}{v}" for iii, v in product(iii_elements, v_elements)]
    return binaries

def binaryT_recompute(params, T, is_GaP=False, is_InP=False,
                                     T_effect_on_VBO=False, EgG300K=None):
    """
    params: 1D numpy array of length >= 33 (rows 1-33 from binary_compound.csv,
            0-indexed here: params[0] = a1c1(A), ..., params[32] = c44(GPa))
    T: temperature in Kelvin
    is_GaP / is_InP: set True if this column corresponds to GaP or InP,
            to apply their special-case overrides
    T_effect_on_VBO: if True, rescales VBO (row 26 / index 25) using EgG300K
    EgG300K: the 300K bandgap value for this compound (only needed if
            T_effect_on_VBO is True)
    """
    p = params.copy()

    # Ensure array is long enough to hold rows 34-43 (indices 33-42)
    if p.shape[0] < 43:
        p = np.concatenate([p, np.full(43 - p.shape[0], np.nan)])

    # Row indices (0-based) for the raw parameters, matching the CSV:
    
    Eg0G, alfaG, betaG = p[2], p[3], p[4]
    Eg0X, alfaX, betaX = p[5], p[6], p[7]
    Eg0L, alfaL, betaL = p[8], p[9], p[10]

    # --- Row 33: alc = alc1 + alc2*1e-5*(T-300) ---
    p[33] = p[0] + p[1] * 1e-5 * (T - 300)

    # --- Rows 34-36: Varshni EgG, EgX, EgL ---
    p[34] = varshni(Eg0G, 1e-3 * alfaG, betaG, T)
    p[35] = varshni(Eg0X, 1e-3 * alfaX, betaX, T)
    p[36] = varshni(Eg0L, 1e-3 * alfaL, betaL, T)

    # --- Special-case overrides ---
    if is_GaP:
        # EgG = Eg0 + alfa*(1 - coth(beta/(T+1e-200)))
        p[34] = Eg0G + alfaG * (1 - 1 / math.tanh(betaG / (T + 1e-200)))
    if is_InP:
        # EgX = Eg0 - alfa*T
        p[35] = Eg0X - alfaX * T

    # --- Optional VBO temperature rescaling ---
    if T_effect_on_VBO:
        if EgG300K is None:
            raise ValueError("EgG300K must be provided when T_effect_on_VBO=True")
        p[25] = p[25] * p[34] / EgG300K   # row 26 (VBO) rescaled by EgG(T)/EgG(300K)

    return p

#%% get parameters
def getEg(material = '',composition = 0,p = [],T = 300):
    if len(p) == 0:
        p = ZincBlendeIIIV(material,composition, T)
    return p[34:37].min()

def getTransitions(material : str = '', composition = 0, p = [], T = 300):
    if len(p) == 0:
        p = ZincBlendeIIIV(material,composition, T)
    
    return {"EK" : p[34:37].min(),
            "E0" : p[34], #K point
            "Eso": p[11] + p[34], #K point split off
            "EX" : p[35], #X point indirect
            "EL" : p[36], #L point indirect
            #TODO: figure out how to add higher energy transition E1
            }

def get_meff(p, assume_Gamma = True):
    me, mh = None, None
    if assume_Gamma: me = p[12]
    mh = p[37]
    return me, mh
    
def getCBO():
    return

def getVBO():
    return

def dEg_to_Tlat(δE, EgT0,material : str, composition = 0,T0 = 293):
    from scipy.optimize import fsolve
    p = ZincBlendeIIIV(material,composition,T0)
    dEg0 = EgT0 - p[34:37].min()
    idx_min = np.argmin(p[34:37]) * 3 #p[3] is alfaG, p[6] is alfaX, etc

    α = 1e-3*p[idx_min + 3]
    β = p[idx_min + 4]
    DT0 = T0**2/(β+T0)
    
    def func(x, dE): return -α * (x**2/(β+x) - DT0) - dE
    
    Tlat = np.zeros(len(δE))
    x0 = np.asarray([T0])
    for i, δEi in enumerate(δE):
        Tlat[i]     = fsolve(func,x0,args = (δEi)).item()
    
    Tlat0    = fsolve(func,x0,args = (dEg0)).item()
    Tlat_err = np.abs((Tlat0 - T0))*np.ones(len(Tlat))
    
    return Tlat, Tlat_err

def varshni(Eg0,alpha,beta,T): return Eg0 -alpha *T**2 / (beta+T)
#%% Optical constants
def get_solcore_nk(formula,wls,kwargs={}):
    from solcore import material
    scm = material(formula)(**kwargs)
    return scm.n(wls*1e-9) + 1j*scm.k(wls*1e-9)

def get_CPPB_nk(material,wls,x=0,model = None):
    import CPPB_nk as cp
    if material == 'AlGaAs': return cp.getAlGaAs_nk(1239.8/wls, x) #Rakic model
    else: raise NotImplementedError('Material not recognized or not implemented.')
    
#%% Integration with solcore for QW solver
def quatSolcoreMat(material : str, composition, T = 300, substrate = None):
    from solcore import material
    params = ZincBlendeIIIV(material, composition, T, substrate)
    
    elements = parse_elements(material)

    iii_elements = [e for e in elements if e in group_III]
    v_elements = [e for e in elements if e in group_V]
    
    return

def params2sc_mat_dict(p):
    return {
        'band_gap':                     p[34:37].min(),
        'lattice_constant':             p[33]*1e-10,
        'eff_mass_electron_Gamma':      p[12],
        'eff_mass_hh':                  1/(1/p[37] + 1/p[38] + 1/p[39]),
        'eff_mass_lh':                  1/(1/p[40] + 1/p[41] + 1/p[42]),
        'spin_orbit_splitting':         p[11],
        'c11':                          p[30] * 1e9, #GPa to Pa
        'c12':                          p[31] * 1e9,
        'gamma1':                       p[19],
        'gamma2':                       p[20],
        'gamma3':                       p[21],
        'valence_band_offset':          p[25]
        }
    

def getQW_meff(sc_mat_QW, sc_mat_br, mat_sub, dw, db1, db2):
    from solcore.structure import Layer, Structure
    from solcore.quantum_mechanics import schrodinger
    
    structure = Structure([
        Layer(db1*1e-9, sc_mat_br, role = 'barrier'),
        Layer(dw*1e-9, sc_mat_QW, role = 'well'),
        Layer(db2*1e-9, sc_mat_br, role = 'barrier')    ],substrate = mat_sub)
    
    result = schrodinger( structure, mode = 'kp8x8_bulk',num_eigenvalues = 5)
    
    effective_masses = result['effective_masses']
    x = result['x']  # Position array

    # Print effective masses for electrons and holes
    print("Effective masses as a function of position:")
    for key in effective_masses:
        print(f"{key}: {effective_masses[key]}")
    return effective_masses, x

if __name__ == '__main__':
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    wls = np.linspace(600,1000,401)
    nk = get_solcore_nk('InP', wls)
    ax.plot(1239.8/wls, np.imag(nk))
    