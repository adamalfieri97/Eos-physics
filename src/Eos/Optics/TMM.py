# -*- coding: utf-8 -*-
"""
Created on Mon Oct 12 20:33:53 2026

Vectorized version of previous optical transfer matrix model code that
optionally uses numba for faster calculations. Numba use is only recommended
when doing looped or highly vectorized calculations as compilation time
for Numba jit is ~2-3s, which is way longer than a single run takes


@author: adamalfieri, vectorized and converted to using Numba by Claude AI
"""
from pathlib import Path
import numpy as np
from scipy.interpolate import interp1d
from scipy.integrate import quad
from Eos.Optics.nkLoader import construct_n, E2Lambda, get_index
from Eos.Constants import q

misc_fol = Path(__file__).resolve().parents[1] / 'MatData' / 'Misc'

eps_0 = 8.85e-12
c_ = 2.998e17 #nm/s
planck = 6.62607015e-34 #J⋅s
hc_ = c_*planck

try:
    import numba as nb
    _HAVE_NUMBA = True
except ImportError:                     # numba is optional: fall back to numpy
    nb = None
    _HAVE_NUMBA = False

USING_NUMBA = _HAVE_NUMBA

def using_numba(use : bool):
    """Switch the numba kernels on/off (numpy path is used when off or when
    numba is not installed)."""
    global USING_NUMBA
    if use and not _HAVE_NUMBA:
        raise ImportError("numba is not installed")
    USING_NUMBA = bool(use)

def _nb_on():
    return USING_NUMBA and _HAVE_NUMBA

#%% numba kernels (scalar 2x2 algebra, parallel over wavelength)
#
#Layer/row convention shared by every kernel:
#  n, q : (N_wl, M+1) complex, rows of the stack incl. incident medium (0) and
#         substrate (M). Interface v sits between rows v and v+1 (v = 0..M-1).
#  t    : (M,) float, t[v] = thickness of row v (t[0] unused).
#  chain(lo, hi) = I_lo L_{lo+1} I_{lo+1} ... L_hi I_hi
if _HAVE_NUMBA:
    @nb.njit(cache=True, inline='always')
    def _nb_interface(nj, nk, qj, qk, TM):
        if TM:
            den = nk*nk*qj + nj*nj*qk
            r = (nk*nk*qj - nj*nj*qk)/den
            tt = 2*nj*nk*qj/den
        else:
            r = (qj - qk)/(qj + qk)
            tt = 2*qj/(qj + qk)
        it = 1/tt
        return it, r*it, r*it, it

    @nb.njit(cache=True, inline='always')
    def _nb_chain_w(n, q, t, lamb, TM, w, lo, hi):
        """chain(lo, hi) at wavelength index w, as 4 scalars (row major)."""
        a, b, c, d = _nb_interface(n[w, lo], n[w, lo+1], q[w, lo], q[w, lo+1], TM)
        k0 = 2.0*np.pi/lamb[w]
        for v in range(lo + 1, hi + 1):
            ph = k0*q[w, v]*t[v]
            em = np.exp(-1j*ph)
            ep = np.exp(1j*ph)
            #(M @ L_v): columns scaled by em / ep
            a, b, c, d = a*em, b*ep, c*em, d*ep
            i00, i01, i10, i11 = _nb_interface(n[w, v], n[w, v+1], q[w, v], q[w, v+1], TM)
            a, b, c, d = (a*i00 + b*i10, a*i01 + b*i11,
                          c*i00 + d*i10, c*i01 + d*i11)
        return a, b, c, d

    @nb.njit(cache=True, parallel=True)
    def _nb_chain(n, q, t, lamb, TM, lo, hi):
        """chain(lo, hi) for every wavelength, shape (N_wl, 2, 2)."""
        N_wl = n.shape[0]
        S = np.empty((N_wl, 2, 2), dtype=np.complex128)
        for w in nb.prange(N_wl):
            a, b, c, d = _nb_chain_w(n, q, t, lamb, TM, w, lo, hi)
            S[w, 0, 0] = a; S[w, 0, 1] = b; S[w, 1, 0] = c; S[w, 1, 1] = d
        return S

    @nb.njit(cache=True, parallel=True)
    def _nb_chain_sweep(n, q, t, lamb, TM, lo, hi, s, dvals):
        """chain(lo, hi) with the thickness of row s replaced by each value of
        dvals, shape (N_t, N_wl, 2, 2). Requires lo < s <= hi."""
        N_wl = n.shape[0]
        N_t = dvals.shape[0]
        S = np.empty((N_t, N_wl, 2, 2), dtype=np.complex128)
        for w in nb.prange(N_wl):
            a0, a1, a2, a3 = _nb_chain_w(n, q, t, lamb, TM, w, lo, s - 1)  #above row s
            b0, b1, b2, b3 = _nb_chain_w(n, q, t, lamb, TM, w, s, hi)      #I_s ... I_hi
            k0 = 2.0*np.pi/lamb[w]
            for it in range(N_t):
                ph = k0*q[w, s]*dvals[it]
                em = np.exp(-1j*ph)
                ep = np.exp(1j*ph)
                c0, c1, c2, c3 = a0*em, a1*ep, a2*em, a3*ep
                S[it, w, 0, 0] = c0*b0 + c1*b2
                S[it, w, 0, 1] = c0*b1 + c1*b3
                S[it, w, 1, 0] = c2*b0 + c3*b2
                S[it, w, 1, 1] = c2*b1 + c3*b3
        return S

    @nb.njit(cache=True, parallel=True)
    def _nb_Q(aj, rho, delj, n4, scale, dj, x):
        """Eq. 24 on a 1D local mesh x, shape (N_wl, N_x)."""
        N_wl, N_x = aj.shape[0], x.shape[0]
        Q = np.empty((N_wl, N_x))
        for w in nb.prange(N_wl):
            a, r, dl, k, sc = aj[w], rho[w], delj[w], n4[w], scale[w]
            e = np.exp(-a*dj)
            for i in range(N_x):
                xi = x[i]
                Q[w, i] = sc*(np.exp(-a*xi) + r*r*np.exp(-a*(2*dj - xi))
                              + 2*r*e*np.cos(k*(dj - xi) + dl))
        return Q

    @nb.njit(cache=True, parallel=True)
    def _nb_Q_sweep(aj, rho, delj, n4, scale, dj, mesh):
        """Eq. 24 for a thickness sweep: aj, n4 (N_wl,); rho, delj, scale
        (N_t, N_wl); dj (N_t,); mesh (N_t, N_x). Returns (N_t, N_wl, N_x)."""
        N_t, N_wl, N_x = rho.shape[0], rho.shape[1], mesh.shape[1]
        Q = np.empty((N_t, N_wl, N_x))
        for p in nb.prange(N_t*N_wl):
            it = p // N_wl
            w = p - it*N_wl
            a, k = aj[w], n4[w]
            r, dl, sc, d = rho[it, w], delj[it, w], scale[it, w], dj[it]
            e = np.exp(-a*d)
            for i in range(N_x):
                xi = mesh[it, i]
                Q[it, w, i] = sc*(np.exp(-a*xi) + r*r*np.exp(-a*(2*d - xi))
                                  + 2*r*e*np.cos(k*(d - xi) + dl))
        return Q

def _c(a):
    return np.ascontiguousarray(a, dtype=np.complex128)

def _f(a):
    return np.ascontiguousarray(a, dtype=np.float64)

#%% Vectorized helpers (broadcast over wavelength; only a loop over layers remains)
def _fresnel(nj, nk, qj, qk, TM):
    """Interface reflection/transmission coefficients (arrays of any shape)."""
    if TM:
        den = nk**2*qj + nj**2*qk
        r = (nk**2*qj - nj**2*qk)/den        #eq. 3a
        t = 2*nj*nk*qj/den                   #eq. 3b
    else:
        r = (qj - qk)/(qj + qk)              #eq. 2a
        t = 2*qj/(qj + qk)                   #eq. 2b
    return r, t

def _interface_stack(r, t):
    """Interface matrices I_jk, shape r.shape + (2, 2)."""
    I = np.empty(r.shape + (2, 2), dtype=np.complex128)
    I[..., 0, 0] = 1
    I[..., 1, 1] = 1
    I[..., 0, 1] = r
    I[..., 1, 0] = r
    return I/t[..., None, None]              #Eq. 1

def _propagation_stack(phase):
    """Propagation matrices L_j, shape phase.shape + (2, 2)."""
    L = np.zeros(phase.shape + (2, 2), dtype=np.complex128)
    L[..., 0, 0] = np.exp(-1j*phase)
    L[..., 1, 1] = np.exp(1j*phase)
    return L

#%% Calculation for incident plane waves to get absorbance and generation
def StackFast(lamb, mats, thicknesses, n_inc=1, n_sub=1, phi=0, TM=True, results='all',
              sweep=None):
    """
    Calculates absorption, transmittance, and reflectance of light incident
    on a multilayer stack. Vectorized over wavelength.

    Assumes isotropic media with planar interfaces, incident plane wave

    Parameters
    ----------
    lamb : 1D array
        wavelengths in nm
    mats : list
        materials (strings or index arrays), one per layer
    thicknesses : 1D array-like
        layer thicknesses in nm (len(mats))
    n_inc, n_sub : refractive index of incident medium / substrate
    phi : float, incident angle in degrees
    TM : bool, TM (True) or TE (False) polarization
    results : 'all', 'A', 'T' or 'R'
    sweep : None or (layer_index, thickness_values)
        If given, additionally vectorizes over the thickness of ONE layer.
        layer_index is 0-based into `mats`; thickness_values is a 1D array
        (nm). The entry thicknesses[layer_index] is ignored. Outputs then
        have shape (N_t, N_wl) instead of (N_wl,).
    """
    lamb = np.asarray(lamb, dtype=float)
    thicknesses = np.asarray(thicknesses, dtype=float)
    num_L = len(mats) + 1
    N_wl = len(lamb)

    #------------------------get refractive indices----------------------------
    n = construct_n(lamb, mats, n_inc, n_sub, N_wl, num_L)                # (N_wl, num_L+1)
    #---------------------------get wavevectors--------------------------------
    sin2 = (n[:, :1]*np.sin(np.abs(phi)*np.pi/180))**2                    # Snell: n_inc^2 sin^2(phi)
    qv = np.sqrt(n**2 - sin2 + 0j)                                        #eq. 4

    if _nb_on():
        n_c, q_c, lam_c = _c(n), _c(qv), _f(lamb)
        t_full = _f(np.concatenate(([0.0], thicknesses)))
        TMb = bool(TM)
        if sweep is None:
            S = _nb_chain(n_c, q_c, t_full, lam_c, TMb, 0, num_L - 1)
        else:
            s, d = sweep
            s = int(s)
            d = _f(np.atleast_1d(np.asarray(d, dtype=float)))
            if not 0 <= s < len(mats):
                raise ValueError("sweep layer index out of range")
            S = _nb_chain_sweep(n_c, q_c, t_full, lam_c, TMb, 0, num_L - 1, s + 1, d)
    else:
        S = _stackfast_S_numpy(n, qv, lamb, thicknesses, num_L, TM, sweep, len(mats))

    r_tot = S[..., 1, 0]/S[..., 0, 0]
    t_tot = 1/S[..., 0, 0]

    if phi != 0: 
        qsub = qv[:, -1]
        qinc = qv[:,  0]
        if TM:
            #power of a TM wave of unit E: Re(n cos(theta)*), with cos(theta) = q/n
            nsub = n[:, -1]
            ninc = n[:,  0]
            prefactor = np.real(nsub*np.conj(qsub/nsub)) / np.real(ninc*np.conj(qinc/ninc))
        else:
            prefactor = np.real(qsub) / np.real(qinc)
        T = prefactor * np.abs(t_tot)**2 
    else:
        T = np.real(n_sub)/np.real(n_inc)*np.abs(t_tot)**2
        
    R = np.abs(r_tot)**2
    A = 1 - R - T

    if results == 'all':    return R, T, A
    if results == 'A':      return A
    if results == 'T':      return T
    if results == 'R':      return R
    else: print("\nRequested result not recognized.")

def _stackfast_S_numpy(n, qv, lamb, thicknesses, num_L, TM, sweep, n_mats):
    """numpy version of the StackFast system matrix (fallback for numba)."""
    #----------all interface / propagation matrices in one shot----------------
    r, t = _fresnel(n[:, :-1], n[:, 1:], qv[:, :-1], qv[:, 1:], TM)       # (N_wl, num_L)
    I = _interface_stack(r, t)                                            # (N_wl, num_L, 2, 2)
    phase = 2.0*np.pi*qv[:, 1:num_L]*thicknesses[None, :]/lamb[:, None]   # (N_wl, num_L-1)
    L = _propagation_stack(phase)                                         # (N_wl, num_L-1, 2, 2)

    #-------system transfer matrix: S = I0 L1 I1 L2 I2 ... (batched over wl)--
    if sweep is None:
        S = I[:, 0]
        for j in range(1, num_L):
            S = S @ L[:, j-1] @ I[:, j]
    else:
        s, d = sweep
        s = int(s)
        d = np.atleast_1d(np.asarray(d, dtype=float))
        if not 0 <= s < n_mats:
            raise ValueError("sweep layer index out of range")
        #thickness-independent parts, computed once:
        #S_above = I0 L0 I1 ... L_{s-1} I_s,  S_below = I_{s+1} L_{s+1} ... I_last
        S_above = I[:, 0]
        for j in range(1, s + 1):
            S_above = S_above @ L[:, j-1] @ I[:, j]
        S_below = I[:, s+1]
        for j in range(s + 2, num_L):
            S_below = S_below @ L[:, j-1] @ I[:, j]
        #swept layer propagation matrix, shape (N_t, N_wl, 2, 2)
        phase_s = 2.0*np.pi*qv[:, s+1][None, :]*d[:, None]/lamb[None, :]
        S = S_above @ _propagation_stack(phase_s) @ S_below     # (N_t, N_wl, 2, 2)
    return S

def StackActive(lamb, mats, thicknesses, active_indices, n_inc=1, n_sub=1, xstep=0.1,
                n=0,results='all', sweep=None):
    """
    Absorption profile Q(x) (1/nm) in the active layer(s) for normal incidence.
    Vectorized over wavelength and position.

    sweep : None or (layer_index, thickness_values)
        Additionally vectorizes over the thickness (nm) of ONE layer (0-based
        index into mats; may be the active layer itself or any other layer).
        Requires a scalar active_indices. thicknesses[layer_index] is ignored.
        Return values gain a leading thickness axis:
          results='A'   -> A, shape (N_t, N_wl)  (closed-form integral of Q,
                           no position mesh is built: fast, low memory)
          otherwise     -> mesh (N_t, N_x), Q (N_t, N_wl, N_x), A (N_t, N_wl)
        Each thickness gets its own N_x-point mesh spanning 0..d_active,
        with N_x set by the thickest case and xstep.
    """
    t = np.asarray(thicknesses)
    t = np.hstack((np.array([0]), t))
    m = len(t)

    if not isinstance(n, np.ndarray):
        #Construct Unit Layer
        n = np.zeros((len(mats), np.shape(lamb)[0]), dtype=np.complex128)

        for i, mat in enumerate(mats):
            if not isinstance(mat, np.ndarray):
                n[i, :] = np.transpose(get_index(mat, lamb))
            else:
                n[i, :] = mat

        #Sandwich between air and substrate
        n = np.vstack((n_inc*np.ones((1, np.shape(lamb)[0])), n)) #put superstrate on the top

        if isinstance(n_sub, str):
            n = np.vstack((n, np.transpose(get_index(n_sub, lamb))))
        elif not isinstance(n_sub, np.ndarray):
            n = np.vstack((n, n_sub*np.ones((1, len(lamb)))))
        else:
            n = np.vstack((n, n_sub))

    if sweep is not None:
        if not np.isscalar(active_indices):
            raise NotImplementedError("sweep requires a single (scalar) active index")
        s, d = sweep
        A, Q, mesh = getActiveMatrixSweep(lamb, m, t, n, active_indices + 1, xstep,
                                          int(s) + 1, d, want_Q=(results != 'A'))
        if results == 'A':  return A
        else:               return mesh, Q, A

    if np.isscalar(active_indices):
        _abs,Q, mesh = getActiveMatrixMath(lamb, m, t, n, active_indices + 1, xstep,
                                           results)
        if results == 'A':  return _abs
        else:               return mesh, Q, _abs
    else:
        active_indices = np.asarray(active_indices, dtype=int) + 1   # (no in-place change of caller's array)
        Q_ = None
        mesh_ = None
        _abs = np.zeros((len(lamb), len(active_indices)))
        for ii, active_index in enumerate(active_indices):
            _abs[:,ii],Q, mesh = getActiveMatrixMath(lamb, m, t, n, active_index, xstep, results)

            if ii == 0:
                Q_ = np.copy(Q)
                mesh_ = np.copy(mesh)
            else:
                Q_ = np.hstack((Q_, Q))
                mesh_ = np.concatenate((mesh_, mesh + mesh_.max()))
        if results == 'A':  return _abs
        else:               return mesh_, Q_, _abs

def _active_S1_S2(lamb, m, t, nT, a):
    """S1 = chain(0, a-1) (above active layer a), S2 = chain(a, m-1) (below),
    normal incidence. nT: (N_wl, m+1)."""
    if _nb_on():
        n_c, lam_c, t_c = _c(nT), _f(lamb), _f(t)
        return (_nb_chain(n_c, n_c, t_c, lam_c, False, 0, a - 1),
                _nb_chain(n_c, n_c, t_c, lam_c, False, a, m - 1))
    #interface matrices I[:, v] between rows v and v+1 (v = 0..m-1)
    r, tt = _fresnel(nT[:, :-1], nT[:, 1:], nT[:, :-1], nT[:, 1:], TM=False)
    I = _interface_stack(r, tt)                                  # (N_wl, m, 2, 2)
    #propagation matrices for layers 1..m-1  (L[:, v-1] <-> layer v)
    L = _propagation_stack(2.0*np.pi*nT[:, 1:m]*np.asarray(t[1:m], dtype=float)[None, :]/lamb[:, None])

    #S1 = I0 L1 I1 ... L_{a-1} I_{a-1}      (everything above the active layer)
    S1 = I[:, 0]
    for v in range(1, a):
        S1 = S1 @ L[:, v-1] @ I[:, v]
    #S2 = I_a L_{a+1} ... L_{m-1} I_{m-1}   (everything below the active layer)
    S2 = I[:, a]
    for v in range(a+1, m):
        S2 = S2 @ L[:, v-1] @ I[:, v]
    return S1, S2

def _Q_profile(aj, rho, delj, n4plam, scale, dj, x):
    """Eq. 24 on local mesh x (N_x,), times scale (= aj*Tj). (N_wl, N_x)."""
    if _nb_on():
        return _nb_Q(_f(aj), _f(rho), _f(delj), _f(n4plam), _f(scale), float(dj), _f(x))
    xj = np.asarray(x, dtype=float)[None, :]
    aj_, rho_, delj_, n4_ = aj[:, None], rho[:, None], delj[:, None], n4plam[:, None]
    Q = np.exp(-aj_*xj) + rho_**2*np.exp(-aj_*(2*dj - xj)) \
        + 2*rho_*np.exp(-aj_*dj)*np.cos(n4_*(dj - xj) + delj_)
    return Q*scale[:, None]

def getActiveMatrixMath(lamb, m, t, n, active_index, xstep, result):
    """
    Q(x) in layer `active_index` for every wavelength (Eq. 24), vectorized.

    Returns
    -------
    Q : 2D array (N_wl, N_x), units 1/nm (I0 = 1)
    mesh : 1D array, position in nm
    """
    lamb = np.asarray(lamb, dtype=float)
    a = active_index
    dj = float(t[a])

    nT = np.asarray(n, dtype=np.complex128).T                    # (N_wl, m+1)
    S1, S2 = _active_S1_S2(lamb, m, t, nT, a)

    #Eq (14)-(16)
    r1_ = -S1[:, 0, 1]/S1[:, 0, 0]
    r2 = S2[:, 1, 0]/S2[:, 0, 0]
    t1 = 1/S1[:, 0, 0]

    na = nT[:, a]
    xi = 2*np.pi*na/lamb
    aj = 4*np.pi*np.imag(na)/lamb
    nj = np.real(na)

    Tj = nj/np.real(nT[:, 0])*np.abs(t1/(1 - r1_*r2*np.exp(2j*xi*dj)))**2   #eq (18)

    n4plam = 4*np.pi*nj/lamb
    rho, delj = np.abs(r2), np.angle(r2)
    
    #---closed-form integral of Q(x)-------------------------------------------
    e = np.exp(-aj*dj)
    A = Tj*((1 - e)*(1 + rho**2*e)
            + 2*rho*aj*e*(np.sin(n4plam*dj + delj) - np.sin(delj))/n4plam)
    if result == 'A':
        return A, None, None
    else:
        #Qj(x) {Eq. (24)}, assuming I0 = 1 ; broadcast (N_wl,1) x (N_x,)
        mesh = np.linspace(0, dj, int(dj/xstep) + 1, dtype=float)
        Q = _Q_profile(aj, rho, delj, n4plam, aj*Tj, dj, mesh)
        return A, Q, mesh

def getActiveMatrixSweep(lamb, m, t, n, active_index, xstep, sweep_layer, sweep_values,
                         want_Q=True):
    """
    Same physics as getActiveMatrixMath, additionally vectorized over the
    thickness of one layer.

    Parameters
    ----------
    t : 1D array, thicknesses with a leading 0 (as built in StackActive)
    active_index, sweep_layer : indices in the t / n row convention
                                (1 = first entry of mats)
    sweep_values : 1D array of thicknesses (nm) for layer `sweep_layer`

    Returns
    -------
    A : (N_t, N_wl) absorbance in the active layer (closed-form integral of Q)
    Q : (N_t, N_wl, N_x) in 1/nm, or None if want_Q is False
    mesh : (N_t, N_x) in nm, or None if want_Q is False
    """
    lamb = np.asarray(lamb, dtype=float)
    t = np.asarray(t, dtype=float)
    a, s = active_index, sweep_layer
    if not 1 <= s <= m - 1:
        raise ValueError("sweep layer index out of range")
    d = np.atleast_1d(np.asarray(sweep_values, dtype=float))          # (N_t,)
    N_t, N_wl = len(d), len(lamb)

    nT = np.asarray(n, dtype=np.complex128).T                          # (N_wl, m+1)

    if _nb_on():
        #only the chain that contains row s carries the thickness axis
        n_c, lam_c, t_c = _c(nT), _f(lamb), _f(t)
        if s < a:
            S1 = _nb_chain_sweep(n_c, n_c, t_c, lam_c, False, 0, a - 1, s, _f(d))
            S2 = _nb_chain(n_c, n_c, t_c, lam_c, False, a, m - 1)
        elif s > a:
            S1 = _nb_chain(n_c, n_c, t_c, lam_c, False, 0, a - 1)
            S2 = _nb_chain_sweep(n_c, n_c, t_c, lam_c, False, a, m - 1, s, _f(d))
        else:
            S1 = _nb_chain(n_c, n_c, t_c, lam_c, False, 0, a - 1)
            S2 = _nb_chain(n_c, n_c, t_c, lam_c, False, a, m - 1)
    else:
        r, tt = _fresnel(nT[:, :-1], nT[:, 1:], nT[:, :-1], nT[:, 1:], TM=False)
        I = _interface_stack(r, tt)                                    # (N_wl, m, 2, 2)

        #propagation matrices per layer; only layer s carries the thickness axis.
        #matmul broadcasts (N_wl,2,2) @ (N_t,N_wl,2,2), so unaffected products stay small
        Ls = [None]*m
        for v in range(1, m):
            if v == s:
                ph = 2.0*np.pi*nT[:, v][None, :]*d[:, None]/lamb[None, :]  # (N_t, N_wl)
            else:
                ph = 2.0*np.pi*nT[:, v]*t[v]/lamb                          # (N_wl,)
            Ls[v] = _propagation_stack(ph)

        S1 = I[:, 0]
        for v in range(1, a):
            S1 = S1 @ Ls[v] @ I[:, v]
        S2 = I[:, a]
        for v in range(a + 1, m):
            S2 = S2 @ Ls[v] @ I[:, v]

    shp = (N_t, N_wl)
    r1_ = np.broadcast_to(-S1[..., 0, 1]/S1[..., 0, 0], shp)
    r2  = np.broadcast_to(S2[..., 1, 0]/S2[..., 0, 0], shp)
    t1  = np.broadcast_to(1/S1[..., 0, 0], shp)

    dj = d if s == a else np.full(N_t, t[a])                           # active thickness (N_t,)
    dj_ = dj[:, None]

    na = nT[:, a]
    xi = 2*np.pi*na/lamb
    aj = (4*np.pi*np.imag(na)/lamb)[None, :]
    nj = np.real(na)
    n4plam = (4*np.pi*nj/lamb)[None, :]

    Tj = (nj/np.real(nT[:, 0]))[None, :]*np.abs(t1/(1 - r1_*r2*np.exp(2j*xi[None, :]*dj_)))**2
    rho, delj = np.abs(r2), np.angle(r2)

    #closed-form integral of Q(x) over 0..dj
    e = np.exp(-aj*dj_)
    A = Tj*((1 - e)*(1 + rho**2*e)
            + 2*rho*aj*e*(np.sin(n4plam*dj_ + delj) - np.sin(delj))/n4plam)

    if not want_Q:
        return A, None, None

    N_x = int(dj.max()/xstep) + 1
    mesh = dj_*np.linspace(0, 1, N_x)[None, :]                         # (N_t, N_x)
    if _nb_on():
        Q = _nb_Q_sweep(_f(aj[0]), _f(rho), _f(delj), _f(n4plam[0]), _f(aj*Tj),
                        _f(dj), _f(mesh))
        return A, Q, mesh
    aj3, rho3, del3, n43, dj3, x3 = (aj[:, :, None], rho[:, :, None], delj[:, :, None],
                                     n4plam[:, :, None], dj[:, None, None], mesh[:, None, :])
    Q = np.exp(-aj3*x3) + rho3**2*np.exp(-aj3*(2*dj3 - x3)) \
        + 2*rho3*np.exp(-aj3*dj3)*np.cos(n43*(dj3 - x3) + del3)
    Q *= (aj*Tj)[:, :, None]
    return A, Q, mesh

def assign_mesh_layers(x, thicknesses, active_indices=None):
    """
    Assign the points of a position mesh to the layers of a stack (shared by
    StackActiveOnMesh and LEE.StackLEEOnMesh).

    x : 1D array, positions in nm with x = 0 at the top of the first layer
    thicknesses : layer thicknesses (nm), one per entry of mats
    active_indices : None, int or list of int, 0-based into mats; None = all

    Interface nodes: a single node goes to the layer above (or to the layer
    below if only that one is in active_indices); a duplicated node (same x
    twice in a row) gives its first copy to the layer above and the second to
    the layer below.

    Returns
    -------
    layer  : int array (N_x,), row index of each point (1 = mats[0]), or -1
             for points outside the stack or in a layer not in active_indices
    wanted : int array of the selected rows (1 = mats[0])
    bounds : cumulative depths; the top of row v is bounds[v-1]
    """
    x = np.asarray(x, dtype=float)
    t = np.hstack((np.array([0.0]), np.asarray(thicknesses, dtype=float)))
    m = len(t)
    bounds = np.cumsum(t)                                     # top of layer v is bounds[v-1]
    layer = np.searchsorted(bounds, x, side='left')           # interface node -> layer above
    dup = np.zeros(len(x), dtype=bool)
    dup[1:] = (x[1:] == x[:-1]) & np.isin(x[1:], bounds[1:-1])
    layer[dup] += 1                                           # 2nd copy -> layer below
    layer[x == 0] = 1                                         # top surface belongs to mats[0]
    outside = (x < 0) | (x > bounds[-1])

    if active_indices is None:
        wanted = np.arange(1, m)
    else:
        wanted = np.atleast_1d(np.asarray(active_indices, dtype=int)) + 1
        #single interface node between an unwanted layer (above) and a wanted
        #layer (below): give it to the wanted layer so its top edge is not zeroed
        lone = np.isin(x, bounds[1:-1]) & ~dup
        lone[:-1] &= x[:-1] != x[1:]
        move = lone & ~np.isin(layer, wanted) & np.isin(layer + 1, wanted)
        layer[move] += 1

    layer[outside | ~np.isin(layer, wanted)] = -1
    return layer, wanted, bounds

def StackActiveOnMesh(lamb, mats, thicknesses, x, active_indices=None, n_inc=1, n_sub=1,
                      n=0, x_offset=0.0):
    """
    Absorption profile Q(x) (1/nm) evaluated on a predefined position mesh,
    for normal incidence. Unlike StackActive, no mesh is generated and the
    layer absorbance A is not computed.

    Parameters
    ----------
    lamb : float or 1D array
        wavelength(s) in nm
    mats, thicknesses, n_inc, n_sub, n : as in StackActive
    x : 1D array
        positions in nm (e.g. cfg['x'] from Structure). x = x_offset is the
        top of the first layer in `mats`. Every point is assigned to the
        layer it falls in; points outside the stack get Q = 0.
        At an interface, a single node is assigned to the layer above (or to
        the layer below if only that one is in active_indices). If the node
        appears twice in a row (duplicated interface node), the first copy
        belongs to the layer above and the second to the layer below.
    active_indices : None, int or list of int
        0-based indices into `mats` of the layers where Q is wanted. Points
        in any other layer get Q = 0. None (default) evaluates every layer.
    x_offset : float
        position in x (nm) of the top of mats[0]. Default 0.

    Returns
    -------
    Q : 2D array (N_wl, N_x) in 1/nm (I0 = 1), or 1D (N_x,) if lamb is a scalar
    """
    scalar_wl = np.isscalar(lamb)
    lamb = np.atleast_1d(np.asarray(lamb, dtype=float))
    x = np.asarray(x, dtype=float) - x_offset

    t = np.hstack((np.array([0.0]), np.asarray(thicknesses, dtype=float)))
    m = len(t)

    if not isinstance(n, np.ndarray):
        n = construct_n(lamb, mats, n_inc, n_sub, len(lamb), m).T  # (m+1, N_wl)

    layer, wanted, bounds = assign_mesh_layers(x, thicknesses, active_indices)

    Q = np.zeros((len(lamb), len(x)))
    for a in wanted:
        sel = layer == a
        if not sel.any():
            continue
        Q[:, sel] = getQOnMesh(lamb, m, t, n, a, x[sel] - bounds[a-1])

    return Q[0] if scalar_wl else Q

def getQOnMesh(lamb, m, t, n, active_index, xj):
    """
    Q(x) (Eq. 24) in layer `active_index` at local positions xj (nm, measured
    from the top of that layer), for every wavelength. Same physics as
    getActiveMatrixMath, without the mesh generation or the absorbance.

    Returns
    -------
    Q : 2D array (N_wl, len(xj)), units 1/nm (I0 = 1)
    """
    lamb = np.asarray(lamb, dtype=float)
    a = active_index
    dj = float(t[a])

    nT = np.asarray(n, dtype=np.complex128).T                    # (N_wl, m+1)
    S1, S2 = _active_S1_S2(lamb, m, t, nT, a)

    #Eq (14)-(16)
    r1_ = -S1[:, 0, 1]/S1[:, 0, 0]
    r2 = S2[:, 1, 0]/S2[:, 0, 0]
    t1 = 1/S1[:, 0, 0]

    na = nT[:, a]
    xi = 2*np.pi*na/lamb
    aj = 4*np.pi*np.imag(na)/lamb
    nj = np.real(na)

    Tj = nj/np.real(nT[:, 0])*np.abs(t1/(1 - r1_*r2*np.exp(2j*xi*dj)))**2   #eq (18)

    n4plam = 4*np.pi*nj/lamb
    rho, delj = np.abs(r2), np.angle(r2)

    #Qj(x) {Eq. (24)}
    return _Q_profile(aj, rho, delj, n4plam, aj*Tj, dj, xj)

def getGeneration_spectrum(x,Q,lam, ts,active_index,
                          illumination = 'AM1.5G'):
    """
    

    Parameters
    ----------
    x : TYPE
        position, nm.
    Q : 2D np array
        absorption per nm for each lam. The integral of Q over x gives the
        total absorbance as a function of wavelength.
    lam : 1D array
        wavelengths corresponding to Q.
    ts : TYPE
        DESCRIPTION.
    active_index : integer
        DESCRIPTION.
    illumination : TYPE, optional
        DESCRIPTION. The default is 'AM1.5G'.

    Returns
    -------
    None.

    """
    irrad = None
    
    if illumination == 'AM1.5G':
        irrad = getAM15G(lam)/1e4 #get irradiance in W cm^-2 nm^-1
    
    #before multiplying Q by irradiance, its units are 1/nm
    #get Q in photons/cm^3/nm
    Q = Q*irrad*lam/hc_*1e7
    
    G = np.zeros(len(x))

    for i, x0 in enumerate(x):
        Qi = Q[i,:]
        fQ = interp1d(lam,Qi)
        G[i], err = quad(fQ,lam.min(),lam.max())
    #TODO
    
def getGeneration_laser(wl : float, Q_wl, flux_P):
    """
    Calculate generation profile upon laser excitation.

    Parameters
    ----------
    wl : float
        DESCRIPTION.
    Q_wl : 1D array
        Q(x) at laser wavelength, units 1/nm.
    flux_P : TYPE
        DESCRIPTION.

    Returns
    -------
    None.

    """
    flux = flux_P /( q * E2Lambda( wl ))
    
    #if flux is a scalar
    if np.isscalar(flux):
        return Q_wl * flux
    else: 
        qq, ff = np.meshgrid((Q_wl, flux), indexing = 'ij')
        return qq * ff

#%% other
def getAM15G(lam):
    """AM1.5G spectral irradiance [W m^-2 nm^-1] at the wavelengths lam [nm] (280-4000)."""
    #columns: wavelength, extraterrestrial, global tilt (AM1.5G), direct (AM1.5D)
    d = np.loadtxt(misc_fol / 'ASTMG173.csv', delimiter = ',')
    f = interp1d(d[:,0],d[:,2])
    return f(lam)