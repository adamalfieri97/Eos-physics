# -*- coding: utf-8 -*-
"""
Light-extraction efficiency (LEE) of dipole emitters in a planar multilayer
using the scattering matrix method

Entry points: 
    StackLEE (dipoles on a generated uniform grid)
    StackLEEOnMesh (dipoles on a predefined position mesh)

Two different implementaitons:
    StackLEE_xp (torch or numpy backend): 
        * the kr integral is a tensor axis (processed in chunks of `kr_chunk`
          points, with a running trapezoid -> no (n_kr, N_wl, N_zm, 3) grids stored)
        * the dipole position zm enters only as a phase: the star product of a
          stack with a pure propagation matrix is closed form,
              rho_L = rp_above * exp(2i phi_A),  tau_L = tp_above * exp(i phi_A)
              rho_R = r_tail   * exp(2i phi_B),  tau_R = t_tail   * exp(i phi_B)
          so the zm-independent stacks are built once on (kr, wl) and only
          broadcast against zm at the very end
        * all 2x2 matrices are tuples (r, tp, t, rp) of elementwise arrays
        * Do not try to parallelize over multiple samples - the (kr,wl,zm) 
          tensors are large enough to fill a GPU
          
    StackLEE_numba (numba backend):
        * fused loop over wavelength, kr, zm compiled and parallelized

Backends:
  'torch' : Best on a GPU - leverages matrix calculations
  'numba' : Best on a CPU - jit compiled and heavily parallelized
  'numpy' : Reference implementation - not recommended
  'auto'  : torch if a CUDA device is available, else numba if installed,
            else numpy.
"""
import cmath
import numpy as np

try:
    import numba as nb
    _HAVE_NUMBA = True
except ImportError:
    nb = None
    _HAVE_NUMBA = False

_A_H = float(np.sqrt(3 / 16 / np.pi))   # horizontal dipole source amplitude
_A_V = float(np.sqrt(3 / 8 / np.pi))    # vertical dipole source amplitude


# ------------------------------- kr grid -------------------------------------
def _kr_grid(n_kr_rad, n_kr_evan, kr_max_factor, exclude_near_field):
    """
    In-plane wavevector grid, as ratio = kr / Re(k_emitter), with per-point
    integration weights (in ratio units) for the full integral and for the
    source-power integral (radiative part only with exclude_near_field).

    Radiative part (ratio < 1): midpoint rule uniform in the emission angle,
    ratio = sin(theta), weight = dtheta cos(theta). The integrands behave as
    1/cos(theta) at grazing emission (Weyl factor 1/kz of the dipole
    field), which this rule integrates without evaluating the endpoint.
    Evanescent part (ratio > 1): trapezoid rule on a uniform grid.
    """
    dth = 0.5 * np.pi / n_kr_rad
    th = (np.arange(n_kr_rad) + 0.5) * dth
    r_rad, w_rad = np.sin(th), dth * np.cos(th)
    if n_kr_evan > 0:
        r_ev = np.linspace(1 + 1e-7, kr_max_factor, n_kr_evan)
        w_ev = np.zeros(n_kr_evan)
        if n_kr_evan > 1:
            h = 0.5 * np.diff(r_ev)
            w_ev[:-1] += h
            w_ev[1:] += h
    else:
        r_ev, w_ev = np.zeros(0), np.zeros(0)
    ratio = np.concatenate([r_rad, r_ev])
    w_full = np.concatenate([w_rad, w_ev])
    w_s = np.concatenate([w_rad, np.zeros_like(w_ev) if exclude_near_field else w_ev])
    return ratio, w_full, w_s


# ------------------------- scattering-matrix building blocks ----------------
def _star(SL, SR):
    """Redheffer star product on (r, tp, t, rp) tuples (broadcastable)."""
    rL, tpL, tL, rpL = SL
    rR, tpR, tR, rpR = SR
    den = 1.0 - rpL * rR
    return (rL + tpL * rR * tL / den,
            tpL * tpR / den,
            tR * tL / den,
            rpR + tR * rpL * tpR / den)


def _form_I(kz, n):
    """Interface matrices. kz, n: (..., N+1) -> (I_TM, I_TE), each a tuple of
    four (..., N) arrays (r, tp, t, rp=-r)."""
    kzj, kz1 = kz[..., :-1], kz[..., 1:]
    nj, nj1 = n[..., :-1], n[..., 1:]

    den_TE = kzj + kz1
    den_TM = nj1**2 * kzj + nj**2 * kz1

    r_TE = (kzj - kz1) / den_TE
    t_TE = 2 * kzj / den_TE
    tp_TE = 2 * kz1 / den_TE
    r_TM = (nj1**2 * kzj - nj**2 * kz1) / den_TM
    t_TM = 2 * nj * nj1 * kzj / den_TM
    tp_TM = 2 * nj * nj1 * kz1 / den_TM

    return (r_TM, tp_TM, t_TM, -r_TM), (r_TE, tp_TE, t_TE, -r_TE)


def _chain(I, zero, eL, lo, hi):
    """I_lo * (L_{lo+1} I_{lo+1}) * ... * (L_{hi-1} I_{hi-1})  (star products)."""
    S = tuple(c[..., lo] for c in I)
    for jj in range(lo + 1, hi):
        Lj = (zero, eL[..., jj], eL[..., jj], zero)
        Ij = tuple(c[..., jj] for c in I)
        S = _star(S, _star(Lj, Ij))
    return S


def _solve(rhoL, tauL, rhoR, tauR, Ap, Am):
    """Closed-form source solution (see LEE.solve_source)."""
    Es_m = (rhoR * Ap - Am) / (1.0 - rhoL * rhoR)
    Es_p = rhoL * Es_m
    Eps_p = Es_p + Ap
    Eps_m = Es_m + Am
    return Es_p, Es_m, Eps_p, Eps_m, tauL * Es_m, tauR * Eps_p


def _face_flux(xp, U, r, f, is_TM):
    """
    Power crossing a face of the emitting layer, outward: U is the amplitude
    of the outgoing wave at the face, r the reflection of the stack beyond it
    seen from inside, f the flux factor of the emitting medium
    (conj(n cos) for TE, cos conj(n) for TM). E-field amplitudes as in
    _form_I: H ~ n (U + D), E_t ~ cos (U - D). Exact for an absorbing medium
    (interference terms included).
    """
    D = r * U
    if is_TM:
        return (f * (U - D) * xp.conj(U + D)).real
    return (f * (U + D) * xp.conj(U - D)).real


def _dipole_positions(zm, j, d, dm):
    """Local dipole positions (nm) in layer j of thickness d."""
    if zm is None:
        return np.linspace(0, d, int(d / dm) + 1)
    z = zm[j] if isinstance(zm, dict) else zm
    z = np.atleast_1d(np.asarray(z, dtype=float))
    if z.size and (z.min() < 0 or z.max() > d):
        raise ValueError(f"dipole positions must lie in [0, {d}] nm for layer {j}")
    return z


# ----------------------------------- core -----------------------------------
def StackLEE_xp(xp, conv, wls, n, ths, eml, dm=1, pump_wl=532.0,
                kr_max_factor=50.0, n_kr_rad=200, n_kr_evan=300,
                internal_spectrum=None, nonabsorbing_window=True,
                exclude_near_field=True, kr_chunk=25, zm=None):
    """
    xp   : numpy or torch module
    conv : callable, numpy array -> xp array (on the right device); for numpy
           pass np.asarray. Float arrays must become float64, complex arrays
           complex128.
    wls  : (N_wl,) numpy array, nm
    n    : (N_wl, N+1) complex numpy array = construct_n(...) output
           (incident medium, layers, substrate), N = len(ths)+1
    ths  : thicknesses of the layers (len(ths) = N-1)
    eml  : int or list of int, index into the padded thickness array
           (mats[k] -> k+1)
    zm   : None, or dipole positions (nm) measured from the top of the
           emitting layer: a 1D array (used for every eml) or a dict
           {eml: 1D array}. None = uniform grid with spacing dm.
           With nonabsorbing_window, dm is also the width of the window
           around each dipole.
    Returns dict keyed by j_eml (xp arrays); see _assemble for the keys.
    """
    wls = np.asarray(wls, dtype=float)
    if wls.min() <= pump_wl:
        raise ValueError("Input wavelength range cannot include pump laser "
                         "due to boundary conditions used.")
    if np.isscalar(eml):
        eml = [eml]

    n_np = np.asarray(n, dtype=np.complex128)
    N = n_np.shape[1] - 1
    thick = np.zeros(N, dtype=float)
    thick[1:] = ths
    W = len(wls)

    wls_b = conv(wls)
    n_b = conv(n_np)
    thick_b = conv(thick)
    nlam = 2 * np.pi * n_b / wls_b[:, None]                    # (W, N+1)

    A_h = np.sqrt(3 / 16 / np.pi)
    A_v = np.sqrt(3 / 8 / np.pi)

    results = {}
    for j in eml:
        d = float(thick[j])
        zm_np = _dipole_positions(zm, j, d, dm)
        Z = len(zm_np)
        zm_b = conv(zm_np)

        ratio, w_full, w_s = _kr_grid(n_kr_rad, n_kr_evan, kr_max_factor,
                                      exclude_near_field)
        Kt = len(ratio)

        ks_real = nlam[:, j].real                               # (W,)
        n_eml = n_b[:, j]                                       # (W,)
        if nonabsorbing_window:
            n_eml_real = n_eml.real
            nlam_t = 2 * np.pi * n_eml_real / wls_b             # (W,) real
            nm = (n_eml_real + 0j)[None, :, None]
            pref = (2 * np.pi / (n_eml_real * nlam_t**2))[None, :, None]
            half = dm / 2.0
            z_lo = xp.clip(zm_b - half, 0.0, d)
            z_hi = xp.clip(zm_b + half, 0.0, d)
        else:
            nm = n_eml[None, :, None]
            pref = (2 * np.pi / (n_eml * nlam[:, j]**2)).real[None, :, None]

        n0 = n_b[:, 0][None, :, None]
        nN = n_b[:, -1][None, :, None]

        # accumulators: acc[q][ch] -> (W, Z)
        acc = {q: [None, None, None]
               for q in ('P0', 'PN', 'Ps', 'Psp', 'PT', 'PB')}
        nj_b = n_b[:, j][None, :, None]

        for s in range(0, Kt, kr_chunk):
            e = min(s + kr_chunk, Kt)
            rr = conv(ratio[s:e])                                   # (K,)
            kr = rr[:, None] * ks_real[None, :]                     # (K, W)

            kz = xp.sqrt(nlam[None]**2 - kr[..., None]**2 + 0j)     # (K, W, N+1)
            kz = xp.where(kz.imag < 0, -kz, kz)
            cosphi = kz / nlam[None]
            kz_m = kz[..., j]                                       # (K, W)

            if nonabsorbing_window:
                kz_t = xp.sqrt(nlam_t[None]**2 - kr**2 + 0j)        # (K, W)
                kz_t = xp.where(kz_t.imag < 0, -kz_t, kz_t)
                phA = kz_m[..., None] * z_lo + kz_t[..., None] * (zm_b - z_lo)
                phB = kz_t[..., None] * (z_hi - zm_b) + kz_m[..., None] * (d - z_hi)
                cosphi_m = (kz_t / nlam_t[None])[..., None]         # (K, W, 1)
            else:
                phA = kz_m[..., None] * zm_b
                phB = kz_m[..., None] * (d - zm_b)
                cosphi_m = cosphi[..., j][..., None]

            # Weyl factor 1/kz of the dipole field, with the cosine in the
            # emitting medium itself (complex for an absorbing emitter, so it
            # stays finite at grazing emission inside the window)
            inv_c = (1.0 / cosphi[..., j])[..., None]               # (K, W, 1)

            eA = xp.exp(1j * phA)                                   # (K, W, Z)
            eB = xp.exp(1j * phB)
            eA2, eB2 = eA * eA, eB * eB

            eL = xp.exp(1j * kz[..., :N] * thick_b)                 # (K, W, N)
            zero = xp.zeros_like(eL[..., 0])
            I_TM, I_TE = _form_I(kz, n_b)

            rho_tau, faces = [], []
            for I in (I_TM, I_TE):
                above = _chain(I, zero, eL, 0, j)                   # I0 ... L_{j-1}
                # _chain ends with I_{j-1}; SA = (I0 L1 ... I_{j-1}) * Lm(zm)
                tail = _chain(I, zero, eL, j, N)                    # I_j ... I_{N-1}
                rho_tau.append((above[3][..., None] * eA2,          # rho_L
                                above[1][..., None] * eA,           # tau_L
                                tail[0][..., None] * eB2,           # rho_R
                                tail[2][..., None] * eB))           # tau_R
                faces.append((above[3][..., None], tail[0][..., None]))
            RT_TM, RT_TE = rho_tau
            F_TM, F_TE = faces

            one_ = xp.ones_like(cosphi_m)
            # source jumps (A+, A-). The TM amplitudes use the Born-Wolf p-wave
            # convention of _form_I, in which the tangential field of the
            # downward wave enters with the opposite sign: a horizontal dipole
            # (E_x even about the source) gets A+ = A-, a vertical one (E_x odd)
            # A+ = -A-. Check: a horizontal dipole on a mirror does not radiate,
            # and the result equals the reciprocity calculation
            # (EosOptics.stack_lee_reciprocity) channel by channel.
            sv_ = A_v * xp.sin(xp.arccos(cosphi_m)) * inv_c * one_
            src_v = (-sv_, sv_)
            src_h_TE = (-A_h * inv_c * one_, A_h * inv_c * one_)
            src_h_TM = (A_h * cosphi_m * inv_c,) * 2

            channels = [(RT_TM, src_v, True, F_TM),       # 0: vertical (TM only)
                        (RT_TE, src_h_TE, False, F_TE),   # 1: horizontal TE
                        (RT_TM, src_h_TM, True, F_TM)]    # 2: horizontal TM

            # flux factors at the faces of the emitting layer (true medium)
            cj = cosphi[..., j][..., None]
            f_TE = xp.conj(nj_b * cj)
            f_TM = cj * xp.conj(nj_b)

            cphi0 = cosphi[..., 0][..., None]
            cphiN = cosphi[..., -1][..., None]

            # per-point weights (see _kr_grid), in kr units, times kr
            wk = conv(w_full[s:e])[:, None] * ks_real[None, :]      # (K, W)
            wk_s = conv(w_s[s:e])[:, None] * ks_real[None, :]
            dkr_f = (wk * kr)[..., None]                            # (K, W, 1)
            dkr_s = (wk_s * kr)[..., None]
            dkr_o = dkr_s       # faces: kr range of the source power, unscaled
            if nonabsorbing_window:
                # The fields carry the Weyl factor of the absorbing medium
                # (inv_c); the source power is counted in the lossless window,
                # where the emission is isotropic: rescale it by
                # |cos_medium|^2 / |cos_window|^2. Light emitted at grazing
                # angles then counts as emitted and is absorbed before
                # reaching an interface, as in ray optics.
                dkr_s = dkr_s * xp.abs(cosphi[..., j][..., None])**2 \
                    / xp.abs(cosphi_m)**2

            def trapz(f, dk):
                return (f * dk).sum(0)                              # (W, Z)

            def add(q, ch, val):
                acc[q][ch] = val if acc[q][ch] is None else acc[q][ch] + val

            for ch, ((rL, tL, rR, tR), (Ap, Am), is_TM, (rpA, rB)) in \
                    enumerate(channels):
                Es_p, Es_m, Eps_p, Eps_m, E0_m, EN_p = _solve(rL, tL, rR, tR, Ap, Am)
                PT = pref * _face_flux(xp, Es_m * eA, rpA, f_TM if is_TM else f_TE, is_TM)
                PB = pref * _face_flux(xp, Eps_p * eB, rB, f_TM if is_TM else f_TE, is_TM)
                add('PT', ch, trapz(PT, dkr_o))
                add('PB', ch, trapz(PB, dkr_o))

                if is_TM:
                    c0 = (n0 * xp.conj(cphi0)).real
                    cN = (nN * xp.conj(cphiN)).real
                    cs = (nm * xp.conj(cosphi_m)).real
                else:
                    c0 = (n0 * cphi0).real
                    cN = (nN * cphiN).real
                    cs = (nm * cosphi_m).real

                P0 = pref * c0 * (-(xp.abs(E0_m)**2))
                PN = pref * cN * (xp.abs(EN_p)**2)
                Ps = pref * cs * (xp.conj(Es_p + Es_m) * (Es_p - Es_m)).real
                Psp = pref * cs * (xp.conj(Eps_p + Eps_m) * (Eps_p - Eps_m)).real

                add('P0', ch, trapz(P0, dkr_f))
                add('PN', ch, trapz(PN, dkr_f))
                add('Ps', ch, trapz(Ps, dkr_s))
                add('Psp', ch, trapz(Psp, dkr_s))

        P0_acc = xp.stack(acc['P0'], -1)                            # (W, Z, 3)
        PN_acc = xp.stack(acc['PN'], -1)
        Ps_acc = xp.stack(acc['Ps'], -1)
        Psp_acc = xp.stack(acc['Psp'], -1)
        PT_acc = xp.stack(acc['PT'], -1)
        PB_acc = xp.stack(acc['PB'], -1)

        # ---- weighting C(lambda,m,o) and LEE(lambda), as in LEE.StackLEE ----
        c1 = np.ones(W) if internal_spectrum is None else np.asarray(internal_spectrum)
        c1 = conv(np.asarray(c1, dtype=float))
        results[j] = _assemble(xp, c1, Z, zm_b, P0_acc, PN_acc, Ps_acc, Psp_acc,
                               PT_acc, PB_acc)
    return results


# ------------------------------- numba backend ------------------------------
# every kr point gets the zm-independent stack coefficients, source jumps, 
# and trapezoid-weighted prefactors; then for each zm one loop over kr 
# accumulates the 12 integrals
if _HAVE_NUMBA:
    @nb.njit(cache=True, inline='always')
    def _nb_kz(q2):
        q = np.sqrt(q2)
        return -q if q.imag < 0 else q

    @nb.njit(cache=True, inline='always')
    def _nb_star(L0, L1, L2, L3, R0, R1, R2, R3):
        """Redheffer star product on (r, tp, t, rp)."""
        den = 1.0 - L3*R0
        return (L0 + L1*R0*L2/den, L1*R1/den, R2*L2/den, R3 + R2*L3*R1/den)

    @nb.njit(cache=True, inline='always')
    def _nb_iface(kz, n, c, TM):
        kzj, kz1, nj, nj1 = kz[c], kz[c+1], n[c], n[c+1]
        if TM:
            den = nj1*nj1*kzj + nj*nj*kz1
            r = (nj1*nj1*kzj - nj*nj*kz1)/den
            return r, 2*nj*nj1*kz1/den, 2*nj*nj1*kzj/den, -r
        den = kzj + kz1
        r = (kzj - kz1)/den
        return r, 2*kz1/den, 2*kzj/den, -r

    @nb.njit(cache=True, inline='always')
    def _nb_lchain(kz, n, thick, lo, hi, TM):
        """I_lo * (L_{lo+1} I_{lo+1}) * ... * (L_{hi-1} I_{hi-1})."""
        S0, S1, S2, S3 = _nb_iface(kz, n, lo, TM)
        for c in range(lo + 1, hi):
            e = np.exp(1j*kz[c]*thick[c])
            I0, I1, I2, I3 = _nb_iface(kz, n, c, TM)
            #(L_c * I_c) in closed form
            S0, S1, S2, S3 = _nb_star(S0, S1, S2, S3, e*e*I0, e*I1, I2*e, I3)
        return S0, S1, S2, S3

    @nb.njit(cache=True, inline='always')
    def _nb_channel(rL, tL, rR, tR, Ap, Am):
        Es_m = (rR*Ap - Am)/(1.0 - rL*rR)
        Es_p = rL*Es_m
        Eps_p = Es_p + Ap
        Eps_m = Es_m + Am
        E0_m = tL*Es_m
        EN_p = tR*Eps_p
        return (-(E0_m.real**2 + E0_m.imag**2),
                EN_p.real**2 + EN_p.imag**2,
                ((Es_p + Es_m).conjugate()*(Es_p - Es_m)).real,
                ((Eps_p + Eps_m).conjugate()*(Eps_p - Eps_m)).real,
                Es_m, Eps_p)

    @nb.njit(cache=True, inline='always')
    def _nb_face(U, r, f, TM):
        """Outward power through a face of the emitting layer (_face_flux)."""
        D = r*U
        if TM:
            return (f*(U - D)*(U + D).conjugate()).real
        return (f*(U + D)*(U - D).conjugate()).real

    @nb.njit(cache=True, parallel=True)
    def _nb_lee_kernel(wls, n, thick, j, d, zm, zlo, zhi, ratio, wr_full, wr_s,
                       nonabs):
        """P0, PN, Ps, Psp, PT, PB, each (W, Z, 3); channels: vertical,
        horiz. TE, horiz. TM (as StackLEE_xp). PT / PB: power leaving the
        emitting layer through its front / back face."""
        W, Nc = n.shape
        Z, Kt = zm.shape[0], ratio.shape[0]
        P0 = np.zeros((W, Z, 3)); PN = np.zeros((W, Z, 3))
        Ps = np.zeros((W, Z, 3)); Psp = np.zeros((W, Z, 3))
        PT = np.zeros((W, Z, 3)); PB = np.zeros((W, Z, 3))
        for w in nb.prange(W):
            lam = wls[w]
            nrow = n[w].copy()
            nlam = 2*np.pi*nrow/lam
            ks = nlam[j].real
            n0, nN, nj = nrow[0], nrow[Nc-1], nrow[j]
            if nonabs:
                nr = nj.real
                nlam_t = 2*np.pi*nr/lam
                nm = complex(nr)
                pref = 2*np.pi/(nr*nlam_t**2)
            else:
                nlam_t = 0.0
                nm = nj
                pref = (2*np.pi/(nj*nlam[j]**2)).real

            kz = np.empty(Nc, dtype=np.complex128)
            #per-kr records: complex [kz_m, kz_t, rpA_TM, tpA_TM, rB_TM, tB_TM,
            #rpA_TE, tpA_TE, rB_TE, tB_TE, src_v, src_hTM, src_hTE, f_TE, f_TM],
            #real weights [w0_TM, wN_TM, ws_TM, w0_TE, wN_TE, ws_TE, w_face]
            KC = np.empty((Kt, 15), dtype=np.complex128)
            KW = np.empty((Kt, 7))
            for k in range(Kt):
                kr = ratio[k]*ks
                for c in range(Nc):
                    kz[c] = _nb_kz(nlam[c]**2 - kr*kr + 0j)
                kz_m = kz[j]
                if nonabs:
                    kz_t = _nb_kz(complex(nlam_t**2 - kr*kr))
                    cm = kz_t/nlam_t
                else:
                    kz_t = kz_m
                    cm = kz_m/nlam[j]
                cphi0 = kz[0]/nlam[0]
                cphiN = kz[Nc-1]/nlam[Nc-1]
                wf = pref*kr*ks*wr_full[k]
                ws = pref*kr*ks*wr_s[k]
                KW[k, 6] = ws       #faces: kr range of the source power
                if nonabs:
                    #source power counted in the lossless window, where the
                    #emission is isotropic (see _kr_grid / StackLEE_xp)
                    ct2 = cm.real**2 + cm.imag**2
                    cj = kz_m/nlam[j]
                    if ct2 > 0.0:
                        ws *= (cj.real**2 + cj.imag**2)/ct2
                KW[k, 0] = (n0*cphi0.conjugate()).real*wf
                KW[k, 1] = (nN*cphiN.conjugate()).real*wf
                KW[k, 2] = (nm*cm.conjugate()).real*ws
                KW[k, 3] = (n0*cphi0).real*wf
                KW[k, 4] = (nN*cphiN).real*wf
                KW[k, 5] = (nm*cm).real*ws

                a0, a1, a2, a3 = _nb_lchain(kz, nrow, thick, 0, j, True)
                b0, b1, b2, b3 = _nb_lchain(kz, nrow, thick, j, Nc - 1, True)
                KC[k, 0] = kz_m; KC[k, 1] = kz_t
                KC[k, 2] = a3; KC[k, 3] = a1; KC[k, 4] = b0; KC[k, 5] = b2
                a0, a1, a2, a3 = _nb_lchain(kz, nrow, thick, 0, j, False)
                b0, b1, b2, b3 = _nb_lchain(kz, nrow, thick, j, Nc - 1, False)
                KC[k, 6] = a3; KC[k, 7] = a1; KC[k, 8] = b0; KC[k, 9] = b2
                #Weyl factor 1/kz of the dipole field, cosine in the emitting
                #medium itself (finite at grazing for an absorbing emitter)
                ic = nlam[j]/kz_m
                KC[k, 10] = _A_V*cmath.sin(cmath.acos(cm))*ic
                KC[k, 11] = _A_H*cm*ic
                KC[k, 12] = _A_H*ic
                cjm = kz_m/nlam[j]
                KC[k, 13] = (nj*cjm).conjugate()
                KC[k, 14] = cjm*nj.conjugate()

            for z in range(Z):
                zz, zl, zh = zm[z], zlo[z], zhi[z]
                P0v = P0e = P0h = PNv = PNe = PNh = 0.0
                Psv = Pse = Psh = Pspv = Pspe = Psph = 0.0
                PTv = PTe = PTh = PBv = PBe = PBh = 0.0
                for k in range(Kt):
                    wo = KW[k, 6]
                    kzm, kzt = KC[k, 0], KC[k, 1]
                    w0TM, wNTM, wsTM = KW[k, 0], KW[k, 1], KW[k, 2]
                    w0TE, wNTE, wsTE = KW[k, 3], KW[k, 4], KW[k, 5]
                    eA = np.exp(1j*(kzm*zl + kzt*(zz - zl)))
                    eB = np.exp(1j*(kzt*(zh - zz) + kzm*(d - zh)))
                    eA2, eB2 = eA*eA, eB*eB

                    #TM stacks: vertical and horizontal-TM channels
                    rL, tL = KC[k, 2]*eA2, KC[k, 3]*eA
                    rR, tR = KC[k, 4]*eB2, KC[k, 5]*eB
                    sv, sh = KC[k, 10], KC[k, 11]
                    # TM source signs: see the comment at src_v in StackLEE_xp
                    raT, rbT, fM = KC[k, 2], KC[k, 4], KC[k, 14]
                    a, b, c, e, um, vp = _nb_channel(rL, tL, rR, tR, -sv, sv)
                    P0v += w0TM*a; PNv += wNTM*b; Psv += wsTM*c; Pspv += wsTM*e
                    PTv += wo*_nb_face(um*eA, raT, fM, True)
                    PBv += wo*_nb_face(vp*eB, rbT, fM, True)
                    a, b, c, e, um, vp = _nb_channel(rL, tL, rR, tR, sh, sh)
                    P0h += w0TM*a; PNh += wNTM*b; Psh += wsTM*c; Psph += wsTM*e
                    PTh += wo*_nb_face(um*eA, raT, fM, True)
                    PBh += wo*_nb_face(vp*eB, rbT, fM, True)

                    #TE stacks: horizontal-TE channel
                    rL, tL = KC[k, 6]*eA2, KC[k, 7]*eA
                    rR, tR = KC[k, 8]*eB2, KC[k, 9]*eB
                    se = KC[k, 12]
                    a, b, c, e, um, vp = _nb_channel(rL, tL, rR, tR, -se, se)
                    P0e += w0TE*a; PNe += wNTE*b; Pse += wsTE*c; Pspe += wsTE*e
                    PTe += wo*_nb_face(um*eA, KC[k, 6], KC[k, 13], False)
                    PBe += wo*_nb_face(vp*eB, KC[k, 8], KC[k, 13], False)

                P0[w, z, 0] = P0v; P0[w, z, 1] = P0e; P0[w, z, 2] = P0h
                PN[w, z, 0] = PNv; PN[w, z, 1] = PNe; PN[w, z, 2] = PNh
                Ps[w, z, 0] = Psv; Ps[w, z, 1] = Pse; Ps[w, z, 2] = Psh
                Psp[w, z, 0] = Pspv; Psp[w, z, 1] = Pspe; Psp[w, z, 2] = Psph
                PT[w, z, 0] = PTv; PT[w, z, 1] = PTe; PT[w, z, 2] = PTh
                PB[w, z, 0] = PBv; PB[w, z, 1] = PBe; PB[w, z, 2] = PBh
        return P0, PN, Ps, Psp, PT, PB


def StackLEE_numba(wls, n, ths, eml, dm=1, pump_wl=532.0, kr_max_factor=50.0,
                   n_kr_rad=200, n_kr_evan=300, internal_spectrum=None,
                   nonabsorbing_window=True, exclude_near_field=True,
                   kr_chunk=None, zm=None):
    """
    numba version of StackLEE_xp: same arguments (wls, n, ths, eml, keywords,
    zm) and the same output dict of numpy arrays. kr_chunk is accepted and ignored
    (no (kr, wl, zm) tensors are built).
    """
    if not _HAVE_NUMBA:
        raise ImportError("numba is not installed")
    wls = np.ascontiguousarray(wls, dtype=float)
    if wls.min() <= pump_wl:
        raise ValueError("Input wavelength range cannot include pump laser "
                         "due to boundary conditions used.")
    if np.isscalar(eml):
        eml = [eml]

    n_np = np.ascontiguousarray(n, dtype=np.complex128)
    N = n_np.shape[1] - 1
    thick = np.zeros(N, dtype=float)
    thick[1:] = ths
    W = len(wls)

    ratio, wr_full, wr_s = _kr_grid(n_kr_rad, n_kr_evan, kr_max_factor,
                                    exclude_near_field)

    c1 = np.ones(W) if internal_spectrum is None else np.asarray(internal_spectrum, dtype=float)

    results = {}
    for j in eml:
        j = int(j)
        d = float(thick[j])
        z = np.ascontiguousarray(_dipole_positions(zm, j, d, dm))
        Z = len(z)
        if nonabsorbing_window:
            zlo = np.clip(z - dm / 2.0, 0.0, d)
            zhi = np.clip(z + dm / 2.0, 0.0, d)
        else:       # both phase formulas then reduce to kz_m*zm, kz_m*(d-zm)
            zlo = z.copy()
            zhi = z.copy()

        P0, PN, Ps, Psp, PT, PB = _nb_lee_kernel(
            wls, n_np, thick, j, d, z, zlo, zhi, ratio, wr_full, wr_s,
            bool(nonabsorbing_window))
        results[j] = _assemble(np, c1, Z, z, P0, PN, Ps, Psp, PT, PB)
    return results


def _assemble(xp, c1, Z, zm, P0_acc, PN_acc, Ps_acc, Psp_acc, PT_acc, PB_acc):
    """
    Weighting C(lambda,m,o) and LEE(lambda) (dipoles weighted equally).

    Keys: 'LEE(wl)', 'P0', 'PN' (W, Z, 3; channels vertical, horizontal TE,
    horizontal TM), 'zm', 'LEE(wl, zm) front' / 'back' / '' (W, Z),
    'Absolute Emitted' / 'Absolute Extracted' (W,), and the per-dipole
    'Emitted(wl, zm)' / 'Extracted(wl, zm)' (W, Z), orientation averaged and
    times internal_spectrum: their mean over zm gives the 'Absolute' values.
    'Out(wl, zm) front' / 'back' (W, Z): fraction of the emitted power that
    leaves the emitting layer through its front / back face. It differs from
    'LEE(wl, zm) front' / 'back' by what the other layers absorb, so
    1 - 'Out(wl, zm) front' - 'Out(wl, zm) back' is the fraction re-absorbed
    in the emitting layer itself.
    """
    w_vert = (c1 / Z / 3)[:, None]
    w_horiz = (c1 / Z * 2 / 3)[:, None]

    num = (w_vert * (-P0_acc[:, :, 0] + PN_acc[:, :, 0])
           + w_horiz * ((-P0_acc[:, :, 1] + PN_acc[:, :, 1])
                        + (-P0_acc[:, :, 2] + PN_acc[:, :, 2])))
    den = (w_vert * (Psp_acc[:, :, 0] - Ps_acc[:, :, 0])
           + w_horiz * ((Psp_acc[:, :, 1] - Ps_acc[:, :, 1])
                        + (Psp_acc[:, :, 2] - Ps_acc[:, :, 2])))

    O_lambda = num.sum(1)
    S0_lambda = den.sum(1)
    LZ0 = -(w_vert * P0_acc[:, :, 0]
            + w_horiz * (P0_acc[:, :, 1] + P0_acc[:, :, 2])) / den
    LZN = (w_vert * PN_acc[:, :, 0]
           + w_horiz * (PN_acc[:, :, 1] + PN_acc[:, :, 2])) / den
    OT = (w_vert * PT_acc[:, :, 0]
          + w_horiz * (PT_acc[:, :, 1] + PT_acc[:, :, 2])) / den
    OB = (w_vert * PB_acc[:, :, 0]
          + w_horiz * (PB_acc[:, :, 1] + PB_acc[:, :, 2])) / den

    return {'LEE(wl)': O_lambda / S0_lambda,
            'P0': P0_acc,
            'PN': PN_acc,
            'zm': zm,
            'LEE(wl, zm) front': LZ0,
            'LEE(wl, zm) back': LZN,
            'LEE(wl, zm)': LZ0 + LZN,
            'Out(wl, zm) front': OT,
            'Out(wl, zm) back': OB,
            'Absolute Emitted': 0.5 * S0_lambda,
            'Absolute Extracted': 0.5 * O_lambda,
            'Emitted(wl, zm)': 0.5 * Z * den,
            'Extracted(wl, zm)': 0.5 * Z * num}


# ------------------------------- entry points --------------------------------
BACKENDS = ('auto', 'numpy', 'numba', 'torch')


def _resolve_backend(backend):
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
    if backend != 'auto':
        return backend
    try:
        import torch
        if torch.cuda.is_available():
            return 'torch'
    except ImportError:
        pass
    return 'numba' if _HAVE_NUMBA else 'numpy'


def StackLEE(wls, mats, ths, eml, n_inc=1, n_sub=1, backend='auto', device=None,
             return_numpy=True, n=None, **kw):
    """
    Light-extraction efficiency of dipoles in layer(s) `eml` of a stack.

    wls, mats, ths, n_inc, n_sub : as in TMM / nkLoader.construct_n
    eml     : int or list of int, index into the padded thickness array
              (mats[k] -> k+1), as in StackLEE_xp
    backend : 'auto' (default), 'numpy', 'numba' or 'torch' (see module doc)
    device  : torch device (torch backend only); 'cuda' if available
    return_numpy : torch backend only, convert outputs to numpy
    n       : optional precomputed (N_wl, len(mats)+2) index matrix; when given,
              mats / n_inc / n_sub are not used
    Extra keyword arguments (dm, pump_wl, kr_max_factor, n_kr_rad, n_kr_evan,
    internal_spectrum, nonabsorbing_window, exclude_near_field, kr_chunk, zm)
    are forwarded. Returns {eml: dict of results} (keys: see _assemble).
    """
    wls = np.asarray(wls, dtype=float)
    if n is None:
        from Eos.Optics.nkLoader import construct_n
        N = len(mats) + 1
        n = construct_n(wls, mats, n_inc, n_sub, len(wls), N)

    backend = _resolve_backend(backend)
    if backend == 'numba':
        return StackLEE_numba(wls, n, ths, eml, **kw)
    if backend == 'numpy':
        return StackLEE_xp(np, np.asarray, wls, n, ths, eml, **kw)

    import torch
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    conv = lambda a: torch.as_tensor(np.asarray(a), device=device)

    res = StackLEE_xp(torch, conv, wls, n, ths, eml, **kw)
    if return_numpy:
        res = {j: {k: v.detach().cpu().numpy() for k, v in r.items()}
               for j, r in res.items()}
    return res


def _to_numpy(a):
    return a.detach().cpu().numpy() if hasattr(a, 'detach') else np.asarray(a)


def StackLEEOnMesh(wls, mats, ths, x, active_indices=None, n_inc=1, n_sub=1,
                   backend='auto', device=None, n=None, x_offset=0.0,
                   profile=None, **kw):
    """
    LEE of dipoles placed on a predefined position mesh (e.g. cfg['x'] from
    Structure), the LEE counterpart of TMM.StackActiveOnMesh.

    Parameters
    ----------
    wls, mats, ths, n_inc, n_sub, backend, device, n : as in StackLEE
    x : 1D array
        positions in nm; x = x_offset is the top of mats[0]. Points are
        assigned to layers exactly as in TMM.StackActiveOnMesh (see
        TMM.assign_mesh_layers for interface nodes). Points outside the stack
        or outside active_indices get zeros.
    active_indices : None, int or list of int
        0-based indices into mats of the emitting layers (note: StackLEE's
        eml is 1-based). None evaluates every layer.
    x_offset : float, position in x (nm) of the top of mats[0]
    profile : None, (N_x,) or (N_wl, N_x) array
        emitter density / emission rate on the mesh, used only to weight
        'LEE(wl)', 'Emitted(wl)' and 'Extracted(wl)'. None = uniform.
    **kw : dm (width of the non-absorbing window, nm), pump_wl,
        kr_max_factor, n_kr_rad, n_kr_evan, internal_spectrum,
        nonabsorbing_window, exclude_near_field, kr_chunk

    Returns
    -------
    dict of numpy arrays
      'LEE(wl, x)', 'LEE(wl, x) front', 'LEE(wl, x) back' : (N_wl, N_x)
      'Out(wl, x) front', 'Out(wl, x) back' : (N_wl, N_x), fraction of the
          emitted power leaving the emitting layer through its front / back
          face (escape plus absorption in the other layers); one minus their
          sum is re-absorbed in the emitting layer
      'Emitted(wl, x)', 'Extracted(wl, x)' : (N_wl, N_x), per dipole,
          orientation averaged (times internal_spectrum)
      'P0', 'PN' : (N_wl, N_x, 3) per dipole channel
      'Emitted(wl)', 'Extracted(wl)' : (N_wl,), integrals over x (nm) of
          profile * Emitted / Extracted (trapezoid rule within each layer)
      'LEE(wl)' : (N_wl,) = Extracted(wl) / Emitted(wl)
      'layer' : (N_x,) 0-based index into mats of each point, -1 if not
          evaluated
    """
    from Eos.Optics.TMM import assign_mesh_layers

    wls = np.atleast_1d(np.asarray(wls, dtype=float))
    x = np.asarray(x, dtype=float) - x_offset
    W, X = len(wls), len(x)
    if n is None:
        from Eos.Optics.nkLoader import construct_n
        N = len(mats) + 1
        n = construct_n(wls, mats, n_inc, n_sub, W, N)

    layer, wanted, bounds = assign_mesh_layers(x, ths, active_indices)
    zm = {int(a): x[layer == a] - bounds[a-1] for a in wanted if (layer == a).any()}

    out = {k: np.zeros((W, X)) for k in ('LEE(wl, x)', 'LEE(wl, x) front',
                                         'LEE(wl, x) back', 'Emitted(wl, x)',
                                         'Extracted(wl, x)', 'Out(wl, x) front',
                                         'Out(wl, x) back')}
    out['P0'] = np.zeros((W, X, 3))
    out['PN'] = np.zeros((W, X, 3))
    keymap = {'LEE(wl, x)': 'LEE(wl, zm)', 'LEE(wl, x) front': 'LEE(wl, zm) front',
              'LEE(wl, x) back': 'LEE(wl, zm) back', 'Emitted(wl, x)': 'Emitted(wl, zm)',
              'Extracted(wl, x)': 'Extracted(wl, zm)', 'P0': 'P0', 'PN': 'PN',
              'Out(wl, x) front': 'Out(wl, zm) front',
              'Out(wl, x) back': 'Out(wl, zm) back'}

    w_x = np.zeros(X)                     # trapezoid weights within each layer
    if zm:
        res = StackLEE(wls, mats, ths, list(zm), backend=backend, device=device,
                       n=n, zm=zm, **kw)
        for a in zm:
            sel = layer == a
            for k_out, k_in in keymap.items():
                out[k_out][:, sel] = _to_numpy(res[a][k_in])
            xa = zm[a]
            if len(xa) > 1:
                h = 0.5*np.abs(np.diff(xa))
                wa = np.zeros(len(xa))
                wa[:-1] += h
                wa[1:] += h
            else:
                wa = np.ones(1)
            w_x[sel] = wa

    wgt = w_x if profile is None else np.asarray(profile, dtype=float)*w_x
    wgt = np.broadcast_to(wgt, (W, X))
    out['Emitted(wl)'] = (wgt*out['Emitted(wl, x)']).sum(1)
    out['Extracted(wl)'] = (wgt*out['Extracted(wl, x)']).sum(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        out['LEE(wl)'] = out['Extracted(wl)']/out['Emitted(wl)']
    out['layer'] = np.where(layer > 0, layer - 1, -1)
    return out