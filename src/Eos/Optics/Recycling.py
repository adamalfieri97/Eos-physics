# -*- coding: utf-8 -*-
"""
Photon-recycling (reabsorption) kernel of an emitting layer, from ray optics.

    M[i, j] = probability that a photon emitted in mesh box j of the emitting
              layer is absorbed again in box i of the same layer

so the extra generation per area in box i is  sum_j M[i, j] R_j H_j, with
R_j = k2 (n p - ni^2) the radiative rate and H the box lengths.

The emitting layer is treated as a slab of thickness d with absorption
alpha(E) = 4 pi k / lambda and the REAL part of its index; emission is
isotropic, incoherent and unpolarised. A photon travels in a straight line
and is attenuated by exp(-alpha s / mu); at the two faces of the slab it is
reflected with the reflectance of everything above / below the layer, at its
angle and polarisation. Those reflectances (and the transmittances into the
incident medium and the substrate) come from the coherent scattering-matrix
chain of LEE.py, so thin transport layers keep their interference and
frustrated total internal reflection, and absorption in them is lost light.
Interference inside the emitting layer itself is ignored (ray optics).

Two parts:
  * direct path (no reflection): exact for a slab, integrated over angle in
    closed form with the exponential integral E3;
  * light reflected at least once: the multiple-reflection series summed in
    closed form per direction cosine mu (Gauss-Legendre in mu, split at the
    critical angles of the other media) and per polarisation.
Same physics as the TRPL simulator's ray-optics kernel, with the coherent
stack reflectances in place of an incoherent Fresnel stack.

Units: wavelengths and positions in nm.
"""
import numpy as np
from scipy.special import exp1

from Eos.Optics.LEE import _form_I, _chain


def _E3(x):
    """exponential integral E3(x), x >= 0 (E3(0) = 1/2)"""
    x = np.asarray(x, dtype=float)
    out = np.full(x.shape, 0.5)
    pos = x > 0
    xp = x[pos]
    out[pos] = 0.5 * ((1.0 - xp) * np.exp(-xp) + xp * xp * exp1(xp))
    return out


def _gauss_legendre(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


def _mu_nodes(n_a, n_other, n_mu):
    """Gauss-Legendre nodes / weights on mu in (0, 1), split at the critical
    angles of the other media (index n_other < n_a)"""
    br = [0.0, 1.0] + [np.sqrt(1.0 - (m / n_a) ** 2) for m in n_other if 0 < m < n_a]
    br = np.unique(np.round(br, 14))
    xg, wg = _gauss_legendre(n_mu)
    mu, w = [], []
    for a0, a1 in zip(br[:-1], br[1:]):
        if a1 - a0 < 1e-9:
            continue
        mu.append(a0 + (a1 - a0) * xg)
        w.append((a1 - a0) * wg)
    return np.concatenate(mu), np.concatenate(w)


def _stack_RT(wl, nrow, thick, c, mu):
    """
    Reflectance / transmittance at the two faces of the emitting layer (column
    c of nrow, its index replaced by its real part), for direction cosines mu
    inside the layer. Returns dict of (2, len(mu)) arrays, axis 0 = (TM, TE):
    Rf, Rb (reflectance back into the layer at the front / back face) and
    Tf, Tb (power transmitted into the incident medium / substrate).
    """
    nn = np.array(nrow, dtype=complex)
    n_a = nn[c].real
    nn[c] = n_a
    k0 = 2 * np.pi / wl
    kr = k0 * n_a * np.sqrt(1.0 - mu ** 2)                          # (Mu,)
    kz = np.sqrt((k0 * nn[None, :]) ** 2 - kr[:, None] ** 2 + 0j)   # (Mu, C)
    kz = np.where(kz.imag < 0, -kz, kz)
    eL = np.exp(1j * kz * thick[None, :])
    I_TM, I_TE = _form_I(kz, nn[None, :])
    C = len(nn)
    cos_a = mu
    out = {k: np.zeros((2, len(mu))) for k in ('Rf', 'Rb', 'Tf', 'Tb')}
    for p, (I, TM) in enumerate(((I_TM, True), (I_TE, False))):
        up = _chain(I, 0.0, eL, 0, c)          # columns 0..c; rp: reflection seen from c
        dn = _chain(I, 0.0, eL, c, C - 1)      # columns c..C-1; r: reflection seen from c
        out['Rf'][p] = np.abs(up[3]) ** 2
        out['Rb'][p] = np.abs(dn[0]) ** 2
        for key, t, col in (('Tf', up[1], 0), ('Tb', dn[2], C - 1)):
            cos_o = kz[:, col] / (k0 * nn[col])
            fac = (nn[col] * np.conj(cos_o)).real if TM else (nn[col] * cos_o).real
            out[key][p] = np.clip(fac * np.abs(t) ** 2 / (n_a * cos_a), 0.0, None)
    return out


def recycling_kernel(wls, n, ths, c, edges, weights, n_mu=32, s_min=1e-7):
    """
    Reabsorption kernel of layer column c of n on boxes with the given edges.

    wls     : (W,) wavelengths [nm]
    n       : (W, C) complex index, columns = incident medium, layers, substrate
    ths     : (C-2,) layer thicknesses [nm] (columns 1 .. C-2)
    c       : column of the emitting layer (1 <= c <= C-2)
    edges   : (B+1,) box edges [nm] inside the layer, from 0 to its thickness
    weights : (W,) emission weights of the wavelength points (any scale;
              normalised here), e.g. internal spectrum x energy step
    n_mu    : Gauss-Legendre points per mu segment. The reflected part converges
              slowly near grazing emission: 32 points close the photon balance
              to ~1e-4 (8: ~1e-3; the direct part is exact)
    s_min   : wavelength points with a normalised weight below this are skipped

    Returns dict:
      'M'      (B, B)  M[i, j] = P(emitted in box j -> absorbed in box i)
      'front'  (B,)    probability of leaving into the incident medium
      'back'   (B,)    probability of leaving into the substrate
      'reabs'  (B,)    column sums of M (reabsorbed in the layer)
      'lost'   (B,)    1 - reabs - front - back (absorbed in the other layers)
    """
    wls = np.atleast_1d(np.asarray(wls, dtype=float))
    n = np.asarray(n, dtype=complex)
    C = n.shape[1]
    if not 1 <= c <= C - 2:
        raise ValueError(f"emitting column c = {c} must be a layer column (1..{C-2})")
    thick = np.zeros(C)
    thick[1:-1] = np.asarray(ths, dtype=float)
    edges = np.asarray(edges, dtype=float)
    d = thick[c]
    if abs(edges[0]) > 1e-9 or abs(edges[-1] - d) > 1e-6 * max(d, 1.0) or np.any(np.diff(edges) <= 0):
        raise ValueError("edges must increase from 0 to the layer thickness")
    B = len(edges) - 1
    w = np.diff(edges)
    xl, xr = edges[:-1], edges[1:]

    sw = np.asarray(weights, dtype=float)
    sw = sw / sw.sum()
    M = np.zeros((B, B))
    Pf = np.zeros(B)
    Pb = np.zeros(B)
    dist = np.abs(edges[:, None] - edges[None, :])                  # (B+1, B+1)
    # the direct part is linear in E3(alpha |e_a - e_b|) / alpha: accumulate it over the wavelengths
    # on the distinct distances only (graded meshes repeat most of them)
    du, inv = np.unique(np.round(dist, 9), return_inverse=True)
    Gs = np.zeros(len(du))
    s_dir = 0.0                                 # weight of the wavelengths with a direct part
    # reflected part: (B, Mu) x (Mu, B) products, stacked over wavelengths into one matmul per chunk
    left, right, ncol = [], [], 0

    def flush():
        nonlocal M, left, right, ncol
        if left:
            M += np.hstack(left) @ np.vstack(right)
        left, right, ncol = [], [], 0

    for iw in range(len(wls)):
        if not sw[iw] > s_min:
            continue
        wl = wls[iw]
        n_a, k_a = n[iw, c].real, n[iw, c].imag
        alpha = 4 * np.pi * max(k_a, 0.0) / wl                      # 1/nm
        mu, wmu = _mu_nodes(n_a, [n[iw, k].real for k in range(C) if k != c], n_mu)
        RT = _stack_RT(wl, n[iw], thick, c, mu)

        #---direct path, closed form (E3)--------------------------------------
        if alpha * d > 1e-12:
            Gs += (sw[iw] / alpha) * _E3(alpha * du)
            s_dir += sw[iw]
        else:
            alpha = 0.0

        #---reflected light: multiple-reflection series per mu, polarisation-----
        a = alpha / mu                                              # (Mu,)
        ead = np.exp(-a * d)
        aw = a[:, None] * w[None, :]                                # (Mu, B)
        tI = -np.expm1(-aw)                                         # absorbed crossing a box
        with np.errstate(invalid='ignore', divide='ignore'):
            cI = np.where(aw > 1e-8, tI / np.where(aw > 0, aw, 1.0), 1 - aw / 2)
        U = np.exp(-a[:, None] * (d - xr[None, :])) * cI            # emitted down, reaching the back face
        Dn = np.exp(-a[:, None] * xl[None, :]) * cI                 # emitted up, reaching the front face
        AD = np.exp(-a[:, None] * (d - xr[None, :])) * tI           # beam from the back face, absorbed in box
        AU = np.exp(-a[:, None] * xl[None, :]) * tI                 # beam from the front face

        Rf, Rb, Tf, Tb = RT['Rf'], RT['Rb'], RT['Tf'], RT['Tb']     # (2, Mu)
        q = 1.0 / (1.0 - Rf * Rb * ead ** 2)
        # 1/4 = 1/2 (polarisation average) x 1/2 (up / down)
        c1 = 0.25 * (Rb * q).sum(0);            c2 = 0.25 * (Rb * q * Rf * ead).sum(0)
        c3 = 0.25 * (Rf * q).sum(0);            c4 = 0.25 * (Rf * q * Rb * ead).sum(0)
        f1 = 0.25 * (Rb * ead * Tf * q).sum(0); f2 = 0.25 * (Tf * q).sum(0)
        b1 = 0.25 * (Tb * q).sum(0);            b2 = 0.25 * (Rf * ead * Tb * q).sum(0)

        wg = sw[iw] * wmu                                           # (Mu,)
        ka = U * c1[:, None] + Dn * c4[:, None]                     # leaves the back face upwards
        kb = U * c2[:, None] + Dn * c3[:, None]                     # leaves the front face downwards
        left  += [(AD * wg[:, None]).T, (AU * wg[:, None]).T]
        right += [ka, kb]
        ncol  += 2 * len(mu)
        if ncol >= 4096:
            flush()
        Pf += wg @ (U * f1[:, None] + Dn * f2[:, None])
        Pb += wg @ (U * b1[:, None] + Dn * b2[:, None])

    flush()
    if s_dir > 0:
        G = Gs[inv].reshape(dist.shape)
        M += 0.5 * (G[1:, :-1] - G[1:, 1:] - G[:-1, :-1] + G[:-1, 1:]) / w[None, :]
        M[np.diag_indices(B)] += s_dir
    reabs = M.sum(0)
    return {'M': M, 'front': Pf, 'back': Pb, 'reabs': reabs, 'lost': 1.0 - reabs - Pf - Pb}


def RecyclingKernelOnMesh(wls, n, ths, x, active_index, weights, x_offset=0.0, **kw):
    """
    recycling_kernel on the nodes of a position mesh (e.g. Structure.cfg['x']).

    x            : (N_x,) positions [nm]; x = x_offset is the top of the first
                   stack layer (as in StackLEEOnMesh)
    active_index : 0-based index of the emitting layer in the stack (column
                   active_index + 1 of n)
    The nodes are assigned to layers as in TMM.StackActiveOnMesh (duplicated
    interface nodes split between the two layers). Each node of the emitting
    layer gets the box between the midpoints to its neighbours, clipped to the
    layer (the box lengths of the PDD solver).

    Returns the dict of recycling_kernel with 'M' as (N_x, N_x) and the
    per-box arrays as (N_x,) (zero outside the layer), plus 'nodes' (indices
    of the layer's nodes) and 'H' (box lengths [nm]).
    """
    from Eos.Optics.TMM import assign_mesh_layers

    x = np.asarray(x, dtype=float) - x_offset
    layer, _, bounds = assign_mesh_layers(x, ths, [active_index])
    nodes = np.flatnonzero(layer == active_index + 1)
    if len(nodes) < 2:
        raise ValueError("the emitting layer needs at least two mesh nodes")
    z = x[nodes] - bounds[active_index]
    d = float(np.asarray(ths, dtype=float)[active_index])
    edges = np.concatenate([[0.0], 0.5 * (z[1:] + z[:-1]), [d]])
    res = recycling_kernel(wls, n, ths, active_index + 1, edges, weights, **kw)

    X = len(x)
    out = {'M': np.zeros((X, X)), 'nodes': nodes, 'H': np.zeros(X)}
    out['M'][np.ix_(nodes, nodes)] = res['M']
    out['H'][nodes] = np.diff(edges)
    for key in ('front', 'back', 'reabs', 'lost'):
        out[key] = np.zeros(X)
        out[key][nodes] = res[key]
    return out
