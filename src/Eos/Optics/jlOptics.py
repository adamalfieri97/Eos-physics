# -*- coding: utf-8 -*-
"""
The optics of Structure.py, computed by the Julia package EosOptics (julia/EosOptics).

Each function has the name, arguments and return value of the Python implementation it
stands in for, so the two are interchangeable:

    StackFast, StackActiveOnMesh    Eos.Optics.TMM
    StackLEEOnMesh                  Eos.Optics.LEE
    RecyclingKernelOnMesh           Eos.Optics.Recycling
    get_vRS                         Eos.Optics.absorptionEmission

The Python side evaluates the materials (nkLoader.construct_n, so any material works,
Python callables included) and hands Julia plain arrays; no physics happens here.

One difference: in StackLEEOnMesh, `backend` 'auto' (default) or 'julia' runs Julia. Naming
a Python backend ('numpy', 'numba', 'torch') runs Eos.Optics.LEE, e.g. to use a GPU.

Julia starts at the first call. It uses one thread unless PYTHON_JULIACALL_THREADS ('auto'
or a number) and PYTHON_JULIACALL_HANDLE_SIGNALS='yes' are set before juliacall is first
imported; the LEE is then spread over the threads.
"""
import os

import numpy as np

from Eos.Optics.nkLoader import construct_n

_EO = None


def _julia():
    """EosOptics, loaded once."""
    global _EO
    if _EO is None:
        from juliacall import Main as jl
        jl.seval("import EosOptics")
        _EO = jl.EosOptics
    return _EO


def _threaded():
    # threaded Julia code inside Python can crash unless Julia handles the signals
    from juliacall import Main as jl
    return (os.environ.get("PYTHON_JULIACALL_HANDLE_SIGNALS") == "yes"
            and int(jl.seval("Threads.nthreads()")) > 1)


def _call(name, *args, **kw):
    """EosOptics.<name>(...); a complaint about the arguments becomes a ValueError."""
    from juliacall import JuliaError, Main as jl
    f = getattr(_julia(), name)
    kw = {k: v.item() if isinstance(v, np.generic) else v for k, v in kw.items()}
    try:
        return f(*args, **kw)
    except JuliaError as e:
        if jl.isa(e.exception, jl.seval("Union{ArgumentError, DimensionMismatch}")):
            raise ValueError(str(e.exception.msg)) from e
        raise


def _np(a):
    """Julia array -> a numpy array of its own (C order)."""
    return np.array(a, order="C")


def _floats(a):
    return np.atleast_1d(np.asarray(a, dtype=float))


def _index(wls, mats, n_inc, n_sub, n=None):
    """The (N_wl, len(mats) + 2) index matrix EosOptics takes; `n`: the same, already computed."""
    if n is None:
        n = construct_n(wls, mats, n_inc, n_sub, len(wls), len(mats) + 1)
    return np.asarray(n, dtype=complex)


def _columns(active_indices):
    """0-based layers -> columns of the index matrix, counted from 1 (column 1 = incident medium)."""
    if active_indices is None:
        return None
    from juliacall import Main as jl, convert
    return convert(jl.seval("Vector{Int}"), [int(i) + 2 for i in np.atleast_1d(active_indices)])


# =============================================================================
# plane waves
# =============================================================================
def StackFast(lamb, mats, thicknesses, n_inc=1, n_sub=1, phi=0, TM=True, results='all', sweep=None):
    """R, T, A of a stack; see Eos.Optics.TMM.StackFast."""
    if results not in ('all', 'A', 'T', 'R'):
        raise ValueError(f"results must be 'all', 'A', 'T' or 'R' (got {results!r})")
    lamb = _floats(lamb)
    if sweep is not None:
        s, d = int(sweep[0]), _floats(sweep[1])
        if not 0 <= s < len(mats):
            raise ValueError("sweep layer index out of range")
        sweep = (s + 2, d)
    r = _call("stack_rta", lamb, _index(lamb, mats, n_inc, n_sub), _floats(thicknesses),
              phi=float(phi), TM=bool(TM), sweep=sweep)
    if results == 'all':
        return _np(r.R), _np(r.T), _np(r.A)
    return _np(getattr(r, results))


def StackActiveOnMesh(lamb, mats, thicknesses, x, active_indices=None, n_inc=1, n_sub=1, n=0, x_offset=0.0):
    """Absorption profile Q(x) [1/nm] on a mesh; see Eos.Optics.TMM.StackActiveOnMesh."""
    scalar_wl = np.isscalar(lamb)
    lamb = _floats(lamb)
    n = n.T if isinstance(n, np.ndarray) else None                # there: (len(mats) + 2, N_wl)
    Q = _np(_call("stack_active_on_mesh", lamb, _index(lamb, mats, n_inc, n_sub, n), _floats(thicknesses),
                  _floats(x), active=_columns(active_indices), x_offset=float(x_offset), threaded=_threaded()))
    return Q[0] if scalar_wl else Q


# =============================================================================
# emission
# =============================================================================
def StackLEEOnMesh(wls, mats, ths, x, active_indices=None, n_inc=1, n_sub=1, backend='auto', device=None,
                   n=None, x_offset=0.0, profile=None, **kw):
    """Light-extraction efficiency of dipoles on a mesh; see Eos.Optics.LEE.StackLEEOnMesh."""
    if backend not in ('auto', 'julia'):
        from Eos.Optics import LEE
        return LEE.StackLEEOnMesh(wls, mats, ths, x, active_indices, n_inc, n_sub, backend=backend,
                                  device=device, n=n, x_offset=x_offset, profile=profile, **kw)
    kw.pop('kr_chunk', None)                                      # memory chunks of the numpy / torch code
    if kw.get('internal_spectrum') is not None:
        kw['internal_spectrum'] = _floats(kw['internal_spectrum'])
    wls, x = _floats(wls), _floats(x)
    r = _call("stack_lee_on_mesh", wls, _index(wls, mats, n_inc, n_sub, n), _floats(ths), x,
              active=_columns(active_indices), x_offset=float(x_offset), threaded=_threaded(), **kw)
    out = {'LEE(wl, x)': _np(r.LEE), 'LEE(wl, x) front': _np(r.LEE_front), 'LEE(wl, x) back': _np(r.LEE_back),
           'Emitted(wl, x)': _np(r.emitted), 'Extracted(wl, x)': _np(r.extracted),
           'P0': _np(r.P0), 'PN': _np(r.PN)}
    layer = np.asarray(r.col) - 2                                 # 0-based layer
    layer[layer < 0] = -1

    # integrals over x: trapezoid rule within each layer
    w = np.zeros(len(x))
    for a in np.unique(layer[layer >= 0]):
        sel = np.flatnonzero(layer == a)
        h = 0.5*np.abs(np.diff(x[sel]))
        w[sel] = np.append(h, 0.0) + np.insert(h, 0, 0.0) if len(sel) > 1 else 1.0
    w = w if profile is None else np.asarray(profile, dtype=float)*w
    out['Emitted(wl)'] = (w*out['Emitted(wl, x)']).sum(1)
    out['Extracted(wl)'] = (w*out['Extracted(wl, x)']).sum(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        out['LEE(wl)'] = out['Extracted(wl)']/out['Emitted(wl)']
    out['layer'] = layer
    return out


def RecyclingKernelOnMesh(wls, n, ths, x, active_index, weights, x_offset=0.0, **kw):
    """Photon-recycling kernel on a mesh; see Eos.Optics.Recycling.RecyclingKernelOnMesh."""
    r = _call("recycling_kernel_on_mesh", _floats(wls), np.asarray(n, dtype=complex), _floats(ths), _floats(x),
              int(active_index) + 2, _floats(weights), x_offset=float(x_offset), **kw)
    out = {k: _np(getattr(r, k)) for k in ('M', 'H', 'front', 'back', 'reabs', 'lost')}
    out['nodes'] = _np(r.nodes) - 1                               # 0-based
    return out


def get_vRS(hv, nk, ni, T=293.0):
    """(k2, sE) from van Roosbroeck-Shockley; see Eos.Optics.absorptionEmission.get_vRS."""
    r = _call("van_roosbroeck_shockley", _floats(hv), np.atleast_1d(np.asarray(nk, dtype=complex)), float(ni),
              T=float(T))
    return float(r.k2), _np(r.sE)
