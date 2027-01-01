# -*- coding: utf-8 -*-
"""
Optional numba acceleration for Eos.

numba is an optional dependency. When it is importable, the integrals in
carrierStats are compiled with it; otherwise the numpy implementations are used. Results are the same either way (to floating point
round-off), so numba only changes speed.

Turning numba off
-----------------
* (Eos.Optics.TMM and LEE have their own switches: using_numba, backend.)
* Set the environment variable ``EOS_DISABLE_NUMBA=1`` before importing
  Eos, or
* call ``Eos._numba.set_enabled(False)`` at runtime (e.g. to compare the
  numba and numpy paths). ``set_enabled(True)`` turns it back on, if numba is
  installed.

Compiled kernels are cached on disk (``cache=True``), so the compile cost is
paid once per machine, not once per process.
"""
import os

try:
    import numba as _numba
    NUMBA_AVAILABLE = True
except ImportError:                      # pragma: no cover - depends on env
    _numba = None
    NUMBA_AVAILABLE = False

_DISABLED_BY_ENV = os.environ.get('EOS_DISABLE_NUMBA', '0').strip().lower() \
                   in ('1', 'true', 'yes', 'on')

ENABLED = NUMBA_AVAILABLE and not _DISABLED_BY_ENV


def set_enabled(flag: bool = True) -> bool:
    """Turn the numba code paths on or off. Returns the resulting state."""
    global ENABLED
    ENABLED = bool(flag) and NUMBA_AVAILABLE
    return ENABLED


def enabled() -> bool:
    """True when the numba code paths are in use."""
    return ENABLED


def _identity_decorator(*args, **kwargs):
    # Supports both @deco and @deco(...) forms.
    if len(args) == 1 and callable(args[0]) and not kwargs:
        return args[0]
    return lambda f: f


def njit(*args, **kwargs):
    """numba.njit with Eos's defaults, or a no-op when numba is missing.

    Defaults: cache=True, error_model='numpy' (x/0 gives inf/nan like numpy
    instead of raising ZeroDivisionError).
    """
    if not NUMBA_AVAILABLE:
        return _identity_decorator(*args, **kwargs)
    kwargs.setdefault('cache', True)
    kwargs.setdefault('error_model', 'numpy')
    return _numba.njit(*args, **kwargs)


def vectorize(signatures, **kwargs):
    """numba.vectorize (cpu target, cached), or a no-op when numba is missing."""
    if not NUMBA_AVAILABLE:
        return lambda f: f
    kwargs.setdefault('cache', True)
    return _numba.vectorize(signatures, **kwargs)


prange = _numba.prange if NUMBA_AVAILABLE else range
