"""End-to-end checks of Structure: `pytest tests` (the optics have their own tests in julia/EosOptics/test)."""
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "examples"))
from pl_simulation import build
from Eos import Structure as S


def test_cwpl_and_trpl():
    res = build(n_kr_rad=200).run_pdd()
    Ipl = np.asarray(res["cwpl"]["Ipl"])
    assert Ipl.shape == (101, 4) and np.isfinite(Ipl).all()
    total = np.trapezoid(Ipl, res["cwpl"]["E"], axis=0)
    assert (np.diff(total) > 0).all()                       # more light in, more light out
    absorbed_max = 1e-9 * 532 / (6.62607004e-34 * 299792458) * res["cwpl"]["P"]
    assert (total < absorbed_max).all()                     # fewer photons out than in
    y = np.asarray(res["trpl"]["Ipl"])
    assert y.shape[1] == 3 and np.isfinite(y).all() and (y[-1] < y.max(axis=0)).all()


def test_python_and_julia_optics_agree():
    a = build(n_kr_rad=200)
    S.use_optics("python")
    try:
        b = build(n_kr_rad=200)
    finally:
        S.use_optics("julia")
    assert np.allclose(a.Px_profiles[0], b.Px_profiles[0], rtol=1e-6)
    assert np.allclose(a.ipl_int, b.ipl_int, rtol=1e-6, atol=1e-9 * abs(a.ipl_int).max())


def test_unknown_material_is_an_error():
    from Eos.Optics.nkDataclass import nk_data
    with pytest.raises(KeyError):
        nk_data(None, "not a material")
