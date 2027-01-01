# -*- coding: utf-8 -*-
"""
Regenerate the reference outputs that test/test_nk.jl checks the ports of
nkLoader.py, nkDataclass.py and nkBuilder.py against.

Writes plain whitespace-separated text into test/reference/nk/ (complex arrays
as <name>_re.txt and <name>_im.txt).

    python julia/EosOptics/test/make_nk_reference.py

Needs numpy, scipy and pandas.
"""
import importlib.util
import io
import pathlib
import sys
import types

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[2]
OPT = REPO / "src" / "Eos" / "Optics"
OUT = HERE / "reference" / "nk"
OUT.mkdir(parents=True, exist_ok=True)


def load(name, path, source=None):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    if source is None:
        spec.loader.exec_module(mod)
    else:
        exec(compile(source, str(path), "exec"), mod.__dict__)
    return mod


# nkDataclass imports `Eos.Optics.nkLoader`: register the loaded file under that name
for pkg in ("Eos", "Eos.Optics"):
    sys.modules.setdefault(pkg, types.ModuleType(pkg))
nkL = load("Eos.Optics.nkLoader", OPT / "nkLoader.py")
nkD = load("Eos.Optics.nkDataclass", OPT / "nkDataclass.py")

nkB = load("nkBuilder", OPT / "nkBuilder.py")


def save(name, a):
    a = np.asarray(a)
    if np.iscomplexobj(a):
        np.savetxt(OUT / f"{name}_re.txt", np.atleast_1d(a.real), fmt="%.17e")
        np.savetxt(OUT / f"{name}_im.txt", np.atleast_1d(a.imag), fmt="%.17e")
    else:
        np.savetxt(OUT / f"{name}.txt", np.atleast_1d(a), fmt="%.17e")


# ---------------------------------------------------------------- nkLoader --
wl = np.linspace(400.0, 820.0, 43)
save("wl", wl)
for mat in ("GaAs",):
    save("idx_" + mat.replace(":", "_"), nkL.get_index(mat, wl))
lam, nk = nkL.get_index("InAs", None, interp=False)
save("raw_InAs_wl", lam)
save("raw_InAs_nk", nk)

E = np.linspace(1.6, 3.0, 29)
save("E", E)
save("alpha_GaAs_E", nkL.get_alpha("GaAs")(E))

wl_a = np.linspace(700.0, 800.0, 21)
save("wl_a", wl_a)
save("algaas_030", nkL.AlGaAs(0.30, wl_a))
save("algaas_022", nkL.AlGaAs(0.22, wl_a))
save("algaas_005", nkL.AlGaAs(0.05, wl_a))
save("algaas_045_table", nkL.AlGaAs(0.45))
save("algaas_alpha_E", nkL.AlGaAs(0.30, get_alpha=True)(E[E < 1.75]))
save("algaas_alpha_lam", nkL.AlGaAs(0.30, wl_a, get_alpha=True, alpha_interp_E=False))

save("ema", nkL.EMA("GaAs", 0.3, wl))

arr_wl = np.array([820.0, 400.0, 600.0])           # unsorted on purpose
arr_nk = np.array([1.5 + 0.01j, 2.0 + 0.5j, 1.8 + 0.1j])
def cauchy(E, a, b): return a + b * E**2 + 0.001j * E
model = nkD.nk_parametric_model(cauchy, (1.4, 0.01))
save("nkdata_array", nkD.nk_data(arr_wl, arr_nk)(wl))
save("nkdata_GaAs", nkD.nk_data(None, "GaAs")(wl))
save("param_model", model(wl))
save("construct_n", nkL.construct_n(wl, ["GaAs", nkD.nk_data(arr_wl, arr_nk), model, 2.0],
                                    1.0, "GaAs", len(wl), 5))

# --------------------------------------------------------------- nkBuilder --
hv = np.linspace(1.2, 3.2, 161)
hv_nu = np.sort(np.concatenate([np.linspace(1.0, 2.0, 40), np.geomspace(2.05, 4.0, 37)]))
save("hv", hv)
save("hv_nu", hv_nu)

Eg = np.array([1.50, 1.55, 1.62])
save("alpha_continuum", nkB.alpha_continuum(hv, np.array([1.0, 2.0, 3.0]), Eg,
                                            np.array([0.01, 0.02, 0.03])))
save("alpha_continuum_th", nkB.alpha_continuum(hv, 2.0, 1.5, 0.02, theta=1.3, n_quad=101))
save("alpha_ebf", nkB.alpha_ebf(hv, 10.0, np.array([8.0, 9.0, 9.5]), 0.01, 0.027, Eg, 0.01))
save("alpha_ebf_spread", nkB.alpha_ebf(hv, 10.0, np.array([8.0, 9.0, 9.5]), 0.01, 0.015, Eg, 0.01,
                                       gap_spread=np.array([0.0, 0.01, 0.04])))
save("indirect", nkB.indirect(hv, np.array([2.0, 2.3]), np.array([1.0, 5.0])))

k_test = np.exp(-((hv_nu - 2.5) / 0.3) ** 2) + 0.2 * np.exp(-((hv_nu - 1.6) / 0.05) ** 2)
save("k_test", k_test)
save("kk_vec", nkB.brute_force_kk(hv_nu, k_test))
save("kk_mat", nkB.brute_force_kk(hv_nu, np.stack([k_test, 2 * k_test**2], axis=0), n_inf=0.0, axis=1))

Ei = np.array([[2.4, 2.6], [2.5, 2.7]])
Ai = np.array([[2.5, 0.5], [2.0, 0.4]])
Ci = np.array([[0.4, 0.3], [0.5, 0.35]])
e1, e2 = nkB.gauss_onset(hv, Ei, Ai, Ci, np.array([1.55, 1.6]), np.array([0.1, 0.05]))
save("gauss_onset_eps1", e1)
save("gauss_onset_eps2", e2)

# illustrative values, not a fit to a real material
p_eg = np.array([1.55, 10.0, 10.0, 0.015, 0.015, 0.01, 5.0, 5.0, 2.0, 2.5, 2.5, 0.4, 3.4, 4.5, 0.5])
P_eg = np.stack([p_eg, p_eg * np.r_[1.01, np.ones(14)], p_eg * np.r_[0.99, 1.05, np.ones(13)]])
save("p_eg", P_eg)
save("elliott_gauss", nkB.elliott_gauss(hv, P_eg))
save("elliott_gauss_w", nkB.elliott_gauss(hv, P_eg, onset_width=None))
save("elliott_gauss_disorder", nkB.elliott_gauss_disorder(hv, np.insert(P_eg, 9, [0.0, 0.01, 0.03], axis=1)))
BF = 1.0 - 0.5 * np.exp(-((hv[None, :] - 1.6) / 0.1) ** 2) * np.array([[1.0], [0.5], [0.2]])
save("BF", BF)
save("elliott_gauss_bf", nkB.batch_call(hv, P_eg, nkB.elliott_gauss, batch=2, bandfilling=BF))

#          Eg    AK    sc    Eso   Aso  EL    AL   EX    AX    Ep   Ap   ef
p_zb = np.array([[1.42, 3.0, 0.01, 1.76, 1.5, 1.71, 2.0, 1.90, 3.0, 4.5, 60.0, 2.0,
                  2.9, 3.0, 0.2,  3.1, 1.5, 0.15],
                 [1.40, 3.2, 0.02, 1.74, 1.4, 1.70, 1.0, 1.95, 2.0, 4.4, 55.0, 2.2,
                  2.95, 2.5, 0.25, 3.15, 1.0, 0.1]])
save("p_zb", p_zb)
save("direct_zb", nkB._direct(hv, p_zb))
p_nzb = p_zb[:, [0, 1, 2, 9, 10, 11, 12, 13, 14, 15, 16, 17]]
save("p_nzb", p_nzb)
save("direct_nzb", nkB._direct(hv, p_nzb, zb_iiiv=False, onset_width=0.08))

save("alpha_continuum_urbach", nkB.alpha_continuum_urbach(hv, np.array([1.0, 2.0, 3.0]), Eg, 0.015,
                                                          gap_spread=np.array([0.0, 0.01, 0.04])))
save("direct_zb_disorder", nkB._direct_disorder(hv, np.insert(p_zb, 12, [0.0, 0.02], axis=1)))
save("direct_nzb_disorder", nkB._direct_disorder(hv, np.insert(p_nzb, 6, [0.01, 0.03], axis=1), zb_iiiv=False))

# np.savetxt formats used by generate_random_EG
X = np.array([[1.0 + 2.0j, 3.0 - 4.5e-3j], [-1e-9 + 0j, 2.5 + 1e3j]])
buf = io.StringIO(); np.savetxt(buf, X, fmt="%.5e"); (OUT / "savetxt_complex.txt").write_text(buf.getvalue())
buf = io.StringIO(); np.savetxt(buf, X.real, fmt="%.5e"); (OUT / "savetxt_real.txt").write_text(buf.getvalue())
buf = io.StringIO(); np.savetxt(buf, hv[:5], fmt="%.3f"); (OUT / "savetxt_hv.txt").write_text(buf.getvalue())

print("wrote", OUT)
