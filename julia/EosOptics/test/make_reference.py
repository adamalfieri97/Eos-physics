# -*- coding: utf-8 -*-
"""
Regenerate the reference outputs that test/runtests.jl checks stack_lee against.

Runs src/Eos/Optics/LEE.py:StackLEE_xp with the numpy backend (same code
path as torch, no GPU or torch install needed) on small test stacks, and writes
inputs + outputs as plain whitespace-separated text into test/reference/.

    python julia/EosOptics/test/make_reference.py
"""
import importlib.util
import pathlib
import sys
import types

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[2]
OUT = HERE / "reference"

spec = importlib.util.spec_from_file_location(
    "LEE", REPO / "src" / "Eos" / "Optics" / "LEE.py")
LEE = importlib.util.module_from_spec(spec)
spec.loader.exec_module(LEE)


def _load_tmm():
    """Import TMM.py. Its scipy / Eos imports are only used by code paths
    that are not exercised here (n is always passed in), so stub them if they
    are not installed."""
    for mod, names in {"scipy.interpolate": ["interp1d"],
                       "scipy.integrate": ["quad"],
                       "Eos.Optics.nkLoader": ["construct_n", "E2Lambda", "get_index"],
                       "Eos.Constants": ["q"]}.items():
        try:
            importlib.import_module(mod)
        except ImportError:
            parts = mod.split(".")
            for i in range(1, len(parts) + 1):
                sys.modules.setdefault(".".join(parts[:i]), types.ModuleType(".".join(parts[:i])))
            for nm in names:
                setattr(sys.modules[mod], nm, None)
    sp = importlib.util.spec_from_file_location(
        "TMM", REPO / "src" / "Eos" / "Optics" / "TMM.py")
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


TMM = _load_tmm()


def toy_n(wls, n_sub):
    """air | ITO 30 nm | dispersive absorbing emitter 60 nm | HTL 20 nm | substrate"""
    W = len(wls)
    k_em = 0.15 / (1 + np.exp((wls - 760.0) / 15.0))   # absorption edge ~760 nm
    n_em = 2.45 + 0.1 * (700.0 / wls) ** 2 + 1j * k_em
    return np.column_stack([np.ones(W), np.full(W, 1.9 + 0.02j), n_em,
                            np.full(W, 1.6 + 0j), np.full(W, n_sub)]).astype(complex)


CASES = {
    # defaults: non-absorbing window, near field excluded, lossless substrate
    "A": dict(n_sub=1.5 + 0j, kw=dict(dm=2.0, n_kr_rad=60, n_kr_evan=80)),
    # everything else switched: absorbing window, near field kept, lossy
    # substrate (exercises the evanescent kr points), internal spectrum
    "B": dict(n_sub=1.5 + 0.05j,
              kw=dict(dm=3.0, n_kr_rad=50, n_kr_evan=70, kr_max_factor=20.0,
                      nonabsorbing_window=False, exclude_near_field=False)),
}

EML = 2                       # Python index of the emitter column (Julia: 3)
THS = np.array([30.0, 60.0, 20.0])
WLS = np.linspace(600.0, 900.0, 13)


def save(name, a):
    a = np.asarray(a)
    np.savetxt(OUT / name, a.reshape(a.shape[0], -1) if a.ndim > 1 else a,
               fmt="%.17e")


def main():
    OUT.mkdir(exist_ok=True)
    save("wls.txt", WLS)
    save("ths.txt", THS)
    for name, case in CASES.items():
        n = toy_n(WLS, case["n_sub"])
        kw = dict(case["kw"])
        if name == "B":
            kw["internal_spectrum"] = np.exp(-((WLS - 760.0) / 60.0) ** 2) + 0.1
            save(f"{name}_internal_spectrum.txt", kw["internal_spectrum"])
        res = LEE.StackLEE_xp(np, np.asarray, WLS, n, THS, EML, **kw)[EML]
        save(f"{name}_n_re.txt", n.real)
        save(f"{name}_n_im.txt", n.imag)
        save(f"{name}_LEE.txt", res["LEE(wl)"])
        save(f"{name}_emitted.txt", res["Absolute Emitted"])
        save(f"{name}_extracted.txt", res["Absolute Extracted"])
        save(f"{name}_front.txt", res["LEE(wl, zm) front"])
        save(f"{name}_back.txt", res["LEE(wl, zm) back"])
        save(f"{name}_zm.txt", res["zm"])
        for q in ("P0", "PN"):          # (W, Z, 3) -> channel-major files
            for ch in range(3):
                save(f"{name}_{q}_{ch + 1}.txt", res[q][:, :, ch])
        print(name, "LEE(wl) =", np.round(res["LEE(wl)"], 4))

    # ---- TMM.StackActiveOnMesh on the same stacks ---------------------------
    # mesh: nodes outside the stack, every interface node, and duplicated
    # nodes at the ITO/emitter (30 nm) and emitter/HTL (90 nm) interfaces
    x = np.sort(np.concatenate([np.arange(-5.0, 115.0 + 1e-9, 0.25), [30.0, 90.0]]))
    save("tmm_x.txt", x)
    for name, case in CASES.items():
        n = toy_n(WLS, case["n_sub"])
        # Python takes n as (m+1, N_wl); mats/thicknesses only set the stack size
        Q_all = TMM.StackActiveOnMesh(WLS, [None] * 3, THS, x, n=n.T)
        Q_em = TMM.StackActiveOnMesh(WLS, [None] * 3, THS, x, active_indices=[1], n=n.T)
        Q_off = TMM.StackActiveOnMesh(WLS, [None] * 3, THS, x + 10.0,
                                      active_indices=[0, 2], n=n.T, x_offset=10.0)
        save(f"tmm_{name}_Q_all.txt", Q_all)
        save(f"tmm_{name}_Q_emitter.txt", Q_em)
        save(f"tmm_{name}_Q_offset_02.txt", Q_off)
    n532 = toy_n(np.array([532.0]), CASES["A"]["n_sub"])[0]
    save("tmm_n532_re.txt", n532.real)
    save("tmm_n532_im.txt", n532.imag)
    save("tmm_Q_532.txt", TMM.StackActiveOnMesh(532.0, [None] * 3, THS, x, n=n532[:, None]))
    print("StackActiveOnMesh references written")
    recycling_references()


def recycling_references():
    """Recycling.RecyclingKernelOnMesh (needs scipy and Eos) on the same stacks: a graded mesh with
    duplicated interface nodes, the emission spectrum around the absorption edge."""
    sys.path.insert(0, str(REPO / "src"))
    from Eos.Optics.Recycling import RecyclingKernelOnMesh

    em = 30.0 + np.concatenate([np.arange(0, 5, 0.5), np.linspace(5, 55, 11), np.arange(55.5, 60.1, 0.5)])
    x = np.concatenate([np.linspace(0, 30, 7), em, np.linspace(90, 110, 5)]) + 10.0
    weights = np.exp(-((WLS - 760.0) / 40.0) ** 2)
    save("rec_x.txt", x)
    save("rec_weights.txt", weights)
    for name, case in CASES.items():
        r = RecyclingKernelOnMesh(WLS, toy_n(WLS, case["n_sub"]), THS, x, EML - 1, weights,
                                  x_offset=10.0, n_mu=16)
        for q in ("M", "front", "back", "lost", "H"):
            save(f"rec_{name}_{q}.txt", r[q])
        print("recycling", name, "reabsorbed:", np.round(r["reabs"][r["nodes"]].mean(), 4))


if __name__ == "__main__":
    main()
