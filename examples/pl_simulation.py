"""
cw PL power series and time-resolved PL of a 200 nm semiconductor film on glass.

The film's optical constants come from the Elliott + Gaussian-oscillator model with
illustrative parameters; they do not describe a particular material.

    python examples/pl_simulation.py [figure.png]
"""
import sys
import numpy as np
from Eos.Structure import Structure, _get_layer_dict
from Eos.Optics.nkBuilder import elliott_gauss
from Eos.Optics.nkDataclass import nk_data, HC_EVNM


def film_nk():
    #     Eg    Ax    Ac    sx     sc     Ry    Ap   Ep   eps  (E, A, C) per oscillator
    p = [1.60, 10.0, 10.0, 0.015, 0.015, 0.01, 5.0, 5.0, 2.0, 2.5, 2.5, 0.4, 3.4, 4.5, 0.5]
    hv = np.linspace(1.2, 3.5, 1151)
    return nk_data(HC_EVNM / hv, elliott_gauss(hv, p)[0])


def build(n_kr_rad=6400):
    """n_kr_rad: wavevector points of the light-extraction integral (see "Numerical accuracy" in the README)"""
    film = _get_layer_dict(200.0, nk=film_nk(), Eg=1.6)
    no_extraction = {"kind_L": "Neumann", "kind_R": "Neumann"}
    s = Structure([film], [], no_extraction,
                  nk_wls=HC_EVNM / np.linspace(1.5, 2.0, 101),
                  active_idx=0, n_inc=1.0, n_sub=1.5,
                  lee_kw={"n_kr_rad": n_kr_rad})
    s.add_cwpl_pwr_series("cwpl", 532, [0.1, 1, 10, 100])                     # W/cm^2
    s.add_trpl_pwr_series("trpl", 532, [0.01, 0.1, 1.0], rep_rate=1e5, t_stop=1e-6)
    return s


if __name__ == "__main__":
    import matplotlib
    if len(sys.argv) > 1:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = build().run_pdd()
    cw, tr = res["cwpl"], res["trpl"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for i, P in enumerate(cw["P"]):
        a.semilogy(cw["E"], cw["Ipl"][:, i], label=f"{P:g} W/cm$^2$")
    a.set(xlabel="Photon energy (eV)", ylabel="PL (photons cm$^{-2}$ s$^{-1}$ eV$^{-1}$)", title="cw PL")
    for i, F in enumerate(tr["fluence"]):
        y = np.asarray(tr["Ipl"])[:, i]
        b.semilogy(np.asarray(tr["t"]) * 1e9, y / np.nanmax(y), label=f"{F:.1e} cm$^{{-2}}$")
    b.set(xlabel="Time (ns)", ylabel="Normalized PL", ylim=(1e-5, 2), title="Time-resolved PL")
    a.legend(); b.legend()
    if len(sys.argv) > 1:
        fig.savefig(sys.argv[1], dpi=150)
    else:
        plt.show()
