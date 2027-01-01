# -*- coding: utf-8 -*-
"""
Created on Sat Oct 24 11:14:39 2026

@author: adamalfieri

Units on the Python side: 
    length: nm (pdd_pyi.jl converts x to cm),
    energy: eV,
    density: cm^-3,
    interface trap density: cm^-2
    cross sections: cm^2
    mobility: cm^2/Vs
    vth: cm/s
"""
import copy
import h5py
import numpy as np
from pathlib import Path
from types import SimpleNamespace
from juliacall import Main as jl
from Eos.Constants import h,c
import json
import os
from Eos.carrierStats import get_ni
from Eos.Optics import jlOptics
from Eos.Optics.nkLoader import construct_n
from Eos.Optics.nkDataclass import nk_data, nk_parametric_model, HC_EVNM

layer_file_path = Path(__file__).resolve().parent / "MatData" / "Layer_Files"
_REPO_ROOT = Path(__file__).resolve().parents[2]
_PDD_DIR   = _REPO_ROOT / "julia" / "PDD" / "src" / "PDD"

jl.include(str(_PDD_DIR / "PDD.jl"))
jl.seval("using .PDD")
_jl_pyi = jl.PDD.pdd_pyi

#---optics: Julia (EosOptics, the default) unless use_optics('python') is called---
optics = jlOptics

def use_optics(kind = 'julia'):
    """
    Which implementation of the optics (absorption, LEE, recycling kernel, vRS, UV-vis) every
    Structure uses from now on: 'julia' (default) or 'python' (Eos.Optics.TMM, LEE, Recycling,
    absorptionEmission), e.g. to check one against the other.
    """
    global optics
    if kind == 'julia':
        optics = jlOptics
    elif kind == 'python':
        from Eos.Optics import LEE, Recycling, TMM, absorptionEmission
        optics = SimpleNamespace(StackFast = TMM.StackFast, StackActiveOnMesh = TMM.StackActiveOnMesh,
                                 StackLEEOnMesh = LEE.StackLEEOnMesh,
                                 RecyclingKernelOnMesh = Recycling.RecyclingKernelOnMesh,
                                 get_vRS = absorptionEmission.get_vRS)
    else:
        raise ValueError(f"optics must be 'julia' or 'python' (got {kind!r})")

layer_base = {
    #---boolean settings------------------------------------------------------------------
    'active':   True,
    'ions':     False,
    'excitons': False,
    'STEs':     False,
    
    'dx':   1.0,        #bulk mesh size [nm]
    'Eg':   1.6,        #bandgap energy [eV]
    'chi':  3.9,        #electron affinity [eV]
    'C' :   0.0,        #net doping density Nd-Na [cm^-3]
    'Nc':   2.2e18,     #CBM DOS [cm^-3]
    'Nv':   2.2e18,     #CBM DOS [cm^-3]
    'eps_r':24,         #relative permittivity
    'mu_n': 1,          #electron mobility
    'mu_p': 1,          #hole mobility
    'vth': 1e7,         #thermal velocity
    'k2':   None,       #radiative recombination rate [cm^3/s]; None: van Roosbroeck-Shockley
                        #from nk (active layers) or 0 (inactive layers), see Structure
    'k3_n': 1e-29,        #Auger coefficient, electrons [cm^6/s]
    'k3_p': 1e-29,        #Auger coefficient, holes [cm^6/s]
    #---free carrier R-G parameters-------------------------------------------------------
    'Et': [0.0], 
    'Nt': [1e14],       #cm^-3
    's_n': [5e-14],     #cm^2
    's_p': [2e-14],     #cm^2
    'zt': [-1],

    #---Optical constants-----------------------------------------------------------------
    'nk': '', #can be a function or dict
    
    #---STE parameters--------------------------------------------------------------------
    'Eb':  0,
    'Est': 0,
    'kr':  0, #radiative recombination rate
    'hw':  0, #dominant phonon energy in eV
    'nu':  1e12,
    'N':   1e22,
    'cp':  0,
    'cn':  0,
    'en':  0,
    'ep':  0,
    'S_hr':1,
    
    #---free exciton parameters------------------------------------------------
    'Ry' : 0.1, #exciton Rydberg energy (sometimes called binding energy)
    'Nx' : 1e19,
    'kxr': 1e-11,
    'kxnr': 1e-11,
    
    #---ion parameters---------------------------------------------------------
    'ion_z':  0,
    'ion_N0': 0,
    'ion_mu': 0,
    }

interface_params = {'Nit': [0.0],           #trap sheet density per level [cm^-2]
                    'Eit': [0.0],           #trap energy per level, BELOW the vacuum level [eV] (same convention as chi)
                    'zit': [0],             #charge of the empty trap per level (0 acceptor-like, 1 donor-like)
                    'sigma_nL': 1e-15,      #capture cross sections [cm^2] (one value per interface, shared by all levels)
                    'sigma_pL': 1e-15,
                    'sigma_nR': 1e-15,
                    'sigma_pR': 1e-15,
                    'An': 120.17,           #interface Richardson param, n [A cm^-2 K^-2]
                    'Ap': 120.17,           #interface Richardson param, p [A cm^-2 K^-2]
                    'vn': None,             #velocity of electrons that cross without a barrier [cm/s] (the other
                    'vp': None,             #direction follows from the band offset); None: thermionic (An, Ap)
                    }

#kind_L / kind_R: 'Ohmic' (ohmic contact, extraction; also accepted as 'Dirichlet'), 'Neumann' (no extraction) or 'Schottky'.
#Optional keys, all passed straight to pdd_np.boundaryCondition:
#   Ohmic:     VL, VR [V] applied bias on top of the ohmic contact values, or explicit
#              phiL, nL, pL, phiR, nR, pR (override the ohmic values)
#   Neumann:   sigmaL, sigmaR [C/cm^2], SnL, SpL, SnR, SpR [cm/s], ntL, ptL, ntR, ptR [cm^-3]
#   Schottky:  W_L [eV] work function, vnL, vpL [cm/s], NtL [cm^-2], sigma_nL, sigma_pL [cm^2] (or R);
#              the other side must be Neumann. See pdd_np.build_contacts.
boundary_conditions = {'kind_L': 'Ohmic','kind_R': 'Ohmic'}

array_keys = ['Eg', 'chi', 'C', 'Nc', 'Nv', 'eps_r', 'mu_n', 'mu_p', 'vth', 'k2', 'k3_n', 'k3_p']
srh_keys   = ['Et', 'Nt', 's_n', 's_p', 'zt']
itf_level_keys = ['Nit', 'Eit', 'zit']
itf_keys       = ['sigma_nL', 'sigma_pL', 'sigma_nR', 'sigma_pR', 'An', 'Ap', 'vn', 'vp']

#---default value of a padded (unused) trap level: Nt = 0 switches it off------
_srh_pad = {'Et': 0.0, 'Nt': 0.0, 's_n': 1e-15, 's_p': 1e-15, 'zt': 0.0}
_itf_pad = {'Nit': 0.0, 'Eit': 0.0, 'zit': 0.0}

# =============================================================================
# Helper functions
# =============================================================================
def _layer_from_file(fname):
    with open(os.path.join(layer_file_path,fname), "r", encoding="utf-8") as file:
        layer = json.load(file)
    return layer

def _get_layer_dict(thk : float, filepath = None, **kw):
   
    if filepath is not None:
        layer = _layer_from_file(filepath)
    else:
        layer = copy.deepcopy(layer_base)
        
    layer['thk'] = thk
    layer.update(kw)
    
    return layer

def _get_interface_dict(**kw):
    itf = copy.deepcopy(interface_params)
    itf.update(kw)
    return itf

def _levels(d, keys, pad):
    """
    trap-level parameters of one layer/interface as {key: 1D array (M,)}.
    Scalars are broadcast to the number of levels M (set by the longest list).
    """
    vals = {key: np.atleast_1d(np.asarray(d.get(key, pad[key]), dtype = float)) for key in keys}
    M = max(len(v) for v in vals.values())
    for key, v in vals.items():
        if len(v) == 1:
            vals[key] = np.full(M, v[0])
        elif len(v) != M:
            raise ValueError(f"trap parameter '{key}' has {len(v)} levels, expected 1 or {M}")
    return vals, M

def _pad_levels(vals, M, pad):
    """pad level arrays to M columns with switched-off levels"""
    return {key: np.concatenate([v, np.full(M - len(v), pad[key])]) for key, v in vals.items()}

def _segment(a, b, dx):
    """points from a to b (both included) with spacing <= dx"""
    n = max(int(np.ceil((b - a)/dx - 1e-9)), 1)
    return np.linspace(a, b, n + 1)

def _layer_mesh(thk, dx_fine, dx_coarse, d_rfn):
    """
    mesh of one layer from 0 to thk [nm] (both ends included), fine within d_rfn
    of each edge and coarse in the middle
    """
    if thk <= 0:
        raise ValueError("layer thickness must be > 0")
    if thk > 2.0 * d_rfn:
        return np.concatenate([_segment(0.0,         d_rfn,       dx_fine)[:-1],
                               _segment(d_rfn,       thk - d_rfn, dx_coarse)[:-1],
                               _segment(thk - d_rfn, thk,         dx_fine)])
    return _segment(0.0, thk, dx_fine)



# =============================================================================
# Definition of structure class
# =============================================================================
class Structure:
    def __init__(self, layers, interfaces, boundary_conditions,
                 save_folder = None, nk_wls = (),
                 wls_gen = (), sim_list = (), stack_nk = (), stack_thk = (),
                 active_idx = 1, stack_offset = None, T = 293.0,
                 n_inc = 1.4, n_sub = 1, lee_kw = None, pdd_kw = None,
                 photon_recycling = False, recycling_kw = None):
        """
        -----------------------------------------------------------------------
        args:
        -----------------------------------------------------------------------
        layers:     
            list of layer dicts (see layer_base / _get_layer_dict), top to bottom
        interfaces: 
            list of len(layers) - 1 interface dicts (see interface_params /
            _get_interface_dict); missing interfaces get the defaults
        boundary_conditions: 
            dict, see boundary_conditions
        -----------------------------------------------------------------------
        keywords:
        -----------------------------------------------------------------------
        nk_wls:     
            wavelengths [nm] of the PL spectrum, ascending or descending.
            The PL grid is stored sorted by ascending photon energy
            (self.E_pl, self.wls_pl).
        Optical constants (layer 'nk', entries of stack_nk, n_inc, n_sub) are
        converted once to objects that can be evaluated on any wavelength grid
        (PL grid, laser wavelengths, UV-vis):
            str                     material name -> nk_data (file's own range)
            nk_data, nk_parametric_model, other callable   kept
            scalar / length-1 array wavelength independent, kept
            array of len(nk_wls)    nk on nk_wls -> nk_data(nk_wls, array); only
                                    valid inside the range of nk_wls
        Evaluating a material outside its range raises an error that names it.
        active_idx: 
            index into `layers` of the emitting layer
        stack_nk, stack_thk: 
            optional optical stack (top to bottom). Note: this can hold layers 
            not explicitly included in the pdd layers (TCO, superstrate, ARC, etc.)
            `layers` must appear in it somewhere as a contiguous block with 
            corresponding thicknesses.
        stack_offset: 
            index in the optical stack of layers[0]. None: 0 when the
            stack is built from `layers`
        T:          
            lattice temperature [K]
        
        pdd_kw:     
            system-wide PDD settings: 'bulk_trap_charge' (default True),
            'd_rfn' [nm] (default 10.0)
        lee_kw:
            keywords forwarded to StackLEEOnMesh (Eos.Optics.jlOptics); backend = 'torch',
            'numba' or 'numpy' runs the Python LEE instead of the Julia one
        photon_recycling:
            True: photons emitted by k2 recombination in the emitting layer
            (active_idx) and reabsorbed there regenerate carriers. The
            reabsorption kernel comes from ray optics with the coherent
            reflectances of the rest of the stack (see get_recycling_kernel
            and Eos.Optics.Recycling); needs nk_wls. k2 must then be the
            INTERNAL radiative coefficient (as vRS gives), not an external
            (effective) one, or recycling is counted twice.
        recycling_kw:
            keywords forwarded to RecyclingKernelOnMesh (e.g. n_mu)
        -----------------------------------------------------------------------
        Handling of radiative rate k2: 
            a layer whose 'k2' is None (the layer_base default) or
            missing gets the van Roosbroeck-Shockley value from its nk on nk_wls if it is
            active, 0 otherwise. Set 'k2' explicitly when vRS does not apply (e.g.
            indirect or quasi-direct gaps or large stokes shift). 
            
            The value used for each layer is in self.k2 and its origin ('vRS', 
            'user', 'inactive') in self.k2_source. nk_wls must reach from below 
            the band edge to far enough above it that the vRS integrand is 
            negligible at the high-energy end.
        """
        self.folder = save_folder
        
        if not 0 <= active_idx < len(layers):
            raise IndexError(f"active_idx = {active_idx} is out of range for {len(layers)} layers")
        self.T = float(T)
        
        self.layers = [dict(layer) for layer in layers]   #k2 is filled in below
        self.bc  = dict(boundary_conditions)
        #---build optical stack------------------------------------------------
        self.active_idx = active_idx
        self.n_inc = n_inc
        self.n_sub = n_sub
        
        if len(stack_nk) != len(stack_thk):
            raise ValueError("stack_nk and stack_thk must have the same length")
        if len(stack_nk) > 0:
            self.stack_nk, self.stack_thk = list(stack_nk), list(stack_thk)
        else:
            self.stack_nk, self.stack_thk = self.build_optical_stack(self.layers)
         
        self.n_inc  = self._as_nk(n_inc, nk_wls, 'n_inc')
        self.n_sub  = self._as_nk(n_sub, nk_wls, 'n_sub')
        self.stack_nk = [self._as_nk(mat, nk_wls, f'stack_nk[{i}]')
                         for i, mat in enumerate(self.stack_nk)]
        
        #account for offset between optical stack and pdd stack
        self.stack_offset = self._resolve_stack_offset(stack_offset)
        self.x_depth = float(np.sum(self.stack_thk[:self.stack_offset]))
        
        self.E_pl, self.wls_pl, self._n_pl = None, None, None
        if len(nk_wls) > 0:
            self._set_pl_grid(nk_wls)
        self._resolve_k2()
        
        #---build PDD system---------------------------------------------------
        self.cfg = self.construct_pdd_system(self.layers, interfaces, **(pdd_kw or {}))
        
        #---absorption and emission on the mesh--------------------------------
        self.Px_illums   = [float(w) for w in wls_gen]
        self.Px_profiles = [self.get_Px(w) for w in self.Px_illums]
        self.ipl_int     = self.get_Ipl_coeff(**(lee_kw or {})) if self.E_pl is\
                            not None else None
        self.recycling   = None
        if photon_recycling:
            self.get_recycling_kernel(**(recycling_kw or {}))
        
        #---add experiments----------------------------------------------------
        self.sim_list = []
        self.results  = {}
        for sim in sim_list:
            self._add_sim(dict(sim))
    
    # =========================================================================
    # Core functions for building and running simulations
    # =========================================================================
    def construct_pdd_system(self, layers, interfaces, d_rfn: float = 10.0,
                         bulk_trap_charge: bool = True):
        """
        convert list of layer and interface dicts to meshed pdd system with
        parameter vectors and interface nodes
        
        mesh is refined within d_rfn (in nm) of interfaces
        
        Each interface is represented by two nodes at the same position (dx = 0
        on the interface link): the last node of the layer above (L) and the
        first node of the layer below (R), as pdd_np.system expects.
        
        Returns cfg, a dict of numpy arrays read by py_interface.build_system:
            x          (N,)      mesh [nm]
            interfaces (nI,)     0-based index of the L node of each interface
            array_keys (N,)      material parameters on the mesh
            srh_keys   (N, M)    bulk trap levels (M = max levels over all layers)
            Nit,Eit,zit (nI, Mi) interface trap levels
            sigma_*, An, Ap (nI,)
            T, bulk_trap_charge, excitons, STEs   scalars
        """
        n_layers = len(layers)
        if n_layers == 0: raise ValueError("Structure needs at least one layer")
        
        interfaces = list(interfaces) if interfaces is not None else []
        if len(interfaces) > n_layers - 1:
            raise ValueError(f"{len(interfaces)} interfaces given for {n_layers} layers "
                             f"(expected {n_layers - 1})")
        interfaces = interfaces + [_get_interface_dict() for 
                                   _ in range(n_layers - 1 - len(interfaces))]
        
        self.active_indices = []
        d = 0.0
        idx_itf = []
        x_parts = []
        vectors = {key : [] for key in array_keys}
        srh_layers = []
        
        for i_l, layer in enumerate(layers): 
            #---construct mesh in layer----------------------------------------
            thk = float(layer['thk'])
            dx  = float(layer.get('dx', layer_base['dx']))
            dx_coarse = max(dx,      1.0 if layer['active'] else 5.0) 
            dx_fine   = max(dx/10.0, 0.1 if layer['active'] else 1.0)
            lmesh = _layer_mesh(thk, dx_fine, dx_coarse, d_rfn)
                
            #---assign layer values to flat arrays-----------------------------
            for key in array_keys: #values needed by all materials
                vectors[key].append(np.full(len(lmesh), float(layer.get(key, layer_base[key]))))
                
            #---bulk SRH parameters (only in active layers)--------------------
            if layer['active']:
                self.active_indices.append(i_l)
                lvl, M = _levels(layer, srh_keys, _srh_pad)
            else:
                lvl, M = {key: np.array([_srh_pad[key]]) for key in srh_keys}, 1
            srh_layers.append((len(lmesh), lvl, M))
            
            #TODO: add parameters for excitons and STEs
            
            #---extend overall mesh and add interface node to list-------------
            x_parts.append(d + lmesh)
            d += thk
            n_nodes = sum(len(p) for p in x_parts)
            if i_l != n_layers - 1: idx_itf.append(n_nodes - 1)
        
        x = np.concatenate(x_parts)
        cfg = {'x': x, 'interfaces': np.asarray(idx_itf, dtype = np.int64)}
        for key in array_keys:
            cfg[key] = np.concatenate(vectors[key])
        
        #---bulk SRH matrices (N, M), unused levels padded with Nt = 0---------
        M = max(m for _, _, m in srh_layers)
        for key in srh_keys:
            cfg[key] = np.concatenate([
                np.tile(_pad_levels(lvl, M, _srh_pad)[key], (n, 1)) for n, lvl, _ in srh_layers
                ])
        
        #---assign interface values--------------------------------------------
        itf_lvls = [_levels(itf, itf_level_keys, _itf_pad) for itf in interfaces]
        Mi = max([m for _, m in itf_lvls], default = 1)
        nI = len(idx_itf)
        for key in itf_level_keys:
            cfg[key] = np.zeros((nI, Mi))
        for key in itf_keys:
            cfg[key] = np.zeros(nI)
        for k, (itf, (lvl, _)) in enumerate(zip(interfaces, itf_lvls)):
            lvl = _pad_levels(lvl, Mi, _itf_pad)
            for key in itf_level_keys:
                cfg[key][k, :] = lvl[key]
            for key in itf_keys:
                val = np.atleast_1d(np.asarray(itf.get(key, interface_params[key]), dtype = float))
                if not np.array_equal(val, np.full_like(val, val[0]), equal_nan = True):
                    raise ValueError(f"interface {k}: '{key}' must be a single value "
                                     "(capture cross sections are shared by all trap levels)")
                cfg[key][k] = val[0]
        
        #---system-wide settings-----------------------------------------------
        cfg['T']                = float(self.T)
        cfg['bulk_trap_charge'] = bool(bulk_trap_charge)
        cfg['excitons']         = bool(any(layer.get('excitons', False) for layer in layers))
        cfg['STEs']             = bool(any(layer.get('STEs', False) for layer in layers))

        return cfg
        
    def run_pdd(self):
        """
        call the pdd solver using the pdd_pyi.jl entrance point, for every sim in
        self.sim_list. 
        
        Results are stored in self.results[name] (dict of numpy
        arrays, see the sim routines in sim_routines.jl) and returned.
        
        For PL sims, 'E' [eV] (ascending, the order of the spectral axis) and the
        powers / fluences in the order of the power axis are added to each result.
        """
        if not self.sim_list: raise RuntimeError("no simulations to run")
        sims = [{k: v for k, v in sim.items() if k != "meta"} for sim in self.sim_list]
        
        #---run all simulations held in sims-----------------------------------
        res = _jl_pyi.pdd_from_py_main(self.cfg, sims, self.bc)
        
        #---unpack and organize results----------------------------------------
        for sim, r in zip(self.sim_list, list(res)):
            r = dict(r)
            r.update(sim.get("meta", {}))
            self.results[sim["name"]] = r
        return self.results
    
    # =========================================================================
    # Managing Experiments
    # =========================================================================
    def _add_sim(self, sim_dict):
        name = sim_dict.get("name")
        if not isinstance(name, str) or not name:
            name = sim_dict['type']
            sim_dict['name'] = name
        if any(s["name"] == name for s in self.sim_list):
            #TODO: autoincrement
            raise ValueError(f"a simulation named '{name}' is already queued")
        self.sim_list.append(sim_dict)
        
    def clear_sims(self, results = True):
        """remove all queued simulations (and, by default, their stored results)"""
        self.sim_list = []
        if results:
            self.results = {}
    
    def _laser_Px(self, wvl, tmm_kw = None):
        """absorption profile [1/cm] at the laser wavelength, cached in Px_illums / Px_profiles"""
        wvl = float(wvl)
        if wvl in self.Px_illums:
            return self.Px_profiles[self.Px_illums.index(wvl)]
        Px = self.get_Px(wvl, **(tmm_kw or {}))
        self.Px_profiles.append(Px)
        self.Px_illums.append(wvl)
        return Px
    
    def _require_ipl(self):
        if self.ipl_int is None:
            raise RuntimeError("no PL coefficients: give nk_wls when building the Structure "
                               "or call get_Ipl_coeff(wls) first")
    
    def add_cwpl_pwr_series(self, name:str, wvl:float, power_densities,
                            tmm_kw = None, kw = None):
        """
        Steady-state PL for a series of cw laser powers ("cwPL power series").
        
        name:            key of the result in self.results
        wvl:             laser wavelength [nm]
        power_densities: incident cw power densities [W/cm^2]. They are solved in
                         ascending order (each power starts from the previous
                         solution); the result's 'P' holds that order.
        tmm_kw:          keywords for get_Px
        kw:              keywords for cwPL_power_series / coupled_newton! (tol,
                         maxit, maxstep, catol, verbose, ...)
        
        Result: Ipl (N_E, N_P) [photons / (cm^2 s eV)] emitted through the front,
        E (N_E) [eV], P (N_P) [W/cm^2], plus u, ftb, fti, its.
        """
        self._require_ipl()
        P = np.sort(np.atleast_1d(np.asarray(power_densities, dtype = float)))
        G_pref = 1e-9 * float(wvl)/(h*c) * P               #incident photon flux [cm^-2 s^-1]
        
        self._add_sim({"name": name,
                       "type": "cwPL power series",
                       "args": [G_pref, self._laser_Px(wvl, tmm_kw), self.ipl_int],
                       "kw":   dict(kw or {}),
                       "meta": {"E": self.E_pl, "P": P, "wvl": float(wvl)}})
    
    def add_trpl_pwr_series(self, name:str, wvl:float, power_densities, rep_rate:float,
                            t_stop:float, tmm_kw = None, kw = None):
        """
        Time-resolved PL after one laser pulse, for a series of pulse fluences
        ("trPL power series"). Every pulse starts from the dark equilibrium state.
        
        name:            key of the result in self.results
        wvl:             laser wavelength [nm]
        power_densities: incident AVERAGE power densities [W/cm^2]
        rep_rate:        laser repetition rate [Hz]; the pulse fluence is
                         power_density / rep_rate [J/cm^2]
        t_stop:          end of the time window [s]
        tmm_kw:          keywords for get_Px
        kw:              keywords for trPL_power_series, e.g.
            keep_spectra   True: Ipl(t, E); False (default): Ipl(t) integrated
                           over E (trapezoid over self.E_pl)
            irf_width      FWHM of the Gaussian instrument response [s]
                           (default 3e-9; 0 or None: none)
            t_pre          also return the signal from t = -t_pre, before the pulse [s]
                           (default 0); u, ftb and fti start at t = 0
            early_stop     end a trace (NaN) below this fraction of its peak, e.g. 1e-5
                           (default: integrate to t_stop)
            pulse_width    pulse FWHM [s] (default 0: instantaneous)
            pulse_t0       pulse centre [s] (default 2*pulse_width)
            tgrid_dt0, tgrid_growth, tgrid_dtmax   output time grid
            method         'trbdf2' (default: second order with an error
                           estimate, see transient_trbdf2!) or 'be' (backward
                           Euler, the previous default)
            dt0, dtmax, catol, verbose   passed to transient!
            dcmax, dfmax   step limits of method 'be'
            rtol, ftatol, dense, tcrit, filter   options of method 'trbdf2'
        
        Result: t (N_t) [s], Ipl / Ipl_raw (N_t, N_P) [photons / (cm^2 s)] or
        (N_t, N_E, N_P) [photons / (cm^2 s eV)], E [eV], P [W/cm^2],
        fluence [photons/cm^2 per pulse], plus u, ftb, fti, nsteps, nrej, nforced.
        """
        self._require_ipl()
        if rep_rate <= 0:
            raise ValueError("rep_rate must be > 0")
        P = np.atleast_1d(np.asarray(power_densities, dtype = float))
        fluence = 1e-9 * float(wvl)/(h*c) * P / float(rep_rate)   #photons/cm^2 per pulse
        kw = dict(kw or {})
        kw.setdefault("E", self.E_pl)
        
        self._add_sim({"name": name,
                       "type": "trPL power series",
                       "args": [fluence, self._laser_Px(wvl, tmm_kw), self.ipl_int, float(t_stop)],
                       "kw":   kw,
                       "meta": {"E": self.E_pl, "P": P, "fluence": fluence,
                                "rep_rate": float(rep_rate), "wvl": float(wvl)}})
    
    
    # =========================================================================
    # Optics
    # =========================================================================
    def build_optical_stack(self, layers):
        stack_nk  = []
        stack_thk = []
        
        for layer in layers:
            stack_thk.append(layer['thk'])
            stack_nk.append(layer['nk'])
        return stack_nk, stack_thk

    def _resolve_stack_offset(self, stack_offset):
        """index in the optical stack of layers[0], checked against the layer thicknesses"""
        thk_l = np.array([float(l['thk']) for l in self.layers])
        thk_s = np.asarray(self.stack_thk, dtype = float)
        nL, nS = len(thk_l), len(thk_s)
        fits = [o for o in range(nS - nL + 1) if np.allclose(thk_s[o:o + nL], thk_l)]
        
        if stack_offset is None:
            if len(fits) != 1:
                raise ValueError(f"cannot place the {nL} PDD layers in the {nS}-layer optical "
                                 f"stack (thickness matches at offsets {fits}); pass stack_offset")
            return fits[0]
        if stack_offset not in fits:
            raise ValueError(f"stack_offset = {stack_offset}: optical stack thicknesses "
                             f"{thk_s[stack_offset:stack_offset + nL].tolist()} do not match "
                             f"the PDD layers {thk_l.tolist()}")
        return int(stack_offset)
    
    def opt_idx(self, i_layer):
        """index in the optical stack of self.layers[i_layer]"""
        return self.stack_offset + i_layer
    
    @staticmethod
    def _as_nk(mat, nk_wls, name):
        """convert one optical-constant input to a form valid on any wavelength grid"""
        if isinstance(mat, str):
            return nk_data(None, mat)
        if callable(mat) or np.isscalar(mat):
            return mat
        arr = np.asarray(mat)
        if arr.size == 1:
            return complex(arr.ravel()[0])
        if arr.ndim == 1 and len(nk_wls) == arr.size:
            obj = nk_data(nk_wls, arr)
            obj.source = f"{name} (array on nk_wls)"
            return obj
        raise ValueError(f"{name}: nk array of length {arr.size} does not match nk_wls "
                         f"(length {len(nk_wls)}); give it as nk_data(wls, nk) instead")
    
    def nk_at(self, wls):
        """
        complex index (N_wl, len(stack_nk) + 2) on wls [nm]: column 0 = n_inc,
        column opt_idx(i) + 1 = self.layers[i], last column = n_sub
        """
        wls = np.atleast_1d(np.asarray(wls, dtype = float))
        N = len(self.stack_nk) + 1
        return construct_n(wls, self.stack_nk, self.n_inc, self.n_sub, len(wls), N)
    
    _construct_n = nk_at
    
    def _set_pl_grid(self, wls):
        """store the PL grid sorted by ascending photon energy, with the stack index on it"""
        wls = np.atleast_1d(np.asarray(wls, dtype = float))
        n = self._construct_n(wls)                          #array nk follow the given order
        order = np.argsort(-wls, kind = 'stable')
        self.wls_pl = wls[order]
        self.E_pl   = HC_EVNM / self.wls_pl               #[eV], ascending (same hc as nk_data / EosOptics)
        self._n_pl  = n[order]
        return order
    
    def _vRS(self, i_layer):
        """(k2 [cm^3/s], emission profile [1/eV] on E_pl) of layers[i_layer] from its nk"""
        layer = self.layers[i_layer]
        ni = get_ni(layer['Eg'], layer['Nc'], layer['Nv'], self.T)
        return optics.get_vRS(self.E_pl, self._n_pl[:, self.opt_idx(i_layer) + 1], ni, T = self.T)
    
    def _resolve_k2(self):
        """fill in k2 of every layer (see __init__)"""
        self.k2, self.k2_source = [], []
        for i, layer in enumerate(self.layers):
            if layer.get('k2') is not None:
                src = 'user'
            elif not layer.get('active', layer_base['active']):
                layer['k2'], src = 0.0, 'inactive'
            elif self.E_pl is None:
                raise ValueError(f"layer {i}: k2 is not set and nk_wls is not given, so it "
                                 "cannot be computed from van Roosbroeck-Shockley; set 'k2' "
                                 "or pass nk_wls")
            else:
                k2, _ = self._vRS(i)
                if not np.isfinite(k2) or k2 < 0:
                    raise ValueError(f"layer {i}: van Roosbroeck-Shockley gave k2 = {k2}; "
                                     "check its nk on nk_wls or set 'k2'")
                layer['k2'], src = float(k2), 'vRS'
            self.k2.append(float(layer['k2']))
            self.k2_source.append(src)
    
    def get_Ipl_coeff(self, wls = None, emission_profile = None, use_reciprocity = False, 
                      NA = 0.9, **kw):
        """
        PL emission coefficient: radiative rate x normalized internal PL spectrum
        x light extraction efficiency (front),
        
            ipl_int(x, E) = k2(x) * sE(E) * LEE_front(E, x)     [cm^3 s^-1 eV^-1]
        
        so that Ipl(E) = integral( ipl_int(x,E) * (n p - ni^2) dx ) is in
        photons / (cm^2 s eV). k2(x) is cfg['k2'] (vRS unless set by the user).
        
        wls: wavelengths [nm], any order; None: the grid from nk_wls. Sorted by
             ascending photon energy and stored as self.wls_pl / self.E_pl.
        emission_profile: optional internal spectrum on `wls` (same order as wls),
             normalized here to 1 over energy; None: van Roosbroeck-Shockley from
             the nk of self.layers[active_idx]
        
        The light extraction efficiency can be done via 2 methods:
            reciprocal of absorption (use_reciprocity is True):
                * solves for position-resolved absorption of incident plane
                  waves. Averaged over light cone set by NA (default 0.9)
                  and polarization.
            dipole-emitter LEE calculation (use_reciprocity is False):
                * solves for emission through the top interface from 
                  radiative dipole sources from slices in an emissive layer,
                  integrated over dipole orientation/polarization and radial
                  wavevector. Uses scattering matrix method for numerical stability
                * must be used in cases of large Stokes' shift
        
        Returns ipl_int, shape (N_x, N_E), columns in order of ascending energy,
        as expected by cwPL_power_series / trPL_power_series.
        """
        if wls is None:
            if self.E_pl is None:
                raise ValueError("no PL wavelength grid: pass wls (or nk_wls to Structure)")
            order = np.arange(len(self.wls_pl))
        else:
            wls = np.atleast_1d(np.asarray(wls, dtype = float))
            order = self._set_pl_grid(wls)
            
        #---
        if emission_profile is not None:
            emission_profile = np.asarray(emission_profile, dtype = float)
            if emission_profile.shape != order.shape:
                raise ValueError("emission_profile and wls must have same length.")
            emission_profile = emission_profile[order]
            emission_profile = emission_profile / np.trapezoid(emission_profile, self.E_pl)
        
        j = self.opt_idx(self.active_idx) #index in stack
        if use_reciprocity:
            raise NotImplementedError
        else:
            lee = optics.StackLEEOnMesh(self.wls_pl, self.stack_nk, self.stack_thk, self.cfg["x"],
                                        active_indices = [j], n = self._n_pl, x_offset = -self.x_depth,
                                        **kw)['LEE(wl, x) front']         #(N_wl, N_x)
        
        if emission_profile is None:
            self.k2_vRS, emission_profile = self._vRS(self.active_idx)
        self.emission_pl = emission_profile          #normalized on E_pl, reused by recycling
        
        return self.cfg['k2'][:, None] * (emission_profile[:, None] * lee).T   #(N_x, N_E)
    
    def get_recycling_kernel(self, emission_profile = None, **kw):
        """
        Photon-recycling kernel of the emitting layer (active_idx) on the PDD mesh,
        stored in cfg['recycling'] (used by every simulation run afterwards) and
        returned / stored as self.recycling:
        
            'M'      (N_x, N_x)  M[i, j] = P(photon emitted in box j is
                                 reabsorbed in box i), zero outside the layer
            'front', 'back', 'reabs', 'lost'  (N_x,)  fate of a photon emitted
                                 at each node: escapes into n_inc / n_sub,
                                 reabsorbed in the layer, absorbed elsewhere
            'nodes', 'H'         nodes of the layer, box lengths [nm]
        
        The PDD solvers add G_pr,i H_i = sum_j M[i, j] k2_j (n_j p_j - ni_j^2) H_j
        to both continuity equations. The spectrum of the emitted photons is
        emission_profile (on E_pl, ascending energy, any scale); None: the one
        of the last get_Ipl_coeff call (vRS unless given there). The PL
        coefficients ipl_int keep the dipole LEE of every node; recycling only
        changes n and p.
        kw: forwarded to RecyclingKernelOnMesh (n_mu, s_min)
        """
        if self.E_pl is None:
            raise ValueError("photon recycling needs the PL wavelength grid: pass nk_wls")
        if emission_profile is None:
            emission_profile = getattr(self, 'emission_pl', None)
            if emission_profile is None:
                _, emission_profile = self._vRS(self.active_idx)
        emission_profile = np.asarray(emission_profile, dtype = float)
        if emission_profile.shape != self.E_pl.shape:
            raise ValueError("emission_profile must be given on E_pl")
        #trapezoid weights of the (non-uniform) energy grid
        E  = self.E_pl
        dE = np.zeros_like(E)
        if len(E) > 1:
            dE[:-1] += 0.5*np.diff(E)
            dE[1:]  += 0.5*np.diff(E)
        else:
            dE[:] = 1.0
        weights = np.clip(emission_profile, 0.0, None) * dE
        if not weights.sum() > 0:
            raise ValueError("the emission spectrum is zero on E_pl")
        
        res = optics.RecyclingKernelOnMesh(self.wls_pl, self._n_pl, self.stack_thk, self.cfg['x'],
                                           self.opt_idx(self.active_idx), weights,
                                           x_offset = -self.x_depth, **kw)
        self.cfg['recycling'] = res['M']
        self.recycling = res
        return res
        
    def get_Px(self, wls, **tmm_kw):
        """
        absorption profile Q(x) [1/cm] on the PDD mesh in the active PDD layers, for
        unit incident intensity, so that G(x) = incident photon flux [cm^-2 s^-1] * Q(x)
        [cm^-3 s^-1]. (N_x,) for a scalar wl, (N_wl, N_x) otherwise.
        """
        return 1e7 * optics.StackActiveOnMesh(wls, self.stack_nk, self.stack_thk, self.cfg['x'],
                                              active_indices = [self.opt_idx(i) for i in self.active_indices],
                                              n_inc = self.n_inc, n_sub = self.n_sub,
                                              x_offset = -self.x_depth, **tmm_kw)
    
    def get_UV_vis(self, wls):
        self.UV_vis_result = optics.StackFast(wls, self.stack_nk, self.stack_thk,
                                              n_inc = self.n_inc,  n_sub = self.n_sub)
        
    # =========================================================================
    # I/O
    # =========================================================================
    def _save(self):
        if self.folder is not None:
            pass
        else:
            print('Cannot save data - save folder undefined.')
    
    def _save_results(self):
        pass