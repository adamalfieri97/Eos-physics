"""
    EosOptics

Optics routines of Eos.

Currently provides
- [`stack_lee`](@ref): port of `src/Eos/Optics/LEE.py` (light-extraction
  efficiency of an emitting layer in a planar multilayer);
- [`stack_active_on_mesh`](@ref): port of `TMM.StackActiveOnMesh` (normal-
  incidence absorption profile Q(x) on a given mesh);
- [`stack_lee_reciprocity`](@ref): LEE into a lens NA on the mesh by
  reciprocity (plane-wave fields inside the cone; no k-integral);
- [`recycling_kernel_on_mesh`](@ref): port of `src/Eos/Optics/Recycling.py`
  (photon recycling: where light emitted in a layer is reabsorbed);
- [`stack_rta`](@ref): reflectance, transmittance and absorptance (UV-vis),
  counterpart of `TMM.StackFast`;
- [`van_roosbroeck_shockley`](@ref): port of `absorptionEmission.get_vRS`
  (internal radiative coefficient and emission spectrum from nk);
- optical constants, ports of `nkLoader.py`, `nkDataclass.py` and
  `nkBuilder.py`: [`get_index`](@ref) / [`construct_n`](@ref) (material files
  and the stack index matrix), [`NKData`](@ref) / [`NKParametricModel`](@ref)
  (n + ik callable on any wavelength grid), [`elliott_gauss`](@ref) /
  [`direct_model`](@ref) (parametric, KK-consistent models);
- [`assemble_n`](@ref): stacks per-layer indices given as numbers or vectors.

Python calls these through `src/Eos/Optics/jlOptics.py` (used by `Structure.py`).

Layers are always identified by their column in the W × (N+1) index matrix
`n` (column 1 = incident medium, N+1 = substrate).
"""
module EosOptics

using JSON: JSON
using LinearAlgebra
using Printf
using Random
using SpecialFunctions: dawson, erfcx, expint

export stack_lee, stack_lee_on_mesh, LEEResult, assemble_n, stack_active_on_mesh,
       stack_lee_reciprocity, recycling_kernel, recycling_kernel_on_mesh,
       stack_rta, vrs_rate, van_roosbroeck_shockley

# nkLoader.py
export E2Lambda, n2eps, eps2n, LinearInterp, MatDict, oc_folder, set_oc_folder!,
       get_index, get_material, construct_n, get_alpha, rewrite_index, EMA,
       AlGaAs, read_refractiveindex_info, readData_refractiveIndexInfo
# nkDataclass.py
export HC_EVNM, AbstractNK, NKData, NKParametricModel
# nkBuilder.py
export alpha2k, alpha_continuum, alpha_continuum_urbach, alpha_ebf, indirect, kk_gauss, KKKernel, kk, brute_force_kk,
       gauss_onset, elliott_gauss, elliott_gauss_disorder, direct_model, direct_model_disorder, batch_call, generate_random_EG, fit_nk

include("lee.jl")
include("tmm.jl")
include("reciprocity.jl")
include("recycling.jl")
include("rta.jl")
include("emission.jl")
include("nk_loader.jl")
include("nk_data.jl")
include("nk_builder.jl")

__init__() = merge!(MatDict, read_matdict())        # at load, not when precompiled: the file can change

end # module
