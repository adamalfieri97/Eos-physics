"""
This module serves as an entry point for Python calls to the pdd solver.
    This entry point assumes that optical calculations, building boundary
    conditions, structure dictionaries, and sim dictionaries are all done
    in python. This module converts python objects to the correct form
    for the PDD solver and the engine, sim_manager. 
"""
module pdd_pyi
using PythonCall
using ..pdd_np
using ..pdd_np: system, boundaryCondition, build_contacts, interface_richardson, validate_system, NM_TO_CM
using ..sim_routines: sim_manager!

export build_system, build_bc, build_system_and_bc, pdd_from_py_main

#============================================================================
Python -> Julia conversion helpers.
Arguments coming from juliacall arrive either as Py objects or as PythonCall
wrappers (PyDict, PyArray, ...); these accept both, and plain Julia values.
============================================================================#
_todict(d::AbstractDict)  = Dict{String, Any}(string(k) => v for (k, v) in d)
_todict(d::Py)            = _todict(pyconvert(Any, d))
_todict(d::AbstractArray) = Dict{String, Any}[_todict(di) for di in d]

_vec(v::Py)             = pyconvert(Vector{Float64}, v)
_vec(v::AbstractArray)  = Vector{Float64}(vec(v))
_vec(v::Real)           = [Float64(v)]

function _mat(v::Py)
    A = pyconvert(Any, v)                                     # numpy array -> PyArray
    return A isa AbstractArray ? _mat(A) : _mat(pyconvert(Vector{Float64}, v))
end
_mat(v::AbstractMatrix) = Matrix{Float64}(v)
_mat(v::AbstractVector) = reshape(Vector{Float64}(v), :, 1)    # one level

_isnone(v)              = v === nothing || (v isa Py && pyisnone(v))

_ivec(v::Py)            = pyconvert(Vector{Int}, v)
_ivec(v::AbstractArray) = Vector{Int}(vec(v))
_ivec(v::Integer)       = [Int(v)]

_float(v::Py)   = pyconvert(Float64, v)
_float(v::Real) = Float64(v)
_bool(v::Py)    = pyconvert(Bool, v)
_bool(v::Bool)  = v
_bool(v::Real)  = v != 0
_str(v::Py)     = pyconvert(String, v)
_str(v)         = string(v)

function _check_size(name, A, dims...)
    all(size(A, d) == n for (d, n) in enumerate(dims)) ||
        error("cfg['$name'] has size $(size(A)), expected $(dims) (first dims)")
    return A
end

"""
    _jl(v)

Recursive Python -> Julia conversion of a value inside a sim dict (args / kw):
dict -> Dict{String,Any}, tuple -> Tuple, numeric numpy array / list -> Array{Float64}
(Array{Int} for integers, Array{Bool} for booleans), str -> String, other lists -> Vector{Any}
of converted elements. A nested list is NOT stacked into a matrix: pass matrices as numpy arrays.
"""
function _jl(v::Py)
    x = pyconvert(Any, v)
    return x isa Py ? x : _jl(x)          # no Julia equivalent: keep the Python object
end
_jl(v::AbstractDict)            = Dict{String, Any}(string(_jl(k)) => _jl(x) for (k, x) in v)
_jl(v::Tuple)                   = map(_jl, v)
_jl(v::AbstractArray{<:Bool})    = Array{Bool}(v)
_jl(v::AbstractArray{<:Integer}) = Array{Int}(v)
_jl(v::AbstractArray{<:Real})    = Array{Float64}(v)

function _jl(v::AbstractArray)
    x = [_jl(e) for e in v]
    isempty(x)                                   && return Float64[]
    all(e -> e isa Bool, x)                      && return Vector{Bool}(x)
    all(e -> e isa Integer && !(e isa Bool), x)  && return Vector{Int}(x)
    all(e -> e isa Real && !(e isa Bool), x)     && return Vector{Float64}(x)
    return x
end

_jl(v::AbstractString) = String(v)
_jl(v)                 = v

"keyword arguments whose Julia value is a Symbol (Python passes a str), e.g. method = :trbdf2"
const _SYMBOL_KW = (:method,)

"sim_dict['args'] -> Tuple of positional arguments"
_args(::Nothing)        = ()
_args(a::Tuple)         = a
_args(a::AbstractVector) = Tuple(a)
_args(a)                = (a,)

"sim_dict['kw'] -> NamedTuple of keyword arguments"
_kw(::Nothing)       = (;)
_kw(k::NamedTuple)   = k
function _kw(d::AbstractDict)
    ks = Tuple(Symbol(k) for k in keys(d))
    vs = Tuple((s in _SYMBOL_KW && v isa AbstractString) ? Symbol(v) : v for (s, v) in zip(ks, values(d)))
    return NamedTuple{ks}(vs)
end

"""
Convert one (already _jl-converted) sim dict to the form sim_routines.sim_manager! expects:
"type" => String, "args" => Tuple, "kw" => NamedTuple. Other keys (e.g. "name") are kept.
"""
function _sim_dict(s::AbstractDict)
    haskey(s, "type") || error("sim dict needs a 'type' key (one of the keys of sim_routines.sim_tree)")
    d = Dict{String, Any}(s)
    d["type"] = _str(s["type"])
    d["args"] = _args(get(s, "args", nothing))
    d["kw"]   = _kw(get(s, "kw", nothing))
    return d
end

#============================================================================
Julia -> Python conversion of results: NamedTuple / Dict -> dict, numeric arrays -> numpy
arrays (copied, same shape as in Julia), other vectors / tuples -> list / tuple.
============================================================================#
_py(x::NamedTuple)              = pydict(Dict{String, Any}(string(k) => _py(v) for (k, v) in pairs(x)))
_py(x::AbstractDict)            = pydict(Dict{String, Any}(string(k) => _py(v) for (k, v) in x))
_py(x::AbstractArray{<:Number}) = pyimport("numpy").array(Array(x))
_py(x::AbstractArray)           = pylist([_py(e) for e in x])
_py(x::Tuple)                   = pytuple([_py(e) for e in x])
_py(x::Symbol)                  = string(x)
_py(x)                          = x

#============================================================================
System struct
============================================================================#
"""
    build_system(cfg) -> pdd_np.system

Build the drift-diffusion system from the dict made by Structure.construct_system.
Python works in nm with 0-based indices; here x is converted to cm and the
interface indices to 1-based (index of the L node, R node = L + 1).

pdd_np.system takes capture coefficients C = sigma*vth [cm^3/s], so the cross sections
s_n, s_p (bulk) and sigma_* (interfaces) [cm^2] are multiplied by the vth of their node.
sys.vth = maximum(vth) is only informational.

Mobile ions (optional, coupled Newton solver only): 'ion_z' (list, charge number of each species),
'ion_N0' (N, nions) mean ion density = immobile compensating background [cm^-3] (0 = no ions at
that node) and 'ion_mu' (N, nions) ion mobility [cm^2/Vs]. A single species may be given as
length-N vectors.
"""
function build_system(cfg_py)
    cfg = _todict(cfg_py)

    #---mesh---------------------------------------------------------------
    x  = _vec(cfg["x"]) .* NM_TO_CM
    N  = length(x)
    N >= 2 || error("the mesh needs at least 2 nodes")
    interfaces = _ivec(cfg["interfaces"]) .+ 1
    all(1 .<= interfaces .< N) || error("interface index out of range")
    nI = length(interfaces)

    T                = _float(get(cfg, "T", 293.0))
    bulk_trap_charge = _bool(get(cfg, "bulk_trap_charge", true))
    excitons         = _bool(get(cfg, "excitons", false))
    STEs             = _bool(get(cfg, "STEs", false))

    #---material vectors (N)----------------------------------------------
    nodal(key) = _check_size(key, _vec(cfg[key]), N)
    nodal(key, default) = haskey(cfg, key) ? nodal(key) : fill(Float64(default), N)

    vth_x = nodal("vth", 1e7)
    vth   = maximum(vth_x)

    #---bulk traps (N, levels)----------------------------------------------
    trap(key) = _check_size(key, _mat(cfg[key]), N)
    Nt  = trap("Nt")
    M   = size(Nt, 2)
    Et  = _check_size("Et", trap("Et"),  N, M)
    # bulk capture coefficients sigma*vth [cm^3/s]
    C_n = _check_size("s_n", trap("s_n"), N, M) .* vth_x
    C_p = _check_size("s_p", trap("s_p"), N, M) .* vth_x
    zt  = _check_size("zt", trap("zt"),  N, M)

    #---interfaces (nI, levels) and (nI)-------------------------------------
    Nit = _check_size("Nit", _mat(cfg["Nit"]), nI)
    Mi  = size(Nit, 2)
    Eit = _check_size("Eit", _mat(cfg["Eit"]), nI, Mi)
    zit = _check_size("zit", _mat(cfg["zit"]), nI, Mi)
    itf(key, default) = haskey(cfg, key) ? _check_size(key, _vec(cfg[key]), nI) : fill(Float64(default), nI)
    An, Ap = interface_richardson(interfaces, nodal("chi"), nodal("Eg"), nodal("Nc"), nodal("Nv"),   # vn, vp: NaN = thermionic
                                  itf("An", 120.17), itf("Ap", 120.17), itf("vn", NaN), itf("vp", NaN), T)
    # interface capture coefficients sigma*vth [cm^3/s], with the vth of each side
    CnL = itf("sigma_nL", 1e-15) .* vth_x[interfaces]
    CpL = itf("sigma_pL", 1e-15) .* vth_x[interfaces]
    CnR = itf("sigma_nR", 1e-15) .* vth_x[interfaces .+ 1]
    CpR = itf("sigma_pR", 1e-15) .* vth_x[interfaces .+ 1]

    #---mobile ions (N, nions)--------------------------------------------------
    ion_z  = haskey(cfg, "ion_z") ? _vec(cfg["ion_z"]) : Float64[]
    nion   = length(ion_z)
    ionmat(key) = (haskey(cfg, key) && nion > 0) ? _check_size(key, _mat(cfg[key]), N, nion) : zeros(N, nion)
    ion_N0 = ionmat("ion_N0")
    ion_mu = ionmat("ion_mu")

    #---photon recycling (N, N): recycling[i,j] = P(photon emitted in box j reabsorbed in box i)
    recycling = (haskey(cfg, "recycling") && !_isnone(cfg["recycling"])) ?
                _check_size("recycling", _mat(cfg["recycling"]), N, N) : zeros(0, 0)

    sys = system(x = x, interfaces = interfaces, T = T,
                 chi = nodal("chi"), Eg = nodal("Eg"), Nc = nodal("Nc"), Nv = nodal("Nv"),
                 mu_n = nodal("mu_n"), mu_p = nodal("mu_p"), eps_r = nodal("eps_r"),
                 C = nodal("C"), vth = vth,
                 Nt = Nt, Et = Et, C_n = C_n, C_p = C_p, zt = zt,
                 bulk_trap_charge = bulk_trap_charge,
                 k2 = nodal("k2", 0.0), k3_n = nodal("k3_n", 0.0), k3_p = nodal("k3_p", 0.0),
                 ion_z = ion_z, ion_N0 = ion_N0, ion_mu = ion_mu, recycling = recycling,
                 excitons = excitons, STEs = STEs,
                 Nit = Nit, Eit = Eit, zit = zit, An = An, Ap = Ap,
                 CnL = CnL, CnR = CnR, CpL = CpL, CpR = CpR)
    validate_system(sys)
    return sys
end

#============================================================================
Boundary conditions
============================================================================#
"""
    build_bc(sys, bc; kw...) -> (sys, pdd_np.boundaryCondition)

bc is the Python dict {'kind_L': 'Ohmic' | 'Neumann' | 'Schottky', 'kind_R': ..., ...}; see
pdd_np.build_contacts for its keys. `sys` is returned because traps at a Schottky contact are added to it.
"""
build_bc(sys::system, bc_py; kw...) =
    build_contacts(sys, Dict{String, Any}(k => startswith(k, "kind") ? _str(v) : _float(v)
                                          for (k, v) in _todict(bc_py) if !_isnone(v)); kw...)

"Build (sys, bc) in one call (used by Structure.build_julia_system)."
function build_system_and_bc(cfg_py, bc_py)
    vth = haskey(_todict(cfg_py), "vth") ? _vec(_todict(cfg_py)["vth"]) : [1e7]
    return build_bc(build_system(cfg_py), bc_py; vth = (vth[1], vth[end]))
end

#============================================================================
Main entry point from Python
============================================================================#
"""
    pdd_from_py_main(cfg_py, sim_dict_py, bc_py)

cfg_py:      dict for building the system struct (Structure.construct_system)
sim_dict_py: experimental conditions: ONE sim dict, or a list of sim dicts, each
                 {'type': key of sim_routines.sim_tree,
                  'args': tuple/list of positional arguments after (sys, bc),
                  'kw':   dict of keyword arguments}
bc_py:       boundary conditions (see build_bc)

The equilibrium state is solved once and shared by all sims in the list.
Returns the results of each sim as a Python dict (numeric arrays as numpy arrays, in the
Julia index order documented by each sim routine): one dict for one sim dict, a list of
dicts for a list.
"""
function pdd_from_py_main(cfg_py, sim_dict_py, bc_py)
    #---build system struct and boundary conditions------------------------------
    sys, bc = build_system_and_bc(cfg_py, bc_py)

    #---convert sim_dicts and send to main simulation driver---------------------
    sims   = _jl(sim_dict_py)
    single = sims isa AbstractDict
    sim_list = Dict{String, Any}[_sim_dict(s) for s in (single ? [sims] : sims)]

    sim_manager!(sys, bc, sim_list) #run sims, sim_list gets updated in place

    #---repackage for python-----------------------------------------------------
    results = [_py(s["results"]) for s in sim_list]
    return single ? results[1] : pylist(results)
end

end #module