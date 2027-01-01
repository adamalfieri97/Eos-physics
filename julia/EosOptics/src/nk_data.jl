# Wavelength-resolved optical constants that can be evaluated on any grid.
#
# Julia port of src/Eos/Optics/nkDataclass.py:
#   nk_data             -> NKData             tabulated n + ik, linear interpolation,
#                                             error outside the tabulated range
#   nk_parametric_model -> NKParametricModel  n + ik from a model of photon energy
#                                             or wavelength
# Both are callables nk(wls) -> Vector{ComplexF64}, which get_material and
# construct_n accept as a layer material. Wavelengths are in nm.

const HC_EVNM = 1239.84193   # h c / q [eV nm]

"Supertype of the callable optical-constant types ([`NKData`](@ref), [`NKParametricModel`](@ref))."
abstract type AbstractNK end

"""
    NKData(wls, mat)

Tabulated complex refractive index n + ik.
- `mat` a material name (key of [`MatDict`](@ref)): the file's own wavelength grid
  and range are used, `wls` is ignored (may be `nothing`);
- `mat` a vector of n + ik on `wls` [nm] (any order, no duplicate wavelengths).

`d(wls)` interpolates linearly; wavelengths outside `[d.wl_min, d.wl_max]` throw
a `DomainError` (no extrapolation). Fields `wl`, `nk` hold the sorted table.
"""
struct NKData <: AbstractNK
    wl::Vector{Float64}
    nk::Vector{ComplexF64}
    wl_min::Float64
    wl_max::Float64
    source::String
end

const _NK_RTOL = 1e-9   # relative tolerance on the range ends (round-off from E <-> wl)

function NKData(wls, mat)
    if mat isa AbstractString
        wl, nk = get_index(mat, nothing; interp=false)
        source = String(mat)
    else
        wls === nothing && throw(ArgumentError("NKData: wls is needed when mat is an array"))
        wl, nk = wls, mat
        source = "array"
    end
    wl = collect(Float64, vec(wl))
    nk = collect(ComplexF64, vec(nk))
    length(wl) == length(nk) ||
        throw(DimensionMismatch("NKData: $(length(nk)) nk values for $(length(wl)) wavelengths"))
    length(wl) >= 2 ||
        throw(ArgumentError("NKData: need at least 2 points (use a number for a constant nk)"))
    o = sortperm(wl)
    wl, nk = wl[o], nk[o]
    any(diff(wl) .<= 0) && throw(ArgumentError("NKData: duplicate wavelengths"))
    return NKData(wl, nk, wl[1], wl[end], source)
end

function (d::NKData)(wls::AbstractArray{<:Real})
    tol = _NK_RTOL * d.wl_max
    if !isempty(wls)
        lo, hi = extrema(wls)
        (lo < d.wl_min - tol || hi > d.wl_max + tol) && throw(DomainError((lo, hi),
            "NKData ($(d.source)): wavelengths $(_g4(lo))-$(_g4(hi)) nm are outside the range " *
            "where nk is defined ($(_g4(d.wl_min))-$(_g4(d.wl_max)) nm)"))
    end
    return map(w -> _interp_sorted(d.wl, d.nk, clamp(Float64(w), d.wl_min, d.wl_max)), wls)
end
(d::NKData)(wl::Real) = d([wl])[1]

Base.show(io::IO, d::NKData) = print(io, "NKData($(d.source), $(_g4(d.wl_min))-$(_g4(d.wl_max)) nm)")

_g4(x) = @sprintf("%.4g", x)

"""
    NKParametricModel(fun, params=(); use_E=true, wl_range=nothing)

n + ik from a model `fun(x, params...)`, with `x` the vector of photon energies
[eV] (`use_E=true`, x = $(HC_EVNM)/λ) or of wavelengths [nm] (`use_E=false`).
`fun` gets the whole vector and may return a vector of the same length or a
number (constant). `wl_range = (wl_min, wl_max)` [nm]: calls outside it throw a
`DomainError`; `nothing` disables the check.
"""
struct NKParametricModel{F} <: AbstractNK
    fun::F
    params::Tuple
    use_E::Bool
    wl_range::Union{Nothing,Tuple{Float64,Float64}}
end

function NKParametricModel(fun, params=(); use_E::Bool=true, wl_range=nothing)
    (fun isa Number || fun isa AbstractArray) &&
        throw(ArgumentError("NKParametricModel: fun must be callable"))
    wr = wl_range === nothing ? nothing : (Float64(minimum(wl_range)), Float64(maximum(wl_range)))
    return NKParametricModel(fun, Tuple(params), use_E, wr)
end

function (m::NKParametricModel)(wls::AbstractArray{<:Real})
    if m.wl_range !== nothing && !isempty(wls)
        lo, hi = extrema(wls)
        (lo < m.wl_range[1] || hi > m.wl_range[2]) && throw(DomainError((lo, hi),
            "NKParametricModel ($(_fname(m.fun))): wavelengths outside the valid range $(m.wl_range) nm"))
    end
    x = m.use_E ? HC_EVNM ./ Float64.(wls) : Float64.(wls)
    nk = m.fun(x, m.params...)
    nk isa Number && return fill(ComplexF64(nk), size(wls))
    length(nk) == length(wls) ||
        throw(DimensionMismatch("NKParametricModel: fun returned $(length(nk)) values for $(length(wls)) wavelengths"))
    return reshape(collect(ComplexF64, nk), size(wls))
end
(m::NKParametricModel)(wl::Real) = m([wl])[1]

Base.show(io::IO, m::NKParametricModel) = print(io, "NKParametricModel($(_fname(m.fun)), $(m.params))")

_fname(f) = f isa Function ? nameof(f) : nameof(typeof(f))
