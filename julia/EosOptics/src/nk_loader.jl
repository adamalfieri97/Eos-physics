# Optical-constant files and the refractive-index matrix of a layer stack.
#
# Julia port of src/Eos/Optics/nkLoader.py. Wavelengths are in nm, indices are
# n + ik (ComplexF64). Function names follow the Python module so call sites port
# one to one; the differences are listed in each docstring.

# =============================================================================
# Unit / representation helpers
# =============================================================================
"`E2Lambda(u)`: photon energy [eV] <-> wavelength [nm] (1239.84 / u, works both ways)."
E2Lambda(u) = 1239.84 ./ u

"`n2eps(n, k)`: (n + ik)^2 = n^2 - k^2 + 2ink."
n2eps(n, k) = @. n^2 - k^2 + 2im * n * k

"`linearAverage_nk(x, x1, x2, y1, y2)`: linear interpolation between (x1, y1) and (x2, y2) at x."
linearAverage_nk(x, x1, x2, y1, y2) = @. y1 + (y2 - y1) * (x - x1) / (x2 - x1)

"`eps2n(re, im) -> (n, k)` from the real and imaginary permittivity."
function eps2n(re, im)
    cmod = @. sqrt(re^2 + im^2)
    return (@. sqrt((cmod + re) / 2)), (@. sqrt((cmod - re) / 2))
end

# =============================================================================
# Linear interpolant (scipy.interpolate.interp1d, kind='linear')
# =============================================================================
"""
    LinearInterp(x, y)

Callable linear interpolant, like `scipy.interpolate.interp1d(x, y)`: `x` need
not be sorted, and evaluating outside `[minimum(x), maximum(x)]` throws a
`DomainError` (interp1d's default `bounds_error=True`). `f(xq)` takes a number or
an array.
"""
struct LinearInterp{T<:Number}
    x::Vector{Float64}
    y::Vector{T}
    function LinearInterp(x::AbstractVector{<:Real}, y::AbstractVector{T}) where {T<:Number}
        length(x) == length(y) || throw(DimensionMismatch("LinearInterp: $(length(y)) values for $(length(x)) points"))
        length(x) >= 2 || throw(ArgumentError("LinearInterp: need at least 2 points"))
        o = sortperm(x)
        new{T}(Float64.(x[o]), collect(y[o]))
    end
end

# linear interpolation on sorted x, same arithmetic as interp1d (kind='linear')
function _interp_sorted(x::Vector{Float64}, y::AbstractVector, xq::Real)
    (xq < x[1] || xq > x[end]) &&
        throw(DomainError(xq, "outside the interpolation range [$(x[1]), $(x[end])]"))
    hi = clamp(searchsortedfirst(x, xq), 2, length(x))
    lo = hi - 1
    slope = (y[hi] - y[lo]) / (x[hi] - x[lo])
    return slope * (xq - x[lo]) + y[lo]
end
(f::LinearInterp)(xq::Real) = _interp_sorted(f.x, f.y, xq)
(f::LinearInterp)(xq::AbstractArray) = f.(xq)

_interp_check_kind(kind) = kind in (:linear, "linear") ||
    throw(ArgumentError("only kind = :linear interpolation is ported (got $(repr(kind)))"))

# =============================================================================
# Where the optical-constant files live
# =============================================================================
const _OC_DEFAULT = normpath(joinpath(@__DIR__, "..", "..", "..", "src", "Eos", "MatData", "Optical Constants"))
const _OC_FOLDER = Ref(_OC_DEFAULT)
const _MATDICT_FILE = "MatDict.json"

"""
    oc_folder() -> String
    set_oc_folder!(path)

Folder that `MatDict` file names are resolved in. Defaults to the repository's
`src/Eos/MatData/Optical Constants` (the `oc_fol` of nkLoader.py), or the
`EOS_OC_FOLDER` environment variable when it is set.
"""
oc_folder() = get(ENV, "EOS_OC_FOLDER", _OC_FOLDER[])
set_oc_folder!(path::AbstractString) = (_OC_FOLDER[] = String(path))

"""
    MatDict :: Dict{String,String}

Material name -> file in [`oc_folder`](@ref). Files hold three columns,
wavelength, n and k (`.csv` comma-, `.txt` tab-separated; wavelengths below 1
are taken as µm), or are refractiveindex.info 'tabulated nk' YAML, or `.xls(x)`
sheets with columns `lambda`, `n`, `k` (needs `using XLSX`).

Read from `MatDict.json` in that folder when EosOptics is loaded; add entries there to use
your own files.
"""
const MatDict = Dict{String,String}()

"`read_matdict()`: MatDict.json of [`oc_folder`](@ref), or the repository's if that folder has none."
function read_matdict()
    path = joinpath(oc_folder(), _MATDICT_FILE)
    return Dict{String,String}(JSON.parsefile(isfile(path) ? path : joinpath(_OC_DEFAULT, _MATDICT_FILE)))
end

# =============================================================================
# File readers
# =============================================================================
"""
    loadtxt(path, delim) -> Matrix{Float64}

Numeric table like `np.loadtxt(path, delimiter=delim)`: blank lines and text
after `#` are skipped; every row must have the same number of columns.
"""
function loadtxt(path::AbstractString, delim::Char)
    rows = Vector{Vector{Float64}}()
    for (ln, line) in enumerate(eachline(path))
        line = strip(first(split(line, '#'; limit=2)))
        isempty(line) && continue
        vals = try
            parse.(Float64, strip.(split(line, delim)))
        catch err
            err isa ArgumentError || rethrow()
            throw(ArgumentError("$path, line $ln: cannot read numbers from $(repr(line))"))
        end
        isempty(rows) || length(vals) == length(rows[1]) ||
            throw(ArgumentError("$path, line $ln: $(length(vals)) columns, expected $(length(rows[1]))"))
        push!(rows, vals)
    end
    isempty(rows) && throw(ArgumentError("$path: no data"))
    return permutedims(reduce(hcat, rows))
end

"""
    read_refractiveindex_info(path) -> (wl [nm], n, k)

Reads a refractiveindex.info 'tabulated nk' YAML file (wavelengths in µm): the
rows after `data: |` up to the first line that is not three numbers.
"""
function read_refractiveindex_info(path::AbstractString)
    lines = readlines(path)
    i0 = findfirst(l -> startswith(strip(l), "data: |"), lines)
    i0 === nothing && throw(ArgumentError("$path: no 'data: |' block"))
    rows = Vector{NTuple{3,Float64}}()
    for line in @view lines[i0+1:end]
        parts = split(line)
        length(parts) < 3 && break
        v = tryparse.(Float64, parts[1:3])
        any(isnothing, v) && break
        push!(rows, (v[1], v[2], v[3]))
    end
    return 1000 .* first.(rows), getindex.(rows, 2), getindex.(rows, 3)
end

"""
    readData_refractiveIndexInfo(fl) -> Matrix (rows × 3: wl [nm], n, k)

Same file format as [`read_refractiveindex_info`](@ref), for a file name in
[`oc_folder`](@ref); returns the table as a matrix.
"""
function readData_refractiveIndexInfo(fl::AbstractString)
    wl, n, k = read_refractiveindex_info(joinpath(oc_folder(), fl))
    return hcat(wl, n, k)
end

"""
    read_xlsx_table(path) -> Dict{String,Vector{Float64}}

First sheet of an Excel file, header row -> column (like `pandas.read_excel`).
Needs the XLSX package: run `using XLSX` first (a package extension of EosOptics).
"""
function read_xlsx_table(path::AbstractString)
    isempty(methods(_xlsx_table)) &&
        error("reading $path needs the XLSX package: run `using XLSX` (add it to your environment if needed)")
    return _xlsx_table(path)
end
function _xlsx_table end   # defined in ext/EosOpticsXLSXExt.jl

_xlsx_col(t, name, path) = haskey(t, name) ? t[name] :
    throw(KeyError("$path has no column $(repr(name)); columns: $(join(sort(collect(keys(t))), ", "))"))

"""
    get_index(mat, lamb=nothing; kind=:linear, interp=true)

n + ik of material `mat` (a key of [`MatDict`](@ref)).
- `interp=true`: interpolated on the wavelengths `lamb` [nm]; throws outside the
  file's range, like scipy's interp1d. Returns `Vector{ComplexF64}` (or a number
  for a scalar `lamb`).
- `interp=false`: the file's own data, `(wl [nm], nk)`.

Only linear interpolation is ported (`kind` is checked, not used).
"""
function get_index(mat::AbstractString, lamb=nothing; kind=:linear, interp::Bool=true, microns=false)
    haskey(MatDict, mat) || throw(KeyError("unknown material $(repr(mat)); known: $(join(sort(collect(keys(MatDict))), ", "))"))
    file = MatDict[mat]
    path = joinpath(oc_folder(), file)
    isfile(path) || throw(ArgumentError("material $(repr(mat)): file not found: $path"))

    rii = occursin("refractiveindex.info", open(readline, path))
    if rii
        lam, n, k = read_refractiveindex_info(path)
    elseif occursin(".csv", file) || occursin(".txt", file)
        data = loadtxt(path, occursin(".txt", file) ? '\t' : ',')
        lam, n, k = data[:, 1], data[:, 2], data[:, 3]
        minimum(lam) < 1 && (lam = lam .* 1000)
    elseif occursin(".xls", file)
        t = read_xlsx_table(path)
        lam, n, k = _xlsx_col(t, "lambda", path), _xlsx_col(t, "n", path), _xlsx_col(t, "k", path)
    else
        throw(ArgumentError("material $(repr(mat)): unsupported file type $file"))
    end

    if interp
        _interp_check_kind(kind)
        lamb === nothing && throw(ArgumentError("get_index: give wavelengths `lamb`, or interp=false"))
        fn, fk = LinearInterp(lam, n), LinearInterp(lam, k)
        return lamb isa Real ? complex(fn(lamb), fk(lamb)) :
               ComplexF64[complex(fn(l), fk(l)) for l in lamb]
    else
        return collect(Float64, lam), complex.(Float64.(n), Float64.(k))
    end
end

"""
    get_material(mat, lamb, name="material") -> Vector{ComplexF64}

n + ik of `mat` on the wavelengths `lamb` [nm], one value per wavelength. `mat` can be
- a `String`: key of [`MatDict`](@ref) (file interpolated on `lamb`);
- a number: wavelength-independent index;
- a vector of length 1 (constant) or `length(lamb)` (already on `lamb`);
- anything callable as `mat(lamb)`, e.g. [`NKData`](@ref) or [`NKParametricModel`](@ref).
"""
function get_material(mat, lamb, name::AbstractString="material")
    lamb = lamb isa Real ? [Float64(lamb)] : collect(Float64, vec(lamb))
    L = length(lamb)
    if mat isa AbstractString
        return get_index(mat, lamb)
    elseif mat isa Number
        return fill(ComplexF64(mat), L)
    elseif mat isa AbstractArray
        v = vec(mat)
        length(v) == 1 && return fill(ComplexF64(v[1]), L)
        length(v) == L && return collect(ComplexF64, v)
        throw(DimensionMismatch("$name: nk array of length $(length(v)) cannot be used on $L wavelengths; " *
                                "give it as NKData(wls, nk) so it can be evaluated on other grids"))
    elseif applicable(mat, lamb)
        v = mat(lamb)
        v isa Number && return fill(ComplexF64(v), L)
        length(v) == 1 && return fill(ComplexF64(first(v)), L)
        length(v) == L || throw(DimensionMismatch("$name: callable returned $(length(v)) values for $L wavelengths"))
        return collect(ComplexF64, vec(v))
    else
        throw(ArgumentError("$name: unsupported nk type $(typeof(mat))"))
    end
end

"""
    construct_n(lamb, mats, n_inc, n_sub) -> Matrix{ComplexF64}   # length(lamb) × (length(mats) + 2)
    construct_n(lamb, mats, n_inc, n_sub, N_wl, N)                # Python signature, sizes checked

Complex index matrix of a stack, as `stack_lee` / `stack_active_on_mesh` take it:
column 1 = `n_inc`, columns 2..end-1 = `mats`, last column = `n_sub`. Each entry
is anything [`get_material`](@ref) accepts.
"""
function construct_n(lamb, mats, n_inc, n_sub)
    lamb = lamb isa Real ? [Float64(lamb)] : collect(Float64, vec(lamb))
    n = Matrix{ComplexF64}(undef, length(lamb), length(mats) + 2)
    n[:, 1] = get_material(n_inc, lamb, "n_inc")
    for (i, mat) in enumerate(mats)
        n[:, i+1] = get_material(mat, lamb, "mats[$i]")
    end
    n[:, end] = get_material(n_sub, lamb, "n_sub")
    return n
end
function construct_n(lamb, mats, n_inc, n_sub, N_wl::Integer, N::Integer)
    N_wl == length(lamb) || throw(DimensionMismatch("N_wl = $N_wl but $(length(lamb)) wavelengths"))
    N == length(mats) + 1 || throw(DimensionMismatch("N = $N but length(mats) + 1 = $(length(mats) + 1)"))
    return construct_n(lamb, mats, n_inc, n_sub)
end

# =============================================================================
# Composition-dependent alloys
# =============================================================================
"""
    AlGaAs(x; lam=nothing, get_alpha=false, alpha_interp_E=true)

Optical constants of AlₓGa₁₋ₓAs (0 ≤ x ≤ 0.45), linearly averaged between the
Papatryfonos et al. data sets (AIP Adv. 11, 025327 (2021)). Returns
- `get_alpha=true`: α = 4πk/λ [1/nm], as a [`LinearInterp`](@ref) over photon
  energy [eV] (`alpha_interp_E=true`), else on `lam`, else `(wl, α)`;
- otherwise n + ik on `lam`, or the rows × 3 table (wl [nm], n, k) when `lam` is not given.
"""
function AlGaAs(x::Real; lam=nothing, get_alpha::Bool=false, alpha_interp_E::Bool=true)
    x > 0.5 && throw(ArgumentError("x should be < 0.45. Values of 0.45 < x < 0.5 will return " *
                                   "values for x = 0.45. Values greater than 0.5 will not be calculated."))
    alloys = [10, 22, 34, 41, 45]
    if abs(x) < 0.01
        d = readData_refractiveIndexInfo("GaAs_Papatryfonos.txt")
    elseif x > 0.449
        d = readData_refractiveIndexInfo("AlGaAs_Papatryfonos-45.txt")
    elseif any(abs.(x .- alloys ./ 100) .< 0.01)
        i0 = argmin(abs.(x .- alloys ./ 100))
        d = readData_refractiveIndexInfo("AlGaAs_Papatryfonos-$(alloys[i0]).txt")
    else
        if x < 0.1
            f0, f1, x0, x1 = "GaAs_Papatryfonos.txt", "AlGaAs_Papatryfonos-10.txt", 0.0, 0.1
        else
            xi = trunc(Int, 100 * x)
            i0 = findfirst(i -> alloys[i] < xi < alloys[i+1], 1:length(alloys)-1)
            i0 === nothing && throw(ArgumentError("AlGaAs: no data pair brackets x = $x"))
            f0, f1 = "AlGaAs_Papatryfonos-$(alloys[i0]).txt", "AlGaAs_Papatryfonos-$(alloys[i0+1]).txt"
            x0, x1 = alloys[i0] / 100, alloys[i0+1] / 100
        end
        d0 = readData_refractiveIndexInfo(f0)
        d1 = readData_refractiveIndexInfo(f1)
        size(d0) == size(d1) || throw(DimensionMismatch("AlGaAs: $f0 and $f1 are on different grids"))
        d = copy(d0)
        d[:, 2] = linearAverage_nk(x, x0, x1, d0[:, 2], d1[:, 2])
        d[:, 3] = linearAverage_nk(x, x0, x1, d0[:, 3], d1[:, 3])
    end

    has_lam = lam !== nothing && !isempty(lam)
    if get_alpha
        alpha = 4π .* d[:, 3] ./ d[:, 1]
        alpha_interp_E && return LinearInterp(E2Lambda(d[:, 1]), alpha)
        has_lam && return LinearInterp(d[:, 1], alpha)(lam)
        return d[:, 1], alpha
    end
    if has_lam
        fn, fk = LinearInterp(d[:, 1], d[:, 2]), LinearInterp(d[:, 1], d[:, 3])
        return complex.(fn(lam), fk(lam))
    end
    return d
end

# =============================================================================
# Absorption coefficient, file rewriting, effective medium
# =============================================================================
"""
    get_alpha(mat; interpolate_E=true)

α = 4πk/λ [1/nm] of material `mat`: a [`LinearInterp`](@ref) over photon energy
[eV], or `(wl, α)` when `interpolate_E=false`.
"""
function get_alpha(mat::AbstractString; interpolate_E::Bool=true)
    lam, idx = get_index(mat, nothing; interp=false)
    alpha = 4π .* imag.(idx) ./ lam
    return interpolate_E ? LinearInterp(E2Lambda(lam), alpha) : (lam, alpha)
end

"""
    rewrite_index(mat)

Rewrites the `.csv`/`.txt` file of `mat` in place, tab-separated, with the
wavelength column converted to nm if it was in µm. (Like the Python, the file
keeps its name, so a `.csv` ends up tab-separated.)
"""
function rewrite_index(mat::AbstractString)
    file = MatDict[mat]
    path = joinpath(oc_folder(), file)
    data = loadtxt(path, occursin(".txt", file) ? '\t' : ',')
    if minimum(data[:, 1]) < 1
        data[:, 1] .*= 1000
    end
    open(path, "w") do io
        for r in eachrow(data)
            println(io, join((@sprintf("%.18e", v) for v in r), '\t'))
        end
    end
    return nothing
end

"""
    EMA(mi, f, lam; mm=1.0) -> Vector{ComplexF64}

Maxwell-Garnett effective index of inclusions `mi` at fill factor `f` (0 ≤ f ≤ 1)
in a matrix `mm`, on wavelengths `lam`. `mi` and `mm` are each a material name
(its index is squared to a permittivity), a number or a vector of permittivities.

Differs from nkLoader.EMA in one place: a material name given as `mm` is used for
the matrix (the Python looks up `mi` there).
"""
function EMA(mi, f::Real, lam; mm=1.0)
    L = length(lam)
    perm(m) = m isa AbstractString ? get_index(m, lam) .^ 2 :
             m isa AbstractVector ? collect(ComplexF64, m) : fill(ComplexF64(m), L)
    ei, em = perm(mi), perm(mm)
    return @. sqrt(em * (2f * (ei - em) + ei + 2em) / (ei + 2em - f * (ei - em)))
end
