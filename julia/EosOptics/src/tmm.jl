# Normal-incidence absorption profile Q(x) of a planar multilayer on a given
# position mesh.
#
# Julia port of `StackActiveOnMesh` / `getQOnMesh` in src/Eos/Optics/TMM.py:
# same physics (Pettersson et al. transfer matrices, Eq. 14-24, TE at normal
# incidence, I0 = 1), same rules for assigning mesh nodes to layers, same
# output. The per-wavelength stack coefficients are built once per layer,
# then every mesh node is evaluated in a single fused, threaded loop.

"2x2 complex matrix [a11 a12; a21 a22] (transfer-matrix convention)."
struct M2
    a11::ComplexF64
    a12::ComplexF64
    a21::ComplexF64
    a22::ComplexF64
end

@inline Base.:*(A::M2, B::M2) = M2(A.a11 * B.a11 + A.a12 * B.a21, A.a11 * B.a12 + A.a12 * B.a22,
                                   A.a21 * B.a11 + A.a22 * B.a21, A.a21 * B.a12 + A.a22 * B.a22)

"Interface matrix (1/t)[1 r; r 1] between media nj -> nk (TE, normal incidence)."
@inline function tmm_interface(nj::ComplexF64, nk::ComplexF64)
    s = nj + nk
    r = (nj - nk) / s
    t = 2 * nj / s
    M2(1 / t, r / t, r / t, 1 / t)
end

"Propagation matrix diag(exp(-iφ), exp(iφ))."
@inline tmm_propagation(φ::ComplexF64) = M2(cis(-φ), 0, 0, cis(φ))

"Coefficients of Q(x) = s·(e^{-αx} + ρ² e^{-α(2d-x)} + c·cos(k4(d-x) + δ)) for one (λ, layer)."
struct QCoef
    α::Float64    # absorption coefficient, 1/nm
    ρ2::Float64   # |r2|^2
    c::Float64    # 2|r2| e^{-α d}
    k4::Float64   # 4π n / λ
    δ::Float64    # arg(r2)
    d::Float64    # layer thickness
    s::Float64    # α · T_j
end

@inline qeval(q::QCoef, x::Float64) =
    (exp(-q.α * x) + q.ρ2 * exp(-q.α * (2 * q.d - x)) + q.c * cos(q.k4 * (q.d - x) + q.δ)) * q.s

"Q(x) coefficients for layer column `jc` at wavelength λ (getQOnMesh, Eq. 14-24)."
function qcoef(nrow::AbstractVector{ComplexF64}, thick::Vector{Float64}, jc::Int, λ::Float64)
    m = length(nrow) - 1                       # number of interfaces
    prop(c) = tmm_propagation(2π * nrow[c] * thick[c] / λ)
    iface(c) = tmm_interface(nrow[c], nrow[c+1])

    S1 = iface(1)                               # everything above the layer
    for c in 2:jc-1
        S1 = S1 * prop(c) * iface(c)
    end
    S2 = iface(jc)                              # everything below the layer
    for c in jc+1:m
        S2 = S2 * prop(c) * iface(c)
    end

    r1_ = -S1.a12 / S1.a11                      # Eq. (14)-(16)
    r2 = S2.a21 / S2.a11
    t1 = 1 / S1.a11

    na = nrow[jc]
    d = thick[jc]
    ξ = 2π * na / λ
    α = 4π * imag(na) / λ
    nj = real(na)
    Tj = nj / real(nrow[1]) * abs(t1 / (1 - r1_ * r2 * exp(2im * ξ * d)))^2   # Eq. (18)
    ρ = abs(r2)
    QCoef(α, ρ^2, 2 * ρ * exp(-α * d), 4π * nj / λ, angle(r2), d, α * Tj)
end

"""
Layer column of `n` for every mesh node (0 = outside the stack or not wanted),
plus the node position local to that layer. Reproduces the assignment rules of
TMM.StackActiveOnMesh exactly (see its docstring).
"""
function assign_layers(x::Vector{Float64}, thick::Vector{Float64}, wanted::Vector{Int},
                       move_lone::Bool)
    # Python row convention: v = 1 … m-1 are the layers, column of n = v + 1
    bounds = cumsum(thick)                       # top of layer v is bounds[v]
    # Snap nodes that are within round-off of a layer boundary onto it. The mesh is built
    # layer by layer and shifted by x_offset, so a node meant to sit exactly on a boundary can
    # land an ulp past it (it then counted as "outside", or as an emitter dipole beyond the
    # layer's thickness, which stack_lee rejects).
    tolx = 1e-9*max(abs(bounds[end]), 1.0)
    x = map(x) do xi
        j = clamp(searchsortedfirst(bounds, xi), 1, length(bounds))
        for b in (bounds[j], bounds[max(j - 1, 1)])
            abs(xi - b) <= tolx && return b
        end
        xi
    end
    inner = bounds[2:end-1]                      # internal interfaces
    on_iface = [xi in inner for xi in x]
    Nx = length(x)
    v = [searchsortedfirst(bounds, xi) - 1 for xi in x]     # interface node -> layer above
    dup = falses(Nx)
    for i in 2:Nx
        dup[i] = x[i] == x[i-1] && on_iface[i]
    end
    v .+= dup                                    # 2nd copy of a node -> layer below
    v[x .== 0] .= 1                              # top surface belongs to mats[1]
    outside = (x .< 0) .| (x .> bounds[end])

    if move_lone                                 # only when layers were selected
        # lone interface node between an unwanted layer above and a wanted layer
        # below goes to the wanted one, so its top edge is not zeroed
        for i in 1:Nx
            lone = on_iface[i] && !dup[i] && (i == Nx || x[i] != x[i+1])
            if lone && !(v[i] in wanted) && (v[i] + 1 in wanted)
                v[i] += 1
            end
        end
    end

    col = zeros(Int, Nx)
    xloc = zeros(Nx)
    for i in 1:Nx
        if !outside[i] && v[i] in wanted
            col[i] = v[i] + 1
            xloc[i] = clamp(x[i] - bounds[v[i]], 0.0, thick[v[i] + 1])   # round-off of cumsum
        end
    end
    col, xloc
end

"""
    stack_active_on_mesh(wls, n, ths, x; active=nothing, x_offset=0.0,
                         threaded=true) -> Matrix{Float64}  (W × length(x))

Absorption profile Q(x) in 1/nm (incident intensity I0 = 1) at normal
incidence, evaluated on the mesh `x` (Julia port of
`TMM.StackActiveOnMesh`; same physics and node-assignment rules).

- `wls`, `n`, `ths`: as in [`stack_lee`](@ref). `n` is W × (N+1) (one row per
  wavelength), i.e. the **transpose** of the `n` that the Python function takes.
- `x`: positions in nm; `x = x_offset` is the top of the first layer. Nodes
  outside the stack get Q = 0. A node on an interface belongs to the layer above,
  or to the layer below if only that one is in `active`; a duplicated interface
  node gives its first copy to the layer above and its second to the layer below.
- `active`: `nothing` (every layer) or one or more **columns of `n`**
  (2 … N), the same convention as `eml` in `stack_lee`. This is the Python
  `active_indices` plus two.
- `threaded`: spread mesh nodes over threads (only for ≥ 32768 (λ, x) points;
  smaller problems always run on one thread).

A scalar wavelength with `n` as a vector of length N+1 returns a vector.
"""
function stack_active_on_mesh(wls::AbstractVector{<:Real}, n::AbstractMatrix{<:Number},
                              ths::AbstractVector{<:Real}, x::AbstractVector{<:Real};
                              active=nothing, x_offset::Real=0.0, threaded::Bool=true)
    W = length(wls)
    size(n, 1) == W || throw(DimensionMismatch("n must have one row per wavelength"))
    N = size(n, 2) - 1
    length(ths) == N - 1 || throw(DimensionMismatch("need length(ths) == size(n, 2) - 2"))
    cols = active === nothing ? collect(2:N) : collect(Int, active isa Integer ? (active,) : active)
    all(c -> 2 <= c <= N, cols) || throw(ArgumentError("active columns must lie in 2:$N"))

    nc = convert(Matrix{ComplexF64}, n)
    thick = zeros(N)
    thick[2:end] .= ths
    xs = Float64.(x) .- Float64(x_offset)
    col, xloc = assign_layers(xs, thick, cols .- 1, active !== nothing)

    # stack coefficients: W × (N+1), only wanted columns filled
    coef = Matrix{QCoef}(undef, W, N + 1)
    for w in 1:W
        nrow = nc[w, :]
        for c in unique(cols)
            coef[w, c] = qcoef(nrow, thick, c, Float64(wls[w]))
        end
    end

    Q = zeros(W, length(xs))
    fill_col! = i -> begin
        c = col[i]
        c == 0 && return
        xi = xloc[i]
        @inbounds for w in 1:W
            Q[w, i] = qeval(coef[w, c], xi)
        end
    end
    # below ~30k (λ, x) points, spawning threads costs more than the work
    if threaded && W * length(xs) >= 32_768
        Threads.@threads :static for i in eachindex(xs)
            fill_col!(i)
        end
    else
        foreach(fill_col!, eachindex(xs))
    end
    Q
end

stack_active_on_mesh(wl::Real, n::AbstractVector{<:Number}, ths, x; kw...) =
    vec(stack_active_on_mesh([wl], reshape(n, 1, :), ths, x; kw...))
