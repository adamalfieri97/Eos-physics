# Light-extraction efficiency by reciprocity: emission of a dipole in the stack
# into a collection cone of the front medium, from the field that plane waves
# coming from inside that cone produce at the dipole.
#
# Lorentz reciprocity relates the far field of a dipole p at z in direction Ω to
# the field T(z) that a unit plane wave incident from Ω produces at z. Averaged
# over dipole orientation, and normalized by the power of the same dipole in a
# homogeneous medium of index n_em (Re part for an absorbing emitter):
#
#     dη/dΩ (z) = (n0 / n_em) / (8π) · Σ_{TE,TM} |T_pol(z, θ)|²
#     η(z)      = (n0 / 4 n_em) ∫_{cos θmax}^{1} Σ_pol |T_pol(z, θ)|² d(cos θ)
#
# n0 = index of the front (incident) medium, θ = angle in it, and
# sin θmax = NA / n0 (the in-plane wavevector of the lens cone, NA·k0, is the
# same in every layer). Check: no interfaces (n_em = n0, |T|² = 1) gives
# η = 1/2 for the whole front hemisphere.
#
# Compared with `stack_lee` (the k-integral):
# - only real, propagating directions inside the cone are integrated: no
#   guided-mode poles, no evanescent tail, no near-field window. The integrand
#   is a smooth Fabry-Pérot curve in cos θ and a Gauss rule with ~8-16 points
#   converges to machine precision for ordinary film thicknesses;
# - the normalization is the bulk dipole power, not the local radiative power
#   S(z) of the dipole in the stack (`stack_lee` divides by S(z)). The two
#   differ by the Purcell factor (the local density of states), which matters
#   within ~λ/2n of a strongly reflecting interface and is ~1 in thick films.
#   With k2 a bulk rate this keeps total recombination fixed and lets the
#   environment change only the emission that reaches the detector.

"Gauss-Legendre nodes and weights on [-1, 1] (Golub-Welsch)."
function gauss_legendre(m::Integer)
    m >= 1 || throw(ArgumentError("need at least one node"))
    β = [k / sqrt(4k^2 - 1) for k in 1:m-1]
    F = eigen(SymTridiagonal(zeros(m), β))
    F.values, 2 .* abs2.(F.vectors[1, :])
end

# Interface transfer matrix (1/t)[1 r; r 1] for the amplitude of E_y (TE) or H_y
# (TM) between media j -> k; q = kz/k0, so that both cases share the matrix form.
@inline function obl_interface(qj, qk, nj, nk, TM::Bool)
    if TM
        a = nk^2 * qj; b = nj^2 * qk
        s = a + b
        r = (a - b) / s; t = 2a / s
    else
        s = qj + qk
        r = (qj - qk) / s; t = 2qj / s
    end
    M2(1 / t, r / t, r / t, 1 / t)
end

"Field coefficients in one layer for one (λ, θ, polarization): a(z) = tp e^{iξz}, b(z) = tp r2 e^{iξ(2d-z)}."
struct FieldCoef
    tp::ComplexF64     # forward amplitude at the top of the layer
    r2::ComplexF64     # reflection of everything below, seen from the layer
    ξ::ComplexF64      # kz in the layer [1/nm]
    q::ComplexF64      # kz / k0 in the layer
    d::Float64
end

"Field coefficients of layer column `jc` for a plane wave from column 1 with in-plane index s = n0 sin θ."
function field_coef(nrow::AbstractVector{ComplexF64}, q::AbstractVector{ComplexF64},
                    thick::Vector{Float64}, jc::Int, λ::Float64, TM::Bool)
    m = length(nrow) - 1
    prop(c) = tmm_propagation(2π * q[c] * thick[c] / λ)
    iface(c) = obl_interface(q[c], q[c+1], nrow[c], nrow[c+1], TM)
    S1 = iface(1)
    for c in 2:jc-1
        S1 = S1 * prop(c) * iface(c)
    end
    S2 = iface(jc)
    for c in jc+1:m
        S2 = S2 * prop(c) * iface(c)
    end
    r1_ = -S1.a12 / S1.a11
    r2 = S2.a21 / S2.a11
    t1 = 1 / S1.a11
    d = thick[jc]
    ξ = 2π * q[jc] / λ
    FieldCoef(t1 / (1 - r1_ * r2 * cis(2ξ * d)), r2, ξ, q[jc], d)
end

"""
Quadrature nodes (u = cos θ, weight) for ∫ f du over the cone u ∈ [cos θmax, 1].

Where a layer is less dense than the front medium (s = n0 sin θ crosses Re n_c), kz in
that layer goes through zero and f has a square-root kink (total internal reflection).
The interval is split at every such critical angle, and each piece is mapped by
u = a + (b - a)(1 - cos πv)/2, which turns a √ end-point behaviour into a smooth one, so
the Gauss rule in v keeps its fast convergence.
"""
function cone_rule(nrow, n0, smax, gx, gw)
    umin = sqrt(max(1 - (smax / n0)^2, 0.0))
    crit = Float64[]
    for c in 2:length(nrow)
        sc = real(nrow[c])
        0 < sc < smax && push!(crit, sqrt(1 - (sc / n0)^2))
    end
    br = sort!(unique!(vcat(umin, crit, 1.0)))
    rule = Tuple{Float64,Float64}[]
    for k in 1:length(br)-1
        a, b = br[k], br[k+1]
        b - a < 1e-12 && continue
        kinked = (a in crit) || (b in crit)
        for (xg, wg) in zip(gx, gw)
            v = (xg + 1) / 2
            if kinked
                push!(rule, (a + (b - a) * (1 - cospi(v)) / 2, wg / 2 * (b - a) * π / 2 * sinpi(v)))
            else
                push!(rule, (a + (b - a) * v, wg / 2 * (b - a)))
            end
        end
    end
    rule
end

"""
    stack_lee_reciprocity(wls, n, ths, x; active=nothing, x_offset=0.0,
                          NA=nothing, n_theta=16) -> Matrix{Float64}  (W × length(x))

Fraction of the (bulk) emission of isotropic dipoles on the mesh `x` that leaves
the stack through the front medium (column 1 of `n`) inside the cone of a lens
with numerical aperture `NA`, computed by reciprocity (see the top of
`reciprocity.jl`).

- `wls`, `n`, `ths`, `x`, `active`, `x_offset`: as in [`stack_active_on_mesh`](@ref)
  and [`stack_lee_on_mesh`](@ref). Nodes outside the wanted layers get 0.
- `NA`: `nothing` (or anything ≥ n0): the whole front hemisphere. Otherwise the
  in-plane wavevector cut NA·k0, i.e. sin θ ≤ NA / n0 in the front medium.
  The front medium is semi-infinite: the exit surface of a thick superstrate
  (e.g. glass/air) is not included.
- `pols`: polarizations to include, `false` = TE, `true` = TM (default both; one alone is
  for checks against the dipole channels of `stack_lee`).
- `n_theta`: Gauss-Legendre points in cos θ (per polarization, and per piece of the
  cone between critical angles, see `cone_rule`).

The front medium must be transparent (its real part is used).
"""
function stack_lee_reciprocity(wls::AbstractVector{<:Real}, n::AbstractMatrix{<:Number},
                               ths::AbstractVector{<:Real}, x::AbstractVector{<:Real};
                               active=nothing, x_offset::Real=0.0, NA=nothing,
                               n_theta::Integer=16, pols=(false, true))
    W = length(wls)
    size(n, 1) == W || throw(DimensionMismatch("n must have one row per wavelength"))
    N = size(n, 2) - 1
    length(ths) == N - 1 || throw(DimensionMismatch("need length(ths) == size(n, 2) - 2"))
    cols = active === nothing ? collect(2:N) : collect(Int, active isa Integer ? (active,) : active)
    all(c -> 2 <= c <= N, cols) || throw(ArgumentError("active columns must lie in 2:$N"))
    n_theta >= 1 || throw(ArgumentError("n_theta must be ≥ 1"))
    NA === nothing || NA > 0 || throw(ArgumentError("NA must be positive"))

    nc = convert(Matrix{ComplexF64}, n)
    thick = zeros(N)
    thick[2:end] .= ths
    xs = Float64.(x) .- Float64(x_offset)
    col, xloc = assign_layers(xs, thick, cols .- 1, active !== nothing)
    ucols = unique(cols)
    gx, gw = gauss_legendre(n_theta)

    η = zeros(W, length(xs))
    q = Vector{ComplexF64}(undef, N + 1)
    for w in 1:W
        λ = Float64(wls[w])
        nrow = @view nc[w, :]
        n0 = real(nrow[1])
        smax = NA === nothing ? n0 : min(Float64(NA), n0)
        for (u, wu) in cone_rule(nrow, n0, smax, gx, gw)
            s = n0 * sqrt(max(1 - u^2, 0.0))                 # n0 sin θ
            for c in 1:N+1
                q[c] = kz_branch(nrow[c]^2 - s^2)
            end
            q[1] = n0 * u
            for c in ucols, TM in pols
                f = field_coef(nrow, q, thick, c, λ, TM)
                nm = nrow[c]
                pref = wu * n0 / (4 * real(nm))
                tmfac = TM ? n0^2 / abs2(nm^2) : 1.0
                @inbounds for i in eachindex(xs)
                    col[i] == c || continue
                    z = xloc[i]
                    a = f.tp * cis(f.ξ * z)
                    b = f.tp * f.r2 * cis(f.ξ * (2f.d - z))
                    T2 = TM ? tmfac * (abs2(f.q) * abs2(a - b) + s^2 * abs2(a + b)) : abs2(a + b)
                    η[w, i] += pref * T2
                end
            end
        end
    end
    η
end
