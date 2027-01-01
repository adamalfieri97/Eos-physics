# Photon-recycling (reabsorption) kernel of an emitting layer, from ray optics.
#
# Julia port of src/Eos/Optics/Recycling.py (same physics, quadrature and output;
# checked against it in test/runtests.jl):
#
#     M[i, j] = probability that a photon emitted in mesh box j of the emitting
#               layer is absorbed again in box i of the same layer
#
# so the extra generation per area in box i is Σ_j M[i, j] R_j H_j, with
# R_j = k2 (n p - ni²) the radiative rate and H the box lengths.
#
# The emitting layer is a slab with absorption α(E) = 4π k / λ and the REAL part
# of its index; emission is isotropic, incoherent and unpolarised. Photons travel
# in straight lines, attenuated by exp(-α s / μ), and are reflected at the two
# faces with the coherent reflectance of everything above / below the layer (the
# scattering-matrix chain of lee.jl), so thin transport layers keep their
# interference and frustrated total internal reflection, and absorption in them
# is lost light. Interference inside the emitting layer itself is ignored.
#
#   - direct path (no reflection): exact, integrated over angle with E3;
#   - light reflected at least once: multiple-reflection series summed in closed
#     form per direction cosine μ and polarization, Gauss-Legendre in μ, split at
#     the critical angles of the other media.

"Exponential integral E3(x), x >= 0."
@inline expint3(x::Float64) = x > 0 ? 0.5 * ((1 - x) * exp(-x) + x * x * expint(x)) : 0.5

"Gauss nodes / weights on μ in (0, 1), split at the critical angles of the other media (nrow[k] < n_a, k != c)."
function recycling_mu_rule(nrow, c::Int, gx, gw)
    n_a = real(nrow[c])
    br = [0.0, 1.0]
    for k in eachindex(nrow)
        m = real(nrow[k])
        k != c && 0 < m < n_a && push!(br, sqrt(1 - (m / n_a)^2))
    end
    br = unique!(sort!(round.(br; digits=14)))
    mu, w = Float64[], Float64[]
    for k in 1:length(br)-1
        h = br[k+1] - br[k]
        h < 1e-9 && continue
        append!(mu, br[k] .+ h .* (gx .+ 1) ./ 2)
        append!(w, h .* gw ./ 2)
    end
    mu, w
end

"""
Reflectance (Rf, Rb) back into the emitting layer at its front / back face, and
power transmitted (Tf, Tb) into the incident medium / substrate, for direction
cosine `mu` in the layer. `nr`: the index row with a real nr[c]; `kz`: work vector.
"""
@inline function recycling_RT!(kz, nr, thick, c::Int, λ::Float64, mu::Float64, TM::Bool)
    C, k0, n_a = length(nr), 2π / λ, real(nr[c])
    kr = k0 * n_a * sqrt(1 - mu^2)
    @inbounds for k in 1:C
        kz[k] = kz_branch((k0 * nr[k])^2 - kr^2)
    end
    up = chain(kz, nr, thick, 1, c, TM)          # rp: reflection seen from the layer
    dn = chain(kz, nr, thick, c, C, TM)          # r:  the same, below
    trans(t, k) = begin
        cos_o = kz[k] / (k0 * nr[k])
        fac = TM ? real(nr[k] * conj(cos_o)) : real(nr[k] * cos_o)
        max(fac * abs2(t) / (n_a * mu), 0.0)
    end
    abs2(up.rp), abs2(dn.r), trans(up.tp, 1), trans(dn.t, C)
end

"""
    recycling_kernel(wls, n, ths, c, edges, weights; n_mu=32, s_min=1e-7)
        -> (M, front, back, reabs, lost)

Reabsorption kernel of layer column `c` of `n` (2 … N, as `eml` in
[`stack_lee`](@ref)) on the boxes between `edges`. Julia port of
`Recycling.recycling_kernel`; see the top of `recycling.jl` for the physics.

- `wls`, `n`, `ths`: as in [`stack_lee`](@ref) (`n` is W × (N+1)).
- `edges`: B+1 increasing box edges [nm] inside the layer, from 0 to its thickness.
- `weights`: emission weight of every wavelength (any scale, normalized here),
  e.g. internal spectrum × energy step.
- `n_mu`: Gauss points per μ segment (32 closes the photon balance to ~1e-4, 8 to ~1e-3).
- `s_min`: wavelengths with a normalized weight up to this are skipped.

Returns `M` (B × B), `M[i, j]` = P(emitted in box j → absorbed in box i), and per
emitting box: `front` / `back` (leaves into the incident medium / substrate),
`reabs` (column sums of M) and `lost` = 1 - reabs - front - back (absorbed in the
other layers, plus the quadrature error).
"""
function recycling_kernel(wls::AbstractVector{<:Real}, n::AbstractMatrix{<:Number},
                          ths::AbstractVector{<:Real}, c::Integer, edges::AbstractVector{<:Real},
                          weights::AbstractVector{<:Real}; n_mu::Integer=32, s_min::Real=1e-7)
    W, C = size(n)
    length(wls) == W || throw(DimensionMismatch("n must have one row per wavelength"))
    length(weights) == W || throw(DimensionMismatch("need one weight per wavelength"))
    length(ths) == C - 2 || throw(DimensionMismatch("need length(ths) == size(n, 2) - 2"))
    2 <= c <= C - 1 || throw(ArgumentError("emitting column c = $c must be a layer column (2:$(C - 1))"))
    n_mu >= 1 || throw(ArgumentError("n_mu must be ≥ 1"))
    all(>=(0), weights) && 0 < sum(weights) < Inf ||
        throw(ArgumentError("weights must be ≥ 0 with a finite sum > 0"))
    d = Float64(ths[c-1])
    e = Float64.(edges)
    (length(e) >= 2 && abs(e[1]) <= 1e-9 && abs(e[end] - d) <= 1e-6 * max(d, 1.0) && all(>(0), diff(e))) ||
        throw(ArgumentError("edges must increase from 0 to the layer thickness"))
    thick = zeros(C)
    thick[2:end-1] .= ths
    B = length(e) - 1
    h = diff(e)
    sw = weights ./ sum(weights)
    gx, gw = gauss_legendre(n_mu)

    # The direct part is linear in E3(α |e_a - e_b|) / α: accumulate it over the wavelengths, on
    # the distinct distances only (graded meshes repeat most of them)
    dist = [round(abs(a - b); digits=9) for a in e, b in e]
    du = sort!(unique(dist))
    pos = [searchsortedfirst(du, x) for x in dist]
    Gs = zeros(length(du))
    s_dir = 0.0                                  # weight of the wavelengths with a direct part

    M = zeros(B, B)
    Pf, Pb = zeros(B), zeros(B)
    nr, kz = Vector{ComplexF64}(undef, C), Vector{ComplexF64}(undef, C)
    # Reflected part, M += L * R': one column per (μ, beam), multiplied once per wavelength
    L, R = zeros(B, 0), zeros(B, 0)
    for w in 1:W
        s = sw[w]
        s > s_min || continue
        λ = Float64(wls[w])
        nr .= @view n[w, :]
        α = 4π * max(imag(nr[c]), 0.0) / λ       # 1/nm
        nr[c] = real(nr[c])
        if α * d > 1e-12
            for k in eachindex(du)
                Gs[k] += s / α * expint3(α * du[k])
            end
            s_dir += s
        else
            α = 0.0
        end

        mu, wmu = recycling_mu_rule(nr, Int(c), gx, gw)
        K = length(mu)
        size(L, 2) < 2K && (L = zeros(B, 2K); R = zeros(B, 2K))
        for m in 1:K
            a = α / mu[m]
            ead = exp(-a * d)
            c1 = c2 = c3 = c4 = f1 = f2 = b1 = b2 = 0.0
            for TM in (true, false)
                Rf, Rb, Tf, Tb = recycling_RT!(kz, nr, thick, Int(c), λ, mu[m], TM)
                den = 1 - Rf * Rb * ead^2
                # den = 0: light trapped for ever in a layer that does not absorb. It is neither
                # reabsorbed nor does it escape, and ends up in `lost`.
                q = den > 0 ? 0.25 / den : 0.0   # 1/4 = 1/2 (polarization) × 1/2 (up / down)
                c1 += Rb * q;            c2 += Rb * q * Rf * ead
                c3 += Rf * q;            c4 += Rf * q * Rb * ead
                f1 += Rb * ead * Tf * q; f2 += Tf * q
                b1 += Tb * q;            b2 += Rf * ead * Tb * q
            end
            wg = s * wmu[m]
            @inbounds for i in 1:B
                aw = a * h[i]
                tI = -expm1(-aw)                          # absorbed crossing the box
                cI = aw > 1e-8 ? tI / aw : 1 - aw / 2
                dn, up = exp(-a * (d - e[i+1])), exp(-a * e[i])
                U, D = dn * cI, up * cI                   # emitted here, reaching the back / front face
                L[i, 2m-1], L[i, 2m] = wg * dn * tI, wg * up * tI    # beam from the back / front face, absorbed here
                R[i, 2m-1], R[i, 2m] = U * c1 + D * c4, U * c2 + D * c3
                Pf[i] += wg * (U * f1 + D * f2)
                Pb[i] += wg * (U * b1 + D * b2)
            end
        end
        α > 0 && mul!(M, view(L, :, 1:2K), transpose(view(R, :, 1:2K)), 1.0, 1.0)
    end

    if s_dir > 0
        @inbounds for j in 1:B, i in 1:B
            M[i, j] += 0.5 / h[j] * (Gs[pos[i+1, j]] - Gs[pos[i+1, j+1]] - Gs[pos[i, j]] + Gs[pos[i, j+1]])
        end
        for i in 1:B
            M[i, i] += s_dir
        end
    end
    reabs = vec(sum(M; dims=1))
    (M=M, front=Pf, back=Pb, reabs=reabs, lost=1 .- reabs .- Pf .- Pb)
end

"""
    recycling_kernel_on_mesh(wls, n, ths, x, c, weights; x_offset=0.0, kw...)
        -> (M, front, back, reabs, lost, nodes, H)

[`recycling_kernel`](@ref) on the nodes of a position mesh `x` [nm] (port of
`Recycling.RecyclingKernelOnMesh`). `x`, `x_offset` and the assignment of nodes to
layers are as in [`stack_active_on_mesh`](@ref). Each node of the emitting layer
(column `c` of `n`) gets the box between the midpoints to its neighbours, clipped
to the layer: the box lengths of the PDD solver.

`M` is length(x) × length(x) and the per-box vectors have length(x) entries, zero
outside the layer; `nodes` are the layer's nodes, `H` the box lengths [nm].
"""
function recycling_kernel_on_mesh(wls::AbstractVector{<:Real}, n::AbstractMatrix{<:Number},
                                  ths::AbstractVector{<:Real}, x::AbstractVector{<:Real}, c::Integer,
                                  weights::AbstractVector{<:Real}; x_offset::Real=0.0, kw...)
    N = size(n, 2) - 1
    length(ths) == N - 1 || throw(DimensionMismatch("need length(ths) == size(n, 2) - 2"))
    2 <= c <= N || throw(ArgumentError("emitting column c = $c must be a layer column (2:$N)"))
    thick = zeros(N)
    thick[2:end] .= ths
    col, z = assign_layers(Float64.(x) .- Float64(x_offset), thick, [Int(c) - 1], true)
    nodes = findall(==(c), col)
    length(nodes) >= 2 || throw(ArgumentError("the emitting layer needs at least two mesh nodes"))
    zl = z[nodes]
    edges = [0.0; (zl[2:end] .+ zl[1:end-1]) ./ 2; thick[c]]
    r = recycling_kernel(wls, n, ths, c, edges, weights; kw...)

    X = length(x)
    M = zeros(X, X)
    M[nodes, nodes] = r.M
    full(v) = (o = zeros(X); o[nodes] = v; o)
    (M=M, front=full(r.front), back=full(r.back), reabs=full(r.reabs), lost=full(r.lost),
     nodes=nodes, H=full(diff(edges)))
end
