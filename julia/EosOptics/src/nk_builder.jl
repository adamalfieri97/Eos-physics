# Parametric optical-constant models (absorption edges, Gaussian oscillators,
# Kramers-Kronig), vectorized over N parameter samples.
#
# Julia port of src/Eos/Optics/nkBuilder.py. Model outputs are N × M matrices
# (sample × photon energy), as in the Python. Where the Python builds
# (N, M, Q) / (N, M, n) broadcast arrays, these are plain loops with the same
# arithmetic, so no batching is needed to bound memory; `batch_call` is kept
# for the API and runs its batches on threads.
#
# Name changes: `_direct` -> `direct_model`, `_direct_disorder` -> `direct_model_disorder`,
# `fit_` -> `fit_nk` (needs LsqFit).

const _ACOSH_SQRT2 = acosh(sqrt(2.0))   # FWHM of sech^2 = 4*sigma*acosh(sqrt2)
const _SLOPE = 1.0 / 58.0               # Soufiani linear Sommerfeld ramp, slope/R*

# =============================================================================
# Helpers
# =============================================================================
"`alpha2k(alpha, E)`: extinction coefficient k = α·λ/(4π), with α in 1/cm and λ = 1.23984e-4/E cm (E in eV)."
alpha2k(alpha, E) = alpha / (4.0 * π) * 1.23984e-4 / E

_evec(E) = E isa Real ? [Float64(E)] : collect(Float64, vec(E))

# number of samples N: the longest parameter (scalars count 1)
_nsamples(ps...) = maximum(p -> p isa Number ? 1 : length(p), ps)

# a parameter as a length-N vector (numpy broadcast_to(v, (N,)))
function _col(p, N::Int)
    p isa Number && return fill(Float64(p), N)
    v = vec(p)
    length(v) == N && return collect(Float64, v)
    length(v) == 1 && return fill(Float64(v[1]), N)
    throw(DimensionMismatch("parameter of length $(length(v)) cannot broadcast to $N samples"))
end

_expit(z) = z >= 0 ? 1.0 / (1.0 + exp(-z)) : (e = exp(z); e / (1.0 + e))

# =============================================================================
# Generic models (scalar; broadcast with `.`)
# =============================================================================
"`tail(E, Eg, gamma, theta) = exp(-|(E - Eg)/gamma|^theta)`."
tail(E, Eg, gamma, theta) = exp(-abs((E - Eg) / gamma)^theta)

"`gaussian(E, E0, A0, C0)`: odd Gaussian oscillator A0 (exp(-((E-E0)/C0)^2) - exp(-((E+E0)/C0)^2))."
gaussian(E, E0, A0, C0) = A0 * (exp(-((E - E0) / C0)^2) - exp(-((E + E0) / C0)^2))

"`pole(E, E0, A) = A / (E0^2 - E^2)`."
pole(E, E0, A) = A / (E0^2 - E^2)

# =============================================================================
# Band edge models
# =============================================================================
"""
    alpha_continuum(E, A, Eg, gamma; theta=2.0, n_quad=201, tol=1e-8) -> N × M

Broadened 3D square-root absorption edge A·∫K(u)√(E - Eg - u) du, with the kernel
K ∝ exp(-|u/γ|^θ) on a trapezoid rule of `n_quad` nodes over the offsets where
K > `tol`. `A, Eg, gamma, theta` are numbers or length-N vectors; `E` has M points.
"""
function alpha_continuum(E, A, Eg, gamma; theta=2.0, n_quad::Integer=201, tol=1e-8)
    E = _evec(E)
    N = _nsamples(A, Eg, gamma, theta)
    A, Eg, g, th = _col(A, N), _col(Eg, N), _col(gamma, N), _col(theta, N)
    x = collect(range(-1.0, 1.0; length=n_quad))
    out = Matrix{Float64}(undef, N, length(E))
    K = Vector{Float64}(undef, n_quad)
    for i in 1:N
        span = (-log(tol))^(1.0 / th[i])
        for q in 1:n_quad
            w = (q == 1 || q == n_quad) ? 0.5 : 1.0                  # trapezoid weights
            K[q] = w * exp(-abs(span * x[q])^th[i])
        end
        K ./= sum(K)                                                 # discrete norm = 1
        gs = g[i] * span
        for (m, Em) in enumerate(E)
            s = 0.0
            for q in 1:n_quad
                s += K[q] * sqrt(max(Em - Eg[i] - gs * x[q], 0.0))
            end
            out[i, m] = A[i] * s
        end
    end
    return out
end

"""
√t for t > 0 convolved with the kernel exp(-|t|)/2: `alpha_continuum` with theta = 1 in closed
form, in units of the Urbach energy; √π/4·exp(t) for t < 0.
"""
function _urbach_edge(t)
    t < 0 && return 0.25 * sqrt(π) * exp(t)
    r = sqrt(t)
    return r + 0.25 * sqrt(π) * erfcx(r) - 0.5 * dawson(r)
end

"""
    alpha_continuum_urbach(E, A, Eg, sc; gap_spread=0) -> N × M

3D square-root absorption edge with an Urbach tail: below the gap exactly exp((E - Eg)/sc).
`gap_spread`: standard deviation [eV] of a Gaussian distribution of local gaps around `Eg`
(alloy or compositional disorder), each with this edge; 0: one gap.
"""
function alpha_continuum_urbach(E, A, Eg, sc; gap_spread=0.0)
    E = _evec(E)
    N = _nsamples(A, Eg, sc, gap_spread)
    A, Eg, sc, sg = (_col(p, N) for p in (A, Eg, sc, gap_spread))
    all(>(0), sc) && all(>=(0), sg) || throw(ArgumentError("sc must be > 0 and gap_spread >= 0"))
    out = Matrix{Float64}(undef, N, length(E))
    for i in 1:N
        us, ws = sg[i] > 0 ? _gap_nodes(sg[i], sc[i], 0.5) : ([0.0], [1.0])
        for (m, Em) in enumerate(E)
            s = 0.0
            for (u, w) in zip(us, ws)
                s += w * _urbach_edge((Em - Eg[i] - u) / sc[i])
            end
            out[i, m] = A[i] * sqrt(sc[i]) * s
        end
    end
    return out
end

"""
    alpha_ebf(E, A1, A2, sigma_d, sigma_c, Eg, Rstar; n_max=50, gap_spread=0) -> N × M

Elliott absorption with Toyozawa-broadened discrete excitons (n = 1..`n_max`,
σₙ = σc - (σc - σd)/n²) plus a Fermi-step + Sommerfeld continuum.
K. Lizarraga et al., J. Phys. D: Appl. Phys. 58 (2025) 065102, Eq. 39-40.
Below the gap this is exponential (Urbach) with the energy σ, not Gaussian.

`gap_spread`: standard deviation [eV] of a Gaussian distribution of local gaps around
`Eg` (inhomogeneous broadening), each with this absorption edge; 0: one gap.
"""
function alpha_ebf(E, A1, A2, sigma_d, sigma_c, Eg, Rstar; n_max::Integer=50, gap_spread=0.0)
    E = _evec(E)
    N = _nsamples(A1, A2, sigma_d, sigma_c, Eg, Rstar, gap_spread)
    A1, A2, sd, sc, Eg, R, sg = (_col(p, N) for p in (A1, A2, sigma_d, sigma_c, Eg, Rstar, gap_spread))
    all(>=(0), sg) || throw(ArgumentError("gap_spread must be >= 0"))
    out = Matrix{Float64}(undef, N, length(E))
    for i in 1:N
        # E*alpha depends on E - Eg only: average it over the gaps Eg + u
        us, ws = sg[i] > 0 ? _gap_nodes(sg[i], min(sd[i], sc[i])) : ([0.0], [1.0])
        for (m, Em) in enumerate(E)
            s = 0.0
            for (u, w) in zip(us, ws)
                s += w * _ebf_edge(Em - Eg[i] - u, A2[i], sd[i], sc[i], R[i], n_max)
            end
            out[i, m] = A1[i] * sqrt(R[i]) / Em * s
        end
    end
    return out
end

"E*alpha/(A1 √R) of the Elliott edge at d = E - Eg."
function _ebf_edge(d, A2, sd, sc, R, n_max)
    # discrete excitons
    disc = 0.0
    for n in 1:n_max
        n2 = Float64(n)^2
        sig_n = sc - (sc - sd) / n2
        x = d + R / n2
        x > 45.0 * sig_n && continue             # < 1e-19 of a line, next to a continuum of ~1
        e = exp(-abs(x) / sig_n)                 # stable e^{-x/s}/(1+e^{-x/s})^2
        disc += e / (1.0 + e)^2 / (Float64(n)^3 * sig_n)
    end
    disc = 2.0 * R * disc
    # continuum: Fermi step + Sommerfeld term (zero below the gap)
    step = _expit(d / sc)
    somm = d > 0 ? 1.0 / expm1(2.0 * π * sqrt(R / d)) : 0.0
    return disc + A2 * (step + somm)
end

"""
Offsets u = Eg' - Eg and weights of the average over a Gaussian distribution of gaps with
standard deviation `sg`. An edge with the tail exp(E/s) weights the low gaps by exp(-u/s), which
moves the integrand by -sg²/s: the range follows it. Trapezoid rule, converged once the step
resolves both the Gaussian and the broadening `s_min`.
"""
function _gap_nodes(sg, s_min, step=0.75)
    h  = step * min(sg, s_min)
    lo = 6.0 * sg + min(sg^2 / s_min, 10.0 * sg)
    u  = h .* (-ceil(lo / h):ceil(6.0 * sg / h))
    w  = @. exp(-0.5 * (u / sg)^2)
    return collect(u), w ./ sum(w)
end

# =============================================================================
# Indirect transition models
# =============================================================================
"""
    indirect(hv, Egid, Aid) -> N × M

Indirect absorption edge α(E) = Aid·(E - Egid)² for E > Egid, else 0.
"""
function indirect(hv, Egid, Aid)
    E = _evec(hv)
    N = _nsamples(Egid, Aid)
    Eg, A = _col(Egid, N), _col(Aid, N)
    return [A[i] * max(E[m] - Eg[i], 0.0)^2 for i in 1:N, m in eachindex(E)]
end

# =============================================================================
# Kramers-Kronig transform utilities
# =============================================================================
"`kk_gauss(E, E0, A0, C0)`: analytic KK partner (ε₁) of [`gaussian`](@ref), via the Dawson function."
kk_gauss(E, E0, A0, C0) = 2.0 * A0 / sqrt(π) * (dawson((E + E0) / C0) - dawson((E - E0) / C0))

"""
`onset(E, Eg, w)`: C²-smooth step, 0 for E ≤ Eg, 1 for E ≥ Eg + w, the quintic
smootherstep 6t⁵ - 15t⁴ + 10t³ (t = (E - Eg)/w) in between.
"""
function onset(E, Eg, w)
    t = clamp((E - Eg) / w, 0.0, 1.0)
    return t^3 * (t * (6.0 * t - 15.0) + 10.0)
end

"""
    KKKernel(hv)

Precomputed operator of [`brute_force_kk`](@ref) for the energy grid `hv`
(ascending, > 0): reuse it when many spectra share a grid, `kk(K, k; n_inf)`.
Holds an M × M matrix.
"""
struct KKKernel
    hv::Vector{Float64}
    D::Matrix{Float64}        # D_ij = dE_j / (E_j^2 - E_i^2), zero diagonal
    Dsum::Vector{Float64}     # row sums of D
    dE::Vector{Float64}       # cell widths
    I::Vector{Float64}        # analytic P ∫_a^b dE'/(E'^2 - E^2)
end

function KKKernel(hv)
    hv = _evec(hv)
    M = length(hv)
    M >= 2 || throw(ArgumentError("KKKernel: need at least 2 energies"))
    # cell edges at midpoints (hv[i] is always strictly inside its own cell)
    edges = Vector{Float64}(undef, M + 1)
    for i in 2:M
        edges[i] = 0.5 * (hv[i] + hv[i-1])
    end
    edges[1] = max(hv[1] - 0.5 * (hv[2] - hv[1]), 0.0)
    edges[M+1] = hv[M] + 0.5 * (hv[M] - hv[M-1])
    a, b = edges[1], edges[M+1]
    dE = diff(edges)
    D = Matrix{Float64}(undef, M, M)
    for j in 1:M, i in 1:M
        D[i, j] = i == j ? 0.0 : dE[j] / (hv[j]^2 - hv[i]^2)
    end
    Dsum = vec(sum(D; dims=2))
    I = map(hv) do E
        v = log(abs((b - E) * (a + E) / ((b + E) * (a - E)))) / (2.0 * E)
        isfinite(v) ? v : 0.0
    end
    return KKKernel(hv, D, Dsum, dE, I)
end

# np.gradient(f, x, axis=0) with edge_order=1, on the columns of f
function _gradient(f::AbstractMatrix, x::Vector{Float64})
    M = length(x)
    g = similar(f, Float64)
    for c in axes(f, 2)
        g[1, c] = (f[2, c] - f[1, c]) / (x[2] - x[1])
        g[M, c] = (f[M, c] - f[M-1, c]) / (x[M] - x[M-1])
        for i in 2:M-1
            h1, h2 = x[i] - x[i-1], x[i+1] - x[i]
            a = -h2 / (h1 * (h1 + h2))
            bb = (h2 - h1) / (h1 * h2)
            cc = h1 / (h2 * (h1 + h2))
            g[i, c] = a * f[i-1, c] + bb * f[i, c] + cc * f[i+1, c]
        end
    end
    return g
end

# KK of the columns of k2 (M × N)
function _kk_cols(K::KKKernel, k2::AbstractMatrix{<:Real}, n_inf)
    hv = K.hv
    size(k2, 1) == length(hv) ||
        throw(DimensionMismatch("k has $(size(k2, 1)) energies, the KK grid $(length(hv))"))
    f = hv .* k2                                          # (M, N)
    sub = K.D * f .- f .* K.Dsum                          # Σ_j D_ij (f_j - f_i)
    fp = _gradient(f, hv)
    sub .+= fp ./ (2.0 .* hv) .* K.dE                     # diagonal cell: f'(E)/(2E) dE_i
    return n_inf .+ (2.0 / π) .* (sub .+ f .* K.I)
end

"""
    brute_force_kk(hv, k; n_inf=1.0, dims=1)
    kk(K::KKKernel, k; n_inf=1.0, dims=1)

Kramers-Kronig transform of the extinction coefficient k(E) into n(E):

    n(E) = n_inf + (2/π) P ∫_a^b E' k(E') / (E'² - E²) dE'

O(M²) singularity-subtraction discretisation (works on non-uniform grids); see
nkBuilder.brute_force_kk. `hv`: M photon energies, ascending, > 0. `k`: a vector
of length M, or a matrix with the energy along `dims`. `n_inf = 1` returns n,
`0` returns n - 1. Output has the shape of `k`.
"""
brute_force_kk(hv, k; n_inf=1.0, dims::Integer=1) = kk(KKKernel(hv), k; n_inf=n_inf, dims=dims)

kk(K::KKKernel, k::AbstractVector{<:Real}; n_inf=1.0, dims::Integer=1) =
    vec(_kk_cols(K, reshape(k, :, 1), n_inf))
function kk(K::KKKernel, k::AbstractMatrix{<:Real}; n_inf=1.0, dims::Integer=1)
    dims == 1 && return _kk_cols(K, k, n_inf)
    dims == 2 && return permutedims(_kk_cols(K, permutedims(k), n_inf))
    throw(ArgumentError("dims must be 1 or 2"))
end

"""
    gauss_onset(hv, Ei, Ai, Ci, Eg, w; kernel=KKKernel(hv)) -> (eps1, eps2), each N × M

Gaussian oscillators (columns of the N × K matrices `Ei, Ai, Ci`) whose ε₂ is
switched on above the gap, ε₂ = S(E)·G(E) with S = [`onset`](@ref)(E, Eg, w).
ε₁ stays KK-consistent: analytic KK of the full Gaussians minus a numerical KK of
the removed piece (1 - S)·G. `Eg, w`: length-N vectors (or numbers).
"""
function gauss_onset(hv, Ei::AbstractMatrix, Ai::AbstractMatrix, Ci::AbstractMatrix, Eg, w;
                     kernel::KKKernel=KKKernel(hv))
    E = _evec(hv)
    N, nK = size(Ei)
    Eg, w = _col(Eg, N), _col(w, N)
    G = zeros(N, length(E))
    KG = zeros(N, length(E))
    for m in eachindex(E), i in 1:N, j in 1:nK
        G[i, m] += gaussian(E[m], Ei[i, j], Ai[i, j], Ci[i, j])
        KG[i, m] += kk_gauss(E[m], Ei[i, j], Ai[i, j], Ci[i, j])
    end
    S = [onset(E[m], Eg[i], w[i]) for i in 1:N, m in eachindex(E)]
    eps1 = KG .- kk(kernel, (1.0 .- S) .* G; n_inf=0.0, dims=2)
    return eps1, S .* G
end

# =============================================================================
# Complete models
# =============================================================================
_pmatrix(p) = p isa AbstractVector ? reshape(collect(Float64, p), 1, :) : Matrix{Float64}(p)

# k (N × M) from alpha [1/cm] with band filling, then n by KK; returns (eps1, eps2)
function _eps_from_alpha(K::KKKernel, alpha, BF)
    E = K.hv
    k = (BF .* 1e4) .* alpha2k.(alpha, E')
    n = kk(K, k; dims=2)
    eps = complex.(n, k) .^ 2
    return real.(eps), imag.(eps)
end

"""
    elliott_gauss(hv, p; BF=1, onset_width=0.1, gap_spread=0) -> N × M complex n + ik

Kramers-Kronig consistent model of a direct-gap semiconductor: Elliott-Sommerfeld
edge ([`alpha_ebf`](@ref)) -> k -> KK n, plus Gaussian oscillators switched on
above Eg ([`gauss_onset`](@ref)), a pole and ε∞.

`p`: N × nP (or one vector), nP = 9 + 3·n_osc, columns
`Eg, Ax, Ac, sx, sc, Ry, Ap, Ep, ef`, then `(Ei, Ai, Ci)` per oscillator.
`BF`: band filling, 1 or an N × M matrix. `onset_width`: number, length-N
vector, or `nothing` for the continuum broadening sc. `gap_spread`: see
[`elliott_gauss_disorder`](@ref).
"""
function elliott_gauss(hv, p; BF=1, onset_width=0.1, gap_spread=0.0)
    E = _evec(hv)
    p = _pmatrix(p)
    N, nP = size(p)
    (nP < 9 || (nP - 9) % 3 != 0) && throw(ArgumentError("p needs 9 + 3*n_osc columns"))
    Eg, Ax, Ac, sx, sc, Ry, Ap, Ep, ef = (p[:, i] for i in 1:9)
    Ei, Ai, Ci = p[:, 10:3:end], p[:, 11:3:end], p[:, 12:3:end]
    K = KKKernel(E)

    # band edge: EBF absorption -> k -> KK n
    alpha = alpha_ebf(E, Ax, Ac, sx, sc, Eg, Ry; n_max=50, gap_spread=gap_spread)
    eps1, eps2 = _eps_from_alpha(K, alpha, BF)

    # Gaussian oscillators
    w = onset_width === nothing ? sc : _col(onset_width, N)
    eps1_g, eps2_g = gauss_onset(E, Ei, Ai, Ci, Eg, w; kernel=K)
    eps1 .+= eps1_g
    eps2 .+= eps2_g

    # pole + eps_inf
    eps1 = eps1 .+ pole.(E', Ep, Ap) .+ ef
    return sqrt.(complex.(eps1, eps2))
end

"""
    elliott_gauss_disorder(hv, p; BF=1, onset_width=0.1) -> N × M complex n + ik

[`elliott_gauss`](@ref) for a film with a Gaussian distribution of band gaps (inhomogeneous
broadening), each gap with its own Urbach tail. The columns of `p` are those of `elliott_gauss`
with `sg` [eV], the standard deviation of the gap, after `ef`:
`Eg, Ax, Ac, sx, sc, Ry, Ap, Ep, ef, sg`, then `(Ei, Ai, Ci)` per oscillator. `Eg` is the mean
gap; `sg = 0` is `elliott_gauss`.
"""
function elliott_gauss_disorder(hv, p; BF=1, onset_width=0.1)
    p = _pmatrix(p)
    nP = size(p, 2)
    (nP < 10 || (nP - 10) % 3 != 0) && throw(ArgumentError("p needs 10 + 3*n_osc columns"))
    return elliott_gauss(hv, p[:, [1:9; 11:nP]]; BF=BF, onset_width=onset_width, gap_spread=p[:, 10])
end

"""
    direct_model(hv, p; BF=1, onset_width=nothing, zb_iiiv=true) -> N × M complex n + ik

Direct-gap semiconductor with broadened square-root continua
([`alpha_continuum`](@ref)), Gaussian oscillators above the gap, a pole and ε∞
(the Python `_direct`). Columns of `p` (N × nP):
- `zb_iiiv=true` (zinc-blende III-V), nP = 12 + 3·n_osc:
  `Eg, AK, sc, Eso, Aso, EL, AL, EX, AX, Ep, Ap, ef` — continua at Eg and at the
  split-off edge Eso, indirect edges at the L and X valleys;
- `zb_iiiv=false`, nP = 6 + 3·n_osc: `Eg, A0, sc, Ep, Ap, ef` — one continuum.
Then `(Ei, Ai, Ci)` per oscillator. `onset_width=nothing` uses sc.

`gap_spread=nothing`: Gaussian broadening exp(-(E/sc)²) of the continua. A number or
N values: sc is their Urbach energy and `gap_spread` the standard deviation of the gap
([`direct_model_disorder`](@ref)).
"""
function direct_model(hv, p; BF=1, onset_width=nothing, zb_iiiv::Bool=true, gap_spread=nothing)
    E = _evec(hv)
    p = _pmatrix(p)
    N, nP = size(p)
    n0 = zb_iiiv ? 12 : 6
    (nP < n0 || (nP - n0) % 3 != 0) && throw(ArgumentError("p needs $n0 + 3*n_osc columns"))
    edge(a...) = gap_spread === nothing ? alpha_continuum(a...) : alpha_continuum_urbach(a...; gap_spread=gap_spread)
    if zb_iiiv
        Eg, AK, sc, Eso, Aso, EL, AL, EX, AX, Ep, Ap, ef = (p[:, i] for i in 1:12)
        alpha = edge(E, AK, Eg, sc) .+ edge(E, Aso, Eso, sc) .+
                indirect(E, EL, AL) .+ indirect(E, EX, AX)
    else
        Eg, A0, sc, Ep, Ap, ef = (p[:, i] for i in 1:6)
        alpha = edge(E, A0, Eg, sc)
    end
    Ei, Ai, Ci = p[:, n0+1:3:end], p[:, n0+2:3:end], p[:, n0+3:3:end]
    K = KKKernel(E)

    eps1, eps2 = _eps_from_alpha(K, alpha, BF)
    eps1 = eps1 .+ ef .+ pole.(E', Ep, Ap)

    w = onset_width !== nothing ? _col(onset_width, N) :          # default: the width of the edge
        gap_spread === nothing ? sc : sqrt.(4 .* sc .^ 2 .+ 2 .* _col(gap_spread, N) .^ 2)
    eps1_g, eps2_g = gauss_onset(E, Ei, Ai, Ci, Eg, w; kernel=K)
    return sqrt.(complex.(eps1 .+ eps1_g, eps2 .+ eps2_g))
end

"""
    direct_model_disorder(hv, p; BF=1, onset_width=nothing, zb_iiiv=true) -> N × M complex n + ik

[`direct_model`](@ref) with an Urbach tail and a Gaussian distribution of band gaps, for tin
halide perovskites and III-V alloys (the Python `_direct_disorder`). `p` has the columns of
`direct_model` with sg after ef, then the oscillators. sc [eV] is the Urbach energy: each gap
absorbs as exp((E - Eg)/sc) below it. sg [eV] is the standard deviation of the gap and Eg its
mean; sg = 0 is one gap. The split-off edge has the same sc and sg; the indirect L and X edges
are not broadened.
"""
function direct_model_disorder(hv, p; BF=1, onset_width=nothing, zb_iiiv::Bool=true)
    p = _pmatrix(p)
    nP = size(p, 2)
    j = zb_iiiv ? 13 : 7                                            # sg
    (nP < j || (nP - j) % 3 != 0) && throw(ArgumentError("p needs $j + 3*n_osc columns"))
    return direct_model(hv, p[:, [1:j-1; j+1:nP]]; BF=BF, onset_width=onset_width, zb_iiiv=zb_iiiv,
                        gap_spread=p[:, j])
end

# =============================================================================
# Batching
# =============================================================================
"""
    batch_call(hv, p, fun; batch=256, bandfilling=1, threaded=true, kw...)

`fun(hv, p[rows, :]; BF, kw...)` on batches of `batch` rows of `p`, stacked back
into one N × M matrix. `bandfilling` is a number or an N × M matrix (sliced per
batch). Batches run on `Threads.nthreads()` threads unless `threaded=false`.
(Unlike the Python, a number `bandfilling` other than 1 is passed on as `BF`.)
"""
function batch_call(hv, p, fun; batch::Integer=256, bandfilling=1, threaded::Bool=true, kw...)
    p = _pmatrix(p)
    N = size(p, 1)
    ranges = [i:min(i + batch - 1, N) for i in 1:batch:N]
    parts = Vector{Any}(undef, length(ranges))
    call(r) = fun(hv, p[r, :]; BF=(bandfilling isa Number ? bandfilling : bandfilling[r, :]), kw...)
    if threaded
        Threads.@threads for b in eachindex(ranges)
            parts[b] = call(ranges[b])
        end
    else
        for b in eachindex(ranges)
            parts[b] = call(ranges[b])
        end
    end
    return reduce(vcat, parts)
end

# =============================================================================
# Synthetic data creation
# =============================================================================
# np.savetxt formatting: real rows with `fmt`, complex entries as ' (re+imj)'
function _savetxt(path, X::AbstractVecOrMat, fmt::String)
    f = Printf.Format(fmt)
    fc = Printf.Format(" (" * fmt * "+" * fmt * "j)")
    open(path, "w") do io
        for r in eachrow(X isa AbstractVector ? reshape(X, :, 1) : X)
            s = join((v isa Complex ? Printf.format(fc, real(v), imag(v)) : Printf.format(f, v) for v in r), ' ')
            println(io, replace(s, "+-" => "-"))
        end
    end
end

"""
    generate_random_EG(fun, hv, N, p0, sigma, bounds; savepath="", rng=Random.default_rng(), kw...)

Draws N parameter rows, column i ~ Normal(p0[i], sigma[i]) clipped to
`bounds[i, :]` (lo, hi), evaluates `batch_call(hv, p, fun; kw...)`, and drops
rows with NaN or negative k. Returns the n + ik matrix. With `savepath`, writes
`savepath * "_params.txt"`, `"_nk.txt"`, `"_hv.txt"` in the format np.savetxt
writes them. (Random numbers come from `rng`, so draws differ from numpy's.)
"""
function generate_random_EG(fun, hv, N::Integer, p0, sigma, bounds;
                            savepath::AbstractString="", rng::AbstractRNG=Random.default_rng(), kw...)
    nP = length(p0)
    p = Matrix{Float64}(undef, N, nP)
    for i in 1:nP
        p[:, i] = clamp.(p0[i] .+ sigma[i] .* randn(rng, N), bounds[i, 1], bounds[i, 2])
    end
    nk = batch_call(hv, p, fun; kw...)

    keep = [!any(isnan, r) for r in eachrow(nk)]
    nk, p = nk[keep, :], p[keep, :]
    keep = vec(minimum(imag.(nk); dims=2, init=Inf)) .>= 0
    nk, p = nk[keep, :], p[keep, :]

    if savepath != ""
        _savetxt(savepath * "_params.txt", p, "%.5e")
        _savetxt(savepath * "_nk.txt", nk, "%.5e")
        _savetxt(savepath * "_hv.txt", collect(Float64, hv), "%.3f")
    end
    return nk
end

# =============================================================================
# Fitting a model to measured nk
# =============================================================================
"""
    fit_nk(hv, nk_x, model, p0, bounds) -> best-fit parameter vector

Fits `model(hv, p)` (e.g. [`elliott_gauss`](@ref)) to measured n + ik `nk_x` by
bounded least squares on |Δn| + |Δk| (the Python `fit_`, which uses
scipy.optimize.least_squares). `bounds = (lower, upper)`. Needs the LsqFit
package: run `using LsqFit` first (a package extension of EosOptics).
"""
function fit_nk end
