# Light-extraction efficiency (LEE) of a dipole emitter distributed through
# one layer of a planar multilayer.
#
# Julia port of `StackLEE_xp` in src/Eos/Optics/LEE.py: same physics,
# conventions and outputs (validated against it in test/runtests.jl).
#
# What differs is the loop structure. The torch version materialises
# (kr, wl, zm) tensors and launches one kernel per arithmetic operation. Here,
# for each wavelength:
#
#   1. every in-plane wavevector kr gets a small record (`KPoint`) holding the
#      zm-independent part of the problem: the scattering coefficients of the
#      stacks above/below the emitter, the source jumps, and the integration
#      weight (see `kr_grid`) already folded into the power prefactors;
#   2. for each dipole position zm, one loop over those records evaluates the
#      phases, solves the source problem for the three dipole channels and
#      accumulates all twelve kr-integrals in registers.
#
# Nothing of size (kr, wl, zm) is ever stored, and step 2 is independent per
# (wavelength, zm), so it maps one-to-one onto a GPU thread if needed later.

const A_H = sqrt(3 / 16 / π)   # horizontal dipole source amplitude
const A_V = sqrt(3 / 8 / π)    # vertical dipole source amplitude

# ----------------------------- scattering matrices ---------------------------

"2x2 scattering matrix stored as (r, t', t, r'), as in LEE.py."
struct SMat
    r::ComplexF64
    tp::ComplexF64
    t::ComplexF64
    rp::ComplexF64
end

# 1/z without the overflow guards of Base's inv(::Complex); the denominators
# here are O(1) except near guided-mode poles, far from the float range limits.
@inline fastinv(z::ComplexF64) = conj(z) / abs2(z)

"Redheffer star product L ⋆ R."
@inline function star(L::SMat, R::SMat)
    g = fastinv(1 - L.rp * R.r)
    SMat(L.r + L.tp * R.r * L.t * g,
         L.tp * R.tp * g,
         R.t * L.t * g,
         R.rp + R.t * L.rp * R.tp * g)
end

"Closed form of (propagation through phase factor e) ⋆ I."
@inline propagate(e::ComplexF64, I::SMat) = SMat(e * e * I.r, e * I.tp, I.t * e, I.rp)

@inline function interface_TE(kzj, kz1)
    g = fastinv(kzj + kz1)
    r = (kzj - kz1) * g
    SMat(r, 2 * kz1 * g, 2 * kzj * g, -r)
end

@inline function interface_TM(kzj, kz1, nj, nj1)
    a = nj1^2 * kzj
    b = nj^2 * kz1
    g = fastinv(a + b)
    r = (a - b) * g
    nn = 2 * nj * nj1
    SMat(r, nn * kz1 * g, nn * kzj * g, -r)
end

@inline interface(kz, n, c, TM::Bool) =
    TM ? interface_TM(kz[c], kz[c+1], n[c], n[c+1]) : interface_TE(kz[c], kz[c+1])

"""
Star product of interfaces `lo, …, hi-1` with the layer propagations between
them: I_lo ⋆ (L_{lo+1} I_{lo+1}) ⋆ … ⋆ (L_{hi-1} I_{hi-1}).
Interface `c` joins columns `c` and `c+1` of `n`.
"""
@inline function chain(kz, n, thick, lo, hi, TM::Bool)
    S = interface(kz, n, lo, TM)
    for c in lo+1:hi-1
        S = star(S, propagate(cis(kz[c] * thick[c]), interface(kz, n, c, TM)))
    end
    S
end

# Branch of kz with Im(kz) >= 0 (decaying / outgoing), as in LEE.py.
@inline function kz_branch(q2::ComplexF64)
    q = sqrt(q2)
    imag(q) < 0 ? -q : q
end

# ------------------------------- per-kr record -------------------------------

"zm-independent data for one (wavelength, kr) point."
struct KPoint
    kz_m::ComplexF64     # kz in the emitting layer
    kz_t::ComplexF64     # kz in the non-absorbing window (== kz_m if unused)
    rpA_TM::ComplexF64   # stack above emitter: rho_L = rpA * eA^2, tau_L = tpA * eA
    tpA_TM::ComplexF64
    rB_TM::ComplexF64    # stack below emitter: rho_R = rB * eB^2,  tau_R = tB * eB
    tB_TM::ComplexF64
    rpA_TE::ComplexF64
    tpA_TE::ComplexF64
    rB_TE::ComplexF64
    tB_TE::ComplexF64
    # TM amplitudes follow the Born-Wolf p-wave convention of interface_TM, in which
    # the tangential field of the downward wave enters with the opposite sign:
    # a horizontal dipole (E_x even about the source) has A+ = A-, a vertical one
    # (E_x odd) A+ = -A-. Check: a horizontal dipole on a mirror does not radiate,
    # and the result equals stack_lee_reciprocity channel by channel.
    src_v::ComplexF64    # vertical dipole: A+ = -src_v, A- = +src_v
    src_hTM::ComplexF64  # horizontal TM:   A+ = A- = src_hTM
    src_hTE::ComplexF64  # horizontal TE:   A+ = -src_hTE, A- = +src_hTE
    # pref * c * kr * (integration weight); s = Ps/Psp weights (radiative cut)
    w0_TM::Float64
    wN_TM::Float64
    ws_TM::Float64
    w0_TE::Float64
    wN_TE::Float64
    ws_TE::Float64
end

"""
    kr_grid(n_kr_rad, n_kr_evan, kr_max_factor, exclude_near_field) -> (ratio, w_full, w_s)

In-plane wavevector grid as ratio = kr / Re(k_emitter), with per-point
integration weights (in ratio units) for the full integral (`w_full`) and for
the source-power integral (`w_s`: radiative part only with
`exclude_near_field`). Port of `LEE._kr_grid`.

Radiative part (ratio < 1): midpoint rule uniform in the emission angle,
ratio = sin(θ), weight = dθ cos(θ). The integrands behave as 1/cos(θ) at
grazing emission (Weyl factor 1/kz of the dipole field), which this rule
integrates without evaluating the endpoint.
Evanescent part (ratio > 1): trapezoid rule on a uniform grid.
"""
function kr_grid(n_kr_rad::Int, n_kr_evan::Int, kr_max_factor::Float64, exclude_near_field::Bool)
    dth = 0.5 * π / n_kr_rad
    th = [(k - 0.5) * dth for k in 1:n_kr_rad]
    r_rad, w_rad = sin.(th), dth .* cos.(th)
    if n_kr_evan > 0
        r_ev = np_linspace(1 + 1e-7, kr_max_factor, n_kr_evan)
        w_ev = zeros(n_kr_evan)
        for k in 2:n_kr_evan
            h = 0.5 * (r_ev[k] - r_ev[k-1])
            w_ev[k-1] += h
            w_ev[k] += h
        end
    else
        r_ev, w_ev = Float64[], Float64[]
    end
    ratio = vcat(r_rad, r_ev)
    w_full = vcat(w_rad, w_ev)
    w_s = vcat(w_rad, exclude_near_field ? zeros(length(w_ev)) : w_ev)
    ratio, w_full, w_s
end

"numpy.linspace(a, b, num) reproduced exactly (start + i*step, last = b)."
function np_linspace(a::Float64, b::Float64, num::Int)
    num == 1 && return [a]
    step = (b - a) / (num - 1)
    x = [a + (i - 1) * step for i in 1:num]
    x[end] = b
    x
end

# ---------------------------------- kernel -----------------------------------

# Source problem for one channel (see LEE.solve_source); returns the four
# kr-integrands before the prefactors: -|E0-|^2, |EN+|^2, Ps, Psp.
@inline function channel(rL, tL, rR, tR, g, Ap, Am)
    Es_m = (rR * Ap - Am) * g
    Es_p = rL * Es_m
    Eps_p = Es_p + Ap
    Eps_m = Es_m + Am
    E0_m = tL * Es_m
    EN_p = tR * Eps_p
    (-abs2(E0_m),
     abs2(EN_p),
     real(conj(Es_p + Es_m) * (Es_p - Es_m)),
     real(conj(Eps_p + Eps_m) * (Eps_p - Eps_m)))
end

function build_kpoints!(pts::Vector{KPoint}, kz::Vector{ComplexF64},
                        nrow::Vector{ComplexF64}, λ::Float64, thick, j::Int,
                        ratio, wr_full, wr_s, nonabs::Bool)
    empty!(pts)
    Nc = length(nrow)
    nlam = @. 2π * nrow / λ
    ks = real(nlam[j])
    n0, nN, nj = nrow[1], nrow[Nc], nrow[j]
    if nonabs
        nr = real(nj)
        nlam_t = 2π * nr / λ
        nm = complex(nr)
        pref = 2π / (nr * nlam_t^2)
    else
        nlam_t = 0.0
        nm = nj
        pref = real(2π / (nj * nlam[j]^2))
    end

    for k in eachindex(ratio)
        kr = ratio[k] * ks
        @inbounds for c in 1:Nc
            kz[c] = kz_branch(nlam[c]^2 - kr^2)
        end
        kz_m = kz[j]
        if nonabs
            kz_t = kz_branch(complex(nlam_t^2 - kr^2))
            cm = kz_t / nlam_t
        else
            kz_t = kz_m
            cm = kz_m / nlam[j]
        end
        cphi0 = kz[1] / nlam[1]
        cphiN = kz[Nc] / nlam[Nc]

        wf = pref * kr * ks * wr_full[k]
        ws = pref * kr * ks * wr_s[k]
        cj = kz_m / nlam[j]          # cosine in the emitting medium itself
        if nonabs
            # The fields carry the Weyl factor of the absorbing medium; the
            # source power is counted in the lossless window, where the
            # emission is isotropic: rescale it by |cos_medium|^2/|cos_window|^2.
            # Light emitted at grazing angles then counts as emitted and is
            # absorbed before reaching an interface, as in ray optics.
            ct2 = abs2(cm)
            ct2 > 0 && (ws *= abs2(cj) / ct2)
        end
        w0_TM = real(n0 * conj(cphi0)) * wf
        wN_TM = real(nN * conj(cphiN)) * wf
        ws_TM = real(nm * conj(cm)) * ws
        w0_TE = real(n0 * cphi0) * wf
        wN_TE = real(nN * cphiN) * wf
        ws_TE = real(nm * cm) * ws
        # Exactly zero weight: e.g. evanescent kr with lossless outer media and
        # the near field excluded. Skipping it changes no result.
        (w0_TM == 0 && wN_TM == 0 && ws_TM == 0 &&
         w0_TE == 0 && wN_TE == 0 && ws_TE == 0) && continue

        aTM = chain(kz, nrow, thick, 1, j, true)
        bTM = chain(kz, nrow, thick, j, Nc, true)
        aTE = chain(kz, nrow, thick, 1, j, false)
        bTE = chain(kz, nrow, thick, j, Nc, false)

        # Weyl factor 1/kz of the dipole field, with the cosine in the emitting
        # medium itself (complex for an absorbing emitter, so it stays finite
        # at grazing emission inside the window)
        ic = 1 / cj
        push!(pts, KPoint(kz_m, kz_t,
                          aTM.rp, aTM.tp, bTM.r, bTM.t,
                          aTE.rp, aTE.tp, bTE.r, bTE.t,
                          A_V * sin(acos(cm)) * ic, A_H * cm * ic, A_H * ic,
                          w0_TM, wN_TM, ws_TM, w0_TE, wN_TE, ws_TE))
    end
    pts
end

# Accumulate the 12 kr-integrals for one (wavelength, zm) point.
@inline function integrate_z(pts::Vector{KPoint}, zz, zl, zh, d)
    P0v = P0e = P0h = PNv = PNe = PNh = 0.0
    Psv = Pse = Psh = Pspv = Pspe = Psph = 0.0
    @inbounds for p in pts
        eA = cis(p.kz_m * zl + p.kz_t * (zz - zl))
        eB = cis(p.kz_t * (zh - zz) + p.kz_m * (d - zh))
        eA2 = eA * eA
        eB2 = eB * eB

        # TM stacks (vertical and horizontal-TM channels share them)
        rL = p.rpA_TM * eA2; tL = p.tpA_TM * eA
        rR = p.rB_TM * eB2;  tR = p.tB_TM * eB
        g = fastinv(1 - rL * rR)
        a, b, c, e = channel(rL, tL, rR, tR, g, -p.src_v, p.src_v)
        P0v += p.w0_TM * a; PNv += p.wN_TM * b; Psv += p.ws_TM * c; Pspv += p.ws_TM * e
        a, b, c, e = channel(rL, tL, rR, tR, g, p.src_hTM, p.src_hTM)
        P0h += p.w0_TM * a; PNh += p.wN_TM * b; Psh += p.ws_TM * c; Psph += p.ws_TM * e

        # TE stacks (horizontal-TE channel)
        rL = p.rpA_TE * eA2; tL = p.tpA_TE * eA
        rR = p.rB_TE * eB2;  tR = p.tB_TE * eB
        g = fastinv(1 - rL * rR)
        a, b, c, e = channel(rL, tL, rR, tR, g, -p.src_hTE, p.src_hTE)
        P0e += p.w0_TE * a; PNe += p.wN_TE * b; Pse += p.ws_TE * c; Pspe += p.ws_TE * e
    end
    # channel order as in LEE.py: 1 vertical, 2 horizontal TE, 3 horizontal TM
    (P0v, P0e, P0h), (PNv, PNe, PNh), (Psv, Pse, Psh), (Pspv, Pspe, Psph)
end

function lee_wavelength!(P0, PN, Ps, Psp, w, wls, n, thick, j, d,
                         zm, zlo, zhi, ratio, wr_full, wr_s, nonabs)
    Nc = size(n, 2)
    nrow = ComplexF64[n[w, c] for c in 1:Nc]
    kz = Vector{ComplexF64}(undef, Nc)
    pts = sizehint!(KPoint[], length(ratio))
    build_kpoints!(pts, kz, nrow, Float64(wls[w]), thick, j, ratio, wr_full, wr_s, nonabs)
    @inbounds for z in eachindex(zm)
        p0, pn, ps, psp = integrate_z(pts, zm[z], zlo[z], zhi[z], d)
        for ch in 1:3
            P0[w, z, ch] = p0[ch]
            PN[w, z, ch] = pn[ch]
            Ps[w, z, ch] = ps[ch]
            Psp[w, z, ch] = psp[ch]
        end
    end
    nothing
end

# --------------------------------- public API --------------------------------

"""
Output of [`stack_lee`](@ref) for one emitting layer. Field ↔ key of the dict
returned by `LEE.StackLEE_xp`:

| field       | key                    | size        |
|-------------|------------------------|-------------|
| `LEE`       | `'LEE(wl)'`            | (W,)        |
| `P0`        | `'P0'`                 | (W, Z, 3)   |
| `PN`        | `'PN'`                 | (W, Z, 3)   |
| `zm`        | `'zm'`                 | (Z,)        |
| `LEE_front` | `'LEE(wl, zm) front'`  | (W, Z)      |
| `LEE_back`  | `'LEE(wl, zm) back'`   | (W, Z)      |
| `LEE_wl_zm` | `'LEE(wl, zm)'`        | (W, Z)      |
| `emitted`   | `'Absolute Emitted'`   | (W,)        |
| `extracted` | `'Absolute Extracted'` | (W,)        |
| `emitted_wl_zm`   | `'Emitted(wl, zm)'`   | (W, Z) |
| `extracted_wl_zm` | `'Extracted(wl, zm)'` | (W, Z) |

The third axis of `P0`/`PN` is the dipole channel: 1 vertical, 2 horizontal TE,
3 horizontal TM. "Front" is the incident medium (column 1 of `n`), "back" the
substrate (last column).
"""
struct LEEResult
    LEE::Vector{Float64}
    P0::Array{Float64,3}
    PN::Array{Float64,3}
    zm::Vector{Float64}
    LEE_front::Matrix{Float64}
    LEE_back::Matrix{Float64}
    LEE_wl_zm::Matrix{Float64}
    emitted::Vector{Float64}
    extracted::Vector{Float64}
    emitted_wl_zm::Matrix{Float64}      # per dipole, orientation averaged, times internal_spectrum
    extracted_wl_zm::Matrix{Float64}
end

"""
    stack_lee(wls, n, ths, eml; dm=1.0, pump_wl=532.0, kr_max_factor=50.0,
              n_kr_rad=200, n_kr_evan=300, internal_spectrum=nothing,
              nonabsorbing_window=true, exclude_near_field=true,
              threaded=true) -> LEEResult

Light-extraction efficiency of dipoles spread through layer `eml` of a planar
stack (Julia port of `LEE.StackLEE_xp`; same physics and keywords).

- `wls`: wavelengths in nm, length W; all must be above `pump_wl`.
- `n`: W × (N+1) complex refractive indices, columns = incident medium,
  layers…, substrate (the layout of `nkLoader.construct_n`; see
  [`assemble_n`](@ref)).
- `ths`: the N-1 layer thicknesses in nm (columns 2 … N of `n`).
- `eml`: **1-based column of `n`** of the emitting layer, so `2 ≤ eml ≤ N`.
  This is the Python `eml` plus one.
- `dm`: spacing of the dipole positions zm in nm (and, with
  `nonabsorbing_window`, the width of the window around each dipole).
- `zm`: `nothing` (uniform grid with spacing `dm`) or the dipole positions in nm
  measured from the top of layer `eml` (Python `zm`).
- `threaded`: spread wavelengths over `Threads.nthreads()` threads. Set it to
  `false` when you parallelise over samples yourself instead.

Pass a vector of layers as `eml` to get a `Dict(eml => LEEResult)`.
"""
function stack_lee(wls::AbstractVector{<:Real}, n::AbstractMatrix{<:Number},
                   ths::AbstractVector{<:Real}, eml::Integer;
                   dm::Real=1.0, pump_wl::Real=532.0, kr_max_factor::Real=50.0,
                   n_kr_rad::Integer=200, n_kr_evan::Integer=300,
                   internal_spectrum=nothing, nonabsorbing_window::Bool=true,
                   exclude_near_field::Bool=true, threaded::Bool=true, zm=nothing)
    W = length(wls)
    minimum(wls) <= pump_wl && throw(ArgumentError(
        "Input wavelength range cannot include pump laser due to boundary conditions used."))
    size(n, 1) == W || throw(DimensionMismatch("n must have one row per wavelength"))
    N = size(n, 2) - 1
    length(ths) == N - 1 || throw(DimensionMismatch("need length(ths) == size(n, 2) - 2"))
    2 <= eml <= N || throw(ArgumentError("eml must be a layer column, 2 ≤ eml ≤ $N"))

    nc = convert(Matrix{ComplexF64}, n)
    thick = zeros(N)
    thick[2:end] .= ths
    j = Int(eml)
    d = thick[j]
    dm = Float64(dm)
    if zm === nothing                     # uniform grid, spacing dm
        Z = floor(Int, d / dm) + 1
        zm = np_linspace(0.0, d, Z)
    else                                  # given positions (e.g. mesh nodes), as LEE._dipole_positions
        zm = Float64.(collect(zm))
        Z = length(zm)
        all(z -> 0.0 <= z <= d, zm) ||
            throw(ArgumentError("dipole positions must lie in [0, $d] nm for layer column $j"))
    end
    if nonabsorbing_window
        zlo = clamp.(zm .- dm / 2, 0.0, d)
        zhi = clamp.(zm .+ dm / 2, 0.0, d)
    else
        zlo = copy(zm)   # makes both phase formulas reduce to kz_m*zm, kz_m*(d-zm)
        zhi = copy(zm)
    end

    ratio, wr_full, wr_s = kr_grid(Int(n_kr_rad), Int(n_kr_evan), Float64(kr_max_factor),
                                   exclude_near_field)

    P0 = zeros(W, Z, 3); PN = zeros(W, Z, 3)
    Ps = zeros(W, Z, 3); Psp = zeros(W, Z, 3)
    args = (wls, nc, thick, j, d, zm, zlo, zhi, ratio, wr_full, wr_s, nonabsorbing_window)
    if threaded
        Threads.@threads :dynamic for w in 1:W
            lee_wavelength!(P0, PN, Ps, Psp, w, args...)
        end
    else
        for w in 1:W
            lee_wavelength!(P0, PN, Ps, Psp, w, args...)
        end
    end

    # ---- weighting C(lambda, m, o) and LEE(lambda), as in LEE.StackLEE ----
    c1 = internal_spectrum === nothing ? ones(W) : Float64.(collect(internal_spectrum))
    length(c1) == W || throw(DimensionMismatch("internal_spectrum must have length W"))
    wv = c1 ./ Z ./ 3
    wh = c1 ./ Z .* 2 ./ 3

    v(A, ch) = view(A, :, :, ch)
    num = @. wv * (-$v(P0, 1) + $v(PN, 1)) +
             wh * ((-$v(P0, 2) + $v(PN, 2)) + (-$v(P0, 3) + $v(PN, 3)))
    den = @. wv * ($v(Psp, 1) - $v(Ps, 1)) +
             wh * (($v(Psp, 2) - $v(Ps, 2)) + ($v(Psp, 3) - $v(Ps, 3)))
    O = vec(sum(num; dims=2))
    S0 = vec(sum(den; dims=2))
    LZ0 = @. -(wv * $v(P0, 1) + wh * ($v(P0, 2) + $v(P0, 3))) / den
    LZN = @. (wv * $v(PN, 1) + wh * ($v(PN, 2) + $v(PN, 3))) / den

    LEEResult(O ./ S0, P0, PN, zm, LZ0, LZN, LZ0 .+ LZN, 0.5 .* S0, 0.5 .* O,
              0.5 .* Z .* den, 0.5 .* Z .* num)
end

stack_lee(wls, n, ths, eml::AbstractVector{<:Integer}; kw...) =
    Dict(j => stack_lee(wls, n, ths, j; kw...) for j in eml)

"""
    stack_lee_on_mesh(wls, n, ths, x; active=nothing, x_offset=0.0, kw...)
        -> (LEE_front, LEE_back, LEE, col, emitted, extracted, P0, PN)

LEE of dipoles placed on the mesh `x` (Julia port of `LEE.StackLEEOnMesh`, the
LEE counterpart of [`stack_active_on_mesh`](@ref)). Nodes are assigned to layers
with the same rules as `stack_active_on_mesh`; each wanted layer gets one
`stack_lee` call with its nodes as `zm`.

- `wls`, `n`, `ths`, `x`, `active`, `x_offset`: as in `stack_active_on_mesh`
  (`active` = columns of `n`, Python `active_indices` plus two).
- `kw...`: passed to `stack_lee` (`dm`, `pump_wl`, `n_kr_rad`, `n_kr_evan`, ...).

Returns W × length(x) matrices `LEE_front`, `LEE_back`, `LEE` (Python
`'LEE(wl, x) front'`, `'back'`, `''`), zero at nodes outside the wanted layers,
and `col`, the column of `n` of each node (0: not evaluated). `emitted` and
`extracted` (W × length(x)) are per dipole (Python `'Emitted(wl, x)'`,
`'Extracted(wl, x)'`), `P0` and `PN` (W × length(x) × 3) per dipole channel.
"""
function stack_lee_on_mesh(wls::AbstractVector{<:Real}, n::AbstractMatrix{<:Number},
                           ths::AbstractVector{<:Real}, x::AbstractVector{<:Real};
                           active=nothing, x_offset::Real=0.0, kw...)
    W = length(wls)
    N = size(n, 2) - 1
    length(ths) == N - 1 || throw(DimensionMismatch("need length(ths) == size(n, 2) - 2"))
    cols = active === nothing ? collect(2:N) : collect(Int, active isa Integer ? (active,) : active)
    all(c -> 2 <= c <= N, cols) || throw(ArgumentError("active columns must lie in 2:$N"))
    thick = zeros(N)
    thick[2:end] .= ths
    xs = Float64.(x) .- Float64(x_offset)
    col, xloc = assign_layers(xs, thick, cols .- 1, active !== nothing)

    Nx = length(xs)
    front = zeros(W, Nx); back = zeros(W, Nx); tot = zeros(W, Nx)
    emitted = zeros(W, Nx); extracted = zeros(W, Nx)
    P0 = zeros(W, Nx, 3); PN = zeros(W, Nx, 3)
    for c in unique(cols)
        sel = findall(==(c), col)
        isempty(sel) && continue
        r = stack_lee(wls, n, ths, c; zm=xloc[sel], kw...)
        front[:, sel] .= r.LEE_front
        back[:, sel] .= r.LEE_back
        tot[:, sel] .= r.LEE_wl_zm
        emitted[:, sel] .= r.emitted_wl_zm
        extracted[:, sel] .= r.extracted_wl_zm
        P0[:, sel, :] .= r.P0
        PN[:, sel, :] .= r.PN
    end
    (LEE_front=front, LEE_back=back, LEE=tot, col=col, emitted=emitted, extracted=extracted, P0=P0, PN=PN)
end

"""
    assemble_n(W, layers; n_inc=1.0, n_sub=1.0) -> Matrix{ComplexF64}

Stack refractive indices into the W × (N+1) matrix `stack_lee` takes:
column 1 = `n_inc`, then one column per entry of `layers`, then `n_sub`. Each
entry may be a scalar (non-dispersive) or a length-W vector. For material
names and NKData / NKParametricModel layers use [`construct_n`](@ref).
"""
function assemble_n(W::Integer, layers; n_inc=1.0, n_sub=1.0)
    cols = Any[n_inc, layers..., n_sub]
    n = Matrix{ComplexF64}(undef, W, length(cols))
    for (c, col) in enumerate(cols)
        n[:, c] .= col
    end
    n
end
