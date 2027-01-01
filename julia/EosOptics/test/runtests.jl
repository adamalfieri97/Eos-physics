# julia --project=julia/EosOptics -t auto julia/EosOptics/test/runtests.jl
#
# Checks stack_lee against outputs of LEE.StackLEE_xp stored in
# test/reference/ (regenerate with test/make_reference.py), and against
# closed-form escape-cone and absorbing-medium results.
using Test
using EosOptics

const REF = joinpath(@__DIR__, "reference")

readvec(f) = parse.(Float64, split(read(joinpath(REF, f), String)))
function readmat(f)
    rows = filter(!isempty, split(read(joinpath(REF, f), String), '\n'))
    permutedims(reduce(hcat, [parse.(Float64, split(r)) for r in rows]))
end

const wls = readvec("wls.txt")
const ths = readvec("ths.txt")
const EML = 3   # Python eml = 2

const KW = Dict(
    "A" => (dm=2.0, n_kr_rad=60, n_kr_evan=80),
    "B" => (dm=3.0, n_kr_rad=50, n_kr_evan=70, kr_max_factor=20.0,
            nonabsorbing_window=false, exclude_near_field=false,
            internal_spectrum=readvec("B_internal_spectrum.txt")),
)

≈ᵣ(a, b) = isapprox(a, b; rtol=1e-10, atol=1e-14 * maximum(abs, b))

@testset "stack_lee vs LEE.StackLEE_xp" begin
    for case in ("A", "B")
        @testset "case $case" begin
            n = readmat("$(case)_n_re.txt") .+ im .* readmat("$(case)_n_im.txt")
            r = stack_lee(wls, n, ths, EML; KW[case]...)
            @test r.zm == readvec("$(case)_zm.txt")
            @test r.LEE ≈ᵣ readvec("$(case)_LEE.txt")
            @test r.emitted ≈ᵣ readvec("$(case)_emitted.txt")
            @test r.extracted ≈ᵣ readvec("$(case)_extracted.txt")
            @test r.LEE_front ≈ᵣ readmat("$(case)_front.txt")
            @test r.LEE_back ≈ᵣ readmat("$(case)_back.txt")
            for ch in 1:3
                @test r.P0[:, :, ch] ≈ᵣ readmat("$(case)_P0_$ch.txt")
                @test r.PN[:, :, ch] ≈ᵣ readmat("$(case)_PN_$ch.txt")
            end
            @test all(0 .< r.LEE .< 1)

            # threading must not change anything
            r1 = stack_lee(wls, n, ths, EML; threaded=false, KW[case]...)
            @test r1.P0 == r.P0 && r1.PN == r.PN && r1.LEE == r.LEE
        end
    end
end

@testset "stack_active_on_mesh vs TMM.StackActiveOnMesh" begin
    x = readvec("tmm_x.txt")
    for case in ("A", "B")
        @testset "case $case" begin
            n = readmat("$(case)_n_re.txt") .+ im .* readmat("$(case)_n_im.txt")
            Q = stack_active_on_mesh(wls, n, ths, x)
            @test Q ≈ᵣ readmat("tmm_$(case)_Q_all.txt")
            # emitter only (Python active_indices=[1] -> column 3)
            @test stack_active_on_mesh(wls, n, ths, x; active=3) ≈ᵣ
                  readmat("tmm_$(case)_Q_emitter.txt")
            # ITO + HTL, shifted mesh (Python [0, 2] -> columns [2, 4])
            Qo = stack_active_on_mesh(wls, n, ths, x .+ 10.0; active=[2, 4], x_offset=10.0)
            @test Qo ≈ᵣ readmat("tmm_$(case)_Q_offset_02.txt")
            @test stack_active_on_mesh(wls, n, ths, x; threaded=false) == Q
        end
    end
    n532 = readvec("tmm_n532_re.txt") .+ im .* readvec("tmm_n532_im.txt")
    @test stack_active_on_mesh(532.0, n532, ths, x) ≈ᵣ readvec("tmm_Q_532.txt")
end

# Closed-form far-field results (orientation-averaged dipoles emit isotropically);
# same cases as tests/test_lee_analytic.py.
function fresnel_avg_T(mu, n)
    st = n * sqrt(1 - mu^2)
    st >= 1 && return 0.0
    ct = sqrt(1 - st^2)
    rs = ((n * mu - ct) / (n * mu + ct))^2
    rp = ((mu - n * ct) / (mu + n * ct))^2
    1 - (rs + rp) / 2
end
"midpoint rule on [a, b] with m points"
midpoint(f, a, b, m) = (h = (b - a) / m; h * sum(f(a + (k - 0.5) * h) for k in 1:m))

@testset "stack_lee vs closed-form results" begin
    @testset "escape cone, lossless n = $n" for n in (1.5, 2.5)
        mc = sqrt(1 - 1 / n^2)                       # critical angle (as a cosine)
        exact = midpoint(m -> fresnel_avg_T(m, n) / 2, 0.0, mc, 20_000) +
                midpoint(m -> fresnel_avg_T(m, n) / 2, mc, 1.0, 20_000)
        wl = collect(range(780.0, 820.0, length = 9))
        # emitter deep in a 20 µm film under air, substrate of the same index
        r = stack_lee(wl, assemble_n(9, [n + 0im]; n_inc = 1.0, n_sub = n), [20000.0], 2;
                      dm = 20.0, pump_wl = 0.0)
        band = 5000 .<= r.zm .<= 5400
        front = sum(r.LEE_front[:, band]) / length(r.LEE_front[:, band])
        @test front ≈ exact rtol = 0.02
        @test front + sum(r.LEE_back[:, band]) / length(r.LEE_back[:, band]) ≈ 1 atol = 1e-6
    end
    @testset "absorbing emitter, k = $k" for k in (0.01, 0.05)
        lam, z = 800.0, 1000.0
        a = 4π * k / lam
        exact = midpoint(m -> exp(-a * z / m) / 2, 0.0, 1.0, 200_000)
        r = stack_lee([lam], assemble_n(1, [1.0 + k * im]; n_inc = 1.0, n_sub = 1.0 + k * im),
                      [60000.0], 2; dm = 5.0, pump_wl = 0.0)   # fine dm: small lossless window
        iz = findfirst(==(z), r.zm)
        @test r.LEE_front[1, iz] ≈ exact rtol = 0.03
    end
    @testset "homogeneous medium: isotropic dipole channels" begin
        n = 2.5
        nm = assemble_n(1, [n + 0im]; n_inc = n, n_sub = n)
        ratio, wf, ws = EosOptics.kr_grid(2000, 0, 50.0, true)
        P0 = zeros(1, 1, 3); PN = zeros(1, 1, 3); Ps = zeros(1, 1, 3); Psp = zeros(1, 1, 3)
        EosOptics.lee_wavelength!(P0, PN, Ps, Psp, 1, [800.0], nm, [0.0, 2000.0], 2, 2000.0,
                                  [1000.0], [999.5], [1000.5], ratio, wf, ws, true)
        den = (Psp .- Ps)[1, 1, :]
        @test den[2] / den[3] ≈ 3 rtol = 1e-4           # TE : TM
        @test den[1] / (den[2] + den[3]) ≈ 1 rtol = 1e-4  # vertical = horizontal
    end
end

@testset "stack_lee_reciprocity" begin
    wl = [700.0, 780.0, 850.0]; W = 3
    # bulk: half of the emission goes to the front hemisphere
    nb = assemble_n(W, [2.0, 2.0, 2.0]; n_inc = 2.0, n_sub = 2.0)
    @test all(stack_lee_reciprocity(wl, nb, [100.0, 100.0, 100.0], collect(5.0:10.0:295.0)) .≈ 0.5)

    # deep in a thick film under air (index-matched substrate): ray optics, Fresnel-averaged escape cone
    for n in (1.5, 2.5)
        mc = sqrt(1 - 1 / n^2)
        exact = midpoint(m -> fresnel_avg_T(m, n) / 2, mc, 1.0, 20_000)
        η = stack_lee_reciprocity([800.0], assemble_n(1, [n + 0im]; n_inc = 1.0, n_sub = n), [20000.0],
                                  [5000.0, 10000.0]; n_theta = 32)
        @test all(isapprox.(η, exact; rtol = 1e-5))         # (midpoint error of `exact`)
    end

    n = assemble_n(W, [1.9 + 0.02im, 2.5 + 0.1im, 1.6 + 0.01im]; n_inc = 1.0, n_sub = 1.5)
    ths3 = [100.0, 400.0, 50.0]
    x = 100 .+ collect(range(0, 400; length = 9))

    # normal incidence: the field is the one of the (validated) normal-incidence TMM, |E|^2 = Q / (α n / n0)
    NA = 1e-4
    η = stack_lee_reciprocity(wl, n, ths3, x; active = 3, n_theta = 1, NA = NA)
    Q = stack_active_on_mesh(wl, n, ths3, x; active = 3)
    for w in 1:W
        nj = n[w, 3]; α = 4π * imag(nj) / wl[w]
        T2 = η[w, :] .* 4 .* real(nj) ./ ((1 - sqrt(1 - NA^2)) * 2)
        @test T2 ≈ Q[w, :] ./ (α * real(nj)) rtol = 1e-6
    end

    # = the dipole k-integral's front power over the bulk power of the same dipole, channel by channel
    # (lossless emitter: for an absorbing one the two define the bulk power differently, by O(k^2/n^2))
    num(r) = (-r.P0[:, :, 1], -2 .* r.P0[:, :, 2], -2 .* r.P0[:, :, 3])     # vertical, TE, horizontal TM
    for (nn, tt, c) in ((assemble_n(W, [1.9 + 0.02im, 2.5 + 0im, 1.6 + 0.01im]; n_inc = 1.0, n_sub = 1.5), ths3, 3),
                        (assemble_n(W, [2.5 + 0im, 0.15 + 4.5im]; n_inc = 1.0, n_sub = 1.0), [300.0, 100.0], 2))
        z = collect(range(0, tt[c-1]; length = 7))
        xx = sum(tt[1:c-2]; init = 0.0) .+ z
        r = stack_lee(wl, nn, tt, c; zm = z, n_kr_rad = 4000, n_kr_evan = 10, nonabsorbing_window = false, pump_wl = 500)
        ne = real.(nn[:, c])
        rh = stack_lee(wl, hcat(ne, ne, ne), [tt[c-1]], 2; zm = z, n_kr_rad = 4000, n_kr_evan = 10,
                       nonabsorbing_window = false, pump_wl = 500)
        bulk = sum(num(rh)) ./ 0.5                           # all channels, front half of a bulk dipole
        k = num(r)
        ηTE = stack_lee_reciprocity(wl, nn, tt, xx; active = c, pols = (false,))
        ηTM = stack_lee_reciprocity(wl, nn, tt, xx; active = c, pols = (true,))
        # remaining difference: the k-grid's discretization error (~K^-1.5; 1e-3 for TM over metal at K = 4000)
        @test k[2] ./ bulk ≈ ηTE rtol = 2e-3
        @test (k[1] .+ k[3]) ./ bulk ≈ ηTM rtol = 2e-3
        @test maximum(abs.(k[2] ./ bulk ./ ηTE .- 1)) < 1e-4
    end

    # a horizontal dipole on a mirror does not radiate, a vertical one does (TM source signs)
    m = assemble_n(1, [1.5 + 0im]; n_inc = 1.0, n_sub = 0.02 + 12im)
    r = stack_lee([780.0], m, [400.0], 2; zm = collect(0.0:10.0:400.0), n_kr_rad = 2000, n_kr_evan = 10,
                  nonabsorbing_window = false, pump_wl = 500)
    P = abs.(r.P0[1, :, :])                                  # (z, channel); the mirror is at z = 400
    @test P[end, 2] < 0.1 * maximum(P[:, 2])                 # horizontal TE: dark on the mirror
    @test P[end, 3] < 0.1 * maximum(P[:, 3])                 # horizontal TM: dark on the mirror
    @test P[end, 1] > 0.9 * maximum(P[:, 1])                 # vertical: brightest on the mirror

    # critical angles inside the cone (front denser than the substrate) are split out
    g = assemble_n(W, [2.5 + 0.05im]; n_inc = 1.4, n_sub = 1.0)
    xg = collect(0.0:25.0:300.0)
    @test stack_lee_reciprocity(wl, g, [300.0], xg; n_theta = 16) ≈
          stack_lee_reciprocity(wl, g, [300.0], xg; n_theta = 48) rtol = 1e-5

    # NA: a narrower cone collects less; NA >= n0 is the whole hemisphere
    full = stack_lee_reciprocity(wl, n, ths3, x; active = 3)
    @test stack_lee_reciprocity(wl, n, ths3, x; active = 3, NA = 1.0) == full
    @test all(stack_lee_reciprocity(wl, n, ths3, x; active = 3, NA = 0.5) .< full)
    # nodes outside the emitter are 0
    @test all(iszero, stack_lee_reciprocity(wl, n, ths3, [50.0, 520.0]; active = 3))
end

@testset "stack_rta" begin
    n = readmat("A_n_re.txt") .+ im .* readmat("A_n_im.txt")
    # absorptance = integral of the absorption profile (independent code: tmm.jl), normal incidence
    x = collect(0.0:0.01:sum(ths))
    Q = stack_active_on_mesh(wls, n, ths, x)
    r = stack_rta(wls, n, ths)
    @test r.A ≈ vec(sum(Q; dims=2)) .* 0.01 rtol = 2e-3
    @test stack_rta(wls, n, ths; TM=false).T ≈ r.T rtol = 1e-12       # same at phi = 0

    # one interface (a film of the substrate's index): Fresnel, Brewster
    face(phi, TM) = stack_rta([600.0], ComplexF64[1 1.5 1.5], [70.0]; phi=phi, TM=TM)
    ct(phi) = sqrt(1 - (sind(phi) / 1.5)^2)
    for phi in (0.0, 40.0, 75.0)
        @test face(phi, false).R[1] ≈ ((cosd(phi) - 1.5ct(phi)) / (cosd(phi) + 1.5ct(phi)))^2
        @test face(phi, true).R[1] ≈ ((1.5cosd(phi) - ct(phi)) / (1.5cosd(phi) + ct(phi)))^2 atol = 1e-15
    end
    @test face(atand(1.5), true).R[1] < 1e-20
    # a lossless stack absorbs nothing, at any angle, polarization and pair of outer media
    for (n1, ns) in ((1.0, 1.5), (1.5, 1.0), (1.4, 1.4)), phi in (0.0, 30.0, 60.0), TM in (true, false)
        a = stack_rta([600.0], ComplexF64[n1 2.0 1.7 2.4 ns], [100.0, 50.0, 80.0]; phi=phi, TM=TM)
        @test abs(a.A[1]) < 1e-12 && 0 <= a.T[1] <= 1
    end
    @test stack_rta([600.0], ComplexF64[1.5 2.0 1.0], [90.0]; phi=60).R[1] ≈ 1       # total reflection
    # an opaque layer does not overflow
    @test stack_rta([600.0], ComplexF64[1 2+1im 1], [1e6]).T[1] == 0

    ds = [10.0, 60.0, 200.0]                          # thickness sweep = one call per thickness
    for phi in (0.0, 35.0)
        s = stack_rta(wls, n, ths; phi=phi, sweep=(3, ds))
        @test size(s.R) == (3, length(wls))
        for (i, d) in enumerate(ds)
            one_ = stack_rta(wls, n, [ths[1], d, ths[3]]; phi=phi)
            @test s.R[i, :] ≈ one_.R && s.T[i, :] ≈ one_.T
        end
    end
    @test_throws ArgumentError stack_rta(wls, n, ths; sweep=(1, ds))
    @test_throws DimensionMismatch stack_rta(wls, n, ths[1:2])
end

@testset "van_roosbroeck_shockley" begin
    E = collect(range(1.4, 2.2; length=401))
    nk = @. 2.5 + 0.3im / (1 + exp((1.6 - E) / 0.02))
    v = van_roosbroeck_shockley(E, nk, 1e6; T=300.0)
    @test sum((E[2] - E[1]) .* (v.sE[1:end-1] .+ v.sE[2:end]) ./ 2) ≈ 1
    # definition: 8π n² E² / (h³c²) α / (exp(E/kT) - 1), α = 4π k / λ
    i = 150
    α = 4π * imag(nk[i]) / (1239.84193 / E[i] * 1e-7)
    @test v.sE[i] * v.k2 * 1e12 ≈ 8π * E[i]^2 * 2.5^2 * α /
          (4.135667662e-15^3 * 2.99792458e10^2 * expm1(E[i] / (8.617330e-5 * 300))) rtol = 1e-5
    p = reverse(eachindex(E))                         # any order of E
    w = van_roosbroeck_shockley(E[p], nk[p], 1e6; T=300.0)
    @test w.k2 ≈ v.k2 && w.sE ≈ v.sE[p]
end

@testset "recycling_kernel_on_mesh vs Recycling.RecyclingKernelOnMesh" begin
    x, weights = readvec("rec_x.txt"), readvec("rec_weights.txt")
    for case in ("A", "B")
        n = readmat("$(case)_n_re.txt") .+ im .* readmat("$(case)_n_im.txt")
        r = recycling_kernel_on_mesh(wls, n, ths, x, EML, weights; x_offset=10.0, n_mu=16)
        # E3 comes from another library and the direct part is a second difference of it: ~1e-11
        for q in (:front, :back, :lost, :H)
            @test getfield(r, q) ≈ readvec("rec_$(case)_$q.txt") rtol = 1e-9 atol = 1e-11
        end
        @test r.M ≈ readmat("rec_$(case)_M.txt") rtol = 1e-9
        @test r.nodes == findall(!iszero, r.H) && sum(r.H) ≈ ths[2]
    end
end

@testset "recycling_kernel, closed form and limits" begin
    λ, d, B = 800.0, 500.0, 60
    slab(nr, k, nout) = recycling_kernel([λ], ComplexF64[nout nr + im * k nout], [d], 2,
                                         range(0, d; length=B + 1), [1.0])
    avg(v) = sum(v) / length(v)
    E3(t) = EosOptics.expint3(t)
    for τ in (0.05, 1.0, 5.0)        # no reflection: isotropic emission escapes with (1/2 - E3(τ)) / τ
        r = slab(2.5, τ * λ / (4π * d), 2.5)
        @test avg(r.front .+ r.back) ≈ (0.5 - E3(τ)) / τ rtol = 1e-3
        @test r.front ≈ reverse(r.back)
        @test maximum(abs, r.lost) < 2e-4               # quadrature error only
    end
    open_, tir = slab(2.5, 0.02, 2.5), slab(2.5, 0.02, 1.0)
    for r in (open_, tir)
        @test all(>=(0), r.M)
        @test r.M ≈ transpose(r.M) rtol = 1e-6          # reciprocity (equal boxes)
        @test maximum(abs, r.lost) < 1e-3
    end
    @test avg(tir.reabs) > 2 * avg(open_.reabs)         # total internal reflection traps light
    @test avg(tir.front .+ tir.back) < 1.2 * (1 - sqrt(1 - 1 / 2.5^2))

    # an absorbing neighbour takes light away from the emitter
    nb(k2) = recycling_kernel([λ], ComplexF64[1 2 + im * k2 2.5 + 0.02im 2 1], [50.0, 300.0, 50.0], 3,
                              range(0, 300; length=31), [1.0])
    @test maximum(abs, nb(0.0).lost) < 1e-3 && avg(nb(0.1).lost) > 0.05
    @test avg(nb(0.1).reabs) < avg(nb(0.0).reabs)

    z = slab(2.5, 0.0, 1.0)                             # no absorption: nothing is reabsorbed, no NaN
    @test all(iszero, z.M) && all(isfinite, z.front) && all(isfinite, z.lost)

    # the wavelength sum is linear, and the scale of the weights does not matter
    n2 = ComplexF64[1 2.5 + 0.1im 1.5; 1 2.4 + 0.01im 1.5]
    k(w) = recycling_kernel([700.0, 800.0], n2, [d], 2, range(0, d; length=11), w).M
    @test k([3.0, 1.0]) ≈ 0.75 .* k([1.0, 0.0]) .+ 0.25 .* k([0.0, 1.0])
    @test_throws ArgumentError k([0.0, 0.0])
    @test_throws ArgumentError recycling_kernel([λ], ComplexF64[1 2 1], [d], 1, [0.0, d], [1.0])
    @test_throws ArgumentError recycling_kernel([λ], ComplexF64[1 2 1], [d], 2, [0.0, d / 2], [1.0])
end

@testset "API" begin
    n = readmat("A_n_re.txt") .+ im .* readmat("A_n_im.txt")
    d = stack_lee(wls, n, ths, [3]; KW["A"]...)
    @test d isa Dict && d[3].LEE == stack_lee(wls, n, ths, 3; KW["A"]...).LEE
    @test assemble_n(length(wls), [n[:, 2], n[:, 3], n[:, 4]];
                     n_inc=1.0, n_sub=n[:, 5]) == n
    @test_throws ArgumentError stack_lee([500.0], n[1:1, :], ths, 3)  # below pump
    @test_throws ArgumentError stack_lee(wls, n, ths, 1)              # not a layer
    @test_throws DimensionMismatch stack_lee(wls, n, ths[1:2], 3)

    # dipoles at given positions (zm): the default grid given explicitly changes nothing
    r0 = stack_lee(wls, n, ths, 3; threaded=false, KW["A"]...)
    rz = stack_lee(wls, n, ths, 3; threaded=false, zm=r0.zm, KW["A"]...)
    @test rz.LEE_front == r0.LEE_front && rz.LEE_back == r0.LEE_back
    @test_throws ArgumentError stack_lee(wls, n, ths, 3; zm=[-1.0], KW["A"]...)
    # on a mesh: nodes of layer column 3 (top at ths[1]) get the LEE of their own position;
    # a node above the stack and one in another layer get zeros
    x = vcat(-5.0, ths[1] .+ r0.zm, ths[1] + ths[2] + 1.0)
    m = stack_lee_on_mesh(wls, n, ths, x; active=3, threaded=false, KW["A"]...)
    @test m.col == vcat(0, fill(3, length(r0.zm)), 0)
    @test m.LEE_front[:, 2:end-1] ≈ r0.LEE_front
    @test m.LEE[:, 2:end-1] ≈ r0.LEE_wl_zm
    @test all(iszero, m.LEE_front[:, [1, end]])
    # nodes an ulp off the layer edges (a mesh built layer by layer, then shifted) are snapped
    # onto them, not rejected or dropped
    off = 100.0                                       # shift x by an offset and back, as OpticsOnMesh does
    xr = ((ths[1] .+ [0.0, ths[2]]) .+ off) .- off
    xr .+= [-eps(xr[1]), eps(xr[2])]                  # just outside the layer on both sides
    mr = stack_lee_on_mesh(wls, n, ths, xr; active=3, threaded=false, KW["A"]...)
    @test mr.col == [3, 3]
    @test mr.LEE_front ≈ stack_lee(wls, n, ths, 3; threaded=false, zm=[0.0, ths[2]], KW["A"]...).LEE_front
end

include("test_nk.jl")
