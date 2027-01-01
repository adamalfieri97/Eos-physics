# Checks the ports of nkLoader.py, nkDataclass.py and nkBuilder.py against
# outputs stored in test/reference/nk/ (regenerate with test/make_nk_reference.py).
using Test
using EosOptics
using XLSX, LsqFit
using Printf: @sprintf

const NKREF = joinpath(@__DIR__, "reference", "nk")

nkread(f) = (m = readdlm_(joinpath(NKREF, f)); size(m, 2) == 1 ? vec(m) : m)
function readdlm_(path)
    rows = [parse.(Float64, split(r)) for r in eachline(path) if !isempty(strip(r))]
    permutedims(reduce(hcat, rows))
end
nkc(name) = nkread("$(name)_re.txt") .+ im .* nkread("$(name)_im.txt")

≈ₙ(a, b) = size(a) == size(b) && isapprox(a, b; rtol=1e-11, atol=1e-13 * maximum(abs, b))

const wl = nkread("wl.txt")
const E = nkread("E.txt")
const hv = nkread("hv.txt")

@testset "nkLoader" begin
    for mat in ("GaAs",)
        @test get_index(mat, wl) ≈ₙ nkc("idx_" * replace(mat, ":" => "_"))
    end
    lam, nk = get_index("InAs", nothing; interp=false)
    @test lam ≈ₙ nkread("raw_InAs_wl.txt") && nk ≈ₙ nkc("raw_InAs_nk")
    @test get_index("GaAs", 600.0) ≈ get_index("GaAs", [600.0])[1]
    @test_throws DomainError get_index("InAs", [900.0])   # data to 827 nm
    @test_throws KeyError get_index("Unobtainium", wl)

    @test get_alpha("GaAs")(E) ≈ₙ nkread("alpha_GaAs_E.txt")

    wl_a = nkread("wl_a.txt")
    @test AlGaAs(0.30; lam=wl_a) ≈ₙ nkc("algaas_030")
    @test AlGaAs(0.22; lam=wl_a) ≈ₙ nkc("algaas_022")
    @test AlGaAs(0.05; lam=wl_a) ≈ₙ nkc("algaas_005")
    @test AlGaAs(0.45) ≈ₙ nkread("algaas_045_table.txt")
    @test AlGaAs(0.30; get_alpha=true)(E[E .< 1.75]) ≈ₙ nkread("algaas_alpha_E.txt")
    @test AlGaAs(0.30; lam=wl_a, get_alpha=true, alpha_interp_E=false) ≈ₙ nkread("algaas_alpha_lam.txt")
    @test_throws ArgumentError AlGaAs(0.6)

    @test EMA("GaAs", 0.3, wl) ≈ₙ nkc("ema")
    @test EMA(4.0, 0.0, wl) ≈ fill(1.0 + 0im, length(wl))      # f = 0 -> matrix
    @test EMA(4.0, 1.0, wl) ≈ fill(2.0 + 0im, length(wl))      # f = 1 -> inclusions

    @test E2Lambda(E2Lambda(2.0)) ≈ 2.0
    n, k = eps2n(real(n2eps(2.0, 0.3)), imag(n2eps(2.0, 0.3)))
    @test n ≈ 2.0 && k ≈ 0.3

    f = LinearInterp([3.0, 1.0, 2.0], [30.0, 10.0, 20.0])
    @test f(1.5) == 15.0 && f([1.0, 3.0]) == [10.0, 30.0]
    @test_throws DomainError f(0.5)
end

@testset "nkDataclass" begin
    arr_wl = [820.0, 400.0, 600.0]
    arr_nk = [1.5 + 0.01im, 2.0 + 0.5im, 1.8 + 0.1im]
    cauchy(E, a, b) = @. a + b * E^2 + 0.001im * E
    model = NKParametricModel(cauchy, (1.4, 0.01))

    d = NKData(arr_wl, arr_nk)
    @test d(wl) ≈ₙ nkc("nkdata_array")
    @test d.wl == [400.0, 600.0, 820.0] && d.wl_min == 400.0 && d.wl_max == 820.0
    @test d(820.0 * (1 + 1e-12)) ≈ 1.5 + 0.01im                 # round-off at the end is tolerated
    @test_throws DomainError d([399.0])
    @test_throws ArgumentError NKData([1.0, 1.0], [1.0, 2.0])
    @test_throws ArgumentError NKData(nothing, [1.0, 2.0])
    @test_throws ArgumentError NKData([1.0], [1.0])
    @test NKData(nothing, "GaAs")(wl) ≈ₙ nkc("nkdata_GaAs")
    @test sprint(show, d) == "NKData(array, 400-820 nm)"

    @test model(wl) ≈ₙ nkc("param_model")
    @test NKParametricModel((x, a) -> a, (2.0,))(wl) == fill(2.0 + 0im, length(wl))
    @test NKParametricModel(x -> x, (); use_E=false)([500.0]) == [500.0 + 0im]
    @test_throws DomainError NKParametricModel(x -> x; wl_range=(500, 400))([300.0])

    n = construct_n(wl, ["GaAs", d, model, 2.0], 1.0, "GaAs", length(wl), 5)
    @test n ≈ₙ nkc("construct_n")
    @test construct_n(wl, ["GaAs", d, model, 2.0], 1.0, "GaAs") == n
    @test_throws DimensionMismatch construct_n(wl, [ones(3)], 1.0, 1.0)
    @test_throws DimensionMismatch construct_n(wl, ["GaAs"], 1.0, 1.0, length(wl), 5)
    @test construct_n(wl, [nkc("idx_GaAs")], 1.0, 1.5) == hcat(ones(length(wl)), nkc("idx_GaAs"), fill(1.5, length(wl)))
end

@testset "nkBuilder" begin
    Eg = [1.50, 1.55, 1.62]
    @test alpha_continuum(hv, [1.0, 2.0, 3.0], Eg, [0.01, 0.02, 0.03]) ≈ₙ nkread("alpha_continuum.txt")
    @test alpha_continuum(hv, 2.0, 1.5, 0.02; theta=1.3, n_quad=101) ≈ₙ reshape(nkread("alpha_continuum_th.txt"), 1, :)
    @test alpha_ebf(hv, 10.0, [8.0, 9.0, 9.5], 0.01, 0.027, Eg, 0.01) ≈ₙ nkread("alpha_ebf.txt")
    @test indirect(hv, [2.0, 2.3], [1.0, 5.0]) ≈ₙ nkread("indirect.txt")

    hv_nu = nkread("hv_nu.txt")
    k_test = nkread("k_test.txt")
    @test brute_force_kk(hv_nu, k_test) ≈ₙ nkread("kk_vec.txt")
    km = permutedims(hcat(k_test, 2 .* k_test .^ 2))
    @test brute_force_kk(hv_nu, km; n_inf=0.0, dims=2) ≈ₙ nkread("kk_mat.txt")
    @test brute_force_kk(hv_nu, permutedims(km); n_inf=0.0) ≈ₙ permutedims(nkread("kk_mat.txt"))

    Ei = [2.4 2.6; 2.5 2.7]; Ai = [2.5 0.5; 2.0 0.4]; Ci = [0.4 0.3; 0.5 0.35]
    e1, e2 = gauss_onset(hv, Ei, Ai, Ci, [1.55, 1.6], [0.1, 0.05])
    @test e1 ≈ₙ nkread("gauss_onset_eps1.txt")
    @test e2 ≈ₙ nkread("gauss_onset_eps2.txt")

    P = nkread("p_eg.txt")
    @test elliott_gauss(hv, P) ≈ₙ nkc("elliott_gauss")
    @test elliott_gauss(hv, P; onset_width=nothing) ≈ₙ nkc("elliott_gauss_w")
    @test elliott_gauss(hv, P[2, :]) ≈ₙ nkc("elliott_gauss")[2:2, :]
    BF = nkread("BF.txt")
    ref_bf = nkc("elliott_gauss_bf")
    @test batch_call(hv, P, elliott_gauss; batch=2, bandfilling=BF) ≈ₙ ref_bf
    @test batch_call(hv, P, elliott_gauss; batch=1, bandfilling=BF, threaded=false) ≈ₙ ref_bf
    @test elliott_gauss(hv, P; BF=BF) ≈ₙ ref_bf
    @test_throws ArgumentError elliott_gauss(hv, P[:, 1:10])

    # Gaussian distribution of gaps
    ref = nkread("alpha_ebf_spread.txt")
    a = alpha_ebf(hv, 10.0, [8.0, 9.0, 9.5], 0.01, 0.015, [1.50, 1.55, 1.62], 0.01; gap_spread=[0.0, 0.01, 0.04])
    @test a ≈ₙ ref
    Pd = hcat(P[:, 1:9], [0.0, 0.01, 0.03], P[:, 10:end])
    @test elliott_gauss_disorder(hv, Pd) ≈ₙ nkc("elliott_gauss_disorder")
    @test elliott_gauss_disorder(hv, Pd[1, :]) == elliott_gauss(hv, P[1, :])        # sg = 0
    @test_throws ArgumentError elliott_gauss_disorder(hv, P)
    @test_throws ArgumentError alpha_ebf(hv, 10.0, 8.0, 0.01, 0.015, 1.5, 0.01; gap_spread=-0.01)

    @test direct_model(hv, nkread("p_zb.txt")) ≈ₙ nkc("direct_zb")
    @test direct_model(hv, nkread("p_nzb.txt"); zb_iiiv=false, onset_width=0.08) ≈ₙ nkc("direct_nzb")
    @test_throws ArgumentError direct_model(hv, nkread("p_nzb.txt")[:, 1:9])   # 9 < 12 columns

    # Urbach edge and Gaussian distribution of gaps
    @test alpha_continuum_urbach(hv, [1.0, 2.0, 3.0], Eg, 0.015; gap_spread=[0.0, 0.01, 0.04]) ≈ₙ
          nkread("alpha_continuum_urbach.txt")
    pz, pn = nkread("p_zb.txt"), nkread("p_nzb.txt")
    @test direct_model_disorder(hv, hcat(pz[:, 1:12], [0.0, 0.02], pz[:, 13:end])) ≈ₙ nkc("direct_zb_disorder")
    @test direct_model_disorder(hv, hcat(pn[:, 1:6], [0.01, 0.03], pn[:, 7:end]); zb_iiiv=false) ≈ₙ
          nkc("direct_nzb_disorder")
    @test_throws ArgumentError direct_model_disorder(hv, pz)
    @test_throws ArgumentError alpha_continuum_urbach(hv, 1.0, 1.5, 0.0)

    # generate_random_EG: shapes, bounds, filtering, file format
    p0 = P[1, :]
    bounds = hcat(p0 .* 0.98, p0 .* 1.02)
    dir = mktempdir()
    nk = generate_random_EG(elliott_gauss, hv, 7, p0, abs.(p0) .* 0.05, bounds;
                            savepath=joinpath(dir, "eg"), rng=EosOptics.Random.Xoshiro(1))
    @test size(nk, 2) == length(hv) && size(nk, 1) <= 7
    @test all(imag.(nk) .>= 0) && !any(isnan, nk)
    pp = readdlm_(joinpath(dir, "eg_params.txt"))
    @test size(pp, 1) == size(nk, 1)
    @test all(bounds[:, 1]' .* (1 - 1e-5) .<= pp .<= bounds[:, 2]' .* (1 + 1e-5))   # saved with 6 digits
    @test readlines(joinpath(dir, "eg_hv.txt")) == [@sprintf("%.3f", h) for h in hv]

    X = [1.0+2.0im 3.0-4.5e-3im; -1e-9+0im 2.5+1e3im]
    EosOptics._savetxt(joinpath(dir, "c.txt"), X, "%.5e")
    EosOptics._savetxt(joinpath(dir, "r.txt"), real.(X), "%.5e")
    EosOptics._savetxt(joinpath(dir, "h.txt"), hv[1:5], "%.3f")
    @test read(joinpath(dir, "c.txt"), String) == read(joinpath(NKREF, "savetxt_complex.txt"), String)
    @test read(joinpath(dir, "r.txt"), String) == read(joinpath(NKREF, "savetxt_real.txt"), String)
    @test read(joinpath(dir, "h.txt"), String) == read(joinpath(NKREF, "savetxt_hv.txt"), String)

    # fit_nk recovers parameters of a synthetic spectrum
    ptrue = P[1, :]
    target = elliott_gauss(hv, ptrue)
    lo, hi = copy(ptrue), copy(ptrue)
    lo[1], hi[1] = 1.50, 1.60            # fit Eg and eps_inf only
    lo[9], hi[9] = ptrue[9] - 0.5, ptrue[9] + 0.5
    pstart = copy(ptrue); pstart[1] = 1.53; pstart[9] = ptrue[9] + 0.3
    model(h, p) = elliott_gauss(h, p)
    pfit = fit_nk(hv, vec(target), model, pstart, (lo .- 1e-12, hi .+ 1e-12))
    @test isapprox(pfit[1], ptrue[1]; atol=1e-4) && isapprox(pfit[9], ptrue[9]; atol=1e-3)
end

@testset "XLSX extension" begin
    dir = mktempdir()
    old = oc_folder()
    try
        set_oc_folder!(dir)
        w = [500.0, 600.0, 700.0]
        XLSX.writetable(joinpath(dir, "toy.xlsx"), [w, [1.5, 1.6, 1.7], [0.1, 0.2, 0.3]], ["lambda", "n", "k"])
        MatDict["toy"] = "toy.xlsx"
        @test get_index("toy", [550.0, 700.0]) ≈ [1.55 + 0.15im, 1.7 + 0.3im]
    finally
        set_oc_folder!(old)
        delete!(MatDict, "toy")
    end
end
