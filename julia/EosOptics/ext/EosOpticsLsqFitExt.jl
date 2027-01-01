# fit_nk (nkBuilder.fit_), loaded with `using LsqFit`.
module EosOpticsLsqFitExt

using EosOptics, LsqFit

function EosOptics.fit_nk(hv, nk_x, model, p0, bounds)
    n_, k_ = real.(vec(nk_x)), imag.(vec(nk_x))
    function r(p)
        nk = vec(model(hv, p))
        length(nk) == length(n_) || throw(DimensionMismatch("model gave $(length(nk)) values for $(length(n_)) energies"))
        return abs.(real.(nk) .- n_) .+ abs.(imag.(nk) .- k_)
    end
    lo, hi = bounds
    res = LsqFit.lmfit(r, collect(Float64, p0), Float64[]; autodiff=:finite,
                       lower=collect(Float64, lo), upper=collect(Float64, hi))
    return res.param
end

end
