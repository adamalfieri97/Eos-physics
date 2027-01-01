module sim_routines
using ..pdd_np
using ..pdd_np: system, boundaryCondition, trapState, coupled_newton!, coupled_newton_conv!, transient!,
                solve_equilibrium, add_pulse!

export sim_manager!, sim_tree, generate_tgrid

#============================================================================
Helpers
============================================================================#
"Trapezoid weights for a grid with spacings dx (length(dx) + 1 weights)."
function trapz_weights(dx::AbstractVector{<:Real})
    N = length(dx) + 1
    w = zeros(N)
    @views w[1:N-1] .+= 0.5 .* dx
    @views w[2:N]   .+= 0.5 .* dx
    return w
end

"FWHM -> standard deviation of a Gaussian."
fwhm_to_sigma(fwhm::Real) = fwhm / (2*sqrt(2*log(2)))

"""
    generate_tgrid(t_stop; dt0 = 1e-12, growth_rate = 1.05, dt_max = Inf) -> Vector{Float64}

Output times for a transient simulation: t = 0, then steps that start at dt0 and grow
geometrically by growth_rate (capped at dt_max), so early times are resolved finely and late
times coarsely. The last point is exactly t_stop.

These are only the times at which the state is stored: transient! picks its own internal
(adaptive) time steps and clips them to land on each output time.
"""
function generate_tgrid(t_stop::Real; dt0::Real = 1e-12, growth_rate::Real = 1.05, dt_max::Real = Inf)
    t_stop > 0      || error("t_stop must be > 0")
    dt0 > 0         || error("dt0 must be > 0")
    growth_rate >= 1 || error("growth_rate must be >= 1")
    t  = [0.0]
    dt = Float64(min(dt0, dt_max))
    while t[end] < t_stop
        push!(t, min(t[end] + dt, Float64(t_stop)))
        length(t) > 10^6 && error("generate_tgrid: more than 1e6 points; increase dt0, growth_rate or dt_max")
        dt = min(dt*growth_rate, dt_max)
    end
    return t
end

"""
Gaussian generation pulse in time, normalized to unit area [1/s]:
g(t) = exp(-(t - t0)^2 / 2 sigma^2) / (sigma sqrt(2 pi)),  sigma from the FWHM.
"""
function gaussian_pulse(t::Real, t0::Real, fwhm::Real)
    s = fwhm_to_sigma(fwhm)
    return exp(-(t - t0)^2 / (2*s^2)) / (s*sqrt(2*pi))
end

"""
    pre_pulse_times(t_pre, irf_width) -> Vector{Float64}

Output times before the pulse: uniform from -t_pre up to (not including) t = 0, with a spacing of
at most a tenth of the IRF FWHM (they sample the rising edge) and at least 20 points.
"""
function pre_pulse_times(t_pre::Real, irf_width::Union{Nothing,Real})
    t_pre >= 0 || error("t_pre must be >= 0")
    t_pre > 0  || return Float64[]
    win = isnothing(irf_width) ? 0.0 : Float64(irf_width)
    n   = win > 0 ? max(20, ceil(Int, t_pre/(win/10) - 1e-9)) : 20
    return collect(range(-Float64(t_pre), 0.0, length = n + 1))[1:n]
end

"4-point Gauss-Legendre nodes and weights on [0, 1]."
const GL4_X = (0.06943184420297371, 0.33000947820757187, 0.6699905217924281, 0.9305681557970263)
const GL4_W = (0.17392742256872692, 0.32607257743127307, 0.32607257743127307, 0.17392742256872692)

"""
    irf_weights(tout, t, fwhm) -> (W, w_pre)

Weights of the convolution with a normalized Gaussian of width fwhm [s]: for a signal that is y at
the times t (linear in between, y_pre before t[1], y[end] after t[end]), the convolved signal at the
times tout is W*y + w_pre*y_pre. The integral over tout[i] +- 8 sigma is done interval by interval of
t, in pieces of at most sigma/2, so a spike much shorter than the IRF counts with its exact area
wherever it lies. (Sampling the signal on a fixed grid of tau instead gives ripples: the number of
samples that hit a 20 ps pulse then depends on tout[i].) All weights are >= 0 and each row adds up to 1.
"""
function irf_weights(tout::AbstractVector, t::AbstractVector, fwhm::Real)
    s  = fwhm_to_sigma(fwhm)
    nt = length(t)
    W  = zeros(length(tout), nt)
    w_pre = zeros(length(tout))
    #---f(tau, weight) at the Gauss points of [a, b], for the output time ti---------------
    function pieces(f, a, b, ti)
        b > a || return
        n = ceil(Int, (b - a)/(s/2))
        h = (b - a)/n
        for m in 1:n, (x, w) in zip(GL4_X, GL4_W)
            tau = a + (m - 1 + x)*h
            f(tau, w*h*exp(-(ti - tau)^2/(2s^2)))
        end
    end
    for (i, ti) in enumerate(tout)
        lo, hi = ti - 8s, ti + 8s
        pieces((_, w) -> (w_pre[i] += w), lo, min(hi, t[1]), ti)
        for j in max(searchsortedlast(t, lo), 1):min(searchsortedfirst(t, hi) - 1, nt - 1)
            pieces(max(t[j], lo), min(t[j+1], hi), ti) do tau, w
                a = (tau - t[j])/(t[j+1] - t[j])
                W[i, j]   += w*(1 - a)
                W[i, j+1] += w*a
            end
        end
        pieces((_, w) -> (W[i, nt] += w), max(lo, t[end]), hi, ti)
        tot = w_pre[i] + sum(@view W[i, :])
        W[i, :] ./= tot
        w_pre[i] /= tot
    end
    return W, w_pre
end

"""
    irf_convolve(t, Y, fwhm; y_pre = zeros(size(Y, 2)), tout = t) -> Matrix

Each column of Y (nt, k), sampled on the (possibly non-uniform) grid t, convolved with a normalized
Gaussian instrument response of width fwhm [s], at the times tout (see irf_weights). y_pre (length k)
is the signal before t[1], e.g. the PL of the state before the pulse; tout may start before t[1].
"""
function irf_convolve(t::AbstractVector, Y::AbstractMatrix, fwhm::Real;
                      y_pre::AbstractVector = zeros(size(Y, 2)), tout::AbstractVector = t)
    W, w_pre = irf_weights(tout, t, fwhm)
    return W*Y .+ w_pre .* transpose(y_pre)
end

"""
Set the rows of Y (nt, k) after the end of a trace to NaN: from the first time after the peak of
`total` (nt), the energy-integrated signal, at which it is below f x that peak.
"""
function _cut_below_floor!(Y::AbstractMatrix, total::AbstractVector, f::Real)
    peak, i0 = findmax(total)
    k = findnext(<(f*peak), total, i0)
    k === nothing || (Y[k:end, :] .= NaN)
    return Y
end

"Bulk PL emission rate per area, n p - ni^2 integrated over x against ipl_int (N, k) -> (k)."
_pl_from_state(u::AbstractMatrix, w::Vector{Float64}, ni2::Vector{Float64}, ipl_int::AbstractMatrix) =
    ipl_int' * (w .* (u[2, :] .* u[3, :] .- ni2))

#============================================================================
Simulation manager
============================================================================#
"""
    sim_manager!(sys, bc, sim_list; u0 = nothing) -> sim_list

Takes a constructed system and bc, routes each simulation to the correct routine in sim_tree,
and stores its output.

sim_list is a vector of dictionaries; each sim_ in sim_list has the form
    sim_ = Dict("type" => String, a key of sim_tree,
                "args" => Tuple of the positional arguments of the routine AFTER (sys, bc),
                "kw"   => NamedTuple of keyword arguments of the routine)
"args" and "kw" are optional (default: none).

The equilibrium state u0 is solved once (unless given) and passed to every routine as the
starting point. NOTE: u0 must not be one of the kw arguments in sim_.

The sim_ dictionaries in sim_list are updated in place: a "results" key is added.
"""
function sim_manager!(sys::system, bc::boundaryCondition, sim_list::AbstractVector{<:AbstractDict};
                      u0::Union{Nothing,Matrix{Float64}} = nothing)
    if isnothing(u0)
        u0 = solve_equilibrium(sys, bc)
    end

    for sim_ in sim_list
        type_ = sim_["type"]
        haskey(sim_tree, type_) ||
            error("unknown simulation type '$type_'; known types: $(join(sort(collect(keys(sim_tree))), ", "))")
        args = Tuple(get(sim_, "args", ()))
        kw   = get(sim_, "kw", (;))
        haskey(kw, :u0) && error("'u0' must not be passed in sim_[\"kw\"] (sim type '$type_')")
        fun  = sim_tree[type_]
        sim_["results"] = fun(sys, bc, args...; u0 = u0, kw...)
    end
    return sim_list
end

#============================================================================
Generic routines
============================================================================#
"""
    steady_power_series(sys, bc, G_prefactor, P_x; u0 = nothing, kw...) -> NamedTuple

Calculates phi, n, p on the mesh at steady state under illumination for a series of laser powers.
G(x) = G_prefactor[i] .* P_x [cm^-3 s^-1]. Each power starts from the solution of the previous
one (sort G_prefactor ascending for the best warm starts).
kw are passed to coupled_newton_conv! (tol, maxit, maxstep, catol, verbose, warn, ...).
damp = :phi (see newton_core!): switching the light on raises n, p by many orders of magnitude.

Returns (u = (3 + nions, N, nP), ftb = (N, levels, nP), fti = (nI, levels, nP), its = (nP),
         conv = (nP) Bool: Newton converged at that power)
with ftb, fti the steady-state trap occupation.
"""
function steady_power_series(sys::system, bc::boundaryCondition, G_prefactor::AbstractVector{<:Real},
                             P_x::AbstractVector{<:Real};
                             u0::Union{Nothing,Matrix{Float64}} = nothing, damp::Symbol = :phi, kw...)
    if isnothing(u0)
        u0 = solve_equilibrium(sys, bc)
    end
    nP  = length(G_prefactor)
    conv = fill(false, nP)
    U   = zeros(size(u0, 1), sys.N, nP)     # 3 + nions rows
    FTB = zeros(size(sys.Nt)..., nP)
    FTI = zeros(size(sys.Nit)..., nP)
    its = zeros(Int, nP)
    u   = copy(u0)
    ts  = trapState(sys)

    for (i, G_pref_i) in enumerate(G_prefactor)
        its[i], conv[i] = coupled_newton_conv!(u, sys, G_pref_i .* P_x, bc; ts = ts, damp = damp, kw...)
        U[:, :, i]   .= u
        FTB[:, :, i] .= ts.ftb
        FTI[:, :, i] .= ts.fti
    end
    return (u = U, ftb = FTB, fti = FTI, its = its, conv = conv)
end

"""
Run transient! with a Gaussian generation pulse G(t) = n0 .* g(t) (g normalized to unit area,
so n0 [cm^-3] is the density generated by the whole pulse).

The adaptive time stepper could step over a short pulse, so the integration is split in two:
[0, t_split] with dtmax <= fwhm/10 to resolve the pulse, then [t_split, t_grid[end]] with the
caller's step limits (G is still the Gaussian tail there). t_split = t0 + 3 fwhm.
u and ts are overwritten with the final state. Returns the same NamedTuple as transient!.
"""
function _transient_gaussian!(u::Matrix{Float64}, ts::trapState, sys::system, n0::Vector{Float64},
                              bc::boundaryCondition, t_grid::AbstractVector{<:Real},
                              fwhm::Real, t0::Real; dtmax::Real = Inf, stop = nothing, kw...)
    t_split = t0 + 3*fwhm
    G(t)    = n0 .* gaussian_pulse(t, t0, fwhm)

    #---phase 1: through the pulse--------------------------------------------------------
    in1   = t_grid .<= t_split
    tout1 = collect(Float64, t_grid[in1])
    added = isempty(tout1) || tout1[end] < t_split            # t_split is not an output time
    added && push!(tout1, t_split)
    r1 = transient!(u, ts, sys, G, bc, tout1; dtmax = min(dtmax, fwhm/10), kw...)
    keep = added ? (1:length(tout1)-1) : (1:length(tout1))

    #---phase 2: after the pulse, from the state at t_split----------------------------------
    tout2 = collect(Float64, t_grid[.!in1]) .- t_split
    if isempty(tout2)
        return (t = collect(Float64, t_grid), u = r1.u[:, :, keep], ftb = r1.ftb[:, :, keep],
                fti = r1.fti[:, :, keep], nsteps = r1.nsteps, nrej = r1.nrej, nforced = r1.nforced, its = r1.its,
                t_stopped = Inf)
    end
    stop2 = stop === nothing ? nothing : (uu, tt) -> stop(uu, tt + t_split)    # phase-2 times are shifted
    r2 = transient!(u, ts, sys, t -> G(t + t_split), bc, tout2; dtmax = dtmax, stop = stop2, kw...)
    return (t      = collect(Float64, t_grid),
            u      = cat(r1.u[:, :, keep],   r2.u;   dims = 3),
            ftb    = cat(r1.ftb[:, :, keep], r2.ftb; dims = 3),
            fti    = cat(r1.fti[:, :, keep], r2.fti; dims = 3),
            nsteps = r1.nsteps + r2.nsteps,
            nrej   = r1.nrej + r2.nrej,
            nforced = r1.nforced + r2.nforced,
            its    = vcat(r1.its, r2.its),
            t_stopped = r2.t_stopped + t_split)
end

"""
    transient_power_series(sys, bc, G_prefactor, P_x, t_grid; u0 = nothing,
                           pulse_width = 0.0, pulse_t0 = nothing, kw...) -> NamedTuple

Calculates phi, n, p on the mesh after a laser pulse, for a series of pulse energies.

P_x is the absorption profile at the laser wavelength [cm^-1] (proportional to generation), and
n0 = G_prefactor[i] .* P_x [cm^-3] is the carrier density generated by ONE pulse
(G_prefactor = absorbed photon fluence per pulse [cm^-2]).

pulse_width [s] (FWHM):
    0       instantaneous pulse: n0 is added to n and p at t = 0 (add_pulse!)
    > 0     Gaussian pulse G(t) = n0 .* g(t) centred at pulse_t0 (default 2*pulse_width),
            g normalized to unit area. t_grid should extend past pulse_t0.

Every power starts from u0 (default: equilibrium) with the trap occupation in steady state with
u0, i.e. the state of the sample before the pulse. kw are passed to transient! (method, dt0, dtmax,
dcmax, dfmax, catol, rtol, tcrit, verbose, reuse_jacobian, ...).
stop: nothing, or i -> (u, t) -> Bool, a stop criterion for power i (see transient_trbdf2!); the
outputs after an early stop are NaN.

Returns (t = (nt), u = (3 + nions, N, nt, nP), ftb = (N, levels, nt, nP), fti = (nI, levels, nt, nP),
         nsteps = (nP), nrej = (nP), nforced = (nP): steps accepted at dtmin, see transient!,
         t_stopped = (nP): time of the early stop, Inf if none)
"""
function transient_power_series(sys::system, bc::boundaryCondition, G_prefactor::AbstractVector{<:Real},
                                P_x::AbstractVector{<:Real}, t_grid::AbstractVector{<:Real};
                                u0::Union{Nothing,Matrix{Float64}} = nothing,
                                pulse_width::Real = 0.0, pulse_t0::Union{Nothing,Real} = nothing,
                                stop = nothing, kw...)
    if isnothing(u0)
        u0 = solve_equilibrium(sys, bc)
    end
    pulse_width >= 0 || error("pulse_width must be >= 0")
    t0 = isnothing(pulse_t0) ? 2*pulse_width : pulse_t0

    # Traps start in steady state with u0
    ts0 = trapState(u0, sys)

    nt, nP = length(t_grid), length(G_prefactor)
    U   = zeros(size(u0, 1), sys.N, nt, nP)     # 3 + nions rows
    FTB = zeros(size(sys.Nt)..., nt, nP)
    FTI = zeros(size(sys.Nit)..., nt, nP)
    nsteps = zeros(Int, nP)
    nrej   = zeros(Int, nP)
    nforced = zeros(Int, nP)
    t_stopped = fill(Inf, nP)

    for (i, G_pref_i) in enumerate(G_prefactor)
        st = stop === nothing ? nothing : stop(i)        # a fresh criterion (with its own state) per power
        u  = copy(u0)                     # every power starts from the pre-pulse state
        ts = copy(ts0)
        n0 = Vector{Float64}(G_pref_i .* P_x)
        if pulse_width == 0
            add_pulse!(u, sys, n0, bc)
            G0  = zeros(sys.N)
            res = transient!(u, ts, sys, G0, bc, t_grid; stop = st, kw...)
        else
            res = _transient_gaussian!(u, ts, sys, n0, bc, t_grid, pulse_width, t0; stop = st, kw...)
        end
        U[:, :, :, i]   .= res.u
        FTB[:, :, :, i] .= res.ftb
        FTI[:, :, :, i] .= res.fti
        nsteps[i] = res.nsteps
        nrej[i]   = res.nrej
        nforced[i] = res.nforced
        t_stopped[i] = res.t_stopped
    end
    return (t = collect(Float64, t_grid), u = U, ftb = FTB, fti = FTI, nsteps = nsteps, nrej = nrej,
            nforced = nforced, t_stopped = t_stopped)
end

function steady_voltage_sweep()
end

function transient_voltage_sweep()
end

#============================================================================
Optical spectroscopy
============================================================================#
"""
    cwPL_power_series(sys, bc, G_prefactor, P_x, ipl_int; u0 = nothing, kw...) -> NamedTuple

ipl_int (N, nE) is the internal spectrum multiplied by extraction likelihood,
this can be calculated either by a full LEE calculation or through
a reciprocity relationship

    ipl(x,E) = ipl_int(x,E) * (n(x)*p(x) - ni(x)^2)
    Ipl(E) = integral(ipl(x,E)dx)

kw are passed to steady_power_series (and from there to coupled_newton!).
Returns (Ipl = (nE, nP), and the fields of steady_power_series: u, ftb, fti, its).
"""
function cwPL_power_series(sys::system, bc::boundaryCondition, G_prefactor::AbstractVector{<:Real},
                           P_x::AbstractVector{<:Real}, ipl_int::AbstractMatrix{<:Real};
                           u0::Union{Nothing,Matrix{Float64}} = nothing, kw...)
    size(ipl_int, 1) == sys.N || error("ipl_int must have size (N, nE) = ($(sys.N), nE)")
    res = steady_power_series(sys, bc, G_prefactor, P_x; u0 = u0, kw...)

    nP   = size(res.u, 3)
    Ipls = zeros(size(ipl_int, 2), nP)
    w    = trapz_weights(sys.dx)
    ni2  = sys.ni .^ 2
    for i in 1:nP
        Ipls[:, i] = _pl_from_state(@view(res.u[:, :, i]), w, ni2, ipl_int)
    end
    return merge((Ipl = Ipls,), res)
end

"""
    trPL_power_series(sys, bc, G_prefactor, P_x, ipl_int, t_stop; u0 = nothing,
                      keep_spectra = false, E = nothing, irf_width = 3e-9,
                      t_pre = 0.0, tgrid_dt0 = 1e-12, tgrid_growth = 1.05, tgrid_dtmax = Inf,
                      early_stop = nothing, early_stop_tmin = 0.0, kw...) -> NamedTuple

Calculate Ipl(t) after a laser pulse for a series of pulse energies (see transient_power_series
for G_prefactor, P_x and the pulse kw pulse_width, pulse_t0).
ipl_int (N, nE) is the internal spectrum multiplied by extraction likelihood,
this can be calculated either by a full LEE calculation or through
a reciprocity relationship

    ipl(x,E,t) = ipl_int(x,E) * (n(x,t)*p(x,t) - ni(x)^2)
    Ipl(E,t) = integral(ipl(x,E,t)dx)

t_stop [s]: the output times are generate_tgrid(t_stop; dt0 = tgrid_dt0,
            growth_rate = tgrid_growth, dt_max = tgrid_dtmax).
keep_spectra: true -> Ipl(t, E); false -> Ipl(t) integrated over E (trapezoid over the energy grid
            E (nE) if given, otherwise a plain sum over the columns of ipl_int).
irf_width [s]: FWHM of the Gaussian instrument response convolved with Ipl (0 or nothing: none).
            The signal before the pulse is the PL of u0.
t_pre [s]:  also return the signal before the pulse, from t = -t_pre (see pre_pulse_times). It is dark
            (the PL of u0) until the IRF brings in the rising edge, so take t_pre > ~3 irf_width.
            Nothing is simulated there: t = 0 stays the start of the simulation.
early_stop: nothing (off), or a fraction f of the peak, e.g. 1e-5. Ipl ends (NaN) at the first time after
            its peak where the energy-integrated, IRF-convolved PL is below f x its peak. The
            integration itself stops once the PL is below f/2 x the peak the detector sees (the
            PL averaged over the IRF width, see _pl_floor_stop) and t >= max(early_stop_tmin,
            2 irf_width). f refers to the convolved peak: a fast initial decay that the IRF
            smears out lowers it, and the simulation then goes correspondingly further down from the
            raw peak. After the stop Ipl_raw is an exponential continuation (_extrapolate_tail!),
            only there for the convolution; u, ftb, fti are NaN.
Other kw are passed to transient_power_series / transient!.

Returns (t = (nt), Ipl = (nt, nE, nP) or (nt, nP), Ipl_raw = same without the IRF and never NaN, and
         the fields of transient_power_series: u, ftb, fti, nsteps, nrej, nforced, t_stopped).
         u, ftb and fti are at the simulated times, the last ones of t: t[t .>= 0].
"""
function trPL_power_series(sys::system, bc::boundaryCondition, G_prefactor::AbstractVector{<:Real},
                           P_x::AbstractVector{<:Real}, ipl_int::AbstractMatrix{<:Real}, t_stop::Real;
                           u0::Union{Nothing,Matrix{Float64}} = nothing, keep_spectra::Bool = false,
                           E::Union{Nothing,AbstractVector{<:Real}} = nothing,
                           irf_width::Union{Nothing,Real} = 3e-9, t_pre::Real = 0.0,
                           tgrid_dt0::Real = 1e-12, tgrid_growth::Real = 1.05, tgrid_dtmax::Real = Inf,
                           early_stop::Union{Nothing,Real} = nothing, early_stop_tmin::Real = 0.0,
                           kw...)
    size(ipl_int, 1) == sys.N || error("ipl_int must have size (N, nE) = ($(sys.N), nE)")
    if isnothing(u0)
        u0 = solve_equilibrium(sys, bc)
    end

    #---energy-integrated emission coefficient (N): the PL signal, and the early-stop criterion-
    if isnothing(E)
        ipl_tot = vec(sum(ipl_int, dims = 2))
    else
        length(E) == size(ipl_int, 2) || error("E must have length nE = $(size(ipl_int, 2))")
        ipl_tot = ipl_int * trapz_weights(diff(E))
    end
    ipl = keep_spectra ? Matrix{Float64}(ipl_int) : reshape(ipl_tot, :, 1)   # (N, nE) or (N, 1)
    w      = trapz_weights(sys.dx)
    ni2    = sys.ni .^ 2

    stop = nothing
    if early_stop !== nothing && early_stop > 0
        wi = w .* ipl_tot
        pl(u) = sum(wi[j]*(u[2,j]*u[3,j] - ni2[j]) for j in eachindex(wi))
        win = (isnothing(irf_width) || irf_width <= 0) ? 0.0 : Float64(irf_width)
        tmin = max(Float64(early_stop_tmin), 2win)
        stop = i -> _pl_floor_stop(pl, 0.5*early_stop, win, tmin)   # own state per power
    end

    t_grid = generate_tgrid(t_stop; dt0 = tgrid_dt0, growth_rate = tgrid_growth, dt_max = tgrid_dtmax)
    res    = transient_power_series(sys, bc, G_prefactor, P_x, t_grid; u0 = u0, stop = stop, kw...)

    t_neg  = pre_pulse_times(t_pre, irf_width)
    tout   = vcat(t_neg, t_grid)
    n0, nt, nP = length(t_neg), length(tout), length(G_prefactor)
    k      = size(ipl, 2)
    I_pre  = max.(_pl_from_state(u0, w, ni2, ipl), 0.0)   # PL before the pulse (k): 0 in the dark, up to round-off
    w_E    = !keep_spectra ? [1.0] : isnothing(E) ? ones(k) : trapz_weights(diff(E))
    has_irf = !(isnothing(irf_width) || irf_width == 0)
    has_irf && ((W, w_pre) = irf_weights(tout, t_grid, irf_width))         # the same for every power
    Ipl_raw = zeros(nt, k, nP)
    Ipl     = zeros(nt, k, nP)
    for i in 1:nP
        @views np_ni2 = res.u[2, :, :, i] .* res.u[3, :, :, i] .- ni2   # (N, nt - n0)
        raw = np_ni2' * (w .* ipl)                                        # (nt - n0, k)
        isfinite(res.t_stopped[i]) && _extrapolate_tail!(raw, t_grid)
        Ipl_raw[1:n0, :, i] .= transpose(I_pre)
        Ipl_raw[n0+1:end, :, i] .= raw
        Ipl[:, :, i] .= has_irf ? W*raw .+ w_pre .* transpose(I_pre) : Ipl_raw[:, :, i]
        if early_stop !== nothing && early_stop > 0
            @views _cut_below_floor!(Ipl[:, :, i], Ipl[:, :, i]*w_E, early_stop)
        end
    end

    if !keep_spectra
        Ipl_raw = Ipl_raw[:, 1, :]                                        # (nt, nP)
        Ipl     = Ipl[:, 1, :]
    end
    return (t = tout, Ipl = Ipl, Ipl_raw = Ipl_raw, u = res.u, ftb = res.ftb, fti = res.fti,
            nsteps = res.nsteps, nrej = res.nrej, nforced = res.nforced, t_stopped = res.t_stopped)
end

"""
Stop criterion of trPL_power_series(early_stop = f): (u, t) -> Bool, called after every accepted
time step. The reference is the peak the DETECTOR sees: the maximum over time of the PL averaged
over a window of the IRF width (a spike much shorter than the IRF counts with its area, not its
height). With win = 0 it is the raw peak. True once PL(t) < f x that peak and t >= tmin.
Keeps the running time integral of PL (trapezoid over the accepted steps) to form the averages.
"""
function _pl_floor_stop(pl, f::Float64, win::Float64, tmin::Float64)
    ts = [0.0];  Q = [0.0]                       # t, integral of PL from 0 to t
    v_prev = Ref(NaN);  peak = Ref(0.0)
    return function (u, t)
        v = pl(u)
        dQ = isnan(v_prev[]) ? v*(t - ts[end]) : 0.5*(v + v_prev[])*(t - ts[end])
        v_prev[] = v
        push!(ts, t);  push!(Q, Q[end] + dQ)
        if win > 0
            ta = t - win                          # window [t - win, t]; before 0 the PL was ~0
            Qa = ta <= 0 ? 0.0 : begin
                j = searchsortedlast(ts, ta)
                a = (ta - ts[j])/(ts[j+1] - ts[j])
                (1 - a)*Q[j] + a*Q[j+1]
            end
            peak[] = max(peak[], (Q[end] - Qa)/win)
        else
            peak[] = max(peak[], v)
        end
        return t >= tmin && v < f*peak[]
    end
end

"""
Fill the rows of Y (nt, k) after an early stop (NaN) with an exponential continuation of each column:
the log-slope between the last finite row and the one two rows before it (a decay; a rising or
non-positive signal is held constant).
"""
function _extrapolate_tail!(Y::AbstractMatrix, t::AbstractVector)
    kv = findlast(i -> all(isfinite, @view Y[i, :]), axes(Y, 1))
    (kv === nothing || kv == size(Y, 1)) && return Y
    ka = max(kv - 2, 1)
    for c in axes(Y, 2)
        yv, ya = Y[kv, c], Y[ka, c]
        rate = (ka < kv && yv > 0 && ya > 0) ? min(log(yv/ya)/(t[kv] - t[ka]), 0.0) : 0.0
        for i in kv+1:size(Y, 1)
            Y[i, c] = yv*exp(rate*(t[i] - t[kv]))
        end
    end
    return Y
end

"""
modulated PL measurement with sine wave of varying frequency
"""
function mpl_sine(sys::system, bc::boundaryCondition, P_x::Vector{Float64},
                  A_0 :: Float64, A_sine :: Float64, freq :: Vector{Float64},
                  N_periods::Int = 1)
    #TODO: solve at steady state for amplitude A0

    #TODO: get steady state trap occupancy

    omegas = (2*pi) .* freq
    #for each frequency, solve transient for N_periods
    for (i, w) in enumerate(omegas)
        #TODO: build uniform t_grid from 0 to T_period * N_periods

        #TODO: solve transient

        #TODO: fit sine wave to get phase
    end

end

"""
repetition rate dependent pulsed PL, quasi-cw bias

Pulsed PL with varied pulse repetition rate, pulse intensity, and cw bias intensity

Nr repetition rates, Np pulse intensities, Nb bias intensities

"""
function rrdpulsedPL(sys:: system, bc::boundaryCondition, 
                    Px_pulse::AbstractVector{<:Real}, G_pref_pulse::AbstractVector{<:Real},
                    Px_bias::AbstractVector{<:Real},  G_pref_bias::AbstractVector{<:Real},
                    ipl_int::AbstractMatrix{<:Real};  t_pulse = 1e-9,
                    u0::Union{Nothing,Matrix{Float64}} = nothing, kw...)
    size(ipl_int, 1) == sys.N || error("ipl_int must have size (N, nE) = ($(sys.N), nE)")
    
    


end
#============================================================================
Admittance-based measurements
============================================================================#
function capacitance_core()
end

function CV()
end

function Cf()
end

function DLCP()
end

function DLTS()
end

#============================================================================
Transient optoelectronic measurements
============================================================================#
function transient_photovoltage()
end

function transient_photocurrent()
end

#============================================================================
Decision tree: sim "type" string -> routine.
Every routine is called as fun(sys, bc, args...; u0 = u0, kw...).
============================================================================#
const sim_tree = Dict{String,Function}(
    "steady power series"    => steady_power_series,
    "transient power series" => transient_power_series,
    "cwPL power series"      => cwPL_power_series,
    "trPL power series"      => trPL_power_series,
    "rdpPL"                  => rrdpulsedPL,
    "sine MPL"               => mpl_sine,
    # "dark JV"              => (not implemented yet: steady_voltage_sweep)
)

end #module
