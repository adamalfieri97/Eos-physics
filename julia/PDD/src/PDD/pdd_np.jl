module pdd_np

using LinearAlgebra, SparseArrays

export system, boundaryCondition, trapState, ohmic_bc, solve_equilibrium, gummel!, coupled_newton!, current, jv_sweep,
       transient!, transient_trbdf2!, update_traps!, add_pulse!, pl_flux, recycling_generation, total_charge, nions, nvars, add_ions, ion_current,
       NM_TO_CM, q, kB, eps0, ConvergenceError, coupled_newton_conv!

"""
    ConvergenceError(msg)

A solver gave up: transient! (:be or :trbdf2) could not converge a time step even at dtmin. Typed (rather than
a plain `error`) so callers can tell "this parameter set does not solve" from a bug.
"""
struct ConvergenceError <: Exception
    msg::String
end
Base.showerror(io::IO, e::ConvergenceError) = print(io, "ConvergenceError: ", e.msg)

# ---------------------------------------------------------------------------
# Units: cm, V, s, eV.  Densities in cm^-3, mobilities in cm^2/Vs,
# permittivity in F/cm, generation in cm^-3 s^-1, fluxes in cm^-2 s^-1.
#
# Unit conventions that differ from the PDF notation (see Eos_PDD_Math):
#   * kB*T [eV] is numerically the thermal voltage Ut [V], so Eg, chi, Et in eV
#     are used directly as potentials in V (w = phi + chi + Eg).
#   * D = mu*Ut [cm^2/s]. The "kT mu dn/dx" in Eqs. (5)-(6) means q*Ut*mu*dn/dx.
#   * F_c are PARTICLE fluxes [cm^-2 s^-1]; electric current is J = q (Fp - Fn).
#   * Bulk R, G are per volume [cm^-3 s^-1] and are multiplied by the box length H.
#     Interface SRH and surface recombination are per AREA [cm^-2 s^-1] and are
#     NOT multiplied by H.
#   * Mesh x is in cm. The Python side works in nm: x_cm = x_nm*NM_TO_CM.
# ---------------------------------------------------------------------------
const q         = 1.602176634e-19    # C
const kB        = 8.617333262e-5     # eV/K  (so kB*T is the thermal voltage in V)
const eps0      = 8.8541878128e-14   # F/cm
const NM_TO_CM  = 1e-7               # cm per nm

#=============================================================================
Struct types
==============================================================================#
"""
Contact boundary conditions. kindL / kindR are :dirichlet (extraction, ohmic
contact with fixed phi, n, p), :neumann (no extraction: Eq. (11), with
surface recombination and surface charge) or :schottky (phi fixed by the work function of the
contact, n and p solved for; see build_contacts, which fills these fields from W, vn, vp).

Dirichlet: phiL, nL, pL, phiR, nR, pR.
Neumann:   sigmaL, sigmaR [C/cm^2] surface charge (Q = -sigma_L/eps_1, +sigma_R/eps_N, Eq. 37),
           SnL, SpL, SnR, SpR [cm/s] surface recombination velocities,
           ntL, ptL, ntR, ptR [cm^-3] in Eq. (43) (NaN -> ni of the contact node).
Schottky:  phiL = -W (+ applied potential), nL, pL = equilibrium densities at the contact, and
           vnL, vpL (vnR, vpR) [cm/s] exchange velocities: outward fluxes vn (n - nL), vp (p - pL).
"""
Base.@kwdef mutable struct boundaryCondition
    kindL :: Symbol  = :dirichlet
    kindR :: Symbol  = :dirichlet
    #---Dirichlet-------------------------------------------------------------
    phiL  :: Float64 = 0.0
    phiR  :: Float64 = 0.0
    nL    :: Float64 = 0.0
    nR    :: Float64 = 0.0
    pL    :: Float64 = 0.0
    pR    :: Float64 = 0.0
    #---Neumann---------------------------------------------------------------
    sigmaL :: Float64 = 0.0
    sigmaR :: Float64 = 0.0
    SnL   :: Float64 = 0.0
    SpL   :: Float64 = 0.0
    SnR   :: Float64 = 0.0
    SpR   :: Float64 = 0.0
    ntL   :: Float64 = NaN
    ptL   :: Float64 = NaN
    ntR   :: Float64 = NaN
    ptR   :: Float64 = NaN
    #---Schottky--------------------------------------------------------------
    vnL   :: Float64 = 0.0
    vpL   :: Float64 = 0.0
    vnR   :: Float64 = 0.0
    vpR   :: Float64 = 0.0
end

Base.@kwdef struct system
    #---mesh and index parameters---------------------------------------
    x     :: Vector{Float64}                                      # grid points [cm]
    N     :: Int = length(x)
    dx    :: Vector{Float64} = diff(x)                            # (N-1); dx = 0 on interface links
    interfaces :: Vector{Int} = Int[]                             # index of the L node of each interface (R node = L+1)
    bulk       :: Vector{Int} = [i for i in 2:N-1 if i ∉ interfaces && (i-1) ∉ interfaces]
    T     :: Float64 = 293.0     # Temperature (K)

    #---material constants (piecewise constant within a layer)------------
    chi   :: Vector{Float64}     # electron affinity [eV]            (N)
    Eg    :: Vector{Float64}     # band gap [eV]                     (N)
    Nc    :: Vector{Float64}     # CB density of states [cm^-3]      (N)
    Nv    :: Vector{Float64}     # VB density of states [cm^-3]      (N)
    ni    :: Vector{Float64} = @. sqrt(Nc*Nv)*exp(-Eg/(2*kB*T))     #(N) intrinsic density
    mu_n  :: Vector{Float64}     # electron mobility [cm^2/Vs]       (N)
    mu_p  :: Vector{Float64}     # hole mobility                     (N)
    eps_r :: Vector{Float64}     # relative permittivity             (N)
    C     :: Vector{Float64}     # net doping Nd - Na [cm^-3]        (N)
    vth   :: Float64 = 1e7       # thermal velocity [cm/s]

    #---bulk recombination (columns = trap levels)-----------------------
    Nt    :: Matrix{Float64} = zeros(N, 1)          # trap density [cm^-3]
    Et    :: Matrix{Float64} = zeros(N, 1)          # trap energy relative to the intrinsic level Ei [eV]
    C_n   :: Matrix{Float64} = fill(1e-8, N, 1)    # electron capture rate [cm^3/s] C_n = sigma_n * v_th
    C_p   :: Matrix{Float64} = fill(1e-8, N, 1)    # hole capture rate [cm^3/s] C_p = sigma_p * v_th
    zt    :: Matrix{Float64} = zeros(N, 1)          # charge of the EMPTY bulk trap (0 acceptor-like, 1 donor-like)
    bulk_trap_charge :: Bool = true                 # include q Nt (zt - ft) in Poisson (needed for charge conservation in transients)
    k2    :: Vector{Float64} = zeros(N)             # Bimolecular rate [cm^3/s]
    k3_n  :: Vector{Float64} = zeros(N)             # Auger (electron) [cm^6/s]
    k3_p  :: Vector{Float64} = zeros(N)             # Auger (hole)     [cm^6/s]

    #---mobile ions (columns = ion species; none by default). Coupled Newton solver only.--------
    # Each species s moves by drift-diffusion (Scharfetter-Gummel with charge number ion_z[s]) and
    # is compensated by an immobile background of opposite charge with density ion_N0, so the
    # Poisson charge is  q Σ_s ion_z[s] (a_s - ion_N0[:,s]).  Ions live only on nodes with
    # ion_N0 > 0, do not cross interfaces and are blocked at both contacts (their number in each
    # connected ion region is conserved, = Σ ion_N0 H). ion_mu = 0 makes a species immobile.
    ion_z  :: Vector{Float64} = Float64[]                   # charge number (e.g. +1 halide vacancy)
    ion_N0 :: Matrix{Float64} = zeros(N, length(ion_z))     # mean ion density = background [cm^-3]
    ion_mu :: Matrix{Float64} = zeros(N, length(ion_z))     # ion mobility [cm^2/Vs]

    #---photon recycling: recycling[i,j] = probability that a photon emitted by k2 recombination in
    # box j is reabsorbed in box i (N x N, or 0 x 0 for none). Adds G_pr,i H_i = Σ_j recycling[i,j]
    # k2_j (n_j p_j - ni_j^2) H_j to both continuity equations; k2 must then be the internal
    # radiative coefficient (escaping photons = (1 - column sums) of the emission).
    recycling  :: Matrix{Float64} = zeros(0, 0)

    excitons   :: Bool = false   # not implemented in this steady-state version
    STEs       :: Bool = false   # not implemented in this steady-state version

    #---interface parameters (one row per interface)---------------------------------
    Nit   :: Matrix{Float64} = zeros(length(interfaces), 1)   # trap sheet density [cm^-2]
    Eit   :: Matrix{Float64} = zeros(length(interfaces), 1)   # trap energy BELOW vacuum level [eV]
    zit   :: Matrix{Float64} = zeros(length(interfaces), 1)   # charge of the empty trap (0 acceptor-like, 1 donor-like)
    An    :: Vector{Float64} = zeros(length(interfaces))      # Richardson constant, electrons [A cm^-2 K^-2]
    Ap    :: Vector{Float64} = zeros(length(interfaces))      # Richardson constant, holes     [A cm^-2 K^-2]

    #---thermionic velocities at interfaces [cm/s] (constant, see TE_velocities)-----
    vnL :: Vector{Float64} = TE_velocities(interfaces, chi, Eg, Nc, Nv, An, Ap, T)[1]
    vnR :: Vector{Float64} = TE_velocities(interfaces, chi, Eg, Nc, Nv, An, Ap, T)[2]
    vpL :: Vector{Float64} = TE_velocities(interfaces, chi, Eg, Nc, Nv, An, Ap, T)[3]
    vpR :: Vector{Float64} = TE_velocities(interfaces, chi, Eg, Nc, Nv, An, Ap, T)[4]

    # interface-trap capture coefficients sigma*vth [cm^3/s]. (Renamed from vnL.. so they are
    # not confused with the thermionic velocities v_n,L etc. of Eqs. (22)-(23), which are in cm/s.)
    CnL   :: Vector{Float64} = fill(1e-8, length(interfaces))
    CnR   :: Vector{Float64} = fill(1e-8, length(interfaces))
    CpL   :: Vector{Float64} = fill(1e-8, length(interfaces))
    CpR   :: Vector{Float64} = fill(1e-8, length(interfaces))
end

"""
Trap occupation: the fraction of trap states that hold an ELECTRON.
    ftb[i,m]  bulk level m at node i                    (N, levels)    same shape as sys.Nt
    fti[k,m]  interface k, level m (shared by L and R)  (nI, levels)   same shape as sys.Nit
In steady state ft is algebraic in (n, p); in a transient it is a state variable that is carried
from one time step to the next (Koopmans & Koster kinetic SRH, see `srh_kinetic`).
"""
Base.@kwdef mutable struct trapState
    ftb :: Matrix{Float64}
    fti :: Matrix{Float64}
    stage :: Bool = false    # true: ftb/fti hold the predictor ft* of an implicit TR-BDF2 stage (see srh_stage)
end
"empty traps (ft = 0)"
trapState(sys::system) = trapState(ftb = zeros(size(sys.Nt)), fti = zeros(size(sys.Nit)))
"steady-state occupation for the densities in u"
trapState(u::Matrix{Float64}, sys::system) = update_traps!(trapState(sys), u, nothing, sys, Inf)
Base.copy(ts::trapState) = trapState(ftb = copy(ts.ftb), fti = copy(ts.fti), stage = ts.stage)
function Base.copyto!(dst::trapState, src::trapState)
    copyto!(dst.ftb, src.ftb); copyto!(dst.fti, src.fti)
    return dst
end

# State vector: u is a (3 + nions) x N matrix, rows = (phi, n, p, a_1, ..., a_nions).
#   u[1,:] = phi,  u[2,:] = n,  u[3,:] = p,  u[3+s,:] = density of mobile ion species s
# Without ions (the default) u is 3 x N. At an interface phi_L = phi_R = phi_I (Eq. 26).

"number of mobile ion species"
nions(sys::system) = length(sys.ion_z)
"number of rows of the state u: (phi, n, p, ions...)"
nvars(sys::system) = 3 + nions(sys)

"""
Append the ion rows to a (phi, n, p) state: a_s = ion_N0[:,s] (uniform within each layer, charge
neutral). Returns u unchanged if it already has nvars(sys) rows.
"""
function add_ions(u::Matrix{Float64}, sys::system)
    size(u, 1) == nvars(sys) && return u
    size(u, 1) == 3 || error("add_ions: u must have 3 or $(nvars(sys)) rows")
    return vcat(u, Matrix(sys.ion_N0'))
end

"""
ion_links(sys, bc) -> BitMatrix (N-1, nions): ions of species s can cross link l (node l -> l+1).
A link is open if it is not an interface link (dx > 0), both nodes hold ions (ion_N0 > 0) with
nonzero mobility, and neither node is a Dirichlet contact (contacts block ions; the ion density
on a Dirichlet node stays at ion_N0).
"""
function ion_links(sys::system, bc::boundaryCondition)
    N = sys.N
    op = falses(N-1, nions(sys))
    for s in 1:nions(sys), l in 1:N-1
        sys.dx[l] > 0 || continue
        (l == 1 && bc.kindL == :dirichlet) && continue
        (l == N-1 && bc.kindR == :dirichlet) && continue
        op[l,s] = sys.ion_N0[l,s] > 0 && sys.ion_N0[l+1,s] > 0 && sys.ion_mu[l,s] > 0 && sys.ion_mu[l+1,s] > 0
    end
    return op
end

"""
Connected ion regions of species s among the unknown nodes lo:hi: maximal runs of nodes with
ion_N0 > 0 joined by open links. The ion number of each region is conserved.
"""
function ion_regions(sys::system, op::BitMatrix, s::Int, lo::Int, hi::Int)
    regions = UnitRange{Int}[]
    i = lo
    while i <= hi
        if sys.ion_N0[i,s] <= 0
            i += 1; continue
        end
        j = i
        while j < hi && op[j,s]; j += 1; end
        push!(regions, i:j)
        i = j + 1
    end
    return regions
end

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
#=============================================================================
Helper functions
==============================================================================#
"""
Bernoulli function B(z) = z/(exp(z)-1)
"""
function B(z::Float64)
    #TODO: approximations for fast implementation
    abs(z) < 1e-8 && return 1.0 - z/2      # series near 0 (avoids 0/0)
    return z / expm1(z)                    # large |z| is safe: z/Inf = 0, expm1(-big) = -1
end

"""
Derivative of the Bernoulli function, dB/dz = (exp(z)-1-z*exp(z))/(exp(z)-1)^2
"""
function dB(z::Float64)
    if abs(z) < 1e-2                                   # series near 0 (avoids 0/0 and cancellation)
        z2 = z*z
        return -0.5 + z*(1/6 + z2*(-1/180 + z2/5040))
    end
    return B(z) * (1.0 - B(-z)) / z                    # z -> +big: 0,  z -> -big: -1
end

"harmonic mean, used for link values of D and eps"
@inline harm(a, b) = 2a*b/(a + b)

"exp with a clamped argument (avoids Inf in the damped Newton iterations)"
@inline expc(x) = exp(clamp(x, -600.0, 600.0))

"Scharfetter-Gummel particle flux from node i to i+1 (z = Δ(band-edge potential)/Ut, sign-adjusted per carrier)"
@inline sg_flux(ci, cip1, D, h, z) = D/h * (ci*B(-z) - cip1*B(z))

"isL[i] / isR[i]: node i is the left / right node of an interface"
function interface_flags(sys::system)
    isL = falses(sys.N); isR = falses(sys.N)
    for iL in sys.interfaces
        isL[iL] = true; isR[iL+1] = true
    end
    return isL, isR
end

"""
Checks the assumptions of the discretization: dx = 0 exactly on interface links, dx > 0
elsewhere, and chi, Eg, Nc, Nv constant on every non-interface link (so that the SG
argument is just Δphi/Ut within a layer and cross-layer transport is thermionic emission).
"""
function validate_system(sys::system)
    isL, _ = interface_flags(sys)
    for j in 1:sys.N-1
        if isL[j]
            sys.dx[j] == 0 || error("interface link $j must have dx = 0")
        else
            sys.dx[j] > 0 || error("non-interface link $j must have dx > 0")
            for (nm, f) in (("chi", sys.chi), ("Eg", sys.Eg), ("Nc", sys.Nc), ("Nv", sys.Nv))
                abs(f[j+1] - f[j]) <= 1e-12*abs(f[j]) ||
                    error("$nm varies across link $j; only piecewise-constant layers are supported")
            end
        end
    end
    ni = nions(sys)
    for (nm, A) in (("ion_N0", sys.ion_N0), ("ion_mu", sys.ion_mu))
        size(A) == (sys.N, ni) || error("$nm must have size (N, nions) = ($(sys.N), $ni), got $(size(A))")
        all(a -> isfinite(a) && a >= 0, A) || error("$nm must be finite and >= 0")
    end
    all(isfinite, sys.ion_z) || error("ion_z must be finite")
    M = sys.recycling
    if !isempty(M)
        size(M) == (sys.N, sys.N) || error("recycling must have size (N, N) = ($(sys.N), $(sys.N)), got $(size(M))")
        all(a -> isfinite(a) && a >= 0, M) || error("recycling must be finite and >= 0")
        all(s -> s <= 1 + 1e-9, sum(M; dims = 1)) || error("recycling column sums must be <= 1")
    end
    return true
end

"""
Thermionic emission velocities (Eqs. 22-23) [cm/s], one entry per interface.
Assumes phi_L = phi_R (Eq. 26)
"""
function TE_velocities(interfaces, chi, Eg, Nc, Nv, An, Ap, T)
    nI  = length(interfaces)
    Ut  = kB*T
    vnL = zeros(nI); vnR = zeros(nI); vpL = zeros(nI); vpR = zeros(nI)
    for (k, iL) in enumerate(interfaces)
        iR    = iL + 1
        du    = chi[iL] - chi[iR]                          # uL - uR
        dw    = (chi[iR] + Eg[iR]) - (chi[iL] + Eg[iL])    # wR - wL
        pre_n = An[k]*T^2/q
        pre_p = Ap[k]*T^2/q
        vnL[k] = pre_n/Nc[iL]*exp(-max(0.0,  du)/Ut)
        vnR[k] = pre_n/Nc[iR]*exp(-max(0.0, -du)/Ut)
        vpL[k] = pre_p/Nv[iL]*exp(-max(0.0,  dw)/Ut)
        vpR[k] = pre_p/Nv[iR]*exp(-max(0.0, -dw)/Ut)
    end
    return vnL, vnR, vpL, vpR
end

"""
Richardson constants that give user-defined heterojunction velocities. vn, vp [cm/s] (one per
interface; NaN: thermionic, keep An, Ap) are the velocities of carriers that cross without a
barrier, i.e. from the side with the higher CBM (electrons) or the deeper VBM (holes):
    F_n = vn [n_hi - n_lo (Nc_hi/Nc_lo) exp(-ΔEc/Ut)]
The other direction follows from the band offset, so there is no net flux in equilibrium.
This is Eqs. (22)-(23) with An = q vn Nc_hi/T^2.
"""
function interface_richardson(interfaces, chi, Eg, Nc, Nv, An, Ap, vn, vp, T)
    An, Ap = copy(An), copy(Ap)
    for (k, iL) in enumerate(interfaces)
        iR = iL + 1
        for v in (vn[k], vp[k])
            isnan(v) || (isfinite(v) && v >= 0) || throw(ArgumentError("interface $k: vn, vp must be >= 0 (got $v)"))
        end
        isnan(vn[k]) || (An[k] = q*vn[k]*Nc[chi[iL] <= chi[iR] ? iL : iR]/T^2)
        isnan(vp[k]) || (Ap[k] = q*vp[k]*Nv[chi[iL] + Eg[iL] >= chi[iR] + Eg[iR] ? iL : iR]/T^2)
    end
    return An, Ap
end

#============================================================================
Recombination functions
============================================================================#
"""
Bulk recombination: SRH (several levels) + bimolecular (k2) + Auger (k3)
Per volume [cm^-3 s^-1].  n1 = ni exp(Et/Ut), p1 = ni exp(-Et/Ut), where Et is measured
from the intrinsic level Ei (so n1 p1 = ni^2 even when Nc != Nv).
Returns R and dR/dc (c = the carrier being solved) on all N nodes.
(Steady-state only; no longer called: both solvers use R_bulk_tr, which equals this for dt = Inf.)
"""
function R_bulk_ss(n, p, i::Int, sys::system, Ut::Float64)
    ni2    = sys.ni[i]^2
    np_ni2 = n*p - ni2
    R = 0.0; dRn = 0.0; dRp = 0.0

    #---Bulk SRH-------------------------------------------------------------
    for m in axes(sys.Nt, 2)
        Nt = sys.Nt[i,m]
        Nt > 0 || continue
        tau_n = 1/(sys.C_n[i,m]*Nt)
        tau_p = 1/(sys.C_p[i,m]*Nt)
        n1  = sys.ni[i]*exp( sys.Et[i,m]/Ut)
        p1  = sys.ni[i]*exp(-sys.Et[i,m]/Ut)
        den = tau_p*(n + n1) + tau_n*(p + p1)
        R   += np_ni2/den
        dRn += (p*den - np_ni2*tau_p)/den^2
        dRp += (n*den - np_ni2*tau_n)/den^2
    end

    #---k2-------------------------------------------------------------------
    R   += sys.k2[i]*np_ni2
    dRn += sys.k2[i]*p
    dRp += sys.k2[i]*n
    #---k3-------------------------------------------------------------------
    A    = sys.k3_n[i]*n + sys.k3_p[i]*p
    R   += A*np_ni2
    dRn += sys.k3_n[i]*np_ni2 + A*p
    dRp += sys.k3_p[i]*np_ni2 + A*n
    return R, dRn, dRp
end

#----------------------------------------------------------------------------
# Kinetic (transient) SRH:  Koopmans & Koster, Sol. RRL 6, 2200560 (2022), SI
#----------------------------------------------------------------------------
"""
phi_avg(x) = (1 - e^-x)/x and its derivative dphi/dx, for x = a Δt >= 0.
phi -> 1 for Δt -> 0 (frozen traps), phi -> 0 for Δt -> Inf (steady state).
"""
@inline function phi_avg(x::Float64)
    isinf(x)  && return 0.0, 0.0
    x < 1e-3  && return 1 - x/2 + x^2/6 - x^3/24, -0.5 + x/3 - x^2/8
    E = exp(-x)
    return -expm1(-x)/x, (E*(1 + x) - 1)/x^2
end

"""
Kinetic SRH for ONE trap level that exchanges carriers with K reservoirs
(K = 1: a bulk node;  K = 2: the L and R nodes of an interface, the 8-rate model).
Arguments n, p, n1, p1, Cn, Cp are K-tuples; Cn = sigma_n vth, Cp = sigma_p vth [cm^3/s].
Nt is the trap density (cm^-3 bulk, cm^-2 interface), ft_old the electron occupation at t_m.

With n, p held at their t_(m+1) values over the step, the occupation obeys
    dft/dt = b - a ft,     a = Σ_s [Cn_s (n_s + n1_s) + Cp_s (p_s + p1_s)],   b = Σ_s [Cn_s n_s + Cp_s p1_s]
which integrates exactly (r = b/a is the steady-state occupation):
    ft(t_m + τ) = r + (ft_old - r) e^(-a τ)
    fn  = ft(t_(m+1))           = r + (ft_old - r) e^(-a Δt)              (trap charge in Poisson)
    fb  = (1/Δt) ∫ ft dτ        = r + (ft_old - r) phi(a Δt)              (step-averaged occupation)
The step-averaged net capture rates (what enters the continuity equations) are
    Rn_s = Nt Cn_s [ n_s (1 - fb) - n1_s fb ]          Rp_s = Nt Cp_s [ p_s fb - p1_s (1 - fb) ]
so  Σ_s (Rn_s - Rp_s) = Nt (fn - ft_old)/Δt  exactly (charge conservation over a step).
Δt = Inf gives fb = fn = r and the usual SRH / 8-rate expressions.

Returns fb, fn, Rn, Rp (K-tuples) and the derivatives as nested tuples, [s][t] = d(.)_s/d(c_t):
    dRn_dn, dRn_dp, dRp_dn, dRp_dp,  dfn_dn[t], dfn_dp[t]
"""
function srh_kinetic(n::NTuple{K,Float64}, p::NTuple{K,Float64}, n1::NTuple{K,Float64}, p1::NTuple{K,Float64},
                     Cn::NTuple{K,Float64}, Cp::NTuple{K,Float64}, Nt::Float64, ft_old::Float64, dt::Float64) where K
    a0 = 0.0; b = 0.0
    for s in 1:K
        a0 += Cn[s]*(n[s] + n1[s]) + Cp[s]*(p[s] + p1[s])
        b  += Cn[s]*n[s] + Cp[s]*p1[s]
    end
    # `a` is assigned once: a variable that is reassigned (a += ...) AND captured by the ntuple
    # closures below gets boxed (Core.Box), which made every result ::Any and allocated ~170
    # times per node per Newton iteration (4-5x slower Jacobian assembly)
    a  = a0
    r  = b/a
    ph, dph = phi_avg(a*dt)
    dphdt   = isinf(dt) ? 0.0 : dph*dt                 # d phi / d a
    E       = isinf(dt) ? 0.0 : exp(-a*dt)
    Edt     = isinf(dt) ? 0.0 : E*dt                   # -d E / d a
    df0     = ft_old - r
    fb = r + df0*ph
    fn = r + df0*E

    #---d r/dc_t, then d fb/dc_t and d fn/dc_t (da/dn_t = Cn_t, da/dp_t = Cp_t)------------
    dr_dn = ntuple(t ->  Cn[t]*(1 - r)/a, K)
    dr_dp = ntuple(t -> -Cp[t]*r/a,       K)
    dfb_dn = ntuple(t -> (1 - ph)*dr_dn[t] + df0*dphdt*Cn[t], K)
    dfb_dp = ntuple(t -> (1 - ph)*dr_dp[t] + df0*dphdt*Cp[t], K)
    dfn_dn = ntuple(t -> (1 - E)*dr_dn[t] - df0*Edt*Cn[t], K)
    dfn_dp = ntuple(t -> (1 - E)*dr_dp[t] - df0*Edt*Cp[t], K)
    return _srh_rates(n, p, n1, p1, Cn, Cp, Nt, fb, fn, dfb_dn, dfb_dp, dfn_dn, dfn_dp)
end

"""
Capture rates of one trap level for a given occupation fb (used in the continuity rows) and fn
(trap charge), with their derivatives d fb/dc_t, d fn/dc_t. Shared by srh_kinetic and srh_stage.
"""
function _srh_rates(n::NTuple{K,Float64}, p::NTuple{K,Float64}, n1::NTuple{K,Float64}, p1::NTuple{K,Float64},
                    Cn::NTuple{K,Float64}, Cp::NTuple{K,Float64}, Nt::Float64, fb::Float64, fn::Float64,
                    dfb_dn, dfb_dp, dfn_dn, dfn_dp) where K
    Rn = ntuple(s -> Nt*Cn[s]*(n[s] - (n[s] + n1[s])*fb), K)
    Rp = ntuple(s -> Nt*Cp[s]*((p[s] + p1[s])*fb - p1[s]), K)
    dRn_dn = ntuple(s -> ntuple(t -> Nt*Cn[s]*((s == t ? 1 - fb : 0.0) - (n[s] + n1[s])*dfb_dn[t]), K), K)
    dRn_dp = ntuple(s -> ntuple(t -> -Nt*Cn[s]*(n[s] + n1[s])*dfb_dp[t], K), K)
    dRp_dp = ntuple(s -> ntuple(t -> Nt*Cp[s]*((s == t ? fb : 0.0) + (p[s] + p1[s])*dfb_dp[t]), K), K)
    dRp_dn = ntuple(s -> ntuple(t ->  Nt*Cp[s]*(p[s] + p1[s])*dfb_dn[t], K), K)

    return (fb = fb, fn = fn, Rn = Rn, Rp = Rp, dRn_dn = dRn_dn, dRn_dp = dRn_dp,
            dRp_dn = dRp_dn, dRp_dp = dRp_dp, dfn_dn = dfn_dn, dfn_dp = dfn_dp)
end

"""
One trap level over ONE implicit stage of TR-BDF2. Same arguments and return value as srh_kinetic,
with ft_old replaced by the stage predictor ft_star and dt by the stage step dte.
Every implicit stage of TR-BDF2 has the form  ft = ft_star + dte (b - a ft)  with a, b at the stage
densities (a, b as in srh_kinetic), so
    fn = (ft_star + dte b)/(1 + dte a)
is the occupation at the stage time. It is used both in the rates (fb = fn: the rates are
instantaneous, as the method needs) and in the trap charge. As in srh_kinetic,
Σ_s (Rn_s - Rp_s) = Nt (fn - ft_star)/dte exactly, so carriers + traps conserve charge in every stage.
dte = Inf is steady state (fn = b/a); dte = 0 gives the rates at the occupation ft_star (the explicit
right-hand side used by transient_trbdf2!).
"""
function srh_stage(n::NTuple{K,Float64}, p::NTuple{K,Float64}, n1::NTuple{K,Float64}, p1::NTuple{K,Float64},
                   Cn::NTuple{K,Float64}, Cp::NTuple{K,Float64}, Nt::Float64, ft_star::Float64, dte::Float64) where K
    a = 0.0; b = 0.0
    for s in 1:K
        a += Cn[s]*(n[s] + n1[s]) + Cp[s]*(p[s] + p1[s])
        b += Cn[s]*n[s] + Cp[s]*p1[s]
    end
    fn, kap = isinf(dte) ? (b/a, 1/a) : ((ft_star + dte*b)/(1 + dte*a), dte/(1 + dte*a))
    dfn_dn = ntuple(t ->  kap*Cn[t]*(1 - fn), K)
    dfn_dp = ntuple(t -> -kap*Cp[t]*fn,       K)
    return _srh_rates(n, p, n1, p1, Cn, Cp, Nt, fn, fn, dfn_dn, dfn_dp, dfn_dn, dfn_dp)
end

"""
Kinetics of one trap level: srh_stage if ts holds a TR-BDF2 stage predictor (ts.stage), otherwise the
exponential update srh_kinetic (backward-Euler transients and steady state). fo is read from ts.
"""
@inline trap_kinetics(n, p, n1, p1, Cn, Cp, Nt, ts, fo, dt) =
    (ts !== nothing && ts.stage) ? srh_stage(n, p, n1, p1, Cn, Cp, Nt, fo, dt) :
                                   srh_kinetic(n, p, n1, p1, Cn, Cp, Nt, fo, dt)

"n1, p1 of bulk level m at node i (Et measured from Ei)"
@inline bulk_n1p1(sys::system, i::Int, m::Int, Ut::Float64) =
    (sys.ni[i]*exp(sys.Et[i,m]/Ut), sys.ni[i]*exp(-sys.Et[i,m]/Ut))

"""
Bulk recombination with kinetic SRH, per volume [cm^-3 s^-1], at node i.
ts = trap occupation at t_m (`nothing` allowed for dt = Inf, i.e. steady state).
In a transient the electron and hole SRH rates differ (trap filling), so both are returned:
    Rn, Rp, dRn/dn, dRn/dp, dRp/dn, dRp/dp
k2 and k3 are instantaneous and identical for both carriers.
"""
function R_bulk_tr(n, p, i::Int, sys::system, Ut::Float64, ts, dt::Float64)
    Rn = 0.0; Rp = 0.0; dRn_dn = 0.0; dRn_dp = 0.0; dRp_dn = 0.0; dRp_dp = 0.0

    #---Bulk SRH, kinetic--------------------------------------------------------------------
    for m in axes(sys.Nt, 2)
        Nt = sys.Nt[i,m]
        Nt > 0 || continue
        n1, p1 = bulk_n1p1(sys, i, m, Ut)
        fo = ts === nothing ? 0.0 : ts.ftb[i,m]
        r  = trap_kinetics((n,), (p,), (n1,), (p1,), (sys.C_n[i,m],), (sys.C_p[i,m],), Nt, ts, fo, dt)
        Rn += r.Rn[1];  Rp += r.Rp[1]
        dRn_dn += r.dRn_dn[1][1];  dRn_dp += r.dRn_dp[1][1]
        dRp_dn += r.dRp_dn[1][1];  dRp_dp += r.dRp_dp[1][1]
    end

    #---k2, k3-------------------------------------------------------------------------------
    np_ni2 = n*p - sys.ni[i]^2
    A   = sys.k2[i] + sys.k3_n[i]*n + sys.k3_p[i]*p
    Rd  = A*np_ni2
    dn  = sys.k3_n[i]*np_ni2 + A*p
    dp  = sys.k3_p[i]*np_ni2 + A*n
    return Rn + Rd, Rp + Rd, dRn_dn + dn, dRn_dp + dp, dRp_dn + dn, dRp_dp + dp
end

"""
Bulk recombination of `carrier` on all N nodes and its derivative w.r.t. that carrier.
dt = Inf (default) is steady state; for finite dt, ts holds the occupation at t_m.
"""
function R_bulk_vec(u::Matrix{Float64}, sys::system, carrier::Symbol; ts = nothing, dt::Float64 = Inf)
    Ut = kB*sys.T
    R = zeros(sys.N); dR = zeros(sys.N)
    for i in 1:sys.N
        Rn, Rp, dRn_dn, _, _, dRp_dp = R_bulk_tr(u[2,i], u[3,i], i, sys, Ut, ts, dt)
        R[i], dR[i] = carrier == :n ? (Rn, dRn_dn) : (Rp, dRp_dp)
    end
    return R, dR
end

"""
Bulk trap charge density  rho_t = Σ_m Nt (zt - fn)  [cm^-3]  at node i and its derivatives with
respect to n_i and p_i. fn is the occupation at t_(m+1) (steady state for dt = Inf).
"""
function rho_trap_bulk_np(n, p, i::Int, sys::system, Ut::Float64, ts, dt::Float64)
    rho = 0.0; drho_dn = 0.0; drho_dp = 0.0
    sys.bulk_trap_charge || return rho, drho_dn, drho_dp
    for m in axes(sys.Nt, 2)
        Nt = sys.Nt[i,m]
        Nt > 0 || continue
        n1, p1 = bulk_n1p1(sys, i, m, Ut)
        fo = ts === nothing ? 0.0 : ts.ftb[i,m]
        r  = trap_kinetics((n,), (p,), (n1,), (p1,), (sys.C_n[i,m],), (sys.C_p[i,m],), Nt, ts, fo, dt)
        rho     += Nt*(sys.zt[i,m] - r.fn)
        drho_dn -= Nt*r.dfn_dn[1]
        drho_dp -= Nt*r.dfn_dp[1]
    end
    return rho, drho_dn, drho_dp
end

"""
Bulk trap charge for the Gummel Poisson solve: rho_t and d rho_t/dphi_i, with n = n0 exp(Δphi/Ut),
p = p0 exp(-Δphi/Ut) at the trial potential (dn/dphi = n/Ut, dp/dphi = -p/Ut).
"""
function rho_trap_bulk(n, p, i::Int, sys::system, Ut::Float64, ts, dt::Float64)
    rho, drho_dn, drho_dp = rho_trap_bulk_np(n, p, i, sys, Ut, ts, dt)
    return rho, (drho_dn*n - drho_dp*p)/Ut
end

"""
Surface recombination (Eqs. 43-44), per area [cm^-2 s^-1]
Written as  R = Sp Sn (np - ni^2) / (Sn (n + nt) + Sp (p + pt))  which is Eq. (43) multiplied
through by Sp*Sn, so S -> 0 is handled without dividing by zero.
"""
function R_surface(n, p, ni2, nt, pt, Sp, Sn)
    Dn = Sn*(n + nt) + Sp*(p + pt)
    Dn > 0 || return 0.0, 0.0, 0.0
    X   = n*p - ni2
    R   = Sp*Sn*X/Dn
    dRn = Sp*Sn*(p*Dn - X*Sn)/Dn^2
    dRp = Sp*Sn*(n*Dn - X*Sp)/Dn^2
    return R, dRn, dRp
end

"""
Outward particle fluxes [cm^-2 s^-1] at the left (:L) or right (:R) contact and their derivatives:
surface recombination (Neumann, the same for both carriers) or exchange with the contact (Schottky).
Zero at a Dirichlet contact, whose node is not an unknown.
"""
function contact_flux(u, sys::system, bc::boundaryCondition, side::Symbol)
    i, kind = side == :L ? (1, bc.kindL) : (sys.N, bc.kindR)
    n, p = u[2,i], u[3,i]
    if kind == :neumann
        Sn, Sp, nt, pt = side == :L ? (bc.SnL, bc.SpL, bc.ntL, bc.ptL) : (bc.SnR, bc.SpR, bc.ntR, bc.ptR)
        isnan(nt) && (nt = sys.ni[i])
        isnan(pt) && (pt = sys.ni[i])
        R, dRn, dRp = R_surface(n, p, sys.ni[i]^2, nt, pt, Sp, Sn)
        return (n = R, p = R, dn_dn = dRn, dn_dp = dRp, dp_dn = dRn, dp_dp = dRp)
    elseif kind == :schottky
        vn, vp, n0, p0 = side == :L ? (bc.vnL, bc.vpL, bc.nL, bc.pL) : (bc.vnR, bc.vpR, bc.nR, bc.pR)
        return (n = vn*(n - n0), p = vp*(p - p0), dn_dn = vn, dn_dp = 0.0, dp_dn = 0.0, dp_dp = vp)
    end
    return (n = 0.0, p = 0.0, dn_dn = 0.0, dn_dp = 0.0, dp_dn = 0.0, dp_dp = 0.0)
end

"contact_flux of one carrier and its derivative w.r.t. that carrier"
function contact_flux(u, sys::system, bc::boundaryCondition, side::Symbol, carrier::Symbol)
    f = contact_flux(u, sys, bc, side)
    return carrier == :n ? (f.n, f.dn_dn) : (f.p, f.dp_dp)
end

"""
Interface SRH: 8-rate model (Koopmans & Koster)
Each trap level captures from / emits to both nodes (L, R) of an interface.
Units: Nit [cm^-2], Cn = sigma_n*vth, Cp = sigma_p*vth [cm^3/s], so all rates
a,b,c,d below are per unit area [cm^-2 s^-1].
    a = Cn n  Nit     b = Cp p  Nit     (capture)
    c = Cn n1 Nit     d = Cp p1 Nit     (emission)
    ft = (aL + aR + dL + dR) / (sum of all 8)
Arguments n, p, n1, p1, Cn, Cp are 2-tuples (L, R).
(Steady state. The kinetic generalisation used by the Gummel solvers is srh_kinetic with K = 2.)
"""
function R_interface_srh(n, p, n1, p1, Cn, Cp, Nit)
    a  = ntuple(s -> Cn[s]*Nit*n[s],  2)
    b  = ntuple(s -> Cp[s]*Nit*p[s],  2)
    c  = ntuple(s -> Cn[s]*Nit*n1[s], 2)
    d  = ntuple(s -> Cp[s]*Nit*p1[s], 2)
    ap = ntuple(s -> Cn[s]*Nit, 2)               # da/dn
    bp = ntuple(s -> Cp[s]*Nit, 2)               # db/dp

    A  = a[1] + a[2] + d[1] + d[2]               # numerator of ft
    S  = A + b[1] + b[2] + c[1] + c[2]           # sum of all 8 rates
    Bc = S - A                                   # numerator of 1 - ft
    ft = A/S

    Rn = ntuple(s -> a[s] - (a[s] + c[s])*ft, 2)       # net electron recombination
    Rp = ntuple(s -> (b[s] + d[s])*ft - d[s], 2)       # net hole recombination

    #---derivatives of ft---------------------------------------------------
    dft_dn = ntuple(t ->  ap[t]*Bc/S^2, 2)
    dft_dp = ntuple(t -> -A*bp[t]/S^2,  2)

    #---2x2 blocks, row = node being balanced, col = node differentiated----
    dRn_dn = [(s == t ? ap[s]*(1 - ft) : 0.0) - (a[s] + c[s])*dft_dn[t] for s in 1:2, t in 1:2]
    dRp_dp = [(s == t ? bp[s]*ft       : 0.0) + (b[s] + d[s])*dft_dp[t] for s in 1:2, t in 1:2]
    dRn_dp = [-(a[s] + c[s])*dft_dp[t] for s in 1:2, t in 1:2]    # for a coupled Newton later
    dRp_dn = [ (b[s] + d[s])*dft_dn[t] for s in 1:2, t in 1:2]

    return (ft = ft, Rn = Rn, Rp = Rp, dRn_dn = dRn_dn, dRp_dp = dRp_dp,
            dRn_dp = dRn_dp, dRp_dn = dRp_dn, dft_dn = dft_dn, dft_dp = dft_dp)
end

"""
n1, p1 on both sides of interface k for trap level m.
Eit is the trap energy below the vacuum level [eV] (same convention as chi), so
    n1 = Nc exp(-(Eit - chi)/Ut),   p1 = Nv exp(-(chi + Eg - Eit)/Ut)
(valid for Nc != Nv; n1 p1 = ni^2 on each side).
"""
function interface_n1p1(sys::system, k::Int, m::Int, Ut::Float64)
    iL = sys.interfaces[k]
    n1 = ntuple(s -> sys.Nc[iL+s-1]*exp(-(sys.Eit[k,m] - sys.chi[iL+s-1])/Ut), 2)
    p1 = ntuple(s -> sys.Nv[iL+s-1]*exp(-(sys.chi[iL+s-1] + sys.Eg[iL+s-1] - sys.Eit[k,m])/Ut), 2)
    return n1, p1
end

"kinetic 8-rate interface SRH for interface k, level m, at densities n, p (2-tuples L, R)"
function interface_kinetic(n, p, sys::system, k::Int, m::Int, Ut::Float64, ts, dt::Float64)
    n1, p1 = interface_n1p1(sys, k, m, Ut)
    fo = ts === nothing ? 0.0 : ts.fti[k,m]
    return trap_kinetics(n, p, n1, p1, (sys.CnL[k], sys.CnR[k]), (sys.CpL[k], sys.CpR[k]), sys.Nit[k,m], ts, fo, dt)
end

"""
Interface SRH on the whole grid for one carrier (:n or :p). Per-area quantities.
Returns R (N), and the Jacobian pieces of R with respect to that carrier:
    dRd[i]   dR_i/dc_i          (N)
    dRu[iL]  dR_L/dc_R          (N-1, indexed by link L -> R)
    dRl[iL]  dR_R/dc_L          (N-1)
dt = Inf (default) is steady state; for finite dt, ts holds the occupation at t_m (kinetic model).
"""
function recomb_interface_vec(u::Matrix{Float64}, sys::system, carrier::Symbol; ts = nothing, dt::Float64 = Inf)
    Ut  = kB*sys.T
    R   = zeros(sys.N)
    dRd = zeros(sys.N); dRu = zeros(sys.N-1); dRl = zeros(sys.N-1)

    for (k, iL) in enumerate(sys.interfaces)
        iR = iL + 1
        n  = (u[2,iL], u[2,iR]);  p = (u[3,iL], u[3,iR])

        for m in axes(sys.Nit, 2)
            sys.Nit[k,m] > 0 || continue
            r = interface_kinetic(n, p, sys, k, m, Ut, ts, dt)

            Rc, J = carrier == :n ? (r.Rn, r.dRn_dn) : (r.Rp, r.dRp_dp)
            R[iL]   += Rc[1];     R[iR]   += Rc[2]
            dRd[iL] += J[1][1];   dRd[iR] += J[2][2]
            dRu[iL] += J[1][2];   dRl[iL] += J[2][1]
        end
    end
    return R, dRd, dRu, dRl
end

"""
Interface trap charge for Poisson. A trap with charge zit when empty has charge
zit - 1 when filled (zit = 0: acceptor-like, 1: donor-like). Sheet charge
    sigma = q*Nit*(zit - ft)   [C/cm^2]
n, p are evaluated at the trial potential phi_I (shared by L and R). One entry per interface:
    sig[k]  = sigma,   dsig[k] = dsigma/dphi_I
ft is the occupation at t_(m+1) of the kinetic model (steady state for dt = Inf).
"""
function Q_interface_vec(phi::Vector{Float64}, u::Matrix{Float64}, sys::system; ts = nothing, dt::Float64 = Inf)
    Ut = kB*sys.T
    nI = length(sys.interfaces)
    sig = zeros(nI); dsig = zeros(nI)

    for (k, iL) in enumerate(sys.interfaces)
        iR = iL + 1
        dphi = (phi[iL] - u[1,iL], phi[iR] - u[1,iR])
        n  = ntuple(s -> u[2,iL+s-1]*expc( dphi[s]/Ut), 2)
        p  = ntuple(s -> u[3,iL+s-1]*expc(-dphi[s]/Ut), 2)

        for m in axes(sys.Nit, 2)
            Nit = sys.Nit[k,m]
            Nit > 0 || continue
            r = interface_kinetic(n, p, sys, k, m, Ut, ts, dt)

            dft = sum(s -> (r.dfn_dn[s]*n[s] - r.dfn_dp[s]*p[s])/Ut, 1:2)   # dft/dphi_I
            sig[k]  += q*Nit*(sys.zit[k,m] - r.fn)
            dsig[k] -= q*Nit*dft
        end
    end
    return sig, dsig
end

"""
Trap occupation at t_(m+1) from the converged densities u (Koopmans & Koster exponential update):
    ft <- r + (ft_old - r) exp(-a Δt)
ts is overwritten; ts_old holds the occupation at t_m (it may be the same object as ts, or `nothing`
for dt = Inf, which gives the steady-state occupation). Returns ts.
"""
function update_traps!(ts::trapState, u::Matrix{Float64}, ts_old, sys::system, dt::Float64)
    Ut = kB*sys.T
    for m in axes(sys.Nt, 2), i in 1:sys.N
        Nt = sys.Nt[i,m]
        if Nt > 0
            n1, p1 = bulk_n1p1(sys, i, m, Ut)
            fo = ts_old === nothing ? 0.0 : ts_old.ftb[i,m]
            ts.ftb[i,m] = trap_kinetics((u[2,i],), (u[3,i],), (n1,), (p1,), (sys.C_n[i,m],),
                                        (sys.C_p[i,m],), Nt, ts_old, fo, dt).fn
        else
            ts.ftb[i,m] = 0.0
        end
    end
    for (k, iL) in enumerate(sys.interfaces), m in axes(sys.Nit, 2)
        if sys.Nit[k,m] > 0
            n = (u[2,iL], u[2,iL+1]);  p = (u[3,iL], u[3,iL+1])
            ts.fti[k,m] = interface_kinetic(n, p, sys, k, m, Ut, ts_old, dt).fn
        else
            ts.fti[k,m] = 0.0
        end
    end
    return ts
end

"""
Link coefficients. On link j (node j -> j+1) the particle flux is
        F_j = a_j c_j - b_j c_{j+1}
In a layer (Eq. 16):   a = D/h B(-z), b = D/h B(z),  z = ±Δphi/Ut  (+ electrons, - holes),
                       D = harm(mu_j, mu_j+1)*Ut.
On an interface link:  a = v_L, b = v_R (thermionic emission, Eqs. 22-23).
"""
function link_coeffs(u::Matrix{Float64}, sys::system, carrier::Symbol)
    Ut = kB*sys.T
    N  = sys.N
    a = zeros(N-1); b = zeros(N-1)
    mu = carrier == :n ? sys.mu_n : sys.mu_p
    s  = carrier == :n ? 1.0 : -1.0
    isL, _ = interface_flags(sys)
    for j in 1:N-1
        isL[j] && continue
        D = harm(mu[j], mu[j+1])*Ut
        z = s*(u[1,j+1] - u[1,j])/Ut
        a[j] = D/sys.dx[j]*B(-z)
        b[j] = D/sys.dx[j]*B(z)
    end
    for (k, iL) in enumerate(sys.interfaces)
        a[iL], b[iL] = carrier == :n ? (sys.vnL[k], sys.vnR[k]) : (sys.vpL[k], sys.vpR[k])
    end
    return a, b
end

#============================================================================
Boundary condition helpers
============================================================================#
"Field boundary values Q_L, Q_R [V/cm] from the surface charges (Eq. 37)."
contact_Q(bc::boundaryCondition, sys::system) =
    (-bc.sigmaL/(eps0*sys.eps_r[1]), bc.sigmaR/(eps0*sys.eps_r[end]))

"""
Ohmic (Dirichlet) contacts with local charge neutrality at each end. VL, VR are the applied
potentials [V] added to the contact potentials. Use VL = VR = 0 for equilibrium.
"""
function ohmic_bc(sys::system; VL::Float64 = 0.0, VR::Float64 = 0.0)
    Ut = kB*sys.T
    function contact(i)
        C = sys.C[i]; ni = sys.ni[i]
        n = C > 0 ? (C + sqrt(C^2 + 4ni^2))/2 : ni^2/((-C + sqrt(C^2 + 4ni^2))/2)
        p = ni^2/n
        return Ut*log(n/sys.Nc[i]) - sys.chi[i], n, p      # from n = Nc exp((phi+chi)/Ut)
    end
    phL, nL, pL = contact(1)
    phR, nR, pR = contact(sys.N)
    return boundaryCondition(kindL = :dirichlet, kindR = :dirichlet,
                             phiL = phL + VL, nL = nL, pL = pL,
                             phiR = phR + VR, nR = nR, pR = pR)
end

function apply_dirichlet!(u, sys::system, bc::boundaryCondition)
    if bc.kindL == :dirichlet
        u[1,1] = bc.phiL;  u[2,1] = bc.nL;  u[3,1] = bc.pL
    end
    if bc.kindR == :dirichlet
        u[1,end] = bc.phiR;  u[2,end] = bc.nR;  u[3,end] = bc.pR
    end
    bc.kindL == :schottky && (u[1,1]   = bc.phiL)           # n, p are unknowns there
    bc.kindR == :schottky && (u[1,end] = bc.phiR)
    return u
end

"Outward thermionic emission velocities (vn, vp) [cm/s] at node i for the Richardson constant A."
thermionic_velocity(sys::system, i::Int; A = 120.17) = (A*sys.T^2/(q*sys.Nc[i]), A*sys.T^2/(q*sys.Nv[i]))

const BC_KINDS = (:dirichlet, :neumann, :schottky)
const SCHOTTKY_KEYS = ("W_", "vn", "vp", "Nt", "sigma_n", "sigma_p")      # + side, L or R

"""
    build_contacts(sys, bc; vth = (sys.vth, sys.vth)) -> (sys, boundaryCondition)

Boundary conditions from a dict: 'kind_L', 'kind_R' ('Ohmic' (default) | 'Neumann' | 'Schottky'),
'VL', 'VR' [V] (applied potentials), and any boundaryCondition field (SnL, ...), which overrides
the default. 'Dirichlet' is the old name of 'Ohmic'. Ohmic values default to ohmic_bc. Values that are `nothing` are not set.

Schottky (e.g. ITO with a self-assembled monolayer), here for side L:
    W_L                     work function below the vacuum level [eV], the dipole of the layer included.
                            phi = -W + VL;  hole barrier phi_Bp = chi + Eg - W;
                            n0 = Nc exp(-(W - chi)/Ut),  p0 = Nv exp(-phi_Bp/Ut)
    vnL, vpL                exchange velocities [cm/s] in Jn = vn (n - n0), Jp = vp (p - p0)
                            (default: vn = 0, electrons blocked; vp thermionic, A T^2/(q Nv))
    NtL, sigma_nL, sigma_pL traps at the contact, at the intrinsic level: sheet density [cm^-2]
                            (default 0) and capture cross sections [cm^2] (default 1e-15);
                            Cn = sigma_n vth, with vth = (left, right) of the outermost layers

A sheet of Nt traps at the contact is the same as a bulk level of density Nt/H on the end node (H: its
half cell), since rates enter the continuity equations as R H. So the traps are added to `sys` as one
more bulk level, and all of the kinetic SRH (trap filling in transients) applies to them. Their
charge has no effect: it sits on the plane where phi is fixed.

The other side must be Neumann: then no net current flows in steady state, i.e. open circuit. With
two contacts, open circuit would need a solve for the voltage.
"""
function build_contacts(sys::system, bc::AbstractDict; vth = (sys.vth, sys.vth))
    bc  = Dict{String, Any}(string(k) => v for (k, v) in bc if v !== nothing)
    V   = (Float64(pop!(bc, "VL", 0.0)), Float64(pop!(bc, "VR", 0.0)))
    kinds = map(("L", "R")) do s
        a, b = pop!(bc, "kind_$s", nothing), pop!(bc, "kind$s", nothing)
        k = Symbol(lowercase(string(something(a, b, "ohmic"))))
        k == :ohmic && (k = :dirichlet)              # what it is for the solver
        k in BC_KINDS || throw(ArgumentError("unknown boundary condition kind '$k' (use Ohmic, Neumann or Schottky)"))
        k
    end
    :schottky in kinds && !(:neumann in kinds) &&
        throw(ArgumentError("a Schottky contact needs a Neumann surface on the other side"))

    ohm    = ohmic_bc(sys; VL = V[1], VR = V[2])
    fields = Dict{Symbol, Any}(f => getfield(ohm, f) for f in fieldnames(boundaryCondition))
    fields[:kindL], fields[:kindR] = kinds
    Ut = kB*sys.T
    for (j, s, i) in ((1, "L", 1), (2, "R", sys.N))
        given = Dict(k => Float64(pop!(bc, k*s)) for k in SCHOTTKY_KEYS if haskey(bc, k*s))
        if kinds[j] != :schottky
            isempty(given) || throw(ArgumentError("$(join(sort(collect(keys(given))) .* s, ", ")): only for a Schottky contact"))
            continue
        end
        haskey(given, "W_") || throw(ArgumentError("a Schottky contact needs its work function W_$s [eV]"))
        for (k, v) in given
            isfinite(v) && v >= 0 || throw(ArgumentError("$k$s must be finite and >= 0 (got $v)"))
        end
        W = given["W_"]
        fields[Symbol("phi", s)] = V[j] - W
        fields[Symbol("n", s)]   = sys.Nc[i]*exp(-(W - sys.chi[i])/Ut)
        fields[Symbol("p", s)]   = sys.Nv[i]*exp(-(sys.chi[i] + sys.Eg[i] - W)/Ut)
        fields[Symbol("vn", s)]  = get(given, "vn", 0.0)
        fields[Symbol("vp", s)]  = get(given, "vp", thermionic_velocity(sys, i)[2])
        if get(given, "Nt", 0.0) > 0
            H = (i == 1 ? sys.dx[1] : sys.dx[end])/2
            level(v) = (c = zeros(sys.N); c[i] = v; c)
            sys = _with(sys; Nt  = hcat(sys.Nt, level(given["Nt"]/H)), Et = hcat(sys.Et, zeros(sys.N)),
                        C_n = hcat(sys.C_n, level(get(given, "sigma_n", 1e-15)*vth[j])),
                        C_p = hcat(sys.C_p, level(get(given, "sigma_p", 1e-15)*vth[j])),
                        zt  = hcat(sys.zt, zeros(sys.N)))
        end
    end
    for (k, v) in bc
        haskey(fields, Symbol(k)) || throw(ArgumentError("unknown boundary condition key '$k'"))
        fields[Symbol(k)] = Float64(v)
    end
    return sys, boundaryCondition(; fields...)
end

"copy of sys with some fields replaced"
_with(sys::system; kw...) = system(; merge(NamedTuple(f => getfield(sys, f) for f in fieldnames(system)), values(kw))...)

#============================================================================
FUNCTIONS FOR THE COUPLED NEWTON SOLVE (steady state, dt = Inf, and transient time steps)
============================================================================#
"""
Interface SRH and interface-trap charge for the coupled (phi, n, p) Newton solve.

Per interface k (nodes iL, iR = iL+1). Rates are per area [cm^-2 s^-1] (NOT multiplied by H);
charge is a sheet charge [C/cm^2], added directly to the Poisson row of phi_I.
ft is the kinetic occupation of srh_kinetic (K = 2): the step-averaged fb in the rates, the end-of-step
fn in the charge. dt = Inf (default) is steady state, where both reduce to the 8-rate ft; for finite dt
ts holds the occupation at t_m. ft depends only on (nL, nR, pL, pR) (n1, p1 do not depend on phi), so
there are no phi-derivatives.

Returns a NamedTuple:
  Rn, Rp                         (N)       net electron / hole capture on each node (0 off-interface)
  dRn_dn, dRn_dp, dRp_dn, dRp_dp (nI,2,2)  [k, s, t] = dR_{s}/dc_{t},  s = node balanced, t = node
                                           differentiated, 1 = L, 2 = R
  sig                            (nI)      sheet charge  q Nit (zit - ft), summed over levels
  dsig_dn, dsig_dp               (nI,2)    [k, t] = dsig/dc_t
Usage in the assembly (electron row of node iL, k-th interface):
  f_n[iL]  -= Rn[iL];  df_n[iL]/dn_iR -= dRn_dn[k,1,2];  df_n[iL]/dp_iL -= dRn_dp[k,1,1]; ...
  f_v[I]   += sig[k];  df_v[I]/dn_iL  += dsig_dn[k,1];   df_v[I]/dp_iR += dsig_dp[k,2]; ...
"""
function interface_SSCN(u::Matrix{Float64}, sys::system, Ut::Float64; ts = nothing, dt::Float64 = Inf)
    N  = sys.N
    nI = length(sys.interfaces)
    Rn = zeros(N);  Rp = zeros(N)
    dRn_dn = zeros(nI, 2, 2);  dRn_dp = zeros(nI, 2, 2)
    dRp_dn = zeros(nI, 2, 2);  dRp_dp = zeros(nI, 2, 2)
    sig = zeros(nI);  dsig_dn = zeros(nI, 2);  dsig_dp = zeros(nI, 2)

    for (k, iL) in enumerate(sys.interfaces)
        iR = iL + 1
        n  = (u[2,iL], u[2,iR]);  p = (u[3,iL], u[3,iR])

        for m in axes(sys.Nit, 2)
            Nit = sys.Nit[k,m]
            Nit > 0 || continue
            r = interface_kinetic(n, p, sys, k, m, Ut, ts, dt)

            #---recombination (step-averaged)-------------------------------------
            Rn[iL] += r.Rn[1];  Rn[iR] += r.Rn[2]
            Rp[iL] += r.Rp[1];  Rp[iR] += r.Rp[2]
            for s in 1:2, t in 1:2
                dRn_dn[k,s,t] += r.dRn_dn[s][t];  dRn_dp[k,s,t] += r.dRn_dp[s][t]
                dRp_dn[k,s,t] += r.dRp_dn[s][t];  dRp_dp[k,s,t] += r.dRp_dp[s][t]
            end

            #---trap charge at t_(m+1): sigma = q Nit (zit - fn)--------------------
            sig[k] += q*Nit*(sys.zit[k,m] - r.fn)
            for t in 1:2
                dsig_dn[k,t] -= q*Nit*r.dfn_dn[t]
                dsig_dp[k,t] -= q*Nit*r.dfn_dp[t]
            end
        end
    end
    return (Rn = Rn, Rp = Rp, dRn_dn = dRn_dn, dRn_dp = dRn_dp, dRp_dn = dRp_dn, dRp_dp = dRp_dp,
            sig = sig, dsig_dn = dsig_dn, dsig_dp = dsig_dp)
end

"""recombination in the coupled Newton framework (steady state for dt = Inf, one time step otherwise)
blk: bulk, volumetric [cm^-3 s^-1] (N each). Kinetic SRH + k2 + k3; electron and hole rates differ
     while traps fill or empty:
        Rn, Rp, dRn_dn, dRn_dp, dRp_dn, dRp_dp
     and the bulk trap charge at t_(m+1) [cm^-3] (zero if !sys.bulk_trap_charge):
        rt, drt_dn, drt_dp
itf: interface SRH + trap charge, per area (see interface_SSCN)
srf: outward carrier fluxes at the contacts, srf.L and srf.R (see contact_flux)
ts:  trap occupation at t_m (unused for dt = Inf)
"""
function recombination_SSCN(u::Matrix{Float64}, sys::system, bc::boundaryCondition, Ut::Float64;
                            ts = nothing, dt::Float64 = Inf)
    N = sys.N
    Rn = zeros(N); Rp = zeros(N); dRn_dn = zeros(N); dRn_dp = zeros(N); dRp_dn = zeros(N); dRp_dp = zeros(N)
    rt = zeros(N); drt_dn = zeros(N); drt_dp = zeros(N)
    #---bulk recombination and trap charge------------------------------------------------
    for i in 1:N
        Rn[i], Rp[i], dRn_dn[i], dRn_dp[i], dRp_dn[i], dRp_dp[i] = R_bulk_tr(u[2,i], u[3,i], i, sys, Ut, ts, dt)
        rt[i], drt_dn[i], drt_dp[i] = rho_trap_bulk_np(u[2,i], u[3,i], i, sys, Ut, ts, dt)
    end
    blk = (Rn = Rn, Rp = Rp, dRn_dn = dRn_dn, dRn_dp = dRn_dp, dRp_dn = dRp_dn, dRp_dp = dRp_dp,
           rt = rt, drt_dn = drt_dn, drt_dp = drt_dp)
    #---interface recombination---------------------------------------------------------
    itf = interface_SSCN(u, sys, Ut; ts = ts, dt = dt)
    #---surface recombination (Neumann) or exchange with the contact (Schottky)------------
    srf = (L = contact_flux(u, sys, bc, :L), R = contact_flux(u, sys, bc, :R))

    return blk, itf, srf
end

"""
Particle flux in +x on every link l (node l -> l+1) and its derivatives.
Bulk links, Scharfetter-Gummel, eq. (16):
    electrons  z = (u_(l+1) - u_l)/Ut,  u = phi + chi
    holes      z = -(w_(l+1) - w_l)/Ut, w = phi + chi + Eg
Interface links (h = 0), thermionic emission, eq. (22)-(23):  F = v_L c_L - v_R c_R
Returns F, dF/dc_l, dF/dc_(l+1), dF/dphi_(l+1)   (dF/dphi_l = -dF/dphi_(l+1))
"""
function flux_SSCN(u::Matrix{Float64}, sys::system, carrier::Symbol, Ut::Float64)
    N = sys.N
    row, s = carrier == :n ? (2, 1.0) : (3, -1.0)
    off = carrier == :n ? sys.chi  : sys.chi .+ sys.Eg
    mu  = carrier == :n ? sys.mu_n : sys.mu_p
    F = zeros(N-1); dF_dcl = zeros(N-1); dF_dcr = zeros(N-1); dF_dphi = zeros(N-1)

    #---bulk links: SG------------------------------------------------------------------
    for l in 1:N-1
        h = sys.dx[l]
        h > 0 || continue                               # interface link, below
        z  = s*(u[1,l+1] + off[l+1] - u[1,l] - off[l])/Ut
        Dh = harm(mu[l], mu[l+1])*Ut/h
        cl, cr = u[row,l], u[row,l+1]
        Bp, Bm = B(z), B(-z)
        F[l]       = Dh*(cl*Bm - cr*Bp)
        dF_dcl[l]  =  Dh*Bm
        dF_dcr[l]  = -Dh*Bp
        dF_dphi[l] = -Dh*(cl*dB(-z) + cr*dB(z))*s/Ut   # dF/dz * dz/dphi_(l+1)
    end
    #---interface links: TE (phi_L = phi_R, so v_L, v_R are constant)-------------------
    for (k, iL) in enumerate(sys.interfaces)
        vL, vR = carrier == :n ? (sys.vnL[k], sys.vnR[k]) : (sys.vpL[k], sys.vpR[k])
        F[iL]      = vL*u[row,iL] - vR*u[row,iL+1]
        dF_dcl[iL] =  vL
        dF_dcr[iL] = -vR
    end
    return F, dF_dcl, dF_dcr, dF_dphi
end

"""
Particle flux of mobile ion species s in +x on every link l (node l -> l+1), Scharfetter-Gummel
with the potential energy of a charge z q:  z_l = -ion_z[s] (phi_(l+1) - phi_l)/Ut  (z = +1 behaves
like a hole, without the band offsets), D = harm(mu_l, mu_(l+1)) Ut. Closed links (see ion_links:
interfaces, contacts, nodes without ions) carry no flux.
Returns F, dF/da_l, dF/da_(l+1), dF/dphi_(l+1)   (dF/dphi_l = -dF/dphi_(l+1))
"""
function flux_ion(u::Matrix{Float64}, sys::system, op::BitMatrix, s::Int, Ut::Float64)
    N   = sys.N
    row = 3 + s
    sg  = -sys.ion_z[s]
    F = zeros(N-1); dF_dcl = zeros(N-1); dF_dcr = zeros(N-1); dF_dphi = zeros(N-1)
    for l in 1:N-1
        op[l,s] || continue
        z  = sg*(u[1,l+1] - u[1,l])/Ut
        Dh = harm(sys.ion_mu[l,s], sys.ion_mu[l+1,s])*Ut/sys.dx[l]
        cl, cr = u[row,l], u[row,l+1]
        Bp, Bm = B(z), B(-z)
        F[l]       = Dh*(cl*Bm - cr*Bp)
        dF_dcl[l]  =  Dh*Bm
        dF_dcr[l]  = -Dh*Bp
        dF_dphi[l] = -Dh*(cl*dB(-z) + cr*dB(z))*sg/Ut
    end
    return F, dF_dcl, dF_dcr, dF_dphi
end

"""
Forming F and J

F is of length 3*N' where N' is sys.N - # of dirichlet boundary conditions (in 0,1,2) and form phi_i, n_i, p_i
J is 3N' x 3N' (sparse). It is 3x3 block tridiagonal except for the interface Poisson rows:
    row phi_L : eq. (26), both half-cells + sigma (touches L-1, L, R, R+1)
    row phi_R : phi_R - phi_L = 0
    
Transient (finite dt): backward Euler, Eq. (47) with every term at t_(m+1). Each continuity row gets
-H (c - c_old)/dt and -H/dt on its diagonal; traps follow the kinetic SRH model (srh_kinetic), with
step-averaged rates in the continuity rows and the t_(m+1) trap charge in the Poisson rows. ts is the
occupation at t_m and u_old the state at t_m. ft is eliminated (it is explicit in the local n, p), so
the unknowns stay (phi, n, p); the cross terms dRn/dp, dRp/dn and the trap-charge derivatives are
included.

If both sides have Neumann boundary conditions, phi is only defined up to a constant, so phi_L is held to its equilibrium value
  * steady state: The continuity row with the largest scaled diagonal |J_rr| c_r is replaced
  * transient: Rn != Rp, Poisson row at node 1 is replaced

Mobile ions (nions(sys) > 0): each node has 3 + nions unknowns (phi, n, p, a_1, ...). Row 3+s is the
ion continuity  F_(i-1/2) - F_(i+1/2) - H (a - a_old)/dt = 0  (no generation / recombination), with
zero flux on closed links (interfaces, contacts). The Poisson row gets + q H Σ_s z_s (a_s - N0_s).
On a node without ions (ion_N0 = 0) the row is simply a_s = 0.
In steady state the ion rows of a connected region sum to zero (blocking boundaries), so the row
of its first node is replaced by ion conservation  Σ_(i in region) H_i (a_i - N0_i) = 0.
In a transient no replacement is needed: backward Euler conserves the ion number exactly.

rhs_only = true (with a finite dt, e.g. 0): the time terms and the Neumann gauge row are left out, so the
continuity / ion rows of F are the spatial right-hand side H dc/dt (used by transient_trbdf2!).
"""
function form_FJ!(u::Matrix{Float64}, sys::system, G::Vector{Float64}, bc::boundaryCondition, Ut::Float64;
                  ts = nothing, dt::Float64 = Inf, u_old = nothing, rhs_only::Bool = false)
    F, Ir, Jc, V, M, rr = assemble_FJ(u, sys, G, bc, Ut; ts = ts, dt = dt, u_old = u_old, rhs_only = rhs_only)
    return F, sparse(Ir, Jc, V, M, M), rr
end

"""
    assemble_FJ(u, sys, G, bc, Ut; ts, dt, u_old, rhs_only, want_J = true) -> (F, Ir, Jc, V, M, rr)

The work of form_FJ!: F and the Jacobian as triplets (rows Ir, columns Jc, values V; duplicates are
summed), M unknowns, rr the replaced rows. newton_core! factors the triplets directly (banded LU, see
factor_triplets) without building a SparseMatrixCSC. want_J = false skips the Jacobian entries (F only,
for Newton iterations that reuse an earlier factorization); a steady-state solve with Neumann
contacts on both sides needs the diagonal for its gauge row, so it always assembles J.
"""
function assemble_FJ(u::Matrix{Float64}, sys::system, G::Vector{Float64}, bc::boundaryCondition, Ut::Float64;
                     ts = nothing, dt::Float64 = Inf, u_old = nothing, rhs_only::Bool = false,
                     want_J::Bool = true, ws = nothing)
    transient = isfinite(dt)
    transient && !rhs_only && u_old === nothing && error("form_FJ!: u_old is required for a finite dt")
    N   = sys.N
    nI  = nions(sys)
    nv  = 3 + nI
    size(u, 1) == nv || error("form_FJ!: u must have $nv rows (phi, n, p, $nI ion species), got $(size(u, 1))")
    lo  = bc.kindL == :dirichlet ? 2 : 1
    hi  = bc.kindR == :dirichlet ? N-1 : N
    M   = nv*(hi - lo + 1)
    F   = zeros(M)
    Ir  = ws === nothing ? Int[] : empty!(ws.Ir); Jc = ws === nothing ? Int[] : empty!(ws.Jc)
    V   = ws === nothing ? Float64[] : empty!(ws.V)
    collect_J = want_J || !(transient || rhs_only)      # steady gauge row (below) reads the diagonal
    collect_J && (sizehint!(Ir, 13M); sizehint!(Jc, 13M); sizehint!(V, 13M))

    idx(i, v) = nv*(i - lo) + v                         # v = 1 phi, 2 n, 3 p, 3+s ion s
    function add!(i, vi, j, vj, val)                    # d f_(vi,i) / d u_(vj,j)
        collect_J || return
        lo <= j <= hi || return                          # Dirichlet node: not an unknown
        push!(Ir, idx(i, vi)); push!(Jc, idx(j, vj)); push!(V, val)
    end


    QL, QR = contact_Q(bc, sys)
    #---box lengths, link permittivities------------------------------------------------------------------
    h   = [0.0; sys.dx; 0.0]
    H   = [(h[i] + h[i+1])/2 for i in 1:N]
    el  = [eps0*harm(sys.eps_r[l], sys.eps_r[l+1]) for l in 1:N-1]
    isR = falses(N); isR[sys.interfaces .+ 1] .= true
    pinned(i) = (i == 1 && bc.kindL == :schottky) || (i == N && bc.kindR == :schottky)

    #---calculate recombination, recombination derivatives, and contributions to trapped charge-----------
    blk, itf, srf = recombination_SSCN(u, sys, bc, Ut; ts = ts, dt = dt)

    #---photon recycling: Gpr_i H_i = Σ_j M_ij k2_j (n_j p_j - ni_j^2) H_j. J holds only the local
    #   part (j = i); newton_core! adds the non-local part (RecyclingLU, or matrix-free in
    #   recycling_solve), which keeps J banded
    pr  = !isempty(sys.recycling)
    Gpr = pr ? sys.recycling*[sys.k2[j]*(u[2,j]*u[3,j] - sys.ni[j]^2)*H[j] for j in 1:N] : nothing

    #---fluxes and derivatives on links (SG in bulk, TE at interfaces)------------------------------------
    Fn, dFn_l, dFn_r, dFn_phi = flux_SSCN(u, sys, :n, Ut)
    Fp, dFp_l, dFp_r, dFp_phi = flux_SSCN(u, sys, :p, Ut)

    for i in lo:hi
        k = idx(i, 0)

        #---fv_i: eps+(phi+ - phi)/h - eps-(phi - phi-)/h- + q(p - n + C + rt)H = 0, eq. (12)
        #   rt = bulk trap charge Σ Nt (zt - fn); at R nodes, everything goes to row phi_L, eq. (26)
        ip = isR[i] ? i - 1 : i
        if !pinned(i)
            fv = q*(u[3,i] - u[2,i] + sys.C[i] + blk.rt[i])*H[i]
            add!(ip,1, i,2, q*H[i]*(blk.drt_dn[i] - 1.0));  add!(ip,1, i,3, q*H[i]*(1.0 + blk.drt_dp[i]))
            for s in 1:nI                                   # mobile ions + their immobile background
                fv += q*sys.ion_z[s]*(u[3+s,i] - sys.ion_N0[i,s])*H[i]
                add!(ip,1, i,3+s, q*sys.ion_z[s]*H[i])
            end
            if i > 1 && h[i] > 0                            # link i-1 -> i
                e = el[i-1]/h[i]
                fv -= e*(u[1,i] - u[1,i-1])
                add!(ip,1, i,1, -e);  add!(ip,1, i-1,1, e)
            end
            if i < N && h[i+1] > 0                          # link i -> i+1
                e = el[i]/h[i+1]
                fv += e*(u[1,i+1] - u[1,i])
                add!(ip,1, i,1, -e);  add!(ip,1, i+1,1, e)
            end
            i == 1 && (fv -= eps0*sys.eps_r[1]*QL)        # Neumann, eq. (33)
            i == N && (fv += eps0*sys.eps_r[N]*QR)        # Neumann, eq. (34)
            F[idx(ip,1)] += fv
        end

        if isR[i]                                       # phi_R - phi_L = 0
            F[k+1] = u[1,i] - u[1,i-1]
            add!(i,1, i,1, 1.0);  add!(i,1, i-1,1, -1.0)
        end
        pinned(i) && (F[k+1] = 0.0; add!(i,1, i,1, 1.0))      # Schottky: apply_dirichlet! has set phi

        #---fn_i, fp_i: F_(i-1/2) - F_(i+1/2) + (G - R - (c - c_old)/dt)H - R_int = 0, eq. (17), (24)-(25), (47)
        cf = i == 1 ? srf.L : srf.R                       # outward fluxes, used at i = 1 and N only
        for (v, Fc, dF_l, dF_r, dF_phi, Rint, Rb, dR_dn, dR_dp, Jc_, dJ_dn, dJ_dp) in
                ((2, Fn, dFn_l, dFn_r, dFn_phi, itf.Rn, blk.Rn, blk.dRn_dn, blk.dRn_dp, cf.n, cf.dn_dn, cf.dn_dp),
                 (3, Fp, dFp_l, dFp_r, dFp_phi, itf.Rp, blk.Rp, blk.dRp_dn, blk.dRp_dp, cf.p, cf.dp_dn, cf.dp_dp))
            f = (G[i] - Rb[i])*H[i] - Rint[i]
            add!(i,v, i,2, -dR_dn[i]*H[i]);  add!(i,v, i,3, -dR_dp[i]*H[i])
            if pr
                f += Gpr[i]
                c  = sys.recycling[i,i]*sys.k2[i]*H[i]
                add!(i,v, i,2, c*u[3,i]);  add!(i,v, i,3, c*u[2,i])
            end
            if transient && !rhs_only
                f -= H[i]*(u[v,i] - u_old[v,i])/dt
                add!(i,v, i,v, -H[i]/dt)
            end

            if i > 1                                    # inflow on link i-1
                l = i - 1
                f += Fc[l]
                add!(i,v, i-1,v, dF_l[l]);    add!(i,v, i,v, dF_r[l])
                add!(i,v, i,1,   dF_phi[l]);  add!(i,v, i-1,1, -dF_phi[l])
            else                                        # F(0) = -(outward flux), eq. (38)-(39)
                f -= Jc_
                add!(i,v, i,2, -dJ_dn);   add!(i,v, i,3, -dJ_dp)
            end
            if i < N                                    # outflow on link i
                l = i
                f -= Fc[l]
                add!(i,v, i,v, -dF_l[l]);     add!(i,v, i+1,v, -dF_r[l])
                add!(i,v, i+1,1, -dF_phi[l]); add!(i,v, i,1, dF_phi[l])
            else                                        # F(L) = +(outward flux), eq. (40)
                f -= Jc_
                add!(i,v, i,2, -dJ_dn);   add!(i,v, i,3, -dJ_dp)
            end
            F[k+v] = f
        end
    end

    #---interface SRH derivatives and trap charge (2x2 blocks, row s = node balanced)---
    for (k, iL) in enumerate(sys.interfaces)
        F[idx(iL,1)] += itf.sig[k]
        for t in 1:2
            j = iL + t - 1
            add!(iL,1, j,2, itf.dsig_dn[k,t]);  add!(iL,1, j,3, itf.dsig_dp[k,t])
            for s in 1:2
                i = iL + s - 1
                add!(i,2, j,2, -itf.dRn_dn[k,s,t]);  add!(i,2, j,3, -itf.dRn_dp[k,s,t])
                add!(i,3, j,2, -itf.dRp_dn[k,s,t]);  add!(i,3, j,3, -itf.dRp_dp[k,s,t])
            end
        end
    end

    #---mobile ions: continuity rows 3+s---------------------------------------------------
    rr = Int[]; rI = Int[]; rJ = Int[]; rV = Float64[]          # replaced rows and their new entries
    if nI > 0
        op = ion_links(sys, bc)
        for s in 1:nI
            v = 3 + s
            Fa, dFa_l, dFa_r, dFa_phi = flux_ion(u, sys, op, s, Ut)
            for i in lo:hi
                if sys.ion_N0[i,s] <= 0                         # no ions here: a = 0
                    F[idx(i,v)] = u[v,i]
                    add!(i,v, i,v, 1.0)
                    continue
                end
                f = 0.0
                if transient && !rhs_only
                    f -= H[i]*(u[v,i] - u_old[v,i])/dt
                    add!(i,v, i,v, -H[i]/dt)
                end
                if i > 1 && op[i-1,s]                           # inflow on link i-1
                    l = i - 1
                    f += Fa[l]
                    add!(i,v, i-1,v, dFa_l[l]);    add!(i,v, i,v, dFa_r[l])
                    add!(i,v, i,1,   dFa_phi[l]);  add!(i,v, i-1,1, -dFa_phi[l])
                end
                if i < N && op[i,s]                             # outflow on link i
                    l = i
                    f -= Fa[l]
                    add!(i,v, i,v, -dFa_l[l]);     add!(i,v, i+1,v, -dFa_r[l])
                    add!(i,v, i+1,1, -dFa_phi[l]); add!(i,v, i,1, dFa_phi[l])
                end
                F[idx(i,v)] = f
            end
            #---steady state: ion number of each region fixed (replaces its first row)------
            transient && continue
            for r in ion_regions(sys, op, s, lo, hi)
                g = idx(first(r), v)
                push!(rr, g)
                F[g] = sum(H[i]*(u[v,i] - sys.ion_N0[i,s]) for i in r)
                for i in r
                    push!(rI, g); push!(rJ, idx(i,v)); push!(rV, H[i])
                end
            end
        end
    end

    #---gauge for Neumann on both sides: replace one row by delta phi_1 = 0-------------
    #   steady state: the largest continuity row; transient: the Poisson row of node 1 (see docstring)
    if bc.kindL == :neumann && bc.kindR == :neumann && !rhs_only
        if transient
            g = idx(1,1)
        else
            dg = zeros(M)
            for (r, c, val) in zip(Ir, Jc, V)
                r == c && (dg[r] += val)
            end
            g = idx(1,3); best = 0.0
            for i in lo:hi, v in 2:3
                w = abs(dg[idx(i,v)])*u[v,i]
                w > best && (best = w; g = idx(i,v))
            end
        end
        F[g] = 0.0
        push!(rr, g); push!(rI, g); push!(rJ, idx(1,1)); push!(rV, 1.0)
    end

    isempty(rr) && return F, Ir, Jc, V, M, rr   # (Ir, Jc, V never rebound: add! closure stays type-stable)
    drop = falses(M); drop[rr] .= true
    if ws !== nothing                                      # filter in place
        m = 0
        @inbounds for k in eachindex(Ir)
            drop[Ir[k]] && continue
            m += 1; Ir[m] = Ir[k]; Jc[m] = Jc[k]; V[m] = V[k]
        end
        resize!(Ir, m); resize!(Jc, m); resize!(V, m)
        append!(Ir, rI); append!(Jc, rJ); append!(V, rV)
        return F, Ir, Jc, V, M, rr
    end
    keep = .!drop[Ir]
    return F, [Ir[keep]; rI], [Jc[keep]; rJ], [V[keep]; rV], M, rr
end

#=============================================================================
Linear solves of the Newton step
=============================================================================#
"""
LU factors of a banded matrix (LAPACK gbtrf). Without ions or a steady-state gauge row the
Jacobian is block tridiagonal (3x3 blocks; the interface Poisson rows reach one node further), so
its bandwidth is ~5-8 whatever N is, and a banded LU costs O(N) with no symbolic analysis. For the
small meshes of synthetic-data runs it is 10-100x faster than UMFPACK.
"""
struct BandLU
    AB   :: Matrix{Float64}
    ipiv :: Vector{Int}
    kl   :: Int
    ku   :: Int
    n    :: Int
    rs   :: Vector{Float64}     # row scaling: AB holds the factors of Diagonal(rs)*A
end
function Base.:\(f::BandLU, b::AbstractVector{<:Real})
    x = f.rs .* b
    LAPACK.gbtrs!('N', f.kl, f.ku, f.n, f.AB, f.ipiv, x)
    return x
end

"Banded LU is used when kl + ku <= BAND_MAX (otherwise sparse LU, e.g. the dense ion-conservation rows)."
const BAND_MAX = 64

"""
    factor_triplets(Ir, Jc, V, M, Sm, ws = nothing) -> BandLU, sparse LU, or nothing (singular)

LU of the M x M matrix with entries V at (Ir, Jc) (duplicates summed) and its columns scaled by Sm,
i.e. of J*Diagonal(Sm). Banded when the bandwidth allows it (BAND_MAX), sparse (UMFPACK) otherwise.
Returns nothing if the matrix is singular, so the caller can treat it as a failed Newton step.

The rows are scaled to a largest entry of 1 first (UMFPACK does this itself). Partial pivoting
compares entries of different rows, and the Poisson and continuity rows differ by many orders of
magnitude: unscaled, it picks the pivots by unit, and with minority densities of 1e-40 to 1e5 cm^-3
in the column scaling the updates of phi, n, p were round-off (Newton stalled or ran away).
"""
function factor_triplets(Ir::Vector{Int}, Jc::Vector{Int}, V::Vector{Float64}, M::Int, Sm::AbstractVector{Float64},
                         ws = nothing)
    kl = 0; ku = 0
    @inbounds for k in eachindex(Ir)
        d = Ir[k] - Jc[k]
        d > kl && (kl = d)
        -d > ku && (ku = -d)
    end
    try
        if kl + ku <= BAND_MAX
            # LAPACK band storage, kl extra rows for the fill-in
            AB = ws === nothing ? zeros(2kl + ku + 1, M) : buf!(ws, :AB, 2kl + ku + 1, M)
            @inbounds for k in eachindex(Ir)
                j = Jc[k]
                AB[kl + ku + 1 + Ir[k] - j, j] += V[k]*Sm[j]
            end
            d  = kl + ku + 1                            # row of the diagonal in AB
            rs = zeros(M)
            @inbounds for j in 1:M, i in max(1, j-ku):min(M, j+kl)
                rs[i] = max(rs[i], abs(AB[d + i - j, j]))
            end
            @inbounds for i in 1:M
                rs[i] == 0 && return nothing            # empty row
                rs[i] = 1/rs[i]
            end
            @inbounds for j in 1:M, i in max(1, j-ku):min(M, j+kl)
                AB[d + i - j, j] *= rs[i]
            end
            _, ipiv = LAPACK.gbtrf!(kl, ku, M, AB)      # in place (AB not rebound: no boxed capture)
            @inbounds for i in 1:M
                AB[d, i] == 0 && return nothing         # exactly singular U
            end
            return BandLU(AB, ipiv, kl, ku, M, rs)
        end
        return lu(sparse(Ir, Jc, V .* view(Sm, Jc), M, M))
    catch e
        (e isa SingularException || e isa LAPACKException) && return nothing
        rethrow()
    end
end

"""
Factorization kept between Newton iterations (and between the two stages of a TR-BDF2 step, whose
iteration matrices are the same: gamma = 2 - sqrt(2) makes the trapezoid and BDF2 stage steps
equal). newton_core! with `jac = JacCache()` reuses `fac` while it is `valid` (simplified Newton):
only F is assembled. A slow or diverging iteration invalidates it and the next one refactors.
`fac` factors J*Diagonal(Sm) with Sm the column scaling at factorization time.

It also owns the large work arrays of a factorization, so that they are not allocated each time
(garbage collection took about a third of a threaded run). `fac` points into AB, Z and cap: a new
factorization overwrites the old one, so a cache belongs to one solve and must not be shared
between threads.
"""
mutable struct JacCache
    fac   :: Any
    Sm    :: Vector{Float64}
    valid :: Bool
    nfac  :: Int          # factorizations done (statistics)
    #---work arrays: triplets, band storage, A^-1 U, capacitance matrix---------------------
    Ir    :: Vector{Int}
    Jc    :: Vector{Int}
    V     :: Vector{Float64}
    AB    :: Matrix{Float64}
    Z     :: Matrix{Float64}
    cap   :: Matrix{Float64}
    #---recycling matrix without its diagonal, and what it was made from--------------------
    Mo    :: Matrix{Float64}
    Mo_src   :: Any              # sys.recycling
    Mo_nodes :: Vector{Int}
end
JacCache() = JacCache(nothing, Float64[], false, 0, Int[], Int[], Float64[], zeros(0,0), zeros(0,0), zeros(0,0),
                      zeros(0,0), nothing, Int[])

"The m x n work array `f` of a cache, zeroed; allocated only when its size changes."
function buf!(ws::JacCache, f::Symbol, m::Int, n::Int)
    A = getfield(ws, f)::Matrix{Float64}
    size(A) == (m, n) || (A = Matrix{Float64}(undef, m, n); setfield!(ws, f, A))
    return fill!(A, 0.0)
end

"""
The non-local part B of the recycling Jacobian in the scaled variables of the Newton step, as data:
row n or p of unknown node act[k] gets Σ_l Mo[k,l] w_l (y_n,l + y_p,l), with Mo = recycling without
its diagonal, w = k2 H n p, and rn, rp the row numbers of n, p. Rows in rr were replaced by
assemble_FJ and get nothing (keep_n, keep_p). `act`: recycling_nodes(sys, nodes).
"""
function recycling_coupling(u::Matrix{Float64}, sys::system, nodes, act::Vector{Int}, rr, nv::Int, ws = nothing)
    H   = box_lengths(sys)
    ia  = nodes[act]
    if ws !== nothing && ws.Mo_src === sys.recycling && ws.Mo_nodes == ia
        Mo = ws.Mo
    else
        Mo = sys.recycling[ia, ia];  for k in eachindex(ia); Mo[k,k] = 0.0; end
        ws === nothing || (ws.Mo = Mo; ws.Mo_src = sys.recycling; ws.Mo_nodes = collect(Int, ia))
    end
    w   = [sys.k2[i]*H[i]*u[2,i]*u[3,i] for i in ia]
    rn  = [nv*(k - 1) + 2 for k in act];  rp = rn .+ 1
    keep_n = .!in.(rn, Ref(Set(rr)));  keep_p = .!in.(rp, Ref(Set(rr)))
    return (; Mo, w, rn, rp, keep_n, keep_p)
end

"Positions in `nodes` (the unknown nodes) that emit and take part in photon recycling."
recycling_nodes(sys::system, nodes) = [k for (k, i) in enumerate(nodes) if sys.k2[i] > 0 &&
    (any(!iszero, view(sys.recycling, :, i)) || any(!iszero, view(sys.recycling, i, :)))]

"""
LU factors of A + B, A banded and B the non-local recycling part. B = U S has the rank m of the
number of recycling nodes ((S y)_l = y_n,l + y_p,l), so by the Woodbury identity
(A + B)^-1 b = y - Z (I + S Z)^-1 S y, with y = A^-1 b and Z = A^-1 U. Exact, and it can be kept by a
JacCache like the factors of A. Costs O(N m^2 + m^3): for the small meshes of synthetic-data runs
much less than the GMRES solves of recycling_solve; used up to m = RECYCLING_LU_MAX.
"""
struct RecyclingLU
    fac :: BandLU
    Z   :: Matrix{Float64}
    cap :: LU{Float64, Matrix{Float64}, Vector{Int}}
    rn  :: Vector{Int}
    rp  :: Vector{Int}
end
const RECYCLING_LU_MAX = 200

"RecyclingLU of A + B from the factors of A, or nothing if it is singular."
function RecyclingLU(fac::BandLU, c, ws = nothing)
    m = length(c.w)
    U = ws === nothing ? zeros(fac.n, m) : buf!(ws, :Z, fac.n, m)
    @inbounds for l in 1:m, k in 1:m
        t = c.Mo[k,l]*c.w[l]
        c.keep_n[k] && (U[c.rn[k], l] = t)
        c.keep_p[k] && (U[c.rp[k], l] = t)
    end
    @inbounds for l in 1:m, i in 1:fac.n; U[i,l] *= fac.rs[i]; end
    Z   = LAPACK.gbtrs!('N', fac.kl, fac.ku, fac.n, fac.AB, fac.ipiv, U)     # A^-1 U, in place
    C   = ws === nothing ? zeros(m, m) : buf!(ws, :cap, m, m)
    @inbounds for l in 1:m, k in 1:m; C[k,l] = Z[c.rn[k],l] + Z[c.rp[k],l] + (k == l); end
    cap = lu!(C; check = false)
    issuccess(cap) || return nothing
    return RecyclingLU(fac, Z, cap, c.rn, c.rp)
end
function Base.:\(f::RecyclingLU, b::AbstractVector{<:Real})
    y = f.fac \ b
    return mul!(y, f.Z, f.cap \ (y[f.rn] .+ y[f.rp]), -1.0, 1.0)
end

"""
Solve (A + B) y = b, A = J*Diagonal(Sm) (sparse, from form_FJ!: local part of photon recycling only),
B = the non-local part of the recycling Jacobian in the same scaled variables (recycling_coupling).
For large meshes, or when A is not banded; otherwise see RecyclingLU.
Right-preconditioned restarted GMRES with the LU of A: B is a contraction-like, smoothing operator
(column sums of the recycling matrix < 1), so a few iterations suffice.
"""
function recycling_solve(A, b::Vector{Float64}, u::Matrix{Float64}, sys::system, nodes, rr, nv::Int;
                         rtol = 1e-10, m = 40, maxrestart = 10)
    fac = lu(A)
    x0  = fac \ b
    act = recycling_nodes(sys, nodes)
    isempty(act) && return x0
    (; Mo, w, rn, rp, keep_n, keep_p) = recycling_coupling(u, sys, nodes, act, rr, nv)
    function Bmul(y)                            # B y
        z = zeros(length(y))
        t = Mo*(w .* (y[rn] .+ y[rp]))
        z[rn] .= t .* keep_n;  z[rp] .= t .* keep_p
        return z
    end
    op(v) = (y = fac \ v; A*y .+ Bmul(y))      # (A + B) A^-1, applied to v
    nb = norm(b); nb == 0 && return x0
    v  = copy(b)                                # unknown of the preconditioned system (x = A^-1 v)
    r  = -Bmul(x0)                              # b - (A + B) A^-1 b
    for _ in 1:maxrestart
        beta = norm(r)
        beta <= rtol*nb && break
        Q = zeros(length(b), m + 1); Hh = zeros(m + 1, m)
        Q[:, 1] = r ./ beta
        g = zeros(m + 1); g[1] = beta
        cs = zeros(m); sn = zeros(m); k_used = 0
        for k in 1:m
            q = op(Q[:, k])
            for l in 1:k
                Hh[l, k] = dot(Q[:, l], q); q .-= Hh[l, k] .* Q[:, l]
            end
            Hh[k+1, k] = norm(q)
            Hh[k+1, k] > 0 && (Q[:, k+1] = q ./ Hh[k+1, k])
            for l in 1:k-1                          # apply previous Givens rotations
                tmp = cs[l]*Hh[l, k] + sn[l]*Hh[l+1, k]
                Hh[l+1, k] = -sn[l]*Hh[l, k] + cs[l]*Hh[l+1, k]
                Hh[l, k] = tmp
            end
            den = hypot(Hh[k, k], Hh[k+1, k])
            cs[k] = Hh[k, k]/den; sn[k] = Hh[k+1, k]/den
            Hh[k, k] = den; Hh[k+1, k] = 0.0
            g[k+1] = -sn[k]*g[k]; g[k] = cs[k]*g[k]
            k_used = k
            abs(g[k+1]) <= rtol*nb && break
        end
        yk = UpperTriangular(Hh[1:k_used, 1:k_used]) \ g[1:k_used]
        v .+= Q[:, 1:k_used]*yk
        x  = fac \ v
        r  = b .- (A*x .+ Bmul(x))
    end
    return fac \ v
end


"""
Coupled Newton for steady state (dt = Inf) or ONE backward-Euler time step t_m -> t_(m+1)
(finite dt; u_old = state at t_m, ts = trap occupation at t_m, read only). Returns (iterations, converged).
Does not touch ts.

Solves for (dphi, dn/n, dp/p) (column scaling by n, p), then damps the whole step so that
max(|dphi|, Ut|dn/n|, Ut|dp/p|) <= maxstep [V]. A density can drop by at most 10x per step (keeps n, p > 0).
Converged when max(|dphi|/Ut, |dn|/(n + catol), |dp|/(p + catol)) < tol (undamped step).
catol [cm^-3] is an absolute floor (0 = purely relative), so e.g. p ~ 1e-30 in a wide-gap n-type layer,
whose relative update is round-off, does not decide convergence.

damp = :all (above) or :phi: damp by |dphi| (and the ions) only and let n, p grow freely. Under a given
phi the continuity equations are nearly linear in n, p, so a jump from 1e-40 to 1e15 cm^-3 when the
light is switched on is a good step; :all would shrink it, and dphi with it, by 1e-50.

Mobile ions (nions(sys) > 0, u has 3 + nions rows): the ion densities are solved as da/a like n, p
(column scaling by a, same damping and 10x limit). The convergence weight of a relative ion update
is a/(a + catol + 1e-10 max(ion_N0[:,s])), so ions depleted to round-off level in a Debye layer do
not decide convergence. Nodes without ions (ion_N0 = 0) keep a = 0.

Linear solves: banded LU of the triplets (factor_triplets; sparse LU when the bandwidth is large).
jac::JacCache (optional): simplified Newton. While jac.valid, iterations reuse its factorization and
assemble only F; one that does not at least halve the error invalidates it (a diverging one is
discarded and redone with a fresh Jacobian). The caller decides when the cached matrix is stale
(transient_trbdf2! invalidates it at every step). With photon recycling the factors are a RecyclingLU;
on meshes with more than RECYCLING_LU_MAX recycling nodes each step is a fresh recycling_solve instead
and jac is ignored.
"""
function newton_core!(u::Matrix{Float64}, sys::system, G::Vector{Float64}, bc::boundaryCondition;
                      tol = 1e-6, maxit = 50, omega = 1.0, maxstep = 0.5, verbose = false,
                      ts = nothing, dt::Float64 = Inf, u_old = nothing, catol::Float64 = 0.0,
                      damp::Symbol = :all, jac::Union{Nothing,JacCache} = nothing)
    isfinite(dt) && (u_old === nothing || ts === nothing) && error("a time step needs u_old and ts")
    damp in (:all, :phi) || error("damp must be :all or :phi")
    nv = nvars(sys)
    size(u, 1) == nv || error("u must have $nv rows (phi, n, p, $(nions(sys)) ion species); see add_ions")
    apply_dirichlet!(u, sys, bc)

    Ut    = kB * sys.T
    nodes = (bc.kindL == :dirichlet ? 2 : 1):(bc.kindR == :dirichlet ? sys.N-1 : sys.N)
    #---ions: nodes that hold ions (column scale a there, 1 elsewhere) and absolute floors----------
    ion_on  = nv > 3 ? Matrix(sys.ion_N0[nodes, :]' .> 0) : falses(0, length(nodes))
    ion_tol = nv > 3 ? [catol + 1e-10*maximum(sys.ion_N0[:, s]) for s in 1:nv-3] : Float64[]
    pr = !isempty(sys.recycling)
    act = pr ? recycling_nodes(sys, nodes) : Int[]
    pr_lu = length(act) <= RECYCLING_LU_MAX
    pr_lu || (jac = nothing)                                  # large recycling problem: always a fresh solve
    err_prev = Inf
    for it in 1:maxit
        reuse = jac !== nothing && jac.valid
        F, Ir, Jc, V, M, rr = assemble_FJ(u, sys, G, bc, Ut; ts = ts, dt = dt, u_old = u_old, want_J = !reuse, ws = jac)

        #---scaled solve------------------------------------------------------------------
        Sm = ones(nv, length(nodes))                          # (1, n_i, p_i, a_i...) per node
        @views Sm[2:3, :] .= u[2:3, nodes]
        nv > 3 && (@views Sm[4:nv, :] .= ifelse.(ion_on, u[4:nv, nodes], 1.0))
        sm = vec(Sm)
        if reuse                                              # factors of J0*Diag(Sm0): dx = Sm0 Y0, Y = dx/Sm
            Y = jac.fac \ (-F)
            Y .*= jac.Sm ./ sm
        else                                                  # rows: dphi, dn/n, dp/p, da/a
            fac = pr_lu ? factor_triplets(Ir, Jc, V, M, sm, jac) : nothing
            pr_lu && fac === nothing && return it, false      # singular: let the caller cut dt
            gmres = !pr_lu || (!isempty(act) && !(fac isa BandLU))    # e.g. dense ion-conservation rows
            if gmres
                Y = recycling_solve(sparse(Ir, Jc, V, M, M)*Diagonal(sm), -F, u, sys, nodes, rr, nv)
            else
                isempty(act) || (fac = RecyclingLU(fac, recycling_coupling(u, sys, nodes, act, rr, nv, jac), jac))
                fac === nothing && return it, false
                Y = fac \ (-F)
            end
            if jac !== nothing && !gmres
                jac.fac = fac;  jac.Sm = copy(sm);  jac.valid = true;  jac.nfac += 1
            end
        end
        Y = reshape(Y, nv, :)
        if any(!isfinite, Y)
            reuse && (jac.valid = false; continue)           # stale factors: refactor and retry
            return it, false                                  # singular / overflow: let the caller cut dt
        end

        Wc   = @views u[2:3, nodes] ./ (u[2:3, nodes] .+ catol)    # weights of the relative updates
        err  = max(maximum(abs, @view Y[1,:])/Ut, maximum(abs.(@view Y[2:3,:]) .* Wc))
        step = maximum(abs, @view Y[1,:])                    # largest step, in volts
        # weighted as err: a density far below catol (e.g. electrons drained to the other side) must not stop the step
        damp == :all && (step = max(step, Ut*maximum(abs.(@view Y[2:3,:]) .* Wc)))
        if nv > 3
            Ya   = @view Y[4:nv, :]
            Wa   = @views ion_on .* u[4:nv, nodes] ./ (u[4:nv, nodes] .+ ion_tol)
            err  = max(err, maximum(abs.(Ya) .* Wa))
            step = max(step, Ut*maximum(abs.(Ya) .* ion_on))
        end
        if reuse && err > err_prev                            # simplified Newton diverging: drop the
            jac.valid = false                                 # step, refactor at the current state
            continue
        end
        reuse && err > 0.5*err_prev && (jac.valid = false)   # slow: take the step, refactor next time
        err_prev = err
        lam  = omega*min(1.0, maxstep/step)
        verbose && println("it $it  |F| = $(maximum(abs, F))  err = $err  step = $step V  lam = $lam  reuse = $reuse")

        @views u[1,    nodes] .+= lam .* Y[1,:]
        @views u[2:nv, nodes] .*= max.(1 .+ lam .* Y[2:nv,:], 0.1)     # a = 0 (no ions) stays 0

        err < tol && return it, true
    end
    return maxit, false
end

"""
Coupled (phi, n, p[, ions]) Newton. Returns the number of iterations.
Steady state by default. With mobile ions u must have 3 + nions(sys) rows (solve_equilibrium
returns that, or use add_ions); in steady state the ion number of every ion region is held at
Σ ion_N0 H. Traps: pass ts::trapState to get the trap occupation of the converged state
written into ts (steady state for dt = Inf). With a finite dt, coupled_newton! does ONE backward-Euler
step from (u_old, ts) to (u, ts) (see transient! for the time loop).
"""
function coupled_newton!(u::Matrix{Float64}, sys::system, G::Vector{Float64}, bc::boundaryCondition; kw...)
    it, _ = coupled_newton_conv!(u, sys, G, bc; kw...)
    return it
end

"""
    coupled_newton_conv!(u, sys, G, bc; warn = true, kw...) -> (it, converged::Bool)

coupled_newton! that also reports whether Newton converged. `warn = false` drops the
warning on non-convergence (for callers that handle it themselves, e.g. batch runs).
"""
function coupled_newton_conv!(u::Matrix{Float64}, sys::system, G::Vector{Float64}, bc::boundaryCondition;
                              tol = 1e-6, maxit = 200, omega = 1.0, maxstep = 0.5, verbose = false,
                              ts = nothing, dt::Float64 = Inf, u_old = nothing, catol::Float64 = 0.0,
                              damp::Symbol = :all, warn::Bool = true)
    (sys.excitons || sys.STEs) && @warn "excitons / STEs are not implemented in the steady-state solver; ignored"
    validate_system(sys)
    it, conv = newton_core!(u, sys, G, bc; tol = tol, maxit = maxit, omega = omega, maxstep = maxstep,
                            verbose = verbose, ts = ts, dt = dt, u_old = u_old, catol = catol, damp = damp)
    warn && !conv && @warn "coupled Newton did not converge in $maxit iterations"
    ts === nothing || update_traps!(ts, u, ts, sys, dt)
    return it, conv
end

#============================================================================
FUNCTIONS FOR STEADY STATE GUMMEL SOLVE
(also used for every time step of the transient solver: all routines below take
 ts = trap occupation at t_m and dt; dt = Inf is steady state)
============================================================================#
"""
Poisson, Eqs. (12)-(15), (26), (33)-(36)
    f_i = eps_{i+1/2}(phi_{i+1}-phi_i)/h_i - eps_{i-1/2}(phi_i-phi_{i-1})/h_{i-1} + q rho_i H_i = 0,
    rho = p - n + C + Σ_m Nt (zt - ft)        (bulk trap term only if sys.bulk_trap_charge)
n and p evolve with phi:  n(phi) = n0 exp((phi-phi0)/Ut),  p(phi) = p0 exp(-(phi-phi0)/Ut)
u = (phi0, n0, p0) is the state at the start of the Gummel iteration; `phi` is the trial potential.
Trap occupations ft are those at t_(m+1) of the kinetic model, ft(n(phi), p(phi); ft_old, dt),
so they are differentiated through n(phi), p(phi) as well (steady-state ft for dt = Inf).

The two nodes of an interface share one unknown phi_I, and their box equations are summed
(Eq. 26; the zero-length link drops out), so the system stays tridiagonal in the merged
unknowns. km[i] is the unknown index of node i (0 = fixed by a Dirichlet or Schottky contact).
Neumann contacts are unknowns: their rows follow Eqs. (33)-(34).
"""
function phi_index(sys::system, bc::boundaryCondition)
    N = sys.N
    _, isR = interface_flags(sys)
    km = zeros(Int, N); k = 0
    for i in 1:N
        (i == 1 && bc.kindL != :neumann) && continue
        (i == N && bc.kindR != :neumann) && continue
        if isR[i]
            km[i] = km[i-1]
        else
            k += 1; km[i] = k
        end
    end
    return km, k
end

@inline function addJ!(dl, d, du, kr, kc, v)
    kc == 0 && return
    if     kc == kr;   d[kr]    += v
    elseif kc == kr+1; du[kr]   += v
    elseif kc == kr-1; dl[kr-1] += v
    else   error("non-tridiagonal coupling")
    end
end

function fv_np(phi::Vector{Float64}, u::Matrix{Float64}, sys::system, bc::boundaryCondition,
               km::Vector{Int}, nu::Int; ts = nothing, dt::Float64 = Inf)
    Ut = kB*sys.T
    N  = sys.N
    F  = zeros(nu)
    dl = zeros(nu-1); d = zeros(nu); du = zeros(nu-1)
    sig, dsig = Q_interface_vec(phi, u, sys; ts = ts, dt = dt)
    QL, QR = contact_Q(bc, sys)

    for i in 1:N
        kr = km[i]
        kr == 0 && continue
        hm = i > 1 ? sys.dx[i-1] : 0.0
        hp = i < N ? sys.dx[i]   : 0.0
        H  = (hm + hp)/2                       # box length (half cells at interfaces and Neumann ends)

        dphi = phi[i] - u[1,i]
        n = u[2,i]*expc( dphi/Ut)
        p = u[3,i]*expc(-dphi/Ut)
        rt, drt = rho_trap_bulk(n, p, i, sys, Ut, ts, dt)      # bulk trapped charge [cm^-3]

        F[kr] += -q*(n - p - sys.C[i] - rt)*H  # + q rho H
        addJ!(dl, d, du, kr, kr, -q*((n + p)/Ut - drt)*H)

        if hm > 0
            e = eps0*harm(sys.eps_r[i-1], sys.eps_r[i])
            F[kr] += e*(phi[i-1] - phi[i])/hm
            addJ!(dl, d, du, kr, kr,      -e/hm)
            addJ!(dl, d, du, kr, km[i-1],  e/hm)
        end
        if hp > 0
            e = eps0*harm(sys.eps_r[i], sys.eps_r[i+1])
            F[kr] += e*(phi[i+1] - phi[i])/hp
            addJ!(dl, d, du, kr, kr,      -e/hp)
            addJ!(dl, d, du, kr, km[i+1],  e/hp)
        end

        i == 1 && bc.kindL == :neumann && (F[kr] -= eps0*sys.eps_r[1]*QL)    # Eq. (33)
        i == N && bc.kindR == :neumann && (F[kr] += eps0*sys.eps_r[N]*QR)    # Eq. (34)
    end

    for (k, iL) in enumerate(sys.interfaces)       # interface trap charge, Eq. (26)
        kr = km[iL]
        F[kr] += sig[k]
        addJ!(dl, d, du, kr, kr, dsig[k])
    end

    return F, Tridiagonal(dl, d, du)
end

"""
Continuity, Eqs. (16)-(20), (22)-(25), (27)-(32), (39)-(47)
    f_i = F_{i-1/2} - F_{i+1/2} + (G_i - R_i - (c_i - c_old,i)/Δt) H_i - Rint_i = 0
(backward Euler, Eq. 47 with everything at t_(m+1); the Δt term is absent for dt = Inf)
with link fluxes F_j = a_j c_j - b_j c_{j+1} (see link_coeffs), so the Jacobian is
    df_i/dc_{i-1} = a_{i-1} - dRint_i/dc_{i-1}
    df_i/dc_i     = -(b_{i-1} + a_i) - H (dR_i/dc_i + 1/Δt) - dRint_i/dc_i
    df_i/dc_{i+1} = b_i - dRint_i/dc_{i+1}
for bulk, heterojunction (L, R) and interior nodes alike. Rint is the per-area interface SRH
rate (zero except on interface nodes). At a Neumann contact the flux entering the box is
-Rsurf,L (left) / leaving is +Rsurf,R (right), Eqs. (38)-(40).
R, Rint are the step-averaged kinetic SRH rates for carrier c (srh_kinetic), which differ for
electrons and holes while traps fill or empty.
Unknowns are nodes lo:hi (Dirichlet contact nodes are excluded).
"""
function fc_np(u::Matrix{Float64}, sys::system, G::Vector{Float64}, bc::boundaryCondition, carrier::Symbol;
               ts = nothing, dt::Float64 = Inf, c_old = nothing)
    N  = sys.N
    lo = bc.kindL == :dirichlet ? 2 : 1
    hi = bc.kindR == :dirichlet ? N-1 : N
    nu = hi - lo + 1
    c  = @view u[carrier == :n ? 2 : 3, :]
    transient = isfinite(dt)
    transient && c_old === nothing && error("fc_np: c_old is required for a finite dt")

    a, b = link_coeffs(u, sys, carrier)
    Rb, dRb = R_bulk_vec(u, sys, carrier; ts = ts, dt = dt)
    Rint, dRd, dRu, dRl = recomb_interface_vec(u, sys, carrier; ts = ts, dt = dt)
    isL, isR = interface_flags(sys)
    dxp = [0.0; sys.dx; 0.0]                      # dxp[i] = h_{i-1}, dxp[i+1] = h_i

    F  = zeros(nu); d = zeros(nu); dl = zeros(nu-1); du = zeros(nu-1)
    for i in lo:hi
        k = i - lo + 1
        H = (dxp[i] + dxp[i+1])/2

        if i > 1
            fin   = a[i-1]*c[i-1] - b[i-1]*c[i]
            dself = -b[i-1]
        else
            Rs, dRs = contact_flux(u, sys, bc, :L, carrier)
            fin   = -Rs
            dself = -dRs
        end
        if i < N
            fout   = a[i]*c[i] - b[i]*c[i+1]
            dself -= a[i]
        else
            Rs, dRs = contact_flux(u, sys, bc, :R, carrier)
            fout   = Rs
            dself -= dRs
        end

        F[k] = fin - fout + (G[i] - Rb[i])*H - Rint[i]
        d[k] = dself - H*dRb[i] - dRd[i]
        if transient                                # -(c - c_old)/Δt per volume, Eq. (47)
            F[k] -= H*(c[i] - c_old[i])/dt
            d[k] -= H/dt
        end
        i > lo && (dl[k-1] = a[i-1] - (isR[i] ? dRl[i-1] : 0.0))
        i < hi && (du[k]   = b[i]   - (isL[i] ? dRu[i]   : 0.0))
    end
    return F, Tridiagonal(dl, d, du)
end

"Electron continuity. CBM is -(phi + chi)"
fn_np(u, sys, G, bc; kw...) = fc_np(u, sys, G, bc, :n; kw...)

"Hole continuity. VBM is -(phi + chi + Eg)"
fp_np(u, sys, G, bc; kw...) = fc_np(u, sys, G, bc, :p; kw...)

"""
Damped Newton for Poisson. Updates phi AND the densities consistently with the Boltzmann relation
used inside Poisson, n <- n0 exp(Δphi/Ut), p <- p0 exp(-Δphi/Ut) (standard Gummel map: the updated
densities are the frozen densities of the following continuity solves, which is how charge
neutrality reaches the carriers). Returns max |phi_new - phi_old| [V].
ts, dt: trap occupation at t_m and time step (dt = Inf: steady-state trap charge).
"""
function solve_poisson!(u, sys::system, bc::boundaryCondition; tol = 1e-9, maxit = 100, maxstep = 0.5,
                        ts = nothing, dt::Float64 = Inf)
    N       = sys.N
    km, nu  = phi_index(sys, bc)
    phi0 = u[1,:]                       # u[1,:] makes a copy
    phi  = copy(phi0)
    phit = similar(phi)
    converged = false
    F, J = fv_np(phi, u, sys, bc, km, nu; ts = ts, dt = dt)
    for it in 1:maxit
        dphi = J \ (-F)                 # tridiagonal solve
        s = maximum(abs, dphi)
        if s < tol                      # converged on the undamped step
            for i in 1:N; km[i] > 0 && (phi[i] += dphi[km[i]]); end
            converged = true; break
        end
        s > maxstep && (dphi .*= maxstep/s)   # damping [V]
        # backtracking on ||F||_2: the clamp alone can limit-cycle when the charge saturates
        # (e.g. strong trap charge with two Neumann contacts); full steps are kept when Newton works
        nrm0 = norm(F); lam = 1.0
        for ls in 1:30
            for i in 1:N
                phit[i] = km[i] > 0 ? phi[i] + lam*dphi[km[i]] : phi[i]
            end
            F, J = fv_np(phit, u, sys, bc, km, nu; ts = ts, dt = dt)
            norm(F) <= (1 - 1e-4*lam)*nrm0 && break
            lam /= 2
        end
        phi .= phit
    end
    converged || @warn "Poisson Newton iteration did not converge in $maxit iterations"
    Ut = kB*sys.T
    for i in 1:N
        dphi = phi[i] - phi0[i]
        u[2,i] *= expc( dphi/Ut)
        u[3,i] *= expc(-dphi/Ut)
    end
    u[1,:] .= phi
    return maximum(abs, phi .- phi0)
end

"""
Solve one carrier equation (:n or :p) with the other two fields frozen (Newton; the system is
linear unless recombination is nonlinear in c).
For a time step pass ts (occupation at t_m), dt and c_old (density at t_m, length N).
"""
function solve_carrier!(u::Matrix{Float64}, sys::system, G::Vector{Float64}, bc::boundaryCondition,
                        carrier::Symbol; tol::Float64 = 1e-10, maxit::Int = 30, omega::Float64 = 1.0,
                        ts = nothing, dt::Float64 = Inf, c_old = nothing)
    N   = sys.N
    lo  = bc.kindL == :dirichlet ? 2 : 1
    hi  = bc.kindR == :dirichlet ? N-1 : N
    row = carrier == :n ? 2 : 3
    c_start = u[row, lo:hi]                         # density at the start of this solve (after Poisson)
    for it in 1:maxit
        F, J = fc_np(u, sys, G, bc, carrier; ts = ts, dt = dt, c_old = c_old)
        dc = J \ (-F)
        c  = @view u[row, lo:hi]                    # a view writes through to u
        cnew = max.(c .+ dc, 1e-3 .* c)              # keep densities positive
        err  = maximum(abs.(cnew .- c) ./ c)
        c .= cnew
        err < tol && break
    end
    # optional log-space under-relaxation of the Gummel map: c <- c_start^(1-omega) c_solved^omega
    omega < 1.0 && (u[row, lo:hi] .= c_start.^(1 - omega) .* u[row, lo:hi].^omega)
    return u
end


"""
Equilibrium (flat Fermi level at 0 eV): n = Nc exp((phi+chi)/Ut), p = Nv exp(-(phi+chi+Eg)/Ut).
Initial phi from local charge neutrality (averaged over the two nodes of an interface), then
one damped Newton solve of the nonlinear Poisson equation (including steady-state trap charge).
Dirichlet contacts are taken from `bc` (use ohmic_bc(sys) with zero bias). Returns u (3 x N).
The matching trap occupation is trapState(u, sys).

With mobile ions u is (3 + nions) x N: the ions start uniform (a = ion_N0, neutral) and the
equilibrium with ions (Debye layers at the ion-blocking boundaries) is then solved with the coupled
Newton solver at G = 0 (kw newton_kw are passed to newton_core!).
"""
function solve_equilibrium(sys::system, bc::boundaryCondition; maxit = 200, maxstep = 0.5, newton_kw = (;))
    validate_system(sys)
    Ut = kB*sys.T
    C  = sys.C
    n  = @. ifelse(C > 0, (C + sqrt(C^2 + 4sys.ni^2))/2, sys.ni^2 / ((-C + sqrt(C^2 + 4sys.ni^2))/2))
    phi = @. Ut*log(n/sys.Nc) - sys.chi
    for iL in sys.interfaces                       # phi_L = phi_R
        phi[iL] = phi[iL+1] = (phi[iL] + phi[iL+1])/2
    end
    u = zeros(3, sys.N)
    u[1,:] = phi
    boltz!(u, sys, Ut)
    apply_dirichlet!(u, sys, bc)

    solve_poisson!(u, sys, bc; maxit = maxit, maxstep = maxstep)
    kL, kR = bc.kindL, bc.kindR
    nL, pL, nR, pR = u[2,1], u[3,1], u[2,end], u[3,end]
    boltz!(u, sys, Ut)
    kL == :dirichlet && (u[2,1] = nL; u[3,1] = pL)
    kR == :dirichlet && (u[2,end] = nR; u[3,end] = pR)
    nions(sys) == 0 && return u

    #---mobile ions: redistribute at G = 0 with the coupled Newton solver-------------------------
    u = add_ions(u, sys)
    _, conv = newton_core!(u, sys, zeros(sys.N), bc; maxit = maxit, maxstep = maxstep, newton_kw...)
    conv || @warn "solve_equilibrium: coupled Newton (mobile ions) did not converge"
    return u
end

"n, p from phi with a flat Fermi level at 0 eV."
function boltz!(u, sys::system, Ut::Float64)
    @. u[2,:] = sys.Nc*exp(clamp((u[1,:] + sys.chi)/Ut, -600.0, 600.0))
    @. u[3,:] = sys.Nv*exp(clamp(-(u[1,:] + sys.chi + sys.Eg)/Ut, -600.0, 600.0))
    return u
end


"""
Gummel loop (Poisson -> electrons -> holes) for steady state (dt = Inf) or ONE backward-Euler
time step t_m -> t_(m+1) (finite dt; u_old = state at t_m, ts = occupation at t_m, read only).
Returns (iterations, converged). Does not touch ts.
catol [cm^-3] is an absolute floor in the relative carrier-change test (0 = purely relative, as before).
"""
function gummel_core!(u::Matrix{Float64}, sys::system, G::Vector{Float64}, bc::boundaryCondition;
                      tol = 1e-6, maxit = 200, omega = 1.0, ts = nothing, dt::Float64 = Inf, u_old = nothing,
                      catol::Float64 = 0.0)
    isfinite(dt) && (u_old === nothing || ts === nothing) && error("a time step needs u_old and ts")
    nions(sys) > 0 && error("mobile ions are only supported by the coupled Newton solver (coupled_newton!)")
    apply_dirichlet!(u, sys, bc)
    Ut = kB * sys.T
    n_prev = isfinite(dt) ? u_old[2,:] : nothing
    p_prev = isfinite(dt) ? u_old[3,:] : nothing
    # Two Neumann contacts in a transient: the carrier numbers are fixed by history, so a uniform shift of
    # phi is a gauge (it changes neither the fluxes nor n, p after the continuity solves). Round-off-level
    # charge errors make phi drift uniformly each iteration, so only the non-uniform part of Δphi is tested.
    gauge = isfinite(dt) && bc.kindL == :neumann && bc.kindR == :neumann
    # photon recycling enters lagged: G + Gpr(u of the previous iteration) (can converge more slowly than
    # the coupled Newton solver, which treats it exactly)
    Hb = isempty(sys.recycling) ? nothing : box_lengths(sys)
    for it in 1:maxit
        n_old = u[2,:]; p_old = u[3,:]; phi_old = u[1,:]
        Gi = Hb === nothing ? G : G .+ recycling_generation(u, sys, Hb)
        dphi = solve_poisson!(u, sys, bc; ts = ts, dt = dt)
        if gauge
            dmin, dmax = extrema(u[1,:] .- phi_old)
            dphi = dmax - dmin
        end
        solve_carrier!(u, sys, Gi, bc, :n; omega = omega, ts = ts, dt = dt, c_old = n_prev)
        solve_carrier!(u, sys, Gi, bc, :p; omega = omega, ts = ts, dt = dt, c_old = p_prev)
        # converged when phi AND the carriers stop changing (a phi error of tol [V] corresponds
        # to a relative carrier error of tol/Ut)
        # (catol [cm^-3]: absolute floor, so e.g. p ~ 1e-30 in a wide-gap n-type layer does not set the pace)
        dc = max(maximum(abs.(u[2,:] .- n_old) ./ (n_old .+ catol)), maximum(abs.(u[3,:] .- p_old) ./ (p_old .+ catol)))
        (dphi < tol && dc < tol/Ut) && return it, true
    end
    return maxit, false
end

"""
Photon-recycling generation rate per volume [cm^-3 s^-1], Gpr_i = Σ_j recycling[i,j] k2_j (n_j p_j - ni_j^2) H_j / H_i
(zeros if sys.recycling is empty).
"""
function recycling_generation(u::Matrix{Float64}, sys::system, H = box_lengths(sys))
    isempty(sys.recycling) && return zeros(sys.N)
    g = sys.recycling*[sys.k2[j]*(u[2,j]*u[3,j] - sys.ni[j]^2)*H[j] for j in 1:sys.N]
    return [H[i] > 0 ? g[i]/H[i] : 0.0 for i in 1:sys.N]
end

"""
Decoupled (Gummel) loop at fixed bias. Returns the number of iterations.
omega in (0, 1] is a log-space under-relaxation of the carrier update (1 = plain Gummel map).
Use omega < 1 (e.g. 0.5) when bimolecular/Auger recombination dominates at high injection, where
the plain map can oscillate between n-rich and p-rich states.

Traps: pass ts::trapState to get the trap occupation of the converged state written into ts
(steady state for dt = Inf). With a finite dt, gummel! does ONE backward-Euler step from
(u_old, ts) to (u, ts). (transient! does not use it: its time loops use the coupled Newton solver.)
"""
function gummel!(u::Matrix{Float64}, sys::system, G::Vector{Float64}, bc::boundaryCondition;
                 tol = 1e-6, maxit = 200, omega = 1.0, ts = nothing, dt::Float64 = Inf, u_old = nothing)
    (sys.excitons || sys.STEs) && @warn "excitons / STEs are not implemented in the steady-state solver; ignored"
    validate_system(sys)
    it, conv = gummel_core!(u, sys, G, bc; tol = tol, maxit = maxit, omega = omega, ts = ts, dt = dt, u_old = u_old)
    conv || @warn "Gummel iteration did not converge in $maxit iterations"
    ts === nothing || update_traps!(ts, u, ts, sys, dt)
    return it
end

"""
Electric current density [A/cm^2] on each link (positive = +x), J = q (Fp - Fn); thermionic
emission fluxes on interface links. Constant in x if G = R = 0 and converged.
"""
function current(u::Matrix{Float64}, sys::system)
    N = sys.N
    an, bn = link_coeffs(u, sys, :n)
    ap, bp = link_coeffs(u, sys, :p)
    return [q*((ap[j]*u[3,j] - bp[j]*u[3,j+1]) - (an[j]*u[2,j] - bn[j]*u[2,j+1])) for j in 1:N-1]
end

"""
Ionic conduction current density [A/cm^2] on each link (positive = +x), J_ion = q Σ_s z_s F_s.
Zero on links that ions cannot cross (interfaces, contacts), so it never reaches the external
circuit in steady state; in a transient it is balanced by displacement current.
"""
function ion_current(u::Matrix{Float64}, sys::system, bc::boundaryCondition)
    J  = zeros(sys.N - 1)
    nions(sys) == 0 && return J
    op = ion_links(sys, bc)
    Ut = kB*sys.T
    for s in 1:nions(sys)
        J .+= q*sys.ion_z[s] .* flux_ion(u, sys, op, s, Ut)[1]
    end
    return J
end

"""
J-V sweep with ohmic contacts (voltage VL applied at the left contact, VR = 0), warm-started
point to point. Returns V, J (current at the left-most link, A/cm^2), and Gummel iteration counts.
"""
function jv_sweep(u::Matrix{Float64}, sys::system, G::Vector{Float64}, vstart, vstop, dv)
    u  = copy(u)
    Vs = collect(range(vstart, vstop, step = dv))
    J  = zeros(length(Vs)); its = zeros(Int, length(Vs))
    for (k, V) in enumerate(Vs)
        bc = ohmic_bc(sys; VL = V)
        its[k] = gummel!(u, sys, G, bc)
        J[k]   = current(u, sys)[1]
    end
    return Vs, J, its
end

#============================================================================
TRANSIENT SOLVER
TR-BDF2 (default, transient_trbdf2!) or backward Euler for (phi, n, p[, ions]), Eq. (47) with every term at
t_(m+1); every implicit step / stage is solved fully coupled with newton_core!. With backward Euler, traps follow the kinetic SRH model of Koopmans & Koster (Sol. RRL 2022, 2200560, SI): within a
step the occupation ODE is integrated exactly with n, p frozen at t_(m+1) (srh_kinetic), which
gives step-averaged capture rates for the continuity equations, the end-of-step occupation for
Poisson, and exact charge conservation  Σ(Rn - Rp) = Nt Δft/Δt.
============================================================================#
"""
Box lengths H_i [cm] (half cells at the contacts and on both sides of an interface).
"""
function box_lengths(sys::system)
    h = [0.0; sys.dx; 0.0]
    return [(h[i] + h[i+1])/2 for i in 1:sys.N]
end

"""
Instantaneous (delta) pulse: n += n0, p += n0 on every node that is not a Dirichlet contact.
n0 [cm^-3] (length N), e.g. the absorbed photon density per pulse.
Use this for TRPL when the pulse is much shorter than every other time scale; otherwise put the
pulse in G(t).
"""
function add_pulse!(u::Matrix{Float64}, sys::system, n0::Vector{Float64}, bc::boundaryCondition)
    lo = bc.kindL == :dirichlet ? 2 : 1
    hi = bc.kindR == :dirichlet ? sys.N-1 : sys.N
    @views u[2, lo:hi] .+= n0[lo:hi]
    @views u[3, lo:hi] .+= n0[lo:hi]
    return u
end

"""
Radiative (k2) recombination per area, Σ_i k2_i (n_i p_i - ni_i^2) H_i  [cm^-2 s^-1]
(the internal emission; with sys.recycling, the part Σ_j (1 - Σ_i recycling[i,j]) k2_j (...) H_j is
not reabsorbed by the emitter; outcoupling into the far field is left to the optics).
"""
pl_flux(u::Matrix{Float64}, sys::system) =
    sum(sys.k2[i]*(u[2,i]*u[3,i] - sys.ni[i]^2)*H for (i, H) in enumerate(box_lengths(sys)))

"""
Total charge per area [C/cm^2] in the device: carriers, doping, mobile ions and their background,
bulk and interface traps (for checks:
it is conserved when no current flows through the contacts, e.g. two Neumann contacts).
"""
function total_charge(u::Matrix{Float64}, ts::trapState, sys::system)
    H = box_lengths(sys)
    Q = 0.0
    for i in 1:sys.N
        rho = u[3,i] - u[2,i] + sys.C[i]
        for s in 1:nions(sys)
            rho += sys.ion_z[s]*(u[3+s,i] - sys.ion_N0[i,s])
        end
        if sys.bulk_trap_charge
            for m in axes(sys.Nt, 2)
                rho += sys.Nt[i,m]*(sys.zt[i,m] - ts.ftb[i,m])
            end
        end
        Q += q*rho*H[i]
    end
    for k in eachindex(sys.interfaces), m in axes(sys.Nit, 2)
        Q += q*sys.Nit[k,m]*(sys.zit[k,m] - ts.fti[k,m])
    end
    return Q
end

"""
    transient!(u, ts, sys, G, bc, tout; kw...) -> NamedTuple

Time integration from t = 0, where (u, ts) is the initial state (e.g. steady state from coupled_newton!
with ts, plus add_pulse! for TRPL), to the output times tout [s] (increasing, >= 0).
u and ts are overwritten with the state at tout[end].

G  : generation [cm^-3 s^-1], a Vector (constant) or a function t -> Vector
bc : boundaryCondition, or a function t -> boundaryCondition (e.g. a voltage step)

method = :trbdf2 (default) or :be. Every step (or stage) is solved with the coupled Newton solver
(newton_core!); the decoupled Gummel solver is not available in transients.

:trbdf2 is the L-stable, second-order TR-BDF2 scheme with an error estimate; see transient_trbdf2! for
its options (rtol, ftatol, dense, tcrit, filter). It ignores dcmax and dfmax.
For TRPL it gives much more accurate decays for the same number of Newton solves.

:be is first-order backward Euler with the step control below.

Step control of :be (adaptive, independent of tout; steps are clipped to land on each tout):
    a step is accepted if Newton converges and
        max |c_new - c_old| / (c_old + catol) <= dcmax   (c = n, p, all nodes)
        max |ft_new - ft_old|                 <= dfmax   (all traps)
    then dt *= grow (if the step used < half of both limits), capped by dtmax;
    a rejected step is retried with dt/2. A step that converges but would need dt < dtmin to
    meet dcmax / dfmax is accepted with dt = dtmin (counted in nforced). This happens just after
    add_pulse!, when thermionic emission fills a nearly empty node next to an interface faster
    than any resolvable step; the implicit step is stable there and the node is irrelevant to the
    accuracy of the rest. A step that does not converge at dtmin throws a ConvergenceError.
kw: dt0 = 1e-15, dtmin = 1e-18, dtmax = Inf, grow = 1.5 (:be) / 2.5 (:trbdf2), dcmax = 0.1, dfmax = 0.1,
    catol = 1e8, tol = 1e-6, maxit = 30, omega = 1.0, maxstep = 0.5 (Newton damping [V]), verbose = false
    (:trbdf2 only: reuse_jacobian, stop; see transient_trbdf2!)

With mobile ions u has 3 + nions rows, and the ion densities are included in the dcmax test (with
the absolute floor catol).

Returns (t = tout, u = (3 + nions, N, nt), ftb = (N, levels, nt), fti = (nI, levels, nt),
         nsteps, nrej, nforced = steps accepted at dtmin above the limits,
         its = Newton iterations of each accepted step, t_stopped = time of an early stop (Inf: none))
"""
function transient!(u::Matrix{Float64}, ts::trapState, sys::system, G, bc, tout::AbstractVector{<:Real};
                    dt0 = 1e-15, dtmin = 1e-18, dtmax = Inf, grow = nothing, dcmax = 0.1, dfmax = 0.1,
                    catol = 1e8, tol = 1e-6, maxit = nothing, omega = 1.0, maxstep = 0.5,
                    verbose = false, method::Symbol = :trbdf2,
                    rtol = 1e-3, ftatol = 1e-6, dense::Bool = true, tcrit = Float64[], filter::Bool = false,
                    reuse_jacobian::Bool = true, stop = nothing)
    method in (:be, :trbdf2) || error("method must be :be or :trbdf2")
    method == :be && stop !== nothing && error("transient!: `stop` needs method = :trbdf2")
    maxit = maxit === nothing ? 30 : maxit
    if method == :trbdf2
        return transient_trbdf2!(u, ts, sys, G, bc, tout; dt0 = dt0, dtmin = dtmin, dtmax = dtmax,
                                 grow = grow === nothing ? 2.5 : grow, rtol = rtol, catol = catol,
                                 ftatol = ftatol, tol = tol, maxit = maxit,
                                 omega = omega, maxstep = maxstep, dense = dense, tcrit = tcrit,
                                 filter = filter, verbose = verbose, reuse_jacobian = reuse_jacobian,
                                 stop = stop)
    end
    grow = grow === nothing ? 1.5 : grow
    (sys.excitons || sys.STEs) && @warn "excitons / STEs are not implemented in the transient solver; ignored"
    validate_system(sys)
    (issorted(tout) && tout[1] >= 0) || error("tout must be increasing and >= 0")
    G_at(t)  = G  isa Function ? G(t)  : G
    bc_at(t) = bc isa Function ? bc(t) : bc

    nt  = length(tout)
    U   = zeros(size(u, 1), sys.N, nt)
    FTB = zeros(size(ts.ftb)..., nt)
    FTI = zeros(size(ts.fti)..., nt)
    its = Int[]
    function store!(k)
        U[:,:,k] .= u;  FTB[:,:,k] .= ts.ftb;  FTI[:,:,k] .= ts.fti
    end

    t = 0.0; dt = Float64(dt0); k = 1; nsteps = 0; nrej = 0; nforced = 0
    while k <= nt && tout[k] <= t                # outputs at t = 0
        store!(k); k += 1
    end
    u_old  = copy(u)
    ts_old = copy(ts)

    while k <= nt
        clipped = tout[k] - t <= dt
        dt_try  = clipped ? tout[k] - t : dt
        t_new   = clipped ? Float64(tout[k]) : t + dt_try

        it, conv = newton_core!(u, sys, G_at(t_new), bc_at(t_new); tol = tol, maxit = maxit, omega = omega,
                                maxstep = maxstep, ts = ts_old, dt = dt_try, u_old = u_old, catol = catol,
                                verbose = verbose)
        dc = Inf; df = Inf
        if conv
            update_traps!(ts, u, ts_old, sys, dt_try)
            dc = @views maximum(abs.(u[2:end,:] .- u_old[2:end,:]) ./ (u_old[2:end,:] .+ catol))   # n, p, ions
            df = max(isempty(ts.ftb) ? 0.0 : maximum(abs.(ts.ftb .- ts_old.ftb)),
                     isempty(ts.fti) ? 0.0 : maximum(abs.(ts.fti .- ts_old.fti)))
        end

        # converged, but too large a change even at the smallest step: accept it at dtmin
        forced = conv && !(dc <= dcmax && df <= dfmax) && dt_try <= dtmin

        if conv && ((dc <= dcmax && df <= dfmax) || forced)   #---accept--------------------------
            t = t_new;  nsteps += 1;  nforced += forced;  push!(its, it)
            copyto!(u_old, u);  copyto!(ts_old, ts)
            verbose && println("t = $t  dt = $dt_try  its = $it  dc = $dc  df = $df")
            while k <= nt && tout[k] <= t
                store!(k); k += 1
            end
            # grow only from a full (unclipped) step that was comfortably within the limits
            (!clipped && dc < dcmax/2 && df < dfmax/2) && (dt = min(dt*grow, dtmax))
        else                                           #---reject: restore, halve----------------
            copyto!(u, u_old);  copyto!(ts, ts_old)
            nrej += 1
            dt = max(dt_try/2, conv ? Float64(dtmin) : dt_try/2)
            verbose && println("rejected at t = $t: conv = $conv  dc = $dc  df = $df  -> dt = $dt")
            (!conv && dt < dtmin) && throw(ConvergenceError("transient!: dt < dtmin at t = $t (conv = $conv, dc = $dc, df = $df)"))
        end
    end
    return (t = collect(Float64, tout), u = U, ftb = FTB, fti = FTI, nsteps = nsteps, nrej = nrej, nforced = nforced,
            its = its, t_stopped = Inf)
end

#============================================================================
TR-BDF2 time integration
============================================================================#
"a, b of the trap equation dft/dt = b - a ft for capture from K reservoirs (see srh_kinetic)"
@inline function _trap_ab(n, p, n1, p1, Cn, Cp)
    a = 0.0; b = 0.0
    for s in eachindex(n)
        a += Cn[s]*(n[s] + n1[s]) + Cp[s]*(p[s] + p1[s])
        b += Cn[s]*n[s] + Cp[s]*p1[s]
    end
    return a, b
end

"""
Trap rate coefficients at the densities u: dft/dt = b - a ft. Returns (gb, gi, ab, ai) with
gb, gi = dft/dt at the occupation in ts (bulk (N, levels), interface (nI, levels)) and ab, ai the
coefficients a (0 where there is no trap).
"""
function trap_rates(u::Matrix{Float64}, ts::trapState, sys::system)
    Ut = kB*sys.T
    gb = zeros(size(sys.Nt));  ab = zeros(size(sys.Nt))
    gi = zeros(size(sys.Nit)); ai = zeros(size(sys.Nit))
    for m in axes(sys.Nt, 2), i in 1:sys.N
        sys.Nt[i,m] > 0 || continue
        n1, p1 = bulk_n1p1(sys, i, m, Ut)
        a, b = _trap_ab((u[2,i],), (u[3,i],), (n1,), (p1,), (sys.C_n[i,m],), (sys.C_p[i,m],))
        ab[i,m] = a;  gb[i,m] = b - a*ts.ftb[i,m]
    end
    for (k, iL) in enumerate(sys.interfaces), m in axes(sys.Nit, 2)
        sys.Nit[k,m] > 0 || continue
        n1, p1 = interface_n1p1(sys, k, m, Ut)
        a, b = _trap_ab((u[2,iL], u[2,iL+1]), (u[3,iL], u[3,iL+1]), n1, p1,
                        (sys.CnL[k], sys.CnR[k]), (sys.CpL[k], sys.CpR[k]))
        ai[k,m] = a;  gi[k,m] = b - a*ts.fti[k,m]
    end
    return gb, gi, ab, ai
end

"""
Explicit right-hand side at (u, ts): du/dt (nv, N), rows 2:nv = dc/dt of n, p and the ions on the
unknown nodes (0 on Dirichlet nodes, on nodes without ions and in row 1, phi), and the trap
rates dftb/dt, dfti/dt. Uses the instantaneous rates at the occupation in ts.
"""
function explicit_rhs(u::Matrix{Float64}, ts::trapState, sys::system, G::Vector{Float64}, bc::boundaryCondition)
    Ut = kB*sys.T
    nv = size(u, 1)
    lo = bc.kindL == :dirichlet ? 2 : 1
    hi = bc.kindR == :dirichlet ? sys.N-1 : sys.N
    tsx = trapState(ftb = ts.ftb, fti = ts.fti, stage = true)        # dte = 0: rates at ft = ts
    F, _ = form_FJ!(copy(u), sys, G, bc, Ut; ts = tsx, dt = 0.0, rhs_only = true)
    H  = box_lengths(sys)
    du = zeros(size(u))
    for i in lo:hi, v in 2:nv
        (v > 3 && sys.ion_N0[i,v-3] <= 0) && continue
        du[v,i] = F[nv*(i - lo) + v]/H[i]
    end
    gb, gi, _, _ = trap_rates(u, ts, sys)
    return du, gb, gi
end

"cubic Hermite on [0, 1] from (y0, y0'), (y1, y1') (derivatives already multiplied by the step)"
@inline function _hermite(y0, d0, y1, d1, th)
    th2 = th*th; th3 = th2*th
    return (2th3 - 3th2 + 1)*y0 + (th3 - 2th2 + th)*d0 + (3th2 - 2th3)*y1 + (th3 - th2)*d1
end

"""
    transient_trbdf2!(u, ts, sys, G, bc, tout; kw...) -> NamedTuple

Same as transient! (same arguments and return value), integrated with TR-BDF2 (Bank et al. 1985;
Hosea & Shampine 1996): an L-stable, second-order one-step method with two implicit stages per step,

    trapezoid   u_g - u_m = (g h/2) (f(u_m) + f(u_g))                                at t_m + g h
    BDF2        u_1 = (u_g - (1-g)^2 u_m)/(g (2-g)) + h (1-g)/(2-g) f(u_1)             at t_m + h

with g = 2 - sqrt(2). Both stages have the form  H (c - c*)/dte = f(c)  (Poisson algebraic), so each
is one call to newton_core! with a predictor u* in place of u_old and the stage step dte. Traps are
updated the same way (srh_stage), so carriers + traps conserve charge in every stage and the
mobile-ion number is conserved exactly. f(u_m) is reused from the end of the previous step.

Local error estimate (n, p, ions, trap occupations; phi is algebraic and not measured):
    est = 2 k h (f_m/g - f_g/(g (1-g)) + f_1/(1-g)),   k = (-3g^2 + 4g - 2)/(12 (2-g))
With filter = true (default false) the density part is filtered by (M - dte J)^-1 M (Hosea & Shampine), and the trap
part by 1/(1 + dte a), so the stiff components (contact layers, thermionic filling next to an interface,
fast trapping) do not force tiny steps. It costs one extra Jacobian and linear solve per step; in the
TRPL tests (single layer and HTL/perovskite/ETL) it did not reduce the cost, so it is off by default.
A step is accepted if
    max |est_c| / (catol + rtol max(|c_m|, |c_1|)) <= 1                 (c = n, p, ions)
    max |est_f| / (ftatol + rtol min(max(f), max(1 - f))) <= 1          (trap occupations)
and the next step is h * clamp(0.9 err^(-1/3), 0.2, grow), capped by dtmax. A rejected step is retried
with that factor (or h/4 if Newton failed). A step that converged at dtmin is accepted even if the
estimate is too large (counted in nforced); one that does not converge at dtmin is an error.

kw: dt0 = 1e-15, dtmin = 1e-18, dtmax = Inf, grow = 2.5, rtol = 1e-3, catol = 1e8, ftatol = 1e-6,
    tol = 1e-6, maxit = 30, omega = 1.0, maxstep = 0.5 (Newton options, per stage),
    reuse_jacobian = true: one Jacobian factorization per step, shared by both stages and their
        Newton iterations (simplified Newton, see JacCache; refactored when it converges slowly),
    stop = nothing, or a function (u, t) -> Bool called after every accepted step: true ends the
        integration there; the outputs after t are NaN and t_stopped = t is returned,
    dense = true: the steps ignore tout and the outputs are cubic Hermite interpolants of n, p, ions and
            traps (linear in phi). false: the steps are clipped to land on every tout (as in :be).
    tcrit = []: times the steps must land on (discontinuities of G or bc, e.g. a voltage step or the
            end of a square pulse). There the step restarts at dt0 and f is evaluated afresh.
    filter = false, verbose = false
`its` holds the Newton iterations of both stages of each accepted step.
"""
function transient_trbdf2!(u::Matrix{Float64}, ts::trapState, sys::system, G, bc, tout::AbstractVector{<:Real};
                           dt0 = 1e-15, dtmin = 1e-18, dtmax = Inf, grow = 2.5, rtol = 1e-3, catol = 1e8,
                           ftatol = 1e-6, tol = 1e-6, maxit = 30, omega = 1.0, maxstep = 0.5,
                           dense::Bool = true, tcrit = Float64[], filter::Bool = false, verbose = false,
                           reuse_jacobian::Bool = true, stop = nothing)
    (sys.excitons || sys.STEs) && @warn "excitons / STEs are not implemented in the transient solver; ignored"
    validate_system(sys)
    (issorted(tout) && tout[1] >= 0) || error("tout must be increasing and >= 0")
    ts.stage && error("ts must hold an occupation, not a stage predictor")
    G_at(t)  = G  isa Function ? G(t)  : G
    bc_at(t) = bc isa Function ? bc(t) : bc

    g   = 2 - sqrt(2)
    kc  = (-3g^2 + 4g - 2)/(12*(2 - g))
    c1  = 1/(g*(2 - g));  c2 = (1 - g)^2/(g*(2 - g))      # BDF2 predictor u* = c1 u_g - c2 u_m
    d1  = (1 - g)/(2 - g)                                  # BDF2 stage step / h
    Ut  = kB*sys.T
    nv  = size(u, 1)
    H   = box_lengths(sys)
    jac = reuse_jacobian ? JacCache() : nothing
    newton_kw = (tol = tol, maxit = maxit, omega = omega, maxstep = maxstep, catol = catol, jac = jac)
    t_stopped = Inf

    nt  = length(tout)
    U   = zeros(size(u, 1), sys.N, nt)
    FTB = zeros(size(ts.ftb)..., nt)
    FTI = zeros(size(ts.fti)..., nt)
    its = Int[]
    tend = Float64(tout[end])
    crit = sort(unique(Float64[c for c in tcrit if 0 < c < tend]))

    #---state at t_m and its time derivative; stage work arrays------------------------------
    t   = 0.0
    um  = copy(u);   tsm = copy(ts)
    f0u, f0b, f0i = explicit_rhs(um, tsm, sys, G_at(t), bc_at(t))
    ug  = similar(u);  tsg = copy(ts)
    us  = similar(u);  tss = trapState(ftb = similar(ts.ftb), fti = similar(ts.fti), stage = true)
    fgu = similar(u);  fgb = similar(ts.ftb);  fgi = similar(ts.fti)
    f1u = similar(u);  f1b = similar(ts.ftb);  f1i = similar(ts.fti)

    k = 1
    while k <= nt && tout[k] <= t
        U[:,:,k] .= um;  FTB[:,:,k] .= tsm.ftb;  FTI[:,:,k] .= tsm.fti;  k += 1
    end

    dt = Float64(dt0); nsteps = 0; nrej = 0; nforced = 0
    while k <= nt
        #---step size: land on the next critical time (and on tout[k] without dense output)-----
        tland = dense ? tend : Float64(tout[k])
        ic    = searchsortedlast(crit, t) + 1                 # first critical time > t
        atcrit = ic <= length(crit) && crit[ic] <= tland
        atcrit && (tland = crit[ic])
        clipped = tland - t <= dt
        h  = clipped ? tland - t : dt
        t1 = clipped ? tland : t + h

        #---stage 1: trapezoid to t + g h---------------------------------------------------
        jac === nothing || (jac.valid = false)               # new h: factor once, reuse in both stages
        hg = g*h/2
        @. us = um + hg*f0u
        @. tss.ftb = tsm.ftb + hg*f0b;  @. tss.fti = tsm.fti + hg*f0i
        copyto!(u, um)
        itg, conv = newton_core!(u, sys, G_at(t + g*h), bc_at(t + g*h); ts = tss, dt = hg, u_old = us,
                                 verbose = false, newton_kw...)
        it1 = 0
        if conv
            @. fgu = (u - us)/hg
            update_traps!(tsg, u, tss, sys, hg)
            @. fgb = (tsg.ftb - tss.ftb)/hg;  @. fgi = (tsg.fti - tss.fti)/hg
            copyto!(ug, u)
            #---stage 2: BDF2 to t + h--------------------------------------------------------
            h1 = d1*h
            @. us = c1*ug - c2*um
            @. tss.ftb = c1*tsg.ftb - c2*tsm.ftb;  @. tss.fti = c1*tsg.fti - c2*tsm.fti
            it1, conv = newton_core!(u, sys, G_at(t1), bc_at(t1); ts = tss, dt = h1, u_old = us,
                                     verbose = false, newton_kw...)
        end

        err = Inf
        if conv
            h1 = d1*h
            @. f1u = (u - us)/h1
            update_traps!(ts, u, tss, sys, h1)
            @. f1b = (ts.ftb - tss.ftb)/h1;  @. f1i = (ts.fti - tss.fti)/h1

            #---error estimate----------------------------------------------------------------
            cm, cg, cp = 2kc*h/g, 2kc*h/(g*(1 - g)), 2kc*h/(1 - g)
            eu = @. cm*f0u - cg*fgu + cp*f1u
            eb = @. cm*f0b - cg*fgb + cp*f1b
            ei = @. cm*f0i - cg*fgi + cp*f1i
            bc1 = bc_at(t1)
            lo  = bc1.kindL == :dirichlet ? 2 : 1
            hi  = bc1.kindR == :dirichlet ? sys.N-1 : sys.N
            if filter
                _, J1 = form_FJ!(u, sys, G_at(t1), bc1, Ut; ts = tss, dt = h1, u_old = us)
                M   = size(J1, 1)
                rhs = zeros(M)
                Sm  = ones(M)
                for i in lo:hi, v in 2:nv
                    r = nv*(i - lo) + v
                    (v > 3 && sys.ion_N0[i,v-3] <= 0) && continue
                    rhs[r] = H[i]*eu[v,i]
                    Sm[r]  = max(u[v,i], floatmin())
                end
                y = Sm .* ((J1*Diagonal(Sm)) \ rhs) ./ (-h1)
                if all(isfinite, y)
                    for i in lo:hi, v in 2:nv
                        eu[v,i] = y[nv*(i - lo) + v]
                    end
                end
                _, _, ab, ai = trap_rates(u, ts, sys)
                @. eb = eb/(1 + h1*ab);  @. ei = ei/(1 + h1*ai)
            end
            err = 0.0
            for i in lo:hi, v in 2:nv
                (v > 3 && sys.ion_N0[i,v-3] <= 0) && continue
                err = max(err, abs(eu[v,i])/(catol + rtol*max(abs(um[v,i]), abs(u[v,i]))))
            end
            for (E, F0, F1, Nt) in ((eb, tsm.ftb, ts.ftb, sys.Nt), (ei, tsm.fti, ts.fti, sys.Nit))
                for j in eachindex(E)
                    Nt[j] > 0 || continue
                    sc = ftatol + rtol*min(max(F0[j], F1[j]), max(1 - F0[j], 1 - F1[j]))
                    err = max(err, abs(E[j])/sc)
                end
            end
        end

        fac    = err == 0 ? grow : clamp(0.9*err^(-1/3), 0.2, grow)
        forced = conv && err > 1 && h <= dtmin
        if conv && (err <= 1 || forced)                     #---accept--------------------------
            nsteps += 1;  nforced += forced;  push!(its, itg + it1)
            verbose && println("t = $t1  h = $h  its = $itg+$it1  err = $err")
            #---outputs in (t, t1]: dense (Hermite) or exact landing------------------------
            while k <= nt && tout[k] <= t1
                th = (tout[k] - t)/h
                if th >= 1 - 1e-12
                    U[:,:,k] .= u;  FTB[:,:,k] .= ts.ftb;  FTI[:,:,k] .= ts.fti
                else
                    for i in 1:sys.N
                        U[1,i,k] = (1 - th)*um[1,i] + th*u[1,i]
                        for v in 2:nv
                            y = _hermite(um[v,i], h*f0u[v,i], u[v,i], h*f1u[v,i], th)
                            U[v,i,k] = y > 0 || um[v,i] <= 0 || u[v,i] <= 0 ? y : (1 - th)*um[v,i] + th*u[v,i]
                        end
                    end
                    for (O, Y0, D0, Y1, D1) in ((FTB, tsm.ftb, f0b, ts.ftb, f1b), (FTI, tsm.fti, f0i, ts.fti, f1i))
                        for j in eachindex(Y0)
                            y = _hermite(Y0[j], h*D0[j], Y1[j], h*D1[j], th)
                            O[j + length(Y0)*(k - 1)] = 0 <= y <= 1 ? y : (1 - th)*Y0[j] + th*Y1[j]
                        end
                    end
                end
                k += 1
            end
            t = t1
            copyto!(um, u);  copyto!(tsm, ts)
            if stop !== nothing && k <= nt && stop(u, t)      #---early stop: outputs left are NaN-----
                t_stopped = t
                U[:,:,k:nt] .= NaN;  FTB[:,:,k:nt] .= NaN;  FTI[:,:,k:nt] .= NaN
                break
            end
            if clipped && atcrit && t == tland                # discontinuity: fresh f, restart
                f0u, f0b, f0i = explicit_rhs(um, tsm, sys, G_at(t), bc_at(t))
                dt = Float64(dt0)
            else                                               # FSAL
                copyto!(f0u, f1u);  copyto!(f0b, f1b);  copyto!(f0i, f1i)
                dt = min(clipped ? max(dt, h*fac) : h*fac, dtmax)
            end
        else                                                   #---reject--------------------------
            copyto!(u, um);  copyto!(ts, tsm)
            nrej += 1
            (!conv && h <= dtmin) && throw(ConvergenceError("transient_trbdf2!: no convergence at dtmin, t = $t"))
            dt = max(conv ? h*fac : h/4, Float64(dtmin))
            verbose && println("rejected at t = $t: conv = $conv  err = $err  -> dt = $dt")
        end
    end
    copyto!(u, um);  copyto!(ts, tsm)
    return (t = collect(Float64, tout), u = U, ftb = FTB, fti = FTI, nsteps = nsteps, nrej = nrej,
            nforced = nforced, its = its, t_stopped = t_stopped)
end

#============================================================================
Free excitons / self-trapped excitons: not implemented here.
============================================================================#
# PSEUDOCODE for what is still missing
# 5. Excitons (sys.excitons):
#      add X as a 4th row of u: neutral, so z = 0 and B(0) = 1 and the flux is
#      just D_X/h*(X[i]-X[i+1]), the same `fc_np` routine with a = b = D_X/h.
#      Coupling terms (formation from n*p, dissociation, kxr, kxnr) go into
#      each species' R and G; solve X after n and p inside the Gummel loop.
#
# 6. STEs (sys.STEs):
#      no transport, so a local rate equation per node: capture/emission
#      to n, p, the occupancy of the STE state. Solve its occupancy algebraically
#      (steady state) or as an extra unknown, and add its net capture to R for n and p.
#      In a transient the same exponential update as the traps applies if the STE rate
#      equation is linear in its own occupation with n, p frozen over a step (see srh_kinetic).

end # module
