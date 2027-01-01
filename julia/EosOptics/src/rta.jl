# Reflectance, transmittance and absorptance of a planar multilayer for a plane
# wave: the counterpart of TMM.StackFast, built on the scattering matrices of
# lee.jl (no growing exponentials, so thick absorbing layers cannot overflow).

"""
    stack_rta(wls, n, ths; phi=0.0, TM=true, sweep=nothing) -> (R, T, A)

Reflectance, transmittance into the substrate and absorptance (1 - R - T) of a
stack for a plane wave from the incident medium. Counterpart of `TMM.StackFast`.

- `wls`, `n`, `ths`: as in [`stack_lee`](@ref) (`n` is W × (N+1)).
- `phi`: angle of incidence in degrees; `TM`: polarization (true: TM, false: TE).
- `sweep`: `nothing`, or `(c, thicknesses)` to vary the thickness of the layer in
  column `c` of `n` (2 … N); its entry in `ths` is then ignored.

Vectors of length W, or length(thicknesses) × W matrices with `sweep`.

T is the transmitted power, Re(n_s cos*θ_s) |t|² / Re(n_i cos*θ_i) for TM
and Re(n_s cosθ_s) |t|² / Re(n_i cosθ_i) for TE.
"""
function stack_rta(wls::AbstractVector{<:Real}, n::AbstractMatrix{<:Number}, ths::AbstractVector{<:Real};
                   phi::Real=0.0, TM::Bool=true, sweep=nothing)
    W, C = size(n)
    length(wls) == W || throw(DimensionMismatch("n must have one row per wavelength"))
    length(ths) == C - 2 || throw(DimensionMismatch("need length(ths) == size(n, 2) - 2"))
    0 <= abs(phi) < 90 || throw(ArgumentError("phi must lie in [0, 90) degrees"))
    thick = zeros(C)
    thick[2:end-1] .= ths
    c, ds = sweep === nothing ? (0, [0.0]) : (Int(sweep[1]), collect(Float64, sweep[2]))
    sweep === nothing || 2 <= c <= C - 1 || throw(ArgumentError("sweep column must lie in 2:$(C - 1)"))

    s1 = sind(abs(phi))
    R, T = zeros(length(ds), W), zeros(length(ds), W)
    nr, kz = Vector{ComplexF64}(undef, C), Vector{ComplexF64}(undef, C)
    # power carried by a unit E-field wave, up to a common factor
    power(k, k0) = (cosθ = kz[k] / (k0 * nr[k]); TM ? real(nr[k] * conj(cosθ)) : real(nr[k] * cosθ))
    for w in 1:W
        k0 = 2π / Float64(wls[w])
        nr .= @view n[w, :]
        for k in 1:C
            kz[k] = k0 * kz_branch(nr[k]^2 - (nr[1] * s1)^2)
        end
        fac = power(C, k0) / power(1, k0)
        if c == 0
            S = chain(kz, nr, thick, 1, C, TM)
            R[1, w], T[1, w] = abs2(S.r), fac * abs2(S.t)
        else
            above, below = chain(kz, nr, thick, 1, c, TM), chain(kz, nr, thick, c, C, TM)
            for (i, d) in enumerate(ds)
                S = star(above, propagate(cis(kz[c] * d), below))
                R[i, w], T[i, w] = abs2(S.r), fac * abs2(S.t)
            end
        end
    end
    out(X) = sweep === nothing ? vec(X) : X
    (R=out(R), T=out(T), A=out(1 .- R .- T))
end
