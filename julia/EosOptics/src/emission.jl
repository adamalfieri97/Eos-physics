# Internal (bulk) emission of a semiconductor from its optical constants.
#
# Port of absorptionEmission.get_vRS. The constants have the values of
# src/Eos/Constants.py (older CODATA), so results match the Python code.

const Q_E      = 1.60217662e-19         # elementary charge [C]
const H_PLANCK = 6.62607004e-34         # [J s]
const C_LIGHT  = 299792458.0            # [m/s]
const K_B      = 1.3806485e-23          # [J/K]
const KE       = K_B / Q_E              # [eV/K]
const FAC      = H_PLANCK * C_LIGHT / Q_E          # h c / q [eV m]
const H3C2_EV  = (H_PLANCK / Q_E)^3 * C_LIGHT^2    # [eV^3 s m^2]

"""
    vrs_rate(E, nk, T) -> Vector{Float64}

van Roosbroeck-Shockley equilibrium emission rate [1/(cm^3 s eV)] at the photon
energies `E` [eV], for the complex index `nk` = n + ik on `E` and temperature `T` [K].
"""
function vrs_rate(E, nk, T)
    alpha = @. 4π * imag(nk) * E / (FAC * 1e2)                                # [1/cm]
    return @. 8π * E^2 * real(nk)^2 / expm1(E / (KE * T)) * alpha / (H3C2_EV * 1e4)
end

"""
    van_roosbroeck_shockley(E, nk, ni; T=293.0) -> (k2, sE)

Internal radiative coefficient `k2` [cm^3/s] and internal emission spectrum `sE`
[1/eV], normalized to 1 over energy (port of `absorptionEmission.get_vRS`).
`E` [eV] may be in any order, `sE` follows it; `ni` is the intrinsic density [cm^-3].
`k2` only counts the emission inside the range of `E`.
"""
function van_roosbroeck_shockley(E::AbstractVector{<:Real}, nk::AbstractVector{<:Number}, ni::Real;
                                 T::Real=293.0)
    length(nk) == length(E) || throw(DimensionMismatch("nk and E differ in length"))
    r = vrs_rate(E, nk, T)
    o = sortperm(E)
    r_int = sum(((E[o[i+1]] - E[o[i]]) * (r[o[i+1]] + r[o[i]]) / 2 for i in 1:length(o)-1); init=0.0)
    (k2=r_int / ni^2, sE=r ./ r_int)
end
