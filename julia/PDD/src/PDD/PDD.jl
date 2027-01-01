module PDD
include("pdd_np.jl")        # solver
include("sim_routines.jl")  # simulation engine (uses pdd_np)
include("pdd_pyi.jl")       # Python entry point (uses pdd_np, sim_routines)
end
