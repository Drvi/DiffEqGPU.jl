using DiffEqGPU, StaticArrays, Adapt, SciMLBase, Test
include("../utils.jl")

const LIMIT_ALGS = (
    GPUTsit5(), GPUVern7(), GPUVern9(), GPURosenbrock23(), GPURodas4(), GPURodas5P(),
    GPUKvaerno3(), GPUKvaerno5(),
)

still(u, p, t) = zero(u)
decay(u, p, t) = SVector(-p[1] * u[1])

# Solves `f` on (0, 2) from `dt = 0.1`. `Array` waits for the kernel, so a GPU raises the
# kernel's error here.
function finishes(f, alg; kwargs...)
    prob = ODEProblem{false}(f, SVector(1.0f0), (0.0f0, 2.0f0), SVector(1.0f0))
    probs = adapt(backend, [DiffEqGPU.make_prob_compatible(prob)])
    Array(DiffEqGPU.vectorized_asolve(probs, prob, alg; dt = 0.1f0, kwargs...)[2])
    return true
end

# `still` has no error, so the controller grows each step by `qmax` and the solve takes a
# few steps. `dtmax = dt` or `qmax = gamma = 1` keeps every step at `dt`: 20 steps.
@testset "dtmax and the step controller ($(nameof(typeof(alg))))" for alg in LIMIT_ALGS
    @test finishes(still, alg; maxiters = 19)
    for limit in ((; dtmax = 0.1f0), (; qmax = 1, gamma = 1))
        @test finishes(still, alg; maxiters = 20, limit...)
        @test_throws Exception finishes(still, alg; maxiters = 19, limit...)
    end
end

@testset "dtmin and maxiters stop a solve ($(nameof(typeof(alg))))" for alg in LIMIT_ALGS
    tols = (; abstol = 1.0f-6, reltol = 1.0f-6)
    @test finishes(decay, alg; tols...)
    # The first step, 0.1, is shorter than `dtmin`.
    @test_throws Exception finishes(decay, alg; dtmin = 0.5f0, tols...)
    # The solve needs more than three steps.
    @test_throws Exception finishes(decay, alg; maxiters = 3, tols...)
end
