using DiffEqGPU, StaticArrays, Adapt, OrdinaryDiffEq, SciMLBase, Test
using ModelingToolkit
using ModelingToolkit: t_nounits as t, D_nounits as D

include("../utils.jl")

# A saved value with `save_idxs` must be the same part of the state that the solve saves without it.
# The kernels with and without `save_idxs` compile separately and need not round identically, so
# the values are compared approximately.

lorenz(u, p, t) = SVector(p[1] * (u[2] - u[1]), u[1] * (p[2] - u[3]) - u[2], u[1] * u[2] - p[3] * u[3])
const prob = ODEProblem{false}(lorenz, SVector(1.0f0, 0.0f0, 0.0f0), (0.0f0, 2.0f0), SVector(10.0f0, 28.0f0, 8.0f0 / 3))
const ρs = range(20.0f0, 30.0f0; length = 8)
const probs = adapt(backend, [DiffEqGPU.make_prob_compatible(remake(prob; p = SVector(10.0f0, ρ, 8.0f0 / 3))) for ρ in ρs])

const kernel_solves = (
    "vectorized_asolve, saveat" => kw -> DiffEqGPU.vectorized_asolve(probs, prob, GPUTsit5(); dt = 0.01f0, saveat = 0.0f0:0.25f0:2.0f0, kw...),
    "vectorized_asolve, end points" => kw -> DiffEqGPU.vectorized_asolve(probs, prob, GPUTsit5(); dt = 0.01f0, kw...),
    "vectorized_solve, saveat" => kw -> DiffEqGPU.vectorized_solve(probs, prob, GPUTsit5(); dt = 0.01f0, saveat = 0.0f0:0.25f0:2.0f0, kw...),
    "vectorized_solve, save_everystep" => kw -> DiffEqGPU.vectorized_solve(probs, prob, GPUTsit5(); dt = 0.01f0, kw...),
    "vectorized_solve, end points" => kw -> DiffEqGPU.vectorized_solve(probs, prob, GPUTsit5(); dt = 0.01f0, save_everystep = false, kw...),
)

selected(us, idxs) = map(u -> u[idxs], us)
# A trajectory's column is written up to its last save; the rows after it stay uninitialized.
written(ts, us) = [us[begin:findlast(!=(first(ts)), view(ts, :, k)), k] for k in axes(us, 2)]

@testset "$name, save_idxs = $(repr(idxs))" for (name, solve_batch) in kernel_solves, idxs in (2, [3, 1], SVector(1, 3), (2, 3))
    ts, us = map(Array, solve_batch((;)))
    sub_ts, sub_us = map(Array, solve_batch((; save_idxs = idxs)))
    static = idxs isa Integer ? idxs : SVector{length(idxs)}(Tuple(idxs))
    @test eltype(sub_us) === (idxs isa Integer ? Float32 : SVector{length(idxs), Float32})
    @test sub_ts == ts
    @test written(sub_ts, sub_us) ≈ map(u -> selected(u, static), written(ts, us))
end

@testset "save_idxs outside the state" begin
    @test_throws BoundsError DiffEqGPU.vectorized_asolve(probs, prob, GPUTsit5(); save_idxs = 4)
    @test_throws BoundsError DiffEqGPU.vectorized_solve(probs, prob, GPUTsit5(); dt = 0.01f0, save_idxs = [0, 1])
end

const ensemble_prob = EnsembleProblem(prob; prob_func = (prob, ctx) -> remake(prob; p = SVector(10.0f0, ρs[ctx.sim_id], 8.0f0 / 3)), safetycopy = false)
ensemble(alg; kwargs...) = solve(ensemble_prob, GPUTsit5(), alg; trajectories = length(ρs), dt = 0.01f0, saveat = 0.25f0, kwargs...)

@testset "EnsembleGPUKernel, save_idxs = $(repr(idxs))" for idxs in (2, [3, 1])
    alg = EnsembleGPUKernel(backend)
    full = ensemble(alg)
    sub = ensemble(alg; save_idxs = idxs)
    @test length(sub.u) == length(full.u)
    for (s, f) in zip(sub.u, full.u)
        @test s.t == f.t
        @test s.u ≈ selected(f.u, idxs)
        @test s.retcode == f.retcode
    end
end

@testset "save_idxs with CPU offloading" begin
    @test_throws ArgumentError ensemble(EnsembleGPUKernel(backend, 0.5); save_idxs = 2)
end

@testset "Array ensembles reject save_idxs" begin
    @test_throws ArgumentError solve(ensemble_prob, Tsit5(), EnsembleCPUArray(); trajectories = 2, save_idxs = 1)
    @test_throws ArgumentError DiffEqGPU.vectorized_map_solve([prob, prob], Tsit5(), EnsembleCPUArray(), 1:2, true; save_idxs = 1)
end

@testset "Symbolic save_idxs" begin
    @parameters σ ρ β
    @variables x(t) y(t) z(t)
    @mtkcompile sys = System([D(x) ~ σ * (y - x), D(y) ~ x * (ρ - z) - y, D(z) ~ x * y - β * z], t)
    static_constructor(values) = SVector{length(values)}(values)
    mtk_prob = ODEProblem{false, SciMLBase.FullSpecialize}(
        sys, [x => 1.0f0, y => 0.0f0, z => 0.0f0, σ => 10.0f0, ρ => 28.0f0, β => 8.0f0 / 3], (0.0f0, 1.0f0);
        u0_constructor = static_constructor, p_constructor = static_constructor
    )
    mtk_ensemble = EnsembleProblem(mtk_prob; safetycopy = false)
    mtk_solve(; kwargs...) = solve(mtk_ensemble, GPUTsit5(), EnsembleGPUKernel(backend); trajectories = 2, dt = 0.01f0, saveat = 0.25f0, kwargs...)
    index(var) = ModelingToolkit.SymbolicIndexingInterface.variable_index(sys, var)
    full = mtk_solve()
    @test mtk_solve(; save_idxs = [z, x]).u[1].u ≈ selected(full.u[1].u, SVector(index(z), index(x)))
    @test mtk_solve(; save_idxs = y).u[1].u ≈ selected(full.u[1].u, index(y))
end

# The SDE kernels need device random numbers, which only the CUDA group tests.
if GROUP == "CUDA"
    using StochasticDiffEq
    @testset "SDE, $alg, save_idxs = 2" for alg in (GPUEM(), GPUSIEA())
        sde_prob = SDEProblem((u, p, t) -> SVector(u[1], -u[2]), (u, p, t) -> 0.1f0 * u, SVector(0.5f0, 1.0f0), (0.0f0, 1.0f0); seed = 123)
        sde_solve(; kwargs...) = solve(
            EnsembleProblem(sde_prob), alg, EnsembleGPUKernel(backend, 0.0);
            trajectories = 4, dt = 1.0f0 / 64, adaptive = false, kwargs...
        )
        full = sde_solve()
        sub = sde_solve(; save_idxs = 2)
        @test all(s.u ≈ selected(f.u, 2) for (s, f) in zip(sub.u, full.u))
    end
end
