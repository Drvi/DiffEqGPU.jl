using DiffEqGPU, StaticArrays, Adapt, OrdinaryDiffEq, Test

include("utils.jl")

# A workgroup size only changes how the backend schedules the trajectories, so every size must give
# the same times and states as the backend's default.

lorenz(u, p, t) = SVector(p[1] * (u[2] - u[1]), u[1] * (p[2] - u[3]) - u[2], u[1] * u[2] - p[3] * u[3])
const prob = ODEProblem{false}(lorenz, SVector(1.0f0, 0.0f0, 0.0f0), (0.0f0, 10.0f0), SVector(10.0f0, 28.0f0, 8.0f0 / 3))
const ρs = range(20.0f0, 30.0f0; length = 100)
const probs = adapt(backend, [DiffEqGPU.make_prob_compatible(remake(prob; p = SVector(10.0f0, ρ, 8.0f0 / 3))) for ρ in ρs])

asolve(; kwargs...) = map(Array, DiffEqGPU.vectorized_asolve(probs, prob, GPUTsit5(); dt = 0.01f0, saveat = 0.0f0:1.0f0:10.0f0, kwargs...))
fixed_solve(; kwargs...) = map(Array, DiffEqGPU.vectorized_solve(probs, prob, GPUTsit5(); dt = 0.01f0, save_everystep = false, kwargs...))

@testset "vectorized_asolve and vectorized_solve, workgroupsize = $w" for w in (1, 7, 32)
    @test asolve(; workgroupsize = w) == asolve()
    @test fixed_solve(; workgroupsize = w) == fixed_solve()
end

const ensemble_prob = EnsembleProblem(
    prob; prob_func = (prob, ctx) -> remake(prob; p = SVector(10.0f0, ρs[ctx.sim_id], 8.0f0 / 3)),
    safetycopy = false
)
kernel_states(alg) = [s.u for s in solve(ensemble_prob, GPUTsit5(), alg; trajectories = length(ρs), dt = 0.01f0, saveat = 1.0f0).u]

@testset "EnsembleGPUKernel(backend; workgroupsize)" begin
    @test EnsembleGPUKernel(backend).workgroupsize === nothing
    @test EnsembleGPUKernel(backend, 0.5; workgroupsize = 16).workgroupsize === 16
    @test EnsembleGPUKernel(backend, 0.5).cpu_offload === 0.5
    @test_throws ArgumentError EnsembleGPUKernel(backend; workgroupsize = 0)
    @test kernel_states(EnsembleGPUKernel(backend; workgroupsize = 7)) == kernel_states(EnsembleGPUKernel(backend))
end

# The array ensemble's kernels take Int64 arguments, which Metal and oneAPI reject.
if GROUP in ("CPU", "CUDA", "AMDGPU", "JLArrays")
    function lorenz!(du, u, p, t)
        du[1] = p[1] * (u[2] - u[1])
        du[2] = u[1] * (p[2] - u[3]) - u[2]
        du[3] = u[1] * u[2] - p[3] * u[3]
        return nothing
    end
    array_prob = EnsembleProblem(
        ODEProblem(lorenz!, Float32[1, 0, 0], (0.0f0, 10.0f0), Float32[10, 28, 8 / 3]);
        prob_func = (prob, ctx) -> remake(prob; p = Float32[10, ρs[ctx.sim_id], 8 / 3]), safetycopy = false
    )
    array_states(alg) = [s.u for s in solve(array_prob, Tsit5(), alg; trajectories = length(ρs), saveat = 1.0f0).u]

    @testset "EnsembleGPUArray(backend; workgroupsize)" begin
        @test EnsembleGPUArray(backend).workgroupsize === nothing
        @test EnsembleGPUArray(backend).cpu_offload === 0.2
        @test_throws ArgumentError EnsembleGPUArray(backend; workgroupsize = -1)
        @test array_states(EnsembleGPUArray(backend, 0.0; workgroupsize = 7)) == array_states(EnsembleGPUArray(backend, 0.0))
    end
end
