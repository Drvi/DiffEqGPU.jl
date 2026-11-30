using DiffEqGPU, StaticArrays, KernelAbstractions, LinearAlgebra, Test
include("../utils.jl")

# A diagonally dominant matrix, and the reversal permutation, whose zero diagonal needs row exchanges.
dominant(N, T) = SMatrix{N, N, T}([T(i == j ? 2N : sin(i + 2j)) for i in 1:N, j in 1:N])
reversal(N, T) = SMatrix{N, N, T}([T(i == N + 1 - j) for i in 1:N, j in 1:N])

@testset "linear_solve, $T, $N × $N" for T in (Float32, Float64), N in (1, 2, 3, 4, 8, 15, 20)
    b = SVector{N, T}(1:N)
    for A in (dominant(N, T), reversal(N, T))
        x = DiffEqGPU.linear_solve(A, b)
        @test x isa SVector{N, T}
        @test x ≈ Matrix(A) \ Vector(b)
    end
end

@testset "linear_solve with several right-hand sides" begin
    A, B = dominant(5, Float64), SMatrix{5, 2}(1.0:10.0)
    @test DiffEqGPU.linear_solve(A, B) ≈ Matrix(A) \ Matrix(B)
end

allocations(A, b) = (DiffEqGPU.linear_solve(A, b); @allocated DiffEqGPU.linear_solve(A, b))
@test allocations(dominant(20, Float64), SVector{20}(1.0:20.0)) == 0

@kernel function solve_kernel!(xs, A, b)
    i = @index(Global, Linear)
    @inbounds xs[i] = DiffEqGPU.linear_solve(A, b)
end

# A 32 × 32 solve in a kernel. Every backend runs Float32.
@testset "linear_solve in a kernel, $N × $N" for N in (8, 32)
    A, b = dominant(N, Float32), SVector{N, Float32}(1:N)
    xs = allocate(backend, SVector{N, Float32}, 64)
    solve_kernel!(backend)(xs, A, b; ndrange = length(xs))
    KernelAbstractions.synchronize(backend)
    expected = Matrix{Float64}(A) \ Vector{Float64}(b)
    @test all(x -> isapprox(x, expected; rtol = 1.0f-4), Array(xs))
end
