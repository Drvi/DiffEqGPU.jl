function alg_order(alg::Union{GPUODEAlgorithm, GPUSDEAlgorithm})
    error("Order is not defined for this algorithm")
end

alg_order(alg::GPUTsit5) = 5
alg_order(alg::GPUTsit5IController) = 5
alg_order(alg::GPUVern7) = 7
alg_order(alg::GPUVern9) = 9
alg_order(alg::GPURosenbrock23) = 2
alg_order(alg::GPURodas4) = 4
alg_order(alg::GPURodas5P) = 5
alg_order(alg::GPUKvaerno3) = 3
alg_order(alg::GPUKvaerno5) = 5

alg_order(alg::GPUEM) = 1
alg_order(alg::GPUSIEA) = 2

function finite_diff_jac(f, jac_prototype, x)
    dx = sqrt(eps(RecursiveArrayTools.recursive_bottom_eltype(x)))
    jac = MMatrix{size(x, 1), size(x, 1), eltype(x)}(1I)
    for i in eachindex(x)
        x_dx = convert(MArray, x)
        x_dx[i] = x_dx[i] + dx
        x_dx = convert(SArray, x_dx)
        jac[:, i] .= (f(x_dx) - f(x)) / dx
    end
    return convert(SMatrix, jac)
end

function alg_autodiff(alg::GPUODEAlgorithm)
    error("This algorithm does not have an autodifferentiation option defined.")
end

alg_autodiff(::GPUODEImplicitAlgorithm{AD}) where {AD} = AD

"""
    AdaptiveLimits(alg, T; dtmin = 1.0e-14, dtmax = Inf, maxiters = typemax(Int),
        beta1 = nothing, beta2 = nothing, qmax = nothing, qmin = nothing, gamma = nothing)

The step limits and the step-size controller of an adaptive `EnsembleGPUKernel` solve, in the
time type `T`. A step below `dtmin` throws `dt<dtmin`. No step is longer than `dtmax`. More than
`maxiters` steps throw. A controller constant left at `nothing` keeps the value of `alg`.
"""
struct AdaptiveLimits{T}
    dtmin::T
    dtmax::T
    maxiters::Int
    # beta1, beta2, qmax, qmin, gamma, qoldinit, qold
    controller::NTuple{7, T}
end

function AdaptiveLimits(
        alg, ::Type{T}; dtmin = 1.0e-14, dtmax = Inf, maxiters = typemax(Int),
        beta1 = nothing, beta2 = nothing, qmax = nothing, qmin = nothing, gamma = nothing
    ) where {T}
    b1, b2, qmx, qmn, g, qoldinit, qold = build_adaptive_controller_cache(alg, T)
    controller = (
        T(something(beta1, b1)), T(something(beta2, b2)), T(something(qmax, qmx)),
        T(something(qmin, qmn)), T(something(gamma, g)), qoldinit, qold,
    )
    return AdaptiveLimits{T}(T(dtmin), T(dtmax), Int(maxiters), controller)
end

# Packed like the scalar kernel arguments: GPU reverse kernels take no active arguments.
function _pack_kernel_scalar(backend, x::AdaptiveLimits)
    return within_autodiff() ? _kernel_transfer(backend, fill(x)) : x
end
_pack_kernel_scalar(::CPU, x::AdaptiveLimits) = x
