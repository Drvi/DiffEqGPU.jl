module CUDAExt
using CUDA: CUDA, CUDABackend
import DiffEqGPU

function DiffEqGPU.EnsembleGPUArray(cpu_offload::Float64)
    return DiffEqGPU.EnsembleGPUArray(CUDABackend(), cpu_offload)
end
DiffEqGPU.maxthreads(::CUDABackend) = 256
DiffEqGPU.maybe_prefer_blocks(::CUDABackend) = CUDABackend(; prefer_blocks = true)

# cuBLAS chooses its own launch configuration.
function DiffEqGPU.lufact!(::CUDABackend, W; workgroupsize::Union{Nothing, Int} = nothing)
    CUDA.CUBLAS.getrf_strided_batched!(W, false)
    return nothing
end

end
