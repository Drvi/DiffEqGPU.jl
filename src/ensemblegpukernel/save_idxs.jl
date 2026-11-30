# `save_idxs` for the kernel ensemble: each saved value is `u[save_idxs]` in place of the state `u`.
# A kernel needs a static selection: an integer reaches it as an `Int`, which saves a scalar time
# series as the common solver option does, and any other selection as an `SVector{M, Int}`.

# A trajectory's column of saved values. Saving `u` into it stores `u[idxs]`, so the integrators and
# callbacks, which save through `setindex!`, need no change.
struct SavedSubset{A, I}
    saved::A
    idxs::I
end
Base.@propagate_inbounds function Base.setindex!(s::SavedSubset, u, k)
    s.saved[k] = u[s.idxs]
    return s
end
Base.firstindex(s::SavedSubset) = firstindex(s.saved)
Base.lastindex(s::SavedSubset) = lastindex(s.saved)

@inline saved_column(saved, ::Nothing) = saved
@inline saved_column(saved, idxs) = SavedSubset(saved, idxs)

# The type of one saved value.
saved_type(u0, ::Nothing) = typeof(u0)
saved_type(u0, idxs) = typeof(u0[idxs])

"""
    kernel_save_idxs(prob, save_idxs)

Translate the common `save_idxs` solver option for a kernel: `nothing` (save every state), an `Int`,
or an `SVector{M, Int}`. `save_idxs` may be an integer, a vector or tuple of integers, or symbolic,
as SciMLBase's `get_save_idxs_and_saved_subsystem` accepts it. Indexes outside the state of `prob`
throw a `BoundsError` here rather than in the kernel.
"""
kernel_save_idxs(prob, ::Nothing) = nothing
function kernel_save_idxs(prob, save_idxs)
    idxs, _ = SciMLBase.get_save_idxs_and_saved_subsystem(prob, save_idxs)
    return _static_save_idxs(prob.u0, idxs)
end
_static_save_idxs(u0, ::Union{Nothing, Colon}) = nothing
function _static_save_idxs(u0, idx::Integer)
    checkbounds(u0, idx)
    return Int(idx)
end
function _static_save_idxs(u0, idxs)
    checkbounds(u0, collect(idxs))
    # The length is known only at run time, so the selection's type is too.
    return SVector{length(idxs), Int}(Tuple(idxs))
end

# The array ensembles integrate all trajectories as one matrix, whose `save_idxs` would select
# entries of that matrix rather than states of each trajectory.
function check_no_array_save_idxs(kwargs)
    get(kwargs, :save_idxs, nothing) === nothing ||
        throw(ArgumentError("`save_idxs` is supported by `EnsembleGPUKernel` and the kernel solves (`vectorized_solve`, `vectorized_asolve`), not by the array ensembles"))
    return nothing
end
