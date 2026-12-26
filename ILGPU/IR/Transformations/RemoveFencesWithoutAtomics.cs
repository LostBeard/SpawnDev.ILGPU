// ---------------------------------------------------------------------------------------
//                                    SpawnDev.ILGPU
//
// File: RemoveFencesWithoutAtomics.cs
//
// This file is part of the SpawnDev ILGPU fork and is distributed under the University of
// Illinois Open Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.IR.Rewriting;
using ILGPU.IR.Values;

namespace ILGPU.IR.Transformations
{
    /// <summary>
    /// Removes every <see cref="MemoryBarrier"/> (<see cref="MemoryFence"/>) from a kernel that uses no atomics, for
    /// backends that have barriers but no fences (WebGPU).
    /// </summary>
    /// <remarks>
    /// A fence orders the memory accesses of one thread as other threads see them. For another thread to know that
    /// something was written it needs an atomic or a barrier, and a barrier orders the memory by itself: in a kernel
    /// without atomics a fence has no effect.
    /// </remarks>
    public sealed class RemoveFencesWithoutAtomics : UnorderedTransformation<bool>
    {
        private static readonly Rewriter Rewriter = new Rewriter();

        static RemoveFencesWithoutAtomics()
        {
            Rewriter.Add<MemoryBarrier>((context, value) => context.Remove(value));
        }

        /// <summary>
        /// True, if the kernel or a function it calls uses atomics.
        /// </summary>
        protected override bool CreateIntermediate(in MethodCollection methods)
        {
            foreach (var method in methods)
            {
                foreach (var block in method.Blocks)
                {
                    foreach (var entry in block)
                    {
                        if (entry.Value is AtomicValue)
                            return true;
                    }
                }
            }
            return false;
        }

        /// <summary>
        /// Performs no operation.
        /// </summary>
        protected override void FinishProcessing(bool usesAtomics) { }

        /// <summary>
        /// Removes all fences of the given method if there are no atomics.
        /// </summary>
        protected override bool PerformTransformation(
            Method.Builder builder,
            bool usesAtomics) =>
            !usesAtomics && Rewriter.Rewrite(builder.SourceBlocks, builder);
    }
}
