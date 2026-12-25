// ---------------------------------------------------------------------------------------
//                                    SpawnDev.ILGPU
//
// File: ShortenElementIndices.cs
//
// This file is part of the SpawnDev ILGPU fork and is distributed under the University of
// Illinois Open Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.IR.Rewriting;
using ILGPU.IR.Values;

namespace ILGPU.IR.Transformations
{
    /// <summary>
    /// Indexes a view with a 32-bit integer again where a kernel widened one to 64 bits.
    /// </summary>
    /// <remarks>
    /// For backends whose buffers have fewer than 2^31 elements (WebGPU, WebGL, Wasm). There
    /// <c>view[(long)u]</c> with a <c>uint</c> is the element <c>view[(int)u]</c>, without an
    /// emulated 64-bit number (WebGPU, WebGL) and in the shape the SIMD code looks for (Wasm).
    /// The other backends keep the 64-bit index: from 2^31 on it is not the signed 32-bit one.
    /// </remarks>
    public sealed class ShortenElementIndices : UnorderedTransformation
    {
        private static readonly Rewriter Rewriter = new Rewriter();

        static ShortenElementIndices()
        {
            Rewriter.Add<LoadElementAddress>(
                value => value.Offset.Resolve() is ConvertValue convert &&
                    convert.BasicValueType == BasicValueType.Int64 &&
                    convert.Value.BasicValueType == BasicValueType.Int32,
                (context, value) => context.ReplaceAndRemove(
                    value,
                    context.Builder.CreateLoadElementAddress(
                        value.Location,
                        value.Source,
                        value.Offset.ResolveAs<ConvertValue>()!.Value)));
        }

        /// <summary>Applies the transformation.</summary>
        protected override bool PerformTransformation(Method.Builder builder) =>
            Rewriter.Rewrite(builder.SourceBlocks, builder);
    }
}
