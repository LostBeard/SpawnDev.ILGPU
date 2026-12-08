using System;

namespace SpawnDev.ILGPU
{
    /// <summary>
    /// On a kernel's sub-word view parameter (<c>ArrayView&lt;byte&gt;</c>, <c>sbyte</c>, <c>short</c>, <c>ushort</c>,
    /// <c>Half</c>, <c>BFloat16</c>, FP8, FP4, packed 4-bit): a promise that no two invocations of one launch write elements
    /// that share a 4-byte word of this view at the same time. On WebGPU the view is then a plain <c>array&lt;u32&gt;</c>: its
    /// stores are a plain load / mask / store of the word and its loads plain, instead of <c>atomicOr</c> + <c>atomicAnd</c>
    /// and <c>atomicLoad</c> (SpawnDev 5.4.66).
    /// </summary>
    /// <remarks>
    /// <para>WGSL has no byte stores, so a sub-word store rewrites its whole u32 word. Without this promise the word is updated
    /// atomically, because two invocations storing neighbouring bytes would otherwise lose one of the stores; and a view
    /// declared atomic can only be read with <c>atomicLoad</c>. Measured on an RTX 4070 (Chrome), a latency-bound per-thread
    /// byte scratch (each access depending on the last) runs 1.7-1.9x slower than the same work on an int view
    /// (BackendTestBase.SubWordScratchCost); with this attribute it takes the int path's cost.</para>
    /// <para>🔴 The promise is the caller's. If two invocations DO write bytes of one word concurrently, one of the writes is
    /// lost, silently. Typical safe uses: a per-thread or per-workgroup-lane scratch region that starts on a 4-byte boundary
    /// and is a multiple of 4 bytes, or a kernel where each invocation writes whole words (4 consecutive bytes). NOT safe:
    /// one pixel per lane of a byte image (neighbouring lanes share words).</para>
    /// <para>Other backends store bytes natively and ignore it. On WebGPU it is not applied (the view stays atomic, which is
    /// always correct) when the view is passed by pointer to a non-inlined helper function, shares a coalesced binding, or is
    /// a field of a struct parameter.</para>
    /// </remarks>
    [AttributeUsage(AttributeTargets.Parameter, AllowMultiple = false, Inherited = false)]
    public sealed class ExclusiveWordWritesAttribute : Attribute
    {
    }
}
