// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2017-2023 ILGPU Project
//                                    www.ilgpu.net
//
// File: ArrayView.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Frontend.Intrinsic;
using ILGPU.Resources;
using ILGPU.Runtime;
using System;
using System.Diagnostics;
using System.Runtime.CompilerServices;

namespace ILGPU
{
    /// <summary>
    /// An abstract untyped basic array view.
    /// </summary>
    public interface IArrayView
    {
        /// <summary>
        /// Returns the underlying managed buffer.
        /// </summary>
        /// <remarks>This property is not supported on accelerators.</remarks>
        MemoryBuffer Buffer { get; }

        /// <summary>
        /// Returns true if this view points to a valid location.
        /// </summary>
        bool IsValid { get; }

        /// <summary>
        /// Returns the length of this array view.
        /// </summary>
        long Length { get; }

        /// <summary>
        /// Returns the element size.
        /// </summary>
        int ElementSize { get; }

        /// <summary>
        /// Returns the length of this array view in bytes.
        /// </summary>
        long LengthInBytes { get; }
    }

    /// <summary>
    /// Tells a backend in one call, without boxing a view, what it needs to bind a 1D view.
    /// </summary>
    public interface IArrayViewBinding
    {
        /// <summary>
        /// Returns where the elements of this view are.
        /// </summary>
        /// <param name="buffer">The underlying buffer.</param>
        /// <param name="index">The first element, counted from the start of the buffer.</param>
        /// <param name="length">The number of elements.</param>
        /// <remarks>This method is not supported on accelerators.</remarks>
        void GetBinding(out MemoryBuffer buffer, out long index, out long length);
    }

    /// <summary>
    /// Tells a backend the extents and strides of a 2D or 3D view.
    /// </summary>
    public interface IArrayViewShape
    {
        /// <summary>
        /// Returns the numbers behind the view's pointer in the order of its fields inside a kernel: the extents (X, Y and
        /// Z), then the fields of its stride (<c>Stride2D.DenseX</c> has one, the Y stride; <c>Stride2D.General</c> has two).
        /// </summary>
        /// <param name="rank">The number of extents.</param>
        /// <remarks>This method is not supported on accelerators.</remarks>
        int[] GetShape(out int rank);
    }

    /// <summary>
    /// Represents a contiguous array view.
    /// </summary>
    public interface IContiguousArrayView : IArrayView
    {
        /// <summary>
        /// Returns the index pointing into the parent buffer.
        /// </summary>
        /// <remarks>This property is not supported on accelerators.</remarks>
        long Index { get; }

        /// <summary>
        /// Returns the index in bytes of the given view.
        /// </summary>
        /// <returns>The index in bytes of the given view.</returns>
        /// <remarks>This property is not supported on accelerators.</remarks>
        long IndexInBytes { get; }

        /// <summary>
        /// Returns the raw array view pointing to this view.
        /// </summary>
        /// <returns>The raw array view.</returns>
        /// <remarks>This method is not supported on accelerators.</remarks>
        ArrayView<byte> AsRawArrayView();
    }

    /// <summary>
    /// An abstract typed array view used for generic constraints.
    /// </summary>
    /// <typeparam name="T">The element type.</typeparam>
    public interface IArrayView<T> : IArrayView
        where T : unmanaged
    { }

    /// <summary>
    /// Represents a contiguous array view.
    /// </summary>
    public interface IContiguousArrayView<T> : IArrayView<T>, IContiguousArrayView
        where T : unmanaged
    { }

    /// <summary>
    /// An array view that uses an n-Dimensional stride.
    /// </summary>
    /// <typeparam name="T">The element type.</typeparam>
    /// <typeparam name="TStrideIndex">The underlying stride dimension index.</typeparam>
    /// <typeparam name="TStride">The stride type.</typeparam>
    public interface IStridedArrayView<T, TStrideIndex, TStride> : IArrayView<T>
        where T : unmanaged
        where TStrideIndex : struct, IGenericIndex<TStrideIndex>
        where TStride : struct, IStride<TStrideIndex>
    {
        /// <summary>
        /// Returns the current stride.
        /// </summary>
        TStride Stride { get; }
    }

    /// <summary>
    /// Represents an abstract array view.
    /// </summary>
    /// <typeparam name="T">The element type.</typeparam>
    /// <typeparam name="TIndex">The index type.</typeparam>
    public interface IArrayView<T, TIndex> : IArrayView
        where T : unmanaged
        where TIndex : struct, IGenericIndex<TIndex>
    {
        /// <summary>
        /// Returns the extent of this view.
        /// </summary>
        TIndex Extent { get; }

        /// <summary>
        /// Access the element at the given index.
        /// </summary>
        /// <param name="index">The element index.</param>
        /// <returns>The element at the given index.</returns>
        ref T this[TIndex index] { get; }
    }

    /// <summary>
    /// Represents an abstract array view.
    /// </summary>
    /// <typeparam name="T">The element type.</typeparam>
    /// <typeparam name="TIndex">The 32-bit index type.</typeparam>
    /// <typeparam name="TLongIndex">The 64-bit index type.</typeparam>
    /// <typeparam name="TStride">The stride type.</typeparam>
    public interface IArrayView<T, TIndex, TLongIndex, TStride> :
        IArrayView<T, TLongIndex>,
        IStridedArrayView<T, TIndex, TStride>
        where T : unmanaged
        where TIndex : struct, IIntIndex<TIndex, TLongIndex>
        where TLongIndex : struct, ILongIndex<TLongIndex, TIndex>
        where TStride : struct, IStride<TIndex>
    {
        /// <summary>
        /// Returns the 32-bit length of this array view.
        /// </summary>
        int IntLength { get; }

        /// <summary>
        /// Returns the 32-bit extent of this view.
        /// </summary>
        TIndex IntExtent { get; }

        /// <summary>
        /// Access the element at the given index.
        /// </summary>
        /// <param name="index">The element index.</param>
        /// <returns>The element at the given index.</returns>
        ref T this[TIndex index] { get; }
    }

    /// <summary>
    /// Represents a generic view to a contiguous chunk of memory.
    /// </summary>
    /// <typeparam name="T">The element type.</typeparam>
    [DebuggerTypeProxy(typeof(DebugArrayView<>))]
    [DebuggerDisplay("Extent = {Extent}, Length = {Length}")]
    public readonly struct ArrayView<T> :
        IArrayView<T, Index1D, LongIndex1D, Stride1D.Dense>,
        IContiguousArrayView<T>,
        IArrayViewBinding
        where T : unmanaged
    {
        #region Static

        // NO static fields on this generic STRUCT (2026-10-07). A static constructor on a generic view struct is one of the
        // ingredients of a Mono WASM AOT fault: once a bound delegate exists to a runtime-instantiated generic method whose
        // signature carries a generic struct wrapping the view (ILGPU builds exactly that launcher for every grid-stride body
        // - CreateInitializer, CreateScan, reductions), shared generic AOT code calling HasNoData on the view jumps to a
        // target with the wrong signature ("RuntimeError: function signature mismatch") or asserts in interp.c:2737. Reduced
        // to an ILGPU-free repro; the same repro passes once the statics are properties. The values live in the generic
        // static CLASS ArrayViewStatics<T> (computed once, as before); these forward to it.

        /// <summary>
        /// Represents the native size of a single element.
        /// </summary>
        public static int ElementSize => ArrayViewStatics<T>.ElementSize;

        /// <summary>
        /// The number of bits a single element occupies in a buffer. Equals
        /// <see cref="ElementSize"/> * 8 for every whole-byte type; a type annotated with
        /// <see cref="PackedBitsAttribute"/> (the 4-bit Int4 / UInt4 / Float4E2M1) reports its
        /// packed width (4), so the buffer allocates ceil(N * BitsPerElement / 8) bytes (2/byte).
        /// </summary>
        public static int BitsPerElement => ArrayViewStatics<T>.BitsPerElement;

        /// <summary>
        /// Represents an empty view that is not valid and has a length of 0 elements.
        /// </summary>
        public static ArrayView<T> Empty => default;

        #endregion

        #region Instance

        /// <summary>
        /// Constructs a new array view.
        /// </summary>
        /// <param name="source">The source.</param>
        /// <param name="index">The base index.</param>
        /// <param name="length">The extent (number of elements).</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        [NotInsideKernel]
        public ArrayView(MemoryBuffer source, long index, long length)
        {
            HostCheck.Assert(index >= 0L, "Index out of range");
            HostCheck.Assert(length >= 0L, "Length out of range");

            Buffer = source;
            Index = index;
            Length = length;
        }

        #endregion

        #region Properties

        /// <summary>
        /// Returns the associated buffer.
        /// </summary>
        /// <remarks>This property is not supported on accelerators.</remarks>
        internal MemoryBuffer Buffer { get; }

        /// <summary>
        /// A private interface implementation of the <see cref="Buffer"/> property.
        /// </summary>
        /// <remarks>This property is not supported on accelerators.</remarks>
        readonly MemoryBuffer IArrayView.Buffer => Buffer;

        /// <summary>
        /// Returns the index of this view.
        /// </summary>
        internal long Index { get; }

        /// <summary>
        /// Returns the index pointing into the parent buffer.
        /// </summary>
        /// <remarks>This property is not supported on accelerators.</remarks>
        readonly long IContiguousArrayView.Index
        {
            [NotInsideKernel]
            get => Index;
        }

        /// <summary>
        /// Returns the index in bytes of the given view.
        /// </summary>
        /// <returns>The index in bytes of the given view.</returns>
        /// <remarks>This property is not supported on accelerators.</remarks>
        readonly long IContiguousArrayView.IndexInBytes
        {
            [NotInsideKernel]
            get => GetIndexInBytes();
        }

        /// <inheritdoc/>
        [NotInsideKernel]
        readonly void IArrayViewBinding.GetBinding(out MemoryBuffer buffer, out long index, out long length)
        {
            buffer = Buffer;
            index = Index;
            length = Length;
        }

        /// <summary>
        /// Returns the statically known element size.
        /// </summary>
        readonly int IArrayView.ElementSize => ElementSize;

        /// <summary>
        /// Returns true if this view points to a valid location.
        /// </summary>
        public readonly bool IsValid
        {
            [ViewIntrinsic(ViewIntrinsicKind.IsValidView)]
            get => Buffer != null && Length > 0;
        }

        /// <summary>
        /// Ensures that the current view is a buffer in host memory (CPU, or Velocity - whose buffers are native host
        /// memory too, so a CPU-executed kernel can address them).
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private readonly void EnsureCPUBuffer() =>
            HostCheck.AssertOperation(
                Buffer.AcceleratorType is AcceleratorType.CPU or AcceleratorType.Velocity,
                "Cannot access a non-CPU buffer directly");

        /// <summary>
        /// Returns the extent of this view.
        /// </summary>
        public readonly LongIndex1D Extent
        {
            [ViewIntrinsic(ViewIntrinsicKind.GetViewLongExtent)]
            get => new LongIndex1D(Length);
        }

        /// <summary>
        /// Returns the dense stride of this view.
        /// </summary>
        public readonly Stride1D.Dense Stride
        {
            [ViewIntrinsic(ViewIntrinsicKind.GetStride)]
            get => new Stride1D.Dense();
        }

        /// <summary>
        /// Returns the extent of this view.
        /// </summary>
        public readonly Index1D IntExtent
        {
            [ViewIntrinsic(ViewIntrinsicKind.GetViewExtent)]
            get => Extent.ToIntIndex();
        }

        /// <summary>
        /// Returns the length of this array view.
        /// </summary>
        public readonly long Length
        {
            [ViewIntrinsic(ViewIntrinsicKind.GetViewLongLength)]
            get;
        }

        /// <summary>
        /// Returns the length of this array view.
        /// </summary>
        public readonly int IntLength
        {
            [ViewIntrinsic(ViewIntrinsicKind.GetViewLength)]
            get
            {
                IndexTypeExtensions.AssertIntIndexRange(Length);
                return (int)Length;
            }
        }

        /// <summary>
        /// Returns the length of this array view in bytes.
        /// </summary>
        public readonly long LengthInBytes
        {
            [ViewIntrinsic(ViewIntrinsicKind.GetViewLengthInBytes)]
            get => (Length * (long)BitsPerElement + 7) / 8;
        }

        /// <summary>
        /// Access the element at the given index.
        /// </summary>
        /// <param name="index">The element index.</param>
        /// <returns>The element at the given index.</returns>
        public readonly unsafe ref T this[Index1D index]
        {
            [MethodImpl(MethodImplOptions.AggressiveOptimization | MethodImplOptions.AggressiveInlining)]
            [ViewIntrinsic(ViewIntrinsicKind.GetViewElementAddressByIndex)]
            get => ref this[(long)index.X];
        }

        /// <summary>
        /// Access the element at the given index.
        /// </summary>
        /// <param name="index">The element index.</param>
        /// <returns>The element at the given index.</returns>
        public readonly unsafe ref T this[LongIndex1D index]
        {
            [MethodImpl(MethodImplOptions.AggressiveOptimization | MethodImplOptions.AggressiveInlining)]
            [ViewIntrinsic(ViewIntrinsicKind.GetViewElementAddressByIndex)]
            get => ref this[index.X];
        }

        /// <summary>
        /// Access the element at the given index.
        /// </summary>
        /// <param name="index">The element index.</param>
        /// <returns>The element at the given index.</returns>
        public readonly unsafe ref T this[int index]
        {
            [MethodImpl(MethodImplOptions.AggressiveOptimization | MethodImplOptions.AggressiveInlining)]
            [ViewIntrinsic(ViewIntrinsicKind.GetViewElementAddress)]
            get => ref this[(long)index];
        }

        /// <summary>
        /// Access the element at the given index.
        /// </summary>
        /// <param name="index">The element index.</param>
        /// <returns>The element at the given index.</returns>
        public readonly unsafe ref T this[long index]
        {
            [MethodImpl(MethodImplOptions.AggressiveOptimization | MethodImplOptions.AggressiveInlining)]
            [ViewIntrinsic(ViewIntrinsicKind.GetViewElementAddress)]
            get
            {
                HostCheck.AssertIndex(index >= 0 && index < Length, "Index out of range");
                EnsureCPUBuffer();
                // Packed sub-byte views (4-bit QInt4/QUInt4/Float4E2M1): the element lives in a
                // nibble that cannot be addressed by a managed ref, so decode it by value into a
                // per-thread scratch. (On GPU backends this whole body is replaced by the
                // GetViewElementAddress view-intrinsic and is never executed.)
                if (BitsPerElement < 8)
                    return ref LoadPackedElement(index);
                ref var ptr = ref LoadEffectiveAddress(index);
                return ref Unsafe.As<byte, T>(ref ptr);
            }
        }

        /// <summary>
        /// Decodes a packed sub-byte element (<see cref="BitsPerElement"/> &lt; 8) by value into
        /// the per-thread <see cref="ArrayViewStatics{T}.PackedElementScratch"/> and returns a ref to it. Used only by
        /// the CPU (IL) backend, which runs this managed body directly; the GPU backends lower the
        /// indexer to a nibble-addressing load and never reach here.
        /// </summary>
        /// <param name="index">The relative element index.</param>
        /// <returns>A ref to the thread-static scratch holding the decoded element.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private readonly unsafe ref T LoadPackedElement(long index)
        {
            // bit offset of the element within the buffer; byte = offset/8, shift = offset%8.
            long bitOffset = (Index + index) * BitsPerElement;
            long byteIndex = bitOffset >> 3;
            int shift = (int)(bitOffset & 7L);
            int mask = (1 << BitsPerElement) - 1;
            ref byte packedByte = ref Unsafe.Add(
                ref Unsafe.AsRef<byte>(Buffer.NativePtr.ToPointer()),
                (nint)byteIndex);
            // Keep only this element's bits in the low part of the byte; the consuming
            // conversion operator (e.g. QInt4->int) sign/zero-extends from there.
            byte raw = (byte)((packedByte >> shift) & mask);
            ArrayViewStatics<T>.PackedElementScratch = Unsafe.As<byte, T>(ref raw);
            return ref ArrayViewStatics<T>.PackedElementScratch;
        }

        #endregion

        #region Methods

        /// <summary>
        /// Returns the index in bytes of the given view.
        /// </summary>
        /// <returns>The index in bytes of the given view.</returns>
        /// <remarks>This method is not supported on accelerators.</remarks>
        [NotInsideKernel]
        internal readonly long GetIndexInBytes() => (Index * (long)BitsPerElement) / 8;

        /// <summary>
        /// Converts the given generic array view into a raw view of bytes.
        /// </summary>
        /// <returns>The raw array view.</returns>
        /// <remarks>This method is not supported on accelerators.</remarks>
        [NotInsideKernel]
        readonly ArrayView<byte> IContiguousArrayView.AsRawArrayView() =>
            new ArrayView<byte>(Buffer, GetIndexInBytes(), LengthInBytes);

        /// <summary>
        /// Computes the number of unaligned elements in this view while taking the given
        /// alignment into account.
        /// </summary>
        /// <param name="alignmentInBytes">The alignment in bytes.</param>
        /// <returns>The number of unaligned elements to skip.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private readonly long ComputeNumUnalignedElementsToSkip(int alignmentInBytes)
        {
            long alignmentOffset = Interop.ComputeAlignmentOffset(
                LoadEffectiveAddressAsPtr().ToInt64(),
                alignmentInBytes);
            return IntrinsicMath.Min(alignmentOffset / Interop.SizeOf<T>(), Length);
        }

        /// <summary>
        /// Aligns the current array view to the given alignment in bytes and returns a
        /// view spanning the initial unaligned parts of the current view and another
        /// view (main) spanning the remaining aligned elements of the current view.
        /// </summary>
        /// <param name="alignmentInBytes">The basic alignment in bytes.</param>
        /// <returns>
        /// The prefix and main views pointing to non-aligned and aligned sub-views of
        /// this view.
        /// </returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        [ViewIntrinsic(ViewIntrinsicKind.AlignTo)]
        internal readonly (ArrayView<T> Prefix, ArrayView<T> Main) AlignToInternal(
            int alignmentInBytes)
        {
            long elementsToSkip = ComputeNumUnalignedElementsToSkip(alignmentInBytes);
            return (
                new ArrayView<T>(Buffer, Index, elementsToSkip),
                new ArrayView<T>(
                    Buffer,
                    Index + elementsToSkip,
                    Length - elementsToSkip));
        }

        /// <summary>
        /// Performs an assertion check to verify the alignment of the given array view.
        /// </summary>
        /// <returns>The given input view.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        [ViewIntrinsic(ViewIntrinsicKind.AsAligned)]
        internal readonly ArrayView<T> AsAlignedInternal(int alignmentInBytes)
        {
            HostCheck.AssertOperation(
                ComputeNumUnalignedElementsToSkip(alignmentInBytes) == 0,
                RuntimeErrorMessages.InvalidlyAssumedPointerOrViewAlignment);
            return this;
        }

        /// <summary>
        /// Loads the effective address of the current view.
        /// </summary>
        /// <param name="index">The relative element index.</param>
        /// <returns>The effective address.</returns>
        /// <remarks>
        /// A packed sub-byte type (<see cref="BitsPerElement"/> &lt; 8) addresses the byte holding the element: its
        /// <see cref="ElementSize"/> is 1, but two 4-bit elements share a byte, so an element offset k is byte
        /// k * BitsPerElement / 8. <see cref="SubView(long, long)"/> only creates packed views that start on a byte.
        /// </remarks>
        [MethodImpl(MethodImplOptions.AggressiveOptimization | MethodImplOptions.AggressiveInlining)]
        internal readonly unsafe ref byte LoadEffectiveAddress(long index) =>
            ref BitsPerElement < 8
            ? ref Unsafe.Add(
                ref Unsafe.AsRef<byte>(Buffer.NativePtr.ToPointer()),
                (nint)((Index + index) * BitsPerElement / 8))
            : ref Interop.ComputeEffectiveAddress(
                ref Unsafe.AsRef<byte>(Buffer.NativePtr.ToPointer()),
                Index + index,
                ElementSize);

        /// <summary>
        /// Loads the effective address of the current view.
        /// </summary>
        /// <param name="index">The relative element index.</param>
        /// <returns>The effective address.</returns>
        /// <remarks>
        /// Integer arithmetic on the buffer's native pointer, the same address <see cref="LoadEffectiveAddress(long)"/>
        /// refers to. It was <c>new IntPtr(Unsafe.AsPointer(ref LoadEffectiveAddress(index)))</c>, and in the browser's
        /// .NET runtime (the Mono interpreter on wasm32) a caller's <c>(long)</c> of that result was WRONG once the call
        /// was inlined: <c>Unsafe.AsPointer</c> leaves a managed-pointer value, and the interpreter's <c>conv.i8</c> of a
        /// managed pointer on 32-bit emits its conversion without operands and without retyping the value
        /// (transform.c, <c>CEE_CONV_I8</c> / <c>STACK_TYPE_MP</c>, .NET 10.0.14 and main). Read as 8 bytes the result
        /// had the right low word and a garbage high word (SpawnDev.Codecs' sub-view copies, 2026-11-19); stored into a
        /// <c>long</c> local it aborted the runtime ("transform.c:1132", store-local type mismatch). An integer address
        /// never is a managed pointer, so every conversion of it is an ordinary one.
        /// </remarks>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal readonly IntPtr LoadEffectiveAddressAsPtr(long index) =>
            Buffer.NativePtr + (nint)(BitsPerElement < 8
                ? (Index + index) * BitsPerElement / 8
                : (Index + index) * ElementSize);

        /// <summary>
        /// Loads the effective address of the current view.
        /// </summary>
        /// <returns>The effective address.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal readonly unsafe ref byte LoadEffectiveAddress() =>
            ref LoadEffectiveAddress(0L);

        /// <summary>
        /// Loads the effective address of the current view.
        /// </summary>
        /// <returns>The effective address.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal readonly unsafe IntPtr LoadEffectiveAddressAsPtr() =>
            LoadEffectiveAddressAsPtr(0L);

        /// <summary>
        /// Returns a sub view of the current view starting at the given offset.
        /// </summary>
        /// <param name="index">The starting offset.</param>
        /// <returns>The new sub view.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        [ViewIntrinsic(ViewIntrinsicKind.GetSubViewImplicitLength)]
        public readonly ArrayView<T> SubView(long index)
        {
            HostCheck.Assert(index >= 0 && index <= Length, "Offset out of bounds");
            return SubView(index, Length - index);
        }

        /// <summary>
        /// Returns a sub view of the current view starting at the given offset.
        /// </summary>
        /// <param name="index">The starting offset.</param>
        /// <param name="subViewLength">The extent of the new sub view.</param>
        /// <returns>The new sub view.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        [ViewIntrinsic(ViewIntrinsicKind.GetSubView)]
        public readonly ArrayView<T> SubView(int index, int subViewLength) =>
            SubView((long)index, subViewLength);

        /// <summary>
        /// Returns a sub view of the current view starting at the given offset.
        /// </summary>
        /// <param name="index">The starting offset.</param>
        /// <param name="subViewLength">The extent of the new sub view.</param>
        /// <returns>The new sub view.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        [ViewIntrinsic(ViewIntrinsicKind.GetSubView)]
        public readonly ArrayView<T> SubView(long index, long subViewLength)
        {
            // As with a span, the empty rest at the end is a sub view, too
            HostCheck.Assert(index >= 0 && index <= Length, "Index out of bounds");
            HostCheck.Assert(
                subViewLength >= 0 && subViewLength <= Length - index,
                "Sub view out of range");
            index += Index;
            // A device pointer cannot start in the middle of a byte, and every backend passes a view to a kernel as
            // a pointer to its first element, so a packed sub-byte view must start on a byte (an even 4-bit offset).
            // In a kernel this method is replaced by the GetSubView intrinsic: the check runs on the host only.
            if (BitsPerElement < 8 && index * BitsPerElement % 8 != 0)
            {
                throw new ArgumentOutOfRangeException(
                    nameof(index),
                    $"A sub-view of a {BitsPerElement}-bit packed {typeof(T).Name} view must start on a byte " +
                    $"(element offset {index} is not a multiple of {8 / BitsPerElement}).");
            }
            return new ArrayView<T>(Buffer, index, subViewLength);
        }

        /// <summary>
        /// Casts the current array view into another array-view type.
        /// </summary>
        /// <typeparam name="TOther">The target type.</typeparam>
        /// <returns>The casted array view.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        [ViewIntrinsic(ViewIntrinsicKind.CastView)]
        public readonly ArrayView<TOther> Cast<TOther>()
            where TOther : unmanaged
        {
            // Computed in BITS, not ElementSize: a packed sub-byte view (QInt4, Float4E2M1) has ElementSize 1 but 4 bits per element,
            // and the old Index * ElementSize / NewElementSize gave a packed view of N nibbles a byte view of N bytes (twice the data,
            // past the buffer) starting at the wrong byte. For whole-byte types this is the same arithmetic as before.
            long startBits = Index * (long)BitsPerElement;
            int newBits = ArrayView<TOther>.BitsPerElement;
            // A view whose first element does not start on a TOther boundary has no exact TOther view: integer division used to
            // round the start DOWN silently, so float view at element 1 .Cast<long>() began at float 0 and every read was shifted
            // by 4 bytes. On a device the same cast is a misaligned pointer. Fail here instead. In a kernel this method is
            // replaced by the CastView intrinsic: the check runs on the host (and on the CPU backend, which runs the IL itself).
            if (startBits % newBits != 0)
            {
                throw new ArgumentException(
                    $"Cannot cast a {typeof(T).Name} view starting at element {Index} to {typeof(TOther).Name}: its first " +
                    $"element is at bit {startBits}, which is not a multiple of the {newBits}-bit {typeof(TOther).Name}. " +
                    $"Take the SubView after the Cast instead (cast the whole view, then sub-view in {typeof(TOther).Name} units).");
            }
            long newIndex = startBits / newBits;
            // A trailing partial TOther is dropped (as before): the view covers whole TOther elements only.
            long newExtent = Extent * BitsPerElement / newBits;
            return new ArrayView<TOther>(Buffer, newIndex, newExtent);
        }

        #endregion

        #region Object

        /// <summary>
        /// Returns the string representation of this view.
        /// </summary>
        /// <returns>The string representation of this view.</returns>
        /// <remarks>This method is not supported on accelerators.</remarks>
        [NotInsideKernel]
        public readonly override string ToString() => $"{Index} [{Length}]";

        #endregion

        #region Operators

        /// <summary>
        /// Converts the given specialized array view into a corresponding generic view.
        /// </summary>
        /// <returns>The corresponding generic view.</returns>
        public static implicit operator ArrayView1D<T, Stride1D.Dense>(
            ArrayView<T> view) =>
            new ArrayView1D<T, Stride1D.Dense>(view, view.Extent, default);

        /// <summary>
        /// Converts the given specialized array view into a corresponding generic view.
        /// </summary>
        /// <returns>The corresponding generic view.</returns>
        public static implicit operator ArrayView<T>(
            ArrayView1D<T, Stride1D.Dense> view) =>
            view.BaseView.SubView(0, view.Length);

        #endregion
    }

    /// <summary>
    /// The per-element-type values of <see cref="ArrayView{T}"/>, held by a static CLASS so the view struct itself carries
    /// no static fields (see the note in <see cref="ArrayView{T}"/>'s Static region).
    /// </summary>
    /// <typeparam name="T">The element type.</typeparam>
    internal static class ArrayViewStatics<T> where T : unmanaged
    {
        /// <summary>The native size of a single element.</summary>
        public static readonly int ElementSize = Interop.SizeOf<T>();

        /// <summary>Bits a single element occupies in a buffer (packed sub-byte types report their width).</summary>
        public static readonly int BitsPerElement =
            Attribute.GetCustomAttribute(typeof(T), typeof(PackedBitsAttribute))
                is PackedBitsAttribute packed && packed.Bits > 0
                ? packed.Bits
                : ElementSize * 8;

        /// <summary>
        /// Per-thread scratch element used by the CPU (IL) backend to return a by-value
        /// decoded element for packed sub-byte views (<see cref="BitsPerElement"/> &lt; 8).
        /// The managed ref model cannot address a nibble in place, so a packed read decodes
        /// the nibble into this scratch and returns a ref to it. Thread-static so concurrent
        /// CPU kernel threads do not clobber each other.
        /// </summary>
        [ThreadStatic]
        public static T PackedElementScratch;
    }
}
