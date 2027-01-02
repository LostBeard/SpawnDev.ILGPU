// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2027 SpawnDev
//
// File: CudaGrowingBuffer.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;

namespace ILGPU.Runtime.Cuda
{
    /// <summary>
    /// A buffer that grows and shrinks where it is. The addresses of its full length are reserved once and never change, and device memory is put behind them from the
    /// beginning on, as much as is needed. Views, launched kernels and recorded graphs (<see cref="CudaGraph"/>) stay valid when it grows, and nothing is copied.
    /// Made by <see cref="CudaGrowingBufferExtensions.AllocateGrowing1D{T}"/>.
    /// </summary>
    /// <remarks>
    /// <para>The view has the full length, and only its first <see cref="MappedLength"/> elements are there. Copies and fills that reach further throw. A KERNEL that reads or writes
    /// further is an illegal address for the card: CUDA gives up the whole context, and every later call on the accelerator fails. So <see cref="Grow"/> comes before the launch.</para>
    /// <para>Uses CUDA's virtual memory management (cuMemAddressReserve, cuMemCreate, cuMemMap). MEASURED 2027-01-01, RTX 2060 on Windows, pieces of 2 MB and more: 64 MB more take 0.4 to 1.5 ms, 512 MB 3 to 5,
    /// giving 512 MB back 5 to 7; growing disturbs no kernel that runs, and kernels are as fast as on an ordinary buffer.</para>
    /// </remarks>
    /// <typeparam name="T">The element type.</typeparam>
    public sealed class CudaGrowingBuffer1D<T> : MemoryBuffer1D<T, Stride1D.Dense>
        where T : unmanaged
    {
        private readonly CudaGrowingMemory memory;

        internal CudaGrowingBuffer1D(CudaAccelerator accelerator, CudaGrowingMemory memory, long length)
            : base(accelerator, new ArrayView1D<T, Stride1D.Dense>(new ArrayView<T>(memory, 0, length), length, default))
        {
            this.memory = memory;
        }

        /// <summary>How many elements from the beginning on are there.</summary>
        public long MappedLength => Math.Min(Length, memory.MappedBytes / ElementSize);

        /// <inheritdoc/>
        public override long HeldBytes => memory.MappedBytes;

        /// <summary>
        /// Makes sure that the first <paramref name="length"/> elements are there; does nothing when they are. What is added has no defined content. Waits for nothing that runs.
        /// </summary>
        /// <param name="length">The number of elements, at most the buffer's length.</param>
        /// <exception cref="CudaException">The device has no room. The buffer is as it was: make room and call again.</exception>
        public void Grow(long length) => memory.Grow(BytesOf(length));

        /// <summary>
        /// Gives back what lies behind the first <paramref name="length"/> elements, as far as it is whole pieces. Waits until the device has done all its work first, because a kernel may still read it.
        /// </summary>
        /// <param name="length">The number of elements that stay.</param>
        /// <returns>The bytes that were given back.</returns>
        public long Shrink(long length) => memory.Shrink(BytesOf(length));

        private long BytesOf(long length) => length < 0 || length > Length
            ? throw new ArgumentOutOfRangeException(nameof(length), $"{length} of {Length} elements")
            : length * ElementSize;
    }

    /// <summary>Makes buffers that grow.</summary>
    public static class CudaGrowingBufferExtensions
    {
        /// <summary>Whether <see cref="AllocateGrowing1D{T}"/> works on this accelerator: the driver and the device have CUDA's virtual memory management.</summary>
        public static bool SupportsGrowingBuffers(this Accelerator accelerator) =>
            accelerator is CudaAccelerator cuda && CudaVirtualMemory.Supports(cuda);

        /// <summary>
        /// Makes a buffer with the addresses for <paramref name="length"/> elements and memory for the first <paramref name="mapped"/> of them.
        /// </summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <param name="accelerator">The accelerator.</param>
        /// <param name="length">The most elements it can ever hold. Costs addresses, no memory.</param>
        /// <param name="mapped">The elements that are there from the start.</param>
        /// <param name="pieceBytes">Memory is added in pieces of at most this size, rounded up to the device's granularity (2 MB), and given back in whole pieces. 0: 32 MB.</param>
        /// <exception cref="NotSupportedException"><see cref="SupportsGrowingBuffers"/> is false.</exception>
        public static CudaGrowingBuffer1D<T> AllocateGrowing1D<T>(this CudaAccelerator accelerator, long length, long mapped, long pieceBytes = 0)
            where T : unmanaged
        {
            if (length < 1)
                throw new ArgumentOutOfRangeException(nameof(length));
            if (mapped < 0 || mapped > length)
                throw new ArgumentOutOfRangeException(nameof(mapped));
            if (pieceBytes < 0)
                throw new ArgumentOutOfRangeException(nameof(pieceBytes));
            if (!CudaVirtualMemory.Supports(accelerator))
                throw new NotSupportedException($"{accelerator.Name} or its driver has no virtual memory management (cuMemMap)");
            var memory = new CudaGrowingMemory(accelerator, length, Interop.SizeOf<T>(), pieceBytes == 0 ? 32L << 20 : pieceBytes);
            try
            {
                memory.Grow(mapped * Interop.SizeOf<T>());
                return new CudaGrowingBuffer1D<T>(accelerator, memory, length);
            }
            catch
            {
                memory.Dispose();
                throw;
            }
        }
    }

    /// <summary>The reserved addresses of a growing buffer and the pieces of memory behind them.</summary>
    internal sealed class CudaGrowingMemory : MemoryBuffer
    {
        private readonly CudaAccelerator cuda;
        private readonly long granularity;
        private readonly long pieceBytes;
        private readonly long reservedBytes;
        private readonly Stack<(long Bytes, ulong Handle)> pieces = new Stack<(long, ulong)>();

        public CudaGrowingMemory(CudaAccelerator accelerator, long length, int elementSize, long pieceBytes)
            : base(accelerator, length, elementSize)
        {
            cuda = accelerator;
            using var binding = accelerator.BindScoped();
            granularity = CudaVirtualMemory.Granularity(accelerator);
            this.pieceBytes = RoundUp(pieceBytes);
            reservedBytes = RoundUp(LengthInBytes);
            NativePtr = CudaVirtualMemory.Reserve(reservedBytes);
        }

        public long MappedBytes { get; private set; }

        public override long HeldBytes => MappedBytes;

        private long RoundUp(long bytes) => checked(bytes + granularity - 1) / granularity * granularity;

        public void Grow(long bytes)
        {
            ObjectDisposedException.ThrowIf(IsDisposed, this);
            long lacks = RoundUp(bytes) - MappedBytes;
            if (lacks <= 0)
                return;
            CudaRecordingThread.Verify("grow a buffer");
            long before = MappedBytes;
            using var binding = cuda.BindScoped();
            cuda.PrepareAllocation(lacks);
            try
            {
                while (lacks > 0)
                {
                    long piece = Math.Min(lacks, pieceBytes);
                    var error = TryAdd(piece);
                    if (error == CudaError.CUDA_ERROR_OUT_OF_MEMORY && cuda.ReclaimRegistry != null &&
                        MemoryPressure.ReclaimAfterFailure(cuda, lacks))
                    {
                        error = TryAdd(piece);
                    }
                    CudaException.ThrowIfFailed(error);
                    lacks -= piece;
                }
            }
            catch
            {
                // All or nothing. The new pieces were never used, so nothing has to be waited for.
                while (MappedBytes > before)
                    Remove();
                throw;
            }
        }

        public long Shrink(long bytes)
        {
            ObjectDisposedException.ThrowIf(IsDisposed, this);
            if (pieces.Count == 0 || MappedBytes - pieces.Peek().Bytes < bytes)
                return 0;
            CudaRecordingThread.Verify("shrink a buffer");
            long before = MappedBytes;
            using var binding = cuda.BindScoped();
            cuda.Synchronize();
            while (pieces.Count > 0 && MappedBytes - pieces.Peek().Bytes >= bytes)
                Remove();
            return before - MappedBytes;
        }

        private CudaError TryAdd(long bytes)
        {
            var error = CudaVirtualMemory.Map(cuda, new IntPtr(NativePtr.ToInt64() + MappedBytes), bytes, out ulong handle);
            if (error == CudaError.CUDA_SUCCESS)
            {
                pieces.Push((bytes, handle));
                MappedBytes += bytes;
                cuda.TrackChange(this, bytes);
            }
            return error;
        }

        private void Remove()
        {
            var (bytes, handle) = pieces.Peek();
            CudaException.ThrowIfFailed(
                CudaVirtualMemory.Unmap(new IntPtr(NativePtr.ToInt64() + MappedBytes - bytes), bytes, handle));
            pieces.Pop();
            MappedBytes -= bytes;
            cuda.TrackChange(this, -bytes);
        }

        // A kernel that reaches behind the end ends the context; a copy or a fill can still be told.
        private void Check(in ArrayView<byte> view)
        {
            long end = NativePtr.ToInt64() + MappedBytes, first = view.LoadEffectiveAddressAsPtr().ToInt64();
            if (ReferenceEquals(view.Buffer, this) && first + view.LengthInBytes > end)
            {
                throw new ArgumentOutOfRangeException(
                    nameof(view),
                    $"bytes {first - NativePtr.ToInt64()} to {first - NativePtr.ToInt64() + view.LengthInBytes} of a growing buffer that has {MappedBytes} of them now");
            }
        }

        protected internal override void MemSet(AcceleratorStream stream, byte value, in ArrayView<byte> targetView)
        {
            Check(targetView);
            CudaMemoryBuffer.CudaMemSet(stream as CudaStream, value, targetView);
        }

        protected internal override void CopyFrom(AcceleratorStream stream, in ArrayView<byte> sourceView, in ArrayView<byte> targetView)
        {
            Check(targetView);
            CudaMemoryBuffer.CudaCopy(stream as CudaStream, sourceView, targetView);
        }

        protected internal override void CopyTo(AcceleratorStream stream, in ArrayView<byte> sourceView, in ArrayView<byte> targetView)
        {
            Check(sourceView);
            CudaMemoryBuffer.CudaCopy(stream as CudaStream, sourceView, targetView);
        }

        protected override void DisposeAcceleratorObject(bool disposing)
        {
            if (NativePtr == IntPtr.Zero)
                return;
            // as for cuMemFree: the driver would end the process
            CudaRecordingThread.Verify("free memory");
            // cuMemFree waits for the work that may use its memory; of cuMemUnmap the documentation does not say so
            var error = CudaError.CUDA_SUCCESS;
            try
            {
                cuda.WaitForAllWork();
            }
            catch (CudaException)
            {
                // a context that is lost has no work left; the addresses are given back all the same
            }
            while (pieces.Count > 0)
            {
                var (bytes, handle) = pieces.Pop();
                MappedBytes -= bytes;
                var unmapped = CudaVirtualMemory.Unmap(new IntPtr(NativePtr.ToInt64() + MappedBytes), bytes, handle);
                if (error == CudaError.CUDA_SUCCESS)
                    error = unmapped;
            }
            var freed = CudaVirtualMemory.Free(NativePtr, reservedBytes);
            if (error == CudaError.CUDA_SUCCESS)
                error = freed;
            NativePtr = IntPtr.Zero;
            try
            {
                CudaException.VerifyDisposed(disposing, error);
            }
            catch (CudaException)
            {
                // as CudaMemoryBuffer: one bad buffer must not keep the others from being disposed of
            }
        }
    }

    /// <summary>CUDA's virtual memory management, resolved from the driver that is loaded already.</summary>
    internal static unsafe class CudaVirtualMemory
    {
        private const int SupportedAttribute = 102;     // CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED
        private const int Pinned = 1;                   // CU_MEM_ALLOCATION_TYPE_PINNED
        private const int OnDevice = 1;                 // CU_MEM_LOCATION_TYPE_DEVICE
        private const int ReadWrite = 3;                // CU_MEM_ACCESS_FLAGS_PROT_READWRITE

        // CUmemAllocationProp
        [StructLayout(LayoutKind.Sequential)]
        private struct AllocationProperties
        {
            public int Type;
            public int HandleTypes;             // CU_MEM_HANDLE_TYPE_NONE: for this process alone
            public int LocationType;
            public int LocationId;
            public IntPtr Win32HandleMetaData;
            public byte CompressionType;
            public byte GpuDirectRdmaCapable;
            public ushort Usage;
            public uint Reserved;
        }

        // CUmemAccessDesc
        [StructLayout(LayoutKind.Sequential)]
        private struct AccessDescription
        {
            public int LocationType;
            public int LocationId;
            public int Flags;
        }

        private static readonly delegate* unmanaged[Cdecl]<int*, int, int, CudaError> cuDeviceGetAttribute;
        private static readonly delegate* unmanaged[Cdecl]<nuint*, AllocationProperties*, int, CudaError> cuMemGetAllocationGranularity;
        private static readonly delegate* unmanaged[Cdecl]<IntPtr*, nuint, nuint, IntPtr, ulong, CudaError> cuMemAddressReserve;
        private static readonly delegate* unmanaged[Cdecl]<IntPtr, nuint, CudaError> cuMemAddressFree;
        private static readonly delegate* unmanaged[Cdecl]<ulong*, nuint, AllocationProperties*, ulong, CudaError> cuMemCreate;
        private static readonly delegate* unmanaged[Cdecl]<ulong, CudaError> cuMemRelease;
        private static readonly delegate* unmanaged[Cdecl]<IntPtr, nuint, nuint, ulong, ulong, CudaError> cuMemMap;
        private static readonly delegate* unmanaged[Cdecl]<IntPtr, nuint, CudaError> cuMemUnmap;
        private static readonly delegate* unmanaged[Cdecl]<IntPtr, nuint, AccessDescription*, nuint, CudaError> cuMemSetAccess;
        private static readonly bool resolved;

        static CudaVirtualMemory()
        {
            if (!CudaGraphNativeMethods.TryLoadDriver(out var driver))
                return;
            if (NativeLibrary.TryGetExport(driver, "cuDeviceGetAttribute", out var p0) &&
                NativeLibrary.TryGetExport(driver, "cuMemGetAllocationGranularity", out var p1) &&
                NativeLibrary.TryGetExport(driver, "cuMemAddressReserve", out var p2) &&
                NativeLibrary.TryGetExport(driver, "cuMemAddressFree", out var p3) &&
                NativeLibrary.TryGetExport(driver, "cuMemCreate", out var p4) &&
                NativeLibrary.TryGetExport(driver, "cuMemRelease", out var p5) &&
                NativeLibrary.TryGetExport(driver, "cuMemMap", out var p6) &&
                NativeLibrary.TryGetExport(driver, "cuMemUnmap", out var p7) &&
                NativeLibrary.TryGetExport(driver, "cuMemSetAccess", out var p8))
            {
                cuDeviceGetAttribute = (delegate* unmanaged[Cdecl]<int*, int, int, CudaError>)p0;
                cuMemGetAllocationGranularity = (delegate* unmanaged[Cdecl]<nuint*, AllocationProperties*, int, CudaError>)p1;
                cuMemAddressReserve = (delegate* unmanaged[Cdecl]<IntPtr*, nuint, nuint, IntPtr, ulong, CudaError>)p2;
                cuMemAddressFree = (delegate* unmanaged[Cdecl]<IntPtr, nuint, CudaError>)p3;
                cuMemCreate = (delegate* unmanaged[Cdecl]<ulong*, nuint, AllocationProperties*, ulong, CudaError>)p4;
                cuMemRelease = (delegate* unmanaged[Cdecl]<ulong, CudaError>)p5;
                cuMemMap = (delegate* unmanaged[Cdecl]<IntPtr, nuint, nuint, ulong, ulong, CudaError>)p6;
                cuMemUnmap = (delegate* unmanaged[Cdecl]<IntPtr, nuint, CudaError>)p7;
                cuMemSetAccess = (delegate* unmanaged[Cdecl]<IntPtr, nuint, AccessDescription*, nuint, CudaError>)p8;
                resolved = true;
            }
        }

        public static bool Supports(CudaAccelerator accelerator)
        {
            if (!resolved)
                return false;
            int value = 0;
            return cuDeviceGetAttribute(&value, SupportedAttribute, accelerator.DeviceId) == CudaError.CUDA_SUCCESS && value != 0;
        }

        private static AllocationProperties PropertiesOf(CudaAccelerator accelerator) => new AllocationProperties
        {
            Type = Pinned,
            LocationType = OnDevice,
            LocationId = accelerator.DeviceId,
        };

        public static long Granularity(CudaAccelerator accelerator)
        {
            var properties = PropertiesOf(accelerator);
            nuint bytes;
            CudaException.ThrowIfFailed(cuMemGetAllocationGranularity(&bytes, &properties, 0));
            return (long)bytes;
        }

        public static IntPtr Reserve(long bytes)
        {
            IntPtr address;
            CudaException.ThrowIfFailed(cuMemAddressReserve(&address, (nuint)bytes, 0, IntPtr.Zero, 0));
            return address;
        }

        public static CudaError Free(IntPtr address, long bytes) => cuMemAddressFree(address, (nuint)bytes);

        /// <summary>Makes a piece of memory and puts it behind the addresses; on an error nothing is left of it.</summary>
        public static CudaError Map(CudaAccelerator accelerator, IntPtr address, long bytes, out ulong handle)
        {
            var properties = PropertiesOf(accelerator);
            ulong made;
            handle = 0;
            var error = cuMemCreate(&made, (nuint)bytes, &properties, 0);
            if (error != CudaError.CUDA_SUCCESS)
                return error;
            error = cuMemMap(address, (nuint)bytes, 0, made, 0);
            if (error != CudaError.CUDA_SUCCESS)
            {
                cuMemRelease(made);
                return error;
            }
            var access = new AccessDescription { LocationType = OnDevice, LocationId = accelerator.DeviceId, Flags = ReadWrite };
            error = cuMemSetAccess(address, (nuint)bytes, &access, 1);
            if (error != CudaError.CUDA_SUCCESS)
            {
                cuMemUnmap(address, (nuint)bytes);
                cuMemRelease(made);
                return error;
            }
            handle = made;
            return error;
        }

        public static CudaError Unmap(IntPtr address, long bytes, ulong handle)
        {
            var error = cuMemUnmap(address, (nuint)bytes);
            return error != CudaError.CUDA_SUCCESS ? error : cuMemRelease(handle);
        }
    }
}
