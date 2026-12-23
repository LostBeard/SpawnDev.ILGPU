using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.WebGPU.Backend;
using SpawnDev.SpawnJS;

namespace SpawnDev.ILGPU.WebGPU
{
    /// <summary>
    /// How a launch writes its batch record straight from its arguments: which argument is which binding, and where each scalar,
    /// view start, view length and user dimension goes in the packed scalar bytes. Built with a kernel's
    /// <see cref="WebGPUArgumentLayout"/>, only for kernels whose arguments are 1D views and plain scalars; every other launch, and
    /// every launch with something irregular (a disposed buffer, overlapping bindings), takes the general path in
    /// <see cref="WebGPUAccelerator.RunKernel"/>.
    /// </summary>
    internal sealed class WebGPUDirectLaunch
    {
        private enum ScalarKind { I32, U32, F32, I64, U64, F64, F64AsF32, F16, U8, Bool, Index1, I8, I16, U16, BF16, E4M3, E5M2, E2M1 }

        private struct ViewPlan
        {
            public int Arg, ElementWords, BitsPerElement;
            public int OffsetSlot, CountSlot;      // byte offsets in the packed scalars, -1 = the shader does not ask for it
            public ulong StartUnit;                // elements that are not whole words: the binding starts on a multiple of this
        }

        private struct ScalarPlan { public int Arg, Slot; public ScalarKind Kind; }

        private struct DimensionPlan { public int Slot, Axis; public bool ZeroMeansAll; }

        private const ulong OffsetAlignment = 256;

        private readonly ViewPlan[] _views;
        private readonly ScalarPlan[] _scalars;
        private readonly DimensionPlan[] _dimensions;

        /// <summary>Bytes of the packed scalars; 0 when the kernel has none (then there is no scalar binding).</summary>
        internal readonly int ScalarBytes;

        /// <summary>Bindings of the kernel: its views, then the packed scalars.</summary>
        internal readonly int BindingCount;

        private WebGPUDirectLaunch(ViewPlan[] views, ScalarPlan[] scalars, DimensionPlan[] dimensions, int scalarBytes)
        {
            _views = views;
            _scalars = scalars;
            _dimensions = dimensions;
            ScalarBytes = scalarBytes;
            BindingCount = views.Length + (scalarBytes > 0 ? 1 : 0);
        }

        /// <summary>The plan for launches with arguments of these types, or null when they need the general path.</summary>
        internal static WebGPUDirectLaunch? TryCreate(WebGPUCompiledKernel kernel, object[] args,
            Dictionary<int, ScalarPackingEntry> packedScalars, int skippedArgs, int maxBindings, int maxScalarBytes,
            bool f64Emulation, Func<object, int?> bitsPerElement)
        {
            if (kernel.HasCoalesceGroups || kernel.HasI64Spinlocks) return null;
            int scalarBytes = kernel.HasScalarPacking ? kernel.PackedScalarByteLength : 0;
            if (scalarBytes > maxScalarBytes) return null;

            var views = new List<ViewPlan>();
            var scalars = new List<ScalarPlan>();
            for (int i = 0; i < args.Length; i++)
            {
                bool packed = packedScalars.TryGetValue(i, out var entry);
                if (i < skippedArgs)
                {
                    if (packed) return null;
                    continue;
                }
                if (packed)
                {
                    if (!TryScalarKind(args[i], f64Emulation, out var kind, out int bytes)) return null;
                    if (entry!.ByteOffset < 0 || entry.ByteOffset + bytes > kernel.ScalarSlotByteLength) return null;
                    scalars.Add(new ScalarPlan { Arg = i, Slot = entry.ByteOffset, Kind = kind });
                    continue;
                }
                if (args[i] is not IArrayViewBinding || bitsPerElement(args[i]) is not int bits || bits <= 0) return null;
                ulong unit = 0;
                if (bits % 32 != 0 && bits >= 8)
                {
                    ulong bytes = (ulong)(bits / 8), a = OffsetAlignment, b = bytes;
                    while (b != 0) (a, b) = (b, a % b);
                    unit = OffsetAlignment * bytes / a;
                }
                views.Add(new ViewPlan
                {
                    Arg = i,
                    ElementWords = kernel.ViewElementWordsAt(views.Count),
                    BitsPerElement = bits,
                    OffsetSlot = -1,
                    CountSlot = -1,
                    StartUnit = unit,
                });
            }

            var plans = views.ToArray();
            var dimensions = new List<DimensionPlan>();
            foreach (var entry in kernel.ScalarPackingEntries)
            {
                bool slotFits = entry.ByteOffset >= 0 && entry.ByteOffset + 4 <= scalarBytes;
                if (entry.IsExplicitIndex || entry.IsUserDim)
                {
                    if (!slotFits) return null;
                    dimensions.Add(new DimensionPlan { Slot = entry.ByteOffset, Axis = entry.UserDimAxis, ZeroMeansAll = !entry.IsExplicitIndex });
                }
                else if (entry.IsCoalesceFieldOffset) return null;
                else if (entry.IsViewOffset)
                {
                    int k = entry.ViewBindingIndex;
                    if (!slotFits || k < 0 || k >= plans.Length || plans[k].OffsetSlot >= 0) return null;
                    plans[k].OffsetSlot = entry.ByteOffset;
                }
                else if (entry.IsViewCount)
                {
                    int k = entry.ViewCountBindingIndex;
                    if (!slotFits || k < 0 || k >= plans.Length || plans[k].CountSlot >= 0) return null;
                    plans[k].CountSlot = entry.ByteOffset;
                }
            }

            var plan = new WebGPUDirectLaunch(plans, scalars.ToArray(), dimensions.ToArray(), scalarBytes);
            // the general path trims or folds bindings when the shader declares another number of them
            return plan.BindingCount > 0 && plan.BindingCount == kernel.ExpectedBindingCount && plan.BindingCount <= maxBindings ? plan : null;
        }

        private static bool TryScalarKind(object? arg, bool f64Emulation, out ScalarKind kind, out int bytes)
        {
            (kind, bytes) = arg switch
            {
                int => (ScalarKind.I32, 4),
                uint => (ScalarKind.U32, 4),
                float => (ScalarKind.F32, 4),
                long => (ScalarKind.I64, 8),
                ulong => (ScalarKind.U64, 8),
                double => f64Emulation ? (ScalarKind.F64, 8) : (ScalarKind.F64AsF32, 4),
                global::ILGPU.Half => (ScalarKind.F16, 4),
                byte => (ScalarKind.U8, 4),
                bool => (ScalarKind.Bool, 4),
                Index1D => (ScalarKind.Index1, 4),
                sbyte => (ScalarKind.I8, 4),
                short => (ScalarKind.I16, 4),
                ushort => (ScalarKind.U16, 4),
                global::ILGPU.BFloat16 => (ScalarKind.BF16, 4),
                global::ILGPU.Float8E4M3 => (ScalarKind.E4M3, 4),
                global::ILGPU.Float8E5M2 => (ScalarKind.E5M2, 4),
                global::ILGPU.Float4E2M1 => (ScalarKind.E2M1, 4),
                _ => (default, 0),
            };
            return bytes > 0;
        }

        /// <summary>
        /// Writes the view bindings (4 numbers each: binding, buffer id, offset, size) into <paramref name="entries"/> and the packed
        /// scalars into <paramref name="data"/> (cleared, <see cref="ScalarBytes"/> long). The buffers go into <paramref name="roots"/>.
        /// False when the launch needs the general path; what was written so far is then meaningless.
        /// </summary>
        internal bool TryWrite(WebGPUAccelerator accelerator, object[] args, uint dimX, uint dimY, uint dimZ, uint gridX, Span<double> entries, Span<byte> data, List<SpawnJSObject>? roots)
        {
            var views = _views;
            ulong emptyViewBytes = 0;
            for (int k = 0; k < views.Length; k++)
            {
                ref readonly var v = ref views[k];
                ((IArrayViewBinding)args[v.Arg]).GetBinding(out var memory, out long index, out long length);
                int at = 4 * k;
                if (length == 0)
                {
                    var none = accelerator.EmptyViewSlot(ref emptyViewBytes, v.ElementWords, out ulong emptyOffset, out ulong emptySize);
                    if (none.JSRef is not { } noneReference) return false;
                    entries[at] = k;
                    entries[at + 1] = noneReference.Id;
                    entries[at + 2] = emptyOffset;
                    entries[at + 3] = emptySize;
                    roots?.Add(none);
                    if (v.OffsetSlot >= 0) WriteI32(data, v.OffsetSlot, 0);
                    if (v.CountSlot >= 0) WriteI32(data, v.CountSlot, 0);
                    continue;
                }
                if (memory is not WebGPUMemoryBuffer webGpuMemory
                    || webGpuMemory.NativeBuffer?.NativeBuffer is not { } buffer || buffer.JSRef is not { } reference) return false;

                // the same rules as RunKernel's phase 1, which explains them
                long bits = v.BitsPerElement;
                ulong first = (ulong)(index * bits / 8);
                ulong start = v.StartUnit != 0 ? first - first % v.StartUnit : first & ~(OffsetAlignment - 1);
                ulong elementBytes = (ulong)v.ElementWords * 4;
                for (int step = 0; v.ElementWords > 1 && (first - start) % elementBytes != 0; step++)
                {
                    if (start < OffsetAlignment || step >= v.ElementWords) return false;
                    start -= OffsetAlignment;
                }
                ulong size = (first - start + (ulong)((length * bits + 7) / 8) + 3) & ~3UL;
                ulong available = Math.Max(4UL, ((ulong)webGpuMemory.LengthInBytes + 3) & ~3UL) - start;
                if (size > available) size = available;

                double id = reference.Id, from = start, to = start + size;
                for (int e = 0; e < 4 * k; e += 4)
                    if (entries[e + 1] == id && entries[e + 2] < to && from < entries[e + 2] + entries[e + 3]) return false;   // overlap
                entries[at] = k;
                entries[at + 1] = id;
                entries[at + 2] = from;
                entries[at + 3] = size;
                roots?.Add(buffer);

                if (v.OffsetSlot >= 0)
                    WriteI32(data, v.OffsetSlot, bits % 32 == 0 ? (int)((first - start) / elementBytes) : (int)(index - (long)(start * 8 / (ulong)bits)));
                if (v.CountSlot >= 0) WriteI32(data, v.CountSlot, (int)length);
            }

            foreach (ref readonly var s in _scalars.AsSpan())
            {
                object arg = args[s.Arg];
                switch (s.Kind)
                {
                    case ScalarKind.I32: WriteI32(data, s.Slot, (int)arg); break;
                    case ScalarKind.U32: WriteU32(data, s.Slot, (uint)arg); break;
                    case ScalarKind.F32: BinaryPrimitives.WriteSingleLittleEndian(data.Slice(s.Slot, 4), (float)arg); break;
                    case ScalarKind.I64: BinaryPrimitives.WriteInt64LittleEndian(data.Slice(s.Slot, 8), (long)arg); break;
                    case ScalarKind.U64: BinaryPrimitives.WriteUInt64LittleEndian(data.Slice(s.Slot, 8), (ulong)arg); break;
                    case ScalarKind.F64: BinaryPrimitives.WriteDoubleLittleEndian(data.Slice(s.Slot, 8), (double)arg); break;
                    case ScalarKind.F64AsF32: BinaryPrimitives.WriteSingleLittleEndian(data.Slice(s.Slot, 4), (float)(double)arg); break;
                    case ScalarKind.F16:
                        BinaryPrimitives.WriteUInt16LittleEndian(data.Slice(s.Slot, 2), global::ILGPU.Interop.FloatAsInt((global::ILGPU.Half)arg));
                        break;
                    case ScalarKind.U8: WriteU32(data, s.Slot, (byte)arg); break;
                    case ScalarKind.Bool: WriteU32(data, s.Slot, (bool)arg ? 1u : 0u); break;
                    case ScalarKind.Index1: WriteI32(data, s.Slot, ((Index1D)arg).X); break;
                    // the value's own bits, the rest of the slot zero
                    case ScalarKind.I8: WriteU32(data, s.Slot, (byte)(sbyte)arg); break;
                    case ScalarKind.I16: WriteU32(data, s.Slot, (ushort)(short)arg); break;
                    case ScalarKind.U16: WriteU32(data, s.Slot, (ushort)arg); break;
                    case ScalarKind.BF16: WriteU32(data, s.Slot, Unsafe.As<global::ILGPU.BFloat16, ushort>(ref Unsafe.Unbox<global::ILGPU.BFloat16>(arg))); break;
                    case ScalarKind.E4M3: WriteU32(data, s.Slot, Unsafe.As<global::ILGPU.Float8E4M3, byte>(ref Unsafe.Unbox<global::ILGPU.Float8E4M3>(arg))); break;
                    case ScalarKind.E5M2: WriteU32(data, s.Slot, Unsafe.As<global::ILGPU.Float8E5M2, byte>(ref Unsafe.Unbox<global::ILGPU.Float8E5M2>(arg))); break;
                    case ScalarKind.E2M1: WriteU32(data, s.Slot, Unsafe.As<global::ILGPU.Float4E2M1, byte>(ref Unsafe.Unbox<global::ILGPU.Float4E2M1>(arg))); break;
                }
            }

            foreach (ref readonly var d in _dimensions.AsSpan())
            {
                uint size = d.Axis switch { 1 => dimY, 2 => dimZ, WGSLKernelFunctionGenerator.GridXAxis => gridX, _ => dimX };
                WriteU32(data, d.Slot, size == 0 && d.ZeroMeansAll ? uint.MaxValue : size);
            }
            return true;
        }

        private static void WriteI32(Span<byte> data, int at, int value) => BinaryPrimitives.WriteInt32LittleEndian(data.Slice(at, 4), value);
        private static void WriteU32(Span<byte> data, int at, uint value) => BinaryPrimitives.WriteUInt32LittleEndian(data.Slice(at, 4), value);
    }
}
