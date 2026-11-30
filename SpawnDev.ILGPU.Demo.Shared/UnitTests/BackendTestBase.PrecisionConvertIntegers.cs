using System;
using System.Collections.Generic;
using System.Numerics;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // PrecisionConvert.ConvertToSingle<T> / ConvertFromSingle<T> over the integer types. Both are [ConvertIntrinisc]
    // with no flags, and the IR's integer types carry no sign (byte and sbyte are both Int8), so the frontend built a
    // SIGNED convert for every T: the bytes {128, 200, 255} came out {-128, -56, -1} on CUDA, OpenCL, WebGPU, WebGL and Wasm (Tuvok,
    // SpawnDev.ILGPU.ML's uint8 dequant, 2026-11-30; the CPU accelerator runs the managed body and was right; a plain
    // (float)b cast was right because the frontend zero-extends a byte LOAD). The convert now takes its signedness from
    // the instantiated method signature (ConvertIntrinsics.GetConvertIntrinsicFlags).
    //
    // Every path a value reaches the convert by is covered: a buffer LOAD of T, a VALUE computed in the kernel (a
    // narrowing of a wider load: no load extends it), a CONSTANT the IR folds, and ConvertFromSingle's result widened
    // to long (its sign decides zero- vs sign-extension). Expected values are the host's own PrecisionConvert calls.
    public abstract partial class BackendTestBase
    {
        static void PcIntToSingleKernel<T>(Index1D i, ArrayView<T> src, ArrayView<float> dst)
            where T : unmanaged, INumber<T> =>
            dst[i] = PrecisionConvert.ConvertToSingle(src[i]);

        static void PcIntFromSingleKernel<T>(Index1D i, ArrayView<float> src, ArrayView<T> dst)
            where T : unmanaged, INumber<T> =>
            dst[i] = PrecisionConvert.ConvertFromSingle<T>(src[i]);

        // Load path: ConvertToSingle of a T read from a buffer, and ConvertFromSingle stored to a buffer of T.
        async Task RunPcIntLoadPath<T>(Accelerator accelerator, T[] values, float[] floats)
            where T : unmanaged, INumber<T>
        {
            using var src = accelerator.Allocate1D(values);
            using var toF = accelerator.Allocate1D<float>(values.Length);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<T>, ArrayView<float>>(PcIntToSingleKernel<T>)(
                values.Length, src.View, toF.View);

            using var fSrc = accelerator.Allocate1D(floats);
            using var back = accelerator.Allocate1D<T>(floats.Length);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<T>>(PcIntFromSingleKernel<T>)(
                floats.Length, fSrc.View, back.View);
            await accelerator.SynchronizeAsync();

            var gotF = await toF.CopyToHostAsync<float>();
            var gotT = await back.CopyToHostAsync<T>();
            var errors = new List<string>();
            for (int k = 0; k < values.Length; k++)
            {
                float want = PrecisionConvert.ConvertToSingle(values[k]);
                if (BitConverter.SingleToInt32Bits(gotF[k]) != BitConverter.SingleToInt32Bits(want))
                    errors.Add($"load ConvertToSingle<{typeof(T).Name}>({values[k]}) = {gotF[k]:R}, expected {want:R}");
            }
            for (int k = 0; k < floats.Length; k++)
            {
                T want = PrecisionConvert.ConvertFromSingle<T>(floats[k]);
                if (gotT[k] != want)
                    errors.Add($"store ConvertFromSingle<{typeof(T).Name}>({floats[k]:R}) = {gotT[k]}, expected {want}");
            }
            if (errors.Count > 0)
                throw new Exception($"{BackendName}: {errors.Count} wrong: {string.Join("; ", errors)}");
        }

        // Value path: the T is a narrowing of a loaded long (no load extends it), and ConvertFromSingle's result is
        // widened to long in the kernel. One store per output buffer per thread (WebGL captures one).
        static void PcByteValue(Index1D i, ArrayView<long> w, ArrayView<float> f, ArrayView<float> toF, ArrayView<long> fromF)
        { toF[i] = PrecisionConvert.ConvertToSingle((byte)w[i]); fromF[i] = PrecisionConvert.ConvertFromSingle<byte>(f[i]); }
        static void PcUShortValue(Index1D i, ArrayView<long> w, ArrayView<float> f, ArrayView<float> toF, ArrayView<long> fromF)
        { toF[i] = PrecisionConvert.ConvertToSingle((ushort)w[i]); fromF[i] = PrecisionConvert.ConvertFromSingle<ushort>(f[i]); }
        static void PcUIntValue(Index1D i, ArrayView<long> w, ArrayView<float> f, ArrayView<float> toF, ArrayView<long> fromF)
        { toF[i] = PrecisionConvert.ConvertToSingle((uint)w[i]); fromF[i] = PrecisionConvert.ConvertFromSingle<uint>(f[i]); }
        static void PcULongValue(Index1D i, ArrayView<long> w, ArrayView<float> f, ArrayView<float> toF, ArrayView<long> fromF)
        { toF[i] = PrecisionConvert.ConvertToSingle((ulong)w[i]); fromF[i] = (long)PrecisionConvert.ConvertFromSingle<ulong>(f[i]); }
        static void PcSByteValue(Index1D i, ArrayView<long> w, ArrayView<float> f, ArrayView<float> toF, ArrayView<long> fromF)
        { toF[i] = PrecisionConvert.ConvertToSingle((sbyte)w[i]); fromF[i] = PrecisionConvert.ConvertFromSingle<sbyte>(f[i]); }
        static void PcShortValue(Index1D i, ArrayView<long> w, ArrayView<float> f, ArrayView<float> toF, ArrayView<long> fromF)
        { toF[i] = PrecisionConvert.ConvertToSingle((short)w[i]); fromF[i] = PrecisionConvert.ConvertFromSingle<short>(f[i]); }
        static void PcIntValue(Index1D i, ArrayView<long> w, ArrayView<float> f, ArrayView<float> toF, ArrayView<long> fromF)
        { toF[i] = PrecisionConvert.ConvertToSingle((int)w[i]); fromF[i] = PrecisionConvert.ConvertFromSingle<int>(f[i]); }
        static void PcLongValue(Index1D i, ArrayView<long> w, ArrayView<float> f, ArrayView<float> toF, ArrayView<long> fromF)
        { toF[i] = PrecisionConvert.ConvertToSingle(w[i]); fromF[i] = PrecisionConvert.ConvertFromSingle<long>(f[i]); }

        // hostToSingle / hostFromSingle are the kernel's two expressions, run on the host.
        async Task RunPcIntValuePath<T>(Accelerator accelerator,
            Action<Index1D, ArrayView<long>, ArrayView<float>, ArrayView<float>, ArrayView<long>> kernel,
            T[] values, float[] floats, Func<T, long> toWide, Func<long, float> hostToSingle, Func<float, long> hostFromSingle)
            where T : unmanaged, INumber<T>
        {
            // Bits above T's width that the narrowing must drop (none for the 64-bit types).
            long junk = typeof(T) == typeof(byte) || typeof(T) == typeof(sbyte) ? unchecked((long)0x5A5A5A5A5A5A3C00UL)
                : typeof(T) == typeof(ushort) || typeof(T) == typeof(short) ? unchecked((long)0x5A5A5A5A5A3C0000UL)
                : typeof(T) == typeof(uint) || typeof(T) == typeof(int) ? unchecked((long)0x5A5A5A5A00000000UL)
                : 0L;
            int n = Math.Max(values.Length, floats.Length);
            var wide = new long[n];
            var f = new float[n];
            for (int k = 0; k < n; k++)
            {
                wide[k] = toWide(values[k % values.Length]) ^ junk;
                f[k] = floats[k % floats.Length];
            }
            using var bw = accelerator.Allocate1D(wide);
            using var bf = accelerator.Allocate1D(f);
            using var toF = accelerator.Allocate1D<float>(n);
            using var fromF = accelerator.Allocate1D<long>(n);
            accelerator.LoadAutoGroupedStreamKernel(kernel)(n, bw.View, bf.View, toF.View, fromF.View);
            await accelerator.SynchronizeAsync();
            var gotF = await toF.CopyToHostAsync<float>();
            var gotL = await fromF.CopyToHostAsync<long>();

            var errors = new List<string>();
            for (int k = 0; k < n; k++)
            {
                float wantF = hostToSingle(wide[k]);
                long wantL = hostFromSingle(f[k]);
                if (BitConverter.SingleToInt32Bits(gotF[k]) != BitConverter.SingleToInt32Bits(wantF))
                    errors.Add($"value ConvertToSingle(({typeof(T).Name})0x{wide[k]:X}) = {gotF[k]:R}, expected {wantF:R}");
                if (gotL[k] != wantL)
                    errors.Add($"widened (long)ConvertFromSingle<{typeof(T).Name}>({f[k]:R}) = {gotL[k]}, expected {wantL}");
            }
            if (errors.Count > 0)
                throw new Exception($"{BackendName}: {errors.Count} wrong: {string.Join("; ", errors)}");
        }

        static readonly byte[] PcBytes = { 0, 1, 127, 128, 200, 255 };
        static readonly float[] PcByteFloats = { 0f, 1f, 127.5f, 128f, 200f, 200.75f, 255f };
        static readonly ushort[] PcUShorts = { 0, 1, 0x7FFF, 0x8000, 50000, 0xFFFF };
        static readonly float[] PcUShortFloats = { 0f, 1f, 32767f, 32768f, 50000.5f, 65535f };
        static readonly uint[] PcUInts = { 0, 1, 0x7FFFFFFF, 0x80000000, 0xC0000000, 0xFFFFFFFF };
        static readonly float[] PcUIntFloats = { 0f, 1f, 2147483648f, 3e9f, 4e9f, 4294967040f };
        static readonly ulong[] PcULongs = { 0, 1, long.MaxValue, 1UL << 63, 0xC000000000000000UL, ulong.MaxValue };
        static readonly float[] PcULongFloats = { 0f, 1f, 9.223372E+18f, 1.2e19f, 1.8e19f, 1.8446743E+19f };
        static readonly sbyte[] PcSBytes = { 0, 1, 127, -128, -56, -1 };
        static readonly float[] PcSByteFloats = { 0f, 1.9f, 127f, -128f, -56.5f, -1f };
        static readonly short[] PcShorts = { 0, 1, 32767, -32768, -15536, -1 };
        static readonly float[] PcShortFloats = { 0f, 1f, 32767f, -32768f, -15536.7f, -1f };
        static readonly int[] PcInts = { 0, 1, int.MaxValue, int.MinValue, -1073741824, -1 };
        static readonly float[] PcIntFloats = { 0f, 1f, 2147483520f, -2147483648f, -1073741824f, -1.5f };
        static readonly long[] PcLongs = { 0, 1, long.MaxValue, long.MinValue, -4611686018427387904L, -1 };
        static readonly float[] PcLongFloats = { 0f, 1f, 9.2233715E+18f, -9.223372E+18f, -4.6e18f, -1f };

        [TestMethod]
        public async Task PrecisionConvert_Byte_UnsignedBothWays() => await RunTest(async a =>
        {
            await RunPcIntLoadPath(a, PcBytes, PcByteFloats);
            await RunPcIntValuePath(a, PcByteValue, PcBytes, PcByteFloats, v => v,
                w => PrecisionConvert.ConvertToSingle(unchecked((byte)w)), x => PrecisionConvert.ConvertFromSingle<byte>(x));
        });

        [TestMethod]
        public async Task PrecisionConvert_UInt16_UnsignedBothWays() => await RunTest(async a =>
        {
            await RunPcIntLoadPath(a, PcUShorts, PcUShortFloats);
            await RunPcIntValuePath(a, PcUShortValue, PcUShorts, PcUShortFloats, v => v,
                w => PrecisionConvert.ConvertToSingle(unchecked((ushort)w)), x => PrecisionConvert.ConvertFromSingle<ushort>(x));
        });

        [TestMethod]
        public async Task PrecisionConvert_UInt32_UnsignedBothWays() => await RunTest(async a =>
        {
            await RunPcIntLoadPath(a, PcUInts, PcUIntFloats);
            await RunPcIntValuePath(a, PcUIntValue, PcUInts, PcUIntFloats, v => v,
                w => PrecisionConvert.ConvertToSingle(unchecked((uint)w)), x => PrecisionConvert.ConvertFromSingle<uint>(x));
        });

        [TestMethod]
        public async Task PrecisionConvert_UInt64_UnsignedBothWays() => await RunTest(async a =>
        {
            await RunPcIntLoadPath(a, PcULongs, PcULongFloats);
            await RunPcIntValuePath(a, PcULongValue, PcULongs, PcULongFloats, v => unchecked((long)v),
                w => PrecisionConvert.ConvertToSingle(unchecked((ulong)w)),
                x => unchecked((long)PrecisionConvert.ConvertFromSingle<ulong>(x)));
        });

        [TestMethod]
        public async Task PrecisionConvert_SByte_StaysSigned() => await RunTest(async a =>
        {
            await RunPcIntLoadPath(a, PcSBytes, PcSByteFloats);
            await RunPcIntValuePath(a, PcSByteValue, PcSBytes, PcSByteFloats, v => v,
                w => PrecisionConvert.ConvertToSingle(unchecked((sbyte)w)), x => PrecisionConvert.ConvertFromSingle<sbyte>(x));
        });

        [TestMethod]
        public async Task PrecisionConvert_Int16_StaysSigned() => await RunTest(async a =>
        {
            await RunPcIntLoadPath(a, PcShorts, PcShortFloats);
            await RunPcIntValuePath(a, PcShortValue, PcShorts, PcShortFloats, v => v,
                w => PrecisionConvert.ConvertToSingle(unchecked((short)w)), x => PrecisionConvert.ConvertFromSingle<short>(x));
        });

        [TestMethod]
        public async Task PrecisionConvert_Int32_StaysSigned() => await RunTest(async a =>
        {
            await RunPcIntLoadPath(a, PcInts, PcIntFloats);
            await RunPcIntValuePath(a, PcIntValue, PcInts, PcIntFloats, v => v,
                w => PrecisionConvert.ConvertToSingle(unchecked((int)w)), x => PrecisionConvert.ConvertFromSingle<int>(x));
        });

        [TestMethod]
        public async Task PrecisionConvert_Int64_StaysSigned() => await RunTest(async a =>
        {
            await RunPcIntLoadPath(a, PcLongs, PcLongFloats);
            await RunPcIntValuePath(a, PcLongValue, PcLongs, PcLongFloats, v => v,
                w => PrecisionConvert.ConvertToSingle(w), x => PrecisionConvert.ConvertFromSingle<long>(x));
        });

        // Constants: the IR folds a convert of a constant, reading the constant's raw bits signed or unsigned by the
        // convert's flags. The host runs these same methods, so the expected values are its own conversions.
        const int PcIntConstantCount = 16;

        static float PcIntConstantToSingle(int k) => k switch
        {
            0 => PrecisionConvert.ConvertToSingle((byte)200),
            1 => PrecisionConvert.ConvertToSingle((byte)255),
            2 => PrecisionConvert.ConvertToSingle((ushort)0x8000),
            3 => PrecisionConvert.ConvertToSingle((ushort)0xFFFF),
            4 => PrecisionConvert.ConvertToSingle(0x80000000u),
            5 => PrecisionConvert.ConvertToSingle(0xFFFFFFFFu),
            6 => PrecisionConvert.ConvertToSingle(1UL << 63),
            7 => PrecisionConvert.ConvertToSingle(ulong.MaxValue),
            8 => PrecisionConvert.ConvertToSingle((sbyte)-56),
            9 => PrecisionConvert.ConvertToSingle((short)-1),
            10 => PrecisionConvert.ConvertToSingle(int.MinValue),
            11 => PrecisionConvert.ConvertToSingle(-5L),
            12 => PrecisionConvert.ConvertToSingle((byte)128),
            13 => PrecisionConvert.ConvertToSingle((ushort)50000),
            14 => PrecisionConvert.ConvertToSingle(3000000000u),
            _ => PrecisionConvert.ConvertToSingle(0xC000000000000000UL),
        };

        static long PcIntConstantFromSingle(int k) => k switch
        {
            0 => PrecisionConvert.ConvertFromSingle<byte>(200f),
            1 => PrecisionConvert.ConvertFromSingle<byte>(255f),
            2 => PrecisionConvert.ConvertFromSingle<ushort>(32768f),
            3 => PrecisionConvert.ConvertFromSingle<ushort>(65535f),
            4 => PrecisionConvert.ConvertFromSingle<uint>(2147483648f),
            5 => PrecisionConvert.ConvertFromSingle<uint>(4e9f),
            6 => unchecked((long)PrecisionConvert.ConvertFromSingle<ulong>(9.223372E+18f)),
            7 => unchecked((long)PrecisionConvert.ConvertFromSingle<ulong>(1.8e19f)),
            8 => PrecisionConvert.ConvertFromSingle<sbyte>(-56f),
            9 => PrecisionConvert.ConvertFromSingle<short>(-1f),
            10 => PrecisionConvert.ConvertFromSingle<int>(-2147483648f),
            11 => PrecisionConvert.ConvertFromSingle<long>(-5f),
            12 => PrecisionConvert.ConvertFromSingle<byte>(128f),
            13 => PrecisionConvert.ConvertFromSingle<ushort>(50000f),
            14 => PrecisionConvert.ConvertFromSingle<uint>(3e9f),
            _ => unchecked((long)PrecisionConvert.ConvertFromSingle<ulong>(1.2e19f)),
        };

        static void PcIntConstantKernel(Index1D i, ArrayView<float> toSingle, ArrayView<long> fromSingle)
        {
            toSingle[i] = PcIntConstantToSingle(i);
            fromSingle[i] = PcIntConstantFromSingle(i);
        }

        [TestMethod]
        public async Task PrecisionConvert_IntegerConstants_FoldWithTheirSign() => await RunTest(async accelerator =>
        {
            using var toF = accelerator.Allocate1D<float>(PcIntConstantCount);
            using var fromF = accelerator.Allocate1D<long>(PcIntConstantCount);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<long>>(PcIntConstantKernel)(
                PcIntConstantCount, toF.View, fromF.View);
            await accelerator.SynchronizeAsync();
            var gotF = await toF.CopyToHostAsync<float>();
            var gotL = await fromF.CopyToHostAsync<long>();
            var errors = new List<string>();
            for (int k = 0; k < PcIntConstantCount; k++)
            {
                float wantF = PcIntConstantToSingle(k);
                long wantL = PcIntConstantFromSingle(k);
                if (BitConverter.SingleToInt32Bits(gotF[k]) != BitConverter.SingleToInt32Bits(wantF))
                    errors.Add($"ToSingle case {k}: {gotF[k]:R}, expected {wantF:R}");
                if (gotL[k] != wantL)
                    errors.Add($"FromSingle case {k}: {gotL[k]}, expected {wantL}");
            }
            if (errors.Count > 0)
                throw new Exception($"{BackendName}: {errors.Count} wrong: {string.Join("; ", errors)}");
        });

        // The shape of SpawnDev.ILGPU.ML's quantized-weight dequant: ONE generic INumber<T> kernel reads the quantized
        // values and the per-block zero points as T and writes float. uint8 (asymmetric) must zero-extend; int8
        // (symmetric) must sign-extend. Every byte value, at a production-sized weight count.
        static void PcDequantKernel<T>(Index1D i, ArrayView<T> q, ArrayView<T> zeroPoint, ArrayView<float> scale,
            ArrayView<float> output, int blockSize)
            where T : unmanaged, INumber<T>
        {
            int block = i / blockSize;
            output[i] = (PrecisionConvert.ConvertToSingle(q[i]) - PrecisionConvert.ConvertToSingle(zeroPoint[block]))
                * scale[block];
        }

        async Task RunPcDequant<T>(Accelerator accelerator, Func<int, T> fromBits)
            where T : unmanaged, INumber<T>
        {
            const int blockSize = 32;
            const int n = 1 << 18;
            const int blocks = n / blockSize;
            var q = new T[n];
            var zp = new T[blocks];
            var scale = new float[blocks];
            for (int k = 0; k < n; k++)
                q[k] = fromBits((k * 37 + (k >> 8)) & 0xFF);
            for (int b = 0; b < blocks; b++)
            {
                zp[b] = fromBits((b * 101 + 7) & 0xFF);
                scale[b] = 0.001f * (1 + (b % 97));
            }
            using var bq = accelerator.Allocate1D(q);
            using var bz = accelerator.Allocate1D(zp);
            using var bs = accelerator.Allocate1D(scale);
            using var bo = accelerator.Allocate1D<float>(n);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<T>, ArrayView<T>, ArrayView<float>, ArrayView<float>, int>(
                PcDequantKernel<T>)(n, bq.View, bz.View, bs.View, bo.View, blockSize);
            await accelerator.SynchronizeAsync();
            var got = await bo.CopyToHostAsync<float>();
            int wrong = 0;
            string first = "";
            for (int k = 0; k < n; k++)
            {
                int b = k / blockSize;
                float want = (PrecisionConvert.ConvertToSingle(q[k]) - PrecisionConvert.ConvertToSingle(zp[b])) * scale[b];
                if (BitConverter.SingleToInt32Bits(got[k]) != BitConverter.SingleToInt32Bits(want) && wrong++ == 0)
                    first = $"[{k}] q={q[k]} zp={zp[b]} scale={scale[b]:R}: got {got[k]:R}, expected {want:R}";
            }
            if (wrong > 0)
                throw new Exception($"{BackendName}: {typeof(T).Name} dequant {wrong} of {n} wrong, first {first}");
        }

        // A float narrowed to an unsigned 8/16/32-bit integer and STORED. A store (stind / stobj) carries no sign, so it asked
        // IRBuilder.CreateConvert for the stored type with no flags, and the identity re-derive rebuilt the unsigned
        // narrowing as a SIGNED one from the float: PTX's float-to-s8 cvt saturates, so 200f was stored as 127 on CUDA
        // (OpenCL: 50000f as a ushort became 32767). Re-deriving a narrowing with the other sign keeps the bits only when
        // its source is an integer. Separately, WGSL/GLSL converted a float to a uint (held in an i32) with i32(f),
        // which saturates at 2^31: (uint)3e9f stored 2147483520 on WebGPU and WebGL. Both the plain C# cast and
        // ConvertFromSingle<T> are covered.
        static void PcNarrowStoreKernel(Index1D i, ArrayView<float> f, ArrayView<byte> castByte, ArrayView<ushort> castUShort,
            ArrayView<byte> pcByte, ArrayView<ushort> pcUShort, ArrayView<sbyte> castSByte, ArrayView<uint> castUInt)
        {
            float x = f[i];
            castByte[i] = (byte)x;
            castUShort[i] = (ushort)(x * 250f);
            pcByte[i] = PrecisionConvert.ConvertFromSingle<byte>(x);
            pcUShort[i] = PrecisionConvert.ConvertFromSingle<ushort>(x * 250f);
            castSByte[i] = (sbyte)(x - 128f);
            castUInt[i] = (uint)(x * 1.6e7f);
        }

        [TestMethod]
        public async Task Conversion_FloatToUnsignedNarrow_StoredKeepsValue() => await RunTest(async accelerator =>
        {
            var f = new[] { 0f, 1f, 127f, 127.5f, 128f, 200f, 200.75f, 254.9f, 255f };
            int n = f.Length;
            using var bf = accelerator.Allocate1D(f);
            using var oB = accelerator.Allocate1D<byte>(n);
            using var oUS = accelerator.Allocate1D<ushort>(n);
            using var oPB = accelerator.Allocate1D<byte>(n);
            using var oPUS = accelerator.Allocate1D<ushort>(n);
            using var oSB = accelerator.Allocate1D<sbyte>(n);
            using var oUI = accelerator.Allocate1D<uint>(n);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<byte>, ArrayView<ushort>,
                ArrayView<byte>, ArrayView<ushort>, ArrayView<sbyte>, ArrayView<uint>>(PcNarrowStoreKernel)(
                n, bf.View, oB.View, oUS.View, oPB.View, oPUS.View, oSB.View, oUI.View);
            await accelerator.SynchronizeAsync();
            var gB = await oB.CopyToHostAsync<byte>();
            var gUS = await oUS.CopyToHostAsync<ushort>();
            var gPB = await oPB.CopyToHostAsync<byte>();
            var gPUS = await oPUS.CopyToHostAsync<ushort>();
            var gSB = await oSB.CopyToHostAsync<sbyte>();
            var gUI = await oUI.CopyToHostAsync<uint>();
            var errors = new List<string>();
            for (int k = 0; k < n; k++)
            {
                float x = f[k];
                byte wB = (byte)x;
                ushort wUS = (ushort)(x * 250f);
                byte wPB = PrecisionConvert.ConvertFromSingle<byte>(x);
                ushort wPUS = PrecisionConvert.ConvertFromSingle<ushort>(x * 250f);
                sbyte wSB = (sbyte)(x - 128f);
                if (gB[k] != wB) errors.Add($"(byte){x:R} = {gB[k]}, expected {wB}");
                if (gUS[k] != wUS) errors.Add($"(ushort){x * 250f:R} = {gUS[k]}, expected {wUS}");
                if (gPB[k] != wPB) errors.Add($"ConvertFromSingle<byte>({x:R}) = {gPB[k]}, expected {wPB}");
                if (gPUS[k] != wPUS) errors.Add($"ConvertFromSingle<ushort>({x * 250f:R}) = {gPUS[k]}, expected {wPUS}");
                if (gSB[k] != wSB) errors.Add($"(sbyte){x - 128f:R} = {gSB[k]}, expected {wSB}");
                uint wUI = (uint)(x * 1.6e7f);
                if (gUI[k] != wUI) errors.Add($"(uint){x * 1.6e7f:R} = {gUI[k]}, expected {wUI}");
            }
            if (errors.Count > 0)
                throw new Exception($"{BackendName}: {errors.Count} wrong: {string.Join("; ", errors)}");
        });

        // A load the codegen cannot tie to the kernel's own T parameter: through a sub-view, inside a helper that is
        // not inlined. The Wasm backend loads such a byte with i32.load8_s, so its i32 holds the byte SIGN-extended and
        // the convert itself must re-extend it by its own sign.
        [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
        static float PcHelperToSingle<T>(ArrayView<T> view, int index)
            where T : unmanaged, INumber<T> =>
            PrecisionConvert.ConvertToSingle(view[index]);

        static void PcHelperSubViewKernel<T>(Index1D i, ArrayView<T> src, ArrayView<float> dst)
            where T : unmanaged, INumber<T> =>
            dst[i] = PcHelperToSingle(src.SubView(1), i);

        async Task RunPcHelperSubView<T>(Accelerator accelerator, T[] values)
            where T : unmanaged, INumber<T>
        {
            var padded = new T[values.Length + 1];
            Array.Copy(values, 0, padded, 1, values.Length);
            using var src = accelerator.Allocate1D(padded);
            using var dst = accelerator.Allocate1D<float>(values.Length);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<T>, ArrayView<float>>(PcHelperSubViewKernel<T>)(
                values.Length, src.View, dst.View);
            await accelerator.SynchronizeAsync();
            var got = await dst.CopyToHostAsync<float>();
            var errors = new List<string>();
            for (int k = 0; k < values.Length; k++)
            {
                float want = PrecisionConvert.ConvertToSingle(values[k]);
                if (BitConverter.SingleToInt32Bits(got[k]) != BitConverter.SingleToInt32Bits(want))
                    errors.Add($"helper ConvertToSingle<{typeof(T).Name}>({values[k]}) = {got[k]:R}, expected {want:R}");
            }
            if (errors.Count > 0)
                throw new Exception($"{BackendName}: {errors.Count} wrong: {string.Join("; ", errors)}");
        }

        [TestMethod]
        public async Task PrecisionConvert_SubWordThroughHelperSubView_KeepsSign() => await RunTest(async a =>
        {
            await RunPcHelperSubView(a, PcBytes);
            await RunPcHelperSubView(a, PcUShorts);
            await RunPcHelperSubView(a, PcSBytes);
            await RunPcHelperSubView(a, PcShorts);
        });

        // NumericConvert.ToFloat32<T> / ToFloat64<T> are the other generic convert intrinsics without flags: the same
        // rule gives them the instantiated T's sign.
        static void PcNumericConvertKernel<T>(Index1D i, ArrayView<T> src, ArrayView<float> toF32, ArrayView<double> toF64)
            where T : unmanaged, INumber<T>
        {
            toF32[i] = NumericConvert.ToFloat32(src[i]);
            toF64[i] = NumericConvert.ToFloat64(src[i]);
        }

        async Task RunPcNumericConvert<T>(Accelerator accelerator, T[] values)
            where T : unmanaged, INumber<T>
        {
            using var src = accelerator.Allocate1D(values);
            using var f32 = accelerator.Allocate1D<float>(values.Length);
            using var f64 = accelerator.Allocate1D<double>(values.Length);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<T>, ArrayView<float>, ArrayView<double>>(
                PcNumericConvertKernel<T>)(values.Length, src.View, f32.View, f64.View);
            await accelerator.SynchronizeAsync();
            var g32 = await f32.CopyToHostAsync<float>();
            var g64 = await f64.CopyToHostAsync<double>();
            var errors = new List<string>();
            for (int k = 0; k < values.Length; k++)
            {
                float w32 = NumericConvert.ToFloat32(values[k]);
                double w64 = NumericConvert.ToFloat64(values[k]);
                if (BitConverter.SingleToInt32Bits(g32[k]) != BitConverter.SingleToInt32Bits(w32))
                    errors.Add($"ToFloat32<{typeof(T).Name}>({values[k]}) = {g32[k]:R}, expected {w32:R}");
                if (BitConverter.DoubleToInt64Bits(g64[k]) != BitConverter.DoubleToInt64Bits(w64))
                    errors.Add($"ToFloat64<{typeof(T).Name}>({values[k]}) = {g64[k]:R}, expected {w64:R}");
            }
            if (errors.Count > 0)
                throw new Exception($"{BackendName}: {errors.Count} wrong: {string.Join("; ", errors)}");
        }

        [TestMethod]
        public async Task NumericConvert_UnsignedAndSignedIntegers_KeepTheirSign() => await RunTest(async a =>
        {
            await RunPcNumericConvert(a, PcBytes);
            await RunPcNumericConvert(a, PcUShorts);
            await RunPcNumericConvert(a, PcUInts);
            await RunPcNumericConvert(a, PcULongs);
            await RunPcNumericConvert(a, PcSBytes);
            await RunPcNumericConvert(a, PcShorts);
            await RunPcNumericConvert(a, PcInts);
            await RunPcNumericConvert(a, PcLongs);
        });

        [TestMethod]
        public async Task PrecisionConvert_GenericDequant_UInt8_ZeroExtends() => await RunTest(async a =>
            await RunPcDequant<byte>(a, bits => (byte)bits));

        [TestMethod]
        public async Task PrecisionConvert_GenericDequant_Int8_SignExtends() => await RunTest(async a =>
            await RunPcDequant<sbyte>(a, bits => unchecked((sbyte)bits)));
    }
}
