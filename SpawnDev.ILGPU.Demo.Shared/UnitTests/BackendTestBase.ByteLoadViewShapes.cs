using System;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // A byte read from a buffer must be 0..255, an sbyte -128..127, a ushort 0..65535 and a short -32768..32767,
    // whatever view shape the kernel reads it through. 256 values per type (the high half is the point) go through each
    // shape into float (a plain cast and PrecisionConvert / NumericConvert), int and uint, and for the shapes that broke,
    // into long and double too. Shapes: ArrayView<T>, ArrayView1D<T, Stride1D.Dense>, an in-kernel sub-view of each, a
    // host sub-view argument, a view inside a struct parameter, a NoInlining helper, and the generic INumber<T> path over
    // both view types. Also the sign reinterprets `(sbyte)byte`, `(byte)sbyte`, `(short)ushort`, `(ushort)short`.
    //
    // 5.4.61 on WebGPU: a view inside a body struct (an ArrayView1D<T, Dense> parameter is one, bound as paramN_f0; a
    // user struct's view field) was loaded SIGN-extended for byte and ushort, because the WGSL generator took the
    // element's sign from the kernel parameter's CLR type only for a direct view parameter. A cast to int survived (the
    // widening re-masks), but PrecisionConvert.ConvertToSingle<byte>(255) became f32(bitcast<u32>(-1)) = 4294967295
    // (Tuvok's repro, ML DType_AllClaimedStreamingDtypes_LoadExactly UINT8). The earlier PrecisionConvert tests read
    // ArrayView<T> only. The reinterprets: the IR elides `(sbyte)` on a byte (both are Int8), so the convert to float /
    // long / double read the zero-extended register (WebGPU and WebGL: PrecisionConvert.ConvertToSingle((sbyte)0xFF) and
    // (long)(sbyte)0xFF were 255, not -1). QUInt4 (packed unsigned 4-bit) had the same body-struct sign loss on WebGPU
    // (code 15 read -1), and a QInt4 / QUInt4 view inside a user struct was not nibble-extracted at all on WebGL.
    public abstract partial class BackendTestBase
    {
        const int BlvCount = 256;

        static void BlvStore(Index1D i, byte b, ArrayView<float> f, ArrayView<float> pf, ArrayView<int> n, ArrayView<uint> u)
        {
            f[i] = b;
            pf[i] = PrecisionConvert.ConvertToSingle(b);
            n[i] = b;
            u[i] = b;
        }

        static void BlvStore(Index1D i, sbyte b, ArrayView<float> f, ArrayView<float> pf, ArrayView<int> n, ArrayView<uint> u)
        {
            f[i] = b;
            pf[i] = PrecisionConvert.ConvertToSingle(b);
            n[i] = b;
            u[i] = (uint)b;
        }

        static void BlvStore(Index1D i, ushort b, ArrayView<float> f, ArrayView<float> pf, ArrayView<int> n, ArrayView<uint> u)
        {
            f[i] = b;
            pf[i] = PrecisionConvert.ConvertToSingle(b);
            n[i] = b;
            u[i] = b;
        }

        static void BlvStore(Index1D i, short b, ArrayView<float> f, ArrayView<float> pf, ArrayView<int> n, ArrayView<uint> u)
        {
            f[i] = b;
            pf[i] = PrecisionConvert.ConvertToSingle(b);
            n[i] = b;
            u[i] = (uint)b;
        }

        static void BlvStoreWide(Index1D i, byte b, ArrayView<long> l, ArrayView<double> d) { l[i] = b; d[i] = b; }
        static void BlvStoreWide(Index1D i, sbyte b, ArrayView<long> l, ArrayView<double> d) { l[i] = b; d[i] = b; }
        static void BlvStoreWide(Index1D i, ushort b, ArrayView<long> l, ArrayView<double> d) { l[i] = b; d[i] = b; }
        static void BlvStoreWide(Index1D i, short b, ArrayView<long> l, ArrayView<double> d) { l[i] = b; d[i] = b; }

        public struct BlvByteParams { public int Unused; public ArrayView<byte> Data; }
        public struct BlvSByteParams { public int Unused; public ArrayView<sbyte> Data; }
        public struct BlvUShortParams { public int Unused; public ArrayView<ushort> Data; }
        public struct BlvShortParams { public int Unused; public ArrayView<short> Data; }

        // ---- byte ----
        static void BlvArrayViewKernel(Index1D i, ArrayView<byte> s,
            ArrayView<float> f, ArrayView<float> pf, ArrayView<int> n, ArrayView<uint> u) =>
            BlvStore(i, s[i], f, pf, n, u);

        static void BlvArrayView1DKernel(Index1D i, ArrayView1D<byte, Stride1D.Dense> s,
            ArrayView<float> f, ArrayView<float> pf, ArrayView<int> n, ArrayView<uint> u) =>
            BlvStore(i, s[i], f, pf, n, u);

        static void BlvSubViewKernel(Index1D i, ArrayView<byte> padded,
            ArrayView<float> f, ArrayView<float> pf, ArrayView<int> n, ArrayView<uint> u) =>
            BlvStore(i, padded.SubView(1)[i], f, pf, n, u);

        static void BlvSubView1DKernel(Index1D i, ArrayView1D<byte, Stride1D.Dense> padded,
            ArrayView<float> f, ArrayView<float> pf, ArrayView<int> n, ArrayView<uint> u) =>
            BlvStore(i, padded.SubView(1, BlvCount)[i], f, pf, n, u);

        static void BlvStructKernel(Index1D i, BlvByteParams p,
            ArrayView<float> f, ArrayView<float> pf, ArrayView<int> n, ArrayView<uint> u) =>
            BlvStore(i, p.Data[i], f, pf, n, u);

        [MethodImpl(MethodImplOptions.NoInlining)]
        static byte BlvHelperLoad(ArrayView1D<byte, Stride1D.Dense> s, int index) => s[index];

        static void BlvHelperKernel(Index1D i, ArrayView1D<byte, Stride1D.Dense> s,
            ArrayView<float> f, ArrayView<float> pf, ArrayView<int> n, ArrayView<uint> u) =>
            BlvStore(i, BlvHelperLoad(s, i), f, pf, n, u);

        static void BlvGenericKernel<T>(Index1D i, ArrayView1D<T, Stride1D.Dense> s,
            ArrayView<float> f, ArrayView<float> pf, ArrayView<int> n, ArrayView<uint> u)
            where T : unmanaged, INumber<T>
        {
            float v = PrecisionConvert.ConvertToSingle(s[i]);
            f[i] = v;
            pf[i] = NumericConvert.ToFloat32(s[i]);
            n[i] = (int)v;
            u[i] = (uint)(int)v;
        }

        static void BlvGenericArrayViewKernel<T>(Index1D i, ArrayView<T> s,
            ArrayView<float> f, ArrayView<float> pf, ArrayView<int> n, ArrayView<uint> u)
            where T : unmanaged, INumber<T>
        {
            float v = PrecisionConvert.ConvertToSingle(s[i]);
            f[i] = v;
            pf[i] = NumericConvert.ToFloat32(s[i]);
            n[i] = (int)v;
            u[i] = (uint)(int)v;
        }

        // ---- sbyte / ushort / short ----
        static void BlvSByteArrayViewKernel(Index1D i, ArrayView<sbyte> s,
            ArrayView<float> f, ArrayView<float> pf, ArrayView<int> n, ArrayView<uint> u) =>
            BlvStore(i, s[i], f, pf, n, u);

        static void BlvSByteArrayView1DKernel(Index1D i, ArrayView1D<sbyte, Stride1D.Dense> s,
            ArrayView<float> f, ArrayView<float> pf, ArrayView<int> n, ArrayView<uint> u) =>
            BlvStore(i, s[i], f, pf, n, u);

        static void BlvSByteStructKernel(Index1D i, BlvSByteParams p,
            ArrayView<float> f, ArrayView<float> pf, ArrayView<int> n, ArrayView<uint> u) =>
            BlvStore(i, p.Data[i], f, pf, n, u);

        static void BlvUShortArrayViewKernel(Index1D i, ArrayView<ushort> s,
            ArrayView<float> f, ArrayView<float> pf, ArrayView<int> n, ArrayView<uint> u) =>
            BlvStore(i, s[i], f, pf, n, u);

        static void BlvUShortArrayView1DKernel(Index1D i, ArrayView1D<ushort, Stride1D.Dense> s,
            ArrayView<float> f, ArrayView<float> pf, ArrayView<int> n, ArrayView<uint> u) =>
            BlvStore(i, s[i], f, pf, n, u);

        static void BlvUShortStructKernel(Index1D i, BlvUShortParams p,
            ArrayView<float> f, ArrayView<float> pf, ArrayView<int> n, ArrayView<uint> u) =>
            BlvStore(i, p.Data[i], f, pf, n, u);

        static void BlvShortArrayViewKernel(Index1D i, ArrayView<short> s,
            ArrayView<float> f, ArrayView<float> pf, ArrayView<int> n, ArrayView<uint> u) =>
            BlvStore(i, s[i], f, pf, n, u);

        static void BlvShortArrayView1DKernel(Index1D i, ArrayView1D<short, Stride1D.Dense> s,
            ArrayView<float> f, ArrayView<float> pf, ArrayView<int> n, ArrayView<uint> u) =>
            BlvStore(i, s[i], f, pf, n, u);

        static void BlvShortStructKernel(Index1D i, BlvShortParams p,
            ArrayView<float> f, ArrayView<float> pf, ArrayView<int> n, ArrayView<uint> u) =>
            BlvStore(i, p.Data[i], f, pf, n, u);

        // ---- sign reinterprets (the IR elides them: byte and sbyte are both Int8, ushort and short both Int16) ----
        static void BlvByteAsSByteKernel(Index1D i, ArrayView<byte> s,
            ArrayView<float> f, ArrayView<float> pf, ArrayView<int> n, ArrayView<uint> u) =>
            BlvStore(i, unchecked((sbyte)s[i]), f, pf, n, u);

        static void BlvByteAsSByteStructKernel(Index1D i, BlvByteParams p,
            ArrayView<float> f, ArrayView<float> pf, ArrayView<int> n, ArrayView<uint> u) =>
            BlvStore(i, unchecked((sbyte)p.Data[i]), f, pf, n, u);

        static void BlvSByteAsByteKernel(Index1D i, ArrayView<sbyte> s,
            ArrayView<float> f, ArrayView<float> pf, ArrayView<int> n, ArrayView<uint> u) =>
            BlvStore(i, unchecked((byte)s[i]), f, pf, n, u);

        static void BlvUShortAsShortKernel(Index1D i, ArrayView<ushort> s,
            ArrayView<float> f, ArrayView<float> pf, ArrayView<int> n, ArrayView<uint> u) =>
            BlvStore(i, unchecked((short)s[i]), f, pf, n, u);

        static void BlvShortAsUShortKernel(Index1D i, ArrayView<short> s,
            ArrayView<float> f, ArrayView<float> pf, ArrayView<int> n, ArrayView<uint> u) =>
            BlvStore(i, unchecked((ushort)s[i]), f, pf, n, u);

        // ---- 64-bit targets (emulated i64 / f64 on WebGPU and WebGL) ----
        static void BlvWideArrayView1DKernel(Index1D i, ArrayView1D<byte, Stride1D.Dense> s, ArrayView<long> l, ArrayView<double> d) =>
            BlvStoreWide(i, s[i], l, d);

        static void BlvWideStructKernel(Index1D i, BlvByteParams p, ArrayView<long> l, ArrayView<double> d) =>
            BlvStoreWide(i, p.Data[i], l, d);

        static void BlvWideUShortStructKernel(Index1D i, BlvUShortParams p, ArrayView<long> l, ArrayView<double> d) =>
            BlvStoreWide(i, p.Data[i], l, d);

        static void BlvWideByteAsSByteKernel(Index1D i, ArrayView<byte> s, ArrayView<long> l, ArrayView<double> d) =>
            BlvStoreWide(i, unchecked((sbyte)s[i]), l, d);

        static void BlvWideUShortAsShortKernel(Index1D i, ArrayView<ushort> s, ArrayView<long> l, ArrayView<double> d) =>
            BlvStoreWide(i, unchecked((short)s[i]), l, d);

        // ---- packed unsigned 4-bit in a body struct ----
        public struct BlvQUInt4Params { public int Unused; public ArrayView<QUInt4> Data; }

        static void BlvQUInt4ArrayView1DKernel(Index1D i, ArrayView1D<QUInt4, Stride1D.Dense> s, ArrayView<int> n, ArrayView<float> f)
        {
            n[i] = s[i];
            f[i] = s[i];
        }

        static void BlvQUInt4StructKernel(Index1D i, BlvQUInt4Params p, ArrayView<int> n, ArrayView<float> f)
        {
            n[i] = p.Data[i];
            f[i] = p.Data[i];
        }

        // The k-th of the 256 test values: every byte pattern, high half first; for 16 bits 0xFFFF, 0x8000, 0x7FFF and
        // the 0x0101 multiples between (both halves, both bytes of the word set).
        static int BlvBits(int k, int bits) => bits == 8 ? 0xFF - k : k switch { 1 => 0x8000, 2 => 0x7FFF, _ => 257 * (0xFF - k) };

        async Task RunSubWordLoad<T>(string shape, int bits, Func<int, T> fromBits, Func<T, int> expected,
            Func<Accelerator, MemoryBuffer1D<T, Stride1D.Dense>, MemoryBuffer1D<T, Stride1D.Dense>, int, Func<Task<List<string>>>> launch)
            where T : unmanaged => await RunTest(async accelerator =>
        {
            var values = new T[BlvCount];
            for (int k = 0; k < BlvCount; k++)
                values[k] = fromBits(BlvBits(k, bits));
            // the padded copy has one junk element first: the sub-view shapes read from element 1
            var padded = new T[BlvCount + 1];
            padded[0] = fromBits(bits == 8 ? 0xC3 : 0xC3C3);
            Array.Copy(values, 0, padded, 1, BlvCount);
            using var plainBuf = accelerator.Allocate1D(values);
            using var paddedBuf = accelerator.Allocate1D(padded);
            var errors = await launch(accelerator, plainBuf, paddedBuf, BlvCount)();
            for (int e = 0; e < errors.Count; e++)
            {
                // the launcher reports "k|output|got"; turn the index into the input value and its expectation
                var parts = errors[e].Split('|');
                int k = int.Parse(parts[0]);
                errors[e] = $"{typeof(T).Name} 0x{BlvBits(k, bits):X} (expect {expected(values[k])}) -> {parts[1]} {parts[2]}";
            }
            if (errors.Count > 0)
                throw new Exception($"{BackendName} {shape}: sub-word loads wrong: {string.Join("; ", errors)}");
        });

        // the 4-output launch (float, PrecisionConvert/NumericConvert float, int, uint)
        Task RunSubWordLoad4<T>(string shape, int bits, Func<int, T> fromBits, Func<T, int> expected, bool padded,
            Action<Accelerator, ArrayView1D<T, Stride1D.Dense>, ArrayView<float>, ArrayView<float>, ArrayView<int>, ArrayView<uint>> launch)
            where T : unmanaged => RunSubWordLoad<T>(shape, bits, fromBits, expected, (a, plainBuf, paddedBuf, count) => async () =>
        {
            using var f = a.Allocate1D<float>(count);
            using var pf = a.Allocate1D<float>(count);
            using var n = a.Allocate1D<int>(count);
            using var u = a.Allocate1D<uint>(count);
            launch(a, padded ? paddedBuf.View : plainBuf.View, f.View, pf.View, n.View, u.View);
            await a.SynchronizeAsync();
            var gf = await f.CopyToHostAsync<float>();
            var gpf = await pf.CopyToHostAsync<float>();
            var gn = await n.CopyToHostAsync<int>();
            var gu = await u.CopyToHostAsync<uint>();
            var hostValues = new T[count];
            for (int k = 0; k < count; k++) hostValues[k] = fromBits(BlvBits(k, bits));
            var errors = new List<string>();
            for (int k = 0; k < count && errors.Count < 12; k++)
            {
                int v = expected(hostValues[k]);
                if (gf[k] != v) errors.Add($"{k}|float|{gf[k]:R}");
                if (gpf[k] != v) errors.Add($"{k}|PrecisionConvert/NumericConvert float|{gpf[k]:R}");
                if (gn[k] != v) errors.Add($"{k}|int|{gn[k]}");
                if (gu[k] != unchecked((uint)v)) errors.Add($"{k}|uint|{gu[k]}");
            }
            return errors;
        });

        // the 64-bit launch (long, double)
        Task RunSubWordLoadWide<T>(string shape, int bits, Func<int, T> fromBits, Func<T, int> expected,
            Action<Accelerator, ArrayView1D<T, Stride1D.Dense>, ArrayView<long>, ArrayView<double>> launch)
            where T : unmanaged => RunSubWordLoad<T>(shape, bits, fromBits, expected, (a, plainBuf, paddedBuf, count) => async () =>
        {
            using var l = a.Allocate1D<long>(count);
            using var d = a.Allocate1D<double>(count);
            launch(a, plainBuf.View, l.View, d.View);
            await a.SynchronizeAsync();
            var gl = await l.CopyToHostAsync<long>();
            var gd = await d.CopyToHostAsync<double>();
            var errors = new List<string>();
            for (int k = 0; k < count && errors.Count < 12; k++)
            {
                int v = expected(fromBits(BlvBits(k, bits)));
                if (gl[k] != v) errors.Add($"{k}|long|{gl[k]}");
                if (gd[k] != v) errors.Add($"{k}|double|{gd[k]:R}");
            }
            return errors;
        });

        static byte BlvByte(int bits) => (byte)bits;
        static sbyte BlvSByte(int bits) => unchecked((sbyte)bits);
        static ushort BlvUShort(int bits) => (ushort)bits;
        static short BlvShort(int bits) => unchecked((short)bits);

        Task RunByteLoad(string shape, bool padded, Action<Accelerator, ArrayView1D<byte, Stride1D.Dense>, ArrayView<float>, ArrayView<float>, ArrayView<int>, ArrayView<uint>> launch) =>
            RunSubWordLoad4<byte>(shape, 8, BlvByte, b => b, padded, launch);

        // ---- byte: every view shape ----
        [TestMethod]
        public async Task ByteLoad_ArrayView_ZeroExtends() => await RunByteLoad("ArrayView<byte>", false,
            (a, s, f, pf, n, u) => a.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>,
                ArrayView<float>, ArrayView<float>, ArrayView<int>, ArrayView<uint>>(BlvArrayViewKernel)(BlvCount, s.BaseView, f, pf, n, u));

        [TestMethod]
        public async Task ByteLoad_ArrayView1DDense_ZeroExtends() => await RunByteLoad("ArrayView1D<byte, Dense>", false,
            (a, s, f, pf, n, u) => a.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<byte, Stride1D.Dense>,
                ArrayView<float>, ArrayView<float>, ArrayView<int>, ArrayView<uint>>(BlvArrayView1DKernel)(BlvCount, s, f, pf, n, u));

        [TestMethod]
        public async Task ByteLoad_InKernelSubView_ZeroExtends() => await RunByteLoad("ArrayView<byte>.SubView(1)", true,
            (a, s, f, pf, n, u) => a.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>,
                ArrayView<float>, ArrayView<float>, ArrayView<int>, ArrayView<uint>>(BlvSubViewKernel)(BlvCount, s.BaseView, f, pf, n, u));

        [TestMethod]
        public async Task ByteLoad_InKernelSubView1D_ZeroExtends() => await RunByteLoad("ArrayView1D<byte, Dense>.SubView(1, n)", true,
            (a, s, f, pf, n, u) => a.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<byte, Stride1D.Dense>,
                ArrayView<float>, ArrayView<float>, ArrayView<int>, ArrayView<uint>>(BlvSubView1DKernel)(BlvCount, s, f, pf, n, u));

        [TestMethod]
        public async Task ByteLoad_HostSubViewArgument_ZeroExtends() => await RunByteLoad("host SubView(1) argument", true,
            (a, s, f, pf, n, u) => a.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<byte, Stride1D.Dense>,
                ArrayView<float>, ArrayView<float>, ArrayView<int>, ArrayView<uint>>(BlvArrayView1DKernel)(BlvCount, s.SubView(1, BlvCount), f, pf, n, u));

        [TestMethod]
        public async Task ByteLoad_StructParameterView_ZeroExtends() => await RunByteLoad("struct { ArrayView<byte> }", false,
            (a, s, f, pf, n, u) => a.LoadAutoGroupedStreamKernel<Index1D, BlvByteParams,
                ArrayView<float>, ArrayView<float>, ArrayView<int>, ArrayView<uint>>(BlvStructKernel)(
                BlvCount, new BlvByteParams { Unused = 7, Data = s.BaseView }, f, pf, n, u));

        [TestMethod]
        public async Task ByteLoad_NoInliningHelper_ZeroExtends() => await RunByteLoad("NoInlining helper", false,
            (a, s, f, pf, n, u) => a.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<byte, Stride1D.Dense>,
                ArrayView<float>, ArrayView<float>, ArrayView<int>, ArrayView<uint>>(BlvHelperKernel)(BlvCount, s, f, pf, n, u));

        [TestMethod]
        public async Task ByteLoad_GenericINumber1DDense_ZeroExtends() => await RunByteLoad("generic INumber<T> ArrayView1D<T, Dense>", false,
            (a, s, f, pf, n, u) => a.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<byte, Stride1D.Dense>,
                ArrayView<float>, ArrayView<float>, ArrayView<int>, ArrayView<uint>>(BlvGenericKernel<byte>)(BlvCount, s, f, pf, n, u));

        [TestMethod]
        public async Task ByteLoad_GenericINumberArrayView_ZeroExtends() => await RunByteLoad("generic INumber<T> ArrayView<T>", false,
            (a, s, f, pf, n, u) => a.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>,
                ArrayView<float>, ArrayView<float>, ArrayView<int>, ArrayView<uint>>(BlvGenericArrayViewKernel<byte>)(BlvCount, s.BaseView, f, pf, n, u));

        // ---- sbyte ----
        [TestMethod]
        public async Task SByteLoad_ArrayView_SignExtends() => await RunSubWordLoad4<sbyte>("ArrayView<sbyte>", 8, BlvSByte, b => b, false,
            (a, s, f, pf, n, u) => a.LoadAutoGroupedStreamKernel<Index1D, ArrayView<sbyte>,
                ArrayView<float>, ArrayView<float>, ArrayView<int>, ArrayView<uint>>(BlvSByteArrayViewKernel)(BlvCount, s.BaseView, f, pf, n, u));

        [TestMethod]
        public async Task SByteLoad_ArrayView1DDense_SignExtends() => await RunSubWordLoad4<sbyte>("ArrayView1D<sbyte, Dense>", 8, BlvSByte, b => b, false,
            (a, s, f, pf, n, u) => a.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<sbyte, Stride1D.Dense>,
                ArrayView<float>, ArrayView<float>, ArrayView<int>, ArrayView<uint>>(BlvSByteArrayView1DKernel)(BlvCount, s, f, pf, n, u));

        [TestMethod]
        public async Task SByteLoad_StructParameterView_SignExtends() => await RunSubWordLoad4<sbyte>("struct { ArrayView<sbyte> }", 8, BlvSByte, b => b, false,
            (a, s, f, pf, n, u) => a.LoadAutoGroupedStreamKernel<Index1D, BlvSByteParams,
                ArrayView<float>, ArrayView<float>, ArrayView<int>, ArrayView<uint>>(BlvSByteStructKernel)(
                BlvCount, new BlvSByteParams { Unused = 7, Data = s.BaseView }, f, pf, n, u));

        [TestMethod]
        public async Task SByteLoad_GenericINumber1DDense_SignExtends() => await RunSubWordLoad4<sbyte>("generic INumber<T> ArrayView1D<sbyte, Dense>", 8, BlvSByte, b => b, false,
            (a, s, f, pf, n, u) => a.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<sbyte, Stride1D.Dense>,
                ArrayView<float>, ArrayView<float>, ArrayView<int>, ArrayView<uint>>(BlvGenericKernel<sbyte>)(BlvCount, s, f, pf, n, u));

        // ---- ushort ----
        [TestMethod]
        public async Task UShortLoad_ArrayView_ZeroExtends() => await RunSubWordLoad4<ushort>("ArrayView<ushort>", 16, BlvUShort, b => b, false,
            (a, s, f, pf, n, u) => a.LoadAutoGroupedStreamKernel<Index1D, ArrayView<ushort>,
                ArrayView<float>, ArrayView<float>, ArrayView<int>, ArrayView<uint>>(BlvUShortArrayViewKernel)(BlvCount, s.BaseView, f, pf, n, u));

        [TestMethod]
        public async Task UShortLoad_ArrayView1DDense_ZeroExtends() => await RunSubWordLoad4<ushort>("ArrayView1D<ushort, Dense>", 16, BlvUShort, b => b, false,
            (a, s, f, pf, n, u) => a.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<ushort, Stride1D.Dense>,
                ArrayView<float>, ArrayView<float>, ArrayView<int>, ArrayView<uint>>(BlvUShortArrayView1DKernel)(BlvCount, s, f, pf, n, u));

        [TestMethod]
        public async Task UShortLoad_StructParameterView_ZeroExtends() => await RunSubWordLoad4<ushort>("struct { ArrayView<ushort> }", 16, BlvUShort, b => b, false,
            (a, s, f, pf, n, u) => a.LoadAutoGroupedStreamKernel<Index1D, BlvUShortParams,
                ArrayView<float>, ArrayView<float>, ArrayView<int>, ArrayView<uint>>(BlvUShortStructKernel)(
                BlvCount, new BlvUShortParams { Unused = 7, Data = s.BaseView }, f, pf, n, u));

        [TestMethod]
        public async Task UShortLoad_GenericINumber1DDense_ZeroExtends() => await RunSubWordLoad4<ushort>("generic INumber<T> ArrayView1D<ushort, Dense>", 16, BlvUShort, b => b, false,
            (a, s, f, pf, n, u) => a.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<ushort, Stride1D.Dense>,
                ArrayView<float>, ArrayView<float>, ArrayView<int>, ArrayView<uint>>(BlvGenericKernel<ushort>)(BlvCount, s, f, pf, n, u));

        // ---- short ----
        [TestMethod]
        public async Task ShortLoad_ArrayView_SignExtends() => await RunSubWordLoad4<short>("ArrayView<short>", 16, BlvShort, b => b, false,
            (a, s, f, pf, n, u) => a.LoadAutoGroupedStreamKernel<Index1D, ArrayView<short>,
                ArrayView<float>, ArrayView<float>, ArrayView<int>, ArrayView<uint>>(BlvShortArrayViewKernel)(BlvCount, s.BaseView, f, pf, n, u));

        [TestMethod]
        public async Task ShortLoad_ArrayView1DDense_SignExtends() => await RunSubWordLoad4<short>("ArrayView1D<short, Dense>", 16, BlvShort, b => b, false,
            (a, s, f, pf, n, u) => a.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<short, Stride1D.Dense>,
                ArrayView<float>, ArrayView<float>, ArrayView<int>, ArrayView<uint>>(BlvShortArrayView1DKernel)(BlvCount, s, f, pf, n, u));

        [TestMethod]
        public async Task ShortLoad_StructParameterView_SignExtends() => await RunSubWordLoad4<short>("struct { ArrayView<short> }", 16, BlvShort, b => b, false,
            (a, s, f, pf, n, u) => a.LoadAutoGroupedStreamKernel<Index1D, BlvShortParams,
                ArrayView<float>, ArrayView<float>, ArrayView<int>, ArrayView<uint>>(BlvShortStructKernel)(
                BlvCount, new BlvShortParams { Unused = 7, Data = s.BaseView }, f, pf, n, u));

        [TestMethod]
        public async Task ShortLoad_GenericINumber1DDense_SignExtends() => await RunSubWordLoad4<short>("generic INumber<T> ArrayView1D<short, Dense>", 16, BlvShort, b => b, false,
            (a, s, f, pf, n, u) => a.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<short, Stride1D.Dense>,
                ArrayView<float>, ArrayView<float>, ArrayView<int>, ArrayView<uint>>(BlvGenericKernel<short>)(BlvCount, s, f, pf, n, u));

        // ---- sign reinterprets ----
        [TestMethod]
        public async Task SubWordReinterpret_ByteAsSByte() => await RunSubWordLoad4<byte>("(sbyte) of an ArrayView<byte> element", 8, BlvByte, b => unchecked((sbyte)b), false,
            (a, s, f, pf, n, u) => a.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>,
                ArrayView<float>, ArrayView<float>, ArrayView<int>, ArrayView<uint>>(BlvByteAsSByteKernel)(BlvCount, s.BaseView, f, pf, n, u));

        [TestMethod]
        public async Task SubWordReinterpret_StructByteAsSByte() => await RunSubWordLoad4<byte>("(sbyte) of a struct { ArrayView<byte> } element", 8, BlvByte, b => unchecked((sbyte)b), false,
            (a, s, f, pf, n, u) => a.LoadAutoGroupedStreamKernel<Index1D, BlvByteParams,
                ArrayView<float>, ArrayView<float>, ArrayView<int>, ArrayView<uint>>(BlvByteAsSByteStructKernel)(
                BlvCount, new BlvByteParams { Unused = 7, Data = s.BaseView }, f, pf, n, u));

        [TestMethod]
        public async Task SubWordReinterpret_SByteAsByte() => await RunSubWordLoad4<sbyte>("(byte) of an ArrayView<sbyte> element", 8, BlvSByte, b => unchecked((byte)b), false,
            (a, s, f, pf, n, u) => a.LoadAutoGroupedStreamKernel<Index1D, ArrayView<sbyte>,
                ArrayView<float>, ArrayView<float>, ArrayView<int>, ArrayView<uint>>(BlvSByteAsByteKernel)(BlvCount, s.BaseView, f, pf, n, u));

        [TestMethod]
        public async Task SubWordReinterpret_UShortAsShort() => await RunSubWordLoad4<ushort>("(short) of an ArrayView<ushort> element", 16, BlvUShort, b => unchecked((short)b), false,
            (a, s, f, pf, n, u) => a.LoadAutoGroupedStreamKernel<Index1D, ArrayView<ushort>,
                ArrayView<float>, ArrayView<float>, ArrayView<int>, ArrayView<uint>>(BlvUShortAsShortKernel)(BlvCount, s.BaseView, f, pf, n, u));

        [TestMethod]
        public async Task SubWordReinterpret_ShortAsUShort() => await RunSubWordLoad4<short>("(ushort) of an ArrayView<short> element", 16, BlvShort, b => unchecked((ushort)b), false,
            (a, s, f, pf, n, u) => a.LoadAutoGroupedStreamKernel<Index1D, ArrayView<short>,
                ArrayView<float>, ArrayView<float>, ArrayView<int>, ArrayView<uint>>(BlvShortAsUShortKernel)(BlvCount, s.BaseView, f, pf, n, u));

        // ---- 64-bit targets ----
        [TestMethod]
        public async Task SubWordLoadWide_ByteArrayView1DDense() => await RunSubWordLoadWide<byte>("ArrayView1D<byte, Dense> to long/double", 8, BlvByte, b => b,
            (a, s, l, d) => a.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<byte, Stride1D.Dense>, ArrayView<long>, ArrayView<double>>(BlvWideArrayView1DKernel)(BlvCount, s, l, d));

        [TestMethod]
        public async Task SubWordLoadWide_ByteStructParameterView() => await RunSubWordLoadWide<byte>("struct { ArrayView<byte> } to long/double", 8, BlvByte, b => b,
            (a, s, l, d) => a.LoadAutoGroupedStreamKernel<Index1D, BlvByteParams, ArrayView<long>, ArrayView<double>>(BlvWideStructKernel)(
                BlvCount, new BlvByteParams { Unused = 7, Data = s.BaseView }, l, d));

        [TestMethod]
        public async Task SubWordLoadWide_UShortStructParameterView() => await RunSubWordLoadWide<ushort>("struct { ArrayView<ushort> } to long/double", 16, BlvUShort, b => b,
            (a, s, l, d) => a.LoadAutoGroupedStreamKernel<Index1D, BlvUShortParams, ArrayView<long>, ArrayView<double>>(BlvWideUShortStructKernel)(
                BlvCount, new BlvUShortParams { Unused = 7, Data = s.BaseView }, l, d));

        [TestMethod]
        public async Task SubWordLoadWide_ByteAsSByte() => await RunSubWordLoadWide<byte>("(sbyte) of an ArrayView<byte> element to long/double", 8, BlvByte, b => unchecked((sbyte)b),
            (a, s, l, d) => a.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<long>, ArrayView<double>>(BlvWideByteAsSByteKernel)(BlvCount, s.BaseView, l, d));

        [TestMethod]
        public async Task SubWordLoadWide_UShortAsShort() => await RunSubWordLoadWide<ushort>("(short) of an ArrayView<ushort> element to long/double", 16, BlvUShort, b => unchecked((short)b),
            (a, s, l, d) => a.LoadAutoGroupedStreamKernel<Index1D, ArrayView<ushort>, ArrayView<long>, ArrayView<double>>(BlvWideUShortAsShortKernel)(BlvCount, s.BaseView, l, d));

        // ---- QUInt4 (packed unsigned 4-bit) ----
        async Task RunQUInt4Load(string shape, Action<Accelerator, ArrayView1D<QUInt4, Stride1D.Dense>, ArrayView<int>, ArrayView<float>> launch) =>
            await RunTest(async accelerator =>
        {
            var expected = new int[BlvCount];
            for (int k = 0; k < BlvCount; k++) expected[k] = 15 - (k % 16); // every code at both nibble positions, high codes first
            var packed = new byte[BlvCount / 2];
            for (int k = 0; k < packed.Length; k++)
                packed[k] = (byte)((expected[2 * k] & 0xF) | ((expected[2 * k + 1] & 0xF) << 4));
            using var qBuf = accelerator.Allocate1D<QUInt4>(BlvCount);
            ((IContiguousArrayView)qBuf.View.BaseView).AsRawArrayView().CopyFromCPU(packed);
            using var nBuf = accelerator.Allocate1D<int>(BlvCount);
            using var fBuf = accelerator.Allocate1D<float>(BlvCount);
            try
            {
                launch(accelerator, qBuf.View, nBuf.View, fBuf.View);
            }
            catch (UnsupportedKernelFeatureException ex) when (accelerator.AcceleratorType == AcceleratorType.Wasm && shape.StartsWith("struct"))
            {
                // Wasm wires packed 4-bit views as direct parameters only and refuses one inside a struct (loud, not wrong)
                throw new UnsupportedTestException($"Wasm: {ex.Message}");
            }
            await accelerator.SynchronizeAsync();
            var gn = await nBuf.CopyToHostAsync<int>();
            var gf = await fBuf.CopyToHostAsync<float>();
            var errors = new List<string>();
            for (int k = 0; k < BlvCount && errors.Count < 12; k++)
            {
                if (gn[k] != expected[k]) errors.Add($"code {expected[k]} -> int {gn[k]}");
                if (gf[k] != expected[k]) errors.Add($"code {expected[k]} -> float {gf[k]:R}");
            }
            if (errors.Count > 0)
                throw new Exception($"{BackendName} {shape}: QUInt4 loads wrong (a high code negative = sign-extended): {string.Join("; ", errors)}");
        });

        [TestMethod]
        public async Task QUInt4Load_ArrayView1DDense_ZeroExtends() => await RunQUInt4Load("ArrayView1D<QUInt4, Dense>",
            (a, s, n, f) => a.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<QUInt4, Stride1D.Dense>, ArrayView<int>, ArrayView<float>>(BlvQUInt4ArrayView1DKernel)(BlvCount, s, n, f));

        [TestMethod]
        public async Task QUInt4Load_StructParameterView_ZeroExtends() => await RunQUInt4Load("struct { ArrayView<QUInt4> }",
            (a, s, n, f) => a.LoadAutoGroupedStreamKernel<Index1D, BlvQUInt4Params, ArrayView<int>, ArrayView<float>>(BlvQUInt4StructKernel)(
                BlvCount, new BlvQUInt4Params { Unused = 7, Data = s.BaseView }, n, f));
    }
}
