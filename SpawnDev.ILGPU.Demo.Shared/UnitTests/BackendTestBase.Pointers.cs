using System;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Pointer arithmetic in kernels (unsafe code and System.Runtime.CompilerServices.Unsafe) as C# compiles it: byte offsets, structures of any size, backwards, and
    // differences. `(byte*)p + 1` of an int pointer read byte 0: the offset was divided by the size of an int. Every kernel also runs as .NET code on arrays.
    public abstract partial class BackendTestBase
    {
        public struct PointerFields { public int A; public short B; public byte C, D; public int E; }
        const int PointerLength = 24;

        static unsafe void PtrIndex(Index1D i, ArrayView<int> v, ArrayView<PointerFields> s, ArrayView<int> o) { fixed (int* p = &v[0]) o[i] = p[i] + 3 * *(p + i + 1) + 5 * p[2]; }
        static unsafe void PtrFromMiddle(Index1D i, ArrayView<int> v, ArrayView<PointerFields> s, ArrayView<int> o) { fixed (int* p = &v[4]) o[i] = p[i - 2] + 3 * p[-3]; }
        static unsafe void PtrBack(Index1D i, ArrayView<int> v, ArrayView<PointerFields> s, ArrayView<int> o) { fixed (int* p = &v[0]) { var q = p + i + 3; o[i] = *(q - 1) + 3 * *(q - i) + 5 * *(q - 2); } }
        static unsafe void PtrBytes(Index1D i, ArrayView<int> v, ArrayView<PointerFields> s, ArrayView<int> o) { fixed (int* p = &v[0]) { var b = (byte*)p; o[i] = b[1] + 256 * *(b + 2) + 65536 * b[4 * i + 3]; } }
        static unsafe void PtrByteOffsets(Index1D i, ArrayView<int> v, ArrayView<PointerFields> s, ArrayView<int> o) { fixed (int* p = &v[0]) { int at = 4 * i; o[i] = *(int*)((byte*)p + at) + 3 * *(short*)((byte*)p + at + 2); } }
        static unsafe void PtrStructures(Index1D i, ArrayView<int> v, ArrayView<PointerFields> s, ArrayView<int> o) { fixed (PointerFields* p = &s[0]) o[i] = p[i].A + 3 * (p + i + 1)->B + 5 * p[i].C + 7 * (p + 2)->E; }
        static unsafe void PtrStructureBytes(Index1D i, ArrayView<int> v, ArrayView<PointerFields> s, ArrayView<int> o) { fixed (PointerFields* p = &s[0]) { var b = (byte*)(p + i); o[i] = *(short*)(b + 4) + 3 * b[6] + 5 * *(int*)(b + 8); } }
        static unsafe void PtrLocal(Index1D i, ArrayView<int> v, ArrayView<PointerFields> s, ArrayView<int> o)
        {
            PointerFields x; x.A = v[i]; x.B = (short)(i.X - 5); x.C = (byte)(200 + i.X); x.D = 7; x.E = -i; var b = (byte*)&x;
            o[i] = b[0] + 2 * b[1] + 3 * *(short*)(b + 4) + 5 * b[6] + 7 * b[7] + 11 * *(int*)(b + 8);
        }
        static unsafe void PtrLocalWrite(Index1D i, ArrayView<int> v, ArrayView<PointerFields> s, ArrayView<int> o) { int x = 0; var b = (byte*)&x; b[1] = (byte)(i.X + 1); b[3] = 2; o[i] = x; }
        static unsafe void PtrDifference(Index1D i, ArrayView<int> v, ArrayView<PointerFields> s, ArrayView<int> o) { fixed (int* p = &v[0]) { int* q = p + 2 * i, r = p + 3; o[i] = (int)(q - r); } }
        static unsafe void PtrLoop(Index1D i, ArrayView<int> v, ArrayView<PointerFields> s, ArrayView<int> o) { fixed (int* p = &v[0]) { int sum = 0; int* q = p; for (int k = 0; k <= i; k++) sum += *q++ * (k + 1); o[i] = sum; } }
        static unsafe void PtrUnsafeAdd(Index1D i, ArrayView<int> v, ArrayView<PointerFields> s, ArrayView<int> o) =>
            o[i] = Unsafe.Add(ref v[0], i) + 3 * Unsafe.Add(ref v[5], -2) + 5 * Unsafe.Subtract(ref v[12], i) + 7 * Unsafe.Add(ref s[0], i).E + 11 * Unsafe.Add(ref v[0], (nint)i);
        static unsafe void PtrUnsafeBytes(Index1D i, ArrayView<int> v, ArrayView<PointerFields> s, ArrayView<int> o) => o[i] = Unsafe.AddByteOffset(ref v[0], (nint)(4 * i)) + 3 * Unsafe.AddByteOffset(ref v[1], (nint)4);
        static unsafe void PtrWrite(Index1D i, ArrayView<int> v, ArrayView<PointerFields> s, ArrayView<int> o) { fixed (int* p = &v[0], q = &o[0]) *(q + i) = p[i] ^ 5; }
        static unsafe void PtrWriteFloat(Index1D i, ArrayView<int> v, ArrayView<PointerFields> s, ArrayView<int> o) { fixed (int* q = &o[0]) *(float*)(q + i) = i.X * 0.5f - 1; }
        static unsafe void PtrFloatBits(Index1D i, ArrayView<int> v, ArrayView<PointerFields> s, ArrayView<int> o) { float f = i.X * 0.5f - 1; fixed (int* p = &v[0]) o[i] = *(int*)&f + (int)(*(float*)(p + i) * 0) + ((byte*)&f)[3]; }
        static unsafe void PtrLongParts(Index1D i, ArrayView<int> v, ArrayView<PointerFields> s, ArrayView<int> o) { long x = v[i] * 300L; var p = (int*)&x; int parts = p[0] ^ p[1]; p[1] = i.X + 7; o[i] = parts + 3 * (int)(x >> 32) + 5 * (int)x; }
        static unsafe void PtrStack(Index1D i, ArrayView<int> v, ArrayView<PointerFields> s, ArrayView<int> o)
        {
            var a = stackalloc int[8]; for (int k = 0; k < 8; k++) a[k] = v[k + i.X];
            var b = (byte*)a; b[4 * (i.X % 8) + 1] = 77; o[i] = *(a + i.X % 8) + 3 * a[7] + 5 * b[9];
        }
        static unsafe void PtrChosen(Index1D i, ArrayView<int> v, ArrayView<PointerFields> s, ArrayView<int> o) { fixed (int* p = &v[0]) { int* q = i.X % 3 == 1 ? p + 5 : p + i; o[i] = q[2] + 3 * *(short*)(q + 1); } }
        static unsafe void PtrBool(Index1D i, ArrayView<int> v, ArrayView<PointerFields> s, ArrayView<int> o) { bool x = v[i] > 0, y = false; *(byte*)&y = (byte)(i.X % 2); o[i] = *(byte*)&x + (y ? 10 : 20); }
        // The example of Docs/kernels.md
        static unsafe void PtrDocs(Index1D i, ArrayView<int> data, ArrayView<PointerFields> s, ArrayView<int> output)
        {
            fixed (int* p = &data[0])
            {
                int sum = 0;
                for (int* q = p; q < p + 4; q++) sum += *q;
                byte second = ((byte*)(p + i))[1];
                output[i] = sum + second;
            }
        }

        // Two arrays have two addresses, and no address of memory is null: browsers (and GPUs in local memory) count from 0 in each array
        static unsafe void PtrCompare(Index1D i, ArrayView<int> v, ArrayView<PointerFields> s, ArrayView<int> o)
        {
            var a = stackalloc int[4]; var b = stackalloc int[4]; int x = i; PointerFields y = s[i];
            for (int k = 0; k < 4; k++) { a[k] = i; b[k] = k; }
            fixed (int* p = &v[0])
            {
                int* c = i.X % 2 == 0 ? a : a + 1;
                o[i] = (a == b ? 1 : 0) + (a + i.X % 4 == a + 2 ? 2 : 0) + (a != b ? 4 : 0) + (p == null ? 8 : 0) + (a == null ? 16 : 0) + (p + i < p + 3 ? 32 : 0) + ((a < b) != (b < a) ? 64 : 0)
                    + (&x == null ? 128 : 0) + (c == b ? 256 : 0) + (c != null ? 512 : 0) + (c == a ? 1024 : 0) + (p == a ? 2048 : 0) + (&y.A == &y.E ? 4096 : 0) + (b > null ? 8192 : 0) + a[i.X % 4] * 0 + b[0] * x;
            }
        }
        static void PtrReferences(Index1D i, ArrayView<int> v, ArrayView<PointerFields> s, ArrayView<int> o)
        {
            int x = i, y = i;
            o[i] = (Unsafe.AreSame(ref v[i], ref v[3]) ? 1 : 0) + (Unsafe.AreSame(ref x, ref y) ? 2 : 0) + (Unsafe.IsAddressLessThan(ref v[i], ref v[4]) ? 4 : 0) + (Unsafe.IsAddressGreaterThan(ref v[i], ref v[4]) ? 8 : 0)
                + (Unsafe.IsNullRef(ref v[0]) ? 16 : 0) + (Unsafe.IsNullRef(ref x) ? 32 : 0) + 64 * (int)Unsafe.ByteOffset(ref v[1], ref v[i]) + (x - y);
        }
        static unsafe void PtrFixedArrays(Index1D i, ArrayView<int> v, ArrayView<PointerFields> s, ArrayView<int> o)
        {
            var a = new int[4]; for (int k = 0; k < a.Length; k++) a[k] = v[i + k];
            Span<int> b = a; ReadOnlySpan<int> t = [3, 1, 4, 1, 5];
            fixed (int* p = a, q = b, r = t) { p[1] += 5; o[i] = p[i.X % 4] + 3 * *(q + 1) + 5 * r[i.X % 5] + (a != null ? 7 : 11); }
        }
        // null as "nothing found yet"
        static unsafe void PtrNullBest(Index1D i, ArrayView<int> v, ArrayView<PointerFields> s, ArrayView<int> o)
        {
            fixed (int* q = &v[i]) { int* best = null; for (int* p = q; p < q + 8; p++) if (best == null || (*p & 1023) < (*best & 1023)) best = p; o[i] = *best + (int)(best - q); }
        }
        static unsafe void PtrNullFind(Index1D i, ArrayView<int> v, ArrayView<PointerFields> s, ArrayView<int> o)
        {
            fixed (int* q = &v[0]) { int* found = null; for (int k = 0; k < 6; k++) if ((q[k] & 7) == i.X) { found = q + k; break; } o[i] = found != null ? *found : -1; }
        }
        static unsafe void PtrNullChosen(Index1D i, ArrayView<int> v, ArrayView<PointerFields> s, ArrayView<int> o)
        {
            fixed (int* q = &v[0])
            {
                int* p = i % 2 == 0 ? q + i : null, r = i % 3 == 0 ? q + i : null; byte* b = null; if (i % 4 == 1) b = (byte*)q + i;
                o[i] = (p != null ? *p & 63 : 77) + (p == r ? 100 : 200) + (p != r ? 1000 : 2000) + (b == null ? 10000 : 20000 + *b);
            }
        }
        static unsafe void PtrNullLocal(Index1D i, ArrayView<int> v, ArrayView<PointerFields> s, ArrayView<int> o)
        {
            int x = v[i], y = 5; int* p = null; if (i % 3 == 1) p = &x; int* z = &y; if (i % 3 == 2) z = null;
            if (p != null) *p += 1; if (z != null) *z += 2; o[i] = (p == null ? 3 : *p) + (z == null ? 100 : *z) + x + y;
        }
        static unsafe int PtrReadOr(int* p, int other) => p != null ? *p : other;
        static unsafe void PtrNullArgument(Index1D i, ArrayView<int> v, ArrayView<PointerFields> s, ArrayView<int> o)
        {
            fixed (int* q = &v[0]) o[i] = PtrReadOr(null, 5) + PtrReadOr(q + i, 6) + PtrReadOr(i % 2 == 0 ? null : q + 1, 9);
        }
        unsafe struct PtrCursor { public int* At; public int Count; }
        static unsafe void PtrNullField(Index1D i, ArrayView<int> v, ArrayView<PointerFields> s, ArrayView<int> o)
        {
            fixed (int* q = &v[0]) { PtrCursor c = default; for (int k = 0; k < i; k++) { if (c.At == null) c.At = q + 2; else c.At++; c.Count++; } o[i] = c.At == null ? c.Count - 1 : *c.At + c.Count; }
        }
        static void PtrNullReference(Index1D i, ArrayView<int> v, ArrayView<PointerFields> s, ArrayView<int> o)
        {
            ref int r = ref Unsafe.NullRef<int>(); if (i % 2 == 0) r = ref v[i]; o[i] = Unsafe.IsNullRef(ref r) ? 3 : r;
        }
        // One type is written, another one read: C compilers (OpenCL) may use the old number unless they are told that both share memory
        static unsafe void PtrParts(Index1D i, ArrayView<int> v, ArrayView<int> o)
        {
            fixed (int* q = &o[2 * i])
            {
                *q = v[i]; ((short*)q)[1] = (short)(i.X + 3); int a = *q;
                q[1] = a; *(float*)(q + 1) = a * 0.5f; q[1] += *(q + 1) >> 23;
            }
        }
        static void PtrPartsOfViews(Index1D i, ArrayView<int> v, ArrayView<int> o)
        {
            var s = o.Cast<short>(); var f = o.Cast<float>();
            o[2 * i] = v[i]; s[4 * i + 1] = (short)(i.X + 3); int a = o[2 * i];
            o[2 * i + 1] = a; f[2 * i + 1] = a * 0.5f; o[2 * i + 1] += o[2 * i + 1] >> 23;
        }
        static unsafe void PtrTwoBuffers(Index1D i, ArrayView<int> v, ArrayView<int> o) { fixed (int* p = &v[0], q = &o[0]) o[i] = p == q ? 1 : 2; }

        // What the kernels have to give, from the C# meaning of the expressions
        static byte PtrByte(int[] v, int at) => (byte)(v[at / 4] >> (at % 4 * 8));

        static int PointerStack(int i, int[] v, PointerFields[] s)
        {
            var bytes = new byte[32]; Buffer.BlockCopy(v, 4 * i, bytes, 0, 32); bytes[4 * (i % 8) + 1] = 77;
            return unchecked(BitConverter.ToInt32(bytes, 4 * (i % 8)) + 3 * BitConverter.ToInt32(bytes, 28) + 5 * bytes[9]);
        }

        async Task PointerCase(Accelerator accelerator, string name, Action<Index1D, ArrayView<int>, ArrayView<PointerFields>, ArrayView<int>> kernel, Func<int, int[], PointerFields[], int> want, System.Text.StringBuilder report)
        {
            const int n = 10;
            var v = Enumerable.Range(0, PointerLength).Select(k => unchecked((k + 1) * 0x01234567 + k * 77)).ToArray();
            var s = Enumerable.Range(0, PointerLength).Select(k => new PointerFields { A = k * 1000 + 1, B = (short)(k * 100 - 300), C = (byte)(k * 9 + 1), D = (byte)(255 - k), E = -k * 70000 }).ToArray();
            try
            {
                using var bv = accelerator.Allocate1D(v); using var bs = accelerator.Allocate1D(s); using var o = accelerator.Allocate1D<int>(n);
                accelerator.LoadAutoGroupedStreamKernel(kernel)(n, bv.View, bs.View, o.View); await accelerator.SynchronizeAsync();
                var got = await o.CopyToHostAsync<int>();
                for (int i = 0; i < n; i++)
                    if (got[i] != want(i, v, s)) { report.Append($" {name}: thread {i} has {got[i]}, expected {want(i, v, s)};"); break; }
            }
            catch (Exception ex)
            {
                var e = ex; while (e.InnerException != null) e = e.InnerException;
                report.Append($" {name}: {e.GetType().Name} {e.Message.Split('\n')[0]};");
            }
        }

        [TestMethod]
        public async Task Pointers_LikeDotNet() => await RunTest(async accelerator =>
        {
            var r = new System.Text.StringBuilder();
            unchecked
            {
                await PointerCase(accelerator, "elements", PtrIndex, (i, v, s) => v[i] + 3 * v[i + 1] + 5 * v[2], r);
                await PointerCase(accelerator, "negative indices", PtrFromMiddle, (i, v, s) => v[i + 2] + 3 * v[1], r);
                await PointerCase(accelerator, "backwards", PtrBack, (i, v, s) => v[i + 2] + 3 * v[3] + 5 * v[i + 1], r);
                await PointerCase(accelerator, "bytes", PtrBytes, (i, v, s) => PtrByte(v, 1) + 256 * PtrByte(v, 2) + 65536 * PtrByte(v, 4 * i + 3), r);
                await PointerCase(accelerator, "byte offsets", PtrByteOffsets, (i, v, s) => v[i] + 3 * (v[i] >> 16), r);
                await PointerCase(accelerator, "structures", PtrStructures, (i, v, s) => s[i].A + 3 * s[i + 1].B + 5 * s[i].C + 7 * s[2].E, r);
                await PointerCase(accelerator, "bytes of structures", PtrStructureBytes, (i, v, s) => s[i].B + 3 * s[i].C + 5 * s[i].E, r);
                await PointerCase(accelerator, "a local structure", PtrLocal, (i, v, s) => (byte)v[i] + 2 * (byte)(v[i] >> 8) + 3 * (i - 5) + 5 * (200 + i) + 7 * 7 - 11 * i, r);
                await PointerCase(accelerator, "bytes of a local int", PtrLocalWrite, (i, v, s) => (i + 1) << 8 | 2 << 24, r);
                await PointerCase(accelerator, "differences", PtrDifference, (i, v, s) => 2 * i - 3, r);
                await PointerCase(accelerator, "a walking pointer", PtrLoop, (i, v, s) => Enumerable.Range(0, i + 1).Aggregate(0, (sum, k) => sum + v[k] * (k + 1)), r);
                await PointerCase(accelerator, "Unsafe.Add", PtrUnsafeAdd, (i, v, s) => v[i] + 3 * v[3] + 5 * v[12 - i] + 7 * s[i].E + 11 * v[i], r);
                await PointerCase(accelerator, "Unsafe.AddByteOffset", PtrUnsafeBytes, (i, v, s) => v[i] + 3 * v[2], r);
                await PointerCase(accelerator, "writes", PtrWrite, (i, v, s) => v[i] ^ 5, r);
                await PointerCase(accelerator, "a float written into ints", PtrWriteFloat, (i, v, s) => BitConverter.SingleToInt32Bits(i * 0.5f - 1), r);
                await PointerCase(accelerator, "the bits of a float", PtrFloatBits, (i, v, s) => BitConverter.SingleToInt32Bits(i * 0.5f - 1) + (int)((uint)BitConverter.SingleToInt32Bits(i * 0.5f - 1) >> 24), r);
                await PointerCase(accelerator, "parts of a long", PtrLongParts, (i, v, s) => ((int)(v[i] * 300L) ^ (int)(v[i] * 300L >> 32)) + 3 * (i + 7) + 5 * (int)(v[i] * 300L), r);
                await PointerCase(accelerator, "stackalloc", PtrStack, PointerStack, r);
                await PointerCase(accelerator, "a chosen pointer", PtrChosen, (i, v, s) => v[(i % 3 == 1 ? 5 : i) + 2] + 3 * (short)v[(i % 3 == 1 ? 5 : i) + 1], r);
                await PointerCase(accelerator, "a bool as a byte", PtrBool, (i, v, s) => (v[i] > 0 ? 1 : 0) + (i % 2 == 1 ? 10 : 20), r);
                await PointerCase(accelerator, "a loop that compares pointers", PtrDocs, (i, v, s) => v[0] + v[1] + v[2] + v[3] + (byte)(v[i] >> 8), r);
                await PointerCase(accelerator, "comparisons of addresses", PtrCompare, (i, v, s) => (i % 4 == 2 ? 2 : 0) + 4 + (i < 3 ? 32 : 0) + 64 + 512 + (i % 2 == 0 ? 1024 : 0) + 8192, r);
                await PointerCase(accelerator, "comparisons of references", PtrReferences, (i, v, s) => (i == 3 ? 1 : 0) + (i < 4 ? 4 : 0) + (i > 4 ? 8 : 0) + 64 * 4 * (i - 1), r);
                await PointerCase(accelerator, "fixed arrays and spans", PtrFixedArrays, (i, v, s) => v[i + i % 4] + (i % 4 == 1 ? 5 : 0) + 3 * (v[i + 1] + 5) + 5 * new[] { 3, 1, 4, 1, 5 }[i % 5] + 7, r);
            }
            if (r.Length > 0) throw new Exception(r.ToString());
        });

        static int NullBest(int i, int[] v) { int best = i; for (int k = i; k < i + 8; k++) if ((v[k] & 1023) < (v[best] & 1023)) best = k; return v[best] + best - i; }
        static int NullChosen(int i, int[] v)
        {
            int p = i % 2 == 0 ? i : -1, r = i % 3 == 0 ? i : -1;
            return (p >= 0 ? v[p] & 63 : 77) + (p == r ? 100 : 200) + (p != r ? 1000 : 2000) + (i % 4 == 1 ? 20000 + PtrByte(v, i) : 10000);
        }
        static int NullLocal(int i, int[] v) { int x = v[i], y = 5, m = i % 3; if (m == 1) x++; if (m != 2) y += 2; return (m == 1 ? x : 3) + (m == 2 ? 100 : y) + x + y; }

        // null is a value of a pointer: a shader has no address for it, and the number 0 is a good address of local memory on CUDA
        [TestMethod]
        public async Task Pointers_Null() => await RunTest(async accelerator =>
        {
            var r = new System.Text.StringBuilder();
            unchecked
            {
                await PointerCase(accelerator, "the best so far", PtrNullBest, (i, v, s) => NullBest(i, v), r);
                await PointerCase(accelerator, "found or not", PtrNullFind, (i, v, s) => v.Take(6).Where(x => (x & 7) == i).DefaultIfEmpty(-1).First(), r);
                await PointerCase(accelerator, "chosen or null", PtrNullChosen, (i, v, s) => NullChosen(i, v), r);
                await PointerCase(accelerator, "local variables", PtrNullLocal, (i, v, s) => NullLocal(i, v), r);
                await PointerCase(accelerator, "an argument", PtrNullArgument, (i, v, s) => 5 + v[i] + (i % 2 == 0 ? 9 : v[1]), r);
                await PointerCase(accelerator, "a field", PtrNullField, (i, v, s) => i == 0 ? -1 : v[1 + i] + i, r);
                await PointerCase(accelerator, "a reference", PtrNullReference, (i, v, s) => i % 2 == 0 ? v[i] : 3, r);
            }
            if (r.Length > 0) throw new Exception(r.ToString());
        });

        [TestMethod]
        public async Task Pointers_PartsOfABuffer() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType is AcceleratorType.WebGPU or AcceleratorType.WebGL) throw new UnsupportedTestException("Shaders cannot write a part of a number into a buffer.");
            const int n = 16;
            var v = Enumerable.Range(0, n).Select(k => k * 70001 - 5).ToArray();
            foreach (var (name, kernel) in new (string, Action<Index1D, ArrayView<int>, ArrayView<int>>)[] { ("pointers", PtrParts), ("views", PtrPartsOfViews) })
            {
                using var bv = accelerator.Allocate1D(v); using var o = accelerator.Allocate1D<int>(2 * n);
                accelerator.LoadAutoGroupedStreamKernel(kernel)(n, bv.View, o.View); await accelerator.SynchronizeAsync();
                var got = await o.CopyToHostAsync<int>();
                for (int i = 0; i < n; i++)
                {
                    int a = (v[i] & 0xFFFF) | (i + 3) << 16, b = BitConverter.SingleToInt32Bits(a * 0.5f); b += b >> 23;
                    if (got[2 * i] != a || got[2 * i + 1] != b) throw new Exception($"{name}, {i}: {got[2 * i]} and {got[2 * i + 1]}, expected {a} and {b}");
                }
            }
        });

        // If two buffers are the same one is not known in a shader: it must not answer
        [TestMethod]
        public async Task Pointers_ComparedAcrossBuffers() => await RunTest(async accelerator =>
        {
            using var v = accelerator.Allocate1D(new[] { 1, 2, 3 }); using var o = accelerator.Allocate1D<int>(3);
            try { accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>>(PtrTwoBuffers)(3, v.View, o.View); await accelerator.SynchronizeAsync(); }
            catch (Exception ex) when (accelerator.AcceleratorType is AcceleratorType.WebGPU or AcceleratorType.WebGL)
            {
                var e = ex; while (e.InnerException != null) e = e.InnerException;
                if (e is not UnsupportedKernelFeatureException) throw;
                return;
            }
            if (accelerator.AcceleratorType is AcceleratorType.WebGPU or AcceleratorType.WebGL) throw new Exception("the kernel was not refused");
            var got = await o.CopyToHostAsync<int>();
            if (got[0] != 2 || got[2] != 2) throw new Exception($"two buffers are the same: {string.Join(",", got)}");
        });
    }
}
