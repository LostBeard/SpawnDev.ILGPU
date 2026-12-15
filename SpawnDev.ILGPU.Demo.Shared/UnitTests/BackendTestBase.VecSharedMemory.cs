using System;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Backends;
using ILGPU.Backends.EntryPoints;
using ILGPU.Backends.OpenCL;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // 16-byte (struct-of-4 float) access to WORKGROUP memory. Reported by Tuvok (SpawnDev.ILGPU.ML,
    // 2026-11-29) while giving a tiled GEMM 16-byte shared-memory reads (CUDA ld.shared.v4, +45%):
    //   1. a shared array of a 16-byte struct written FIELD BY FIELD (`s[i].X = v`) produced WGSL that
    //      Dawn rejected ("invalid vector swizzle character": a C#-named `.X` on a vec4<f32> element);
    //   2. a shared FLOAT array read through `Cast<F4>().AsAligned16()` threw at WGSL generation
    //      ("unhandled IR value type 'ViewCast'").
    // Each test runs the same kernel on every backend against a host reference (and, for the GEMM, the
    // scalar-read twin of the kernel), so the WGSL lowering is checked for VALUES, not only for validity.
    // On OpenCL the 16-byte shared accesses must also be ONE vector access (`local float4*`, the array declared
    // 16-byte aligned): ILGPU's OpenCL C had vector accesses for global memory only, so Tuvok's vec-read GEMM got four
    // scalar shared loads there (measured 2048^3 on an RTX 4070: scalar reads 3.03 ms, vec reads 3.01 before, 2.47 after).
    public abstract partial class BackendTestBase
    {
        [StructLayout(LayoutKind.Sequential)]
        public struct VecSharedF4 { public float X, Y, Z, W; }

        const int VS_Group = 64; // threads per group; each group owns 256 floats = 64 VecSharedF4

        // (a) per-field writes into a shared VecSharedF4 array. Phase 1 writes each field of element e from
        // a DIFFERENT thread (constant field, computed element); phase 2 picks the field at run time
        // (`switch (i & 3)`, the shape Tuvok wrote: `s[i >> 2].X = v`). Whole elements are read back, once through
        // AsAligned16 (a 16-byte read) and once plainly.
        static void VecSharedFieldWritesKernel(ArrayView<float> input, ArrayView<float> output)
        {
            var s = SharedMemory.Allocate<VecSharedF4>(VS_Group);
            int t = Group.IdxX;
            int inBase = Grid.IdxX * 256, outBase = Grid.IdxX * 512;

            s[t].X = input[inBase + 4 * t + 0];
            int e1 = (t + 1) & 63, e2 = (t + 2) & 63, e3 = (t + 3) & 63;
            s[e1].Y = input[inBase + 4 * e1 + 1];
            s[e2].Z = input[inBase + 4 * e2 + 2];
            s[e3].W = input[inBase + 4 * e3 + 3];
            Group.Barrier();
            // The AsAligned16 read is what made the element type a WGSL vec4<f32> (any 16-byte aligned view of the
            // type does, as Tuvok's global A4.AsAligned16() did): the field writes above then target a vec4 element.
            var v = s.AsAligned16()[(t * 5) & 63];
            output[outBase + 4 * t + 0] = v.X;
            output[outBase + 4 * t + 1] = v.Y;
            output[outBase + 4 * t + 2] = v.Z;
            output[outBase + 4 * t + 3] = v.W;
            Group.Barrier();

            for (int c = 0; c < 4; c++)
            {
                int i = c * 64 + t;
                float x = input[inBase + 255 - i];
                switch (i & 3)
                {
                    case 0: s[i >> 2].X = x; break;
                    case 1: s[i >> 2].Y = x; break;
                    case 2: s[i >> 2].Z = x; break;
                    default: s[i >> 2].W = x; break;
                }
            }
            Group.Barrier();
            var w = s[(t * 3) & 63];
            output[outBase + 256 + 4 * t + 0] = w.X;
            output[outBase + 256 + 4 * t + 1] = w.Y;
            output[outBase + 256 + 4 * t + 2] = w.Z;
            output[outBase + 256 + 4 * t + 3] = w.W;
        }

        // (b) ONE shared float array accessed both as float and as VecSharedF4 through Cast<VecSharedF4>().AsAligned16(),
        // with barriers between: floats written -> F4 read; then F4 written -> floats read.
        static void VecSharedCastKernel(ArrayView<float> input, ArrayView<float> output)
        {
            var a = SharedMemory.Allocate<float>(256);
            var a4 = a.Cast<VecSharedF4>();
            int t = Group.IdxX;
            int inBase = Grid.IdxX * 256, outBase = Grid.IdxX * 512;

            for (int c = 0; c < 4; c++)
                a[c * 64 + t] = input[inBase + c * 64 + t];
            Group.Barrier();
            var v = a4.AsAligned16()[(t * 7) & 63];
            output[outBase + 4 * t + 0] = v.X;
            output[outBase + 4 * t + 1] = v.Y;
            output[outBase + 4 * t + 2] = v.Z;
            output[outBase + 4 * t + 3] = v.W;
            Group.Barrier();

            a4.AsAligned16()[t] = new VecSharedF4 { X = v.W, Y = v.Z, Z = v.Y, W = v.X };
            Group.Barrier();
            for (int c = 0; c < 4; c++)
                output[outBase + 256 + c * 64 + t] = a[(c * 64 + t * 3) & 255];
        }

        // (d) a shared float array written ONLY as whole 16-byte elements (each invocation writes its own element), read both
        // as 16-byte elements and as floats: no lane is written, so the WGSL keeps array<vec4<f32>> (one 16-byte workgroup
        // access) - WebGPUBackend.ScalarBackedVec4Shared scalar-backs only arrays that get single-lane stores.
        static void VecSharedWholeWritesKernel(ArrayView<float> input, ArrayView<float> output)
        {
            var a = SharedMemory.Allocate<float>(256);
            var a4 = a.Cast<VecSharedF4>().AsAligned16();
            int t = Group.IdxX;
            int inBase = Grid.IdxX * 256, outBase = Grid.IdxX * 512;
            a4[t] = new VecSharedF4 { X = input[inBase + 4 * t], Y = input[inBase + 4 * t + 1], Z = input[inBase + 4 * t + 2], W = input[inBase + 4 * t + 3] };
            Group.Barrier();
            var v = a4[(t * 5) & 63];
            output[outBase + 4 * t + 0] = v.X;
            output[outBase + 4 * t + 1] = v.Y;
            output[outBase + 4 * t + 2] = v.Z;
            output[outBase + 4 * t + 3] = v.W;
            for (int c = 0; c < 4; c++)
                output[outBase + 256 + c * 64 + t] = a[(c * 64 + t * 3) & 255];
        }

        static float VecSharedInput(int i) => ((i * 37) % 101) * 0.25f - 12.5f;

        static async Task<float[]> RunVecSharedKernel(Accelerator accelerator, Action<ArrayView<float>, ArrayView<float>> kernelMethod, int groups)
        {
            var input = new float[groups * 256];
            for (int i = 0; i < input.Length; i++) input[i] = VecSharedInput(i);
            using var inBuf = accelerator.Allocate1D(input);
            using var outBuf = accelerator.Allocate1D<float>(groups * 512);
            outBuf.MemSetToZero();
            var kernel = accelerator.LoadStreamKernel(kernelMethod);
            kernel(new KernelConfig(groups, VS_Group), inBuf.View, outBuf.View);
            await accelerator.SynchronizeAsync();
            return await outBuf.CopyToHostAsync<float>();
        }

        // the OpenCL C ILGPU generates for an explicitly grouped kernel (null on other backends)
        static string? VecSharedOpenCLSource(Accelerator accelerator, Delegate kernel)
        {
            if (accelerator.AcceleratorType != AcceleratorType.OpenCL) return null;
            var backend = (Backend)typeof(Accelerator).GetProperty("Backend", BindingFlags.NonPublic | BindingFlags.Instance)!.GetValue(accelerator)!;
            var compiled = backend.Compile(EntryPointDescription.FromExplicitlyGroupedKernel(kernel.Method), KernelSpecialization.Empty);
            return ((CLCompiledKernel)compiled).Source;
        }

        static void VecSharedRequireOpenCLVectorAccess(Accelerator accelerator, Delegate kernel, string what)
        {
            var src = VecSharedOpenCLSource(accelerator, kernel);
            if (src == null) return;
            if (!src.Contains("(local float4*)") || !src.Contains("__attribute__((aligned(16)))"))
                throw new Exception($"OpenCL: the 16-byte shared accesses of {what} are not float4 accesses of a 16-byte-aligned local array");
        }

        static void VecSharedCompare(string what, float[] got, float[] expected)
        {
            for (int i = 0; i < expected.Length; i++)
                if (BitConverter.SingleToInt32Bits(got[i]) != BitConverter.SingleToInt32Bits(expected[i]))
                    throw new Exception($"{what}: [{i}] expected {expected[i]}, got {got[i]}");
        }

        [TestMethod]
        public async Task VecShared_StructArrayFieldWrites_MatchHost() => await RunTest(VecSharedFieldWritesRun);

        private async Task VecSharedFieldWritesRun(Accelerator accelerator)
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL)
                throw new UnsupportedTestException("WebGL has no shared memory or barriers.");
            const int groups = 8;
            var got = await RunVecSharedKernel(accelerator, VecSharedFieldWritesKernel, groups);
            var expected = new float[groups * 512];
            for (int g = 0; g < groups; g++)
                for (int t = 0; t < 64; t++)
                    for (int c = 0; c < 4; c++)
                    {
                        expected[g * 512 + 4 * t + c] = VecSharedInput(g * 256 + 4 * ((t * 5) & 63) + c);
                        int i = 4 * ((t * 3) & 63) + c; // phase 2: element i>>2, field i&3 = input[255 - i]
                        expected[g * 512 + 256 + 4 * t + c] = VecSharedInput(g * 256 + 255 - i);
                    }
            VecSharedCompare("VecSharedFieldWrites", got, expected);
        }

        /// <summary>
        /// The WGSL of the VecShared kernels declares no workgroup <c>array&lt;vec4&lt;...&gt;&gt;</c>: their shared arrays get lane
        /// writes from different invocations, and WGSL 8.5.1.3 lets a write to one component of a vector access the whole
        /// vector, so lanes of one workgroup vec4 written by different invocations are a data race. Apple's Metal does that
        /// (a lane store is a read-modify-write of the vector: the VecShared_* tests read zeros on an Apple M6, Chrome 159;
        /// BrowserStack 2026-12-14); WebGPUBackend.ScalarBackedVec4Shared declares such arrays as scalar arrays. On the GPUs
        /// here the race does not show, so this text check is what keeps it out.
        /// </summary>
        /// <summary>
        /// A shared array written only as whole 16-byte elements keeps array&lt;vec4&gt; (no lane is written, so no WGSL data
        /// race) and gives the host's results.
        /// </summary>
        [TestMethod]
        public async Task VecShared_WholeElementWrites_KeepVec4AndMatchHost() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL)
                throw new UnsupportedTestException("WebGL has no shared memory or barriers.");
            const int groups = 4;
            var got = await RunVecSharedKernel(accelerator, VecSharedWholeWritesKernel, groups);
            for (int g = 0; g < groups; g++)
                for (int t = 0; t < 64; t++)
                {
                    int e = (t * 5) & 63;
                    for (int k = 0; k < 4; k++)
                    {
                        float expected = VecSharedInput(g * 256 + 4 * e + k);
                        if (got[g * 512 + 4 * t + k] != expected)
                            throw new Exception($"VecSharedWholeWrites: [{g * 512 + 4 * t + k}] expected {expected}, got {got[g * 512 + 4 * t + k]}");
                    }
                    for (int c = 0; c < 4; c++)
                    {
                        float expected = VecSharedInput(g * 256 + ((c * 64 + t * 3) & 255));
                        if (got[g * 512 + 256 + c * 64 + t] != expected)
                            throw new Exception($"VecSharedWholeWrites scalar read: [{g * 512 + 256 + c * 64 + t}] expected {expected}, got {got[g * 512 + 256 + c * 64 + t]}");
                    }
                }
            if (accelerator is SpawnDev.ILGPU.WebGPU.WebGPUAccelerator webgpu)
            {
                var method = typeof(BackendTestBase).GetMethod(nameof(VecSharedWholeWritesKernel), BindingFlags.NonPublic | BindingFlags.Static)!;
                var wgsl = ((SpawnDev.ILGPU.WebGPU.Backend.WebGPUCompiledKernel)webgpu.Backend.Compile(
                    EntryPointDescription.FromExplicitlyGroupedKernel(method), KernelSpecialization.Empty)).WGSLSource;
                if (!System.Text.RegularExpressions.Regex.IsMatch(wgsl, @"var<workgroup>[^;\n]*array<vec4<"))
                    throw new Exception("a shared array written only as whole 16-byte elements lost its array<vec4> (its 16-byte workgroup accesses)");
            }
        });

        [TestMethod]
        public async Task VecShared_Wgsl_NoVec4WorkgroupArrays() => await RunTest(async accelerator =>
        {
            if (accelerator is not SpawnDev.ILGPU.WebGPU.WebGPUAccelerator webgpu)
                throw new UnsupportedTestException("WebGPU's WGSL only");
            if (!webgpu.Backend.ScalarBackedVec4Shared)
                throw new Exception("WebGPUBackend.ScalarBackedVec4Shared is off by default");
            var flags = BindingFlags.NonPublic | BindingFlags.Public | BindingFlags.Static;
            var bad = new System.Collections.Generic.List<string>();
            foreach (var name in new[] { nameof(VecSharedFieldWritesKernel), nameof(VecSharedCastKernel), nameof(VecSharedSubViewCastKernel), nameof(VecSharedGemmVecKernel) })
            {
                var method = typeof(BackendTestBase).GetMethod(name, flags)!;
                var wgsl = ((SpawnDev.ILGPU.WebGPU.Backend.WebGPUCompiledKernel)webgpu.Backend.Compile(
                    EntryPointDescription.FromExplicitlyGroupedKernel(method), KernelSpecialization.Empty)).WGSLSource;
                var m = System.Text.RegularExpressions.Regex.Match(wgsl, @"var<workgroup>[^;\n]*array<vec4<");
                if (m.Success) bad.Add($"{name}: '{m.Value}'");
                // the report on the declaration (which array lost its 16-byte accesses, and why) for kernel authors
                if (!System.Text.RegularExpressions.Regex.IsMatch(wgsl, @"var<workgroup>[^\n]*// scalar-backed \(WGSL 8\.5\.1\.3[^\n]*(field|scalar) store in "))
                    bad.Add($"{name}: no scalar-backed report on its shared declaration");
            }
            if (bad.Count > 0)
                throw new Exception("workgroup vec4 arrays with lane writes (a WGSL data race; lost writes on Apple Metal): " + string.Join("; ", bad));
            await Task.CompletedTask;
        });


        [TestMethod]
        public async Task VecShared_FloatArrayCastToF4_ReadAndWrite_MatchHost() => await RunTest(VecSharedCastRun);

        private async Task VecSharedCastRun(Accelerator accelerator)
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL)
                throw new UnsupportedTestException("WebGL has no shared memory or barriers.");
            const int groups = 8;
            var got = await RunVecSharedKernel(accelerator, VecSharedCastKernel, groups);
            var expected = new float[groups * 512];
            for (int g = 0; g < groups; g++)
            {
                var a = new float[256];
                for (int t = 0; t < 64; t++)
                    for (int c = 0; c < 4; c++)
                    {
                        float v = VecSharedInput(g * 256 + 4 * ((t * 7) & 63) + c);
                        expected[g * 512 + 4 * t + c] = v;
                        a[4 * t + 3 - c] = v; // the reversed element written back through the F4 view
                    }
                for (int t = 0; t < 64; t++)
                    for (int c = 0; c < 4; c++)
                        expected[g * 512 + 256 + c * 64 + t] = a[(c * 64 + t * 3) & 255];
            }
            VecSharedCompare("VecSharedCast", got, expected);
            VecSharedRequireOpenCLVectorAccess(accelerator, (Action<ArrayView<float>, ArrayView<float>>)VecSharedCastKernel, "VecSharedCastKernel");
        }

        // (b2) sub views before the cast: at a run-time scalar offset (a multiple of 4, as ArrayView.Cast requires, but
        // unknown when the WGSL is generated, so its 16-byte elements go lane by lane) and at a constant 16-byte-aligned
        // offset (whole vec4 slots); the cast views' lengths; a whole-element store and a field store through the
        // run-time-offset view.
        const int VS_SubLen = 264;

        static void VecSharedSubViewCastKernel(ArrayView<float> input, ArrayView<float> output, int off)
        {
            var a = SharedMemory.Allocate<float>(VS_SubLen);
            int t = Group.IdxX;
            int inBase = Grid.IdxX * VS_SubLen, outBase = Grid.IdxX * 640;
            for (int i = t; i < VS_SubLen; i += 64)
                a[i] = input[inBase + i];
            Group.Barrier();
            var u = a.SubView(off).Cast<VecSharedF4>();
            var w = a.SubView(4).Cast<VecSharedF4>();
            var v1 = u[t];
            var v2 = w.AsAligned16()[t];
            output[outBase + 4 * t + 0] = v1.X; output[outBase + 4 * t + 1] = v1.Y; output[outBase + 4 * t + 2] = v1.Z; output[outBase + 4 * t + 3] = v1.W;
            output[outBase + 256 + 4 * t + 0] = v2.X; output[outBase + 256 + 4 * t + 1] = v2.Y; output[outBase + 256 + 4 * t + 2] = v2.Z; output[outBase + 256 + 4 * t + 3] = v2.W;
            output[outBase + 512 + t] = u.IntLength + w.IntLength * 1000 + t;
            Group.Barrier();
            u[t] = new VecSharedF4 { X = v2.W, Y = v2.Z, Z = v2.Y, W = v2.X };
            u[t].Z = v1.X;
            Group.Barrier();
            output[outBase + 576 + t] = a[off + 4 * t + (t & 3)];
        }

        [TestMethod]
        public async Task VecShared_SubViewCastToF4_RuntimeAndConstantOffset_MatchHost() => await RunTest(VecSharedSubViewCastRun);

        private async Task VecSharedSubViewCastRun(Accelerator accelerator)
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL)
                throw new UnsupportedTestException("WebGL has no shared memory or barriers.");
            const int groups = 4, off = 8;
            var input = new float[groups * VS_SubLen];
            for (int i = 0; i < input.Length; i++) input[i] = VecSharedInput(i);
            using var inBuf = accelerator.Allocate1D(input);
            using var outBuf = accelerator.Allocate1D<float>(groups * 640);
            outBuf.MemSetToZero();
            accelerator.LoadStreamKernel<ArrayView<float>, ArrayView<float>, int>(VecSharedSubViewCastKernel)(
                new KernelConfig(groups, VS_Group), inBuf.View, outBuf.View, off);
            await accelerator.SynchronizeAsync();
            var got = await outBuf.CopyToHostAsync<float>();
            var expected = new float[groups * 640];
            for (int g = 0; g < groups; g++)
            {
                var a = new float[VS_SubLen];
                Array.Copy(input, g * VS_SubLen, a, 0, VS_SubLen);
                var v1 = new float[64, 4];
                var v2 = new float[64, 4];
                for (int t = 0; t < 64; t++)
                    for (int c = 0; c < 4; c++)
                    {
                        v1[t, c] = a[off + 4 * t + c];
                        v2[t, c] = a[4 + 4 * t + c];
                        expected[g * 640 + 4 * t + c] = v1[t, c];
                        expected[g * 640 + 256 + 4 * t + c] = v2[t, c];
                    }
                for (int t = 0; t < 64; t++)
                    expected[g * 640 + 512 + t] = (VS_SubLen - off) / 4 + (VS_SubLen - 4) / 4 * 1000 + t;
                for (int t = 0; t < 64; t++)
                {
                    for (int c = 0; c < 4; c++)
                        a[off + 4 * t + c] = v2[t, 3 - c];
                    a[off + 4 * t + 2] = v1[t, 0];
                }
                for (int t = 0; t < 64; t++)
                    expected[g * 640 + 576 + t] = a[off + 4 * t + (t & 3)];
            }
            VecSharedCompare("VecSharedSubViewCast", got, expected);
        }

        // (c) a tiled GEMM in the shape of Tuvok's: a group of T x T threads (T = 16 where the device allows 256 per group,
        // else 8 or 4) computes a 4T x 4T output tile, 4x4 outputs per thread, BK = 8. Both operand tiles are stored k-major
        // in shared float arrays with a padded row (LD = 4T + 4, a multiple of 4 so every row starts 16-byte aligned). The
        // vec kernel reads 4 consecutive floats as one VecSharedF4; the scalar kernel reads the same 4 floats one by one.
        // Integer-valued data keeps every sum exact, so both kernels must equal the host product bit for bit everywhere.
        const int VG_BK = 8, VG_MaxLD = 68;

        [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
        static void VecSharedGemmKernel(ArrayView<float> A, ArrayView<float> B, ArrayView<float> C, int N, int K, int vec)
        {
            var As = SharedMemory.Allocate<float>(VG_BK * VG_MaxLD);
            var Bs = SharedMemory.Allocate<float>(VG_BK * VG_MaxLD);
            var As4 = As.Cast<VecSharedF4>();
            var Bs4 = Bs.Cast<VecSharedF4>();
            int T = Group.DimX == 256 ? 16 : Group.DimX == 64 ? 8 : 4;
            int tile = 4 * T, LD = tile + 4, LD4 = LD / 4;
            int tilesN = N / tile;
            int tm = Grid.IdxX / tilesN, tn = Grid.IdxX - tm * tilesN;
            int tid = Group.IdxX, tx = tid % T, ty = tid / T;
            int mBase = tm * tile, nBase = tn * tile;
            float c00 = 0, c01 = 0, c02 = 0, c03 = 0, c10 = 0, c11 = 0, c12 = 0, c13 = 0;
            float c20 = 0, c21 = 0, c22 = 0, c23 = 0, c30 = 0, c31 = 0, c32 = 0, c33 = 0;
            for (int k0 = 0; k0 < K; k0 += VG_BK)
            {
                for (int idx = tid; idx < tile * VG_BK; idx += T * T)
                {
                    int am = idx / VG_BK, ak = idx % VG_BK;
                    As[ak * LD + am] = A[(mBase + am) * K + k0 + ak];
                    int bk = idx / tile, bn = idx % tile;
                    Bs[bk * LD + bn] = B[(k0 + bk) * N + nBase + bn];
                }
                Group.Barrier();
                for (int kk = 0; kk < VG_BK; kk++)
                {
                    VecSharedF4 a, b;
                    if (vec != 0)
                    {
                        a = As4.AsAligned16()[kk * LD4 + ty];
                        b = Bs4.AsAligned16()[kk * LD4 + tx];
                    }
                    else
                    {
                        int ra = kk * LD + 4 * ty, rb = kk * LD + 4 * tx;
                        a = new VecSharedF4 { X = As[ra], Y = As[ra + 1], Z = As[ra + 2], W = As[ra + 3] };
                        b = new VecSharedF4 { X = Bs[rb], Y = Bs[rb + 1], Z = Bs[rb + 2], W = Bs[rb + 3] };
                    }
                    c00 += a.X * b.X; c01 += a.X * b.Y; c02 += a.X * b.Z; c03 += a.X * b.W;
                    c10 += a.Y * b.X; c11 += a.Y * b.Y; c12 += a.Y * b.Z; c13 += a.Y * b.W;
                    c20 += a.Z * b.X; c21 += a.Z * b.Y; c22 += a.Z * b.Z; c23 += a.Z * b.W;
                    c30 += a.W * b.X; c31 += a.W * b.Y; c32 += a.W * b.Z; c33 += a.W * b.W;
                }
                Group.Barrier();
            }
            int m = mBase + 4 * ty, n = nBase + 4 * tx;
            C[(m + 0) * N + n + 0] = c00; C[(m + 0) * N + n + 1] = c01; C[(m + 0) * N + n + 2] = c02; C[(m + 0) * N + n + 3] = c03;
            C[(m + 1) * N + n + 0] = c10; C[(m + 1) * N + n + 1] = c11; C[(m + 1) * N + n + 2] = c12; C[(m + 1) * N + n + 3] = c13;
            C[(m + 2) * N + n + 0] = c20; C[(m + 2) * N + n + 1] = c21; C[(m + 2) * N + n + 2] = c22; C[(m + 2) * N + n + 3] = c23;
            C[(m + 3) * N + n + 0] = c30; C[(m + 3) * N + n + 1] = c31; C[(m + 3) * N + n + 2] = c32; C[(m + 3) * N + n + 3] = c33;
        }

        // The vec and scalar variants are separate kernels: the body is inlined with a constant `vec`, so each kernel
        // compiles only its own read path.
        static void VecSharedGemmVecKernel(ArrayView<float> A, ArrayView<float> B, ArrayView<float> C, int N, int K) =>
            VecSharedGemmKernel(A, B, C, N, K, 1);
        static void VecSharedGemmScalarKernel(ArrayView<float> A, ArrayView<float> B, ArrayView<float> C, int N, int K) =>
            VecSharedGemmKernel(A, B, C, N, K, 0);

        [TestMethod]
        public async Task VecShared_TiledGemmVecReads_ExactVsScalarAndHost() => await RunTest(VecSharedGemmRun);

        private async Task VecSharedGemmRun(Accelerator accelerator)
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL)
                throw new UnsupportedTestException("WebGL has no shared memory or barriers.");
            int groupSize = accelerator.MaxNumThreadsPerGroup >= 256 ? 256 : accelerator.MaxNumThreadsPerGroup >= 64 ? 64 : 16;
            int tile = groupSize == 256 ? 64 : groupSize == 64 ? 32 : 16;
            const int M = 128, N = 192, K = 64;
            var a = new float[M * K];
            var b = new float[K * N];
            for (int i = 0; i < a.Length; i++) a[i] = (i * 7 % 13) - 6;
            for (int i = 0; i < b.Length; i++) b[i] = (i * 5 % 11) - 5;
            var expected = new float[M * N];
            for (int m = 0; m < M; m++)
                for (int n = 0; n < N; n++)
                {
                    float s = 0;
                    for (int k = 0; k < K; k++) s += a[m * K + k] * b[k * N + n];
                    expected[m * N + n] = s;
                }
            using var aBuf = accelerator.Allocate1D(a);
            using var bBuf = accelerator.Allocate1D(b);
            using var cVec = accelerator.Allocate1D<float>(M * N);
            using var cScalar = accelerator.Allocate1D<float>(M * N);
            int groups = (M / tile) * (N / tile);
            accelerator.LoadStreamKernel<ArrayView<float>, ArrayView<float>, ArrayView<float>, int, int>(VecSharedGemmScalarKernel)(
                new KernelConfig(groups, groupSize), aBuf.View, bBuf.View, cScalar.View, N, K);
            accelerator.LoadStreamKernel<ArrayView<float>, ArrayView<float>, ArrayView<float>, int, int>(VecSharedGemmVecKernel)(
                new KernelConfig(groups, groupSize), aBuf.View, bBuf.View, cVec.View, N, K);
            await accelerator.SynchronizeAsync();
            var gotScalar = await cScalar.CopyToHostAsync<float>();
            var gotVec = await cVec.CopyToHostAsync<float>();
            VecSharedCompare("TiledGemm scalar reads vs host", gotScalar, expected);
            VecSharedCompare("TiledGemm vec reads vs host", gotVec, expected);
            VecSharedRequireOpenCLVectorAccess(accelerator,
                (Action<ArrayView<float>, ArrayView<float>, ArrayView<float>, int, int>)VecSharedGemmVecKernel, "VecSharedGemmVecKernel");
        }
    }
}
