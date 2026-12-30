using System;
using System.Reflection;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Backends;
using ILGPU.Backends.EntryPoints;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // CudaAsm.Emit with several OUTPUT operands (2026-10-17). Before: Emit could return one value, and an instruction with
    // several result registers (mma.sync writes four) had to go through EmitRef, which round-trips every operand through a
    // local-memory slot. After: Emit(asm, out T0, out T1, ..., T_k ...) keeps operands in registers, and the PTX backend binds
    // an `out` local that is used only as an emit output to the register the statement wrote (no st.local / ld.local).
    // CUDA only: inline PTX has no meaning elsewhere.
    public abstract partial class BackendTestBase
    {
        static void CudaAsmFourOutKernel(Index1D i, ArrayView<uint> a, ArrayView<uint> b, ArrayView<uint> o)
        {
            uint x = a[i], y = b[i];
            CudaAsm.Emit(
                "{\n\t" +
                "   add.u32 %0, %4, %5;\n\t" +
                "   sub.u32 %1, %4, %5;\n\t" +
                "   mul.lo.u32 %2, %4, %5;\n\t" +
                "   xor.b32 %3, %4, %5;\n\t" +
                "}",
                out uint sum, out uint diff, out uint prod, out uint xr, x, y);
            o[i * 4] = sum;
            o[i * 4 + 1] = diff;
            o[i * 4 + 2] = prod;
            o[i * 4 + 3] = xr;
        }

        // two outputs where one is carried across loop iterations (the register must not alias the previous iteration's value)
        static void CudaAsmLoopCarriedKernel(Index1D i, ArrayView<uint> a, ArrayView<uint> o)
        {
            uint acc = 0, last = 0;
            for (int k = 0; k < 8; k++)
            {
                uint v = a[i] + (uint)k;
                CudaAsm.Emit("add.u32 %0, %2, %3; mul.lo.u32 %1, %2, %3;", out uint s, out uint m, acc, v);
                acc = s;
                last = m;
            }
            o[i * 2] = acc;
            o[i * 2 + 1] = last;
        }

        [TestMethod]
        public async Task CudaAsm_FourOutputs_ComputeInRegisters() => await RunTest(async accelerator =>
        {
            if (accelerator is not CudaAccelerator cuda)
                throw new UnsupportedTestException($"{accelerator.AcceleratorType}: inline PTX is CUDA-only");
            const int n = 1024;
            var a = new uint[n]; var b = new uint[n];
            for (int i = 0; i < n; i++) { a[i] = (uint)(i * 2654435761u); b[i] = (uint)(i * 40503u + 7); }
            using var ab = accelerator.Allocate1D(a); using var bb = accelerator.Allocate1D(b);
            using var ob = accelerator.Allocate1D<uint>(n * 4);
            var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<uint>, ArrayView<uint>, ArrayView<uint>>(CudaAsmFourOutKernel);
            kernel((Index1D)n, ab.View, bb.View, ob.View);
            await accelerator.SynchronizeAsync();
            var got = await ob.CopyToHostAsync<uint>();
            for (int i = 0; i < n; i++)
            {
                uint x = a[i], y = b[i];
                if (got[i * 4] != unchecked(x + y) || got[i * 4 + 1] != unchecked(x - y) || got[i * 4 + 2] != unchecked(x * y) || got[i * 4 + 3] != (x ^ y))
                    throw new Exception($"CudaAsm 4-output mismatch at [{i}]: got {got[i * 4]},{got[i * 4 + 1]},{got[i * 4 + 2]},{got[i * 4 + 3]}");
            }
            // the outputs must live in registers: no local-memory traffic in the generated PTX
            var method = typeof(BackendTestBase).GetMethod(nameof(CudaAsmFourOutKernel), BindingFlags.Static | BindingFlags.NonPublic)!;
            var entry = EntryPointDescription.FromImplicitlyGroupedKernel(method);
            var ptx = ((global::ILGPU.Backends.PTX.PTXCompiledKernel)cuda.Backend.Compile(entry, default)).PTXAssembly;
            if (ptx.Contains("st.local") || ptx.Contains("ld.local"))
                throw new Exception("inline PTX outputs were stored to local memory (st.local/ld.local in the PTX)");
        });

        [TestMethod]
        public async Task CudaAsm_LoopCarriedOutputs_KeepTheirValues() => await RunTest(async accelerator =>
        {
            if (accelerator is not CudaAccelerator)
                throw new UnsupportedTestException($"{accelerator.AcceleratorType}: inline PTX is CUDA-only");
            const int n = 512;
            var a = new uint[n];
            for (int i = 0; i < n; i++) a[i] = (uint)(i * 97 + 3);
            using var ab = accelerator.Allocate1D(a);
            using var ob = accelerator.Allocate1D<uint>(n * 2);
            var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<uint>, ArrayView<uint>>(CudaAsmLoopCarriedKernel);
            kernel((Index1D)n, ab.View, ob.View);
            await accelerator.SynchronizeAsync();
            var got = await ob.CopyToHostAsync<uint>();
            for (int i = 0; i < n; i++)
            {
                uint acc = 0, last = 0;
                for (int k = 0; k < 8; k++) { uint v = a[i] + (uint)k; uint s = unchecked(acc + v), m = unchecked(acc * v); acc = s; last = m; }
                if (got[i * 2] != acc || got[i * 2 + 1] != last)
                    throw new Exception($"loop-carried emit outputs wrong at [{i}]: expected {acc},{last} got {got[i * 2]},{got[i * 2 + 1]}");
            }
        });

        // A variable that a statement writes AND that the program assigns itself (2026-12-30, found by Tuvok). It lives in a
        // register; its own assignments were dropped, and a read before the statement in the code read memory nobody had written.

        // the statement runs only for some threads: the others keep the first value
        static void CudaAsmVariableKeptKernel(Index1D i, ArrayView<uint> a, ArrayView<uint> o)
        {
            uint x = 5u;
            if ((a[i] & 1u) == 0u) CudaAsm.Emit("add.u32 %0, %1, 100;", out x, a[i]);
            o[i] = x;
        }

        // assigned after the statement, only for some threads
        static void CudaAsmVariableChangedKernel(Index1D i, ArrayView<uint> a, ArrayView<uint> o)
        {
            CudaAsm.Emit("add.u32 %0, %1, 100;", out uint x, a[i]);
            if ((a[i] & 2u) != 0u) x = x * 3u + 1u;
            o[i] = x;
        }

        // carried through a loop, and the statement, which reads and writes it, runs only in some rounds
        static void CudaAsmVariableLoopKernel(Index1D i, ArrayView<uint> a, ArrayView<uint> o)
        {
            uint x = 7u;
            for (uint k = 0; k < (a[i] & 15u) + 1u; k++)
            {
                uint before = x;
                if (((a[i] + k) & 1u) == 0u) CudaAsm.Emit("mad.lo.u32 %0, %1, 3, %2;", out x, x, k);
                else x = before + 11u;
            }
            o[i] = x;
        }

        // two statements write one variable
        static void CudaAsmVariableTwiceKernel(Index1D i, ArrayView<uint> a, ArrayView<uint> o)
        {
            CudaAsm.Emit("add.u32 %0, %1, 1;", out uint x, a[i]);
            uint first = x;
            CudaAsm.Emit("mul.lo.u32 %0, %1, 7;", out x, x);
            o[i] = x ^ (first << 3);
        }

        // small types: their registers are wider than they are
        static void CudaAsmVariableSmallKernel(Index1D i, ArrayView<uint> a, ArrayView<uint> o)
        {
            byte b = (byte)(a[i] + 250u);
            if ((a[i] & 1u) == 0u) CudaAsm.Emit("mov.b16 %0, 9;", out b);
            global::ILGPU.Half h = (global::ILGPU.Half)(float)(a[i] & 255u);
            if ((a[i] & 2u) == 0u) CudaAsm.Emit("mov.b16 %0, 0x3C00;", out h);
            BFloat16 f = (BFloat16)(1f + (a[i] & 1023u) * 0.0009765625f);
            if ((a[i] & 4u) == 0u) CudaAsm.Emit("mov.f32 %0, 0f40000000;", out f);
            o[i] = b + (uint)(float)h * 1000u + ((uint)((float)f * 1024f) << 18);
        }

        static uint CudaAsmVariableWant(int kernel, uint a)
        {
            unchecked
            {
                uint x;
                switch (kernel)
                {
                    case 0: return (a & 1u) == 0u ? a + 100u : 5u;
                    case 1: x = a + 100u; return (a & 2u) != 0u ? x * 3u + 1u : x;
                    case 2:
                        x = 7u;
                        for (uint k = 0; k < (a & 15u) + 1u; k++) x = ((a + k) & 1u) == 0u ? x * 3u + k : x + 11u;
                        return x;
                    case 3: return ((a + 1u) * 7u) ^ ((a + 1u) << 3);
                    default:
                        byte b = (a & 1u) == 0u ? (byte)9 : (byte)(a + 250u);
                        uint h = (a & 2u) == 0u ? 1u : a & 255u;
                        float f = (a & 4u) == 0u ? 2f : (float)(BFloat16)(1f + (a & 1023u) * 0.0009765625f);
                        return b + h * 1000u + ((uint)(f * 1024f) << 18);
                }
            }
        }

        [TestMethod]
        public async Task CudaAsm_AVariableOfAStatement_KeepsItsOwnAssignments() => await RunTest(async accelerator =>
        {
            if (accelerator is not CudaAccelerator cuda)
                throw new UnsupportedTestException($"{accelerator.AcceleratorType}: inline PTX is CUDA-only");
            const int n = 4096;
            var a = new uint[n];
            for (int i = 0; i < n; i++) a[i] = (uint)(i * 40503u + 7);
            using var ab = accelerator.Allocate1D(a);
            using var ob = accelerator.Allocate1D<uint>(n);
            var wrong = new System.Collections.Generic.List<string>();
            var kernels = new Action<Index1D, ArrayView<uint>, ArrayView<uint>>[]
                { CudaAsmVariableKeptKernel, CudaAsmVariableChangedKernel, CudaAsmVariableLoopKernel, CudaAsmVariableTwiceKernel, CudaAsmVariableSmallKernel };
            for (int k = 0; k < kernels.Length; k++)
            {
                var name = kernels[k].Method.Name;
                try
                {
                    accelerator.LoadAutoGroupedStreamKernel(kernels[k])((Index1D)n, ab.View, ob.View);
                    await accelerator.SynchronizeAsync();
                    var got = await ob.CopyToHostAsync<uint>();
                    int bad = 0, at = -1;
                    for (int i = 0; i < n; i++) if (got[i] != CudaAsmVariableWant(k, a[i])) { bad++; if (at < 0) at = i; }
                    if (bad > 0) wrong.Add($"{name}: {bad} of {n} wrong, first for {a[at]}: {got[at]}, want {CudaAsmVariableWant(k, a[at])}");
                    // the variable lives in a register, whatever writes it
                    var ptx = ((global::ILGPU.Backends.PTX.PTXCompiledKernel)cuda.Backend.Compile(
                        EntryPointDescription.FromImplicitlyGroupedKernel(kernels[k].Method), default)).PTXAssembly;
                    if (ptx.Contains("st.local") || ptx.Contains("ld.local")) wrong.Add($"{name}: the variable is in local memory");
                }
                catch (Exception e) { wrong.Add($"{name}: {e.GetType().Name} {e.Message.Split('\n')[0]}"); }
            }
            if (wrong.Count > 0) throw new Exception(string.Join("; ", wrong));
        });
    }
}
