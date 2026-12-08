using System;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Tuvok (ML Trellis2 tiled attention, 2026-12-08): CrossD80 compiled to an 18,130,194-byte Wasm function, past V8's
    // 7,654,321-byte limit ("Compiling function #0 failed: size > maximum function size"), so ML routed Wasm around the tiled
    // attention kernel. A Wasm kernel with barriers runs in phases and saves its locals at every yield; the save was spliced in
    // at EVERY barrier site: CrossD80 had a 42,676-byte save at 386 sites (16.5 MB). Now one save per function, after $exit
    // (186,113 bytes for CrossD80). This kernel has 64 barrier sites with 16 values live across all of them.
    public abstract partial class BackendTestBase
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static int ManyBarrierRound(ArrayView<int> sh, int lid, int x, int k)
        {
            sh[lid] = x;
            Group.Barrier();
            x = x * 3 + sh[(lid + k) & 63];
            Group.Barrier();
            return x;
        }

        static void ManyBarrierSitesKernel(ArrayView<int> p, ArrayView<int> o)
        {
            var sh = SharedMemory.Allocate<int>(64);
            int lid = Group.IdxX;
            int a0 = p[0] + lid * 1;
            int a1 = p[1] + lid * 2;
            int a2 = p[2] + lid * 3;
            int a3 = p[3] + lid * 4;
            int a4 = p[4] + lid * 5;
            int a5 = p[5] + lid * 6;
            int a6 = p[6] + lid * 7;
            int a7 = p[7] + lid * 8;
            int a8 = p[8] + lid * 9;
            int a9 = p[9] + lid * 10;
            int a10 = p[10] + lid * 11;
            int a11 = p[11] + lid * 12;
            int a12 = p[12] + lid * 13;
            int a13 = p[13] + lid * 14;
            int a14 = p[14] + lid * 15;
            int a15 = p[15] + lid * 16;
            a0 = ManyBarrierRound(sh, lid, a0, 1);
            a1 = ManyBarrierRound(sh, lid, a1, 2);
            a2 = ManyBarrierRound(sh, lid, a2, 3);
            a3 = ManyBarrierRound(sh, lid, a3, 4);
            a4 = ManyBarrierRound(sh, lid, a4, 5);
            a5 = ManyBarrierRound(sh, lid, a5, 6);
            a6 = ManyBarrierRound(sh, lid, a6, 7);
            a7 = ManyBarrierRound(sh, lid, a7, 8);
            a8 = ManyBarrierRound(sh, lid, a8, 9);
            a9 = ManyBarrierRound(sh, lid, a9, 10);
            a10 = ManyBarrierRound(sh, lid, a10, 11);
            a11 = ManyBarrierRound(sh, lid, a11, 12);
            a12 = ManyBarrierRound(sh, lid, a12, 13);
            a13 = ManyBarrierRound(sh, lid, a13, 14);
            a14 = ManyBarrierRound(sh, lid, a14, 15);
            a15 = ManyBarrierRound(sh, lid, a15, 16);
            a0 = ManyBarrierRound(sh, lid, a0, 17);
            a1 = ManyBarrierRound(sh, lid, a1, 18);
            a2 = ManyBarrierRound(sh, lid, a2, 19);
            a3 = ManyBarrierRound(sh, lid, a3, 20);
            a4 = ManyBarrierRound(sh, lid, a4, 21);
            a5 = ManyBarrierRound(sh, lid, a5, 22);
            a6 = ManyBarrierRound(sh, lid, a6, 23);
            a7 = ManyBarrierRound(sh, lid, a7, 24);
            a8 = ManyBarrierRound(sh, lid, a8, 25);
            a9 = ManyBarrierRound(sh, lid, a9, 26);
            a10 = ManyBarrierRound(sh, lid, a10, 27);
            a11 = ManyBarrierRound(sh, lid, a11, 28);
            a12 = ManyBarrierRound(sh, lid, a12, 29);
            a13 = ManyBarrierRound(sh, lid, a13, 30);
            a14 = ManyBarrierRound(sh, lid, a14, 31);
            a15 = ManyBarrierRound(sh, lid, a15, 32);
            o[Grid.GlobalIndex.X] = a0 * 1 ^ a1 * 3 ^ a2 * 5 ^ a3 * 7 ^ a4 * 9 ^ a5 * 11 ^ a6 * 13 ^ a7 * 15 ^ a8 * 17 ^ a9 * 19 ^ a10 * 21 ^ a11 * 23 ^ a12 * 25 ^ a13 * 27 ^ a14 * 29 ^ a15 * 31;
        }

        static int[] ManyBarrierSitesHost(int[] p, int groups)
        {
            var o = new int[groups * 64];
            for (int g = 0; g < groups; g++)
            {
                var a = new int[16][];
                for (int j = 0; j < 16; j++)
                {
                    a[j] = new int[64];
                    for (int l = 0; l < 64; l++) a[j][l] = p[j] + l * (j + 1);
                }
            HostRound(a[0], 1);
            HostRound(a[1], 2);
            HostRound(a[2], 3);
            HostRound(a[3], 4);
            HostRound(a[4], 5);
            HostRound(a[5], 6);
            HostRound(a[6], 7);
            HostRound(a[7], 8);
            HostRound(a[8], 9);
            HostRound(a[9], 10);
            HostRound(a[10], 11);
            HostRound(a[11], 12);
            HostRound(a[12], 13);
            HostRound(a[13], 14);
            HostRound(a[14], 15);
            HostRound(a[15], 16);
            HostRound(a[0], 17);
            HostRound(a[1], 18);
            HostRound(a[2], 19);
            HostRound(a[3], 20);
            HostRound(a[4], 21);
            HostRound(a[5], 22);
            HostRound(a[6], 23);
            HostRound(a[7], 24);
            HostRound(a[8], 25);
            HostRound(a[9], 26);
            HostRound(a[10], 27);
            HostRound(a[11], 28);
            HostRound(a[12], 29);
            HostRound(a[13], 30);
            HostRound(a[14], 31);
            HostRound(a[15], 32);
                for (int l = 0; l < 64; l++) o[g * 64 + l] = a[0][l] * 1 ^ a[1][l] * 3 ^ a[2][l] * 5 ^ a[3][l] * 7 ^ a[4][l] * 9 ^ a[5][l] * 11 ^ a[6][l] * 13 ^ a[7][l] * 15 ^ a[8][l] * 17 ^ a[9][l] * 19 ^ a[10][l] * 21 ^ a[11][l] * 23 ^ a[12][l] * 25 ^ a[13][l] * 27 ^ a[14][l] * 29 ^ a[15][l] * 31;
            }
            return o;

            static void HostRound(int[] x, int k)
            {
                var sh = (int[])x.Clone();
                for (int l = 0; l < 64; l++) x[l] = x[l] * 3 + sh[(l + k) & 63];
            }
        }

        [TestMethod(Timeout = 120000)]
        public async Task ManyBarrierSites_LocalsLiveAcrossAll_MatchHost_WasmSaveOncePerFunction() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL)
                throw new UnsupportedTestException("WebGL: no group barriers with more than one thread per group");
            if (accelerator.AcceleratorType == AcceleratorType.Wasm)
            {
                // One save per function: with a save at each of the 64 sites this module is several times larger.
                var m = typeof(BackendTestBase).GetMethod(nameof(ManyBarrierSitesKernel), System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static)!;
                var bin = ShaderCompiler.Generate(m, CapabilityProfiles.WasmDefault, new KernelSpecialization(64, null), explicitlyGrouped: true).Binary ?? Array.Empty<byte>();
                if (bin.Length == 0) throw new Exception("ManyBarrierSitesKernel: no Wasm module generated");
                if (bin.Length > MANY_BARRIER_WASM_LIMIT)
                    throw new Exception($"ManyBarrierSitesKernel: Wasm module is {bin.Length:N0} bytes (limit {MANY_BARRIER_WASM_LIMIT:N0}): the phase-mode locals save is being repeated at every barrier site");
            }
            const int groups = 3;
            var pv = new int[16];
            for (int j = 0; j < pv.Length; j++) pv[j] = 1000 * j - 7777 + j * j * 13;
            var kernel = accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<int>>(ManyBarrierSitesKernel);
            using var p = accelerator.Allocate1D(pv);
            using var o = accelerator.Allocate1D<int>(groups * 64);
            kernel(new KernelConfig(groups, 64), p.View, o.View);
            var got = await o.CopyToHostAsync();
            var want = ManyBarrierSitesHost(pv, groups);
            for (int i = 0; i < want.Length; i++)
                if (got[i] != want[i]) throw new Exception($"ManyBarrierSitesKernel[{i}]: got {got[i]}, want {want[i]}");
        });

        const int MANY_BARRIER_WASM_LIMIT = 40000;
    }
}
