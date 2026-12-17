using System;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    public abstract partial class BackendTestBase
    {
        // Apple's Metal compiler (M3 and later): a function called with a literal at one call site and run-time values at others, and
        // left out of line, can use another call's argument at the literal one (WebKit bug 329094, Apple FB25287999; Chrome 159 on a
        // BrowserStack Mac gave 256 of 256 wrong values for WebKit's test shader, 2026-12-16). ILGPU writes NoInlining helpers as
        // shader functions. The bug needs a helper with a loop, two or more calls with run-time values BEFORE the literal one, and
        // those values in a uniform buffer: ILGPU's WebGPU kernels read storage buffers only and are right. A change that moved the
        // scalar parameters to a uniform buffer would bring it in; this test has that shape. Each kernel is run twice: with the
        // literal, and with the same value read from a buffer.

        [MethodImpl(MethodImplOptions.NoInlining)]
        static float LiteralArgWave(float x, float y, float dx, float dy, float t)
        {
            float v = MathF.Sin((x * dx + y * dy) * 10f + t * 1.2732395f) * 0.5f + 0.5f;
            return v * v * 2f - 1f;
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        static float LiteralArgWaveHeight(float x, float y, float time, int n)
        {
            x *= 4.6f; y *= 4.6f;
            float t = time - 8f * MathF.Floor(time / 8f);
            float h = 0f;
            for (int i = 0; i < n; i++)
            {
                float dx = MathF.Sin(i), dy = MathF.Cos(i);
                float a = LiteralArgWave(x, y, dx, dy, t), b = LiteralArgWave(x, y, dx, dy, t - 8f);
                h += a + (b - a) * IntrinsicMath.Clamp(t / 8f, 0f, 1f);
            }
            return 0.5f + 0.5f * h;
        }

        // input: [0] time (2), [1] loop count (1), [2] the literal's value (-10)
        static void LiteralArgFloatKernel(Index1D i, ArrayView<float> input, ArrayView<float> result)
        {
            float x = (i % 16) * 0.11f - 0.8f, y = (i / 16) * 0.07f - 0.5f, time = input[0];
            int n = (int)input[1];
            float p = LiteralArgWaveHeight(x + 0.001f, y, time, n), q = LiteralArgWaveHeight(x, y - 0.001f, time, n);
            result[i] = LiteralArgWaveHeight(x * 0.25f + 0.05f, y, -10f, n) + (p - q) * 0.5f;
        }

        static void LiteralArgFloatRuntimeKernel(Index1D i, ArrayView<float> input, ArrayView<float> result)
        {
            float x = (i % 16) * 0.11f - 0.8f, y = (i / 16) * 0.07f - 0.5f, time = input[0];
            int n = (int)input[1];
            float p = LiteralArgWaveHeight(x + 0.001f, y, time, n), q = LiteralArgWaveHeight(x, y - 0.001f, time, n);
            result[i] = LiteralArgWaveHeight(x * 0.25f + 0.05f, y, input[2], n) + (p - q) * 0.5f;
        }

        // The same with the run-time values as scalar kernel parameters (_scalar_params on WebGPU, uniforms on WebGL).
        static void LiteralArgScalarParamsKernel(Index1D i, ArrayView<float> result, float time, int n)
        {
            float x = (i % 16) * 0.11f - 0.8f, y = (i / 16) * 0.07f - 0.5f;
            float p = LiteralArgWaveHeight(x + 0.001f, y, time, n), q = LiteralArgWaveHeight(x, y - 0.001f, time, n);
            result[i] = LiteralArgWaveHeight(x * 0.25f + 0.05f, y, -10f, n) + (p - q) * 0.5f;
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        static uint LiteralArgMix(uint a, uint key, int rounds)
        {
            for (int k = 0; k < rounds; k++)
            {
                a += key ^ 0x9E3779B9u;
                a ^= (a << 7) | (a >> 25);
                a *= key | 1u;
                a ^= a >> 13;
                a += (key << (k & 31)) | (key >> ((32 - k) & 31));
            }
            return a;
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        static long LiteralArgMix64(long a, long key, int rounds)
        {
            for (int k = 0; k < rounds; k++)
            {
                a += key ^ 0x1E3779B97F4A7C15L;
                a ^= a >> 17;
                a *= key | 1L;
                a -= key << (k & 7);
            }
            return a;
        }

        static uint LiteralArgIntOne(int i, uint key, int rounds) =>
            LiteralArgMix((uint)i, key, rounds) ^ LiteralArgMix((uint)i + 77u, key + (uint)i, rounds) ^ LiteralArgMix((uint)i * 3u, 12345u, rounds);

        static long LiteralArgLongOne(int i, long key, int rounds) =>
            LiteralArgMix64(i, key, rounds) ^ LiteralArgMix64(i + 77L, key + i, rounds) ^ LiteralArgMix64(i * 3L, 12345L, rounds);

        // input: [0] key, [1] rounds
        static void LiteralArgIntKernel(Index1D i, ArrayView<int> input, ArrayView<uint> result, ArrayView<long> result64)
        {
            result[i] = LiteralArgIntOne(i, (uint)input[0], input[1]);
            result64[i] = LiteralArgLongOne(i, input[0], input[1]);
        }

        /// <summary>A NoInlining helper called with a literal and with run-time values: the literal's call must use the literal.</summary>
        [TestMethod]
        public async Task HelperCalledWithLiteralAndRuntimeValue_UsesTheLiteral() => await RunTest(async accelerator =>
        {
            const int n = 256;
            using var input = accelerator.Allocate1D(new[] { 2f, 1f, -10f });
            using var a = accelerator.Allocate1D<float>(n);
            using var b = accelerator.Allocate1D<float>(n);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<float>>(LiteralArgFloatKernel)(n, input.View, a.View);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<float>>(LiteralArgFloatRuntimeKernel)(n, input.View, b.View);
            await accelerator.SynchronizeAsync();
            float[] literal = await a.CopyToHostAsync(), runtime = await b.CopyToHostAsync();
            int wrong = 0; string first = "";
            for (int i = 0; i < n; i++)
                if (!(MathF.Abs(literal[i] - runtime[i]) <= 1e-3f) && wrong++ == 0) first = $"thread {i}: {literal[i]} with the literal, {runtime[i]} with the same value at run time";

            using var c = accelerator.Allocate1D<float>(n);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, float, int>(LiteralArgScalarParamsKernel)(n, c.View, 2f, 1);
            await accelerator.SynchronizeAsync();
            var scalars = await c.CopyToHostAsync();
            int wrongScalars = 0;
            for (int i = 0; i < n; i++)
                if (!(MathF.Abs(scalars[i] - runtime[i]) <= 1e-3f)) wrongScalars++;

            using var keys = accelerator.Allocate1D(new[] { 987654321, 5 });
            using var r = accelerator.Allocate1D<uint>(n);
            using var r64 = accelerator.Allocate1D<long>(n);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<uint>, ArrayView<long>>(LiteralArgIntKernel)(n, keys.View, r.View, r64.View);
            await accelerator.SynchronizeAsync();
            var got = await r.CopyToHostAsync(); var got64 = await r64.CopyToHostAsync();
            int wrongInt = 0, wrongLong = 0;
            for (int i = 0; i < n; i++)
            {
                if (got[i] != LiteralArgIntOne(i, 987654321u, 5)) wrongInt++;
                if (got64[i] != LiteralArgLongOne(i, 987654321L, 5)) wrongLong++;
            }
            if (wrong + wrongScalars + wrongInt + wrongLong > 0)
                throw new Exception($"of {n} threads: float {wrong} wrong{(first == "" ? "" : $" ({first})")}, float with scalar parameters {wrongScalars} wrong, uint {wrongInt} wrong, long {wrongLong} wrong");
        });
    }
}
