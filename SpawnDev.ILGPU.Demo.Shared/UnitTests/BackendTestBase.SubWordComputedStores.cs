using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;
using Half = ILGPU.Half;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Sub-word elements (Half, ushort, byte: two or four per 32-bit word) stored at COMPUTED indices, the shapes of
    // SpawnDev.ILGPU.ML's GgufBatchDecoder KV cache (StoreImpl<T> / QkvPostImpl<T> with T = Half): a 64-bit element index
    // row * kvC + c, the value through PrecisionConvert.ConvertFromSingle<T>, several store sites per thread into two
    // outputs, a branch choosing the output, and neighbouring elements of one word written by DIFFERENT threads while the
    // elements around them keep their old values. Reported by Tuvok 2026-12-01: on WebGL a Half KV cache made the decoder
    // emit token 0 eight times (an f32 cache matched the reference).
    public abstract partial class BackendTestBase
    {
        // --- the shapes, generic over the element type ---

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void SwKvStore<T>(Index1D i, ArrayView<float> k, ArrayView<float> v, ArrayView1D<T, Stride1D.Dense> kc,
            ArrayView1D<T, Stride1D.Dense> vc, ArrayView<int> posBuf, int kvC, int maxSeq) where T : unmanaged, INumber<T>
        {
            // StoreImpl<T>: row r of kvC values at position p + r of sequence 0, both caches at the same 64-bit index
            int p = posBuf[0];
            int ii = i, r = ii / kvC, c = ii % kvC;
            long at = ((long)0 * maxSeq + p + r) * kvC + c;
            kc[at] = PrecisionConvert.ConvertFromSingle<T>(k[ii]);
            vc[at] = PrecisionConvert.ConvertFromSingle<T>(v[ii]);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void SwPairOrSingle<T>(Index1D i, ArrayView<float> x, ArrayView1D<T, Stride1D.Dense> kc,
            ArrayView1D<T, Stride1D.Dense> vc, int pairs, int rowStart) where T : unmanaged, INumber<T>
        {
            // QkvPostImpl<T>: a thread either writes a PAIR into kc (two store sites, adjacent elements of one word) or one
            // element into vc
            int ii = i;
            long row = rowStart;
            if (ii < pairs)
            {
                kc[row + 2 * ii] = PrecisionConvert.ConvertFromSingle<T>(x[2 * ii]);
                kc[row + 2 * ii + 1] = PrecisionConvert.ConvertFromSingle<T>(x[2 * ii + 1]);
            }
            else
                vc[row + (ii - pairs)] = PrecisionConvert.ConvertFromSingle<T>(x[ii + pairs]);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void SwPermuted<T>(Index1D i, ArrayView<int> perm, ArrayView<float> x, ArrayView1D<T, Stride1D.Dense> dst,
            ArrayView1D<T, Stride1D.Dense> odd) where T : unmanaged, INumber<T>
        {
            // a permutation (the two halves of a word come from different threads), a conditional store, and the odd
            // elements of a second output only (its even elements, the other half of each word, must keep their values)
            int ii = i;
            if (ii % 3 != 1)
                dst[perm[ii]] = PrecisionConvert.ConvertFromSingle<T>(x[ii]);
            odd[ii * 2 + 1] = PrecisionConvert.ConvertFromSingle<T>(x[ii] + 1.0f);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void SwDotRows<T>(Index1D i, ArrayView<float> q, ArrayView1D<T, Stride1D.Dense> kc, ArrayView<float> scores, int kvC, int rowStart)
            where T : unmanaged, INumber<T>
        {
            // ScoresImpl<T>: thread j dots q with cache row rowStart + j (a loop over the row, 64-bit element index)
            int j = i;
            long ko = ((long)0 + rowStart + j) * kvC;
            float acc = 0f;
            for (int d = 0; d < kvC; d++)
                acc = float.MultiplyAddEstimate(q[d], PrecisionConvert.ConvertToSingle(kc[ko + d]), acc);
            scores[j] = acc;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void SwColumnSums<T>(Index1D i, ArrayView<float> w, ArrayView1D<T, Stride1D.Dense> vc, ArrayView<float> o, int kvC, int rows, int rowStart)
            where T : unmanaged, INumber<T>
        {
            // PvImpl<T>: thread c sums column c over the rows, a strided 64-bit index (vo + j * kvC)
            int c = i;
            long vo = (long)rowStart * kvC + c;
            float acc = 0f;
            for (int j = 0; j < rows; j++)
                acc = float.MultiplyAddEstimate(w[j], PrecisionConvert.ConvertToSingle(vc[vo + (long)j * kvC]), acc);
            o[c] = acc;
        }

        // non-generic kernels (the offline kernel-dump compiles them)
        static void SwDotRowsHalfKernel(Index1D i, ArrayView<float> q, ArrayView1D<Half, Stride1D.Dense> kc, ArrayView<float> scores, int kvC, int rowStart)
            => SwDotRows(i, q, kc, scores, kvC, rowStart);
        static void SwDotRowsUShortKernel(Index1D i, ArrayView<float> q, ArrayView1D<ushort, Stride1D.Dense> kc, ArrayView<float> scores, int kvC, int rowStart)
            => SwDotRows(i, q, kc, scores, kvC, rowStart);
        static void SwDotRowsByteKernel(Index1D i, ArrayView<float> q, ArrayView1D<byte, Stride1D.Dense> kc, ArrayView<float> scores, int kvC, int rowStart)
            => SwDotRows(i, q, kc, scores, kvC, rowStart);
        static void SwColumnSumsHalfKernel(Index1D i, ArrayView<float> w, ArrayView1D<Half, Stride1D.Dense> vc, ArrayView<float> o, int kvC, int rows, int rowStart)
            => SwColumnSums(i, w, vc, o, kvC, rows, rowStart);
        static void SwColumnSumsUShortKernel(Index1D i, ArrayView<float> w, ArrayView1D<ushort, Stride1D.Dense> vc, ArrayView<float> o, int kvC, int rows, int rowStart)
            => SwColumnSums(i, w, vc, o, kvC, rows, rowStart);
        static void SwColumnSumsByteKernel(Index1D i, ArrayView<float> w, ArrayView1D<byte, Stride1D.Dense> vc, ArrayView<float> o, int kvC, int rows, int rowStart)
            => SwColumnSums(i, w, vc, o, kvC, rows, rowStart);

        static void SwKvStoreHalfKernel(Index1D i, ArrayView<float> k, ArrayView<float> v, ArrayView1D<Half, Stride1D.Dense> kc,
            ArrayView1D<Half, Stride1D.Dense> vc, ArrayView<int> posBuf, int kvC, int maxSeq) => SwKvStore(i, k, v, kc, vc, posBuf, kvC, maxSeq);
        static void SwKvStoreUShortKernel(Index1D i, ArrayView<float> k, ArrayView<float> v, ArrayView1D<ushort, Stride1D.Dense> kc,
            ArrayView1D<ushort, Stride1D.Dense> vc, ArrayView<int> posBuf, int kvC, int maxSeq) => SwKvStore(i, k, v, kc, vc, posBuf, kvC, maxSeq);
        static void SwKvStoreByteKernel(Index1D i, ArrayView<float> k, ArrayView<float> v, ArrayView1D<byte, Stride1D.Dense> kc,
            ArrayView1D<byte, Stride1D.Dense> vc, ArrayView<int> posBuf, int kvC, int maxSeq) => SwKvStore(i, k, v, kc, vc, posBuf, kvC, maxSeq);

        static void SwPairOrSingleHalfKernel(Index1D i, ArrayView<float> x, ArrayView1D<Half, Stride1D.Dense> kc,
            ArrayView1D<Half, Stride1D.Dense> vc, int pairs, int rowStart) => SwPairOrSingle(i, x, kc, vc, pairs, rowStart);
        static void SwPairOrSingleUShortKernel(Index1D i, ArrayView<float> x, ArrayView1D<ushort, Stride1D.Dense> kc,
            ArrayView1D<ushort, Stride1D.Dense> vc, int pairs, int rowStart) => SwPairOrSingle(i, x, kc, vc, pairs, rowStart);
        static void SwPairOrSingleByteKernel(Index1D i, ArrayView<float> x, ArrayView1D<byte, Stride1D.Dense> kc,
            ArrayView1D<byte, Stride1D.Dense> vc, int pairs, int rowStart) => SwPairOrSingle(i, x, kc, vc, pairs, rowStart);

        static void SwPairOrSingleBFloat16Kernel(Index1D i, ArrayView<float> x, ArrayView1D<BFloat16, Stride1D.Dense> kc,
            ArrayView1D<BFloat16, Stride1D.Dense> vc, int pairs, int rowStart) => SwPairOrSingle(i, x, kc, vc, pairs, rowStart);
        static void SwPairOrSingleFloat8E4M3Kernel(Index1D i, ArrayView<float> x, ArrayView1D<Float8E4M3, Stride1D.Dense> kc,
            ArrayView1D<Float8E4M3, Stride1D.Dense> vc, int pairs, int rowStart) => SwPairOrSingle(i, x, kc, vc, pairs, rowStart);

        static void SwPermutedHalfKernel(Index1D i, ArrayView<int> perm, ArrayView<float> x, ArrayView1D<Half, Stride1D.Dense> dst,
            ArrayView1D<Half, Stride1D.Dense> odd) => SwPermuted(i, perm, x, dst, odd);
        static void SwPermutedUShortKernel(Index1D i, ArrayView<int> perm, ArrayView<float> x, ArrayView1D<ushort, Stride1D.Dense> dst,
            ArrayView1D<ushort, Stride1D.Dense> odd) => SwPermuted(i, perm, x, dst, odd);
        static void SwPermutedByteKernel(Index1D i, ArrayView<int> perm, ArrayView<float> x, ArrayView1D<byte, Stride1D.Dense> dst,
            ArrayView1D<byte, Stride1D.Dense> odd) => SwPermuted(i, perm, x, dst, odd);

        // --- host side ---

        /// <summary>Values every sub-word type holds exactly (Half: multiples of 0.5 up to a few hundred; byte: 0..255).</summary>
        static float SwValue(int k, int salt) => ((k * 7 + salt * 13) % 100) + 2.0f;

        static T SwConv<T>(float f) where T : unmanaged, INumber<T> => PrecisionConvert.ConvertFromSingle<T>(f);
        static float SwBack<T>(T t) where T : unmanaged, INumber<T> => PrecisionConvert.ConvertToSingle(t);
        static readonly float SwSentinel = 99.0f;   // the old value of every element a launch must not touch

        static void SwCheck<T>(string what, T[] got, float[] want) where T : unmanaged, INumber<T>
        {
            for (int e = 0; e < want.Length; e++)
            {
                float expected = SwBack(SwConv<T>(want[e]));   // the value the type holds (FP8 rounds most of them)
                if (SwBack(got[e]) != expected)
                    throw new Exception($"{typeof(T).Name} {what}: element {e} = {SwBack(got[e])}, expected {expected}" +
                        (want[e] == SwSentinel ? " (an element no thread stores: it must keep its old value)" : ""));
            }
        }

        static async Task SwRunKvStore<T>(Accelerator accelerator,
            Action<Index1D, ArrayView<float>, ArrayView<float>, ArrayView1D<T, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>, ArrayView<int>, int, int> kernel)
            where T : unmanaged, INumber<T>
        {
            // kvC odd (5): a row starts in the middle of a word; 3 rows at position 3 of a 9-position cache
            const int kvC = 5, rows = 3, p = 3, maxSeq = 9;
            int n = rows * kvC, len = maxSeq * kvC;
            var kIn = new float[n]; var vIn = new float[n];
            for (int t = 0; t < n; t++) { kIn[t] = SwValue(t, 1); vIn[t] = SwValue(t, 2); }
            var init = new T[len];
            Array.Fill(init, SwConv<T>(SwSentinel));
            using var kb = accelerator.Allocate1D(kIn);
            using var vb = accelerator.Allocate1D(vIn);
            using var kc = accelerator.Allocate1D(init);
            using var vc = accelerator.Allocate1D(init);
            using var pos = accelerator.Allocate1D(new[] { p });
            var k = accelerator.LoadAutoGroupedStreamKernel(kernel);
            k(n, kb.View, vb.View, kc.View, vc.View, pos.View, kvC, maxSeq);
            await accelerator.SynchronizeAsync();
            var wantK = new float[len]; var wantV = new float[len];
            Array.Fill(wantK, SwSentinel); Array.Fill(wantV, SwSentinel);
            for (int t = 0; t < n; t++) { int at = (p + t / kvC) * kvC + t % kvC; wantK[at] = kIn[t]; wantV[at] = vIn[t]; }
            SwCheck("KV store kc", await kc.CopyToHostAsync<T>(), wantK);
            SwCheck("KV store vc", await vc.CopyToHostAsync<T>(), wantV);
        }

        static async Task SwRunPairOrSingle<T>(Accelerator accelerator,
            Action<Index1D, ArrayView<float>, ArrayView1D<T, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>, int, int> kernel)
            where T : unmanaged, INumber<T>
        {
            // 7 pair threads and 6 single threads, the rows starting at an odd element (3)
            const int pairs = 7, singles = 6, rowStart = 3, len = 24;
            int threads = pairs + singles;
            var x = new float[threads + pairs];
            for (int t = 0; t < x.Length; t++) x[t] = SwValue(t, 3);
            var init = new T[len];
            Array.Fill(init, SwConv<T>(SwSentinel));
            using var xb = accelerator.Allocate1D(x);
            using var kc = accelerator.Allocate1D(init);
            using var vc = accelerator.Allocate1D(init);
            var k = accelerator.LoadAutoGroupedStreamKernel(kernel);
            k(threads, xb.View, kc.View, vc.View, pairs, rowStart);
            await accelerator.SynchronizeAsync();
            var wantK = new float[len]; var wantV = new float[len];
            Array.Fill(wantK, SwSentinel); Array.Fill(wantV, SwSentinel);
            for (int t = 0; t < threads; t++)
            {
                if (t < pairs) { wantK[rowStart + 2 * t] = x[2 * t]; wantK[rowStart + 2 * t + 1] = x[2 * t + 1]; }
                else wantV[rowStart + (t - pairs)] = x[t + pairs];
            }
            SwCheck("pair-or-single kc", await kc.CopyToHostAsync<T>(), wantK);
            SwCheck("pair-or-single vc", await vc.CopyToHostAsync<T>(), wantV);
        }

        static async Task SwRunPermuted<T>(Accelerator accelerator,
            Action<Index1D, ArrayView<int>, ArrayView<float>, ArrayView1D<T, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>> kernel)
            where T : unmanaged, INumber<T>
        {
            const int n = 23;   // odd: the last word of dst is half used
            var perm = new int[n];
            for (int t = 0; t < n; t++) perm[t] = (t * 7 + 3) % n;   // a permutation (7 and 23 are coprime)
            var x = new float[n];
            for (int t = 0; t < n; t++) x[t] = SwValue(t, 4);
            var init = new T[2 * n + 1];
            Array.Fill(init, SwConv<T>(SwSentinel));
            using var pb = accelerator.Allocate1D(perm);
            using var xb = accelerator.Allocate1D(x);
            using var dst = accelerator.Allocate1D(init);
            using var odd = accelerator.Allocate1D(init);
            var k = accelerator.LoadAutoGroupedStreamKernel(kernel);
            k(n, pb.View, xb.View, dst.View, odd.View);
            await accelerator.SynchronizeAsync();
            var wantD = new float[2 * n + 1]; var wantO = new float[2 * n + 1];
            Array.Fill(wantD, SwSentinel); Array.Fill(wantO, SwSentinel);
            for (int t = 0; t < n; t++)
            {
                if (t % 3 != 1) wantD[perm[t]] = x[t];
                wantO[t * 2 + 1] = x[t] + 1.0f;
            }
            SwCheck("permuted dst", await dst.CopyToHostAsync<T>(), wantD);
            SwCheck("odd-elements", await odd.CopyToHostAsync<T>(), wantO);
        }

        static void SwKvStoreFloatKernel(Index1D i, ArrayView<float> k, ArrayView<float> v, ArrayView1D<float, Stride1D.Dense> kc,
            ArrayView1D<float, Stride1D.Dense> vc, ArrayView<int> posBuf, int kvC, int maxSeq) => SwKvStore(i, k, v, kc, vc, posBuf, kvC, maxSeq);
        static void SwDotRowsFloatKernel(Index1D i, ArrayView<float> q, ArrayView1D<float, Stride1D.Dense> kc, ArrayView<float> scores, int kvC, int rowStart)
            => SwDotRows(i, q, kc, scores, kvC, rowStart);
        static void SwColumnSumsFloatKernel(Index1D i, ArrayView<float> w, ArrayView1D<float, Stride1D.Dense> vc, ArrayView<float> o, int kvC, int rows, int rowStart)
            => SwColumnSums(i, w, vc, o, kvC, rows, rowStart);

        /// <summary>
        /// The decoder's order at production size: a 128 x 1024 cache (several texture rows on WebGL), and per step one kernel
        /// that only WRITES a row (the caches are its outputs) and two that READ every row so far (a dot per row, a sum per
        /// column), near the end of the cache. Values and sums are small integers, so every backend's result is exact.
        /// </summary>
        static async Task SwRunKvRoundTrip<T>(Accelerator accelerator,
            Action<Index1D, ArrayView<float>, ArrayView<float>, ArrayView1D<T, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>, ArrayView<int>, int, int> store,
            Action<Index1D, ArrayView<float>, ArrayView1D<T, Stride1D.Dense>, ArrayView<float>, int, int> dot,
            Action<Index1D, ArrayView<float>, ArrayView1D<T, Stride1D.Dense>, ArrayView<float>, int, int, int> colSum)
            where T : unmanaged, INumber<T>
        {
            const int kvC = 128, maxSeq = 1024, steps = 8;
            int rowStart = maxSeq - steps - 3;   // the last rows of the buffer
            using var kc = accelerator.Allocate1D<T>((long)kvC * maxSeq);
            using var vc = accelerator.Allocate1D<T>((long)kvC * maxSeq);
            using var kb = accelerator.Allocate1D<float>(kvC);
            using var vb = accelerator.Allocate1D<float>(kvC);
            using var pos = accelerator.Allocate1D<int>(1);
            using var q = accelerator.Allocate1D<float>(kvC);
            using var w = accelerator.Allocate1D<float>(steps);
            using var scores = accelerator.Allocate1D<float>(steps);
            using var sums = accelerator.Allocate1D<float>(kvC);
            var qv = new float[kvC];
            for (int d = 0; d < kvC; d++) qv[d] = (d % 5) - 2;
            q.CopyFromCPU(qv);
            var wv = new float[steps];
            for (int j = 0; j < steps; j++) wv[j] = (j % 3) + 1;
            w.CopyFromCPU(wv);
            var ks = new float[steps][]; var vs = new float[steps][];
            var kStore = accelerator.LoadAutoGroupedStreamKernel(store);
            var kDot = accelerator.LoadAutoGroupedStreamKernel(dot);
            var kSum = accelerator.LoadAutoGroupedStreamKernel(colSum);
            for (int s = 0; s < steps; s++)
            {
                ks[s] = new float[kvC]; vs[s] = new float[kvC];
                for (int d = 0; d < kvC; d++) { ks[s][d] = SwValue(d + 3 * s, 5); vs[s][d] = SwValue(d + 5 * s, 6); }
                kb.CopyFromCPU(ks[s]); vb.CopyFromCPU(vs[s]); pos.CopyFromCPU(new[] { rowStart + s });
                kStore(kvC, kb.View, vb.View, kc.View, vc.View, pos.View, kvC, maxSeq);
                kDot(s + 1, q.View, kc.View, scores.View, kvC, rowStart);
                kSum(kvC, w.View, vc.View, sums.View, kvC, s + 1, rowStart);
                await accelerator.SynchronizeAsync();
                var gotScores = await scores.CopyToHostAsync<float>();
                var gotSums = await sums.CopyToHostAsync<float>();
                for (int j = 0; j <= s; j++)
                {
                    float want = 0;
                    for (int d = 0; d < kvC; d++) want += qv[d] * ks[j][d];
                    if (gotScores[j] != want)
                        throw new Exception($"{typeof(T).Name} step {s}: row {rowStart + j} dot = {gotScores[j]}, expected {want} (the K row stored at step {j})");
                }
                for (int c = 0; c < kvC; c++)
                {
                    float want = 0;
                    for (int j = 0; j <= s; j++) want += wv[j] * vs[j][c];
                    if (gotSums[c] != want)
                        throw new Exception($"{typeof(T).Name} step {s}: column {c} sum = {gotSums[c]}, expected {want} (the V rows stored so far)");
                }
            }
        }

        [TestMethod]
        public async Task SubWordComputedStore_KvCacheRoundTrip_ProductionSize_Half_UShort_Byte_MatchHost() => await RunTest(async accelerator =>
        {
            await SwRunKvRoundTrip<float>(accelerator, SwKvStoreFloatKernel, SwDotRowsFloatKernel, SwColumnSumsFloatKernel);   // the control
            await SwRunKvRoundTrip<Half>(accelerator, SwKvStoreHalfKernel, SwDotRowsHalfKernel, SwColumnSumsHalfKernel);
            await SwRunKvRoundTrip<ushort>(accelerator, SwKvStoreUShortKernel, SwDotRowsUShortKernel, SwColumnSumsUShortKernel);
            await SwRunKvRoundTrip<byte>(accelerator, SwKvStoreByteKernel, SwDotRowsByteKernel, SwColumnSumsByteKernel);
        });

        [TestMethod]
        public async Task SubWordComputedStore_KvCacheShape_Half_UShort_Byte_MatchHost() => await RunTest(async accelerator =>
        {
            await SwRunKvStore<Half>(accelerator, SwKvStoreHalfKernel);
            await SwRunKvStore<ushort>(accelerator, SwKvStoreUShortKernel);
            await SwRunKvStore<byte>(accelerator, SwKvStoreByteKernel);
        });

        [TestMethod]
        public async Task SubWordComputedStore_PairOrSingleBranch_AllSubWordTypes_MatchHost() => await RunTest(async accelerator =>
        {
            await SwRunPairOrSingle<Half>(accelerator, SwPairOrSingleHalfKernel);
            // the other sub-word floats the store encodes (BFloat16, FP8): the two-site path missed all of them
            await SwRunPairOrSingle<BFloat16>(accelerator, SwPairOrSingleBFloat16Kernel);
            await SwRunPairOrSingle<Float8E4M3>(accelerator, SwPairOrSingleFloat8E4M3Kernel);
            await SwRunPairOrSingle<ushort>(accelerator, SwPairOrSingleUShortKernel);
            await SwRunPairOrSingle<byte>(accelerator, SwPairOrSingleByteKernel);
        });

        [TestMethod]
        public async Task SubWordComputedStore_PermutedAndOddElements_Half_UShort_Byte_MatchHost() => await RunTest(async accelerator =>
        {
            await SwRunPermuted<Half>(accelerator, SwPermutedHalfKernel);
            await SwRunPermuted<ushort>(accelerator, SwPermutedUShortKernel);
            await SwRunPermuted<byte>(accelerator, SwPermutedByteKernel);
        });
    }
}
