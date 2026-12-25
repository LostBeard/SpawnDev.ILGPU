using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Algorithms.Optimization;
using ILGPU.Algorithms.Optimization.Optimizers;
using ILGPU.Algorithms.Random;
using ILGPU.Algorithms.Vectors;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;
using System.Numerics;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Part 3: vector types, vector views and the optimizer.
    public abstract partial class BackendTestBase
    {
        static TVector AlgorithmVectorOperations<TVector, TElement>(TVector a, TVector b) where TVector : unmanaged, IVectorType<TVector, TElement> where TElement : unmanaged, INumber<TElement> =>
            a * b + TVector.Max(a, b) - TVector.Clamp(a, TVector.Zero, TVector.One) + TVector.Abs(TVector.Min(a, b) - TVector.One);

        static void AlgorithmVectorKernel<TVector, TElement>(Index1D index, ArrayView<TVector> a, ArrayView<TVector> b, ArrayView<TVector> result) where TVector : unmanaged, IVectorType<TVector, TElement> where TElement : unmanaged, INumber<TElement> =>
            result[index] = AlgorithmVectorOperations<TVector, TElement>(a[index], b[index]);

        static async Task CheckVectorType<TVector, TElement>(Accelerator accelerator, System.Text.StringBuilder wrong) where TVector : unmanaged, IVectorType<TVector, TElement> where TElement : unmanaged, INumber<TElement>
        {
            const int n = 40; string name = typeof(TVector).Name;
            try
            {
                // small whole numbers: a fused multiply and add gives the same
                TVector Make(int seed) { var elements = new TElement[TVector.Length]; for (int e = 0; e < elements.Length; e++) elements[e] = TElement.CreateChecked((seed * 7 + e * 3) % 11); return System.Runtime.InteropServices.MemoryMarshal.Cast<TElement, TVector>(elements)[0]; }
                var left = Enumerable.Range(0, n).Select(i => Make(i)).ToArray(); var right = Enumerable.Range(0, n).Select(i => Make(3 * i + 1)).ToArray();
                using var a = accelerator.Allocate1D(left); using var b = accelerator.Allocate1D(right); using var result = accelerator.Allocate1D<TVector>(n);
                accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<TVector>, ArrayView<TVector>, ArrayView<TVector>>(AlgorithmVectorKernel<TVector, TElement>)(n, a.View, b.View, result.View);
                var got = await ReadAllAsync(result.View.AsContiguous());
                for (int i = 0; i < n; i++)
                {
                    var expected = AlgorithmVectorOperations<TVector, TElement>(left[i], right[i]);
                    if (!got[i].Equals(expected)) { wrong.Append($" {name}: {left[i]} and {right[i]} give {got[i]}, expected {expected};"); return; }
                }
            }
            catch (Exception e) { wrong.Append($" {name}: {e.GetType().Name} {e.Message.Split('\n')[0]};"); }
        }

        [TestMethod]
        public async Task Algorithms_VectorTypes() => await RunTest(async accelerator =>
        {
            var wrong = new System.Text.StringBuilder();
            await CheckVectorType<Float32x2, float>(accelerator, wrong); await CheckVectorType<Float32x4, float>(accelerator, wrong); await CheckVectorType<Float32x8, float>(accelerator, wrong);
            await CheckVectorType<Int32x2, int>(accelerator, wrong); await CheckVectorType<Int32x4, int>(accelerator, wrong); await CheckVectorType<UInt32x4, uint>(accelerator, wrong);
            await CheckVectorType<Int64x2, long>(accelerator, wrong); await CheckVectorType<UInt64x4, ulong>(accelerator, wrong); await CheckVectorType<Float64x2, double>(accelerator, wrong);
            await CheckVectorType<Int8x4, sbyte>(accelerator, wrong); await CheckVectorType<UInt8x8, byte>(accelerator, wrong); await CheckVectorType<Int16x4, short>(accelerator, wrong);
            if (wrong.Length > 0) throw new Exception(wrong.ToString());
        });

        // Every vector: its length, and itself in reverse order, through the views of single vectors and as Float32x2
        static void AlgorithmVectorViewKernel(Index1D index, VectorView<float> source, VectorView<float> target, ArrayView<float> sums)
        {
            var vector = source.SliceVector(index.X); var reverse = target.SliceVector(index.X);
            float sum = 0;
            for (Index1D e = 0; e < vector.Dimension; ++e) { sum += vector[e]; reverse[vector.Dimension - 1 - e] = vector[e]; }
            var firstTwo = Float32x2.FromElementView(vector, 0);
            sums[index] = sum + 1000 * firstTwo.X + 100000 * firstTwo.Y + source[index.X, 2];
        }

        [TestMethod]
        public async Task Algorithms_VectorViews() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("a WebGL thread writes one element per store in the code, not a whole vector in a loop");
            const int vectors = 23, dimension = 5;
            using var source = VectorView<float>.Allocate(accelerator, vectors, dimension); using var target = VectorView<float>.Allocate(accelerator, vectors, dimension); using var sums = accelerator.Allocate1D<float>(vectors);
            static float Value(int vector, int element) => (vector * 5 + element * 3) % 17;
            source.View.AsContiguous().CopyFromCPU(Enumerable.Range(0, vectors * dimension).Select(i => Value(i % vectors, i / vectors)).ToArray());
            accelerator.LoadAutoGroupedStreamKernel<Index1D, VectorView<float>, VectorView<float>, ArrayView<float>>(AlgorithmVectorViewKernel)(vectors, source.View, target.View, sums.View);
            SameElements("the reversed vectors", await ReadAllAsync(target.View.AsContiguous()), i => Value(i % vectors, dimension - 1 - i / vectors));
            SameElements("the sums", await ReadAllAsync(sums.View.AsContiguous()), v => Enumerable.Range(0, dimension).Sum(e => Value(v, e)) + 1000 * Value(v, 0) + 100000 * Value(v, 1) + Value(v, 2));
        });

        public readonly record struct AlgorithmDistance(float Target) : IOptimizationFunction<Float32x2, float, float>
        {
            public float Evaluate(LongIndex1D index, Index1D dimension, SingleVectorView<Float32x2> position)
            {
                float result = 0;
                for (Index1D i = 0; i < dimension; ++i) { var distance = position[i] - Float32x2.FromScalar(Target); result += distance.X * distance.X + distance.Y * distance.Y; }
                return result / dimension;
            }

            public bool CurrentIsBetter(float current, float proposed) => current <= proposed;
        }

        [TestMethod]
        public async Task Algorithms_Optimizer() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no communication between threads");
            if (accelerator.AcceleratorType == AcceleratorType.OpenCL) throw new UnsupportedTestException("a reduction with an operation of its own needs its OpenCL name");
            const int particles = 200, dimensions = 6, iterations = 60; const float target = 1.3f;
            using var swarm = new PSO<Float32x2, float, float, XorShift64Star>(accelerator, particles, dimensions);
            using var stream = accelerator.CreateStream();
            swarm.LoadBounds(stream, Enumerable.Repeat(-4f, dimensions).ToArray(), Enumerable.Repeat(5f, dimensions).ToArray());
            swarm.LoadParameters(stream, new[] { PSO.Omega, PSO.PhiG, PSO.PhiP });
            using var optimizer = swarm.CreateOptimizer(stream, new System.Random(24404699), new AlgorithmDistance(target));
            var start = new float[dimensions];
            float before = float.MaxValue;
            // more steps from the same start are never worse, and many find the minimum
            foreach (int steps in new[] { 1, 10, iterations })
            {
                var found = await optimizer.OptimizeToCPUAsync(stream, start, float.MaxValue, steps);
                if (found.ResultVector.Length != dimensions) throw new Exception($"{found.ResultVector.Length} coordinates instead of {dimensions}");
                float value = 2 * found.ResultVector.Sum(x => (x - target) * (x - target)) / dimensions;
                if (!(Math.Abs(value - found.Result) <= 1e-3f * Math.Max(1f, value))) throw new Exception($"after {steps} steps the result is {found.Result}, but its position gives {value}");
                if (found.ResultVector.Any(x => x < -4f || x > 5f)) throw new Exception($"after {steps} steps a coordinate is out of bounds: {string.Join(", ", found.ResultVector)}");
                before = found.Result;
            }
            if (!(before < 0.05f)) throw new Exception($"after {iterations} steps the distance is still {before}");
        });
    }
}
