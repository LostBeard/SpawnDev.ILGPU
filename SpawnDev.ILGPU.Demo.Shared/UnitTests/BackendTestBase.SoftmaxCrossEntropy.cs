using System;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // The softmax cross-entropy forward of SpawnDev.ILGPU.ML's training kernels (TrainingKernels.SoftmaxCrossEntropyForward):
    // per row a max loop, a loop summing exp(logit - max), then -log(exp(logit_target - max) / sum + 1e-10). On WebGL
    // (ANGLE Direct3D 11, NVIDIA) 5.4.75-local.2 gave a NaN loss here (Tuvok, ML run 122/123, 2026-12-14) while exp and log
    // of every special value were right in small kernels: the shape of the NVIDIA D3D11 miscompile next to a log
    // (https://github.com/LostBeard/webgl-d3d11-tf-miscompile). With the C# accurate exp in the shader the log returned NaN
    // (also with the input clamped, also with the multiply guard off; GLSL's exp next to it was right), so WebGL keeps
    // GLSL's exp (WebGLBackend). Compared with the host within 1e-5 relative.
    public abstract partial class BackendTestBase
    {
        public static void SoftmaxCrossEntropyRowKernel(Index1D batch, ArrayView<float> logits, ArrayView<int> targets,
            ArrayView<float> loss, ArrayView<float> maxOut, ArrayView<float> invSumOut, int c)
        {
            int offset = batch * c;
            float maxVal = logits[offset];
            for (int k = 1; k < c; k++)
            {
                float v = logits[offset + k];
                if (v > maxVal) maxVal = v;
            }
            float sumExp = 0f;
            for (int k = 0; k < c; k++)
                sumExp += MathF.Exp(logits[offset + k] - maxVal);
            float invSum = 1f / sumExp;
            maxOut[batch] = maxVal;
            invSumOut[batch] = invSum;
            int target = targets[batch];
            float prob = MathF.Exp(logits[offset + target] - maxVal) * invSum;
            loss[batch] = -MathF.Log(prob + 1e-10f);
        }

        [TestMethod]
        public async Task SoftmaxCrossEntropy_LoopExpThenLog_MatchesHost() => await RunTest(async accelerator =>
        {
            var rnd = new Random(20261214);
            foreach (int c in new[] { 4, 10, 37, 1000 })
            {
                const int rows = 64;
                var logits = new float[rows * c];
                for (int i = 0; i < logits.Length; i++) logits[i] = (float)(rnd.NextDouble() * 8 - 4);
                logits[5 * c + 1] = -1e30f;                      // a masked entry
                var targets = new int[rows];
                for (int r = 0; r < rows; r++) targets[r] = rnd.Next(c);
                using var dL = accelerator.Allocate1D(logits);
                using var dT = accelerator.Allocate1D(targets);
                using var dLoss = accelerator.Allocate1D<float>(rows);
                using var dMax = accelerator.Allocate1D<float>(rows);
                using var dInv = accelerator.Allocate1D<float>(rows);
                accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<int>, ArrayView<float>, ArrayView<float>, ArrayView<float>, int>(
                    SoftmaxCrossEntropyRowKernel)(rows, dL.View, dT.View, dLoss.View, dMax.View, dInv.View, c);
                var loss = await dLoss.CopyToHostAsync<float>();
                var inv = await dInv.CopyToHostAsync<float>();
                for (int r = 0; r < rows; r++)
                {
                    double max = double.NegativeInfinity;
                    for (int k = 0; k < c; k++) max = Math.Max(max, logits[r * c + k]);
                    double sum = 0;
                    for (int k = 0; k < c; k++) sum += Math.Exp(logits[r * c + k] - max);
                    double eInv = 1 / sum;
                    double eLoss = -Math.Log(Math.Exp(logits[r * c + targets[r]] - max) * eInv + 1e-10);
                    if (!(Math.Abs(loss[r] - eLoss) <= 1e-5 * Math.Max(1, Math.Abs(eLoss))) || !(Math.Abs(inv[r] - eInv) <= 1e-5 * eInv))
                    {
throw new Exception($"{accelerator.AcceleratorType} C={c} row {r}: loss {loss[r]:R} (expected {eLoss:R}), 1/sum {inv[r]:R} (expected {eInv:R})");
                    }
                }
            }
        });
    }
}
