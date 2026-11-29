using SpawnDev.ILGPU.WebGPU.Backend;

namespace SpawnDev.ILGPU.WebGPU
{
    /// <summary>
    /// Asks a WebGPU device whether its shader compiler breaks the UNGUARDED Dekker / Ozaki error-free transforms
    /// (<see cref="F64ErrorTermGuard.Auto"/>). WGSL lets an implementation reassociate (spec 15.7.5); Mesa's NIR does, and
    /// turns s = a + b; s - a into b, so every error term is 0 and a double keeps only its f32 part (llvmpipe, 2026-11-27).
    /// D3D12 on an RTX 4070 keeps them. The guard that survives reassociation costs time (0.054 vs 0.085 ns per f64
    /// multiply-add there), so it goes only where it is needed.
    /// <para>
    /// The probe runs the library's own unguarded <c>f64_add</c> (TwoSum, Fast2Sum) and <c>f64_mul</c> (Veltkamp split,
    /// two-product, Fast2Sum) on f32 inputs whose exact sum and product an f32 cannot hold, and checks that the components
    /// add up to them exactly: a compiler that cancels the error terms returns the rounded f32 alone. Only those
    /// functions and their dependencies are compiled (no load / store conversion code: the first probe, built on the
    /// IEEE load and store, took ~330 ms of shader compile at every accelerator creation on an RTX 4070); the Dekker and
    /// Ozaki shaders compile concurrently, and the answer is kept per adapter for the process.
    /// </para>
    /// <para>
    /// 5.4.58: on a device with <c>shader-f16</c> the same shader also checks native f16 rounding for
    /// <see cref="NativeF16Mode.Auto"/> (<see cref="Answer.F16Unrounded"/>), so one probe answers both.
    /// </para>
    /// </summary>
    internal static class WebGPUF64ReassociationProbe
    {
        // a + b: 1 + 2^-30 (the f32 sum rounds to 1, the error term is 2^-30); c * c: (1 + 2^-12)^2 = 1 + 2^-11 + 2^-24
        // (the f32 product rounds the 2^-24 away, the two-product error term carries it)
        static readonly float[] Inputs = { 1f, MathF.ScaleB(1f, -30), 1f + MathF.ScaleB(1f, -12), 1f + MathF.ScaleB(1f, -12) };
        static readonly double ExactSum = 1.0 + Math.ScaleB(1.0, -30);
        static readonly double ExactProduct = 1.0 + Math.ScaleB(1.0, -11) + Math.ScaleB(1.0, -24);

        const string Bindings = @"
@group(0) @binding(0) var<storage, read> probe_in : array<f32>;
@group(0) @binding(1) var<storage, read_write> probe_out : array<f32>;
";

        // One small shader with the three error-free transforms everything else is built from, unguarded: TwoSum
        // (f32_two_sum), Fast2Sum (f32_quick_two_sum) and the split + two-product (f64_two_prod), the same expressions
        // Dekker's f64_add / f64_mul / load / store and Ozaki's arithmetic write inline. Every function more costs compile
        // time at accelerator creation: with Dekker's f64_add and f64_mul in it the probe added ~25 ms to a cold first
        // creation on an RTX 4070 (D3D12), with Ozaki's f64_mul ~50 ms more.
        const string Body = Bindings + @"
@compute @workgroup_size(1) fn main() {
  let t = f32_two_sum(probe_in[0], probe_in[1]);
  let q = f32_quick_two_sum(probe_in[0], probe_in[1]);
  let p = f64_two_prod(probe_in[2], probe_in[3]);
  probe_out[0] = t.x; probe_out[1] = t.y; probe_out[2] = p.x; probe_out[3] = p.y; probe_out[4] = q.x; probe_out[5] = q.y;
}
";

        // NativeF16Mode.Auto (5.4.58): on a device with shader-f16 the same shader also checks that f16 results are f16 values.
        // WGSL requires it (15.7.6: a conversion gives one of the two neighbouring f16 values), but Mesa's Vulkan drivers drop
        // the rounding of an f32 -> f16 -> f32 conversion (Intel ANV, llvmpipe), and an Intel HD 620 on Intel's Windows driver
        // (D3D12 and Vulkan) leaves f16 division unrounded too (2026-11-28; Chromium 591244206, gfx-rs/wgpu#11161). Inputs come
        // from the buffer so no compiler can fold them: 23.19112205505371 (f16: 23.1875), 1 + 2^-10 squared (exact
        // 1 + 2^-9 + 2^-20; f16: 1 + 2^-9) and 1 / 3, each through the patterns ILGPU's native Half path emits.
        static readonly float[] F16Inputs = { 23.19112205505371f, 1f + MathF.ScaleB(1f, -10), 1f, 3f };

        const string F16Body = @"
  probe_out[6] = f32(f16(probe_in[4]));
  probe_out[7] = f32(f16(probe_in[5]) * f16(probe_in[5]));
  probe_out[8] = f32(f16(probe_in[6]) / f16(probe_in[7]));
";

        /// <summary>What one probe found: whether unguarded f64 error-free transforms break, and (on a device with
        /// <c>shader-f16</c>, when asked) whether native f16 results come back unrounded.</summary>
        internal readonly record struct Answer(bool F64Breaks, bool F16Unrounded);

        static readonly Dictionary<string, Answer> Results = new(StringComparer.Ordinal);

        /// <summary>Milliseconds the last probe that ran took (compile, dispatch, readback); a cached answer costs none.</summary>
        internal static double LastProbeMilliseconds { get; private set; }

        /// <summary>Where the last probe's time went (pipeline, dispatch, readback), for the creation-cost report.</summary>
        internal static string LastProbeBreakdown { get; private set; } = "";

        /// <summary>Forgets the per-adapter answers, so the next accelerator creation probes again (the creation-cost test).</summary>
        internal static void ClearCache() { lock (Results) Results.Clear(); }

        /// <summary>
        /// True once a probe in this process found that the adapter <paramref name="adapterKey"/> returns unrounded native f16
        /// results (so its accelerators use emulated f16). False when not probed yet or when it rounds.
        /// </summary>
        internal static bool IsKnownF16Unrounded(string adapterKey)
        {
            lock (Results) return Results.TryGetValue(adapterKey + "|f16", out var a) && a.F16Unrounded;
        }

        /// <summary>
        /// Runs the probe on <paramref name="native"/> (once per adapter and process; <paramref name="adapterKey"/> identifies
        /// the adapter): whether its compiler breaks the unguarded Dekker / Ozaki transforms, and, when
        /// <paramref name="checkF16"/> (the device has <c>shader-f16</c>), whether its native f16 results are unrounded.
        /// </summary>
        public static async Task<Answer> ProbeAsync(WebGPUNativeAccelerator native, string adapterKey, bool checkF16)
        {
            string key = checkF16 ? adapterKey + "|f16" : adapterKey;
            lock (Results) if (Results.TryGetValue(key, out var known)) return known;
            Answer answer;
            var sw = System.Diagnostics.Stopwatch.StartNew();
            try
            {
                answer = await RunAsync(native, checkF16);
                LastProbeMilliseconds = sw.Elapsed.TotalMilliseconds;
            }
            catch (Exception ex)
            {
                // A probe that cannot answer is no evidence that unguarded doubles or native f16 are right: guard, and emulate
                // f16 (both correct everywhere).
                WebGPUBackend.Log($"[WebGPU] numerics probe failed ({ex.GetType().Name}: {ex.Message.Replace('\n', ' ').Replace('\r', ' ')}); guarding f64 error terms{(checkF16 ? ", emulating f16" : "")}");
                return new Answer(true, checkF16);
            }
            lock (Results) Results[key] = answer;
            if (WebGPUBackend.VerboseLogging)
                WebGPUBackend.Log($"[WebGPU] numerics probe on '{adapterKey}' ({LastProbeMilliseconds:F1} ms): " +
                    (answer.F64Breaks ? "the compiler breaks unguarded error-free transforms; guard on" : "unguarded transforms kept; guard off") +
                    (checkF16 ? (answer.F16Unrounded ? "; native f16 results are NOT rounded to f16; emulated f16" : "; native f16 rounds; native f16") : ""));
            return answer;
        }

        // true when v is not an f16 value (an unrounded f32), or is far from where it should be
        static bool NotF16(float v, double near) => (float)(System.Half)v != v || !(Math.Abs(v - near) <= Math.Abs(near) * 0.01);

        static async Task<Answer> RunAsync(WebGPUNativeAccelerator native, bool checkF16)
        {
            // the f16 statements go inside main, before its closing brace (the last one in Body)
            int close = Body.LastIndexOf('}');
            string body = checkF16 ? Body[..close] + F16Body + Body[close..] : Body;
            string wgsl = (checkF16 ? "enable f16;\n" : "") + WGSLEmulationLibrary.GetUnguardedF64ProbeLibrary(body) + body;
            var inputs = checkF16 ? Inputs.Concat(F16Inputs).ToArray() : Inputs;
            var sw = System.Diagnostics.Stopwatch.StartNew();
            // the buffers and the upload first: they do not need the pipeline, so they happen while it compiles
            using var input = new WebGPUBuffer<float>(native, inputs.Length);
            using var output = new WebGPUBuffer<float>(native, checkF16 ? 9 : 6);
            input.CopyFromHost(inputs);
            var pipeline = WebGPUComputeShader.CreateAsync(native, wgsl, "main", label: "ilgpu_f64_reassociation_probe");
            using var shader = await pipeline;
            double tPipeline = sw.Elapsed.TotalMilliseconds;
            shader.SetBuffer(0, input).SetBuffer(1, output);
            shader.Dispatch(1);
            double tDispatch = sw.Elapsed.TotalMilliseconds;
            var got = await output.CopyToHostAsync();
            LastProbeBreakdown = $"buffers + pipeline {tPipeline:F1} ms, dispatch {tDispatch - tPipeline:F1} ms, readback {sw.Elapsed.TotalMilliseconds - tDispatch:F1} ms";
            double twoSum = (double)got[0] + got[1], product = (double)got[2] + got[3], quick = (double)got[4] + got[5];
            bool breaks = twoSum != ExactSum || product != ExactProduct || quick != ExactSum;
            if (breaks && WebGPUBackend.VerboseLogging)
                WebGPUBackend.Log($"[WebGPU] f64 reassociation probe: two-sum {got[0]:R} + {got[1]:R} (exact {ExactSum:R}), two-product {got[2]:R} + {got[3]:R} (exact {ExactProduct:R}), quick two-sum {got[4]:R} + {got[5]:R}");
            bool f16Unrounded = checkF16 && (NotF16(got[6], F16Inputs[0]) || NotF16(got[7], (double)F16Inputs[1] * F16Inputs[1]) || NotF16(got[8], 1.0 / 3.0));
            if (checkF16 && (f16Unrounded || WebGPUBackend.VerboseLogging))
                WebGPUBackend.Log($"[WebGPU] f16 probe: f32(f16({F16Inputs[0]:R})) = {got[6]:R}, (1 + 2^-10)^2 in f16 = {got[7]:R}, 1/3 in f16 = {got[8]:R}" +
                    (f16Unrounded ? " -> not f16 values: this device's native f16 does not round; using emulated f16" : " (f16 values)"));
            return new Answer(breaks, f16Unrounded);
        }
    }
}
