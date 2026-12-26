using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Algorithms.RadixSortOperations;
using ILGPU.Algorithms.ScanReduceOperations;
using ILGPU.Runtime;
using SpawnDev.ILGPU.WebGPU.Backend;
using SpawnDev.UnitTesting;
using System.Text;
using System.Text.RegularExpressions;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // The passes over a finished shader text search by hand since 5.4.101 (ShaderText, ShaderCanonicalNames): the regular expressions
    // they replaced are the reference here (with ASCII digits: \d also took those of other scripts, which are no numbers in WGSL). A name that comes out different would be another shader text for the caches, or a broken shader.
    public abstract partial class BackendTestBase
    {
        static readonly Regex StIdentifier = new(@"\b[A-Za-z_][A-Za-z0-9_]*\b", RegexOptions.CultureInvariant);
        static readonly Regex StNumber = new(@"_\d+(?=_|$)", RegexOptions.CultureInvariant);
        static readonly Regex StBlock = new(@"\b([A-Z]{1,2})(\d+)\b", RegexOptions.CultureInvariant);
        static readonly Regex StF16 = new(@"\bf16\b|(?<![\w.])(?:0[xX][0-9a-fA-F.]+(?:[pP][+-]?[0-9]+)?|[0-9][0-9.]*(?:[eE][+-]?[0-9]+)?|\.[0-9]+(?:[eE][+-]?[0-9]+)?)h\b", RegexOptions.CultureInvariant);
        static readonly Regex StFunction = new(@"fn\s+(\w+)\s*\(");
        static readonly Regex StWorkgroup = new(@"var<workgroup>\s+(\w+)\s*:");
        static readonly Regex StShared = new(@"(shared_[0-9]+)\s*\[");

        static string StNames(string source, Func<string, bool>? filter)
        {
            var renames = new Dictionary<string, string>();
            var next = new Dictionary<string, int>();
            string Map(Match m)
            {
                var original = m.Value;
                if (renames.TryGetValue(original, out var renamed)) return renamed;
                if (!StNumber.IsMatch(original)) return original;
                var shape = StNumber.Replace(original, "_#");
                if (filter != null && !filter(shape)) return renames[original] = original;
                next.TryGetValue(shape, out int k);
                next[shape] = k + 1;
                int first = shape.IndexOf('#');
                return renames[original] = shape[..first] + k + shape[(first + 1)..].Replace("#", "0");
            }
            var sb = new StringBuilder();
            for (int i = 0; i < source.Length;)
            {
                int line = source.IndexOf("//", i, StringComparison.Ordinal), block = source.IndexOf("/*", i, StringComparison.Ordinal);
                int start = line < 0 ? block : block < 0 ? line : Math.Min(line, block);
                if (start < 0) { sb.Append(StIdentifier.Replace(source[i..], Map)); break; }
                sb.Append(StIdentifier.Replace(source[i..start], Map));
                int end = start == line ? source.IndexOf('\n', start) : source.IndexOf("*/", start + 2, StringComparison.Ordinal);
                end = end < 0 ? source.Length : start == line ? end : end + 2;
                sb.Append(StBlock.Replace(StIdentifier.Replace(source[start..end], Map), m => m.Groups[1].Value + "#"));
                i = end;
            }
            return sb.ToString();
        }

        static void StCompare(string what, string text)
        {
            void Same(string pass, string got, string want)
            {
                if (got == want) return;
                int at = 0;
                while (at < got.Length && at < want.Length && got[at] == want[at]) at++;
                string Part(string s) => s.Substring(Math.Max(0, at - 30), Math.Min(s.Length, at + 40) - Math.Max(0, at - 30));
                throw new Exception($"{what}, {pass}: \"{Part(got)}\", expected \"{Part(want)}\"");
            }
            Same("names of WGSL", ShaderCanonicalNames.Canonicalize(text, out _), StNames(text, null));
            Func<string, bool> glsl = shape => shape.StartsWith("struct_") || shape.StartsWith("fn_");
            Same("names of GLSL", ShaderCanonicalNames.Canonicalize(text, out _, glsl), StNames(text, glsl));
            Same("f16", ShaderText.UsesF16(text).ToString(), StF16.IsMatch(text).ToString());
            Same("functions", string.Join(' ', ShaderText.FunctionNames(text)), string.Join(' ', StFunction.Matches(text).Select(m => m.Groups[1].Value)));
            Same("workgroup variables", string.Join(' ', ShaderText.WorkgroupVariables(text)), string.Join(' ', StWorkgroup.Matches(text).Select(m => m.Groups[1].Value)));
            Same("shared memory", string.Join(' ', ShaderText.SharedMemoryUses(text)), string.Join(' ', StShared.Matches(text).Select(m => m.Groups[1].Value)));
        }

        [TestMethod]
        public async Task ShaderText_SearchesMatchTheRegularExpressions() => await RunTest(async accelerator =>
        {
            await Task.CompletedTask;
            var parts = new[] { "v_", "v_12", "_", "_", "12", "7", "a", "B124", "AB7", "ABC8", "A", "L_5_3", "field_3", "struct_7", "struct_8_m0", "fn_Add_41", "1_2", "x1_2", "x_1a_2", "__3", "gr\u00F6\u00DFe_4", "\u00E4", "\u0663",
                "shared_4", "shared_", "[", "]", "fn", "fn ", "(", ")", ":", " ", " ", " ", "\n", "\n", "//", "/*", "*/", "/", "*", "var<workgroup>", "var<workgroup> ", "1.5h", "0x1p3h", "0x1fh", "0x1p-3h", "switch", "each", "h", "f16", "vec2<f16>",
                "_f16_to_f32", "e", "-3h", "2e-3h", "2e+", ".5h", "1h2", ".", "-", "+", ";", ",", "=", "0x", "p", "9" };
            var random = new Random(5);
            for (int round = 0; round < 3000; round++)
            {
                var sb = new StringBuilder();
                for (int n = random.Next(1, 40); n > 0; n--) sb.Append(parts[random.Next(parts.Length)]);
                StCompare($"text {round}", sb.ToString());
            }

            // and real shaders, with other numbers in their names
            var texts = new List<string>();
            Action<string, string, WGSLEntry> handler = (_, wgsl, _) => texts.Add(wgsl);
            if (accelerator.AcceleratorType == AcceleratorType.WebGPU)
            {
                WebGPUBackend.OnShaderCompiled += handler;
                try
                {
                    accelerator.CreateRadixSort<double, Stride1D.Dense, AscendingDouble>();
                    accelerator.CreateScan<long, Stride1D.Dense, Stride1D.Dense, AddInt64>(ScanKind.Exclusive);
                }
                finally { WebGPUBackend.OnShaderCompiled -= handler; }
                if (texts.Count == 0) throw new Exception("no shader was compiled");
            }
            else if (accelerator.AcceleratorType == AcceleratorType.WebGL)
            {
                accelerator.CreateReduction<double, Stride1D.Dense, AddDouble>();
                texts.Add(SpawnDev.ILGPU.WebGL.WebGLAccelerator.LastGeneratedGLSL ?? throw new Exception("no shader was compiled"));
            }
            foreach (var text in texts)
            {
                StCompare("a shader", text);
                StCompare("a shader with other numbers", Regex.Replace(text, @"_(\d+)(?=_|\b)", m => "_" + (int.Parse(m.Groups[1].Value) * 7919L % 100003)));
            }
        });
    }
}
