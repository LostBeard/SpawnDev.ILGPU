using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Algorithms.RadixSortOperations;
using ILGPU.Algorithms.ScanReduceOperations;
using ILGPU.Runtime;
using SpawnDev.ILGPU.WebGPU.Backend;
using SpawnDev.UnitTesting;
using System.Runtime.CompilerServices;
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
        static readonly Regex StSubgroup = new(@"\bsubgroup(?:_size|_invocation_id|_id|[A-Z]\w*\()");
        static readonly Regex StFlag = new(@"\b_uf_if_[0-9]+\b");
        static readonly Regex StBroadcast = new(@"\b_broadcast_temp_\w+");
        static readonly Regex StDeclaration = new(@"\blet\s+v_12\s*(?::[^=;]+)?=\s*([^;]+);", RegexOptions.RightToLeft);
        static readonly Regex StSlot = new(@"\b_scalar_params\[([0-9]+)\]");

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
            Same("subgroups", ShaderText.UsesSubgroups(text).ToString(), StSubgroup.IsMatch(text).ToString());
            string Names(Regex of) => string.Join(' ', of.Matches(text).Select(m => m.Value).Distinct().OrderBy(n => n, StringComparer.Ordinal));
            Same("flags", string.Join(' ', ShaderText.NamesWith(text, "_uf_if_", digitsOnly: true)), Names(StFlag));
            Same("broadcasts", string.Join(' ', ShaderText.NamesWith(text, "_broadcast_temp_")), Names(StBroadcast));
            Same("declaration", ShaderText.FindLet(text, "v_12", out int place, out int length) ? $"{place} {length}" : "none",
                StDeclaration.Match(text) is { Success: true } let ? $"{let.Groups[1].Index} {let.Groups[1].Length}" : "none");
            string slots = text, lets = WGSLKernelFunctionGenerator.HoistScalarParamLoads(ref slots);
            Same("reads of scalars", slots, StSlot.Replace(text, "_sp_$1"));
            Same("loads of scalars", lets, string.Concat(StSlot.Matches(text).Select(m => int.Parse(m.Groups[1].Value)).Distinct().Order().Select(s => $"    let _sp_{s} : u32 = _scalar_params[{s}];\n")));
        }

        static void StLine(StringBuilder to, PooledText text, [InterpolatedStringHandlerArgument(nameof(text))] LineText line) => line.AppendTo(to);

        /// <summary>
        /// A line given as an interpolated string has the text the string would have, a line written by one of its parts stands before it,
        /// and a line that was never finished leaves nothing behind.
        /// </summary>
        [TestMethod]
        public async Task ShaderText_LinesFromTheirParts() => await RunTest(async accelerator => { await Task.CompletedTask; LinesFromTheirParts(); });

        static void LinesFromTheirParts()
        {
            var written = new StringBuilder();
            var expected = new StringBuilder();
            using var text = new PooledText(1);
            object? nothing = null;
            var name = new WGSLCodeGenerator.Variable("v_12", "vec2<u32>");
            for (int i = -3; i < 1200; i += 401)
            {
                StLine(written, text, $"{name} = {name.Type}({i}u, {i + 0.5f}{nothing}{(string?)null}, {i:X4}, {'c'}{i > 0});{new string('x', i + 3)}");
                expected.AppendLine($"{name} = {name.Type}({i}u, {i + 0.5f}{nothing}{(string?)null}, {i:X4}, {'c'}{i > 0});{new string('x', i + 3)}");
            }
            string Inner(int depth)
            {
                StLine(written, text, $"let i_{depth} = {(depth == 0 ? "0" : Inner(depth - 1))};");
                return $"i_{depth}";
            }
            StLine(written, text, $"outer = {Inner(2)} + {Inner(0)};");
            foreach (var line in new[] { "let i_0 = 0;", "let i_1 = i_0;", "let i_2 = i_1;", "let i_0 = 0;", "outer = i_2 + i_0;" }) expected.AppendLine(line);
            static string Fail() => throw new NotSupportedException("no such part");
            try { StLine(written, text, $"half a line {Fail()}"); throw new Exception("the part did not throw"); }
            catch (NotSupportedException) { }
            StLine(written, text, $"after {1}");
            expected.AppendLine("after 1");
            if (written.ToString() != expected.ToString()) throw new Exception($"written:\n{written}\nexpected:\n{expected}");
        }

        [TestMethod]
        public async Task WgslModule_FillsInThePlaces() => await RunTest(async accelerator =>
        {
            await Task.CompletedTask;
            string Finish(string text, int zeroSlot = -1, bool guard = false) => WgslModule.Finish(text, "// Kernel: Test_7\n", zeroSlot, guard, out _);
            void Check(string what, string got, string want)
            {
                want = "// Kernel: Test_7\n" + want;
                if (got != want) throw new Exception($"{what}:\n{got}\nexpected:\n{want}");
            }
            const string Head = "/*__WGSL_ENABLE_SUBGROUPS_PLACEHOLDER__*/\r\n/*__WGSL_ENABLE_F16_PLACEHOLDER__*/\r\n\r\n/*__WGSL_F32_CORRECTLY_ROUNDED_PLACEHOLDER__*/\r\n" +
                "/*__WGSL_CONST_WORKGROUP_SIZE_PLACEHOLDER__*/\r\n/*__WGSL_UNIFORM_BREAK_FLAG_PLACEHOLDER__*/\r\n";
            const string Main = "fn main() {\n    /*__ILGPU_OPAQUE_ZERO_INIT__*/\n    /*__ILGPU_LOOP_ZERO_INIT__*/\n";

            Check("nothing is used", Finish(Head + "@compute @workgroup_size(8, 4)\r\n" + Main + "    x_31 = 1; /* a comment */ /*__ another */\r\n    return;\r\n}\r\n"),
                "\n\nconst workgroup_size : vec3<u32> = vec3<u32>(8u, 4u, 1u);\n\n@compute @workgroup_size(8, 4)\nfn main() {\n    \n    \n    x_0 = 1; /* a comment */ /*__ another */\n}\n");
            Check("everything is used", Finish(Head + "fn a_5() {\n    if (_ilgpu_lz == 0u) { return; }\n    return;\n}\nfn b_9() {\n    return;\n}\n@compute @workgroup_size(64)\n" + Main +
                "    var x : f16 = 1.5h; subgroupAdd(x); _uf_break_flag = 1u; _uf_if_10 = 1u; _uf_if_9 = 1u; _uf_if_10 = 2u;\n    _exchange2[0] = 1u; _broadcast_temp_u32 = 1u; _exchange4[1] = 2u; a_5(); b_9();\n    return;\n}", zeroSlot: 3),
                "enable subgroups;\ndiagnostic(off, subgroup_uniformity);\nenable f16;\n\n\nconst workgroup_size : vec3<u32> = vec3<u32>(64u, 1u, 1u);\n" +
                "var<workgroup> _uf_break_flag : u32;\nvar<workgroup> _uf_if_0 : u32;\nvar<workgroup> _uf_if_1 : u32;\nvar<workgroup> _broadcast_temp_u32 : u32;\n" +
                $"var<workgroup> _exchange2 : array<u32, {WGSLCodeGenerator.GroupThreads} * 2u>;\nvar<workgroup> _exchange4 : array<u32, {WGSLCodeGenerator.GroupThreads} * 4u>;\n" +
                "fn a_0() {\n    if (_ilgpu_lz == 0u) { return; }\n}\nfn b_0() {\n}\n@compute @workgroup_size(64)\nfn main() {\n    _ilgpu_oz = i32(_scalar_params[3]);\n    _ilgpu_lz = u32(i32(num_workgroups.x) >> 31u);\n" +
                "    var x : f16 = 1.5h; subgroupAdd(x); _uf_break_flag = 1u; _uf_if_0 = 1u; _uf_if_1 = 1u; _uf_if_0 = 2u;\n    _exchange2[0] = 1u; _broadcast_temp_u32 = 1u; _exchange4[1] = 2u; a_0(); b_0();\n}\nvar<private> _ilgpu_lz : u32;\n");

            Check("no line break at the end", Finish("fn main() {\n    x = 1;\n    return;\n}"), "fn main() {\n    x = 1;\n}");

            // the functions that are filled in have a place themselves
            string trig = Finish("/*__WGSL_F32_CORRECTLY_ROUNDED_PLACEHOLDER__*/\nf(_f32_sin(x), _f32_div_rn(x, y));\n", zeroSlot: 5, guard: true);
            if (!trig.Contains("_scalar_params[5u]") || trig.Contains("/*__") || !trig.Contains("fn _f32_sin(") || !trig.Contains("fn _f32_div_rn(") || trig.Contains("fn _f32_log(")) throw new Exception($"the functions: {trig}");
            void Throws(string what, string text, string with)
            {
                try { Finish(text); }
                catch (InvalidOperationException ex) when (ex.Message.Contains(with)) { return; }
                throw new Exception($"{what}: nothing was thrown");
            }
            Throws("a place that is left over", "if (/*__UFIF3__*/) {\n}\n", "/*__UFIF3__*/");
            Throws("no slot for the zero", "x[/*__ILGPU_OZ_SLOT__*/]", "no _scalar_params slot");
        });

        /// <summary>
        /// On Apple's graphics the texts are searched without vectors, because the WebAssembly compiler of Safari 26 can break those
        /// (<see cref="ShaderText.PlainSearch"/>). Both searches find the same, and the tests of this file pass with either.
        /// </summary>
        [TestMethod]
        public async Task ShaderText_PlainSearch_FindsTheSame()
        {
            bool was = ShaderText.PlainSearch;
            try
            {
                var random = new Random(11);
                for (int round = 0; round < 20000; round++)
                {
                    var text = new string(Enumerable.Range(0, random.Next(0, 70)).Select(_ => "ab_;"[random.Next(4)]).ToArray());
                    var what = new string(Enumerable.Range(0, random.Next(1, 5)).Select(_ => "ab_;"[random.Next(4)]).ToArray());
                    int from = random.Next(text.Length + 1), count = random.Next(text.Length - from + 1);
                    int[] want = [text.IndexOf('_', from), text.IndexOf('_', from, count), text.IndexOf(what, from, StringComparison.Ordinal), text.IndexOf(what, from, count, StringComparison.Ordinal),
                        text.AsSpan().IndexOfAny('_', ';'), text.LastIndexOf('_'), count == 0 ? -1 : text.LastIndexOf('_', from + count - 1, count), text.Contains(what) ? 1 : 0];
                    foreach (bool plain in new[] { false, true })
                    {
                        ShaderText.PlainSearch = plain;
                        int[] got = [ShaderText.IndexOf(text, '_', from), ShaderText.IndexOf(text, '_', from, count), ShaderText.IndexOf(text, what, from), ShaderText.IndexOf(text, what, from, count),
                            ShaderText.IndexOfAny(text, '_', ';'), ShaderText.LastIndexOf(text, '_'), count == 0 ? -1 : ShaderText.LastIndexOf(text, '_', from + count - 1, count), ShaderText.Contains(text, what) ? 1 : 0];
                        if (!got.AsSpan().SequenceEqual(want))
                            throw new Exception($"plain {plain}, \"{what}\" in \"{text}\" from {from}, {count} characters: {string.Join(' ', got)}, expected {string.Join(' ', want)}");
                    }
                }
                ShaderText.PlainSearch = true;
                await ShaderText_LinesFromTheirParts();
                await WgslModule_FillsInThePlaces();
                StCompareRandomStatements();
                await WgslFunctionBody_UnusedVariablesLetsAndConstants();
                StCompareRandomTexts();
            }
            finally { ShaderText.PlainSearch = was; }
        }

        static void StBothSearches(Action check)
        {
            bool was = ShaderText.PlainSearch;
            try { foreach (bool plain in new[] { false, true }) { ShaderText.PlainSearch = plain; check(); } }
            finally { ShaderText.PlainSearch = was; }
        }

        static readonly Regex StLet = new(@"^(\s*)let\s+(v_[0-9]+(?:_\w+)?)\s*=\s*(.+);", RegexOptions.Multiline);
        static readonly Regex StVar = new(@"^(\s*)var\s+(v_[0-9]+\w*)\s*:\s*([^;=]+?)\s*(?:=\s*(.+?))?\s*;\s*$", RegexOptions.Multiline);
        static readonly Regex StAssignment = new(@"^\s*(v_\w+)\s*=\s*([^;]+);", RegexOptions.Multiline);
        static readonly Regex StVariable = new(@"\bvar\s+(v_\w+)\s*:\s*(array<)?");
        static readonly Regex StVariableType = new(@"\bvar\s+(v_\w+)\s*:\s*([\w<>]+)\s*;");
        static readonly Regex StAddress = new(@"^\s*let\s+(v_\w+)\s*=\s*(&[^;]+);", RegexOptions.Multiline);

        // The scanner of the passes behind the code generation against the expressions they used until 5.4.100
        static void StCompareStatements(string what, string text)
        {
            void Same(string pass, IEnumerable<string> got, IEnumerable<string> want)
            {
                string[] g = got.ToArray(), w = want.ToArray();
                for (int i = 0; i < Math.Max(g.Length, w.Length); i++)
                    if (i >= g.Length || i >= w.Length || g[i] != w[i])
                        throw new Exception($"{what}, {pass} {i}: {(i < g.Length ? g[i] : "nothing")}, expected {(i < w.Length ? w[i] : "nothing")}\n{(text.Length < 2000 ? text : "")}");
            }
            IEnumerable<WgslStatements.Statement> All(WgslStatements.Finder next)
            {
                for (int from = 0; next(text, from, out var s); from = s.End) yield return s;
            }
            string Told(int start, int end, params string[] parts) => $"{start}..{end} [{string.Join("] [", parts)}]";
            Same("let", All(WgslStatements.NextLet).Select(s => Told(s.Start, s.End, text[s.Start..s.Keyword], text[s.Name..s.NameEnd], text[s.Value..s.ValueEnd])),
                StLet.Matches(text).Select(m => Told(m.Index, m.Index + m.Length, m.Groups[1].Value, m.Groups[2].Value, m.Groups[3].Value)));
            Same("var", All(WgslStatements.NextVar).Select(s => Told(s.Start, s.End, text[s.Start..s.Keyword], text[s.Name..s.NameEnd], text[s.Type..s.TypeEnd], s.Value < 0 ? "" : text[s.Value..s.ValueEnd])),
                StVar.Matches(text).Select(m => Told(m.Index, m.Index + m.Length, m.Groups[1].Value, m.Groups[2].Value, m.Groups[3].Value, m.Groups[4].Value)));
            Same("assignment", All(WgslStatements.NextAssignment).Select(s => Told(s.Start, s.End, text[s.Name..s.NameEnd], text[s.Value..s.ValueEnd])),
                StAssignment.Matches(text).Select(m => Told(m.Index, m.Index + m.Length, m.Groups[1].Value, m.Groups[2].Value)));

            int typesFrom = text.IndexOf('\n', text.Length / 3) + 1;
            HashSet<string> names = new(), arrays = new(), whole = new(), partial = new();
            Dictionary<string, string> types = new(), wantTypes = new();
            WgslStatements.Variables(text, typesFrom, names, arrays, types);
            foreach (Match m in StVariableType.Matches(text[typesFrom..])) wantTypes[m.Groups[1].Value] = m.Groups[2].Value;
            var variables = StVariable.Matches(text);
            Same("variables", names, variables.Select(m => m.Groups[1].Value).Distinct());
            Same("arrays", arrays, variables.Where(m => m.Groups[2].Success).Select(m => m.Groups[1].Value).Distinct());
            Same("types", types.Select(t => $"{t.Key} {t.Value}"), wantTypes.Select(t => $"{t.Key} {t.Value}"));
            WgslStatements.Addresses(text, whole, partial);
            var addresses = StAddress.Matches(text).Select(m => (Name: m.Groups[1].Value, Whole: Regex.IsMatch(m.Groups[2].Value.Trim(), @"^&\w+$"))).ToArray();
            Same("addresses", whole, addresses.Where(a => a.Whole).Select(a => a.Name).Distinct());
            Same("addresses of parts", partial, addresses.Where(a => !a.Whole).Select(a => a.Name).Distinct());

            Same("replaced let", new[] { WgslStatements.Replace(text, WgslStatements.NextLet, s => text[s.Name] == 'v' && text[s.NameEnd - 1] == '5' ? null : $"<{text[s.Name..s.NameEnd]}>") },
                new[] { StLet.Replace(text, m => m.Groups[2].Value.EndsWith('5') ? m.Value : $"<{m.Groups[2].Value}>") });
            Same("dereference", new[] { WgslStatements.ReplaceDereferences(text, "v_1", "(x)") }, new[] { Regex.Replace(text, @"\*v_1(?![A-Za-z0-9_])", "(x)") });
        }

        [TestMethod]
        public async Task WgslStatements_MatchTheRegularExpressions() => await RunTest(async accelerator =>
        {
            await Task.CompletedTask;
            StCompareRandomStatements();

            // and what real kernels look like
            if (accelerator.AcceleratorType != AcceleratorType.WebGPU) return;
            var texts = new List<string>();
            Action<string, string, WGSLEntry> handler = (_, wgsl, _) => texts.Add(wgsl);
            WebGPUBackend.OnShaderCompiled += handler;
            try
            {
                accelerator.CreateRadixSort<double, Stride1D.Dense, DescendingDouble>();
                accelerator.CreateScan<int, Stride1D.Dense, Stride1D.Dense, MaxInt32>(ScanKind.Exclusive);
            }
            finally { WebGPUBackend.OnShaderCompiled -= handler; }
            if (texts.Count == 0) throw new Exception("no shader was compiled");
            foreach (var text in texts) StBothSearches(() => StCompareStatements("a shader", text));
        });

        static void StCompareRandomStatements()
        {
            var random = new Random(7);
            string One(params string[] of) => of[random.Next(of.Length)];
            string Name() => One("v_1", "v_1", "v_12", "v_5", "v_305", "v_12_f0", "v_3_", "v_7abc", "v_", "v_x1", "xv_1", "param1", "_k_0");
            string Type() => One("i32", "i32", "f32", "vec2<f32>", "array<f32, 4>", "array<array<i32, 2>, 4>", "ptr<function, i32>", "atomic<u32>");
            string Value() => One("&v_5", "&v_5[v_12]", "&param1", "&param1 ", "v_1", "v_12 + v_3", "*v_1 * *v_12", "(*v_1)[3]", "select(1, 0, v_1 == v_12)", "a; b", "i32(1)", "0.0", "vec2<f32>(0.0, v_1)", "x = 3", "*v_1");
            string Line() => One("", "    ", "        ", "\t", " ") + random.Next(12) switch
            {
                0 or 1 or 2 => $"let {Name()} = {Value()};",
                3 => $"let {Name()} : {Type()} = {Value()};",
                4 => $"var {Name()} : {Type()};",
                5 => $"var {Name()} : {Type()} = {Value()};",
                6 or 7 => $"{Name()} = {Value()};",
                8 => One("if (v_1 == v_5) {", "}", "} else {", "loop {", "for (var i = 0; i < 4; i = i + 1) {"),
                9 => One("// v_1 = v_5; let v_1 = 3;", "// var v_1 : i32;", "return;", $"{Name()}[3] = {Value()};", $"{Name()} += {Value()};", "f(v_1);"),
                _ => "",
            } + One("", "", "", "", " // note; more", " // note", $" {Name()} = 2;", "  ") + One("\n", "\n", "\n", "\r\n");
            for (int round = 0; round < 3000; round++)
            {
                var text = string.Concat(Enumerable.Range(0, random.Next(1, 12)).Select(_ => Line()));
                StCompareStatements($"text {round}", random.Next(4) == 0 ? text.TrimEnd() : text);
            }
        }

        [TestMethod]
        public async Task WgslFunctionBody_UnusedVariablesLetsAndConstants() => await RunTest(async accelerator =>
        {
            await Task.CompletedTask;
            void Check(string what, string body, string wantConstants, string want)
            {
                body = body.Replace("\r", ""); want = want.Replace("\r", "");
                var got = WgslFunctionBody.Finish(body, out var constants);
                if (got != want || constants != wantConstants) throw new Exception($"{what}:\n{constants}{got}\nexpected:\n{wantConstants}{want}");
            }
            // v_4 is not used; it read v_2, whose line was looked at before: v_2 stays. v_3 is read behind the place where two assignments meet.
            Check("the three passes", """
                    var v_1 : i32;
                    var v_2 : i32;
                    var v_3 : i32;
                    var v_4 : i32 = v_2;
                    let v_5 : i32 = i32(1);
                    let v_6 : i32 = i32(1);
                    v_1 = v_5 + v_6;
                    if (v_1 > v_5) {
                        v_3 = v_6;
                    } else {
                        v_3 = 4;
                    }
                    f(v_3);

                """, "    let _k_0 : i32 = i32(1);\n", """
                    var v_2 : i32;
                    var v_3 : i32;
                    let v_1 : i32 = _k_0 + _k_0;
                    if (v_1 > _k_0) {
                        v_3 = _k_0;
                    } else {
                        v_3 = 4;
                    }
                    f(v_3);

                """);
            // A let for each of two scopes; constants that become lets first; what keeps a variable: an address, an element, +=, a read in another scope, a value that is assigned twice
            Check("scopes", """
                    var v_1 : i32;
                    var v_10 : u32;
                    var v_11 : u32;
                    var v_12_f0 : f32;
                    var v_13 : array<i32, 4>;
                    var v_14 : i32;
                    var v_15 : i32;
                    {
                        v_1 = 5;
                        g(v_1);
                    }
                    {
                        v_1 = 6; // } v_14
                        v_15 = v_1;
                    }
                    v_10 = u32(7);
                    v_11 = u32(7);
                    v_12_f0 = 0.5;
                    v_13[v_10] = 2;
                    v_14 = 1;
                    v_14 += 1;
                    h(&v_12_f0, v_11, v_15);
                """, "    let _k_0 : u32 = u32(7);\n", """
                    var v_12_f0 : f32;
                    var v_13 : array<i32, 4>;
                    var v_14 : i32;
                    var v_15 : i32;
                    {
                        let v_1 : i32 = 5;
                        g(v_1);
                    }
                    {
                        let v_1 : i32 = 6; // } v_14
                        v_15 = v_1;
                    }
                    v_12_f0 = 0.5;
                    v_13[_k_0] = 2;
                    v_14 = 1;
                    v_14 += 1;
                    h(&v_12_f0, _k_0, v_15);
                """);
            Check("nothing to do", "    x = 1;\n    return;\n", "", "    x = 1;\n    return;\n");
            Check("the last line goes", "    x = 1;\n    var v_7 : i32;", "", "    x = 1;");
        });

        [TestMethod]
        public async Task ShaderText_SearchesMatchTheRegularExpressions() => await RunTest(async accelerator =>
        {
            await Task.CompletedTask;
            StCompareRandomTexts();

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
                StBothSearches(() => StCompare("a shader", text));
                StCompare("a shader with other numbers", Regex.Replace(text, @"_(\d+)(?=_|\b)", m => "_" + (int.Parse(m.Groups[1].Value) * 7919L % 100003)));
            }
        });

        static void StCompareRandomTexts()
        {
            var parts = new[] { "v_", "v_12", "_", "_", "12", "7", "a", "B124", "AB7", "ABC8", "A", "L_5_3", "field_3", "struct_7", "struct_8_m0", "fn_Add_41", "1_2", "x1_2", "x_1a_2", "__3", "gr\u00F6\u00DFe_4", "\u00E4", "\u0663",
                "shared_4", "shared_", "[", "]", "fn", "fn ", "(", ")", ":", " ", " ", " ", "\n", "\n", "//", "/*", "*/", "/", "*", "var<workgroup>", "var<workgroup> ", "1.5h", "0x1p3h", "0x1fh", "0x1p-3h", "switch", "each", "h", "f16", "vec2<f16>",
                "subgroup", "subgroup", "subgroup_size", "subgroup_i", "subgroupAdd", "subgroupAdd(", "Shuffle", "_id", "_uf_if_", "_uf_if_12", "_uf_if_3", "_broadcast_temp_", "_broadcast_temp_i32",
                "_scalar_params[", "_scalar_params[12]", "_scalar_params[3]", "_scalar_params[_ilgpu_oz]",
                "let", "let ", "let v_12", "let v_12 = ", "let v_12 : f32 = ", "let v_12:", "v_12 =", ";", "; ", ";\n", " = ",
                "_f16_to_f32", "e", "-3h", "2e-3h", "2e+", ".5h", "1h2", ".", "-", "+", ";", ",", "=", "0x", "p", "9" };
            var random = new Random(5);
            for (int round = 0; round < 3000; round++)
            {
                var sb = new StringBuilder();
                for (int n = random.Next(1, 40); n > 0; n--) sb.Append(parts[random.Next(parts.Length)]);
                StCompare($"text {round}", sb.ToString());
            }
        }
    }
}
