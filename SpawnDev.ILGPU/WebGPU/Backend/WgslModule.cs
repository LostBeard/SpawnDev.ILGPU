using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;

namespace SpawnDev.ILGPU.WebGPU.Backend
{
    /// <summary>
    /// The last step of a module's text (5.4.101): fills in what the code generation could only keep a place for, because it depends on
    /// the whole module, and gives the names their final numbers (<see cref="ShaderCanonicalNames"/>).
    /// </summary>
    /// <remarks>
    /// The places are comments, <c>/*__NAME__*/</c>. The text is written once, from one place to the next. What a place gets is decided by
    /// the text before any of them is filled in, so nothing that is filled in may be what another place looks for. (It may have a place itself.)
    /// Until 5.4.100 each place was a replacement in the whole text, with a copy of it.
    /// </remarks>
    internal sealed class WgslModule : IDisposable
    {
        const string Begin = "/*__", End = "__*/", LoopZero = "_ilgpu_lz";

        // @workgroup_size(x[,y[,z]])
        static readonly Regex s_workgroupSize = new(@"@workgroup_size\((\d+)(?:\s*,\s*(\d+))?(?:\s*,\s*(\d+))?\)", RegexOptions.CultureInvariant);

        readonly string _text;
        readonly bool _guardReassociation;
        readonly int _opaqueZeroSlot;
        readonly PooledText _module;
        Match? _size;
        bool _usesLoopZero, _hasFlags;

        WgslModule(string text, int opaqueZeroSlot, bool guardReassociation)
        {
            _text = text;
            _opaqueZeroSlot = opaqueZeroSlot;
            _guardReassociation = guardReassociation;
            _module = new(text.Length + 4096);
        }

        /// <summary>The finished text.</summary>
        /// <param name="text">What the code generators have written.</param>
        /// <param name="title">Stands in front of the text, and its names stay as they are.</param>
        /// <param name="opaqueZeroSlot">The slot of _scalar_params that is always zero, or -1 (WGSLCodeGenerator.GeneratorArgs.OpaqueZero).</param>
        /// <param name="guardReassociation">See <see cref="WGSLEmulationLibrary.F32CorrectlyRoundedText"/>.</param>
        /// <param name="names">The names that were changed.</param>
        internal static string Finish(string text, string title, int opaqueZeroSlot, bool guardReassociation, out ShaderCanonicalNames names)
        {
            using var module = new WgslModule(text, opaqueZeroSlot, guardReassociation);
            return module.Finish(title, out names);
        }

        public void Dispose() => _module.Dispose();

        string Finish(string title, out ShaderCanonicalNames names)
        {
            Fill(_text);
            if (_hasFlags && Size.Success)
            {
                // a kernel that fills the workgroup storage by itself lends the flags one of its elements
                long Threads(int part) => Size.Groups[part].Success ? long.Parse(Size.Groups[part].ValueSpan, CultureInfo.InvariantCulture) : 1;
                string before = _module.ToString(), moved = WgslBorrowedFlags.Apply(before, Threads(1) * Threads(2) * Threads(3));
                if (!ReferenceEquals(moved, before))
                {
                    _module.Truncate(0);
                    _module.Append(moved);
                }
            }
            if (_usesLoopZero) _module.Append("\nvar<private> " + LoopZero + " : u32;\n");

            // One line ending (5.4.47): AppendLine writes Environment.NewLine (CRLF on Windows, LF in the browser), and the
            // emulation library's function texts are C# literals that carry the source file's CRLF; trimming only '\n' off
            // them left a lone '\r' before the next line ("}\r\r\n", 46 of them in one TRELLIS kernel). Tint counts a lone CR
            // as a line break, so its warning/error line numbers pointed past the end of the text, and the same kernel gave
            // different text on Windows and in the browser.
            _module.Shorten("\r", "");

            // No trailing `return;` (5.4.47): a void function's body that ends in `return;` right before its closing brace
            // returns there anyway, and after a `loop` that only exits through `return` (a C# `while (true)` with returns
            // inside) Tint warns "code is unreachable" for it - one console line per shader module in every app (TRELLIS.2's
            // DeviceRemesher.Link / UnionImpl, Lore's RX 590, 2026-11-24). Only a void function has a bare `return;`.
            _module.Shorten("\n    return;\n}\n", "\n}\n");
            const string Last = "    return;\n}";
            if (_module.Span.EndsWith("\n" + Last))
            {
                _module.Truncate(_module.Span.Length - Last.Length);
                _module.Append('}');
            }
            return ShaderCanonicalNames.Canonicalize(_module.Span, out names, title: title);
        }

        /// <summary>Writes a text with its places filled in.</summary>
        void Fill(ReadOnlySpan<char> text)
        {
            for (int at; (at = text.IndexOf(Begin)) >= 0;)
            {
                _module.Append(text[..at]);
                text = text[at..];
                int length = text[Begin.Length..].IndexOf(End);
                var name = length < 0 ? default : text.Slice(Begin.Length, length);
                if (!TryGetContent(name, out var content))
                {
                    // Every place of the uniform-if / uniform-break scheme is resolved before; one left over is a generator bug
                    // and invalid WGSL (5.4.47 shipped one, found as a Tint error in a page). Fail here, with its name.
                    if (text[Begin.Length..].StartsWith("UF"))
                        throw new InvalidOperationException(
                            $"WGSL generation left the placeholder {text[..(length < 0 ? Math.Min(40, text.Length) : Begin.Length + length + End.Length)]} unresolved");
                    _module.Append(Begin);
                    text = text[Begin.Length..];
                    continue;
                }
                text = text[(Begin.Length + length + End.Length)..];
                if (content != null) Fill(content);
                else if (text.StartsWith("\r\n")) text = text[2..];
                else if (text.StartsWith("\n")) text = text[1..];
            }
            _module.Append(text);
        }

        /// <summary>What belongs in a place. Null leaves out its line.</summary>
        /// <returns>False if it is no place.</returns>
        bool TryGetContent(ReadOnlySpan<char> name, out string? content)
        {
            switch (name)
            {
                // Correctly rounded f32 division / sqrt: only into modules that call them (WGSLEmulationLibrary)
                case "WGSL_F32_CORRECTLY_ROUNDED_PLACEHOLDER":
                    content = WGSLEmulationLibrary.F32CorrectlyRoundedText(_text, _guardReassociation);
                    return true;

                // "enable f16;" only for a module that uses an f16 type or literal (WGSLKernelFunctionGenerator.GenerateHeader).
                case "WGSL_ENABLE_F16_PLACEHOLDER":
                    content = ShaderText.UsesF16(_text) ? "enable f16;" : null;
                    return true;

                // GenerateHeader() writes the place because the IR pre-scan may flag subgroup usage for nodes that are later handled
                // via shared-memory emulation (e.g., 64-bit reductions). Now the text says if there are actual subgroup builtins.
                //
                // Assert subgroup uniformity with it. WGSL's uniformity analysis is SYNTACTIC and conservatively flags subgroup ops
                // (e.g. subgroupShuffleXor in a butterfly reduce) inside loops whose bound came from a storage buffer (e.g. an
                // attention seqKV / nLanes), even though that bound is identical for every invocation in the subgroup -> the control
                // flow IS uniform at runtime. The module-level diagnostic downgrades the "must only be called from uniform control
                // flow" error, matching CUDA __shfl semantics (the kernel author is responsible for uniform usage). Without it the
                // register per-query attention kernel produced an invalid ComputePipeline on Dawn.
                case "WGSL_ENABLE_SUBGROUPS_PLACEHOLDER":
                    content = ShaderText.UsesSubgroups(_text) ? "enable subgroups;\ndiagnostic(off, subgroup_uniformity);" : null;
                    return true;

                // GenerateModuleHeader() writes the place before the shared memory allocations are known. Now the size stands in the
                // @compute @workgroup_size(...) annotation.
                case "WGSL_CONST_WORKGROUP_SIZE_PLACEHOLDER":
                    string Part(int part) => Size.Groups[part].Success ? Size.Groups[part].Value : "1";
                    content = Size.Success
                        ? $"const workgroup_size : vec3<u32> = vec3<u32>({Part(1)}u, {Part(2)}u, {Part(3)}u);"
                        : "const workgroup_size : vec3<u32> = vec3<u32>(64u, 1u, 1u);";
                    return true;

                case "WGSL_UNIFORM_BREAK_FLAG_PLACEHOLDER":
                    content = WorkgroupVariables();
                    return true;

                // The helpers' loop guard (GuardAppleCompiler, WGSLCodeGenerator.LoopEntryZero): declared and set when one uses it.
                case "ILGPU_LOOP_ZERO_INIT":
                    _usesLoopZero = _text.Contains(LoopZero, StringComparison.Ordinal);
                    content = _usesLoopZero ? LoopZero + " = u32(i32(num_workgroups.x) >> 31u);" : "";
                    return true;

                // The opaque zero (WGSLCodeGenerator.FunctionArrayIndex): read the zero slot that the kernel's GenerateHeader
                // reserved, or nothing when no body indexes a function-scope array dynamically.
                case "ILGPU_OPAQUE_ZERO_INIT":
                    content = _opaqueZeroSlot >= 0 ? string.Create(CultureInfo.InvariantCulture, $"_ilgpu_oz = i32(_scalar_params[{_opaqueZeroSlot}]);") : "";
                    return true;

                // The f64 library's _f32_opq reads the same zero slot directly (not through _ilgpu_oz: a var<private> is
                // possibly non-uniform to WGSL's uniformity analysis, so a barrier under a branch on an emulated double
                // would stop compiling). SetEmulationFlags requests the slot whenever that library is in the kernel.
                case "ILGPU_OZ_SLOT":
                    if (_opaqueZeroSlot < 0)
                        throw new InvalidOperationException(
                            "WGSL generation: the f64 emulation library reads the opaque zero, but no _scalar_params slot was reserved for it");
                    content = string.Create(CultureInfo.InvariantCulture, $"{_opaqueZeroSlot}u");
                    return true;
            }
            content = null;
            return false;
        }

        Match Size => _size ??= s_workgroupSize.Match(_text);

        /// <summary>The workgroup variables whose need is known only once the bodies are written.</summary>
        string WorkgroupVariables()
        {
            var text = new StringBuilder();
            void Add(string name, string type) => text.Append(text.Length > 0 ? "\n" : "").Append("var<workgroup> ").Append(name).Append(" : ").Append(type).Append(';');

            // a loop break that is broadcast (WGSLKernelFunctionGenerator.BeginNonUniformBreak)
            if (_text.Contains("_uf_break_flag", StringComparison.Ordinal)) Add("_uf_break_flag", "u32");
            // the per-`if` flags of WGSLKernelFunctionGenerator.BeginUniformIf (5.4.47), one per site
            foreach (var name in ShaderText.NamesWith(_text, "_uf_if_", digitsOnly: true)) Add(name, "u32");
            _hasFlags = text.Length > 0;
            // Group.Broadcast's variable per type (WGSLCodeGenerator.GenerateCode(Broadcast)), and the exchange arrays of the emulated warp
            // operations and the reductions: one value of 1, 2 or 4 words for every thread of the group (WGSLCodeGenerator.EmitExchange)
            const string Broadcast = "_broadcast_temp_";
            foreach (var name in ShaderText.NamesWith(_text, Broadcast)) Add(name, name[Broadcast.Length..]);
            if (_text.Contains("_exchange", StringComparison.Ordinal))
                foreach (var words in new[] { "1", "2", "4" })
                    if (_text.Contains($"_exchange{words}[", StringComparison.Ordinal))
                        Add("_exchange" + words, $"array<u32, {WGSLCodeGenerator.GroupThreads} * {words}u>");
            return text.ToString();
        }
    }
}
