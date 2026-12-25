using System;
using System.Linq;
using System.Text.RegularExpressions;

namespace SpawnDev.ILGPU.WebGPU.Backend
{
    /// <summary>
    /// Makes room for the uniform-control-flow flags of a kernel that uses all of the workgroup storage itself.
    /// </summary>
    /// <remarks>
    /// A branch or loop exit that WGSL calls non-uniform takes its decision through a <c>var&lt;workgroup&gt;</c> flag when a barrier
    /// depends on it (<see cref="WGSLKernelFunctionGenerator"/>, BeginUniformIf / BeginNonUniformBreak). WebGPU counts 16 bytes for each.
    /// A kernel with 32 KB of shared memory, a natural size for two tiles, then needs 32,784 of 32,768 bytes and does not compile, while it
    /// runs on every other backend (SpawnDev.ILGPU.ML's FastGemmQ4_KImpl). Such a kernel's flags live in the first element of one of its own
    /// shared arrays instead: invocation 0 keeps the element, writes the flag, and puts the element back once every invocation has read it.
    /// The barriers around it order this with the kernel's own accesses; every invocation gets there, as the flag exists for a barrier.
    /// </remarks>
    internal static class WgslBorrowedFlags
    {
        // The limits devices have are multiples of this (16,384 is WebGPU's default; most have 32,768)
        private const long LimitStep = 16384;

        private static readonly Regex s_variable = new(@"^var<workgroup>\s+(\w+)\s*:\s*(?:array<(\w+(?:<\w+>)?),\s*([^;>]+)>|(\w+(?:<\w+>)?))\s*;", RegexOptions.Compiled | RegexOptions.Multiline);
        private static readonly Regex s_flag = new(@"^_uf_(?:if_\d+|break_flag)$", RegexOptions.Compiled);
        private static readonly Regex s_lane = new(@"^(?:vec4<)?(u32|i32|f32)>?$", RegexOptions.Compiled);
        private static readonly Regex s_use = new(
            @"^([ \t]*)if \(local_index == 0u\) \{ (_uf_\w+) = (select\(0u, 1u, .*\)); \}(\r?\n)(.*?)workgroupUniformLoad\(&\2\) != 0u",
            RegexOptions.Compiled | RegexOptions.Multiline);

        /// <summary>Returns the module with its flags moved into a shared array, or unchanged if it has room for them (or no array that fits).</summary>
        /// <param name="wgsl">The module, with all its workgroup variables declared.</param>
        /// <param name="groupThreads">The threads of a group.</param>
        public static string Apply(string wgsl, long groupThreads)
        {
            if (!wgsl.Contains("var<workgroup> _uf_", StringComparison.Ordinal)) return wgsl;
            long own = 0, flags = 0;
            (string Name, string Type, string Lane)? host = null;
            foreach (Match variable in s_variable.Matches(wgsl))
            {
                string name = variable.Groups[1].Value, type = variable.Groups[2].Success ? variable.Groups[2].Value : variable.Groups[4].Value;
                if (s_flag.IsMatch(name)) { flags += 16; continue; }
                long count = variable.Groups[2].Success ? Length(variable.Groups[3].Value, groupThreads) : 1;
                int size = SizeOf(type);
                if (count < 0 || size < 0) return wgsl;   // a length known only to the pipeline, or a structure
                own += (count * size + 15) / 16 * 16;
                var lane = s_lane.Match(type);
                // An array of integers first: its elements are kept bit by bit on every driver
                if (variable.Groups[2].Success && lane.Success && (host == null || host.Value.Lane == "f32" && lane.Groups[1].Value != "f32"))
                    host = (name, type, lane.Groups[1].Value);
            }
            if (host == null || (own + LimitStep - 1) / LimitStep == (own + flags + LimitStep - 1) / LimitStep) return wgsl;

            var (array, element, number) = host.Value;
            bool vector = element != number;
            string moved = s_use.Replace(wgsl, use =>
            {
                string indent = use.Groups[1].Value, flag = use.Groups[2].Value, line = use.Groups[4].Value;
                string value = $"{number}({use.Groups[3].Value})";
                return $"{indent}workgroupBarrier();{line}" +
                    $"{indent}var {flag}_kept : {element};{line}" +
                    $"{indent}if (local_index == 0u) {{ {flag}_kept = {array}[0]; {array}[0] = {(vector ? $"{element}({value})" : value)}; }}{line}" +
                    $"{indent}let {flag}_taken = workgroupUniformLoad(&{array}[0]){(vector ? ".x" : "")} != {number}(0);{line}" +
                    $"{indent}if (local_index == 0u) {{ {array}[0] = {flag}_kept; }}{line}" +
                    $"{indent}workgroupBarrier();{line}" +
                    $"{use.Groups[5].Value}{flag}_taken";
            });
            // The declarations of the flags that are gone
            foreach (string name in s_variable.Matches(moved).Select(m => m.Groups[1].Value).Where(n => s_flag.IsMatch(n)).ToArray())
                if (!moved.Contains($"&{name})", StringComparison.Ordinal))
                    moved = Regex.Replace(moved, $@"^var<workgroup> {name} : u32;(\r?\n)?", "", RegexOptions.Multiline);
            return moved;
        }

        private static int SizeOf(string type) => type switch
        {
            "f16" => 2,
            "u32" or "i32" or "f32" or "bool" or "atomic<u32>" or "atomic<i32>" => 4,
            "emu_i64" or "emu_u64" or "vec2<u32>" or "vec2<i32>" or "vec2<f32>" => 8,
            "vec4<u32>" or "vec4<i32>" or "vec4<f32>" => 16,
            _ => -1,
        };

        private static long Length(string text, long groupThreads)
        {
            if (long.TryParse(text.Trim().TrimEnd('u'), out long number)) return number;
            string rest = text.Replace(WGSLCodeGenerator.GroupThreads, "").Trim();
            if (rest.Length == 0) return groupThreads;
            // the exchange arrays: threads * words
            return rest.StartsWith("* ", StringComparison.Ordinal) && long.TryParse(rest[2..].Trim().TrimEnd('u'), out long words) ? groupThreads * words : -1;
        }
    }
}
