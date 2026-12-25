using System;
using System.Collections.Generic;
using System.Text;

namespace SpawnDev.ILGPU.WebGPU.Backend
{
    /// <summary>
    /// Writes each constant of a WGSL function once. The generator writes <c>let v_41 : i32 = i32(1);</c> for every constant of the IR, and unrolled and inlined code has
    /// thousands of them: a fifth of the text of SpawnDev.Codecs' kernels, and with it an eighth to a sixth of the time a browser needs to build their pipelines.
    /// </summary>
    internal static class WgslLiterals
    {
        /// <summary>
        /// Merges the constants that <paramref name="lines"/>, the lines of one function, declare more than once. Their declarations become null, and what read them reads
        /// the declaration this method returns, which belongs at the start of the function. "" if there is nothing to merge.
        /// </summary>
        public static string Merge(string?[] lines)
        {
            // name -> its constant as "type = value", null for a name that is declared in another way, too
            var constantOf = new Dictionary<string, string?>(StringComparer.Ordinal);
            var count = new Dictionary<string, int>(StringComparer.Ordinal);
            foreach (var line in lines)
            {
                if (line == null || !TryDeclaration(line, out var name, out var constant)) continue;
                if (constantOf.TryGetValue(name, out var before) && before != constant) constantOf[name] = null;
                else constantOf[name] = constant;
                if (constant != null) count[constant] = count.GetValueOrDefault(constant) + 1;
            }

            var newName = new Dictionary<string, string>(StringComparer.Ordinal);
            var renamed = new Dictionary<string, string>(StringComparer.Ordinal);
            var declarations = new StringBuilder();
            foreach (var (name, constant) in constantOf)
            {
                if (constant == null || count[constant] < 2) continue;
                if (!newName.TryGetValue(constant, out var shared))
                {
                    newName[constant] = shared = $"_k_{newName.Count}";
                    declarations.Append("    let ").Append(shared).Append(" : ").Append(constant).Append(";\n");
                }
                renamed[name] = shared;
            }
            if (renamed.Count == 0) return "";

            var lookup = renamed.GetAlternateLookup<ReadOnlySpan<char>>();
            var text = new StringBuilder();
            for (int l = 0; l < lines.Length; l++)
            {
                var line = lines[l];
                if (line == null) continue;
                if (TryDeclaration(line, out var declared, out var constant) && constant != null && renamed.ContainsKey(declared)) { lines[l] = null; continue; }
                int copied = 0;
                for (int i = line.IndexOf("v_", StringComparison.Ordinal); i >= 0;)
                {
                    int end = i + 2;
                    while (end < line.Length && IsWord(line[end])) end++;
                    if ((i == 0 || !IsWord(line[i - 1])) && lookup.TryGetValue(line.AsSpan(i, end - i), out var shared))
                    {
                        text.Append(line, copied, i - copied).Append(shared);
                        copied = end;
                    }
                    i = end < line.Length ? line.IndexOf("v_", end, StringComparison.Ordinal) : -1;
                }
                if (copied == 0) continue;
                lines[l] = text.Append(line, copied, line.Length - copied).ToString();
                text.Clear();
            }
            return declarations.ToString();
        }

        private static bool IsWord(char c) => char.IsAsciiLetterOrDigit(c) || c == '_';

        /// <summary>
        /// The name that a line "let v_N : type = value;" or "var v_N ..." declares. <paramref name="constant"/> is "type = value" if the value is made of literals only.
        /// </summary>
        private static bool TryDeclaration(string line, out string name, out string? constant)
        {
            name = ""; constant = null;
            var s = line.AsSpan().TrimStart();
            if (!s.StartsWith("let v_", StringComparison.Ordinal) && !s.StartsWith("var v_", StringComparison.Ordinal)) return false;
            bool isLet = s[0] == 'l';
            s = s[4..];
            int end = 2;
            while (end < s.Length && IsWord(s[end])) end++;
            name = s[..end].ToString();
            s = s[end..].TrimEnd();
            // " : type = value;"
            if (!isLet || !s.StartsWith(" : ", StringComparison.Ordinal) || s[^1] != ';' || s.Length > 160) return true;
            s = s[3..^1];
            int equals = s.IndexOf(" = ", StringComparison.Ordinal);
            if (equals > 0 && IsLiteral(s[(equals + 3)..])) constant = s.ToString();
            return true;
        }

        /// <summary>Whether an expression has no names but those of types: "i32(-1)", "true", "bitcast&lt;f32&gt;(0x7F7FFFFFu)", "emu_f64(0.5, 0.0)", or is a constant of the module.</summary>
        private static bool IsLiteral(ReadOnlySpan<char> s)
        {
            for (int i = 0; i < s.Length;)
            {
                char c = s[i];
                if (!IsWord(c))
                {
                    if (c is not ('(' or ')' or ',' or ' ' or '-' or '+' or '.' or '<' or '>')) return false;
                    i++;
                    continue;
                }
                int start = i;
                while (i < s.Length && IsWord(s[i])) i++;
                var word = s[start..i];
                if (!char.IsAsciiDigit(c) && word is not ("i32" or "u32" or "f32" or "f16" or "true" or "false" or "bitcast" or "emu_f64")
                    && !word.StartsWith("_c_i64_", StringComparison.Ordinal)) return false;
            }
            return true;
        }
    }
}
