using SpawnDev.ILGPU.WebGPU.Backend;
using SpawnDev.SpawnJS.JSObjects;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.RegularExpressions;

namespace SpawnDev.ILGPU.WebGPU
{
    /// <summary>
    /// Launches with one buffer behind several parameters: <c>square(n, target, source, source)</c>, or a kernel that works in place, <c>scale(n, data, data)</c>.
    /// </summary>
    /// <remarks>
    /// WebGPU allows a buffer behind two bindings of a launch only when both are declared <c>read</c>, or when the parts do not overlap; the shader declares
    /// all views <c>read_write</c>. Such a launch gets a variant of the shader: views of the same part with the same type become one binding (one variable, so
    /// what a thread writes through one it reads through the other, as everywhere else), and parts that overlap in another way are declared <c>read</c> when the
    /// kernel writes to none of them (<c>difference(n, target, source.SubView(0, n), source.SubView(1, n))</c>). What is left, a write to one of two different
    /// parts that overlap, is refused.
    /// </remarks>
    internal static class WebGPUBindingAliases
    {
        /// <summary>Behind the declaration of a view that the kernel provably only reads.</summary>
        internal const string OnlyReadMark = " // only read";

        /// <param name="Name">The variable.</param>
        /// <param name="Type">Its type.</param>
        /// <param name="IsRead">Declared <c>read</c>.</param>
        /// <param name="OnlyRead">The kernel only reads it, and it is not atomic (an atomic variable cannot be declared <c>read</c>).</param>
        /// <param name="JoinsAtomic">Read only by <c>name[index]</c>, so it can become a part of an atomic variable: a 16-bit float view is plain when it is only read, atomic when it is written.</param>
        private sealed record Declaration(string Name, string Type, bool IsRead, bool OnlyRead, bool JoinsAtomic);

        private sealed class Declarations
        {
            public Dictionary<uint, Declaration> Of { get; } = new();
            /// <summary>
            /// A function of the shader takes a pointer to a view: its type names <c>read_write</c>, and two of its arguments must not point to one variable.
            /// </summary>
            public bool FunctionsTakeViews { get; init; }
            public bool MayMerge { get; init; }
        }

        private static readonly ConditionalWeakTable<WebGPUCompiledKernel, Declarations> _declarations = new();

        private static readonly Regex _declaration = new(
            @"^[ \t]*@group\(0\) @binding\((\d+)\) var<storage, (read|read_write)> (\w+) : ([^;\r\n]*);([^\r\n]*)", RegexOptions.Multiline | RegexOptions.CultureInvariant);

        private static Declarations Read(WebGPUCompiledKernel kernel)
        {
            string source = kernel.WGSLSource;
            bool functionsTakeViews = source.Contains("ptr<storage", StringComparison.Ordinal);
            var result = new Declarations { FunctionsTakeViews = functionsTakeViews, MayMerge = !functionsTakeViews && !kernel.HasI64Spinlocks };
            foreach (Match match in _declaration.Matches(source))
            {
                string name = match.Groups[3].Value, type = match.Groups[4].Value;
                bool onlyRead = match.Groups[5].Value.StartsWith(OnlyReadMark, StringComparison.Ordinal) && !IsAtomic(type);
                result.Of[uint.Parse(match.Groups[1].Value)] = new Declaration(name, type, match.Groups[2].Value == "read", onlyRead,
                    onlyRead && !Regex.IsMatch(source, $@"&\s*\(?\s*{name}\s*\["));
            }
            return result;
        }

        private static bool IsAtomic(string type) => type.Contains("atomic<", StringComparison.Ordinal);

        /// <summary>True when <paramref name="part"/> can become a part of the variable <paramref name="whole"/>.</summary>
        private static bool Joins(Declaration part, Declaration whole) => !part.IsRead && !whole.IsRead
            && (part.Type == whole.Type || part.JoinsAtomic && whole.Type == part.Type.Replace("array<", "array<atomic<", StringComparison.Ordinal) + ">");

        private static (ulong Start, ulong End) PartOf(GPUBindGroupEntry entry)
        {
            var binding = (GPUBufferBinding)entry.Resource!.Value!;
            ulong start = binding.Offset ?? 0;
            return (start, start + (binding.Size ?? 0));
        }

        /// <summary>
        /// Finds the variant for a launch and removes the bindings from <paramref name="entries"/> that become part of another. Null when there is none; then nothing is changed.
        /// </summary>
        /// <param name="kernel">The kernel.</param>
        /// <param name="entries">The bindings of the launch.</param>
        /// <param name="buffers">The buffer of each binding, or null.</param>
        /// <returns>What <see cref="Rewrite"/> has to do, which also names the variant: "3&gt;1" makes binding 3 a part of binding 1, "4r" declares binding 4 <c>read</c>.</returns>
        public static string? Resolve(WebGPUCompiledKernel kernel, List<GPUBindGroupEntry> entries, ReadOnlySpan<GPUBuffer?> buffers)
        {
            var declarations = _declarations.GetValue(kernel, static k => Read(k));
            int count = entries.Count;
            var merged = new bool[count];
            var onlyRead = new bool[count];
            for (int i = 0; i < count; i++) onlyRead[i] = declarations.Of.TryGetValue(entries[i].Binding, out var own) && (own.IsRead || own.OnlyRead && !declarations.FunctionsTakeViews);
            var variant = new StringBuilder();
            for (int i = 0; declarations.MayMerge && i < count; i++)
            {
                if (buffers[i] is not { } buffer || merged[i] || !declarations.Of.TryGetValue(entries[i].Binding, out var whole)) continue;
                for (int j = 0; j < count; j++)
                    if (j != i && !merged[j] && ReferenceEquals(buffers[j], buffer) && PartOf(entries[i]) == PartOf(entries[j])
                        && declarations.Of.TryGetValue(entries[j].Binding, out var part) && Joins(part, whole))
                    {
                        merged[j] = true;
                        onlyRead[i] &= onlyRead[j];
                        variant.Append(entries[j].Binding).Append('>').Append(entries[i].Binding).Append(' ');
                    }
            }
            for (int i = 0; i < count; i++)
            {
                if (buffers[i] is not { } buffer || merged[i]) continue;
                bool overlaps = false, allRead = true;
                for (int j = 0; j < count; j++)
                {
                    if (merged[j] || !ReferenceEquals(buffers[j], buffer)) continue;
                    allRead &= onlyRead[j];   // within a launch a buffer is read by all its bindings, or written by all
                    if (j == i) continue;
                    var (start, end) = PartOf(entries[i]); var (otherStart, otherEnd) = PartOf(entries[j]);
                    overlaps |= start < otherEnd && otherStart < end;
                }
                if (!overlaps && !AnyPairOverlaps(entries, buffers, merged, buffer)) continue;
                if (!allRead) return null;
                if (!declarations.Of[entries[i].Binding].IsRead) variant.Append(entries[i].Binding).Append("r ");
            }
            for (int i = count - 1; i >= 0; i--)
                if (merged[i]) entries.RemoveAt(i);
            return variant.ToString();
        }

        private static bool AnyPairOverlaps(List<GPUBindGroupEntry> entries, ReadOnlySpan<GPUBuffer?> buffers, bool[] merged, GPUBuffer buffer)
        {
            for (int i = 0; i < buffers.Length; i++)
                for (int j = i + 1; j < buffers.Length; j++)
                    if (!merged[i] && !merged[j] && ReferenceEquals(buffers[i], buffer) && ReferenceEquals(buffers[j], buffer))
                    {
                        var (start, end) = PartOf(entries[i]); var (otherStart, otherEnd) = PartOf(entries[j]);
                        if (start < otherEnd && otherStart < end) return true;
                    }
            return false;
        }

        /// <summary>The shader of a variant.</summary>
        /// <param name="source">The kernel's shader.</param>
        /// <param name="variant">The result of <see cref="Resolve"/>.</param>
        /// <returns>The changed shader.</returns>
        public static string Rewrite(string source, string variant)
        {
            var names = new Dictionary<string, string>();
            var types = new Dictionary<string, string>();
            foreach (Match match in _declaration.Matches(source))
            {
                names[match.Groups[1].Value] = match.Groups[3].Value;
                types[match.Groups[1].Value] = match.Groups[4].Value;
            }
            foreach (var step in variant.Split(' ', StringSplitOptions.RemoveEmptyEntries))
            {
                int into = step.IndexOf('>');
                string binding = into < 0 ? step[..^1] : step[..into];
                if (into >= 0 && IsAtomic(types[step[(into + 1)..]]) && !IsAtomic(types[binding])) source = LoadAtomically(source, names[binding]);
                source = _declaration.Replace(source, match => match.Groups[1].Value != binding ? match.Value
                    : into < 0 ? match.Value.Replace("var<storage, read_write>", "var<storage, read>")
                    : $"// {match.Groups[3].Value} is {names[step[(into + 1)..]]} in this launch");
                if (into >= 0) source = Regex.Replace(source, $@"(?<!// )\b{names[binding]}\b", names[step[(into + 1)..]]);
            }
            return source;
        }

        /// <summary>Makes <c>atomicLoad(&amp;name[index])</c> of every <c>name[index]</c>.</summary>
        private static string LoadAtomically(string source, string name)
        {
            var result = new StringBuilder(source.Length + 256);
            var open = new Stack<bool>();   // for every open '[': does it belong to a load?
            for (int i = 0; i < source.Length; i++)
            {
                char at = source[i];
                if (at == name[0] && (i == 0 || !IsNameCharacter(source[i - 1])) && string.CompareOrdinal(source, i, name, 0, name.Length) == 0
                    && i + name.Length < source.Length && source[i + name.Length] == '[')
                {
                    result.Append("atomicLoad(&").Append(name).Append('[');
                    i += name.Length;
                    open.Push(true);
                    continue;
                }
                result.Append(at);
                if (at == '[') open.Push(false);
                else if (at == ']' && open.TryPop(out bool ofLoad) && ofLoad) result.Append(')');
            }
            return result.ToString();
        }

        private static bool IsNameCharacter(char c) => char.IsLetterOrDigit(c) || c == '_';
    }
}
