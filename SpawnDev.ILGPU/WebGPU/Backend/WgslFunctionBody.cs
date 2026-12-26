using System.Text;

namespace SpawnDev.ILGPU.WebGPU.Backend
{
    /// <summary>
    /// The last passes over the body of a WGSL function. They work on one list of the names in it, <c>v_1</c>, <c>v_2</c> and so on (5.4.101).
    /// </summary>
    /// <remarks>
    /// <para>1. A variable that no other line mentions goes. Variables are declared ahead for all values that cross blocks, and the code that uses some of them is never written.</para>
    /// <para>
    /// 2. A variable that is assigned once per scope, and read only behind that assignment in the same block or a block inside it, becomes <c>let v_1 : T = value;</c> at each
    /// assignment. Tint's module step (WGSL resolve + uniformity analysis) costs about (function-scope vars in scope) x (branches and loops) in time AND memory, and nothing for
    /// a <c>let</c>. MEASURED 2026-10-26 in Chrome 156: the GPU process of SpawnDev.Codecs' Vp8KeyframeDecodeStepKernel (66k lines, 23k vars, 2.4k branches) grew 600 MB/s to
    /// 16 GB while creating the shader module and was killed ("A valid external Instance reference no longer exists"); with 87 % of the vars as lets the module step takes 2.9 s,
    /// and Av1EncodeFrameStepKernel's 17.8 s -> 0.8 s. Synthetic, 4000 values / 2000 branches: vars 991 ms / 923 MB, lets 83 ms / 198 MB.
    /// One IR block written in several sibling scopes assigns the same name once in each: every copy becomes a let of its own. A name stays a var when one assignment's block
    /// contains another's (phi copies, a reassignment), when a read is not preceded by exactly one assignment whose block contains it (a read after a merge, a zero-initialized
    /// read, a value carried from an earlier loop iteration, a read in a sibling scope), when it is written through a member, an index or a compound assignment, or when its
    /// address is taken. The generator writes one statement per line; the text of a comment does not count here.
    /// </para>
    /// <para>
    /// 3. Each constant is written once. The generator writes <c>let v_41 : i32 = i32(1);</c> for every constant of the IR, and unrolled and inlined code has thousands of them: a
    /// fifth of the text of SpawnDev.Codecs' kernels, and with it an eighth to a sixth of the time a browser needs to build their pipelines.
    /// </para>
    /// </remarks>
    internal static class WgslFunctionBody
    {
        /// <summary>The most sibling-scope copies of one value that are checked.</summary>
        const int MaxLetCopies = 16;

        /// <summary>The longest declaration that is taken for a constant, from the colon on.</summary>
        const int MaxConstantLength = 160;

        struct Word
        {
            public int Start, End;
            public Name Name;
        }

        sealed class Name
        {
            // The lines that mention it, and the last one counted
            public int Lines, LastLine = -1;
            // Its declarations as a variable, the line and the type of the last one, the lines that assign it, and those that read it
            public int Declarations, Line;
            public string Type = "";
            public bool StaysVariable;
            public List<int>? Assignments, Reads;
            // Its value as a constant; null if it has none, or more than one
            public bool Declared;
            public Constant? Constant;
        }

        sealed class Constant(string text)
        {
            public readonly string Text = text;   // "type = value"
            public int Count;
            public string? Name;
        }

        enum Kind : byte { Other, Let, Var, BecomesLet, Gone }

        /// <summary>Runs the three passes. The constants that are used more than once are declared in <paramref name="constants"/>, which belongs in front of the body.</summary>
        internal static string Finish(string text, out string constants)
        {
            constants = "";
            // Where each line begins, and one behind the last
            var lines = new List<int> { 0 };
            for (int at = 0; (at = text.IndexOf('\n', at)) >= 0;) lines.Add(++at);
            int count = lines.Count;
            lines.Add(text.Length + 1);

            // The names, and the first one of each line
            var words = new List<Word>();
            var first = new int[count + 1];
            var names = new Names();
            for (int at = 0, line = 0; ; )
            {
                at = text.IndexOf("v_", at, StringComparison.Ordinal);
                if (at < 0)
                {
                    while (line < count) first[++line] = words.Count;
                    break;
                }
                int start = at;
                var name = names.At(text, start, out at);
                if (name == null) continue;
                while (lines[line + 1] <= start) first[++line] = words.Count;
                words.Add(new() { Start = start, End = at, Name = name });
                if (name.LastLine == line) continue;
                name.LastLine = line;
                name.Lines++;
            }
            if (words.Count == 0) return text;

            // What each line declares: its first name, behind "let " or "var "
            var kinds = new Kind[count];
            for (int line = 0; line < count; line++)
            {
                if (first[line] == first[line + 1]) continue;
                int at = words[first[line]].Start - 4;
                if (at < lines[line] || text[at + 3] != ' ') continue;
                var kind = text[at] == 'l' && text[at + 1] == 'e' && text[at + 2] == 't' ? Kind.Let : text[at] == 'v' && text[at + 1] == 'a' && text[at + 2] == 'r' ? Kind.Var : Kind.Other;
                while (at > lines[line] && char.IsWhiteSpace(text[at - 1])) at--;
                if (at == lines[line]) kinds[line] = kind;
            }

            bool changed = RemoveUnused(text, count, words, first, kinds);
            changed |= VariablesToLets(text, lines, words, first, kinds, names.All);
            constants = ShareConstants(text, lines, words, first, kinds);
            return changed || constants.Length > 0 ? Write(text, lines, words, first, kinds) : text;
        }

        /// <summary>A line that is gone no longer counts for the lines behind it.</summary>
        static bool RemoveUnused(string text, int count, List<Word> words, int[] first, Kind[] kinds)
        {
            bool changed = false;
            for (int line = 0; line < count; line++)
            {
                if (kinds[line] != Kind.Var) continue;
                var declared = words[first[line]];
                if (declared.Name.Lines > 1 || declared.End >= text.Length || text[declared.End] is not (' ' or ':')) continue;
                for (int w = first[line]; w < first[line + 1]; w++)
                {
                    var name = words[w].Name;
                    if (name.LastLine == count + line) continue;
                    name.LastLine = count + line;
                    name.Lines--;
                }
                kinds[line] = Kind.Gone;
                changed = true;
            }
            return changed;
        }

        static bool VariablesToLets(string text, List<int> lines, List<Word> words, int[] first, Kind[] kinds, List<Name> names)
        {
            // The innermost block in braces at the start of each line
            int count = kinds.Length, current = 0;
            var parents = new List<int> { -1 };
            var blocks = new int[count];
            int comment = Next(text.IndexOf("//", StringComparison.Ordinal)), brace = Next(text.AsSpan().IndexOfAny('{', '}'));
            for (int line = 0; line < count; line++)
            {
                blocks[line] = current;
                int start = lines[line], end = lines[line + 1] - 1, behind = end;
                if (comment < start) comment = Next(text.IndexOf("//", start, StringComparison.Ordinal));
                if (comment < end) end = comment;
                for (; brace < behind; brace = Next(text.AsSpan(brace + 1).IndexOfAny('{', '}'), brace + 1))
                {
                    if (brace >= end || kinds[line] == Kind.Gone) continue;
                    if (text[brace] == '{') { parents.Add(current); current = parents.Count - 1; }
                    else if (current > 0) current = parents[current];
                }
                if (kinds[line] == Kind.Gone || first[line] == first[line + 1]) continue;

                Name? declared = null;
                if (kinds[line] == Kind.Var && WgslStatements.VarAt(text, start, words[first[line]].Start - 4, out var variable) && variable.TypeEnd <= behind && variable.ValueEnd <= behind)
                {
                    declared = words[first[line]].Name;
                    declared.Declarations++;
                    declared.Line = line;
                    declared.Type = text[variable.Type..variable.TypeEnd];
                    // a first value that names another one is computed, and not the zero of a variable that was declared ahead
                    if (variable.Value >= 0 && text.IndexOf("v_", variable.Value, variable.ValueEnd - variable.Value, StringComparison.Ordinal) >= 0) declared.StaysVariable = true;
                }
                for (int w = first[line]; w < first[line + 1]; w++)
                {
                    var word = words[w];
                    if (word.Start >= end) break;
                    if (word.Name == declared || word.End - word.Start < 3 || !char.IsAsciiDigit(text[word.Start + 2])) continue;
                    Use(text, start, end, line, word);
                }
            }

            bool Within(int inner, int outer)
            {
                while (inner != outer && inner > 0) inner = parents[inner];
                return inner == outer;
            }
            bool IsLet(Name name)
            {
                if (name.StaysVariable || name.Declarations != 1 || name.Assignments is not { Count: <= MaxLetCopies } assignments) return false;
                // Several assignments are fine when each sits in a scope of its own: no assignment's block may contain another's (that would be a reassignment), ...
                if (assignments.Count > 1)
                    for (int i = 0; i < assignments.Count; i++)
                        for (int j = 0; j < assignments.Count; j++)
                            if (i != j && Within(blocks[assignments[j]], blocks[assignments[i]])) return false;
                // ... and every read comes after exactly one assignment whose block contains it (a read after a merge of several, like a phi, keeps the variable)
                if (name.Reads == null) return true;
                foreach (int read in name.Reads)
                {
                    int covering = 0;
                    foreach (int assignment in assignments)
                        if (assignment < read && Within(blocks[read], blocks[assignment])) covering++;
                    if (covering != 1) return false;
                }
                return true;
            }
            bool changed = false;
            foreach (var name in names)
            {
                if (!IsLet(name)) continue;
                foreach (int assignment in name.Assignments!) kinds[assignment] = Kind.BecomesLet;
                kinds[name.Line] = Kind.Gone;
                changed = true;
            }
            return changed;
        }

        /// <summary>What a statement does with a name: assigns it, reads it, or something a <c>let</c> does not allow.</summary>
        static void Use(string text, int start, int end, int line, in Word word)
        {
            var name = word.Name;
            int before = word.Start - 1, after = word.End;
            // the address: `&v_1` with the `&` against the name and no operand before it (`a & v_1` is a bitwise and)
            if (before >= start && text[before] == '&' && (before == start || !(ShaderText.IsWord(text[before - 1]) || text[before - 1] is ')' or ']'))) { name.StaysVariable = true; return; }
            while (before >= start && text[before] == ' ') before--;
            while (after < end && text[after] == ' ') after++;
            bool begins = before < start || text[before] is '{' or ';';
            char next = after < end ? text[after] : '\0', second = after + 1 < end ? text[after + 1] : '\0';
            if (begins && next is '.' or '['                                                                                   // a member or an element
                || next is '+' or '-' && second == next                                                                          // v_1++
                || second == '=' && next is '+' or '-' or '*' or '/' or '%' or '&' or '|' or '^'                                     // v_1 += 2
                || next is '<' or '>' && second == next && after + 2 < end && text[after + 2] == '=') { name.StaysVariable = true; return; }   // v_1 <<= 2
            if (begins && next == '=' && second != '=')
            {
                (name.Assignments ??= []).Add(line);
                // only `v_1 = value;` alone on its line can become `let v_1 : T = value;`
                if (before >= start) name.StaysVariable = true;
            }
            else (name.Reads ??= []).Add(line);
        }

        static string ShareConstants(string text, List<int> lines, List<Word> words, int[] first, Kind[] kinds)
        {
            var constants = new Dictionary<string, Constant>(StringComparer.Ordinal);
            var declared = new List<Name>();
            for (int line = 0; line < kinds.Length; line++)
            {
                if (kinds[line] is Kind.Other or Kind.Gone) continue;
                var constant = ConstantOf(text, lines[line + 1] - 1, words, first[line], first[line + 1], kinds[line], constants);
                if (constant != null) constant.Count++;
                var name = words[first[line]].Name;
                if (!name.Declared)
                {
                    name.Declared = true;
                    name.Constant = constant;
                    declared.Add(name);
                }
                else if (name.Constant != constant) name.Constant = null;
            }
            StringBuilder? declarations = null;
            int number = 0;
            foreach (var name in declared)
            {
                if (name.Constant is not { Name: null, Count: > 1 } constant) continue;
                constant.Name = $"_k_{number++}";
                (declarations ??= new()).Append("    let ").Append(constant.Name).Append(" : ").Append(constant.Text).Append(";\n");
            }
            return declarations?.ToString() ?? "";
        }

        /// <summary>The constant that a line declares, or null: <c>let v_1 : type = value;</c> with a value of literals only.</summary>
        static Constant? ConstantOf(string text, int end, List<Word> words, int first, int behind, Kind kind, Dictionary<string, Constant> constants)
        {
            // a value with another name in it is none
            if (kind == Kind.Var || behind - first > 1) return null;
            while (end > 0 && char.IsWhiteSpace(text[end - 1])) end--;
            if (text[end - 1] != ';') return null;
            var word = words[first];
            int equals = text.IndexOf('=', word.End, end - word.End);
            if (equals < 0 || text[equals + 1] != ' ' || !IsLiteral(text.AsSpan(equals + 2, end - 1 - equals - 2))) return null;
            var value = text.AsSpan(equals, end - 1 - equals);   // "= value"
            string constant;
            if (kind == Kind.BecomesLet)
            {
                if (word.Name.Type.Length + value.Length + 5 > MaxConstantLength) return null;
                constant = $"{word.Name.Type} {value}";
            }
            else
            {
                if (end - word.End > MaxConstantLength || string.CompareOrdinal(text, word.End, " : ", 0, 3) != 0 || text[equals - 1] != ' ' || equals < word.End + 5) return null;
                constant = text[(word.End + 3)..(end - 1)];
            }
            if (!constants.TryGetValue(constant, out var known)) constants[constant] = known = new(constant);
            return known;
        }

        /// <summary>Whether an expression has no names but those of types: "i32(-1)", "true", "bitcast&lt;f32&gt;(0x7F7FFFFFu)", "emu_f64(0.5, 0.0)", or is a constant of the module.</summary>
        static bool IsLiteral(ReadOnlySpan<char> s)
        {
            for (int i = 0; i < s.Length;)
            {
                char c = s[i];
                if (!ShaderText.IsWord(c))
                {
                    if (c is not ('(' or ')' or ',' or ' ' or '-' or '+' or '.' or '<' or '>')) return false;
                    i++;
                    continue;
                }
                int start = i;
                while (i < s.Length && ShaderText.IsWord(s[i])) i++;
                var word = s[start..i];
                if (!char.IsAsciiDigit(c) && word is not ("i32" or "u32" or "f32" or "f16" or "true" or "false" or "bitcast" or "emu_f64")
                    && !word.StartsWith("_c_i64_", StringComparison.Ordinal)) return false;
            }
            return true;
        }

        static string Write(string text, List<int> lines, List<Word> words, int[] first, Kind[] kinds)
        {
            using var result = new PooledText(text.Length + 256);
            int copied = 0, count = kinds.Length;
            for (int line = 0; line < count; line++)
            {
                if (first[line] == first[line + 1]) continue;
                var declared = words[first[line]];
                if (kinds[line] == Kind.Gone || kinds[line] != Kind.Other && declared.Name.Constant?.Name != null)
                {
                    result.Append(text.AsSpan(copied, lines[line] - copied));
                    copied = lines[line + 1];
                    // the last line: the line break in front of it goes, too
                    if (line == count - 1) { result.Truncate(Math.Max(0, result.Span.Length - 1)); return result.ToString(); }
                    continue;
                }
                if (kinds[line] == Kind.BecomesLet)
                {
                    result.Append(text.AsSpan(copied, declared.Start - copied)).Append("let ").Append(text.AsSpan(declared.Start, declared.End - declared.Start)).Append(" : ").Append(declared.Name.Type).Append(" =");
                    copied = text.IndexOf('=', declared.End) + 1;
                }
                for (int w = first[line]; w < first[line + 1]; w++)
                {
                    var word = words[w];
                    if (word.Name.Constant?.Name is not string constant) continue;
                    result.Append(text.AsSpan(copied, word.Start - copied)).Append(constant);
                    copied = word.End;
                }
            }
            return result.Append(text.AsSpan(copied)).ToString();
        }

        static int Next(int found, int from = 0) => found < 0 ? int.MaxValue : from + found;

        /// <summary>The names by their number, <c>v_12</c>, or by their text, <c>v_12_f0</c>.</summary>
        sealed class Names
        {
            public readonly List<Name> All = [];
            Name?[] _numbered = new Name?[256];
            readonly Dictionary<string, Name> _others = new(StringComparer.Ordinal);

            /// <summary>The name at <paramref name="start"/>, which has "v_" there; null in the middle of a word.</summary>
            public Name? At(string text, int start, out int end)
            {
                int number = 0;
                for (end = start + 2; end < text.Length && char.IsAsciiDigit(text[end]) && number < 100_000; end++) number = number * 10 + (text[end] - '0');
                bool numbered = end > start + 2 && text[start + 2] != '0' && (end == text.Length || !ShaderText.IsWord(text[end]));
                if (!numbered) while (end < text.Length && ShaderText.IsWord(text[end])) end++;
                if (start > 0 && ShaderText.IsWord(text[start - 1])) return null;
                Name? name;
                if (numbered)
                {
                    if (number >= _numbered.Length) Array.Resize(ref _numbered, Math.Max(number + 1, 2 * _numbered.Length));
                    if ((name = _numbered[number]) != null) return name;
                    _numbered[number] = name = new();
                }
                else
                {
                    var others = _others.GetAlternateLookup<ReadOnlySpan<char>>();
                    var key = text.AsSpan(start, end - start);
                    if (others.TryGetValue(key, out name)) return name;
                    others[key] = name = new();
                }
                All.Add(name);
                return name;
            }
        }
    }
}
