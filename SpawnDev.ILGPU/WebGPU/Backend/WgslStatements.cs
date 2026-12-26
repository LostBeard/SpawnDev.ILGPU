namespace SpawnDev.ILGPU.WebGPU.Backend
{
    /// <summary>
    /// Finds the statements that the passes behind the code generation move and change: <c>let v_1 = value;</c>, <c>var v_1 : type = value;</c> and
    /// <c>v_1 = value;</c>, each at the start of a line, as the generator writes them (5.4.101).
    /// </summary>
    /// <remarks>
    /// Regular expressions did this before, eight of them one after another over each kernel, one of them once more on every line. In the browser that
    /// was a fifth of the time of a compile. The space in front of a statement belongs to it, with the empty lines above.
    /// </remarks>
    internal static class WgslStatements
    {
        /// <summary>A statement: the places of its parts in the text. <see cref="Value"/> is -1 without a value.</summary>
        internal struct Statement
        {
            public int Start, Keyword, Name, NameEnd, Type, TypeEnd, Value, ValueEnd, End;
        }

        internal delegate bool Finder(string text, int from, out Statement found);

        /// <summary>The next <c>let v_1 = value;</c> or <c>let v_1_name = value;</c>. The value ends at the last semicolon of its line.</summary>
        internal static bool NextLet(string text, int from, out Statement found)
        {
            found = default;
            for (int at = from; (at = text.IndexOf("let v_", at, StringComparison.Ordinal)) >= 0; at += 6)
            {
                int start = LineStart(text, from, at), name = at + 4, end = at + 6;
                while (end < text.Length && char.IsAsciiDigit(text[end])) end++;
                if (start < 0 || end == at + 6) continue;
                if (end + 1 < text.Length && text[end] == '_') end = SkipWord(text, end + 1) is var suffix && suffix > end + 1 ? suffix : end;
                int value = AfterEquals(text, end);
                if (value < 0) continue;
                int last = LineEnd(text, value) is var line && line > value ? text.LastIndexOf(';', line - 1, line - value) : -1;
                if (last <= value) continue;
                found = new() { Start = start, Keyword = at, Name = name, NameEnd = end, Value = value, ValueEnd = last, End = last + 1 };
                return true;
            }
            return false;
        }

        /// <summary>The next <c>var v_1 : type;</c> or <c>var v_1 : type = value;</c> with nothing behind it on its line. It ends in front of the last line break behind it.</summary>
        internal static bool NextVar(string text, int from, out Statement found)
        {
            found = default;
            for (int at = from; (at = text.IndexOf("var v_", at, StringComparison.Ordinal)) >= 0; at += 6)
            {
                int start = LineStart(text, from, at);
                if (start >= 0 && VarAt(text, start, at, out found)) return true;
            }
            return false;
        }

        /// <summary>The <c>var v_1 : type = value;</c> with the keyword at <paramref name="at"/>, in a line that begins at <paramref name="start"/>.</summary>
        internal static bool VarAt(string text, int start, int at, out Statement found)
        {
            found = default;
            if (at + 6 >= text.Length || !char.IsAsciiDigit(text[at + 6])) return false;
            int end = SkipWord(text, at + 6), type = SkipSpace(text, end);
            if (type >= text.Length || text[type] != ':') return false;
            type = SkipSpace(text, type + 1);
            int typeEnd = type;
            while (typeEnd < text.Length && text[typeEnd] != ';' && text[typeEnd] != '=') typeEnd++;
            if (typeEnd == type || typeEnd == text.Length) return false;
            found = new() { Start = start, Keyword = at, Name = at + 4, NameEnd = end, Type = type, TypeEnd = TrimEnd(text, type, typeEnd), Value = -1, ValueEnd = -1 };
            if (text[typeEnd] == ';') return (found.End = EndOfLine(text, typeEnd + 1)) >= 0;
            int value = SkipSpace(text, typeEnd + 1), line = LineEnd(text, value);
            for (int semicolon = value; semicolon + 1 < line && (semicolon = text.IndexOf(';', semicolon + 1, line - semicolon - 1)) >= 0;)
            {
                if ((found.End = EndOfLine(text, semicolon + 1)) < 0) continue;
                found.Value = value; found.ValueEnd = TrimEnd(text, value, semicolon);
                return true;
            }
            return false;
        }

        /// <summary>The next <c>v_1 = value;</c>. The value ends at the first semicolon.</summary>
        internal static bool NextAssignment(string text, int from, out Statement found)
        {
            found = default;
            for (int at = from; (at = text.IndexOf(" = ", at, StringComparison.Ordinal)) >= 0; at += 3)
            {
                int name = at;
                while (name > from && ShaderText.IsWord(text[name - 1])) name--;
                if (at - name < 3 || text[name] != 'v' || text[name + 1] != '_') continue;
                int start = LineStart(text, from, name), value = SkipSpace(text, at + 3), end = text.IndexOf(';', value);
                if (end < 0) return false;
                if (start < 0 || end == value) continue;
                found = new() { Start = start, Keyword = name, Name = name, NameEnd = at, Value = value, ValueEnd = end, End = end + 1 };
                return true;
            }
            return false;
        }

        /// <summary>Replaces each statement found by what <paramref name="replacement"/> returns; null leaves it as it is.</summary>
        internal static string Replace(string text, Finder next, Func<Statement, string?> replacement) => Replace(text, 0, next, replacement) ?? text;

        /// <summary>The text behind <paramref name="start"/>, the beginning of a line, with its statements replaced. Null when all of them stay as they are.</summary>
        internal static string? Replace(string text, int start, Finder next, Func<Statement, string?> replacement)
        {
            using var changed = new PooledText(text.Length - start + 256);
            int copied = start;
            for (int from = start; next(text, from, out var statement); from = statement.End)
            {
                if (replacement(statement) is not string with) continue;
                changed.Append(text.AsSpan(copied, statement.Start - copied)).Append(with);
                copied = statement.End;
            }
            return copied == start ? null : changed.Append(text.AsSpan(copied)).ToString();
        }

        /// <summary>
        /// The variables of a text ("var v_1 : type", wherever it stands): their names, those of arrays, and the types of those without a value behind <paramref name="typesFrom"/>.
        /// </summary>
        internal static void Variables(string text, int typesFrom, HashSet<string> names, HashSet<string> arrays, Dictionary<string, string> types)
        {
            for (int at = 0; (at = text.IndexOf("var v_", at, StringComparison.Ordinal)) >= 0;)
            {
                int found = at, end = SkipWord(text, at + 6), type = SkipSpace(text, end);
                at = end;
                if (found > 0 && ShaderText.IsWord(text[found - 1]) || end == found + 6 || type >= text.Length || text[type] != ':') continue;
                type = SkipSpace(text, type + 1);
                var name = text[(found + 4)..end];
                names.Add(name);
                if (string.CompareOrdinal(text, type, "array<", 0, 6) == 0) arrays.Add(name);
                if (found < typesFrom) continue;
                int typeEnd = type;
                while (typeEnd < text.Length && (ShaderText.IsWord(text[typeEnd]) || text[typeEnd] is '<' or '>')) typeEnd++;
                int behind = SkipSpace(text, typeEnd);
                if (typeEnd > type && behind < text.Length && text[behind] == ';') types[name] = text[type..typeEnd];
            }
        }

        /// <summary>The names bound to an address, <c>let v_1 = &amp;v_2;</c>, and those bound to a part of something, <c>let v_1 = &amp;v_2[v_3];</c>.</summary>
        internal static void Addresses(string text, HashSet<string> whole, HashSet<string> parts)
        {
            for (int from = 0, at = 0; (at = text.IndexOf("let v_", at, StringComparison.Ordinal)) >= 0;)
            {
                int start = LineStart(text, from, at), name = at + 4, end = SkipWord(text, at + 6);
                at += 6;
                if (start < 0 || end == at) continue;
                int value = AfterEquals(text, end);
                if (value < 0 || value >= text.Length || text[value] != '&') continue;
                int semicolon = text.IndexOf(';', value);
                if (semicolon < 0) return;
                if (semicolon == value + 1) continue;
                int valueEnd = TrimEnd(text, value, semicolon);
                (valueEnd > value + 1 && SkipWord(text, value + 1) == valueEnd ? whole : parts).Add(text[name..end]);
                from = at = semicolon + 1;
            }
        }

        /// <summary>Replaces <c>*name</c>, but not <c>*name_1</c>.</summary>
        internal static string ReplaceDereferences(string text, string name, string with)
        {
            var use = "*" + name;
            using var changed = new PooledText(text.Length + 256);
            int copied = 0;
            for (int at = 0; (at = text.IndexOf(use, at, StringComparison.Ordinal)) >= 0;)
            {
                int end = at + use.Length;
                if (end < text.Length && (char.IsAsciiLetterOrDigit(text[end]) || text[end] == '_')) { at++; continue; }
                changed.Append(text.AsSpan(copied, at - copied)).Append(with);
                copied = at = end;
            }
            return copied == 0 ? text : changed.Append(text.AsSpan(copied)).ToString();
        }

        /// <summary>Where the first of the lines begins that have nothing but space up to <paramref name="at"/>, or -1.</summary>
        static int LineStart(string text, int from, int at)
        {
            int space = at;
            while (space > from && char.IsWhiteSpace(text[space - 1])) space--;
            if (space == 0 || text[space - 1] == '\n') return space;
            int line = text.IndexOf('\n', space, at - space);
            return line < 0 ? -1 : line + 1;
        }

        /// <summary>The place of the last line break (or the end of the text) with nothing but space up to it, or -1.</summary>
        internal static int EndOfLine(string text, int i)
        {
            int behind = SkipSpace(text, i);
            return behind == text.Length ? behind : behind == i ? -1 : text.LastIndexOf('\n', behind - 1, behind - i);
        }

        static int LineEnd(string text, int i) => i < text.Length && text.IndexOf('\n', i) is var end && end >= 0 ? end : text.Length;

        /// <summary>Where the value behind an equals sign begins, or -1 if there is none.</summary>
        static int AfterEquals(string text, int i)
        {
            i = SkipSpace(text, i);
            return i < text.Length && text[i] == '=' ? SkipSpace(text, i + 1) : -1;
        }

        static int SkipSpace(string text, int i) { while (i < text.Length && char.IsWhiteSpace(text[i])) i++; return i; }

        static int SkipWord(string text, int i) { while (i < text.Length && ShaderText.IsWord(text[i])) i++; return i; }

        static int TrimEnd(string text, int start, int end) { while (end > start && char.IsWhiteSpace(text[end - 1])) end--; return end; }
    }
}
