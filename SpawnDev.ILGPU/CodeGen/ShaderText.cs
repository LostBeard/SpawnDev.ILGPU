using System.Globalization;
using System.Text.RegularExpressions;

namespace SpawnDev.ILGPU
{
    /// <summary>
    /// Searches in a finished shader text (5.4.101). They run for every kernel that is compiled in the browser, where .NET's
    /// regular expressions are interpreted: those that were here before took 8 % of the time of a compile.
    /// </summary>
    internal static class ShaderText
    {
        /// <summary>
        /// Search the texts one character after the other, without the processor's vectors (5.4.103). Set when an accelerator is created
        /// on Apple's graphics, and never taken back.
        /// <para>
        /// The optimizing WebAssembly compiler of Safari 26 can lose the upper half of a 128-bit constant that stays in a register across a
        /// call (https://bugs.webkit.org/show_bug.cgi?id=316918). In an app compiled ahead of time .NET's own IndexOf then misses characters,
        /// from the moment on when it was called often enough to be optimized: some names of a shader kept their old numbers, and the
        /// browser refused the shader (SpawnGen on an iPhone 17 with Safari 26.5, 2026-12-29). Where .NET is interpreted the plain loop
        /// is much slower, so the other devices keep the fast search.
        /// </para>
        /// </summary>
        internal static bool PlainSearch;

        /// <summary>The place of a character at or behind <paramref name="from"/>, or -1.</summary>
        internal static int IndexOf(ReadOnlySpan<char> text, char c, int from = 0) => IndexOf(text, c, from, text.Length - from);

        /// <summary>The place of a character among the <paramref name="count"/> characters from <paramref name="from"/> on, or -1.</summary>
        internal static int IndexOf(ReadOnlySpan<char> text, char c, int from, int count)
        {
            text = text.Slice(from, count);
            if (PlainSearch)
            {
                for (int i = 0; i < text.Length; i++) if (text[i] == c) return from + i;
                return -1;
            }
            int at = text.IndexOf(c);
            return at < 0 ? -1 : from + at;
        }

        /// <summary>The place of a text at or behind <paramref name="from"/>, or -1. Compares the characters themselves (ordinal).</summary>
        internal static int IndexOf(ReadOnlySpan<char> text, ReadOnlySpan<char> what, int from = 0) => IndexOf(text, what, from, text.Length - from);

        /// <summary>The place of a text that lies within the <paramref name="count"/> characters from <paramref name="from"/> on, or -1.</summary>
        internal static int IndexOf(ReadOnlySpan<char> text, ReadOnlySpan<char> what, int from, int count)
        {
            text = text.Slice(from, count);
            if (PlainSearch)
            {
                for (int i = 0; i <= text.Length - what.Length; i++)
                {
                    int same = 0;
                    while (same < what.Length && text[i + same] == what[same]) same++;
                    if (same == what.Length) return from + i;
                }
                return -1;
            }
            int at = text.IndexOf(what);
            return at < 0 ? -1 : from + at;
        }

        /// <summary>The place of the first of two characters, or -1.</summary>
        internal static int IndexOfAny(ReadOnlySpan<char> text, char a, char b)
        {
            if (!PlainSearch) return text.IndexOfAny(a, b);
            for (int i = 0; i < text.Length; i++) if (text[i] == a || text[i] == b) return i;
            return -1;
        }

        /// <summary>The last place of a character, or -1.</summary>
        internal static int LastIndexOf(ReadOnlySpan<char> text, char c) => LastIndexOf(text, c, text.Length - 1, text.Length);

        /// <summary>The last place of a character among <paramref name="count"/> characters that end with the one at <paramref name="from"/>, or -1.</summary>
        internal static int LastIndexOf(ReadOnlySpan<char> text, char c, int from, int count)
        {
            int first = from + 1 - count;
            text = text.Slice(first, count);
            if (PlainSearch)
            {
                for (int i = text.Length - 1; i >= 0; i--) if (text[i] == c) return first + i;
                return -1;
            }
            int at = text.LastIndexOf(c);
            return at < 0 ? -1 : first + at;
        }

        /// <summary>Whether a text is in another one (ordinal).</summary>
        internal static bool Contains(ReadOnlySpan<char> text, ReadOnlySpan<char> what) => IndexOf(text, what) >= 0;

        // a number with the suffix h (1.5h, 0x1p3h)
        static readonly Regex s_f16Literal = new(
            @"(?<![\w.])(?:0[xX][0-9a-fA-F.]+(?:[pP][+-]?[0-9]+)?|[0-9][0-9.]*(?:[eE][+-]?[0-9]+)?|\.[0-9]+(?:[eE][+-]?[0-9]+)?)h$",
            RegexOptions.CultureInvariant);

        /// <summary>A letter, a digit or an underscore: what \b and \w take for a part of a word.</summary>
        internal static bool IsWord(char c) => c < 128
            ? (uint)((c | 0x20) - 'a') < 26 || (uint)(c - '0') < 10 || c == '_'
            : IsOtherWord(c);

        static bool IsOtherWord(char c) => char.IsLetter(c) || c is '\u200C' or '\u200D' ||
            char.GetUnicodeCategory(c) is UnicodeCategory.NonSpacingMark or UnicodeCategory.DecimalDigitNumber or UnicodeCategory.ConnectorPunctuation;

        static bool IsWordAt(string text, int i) => (uint)i < (uint)text.Length && IsWord(text[i]);

        /// <summary>
        /// Whether WGSL uses the type f16 (also vec2&lt;f16&gt;; _f16_to_f32 is a name of the emulation library) or a literal of it.
        /// </summary>
        internal static bool UsesF16(string wgsl)
        {
            for (int i = 0; (i = IndexOf(wgsl, "f16", i)) >= 0; i += 3)
                if (!IsWordAt(wgsl, i - 1) && !IsWordAt(wgsl, i + 3)) return true;
            for (int i = 1; i < wgsl.Length && (i = IndexOf(wgsl, 'h', i)) >= 0; i++)
            {
                char before = wgsl[i - 1];
                if (before != '.' && !char.IsAsciiHexDigit(before) || IsWordAt(wgsl, i + 1)) continue;
                // the word it ends, with dots and the sign of an exponent
                int start = i;
                while (start > 0 && (IsWord(wgsl[start - 1]) || wgsl[start - 1] == '.' ||
                    wgsl[start - 1] is '+' or '-' && start > 1 && (wgsl[start - 2] | 0x20) is 'e' or 'p')) start--;
                if (s_f16Literal.IsMatch(wgsl.AsSpan(start, i + 1 - start))) return true;
            }
            return false;
        }

        /// <summary>Whether WGSL uses a subgroup function or builtin value.</summary>
        internal static bool UsesSubgroups(string wgsl)
        {
            const string Prefix = "subgroup";
            for (int i = 0; (i = IndexOf(wgsl, Prefix, i)) >= 0; i += Prefix.Length)
            {
                if (IsWordAt(wgsl, i - 1)) continue;
                var rest = wgsl.AsSpan(i + Prefix.Length);
                if (rest.StartsWith("_size") || rest.StartsWith("_invocation_id") || rest.StartsWith("_id")) return true;
                if (rest.Length == 0 || !char.IsAsciiLetterUpper(rest[0])) continue;
                int end = SkipWord(wgsl, i + Prefix.Length);
                if (end < wgsl.Length && wgsl[end] == '(') return true;
            }
            return false;
        }

        /// <summary>The names that begin with a prefix, each once, in the order of their characters.</summary>
        internal static IEnumerable<string> NamesWith(string text, string prefix, bool digitsOnly = false)
        {
            SortedSet<string>? names = null;
            for (int i = 0; (i = IndexOf(text, prefix, i)) >= 0;)
            {
                int start = i, end = SkipWord(text, i += prefix.Length);
                if (end == i || IsWordAt(text, start - 1) || digitsOnly && text.AsSpan(i, end - i).ContainsAnyExceptInRange('0', '9')) continue;
                (names ??= new(StringComparer.Ordinal)).Add(text[start..end]);
                i = end;
            }
            return names ?? Enumerable.Empty<string>();
        }

        /// <summary>
        /// Finds the last declaration <c>let name = value;</c> or <c>let name : type = value;</c> of a name.
        /// </summary>
        /// <param name="text">The text to search in.</param>
        /// <param name="name">The declared name.</param>
        /// <param name="start">Where the value begins: right behind the equals sign.</param>
        /// <param name="length">The length of the value, up to the semicolon.</param>
        internal static bool FindLet(string text, string name, out int start, out int length)
        {
            start = length = 0;
            for (int i = 0; (i = IndexOf(text, "let", i)) >= 0; i += 3)
            {
                int at = i + 3;
                if (IsWordAt(text, i - 1)) continue;
                while (at < text.Length && char.IsWhiteSpace(text[at])) at++;
                if (at == i + 3 || !text.AsSpan(at).StartsWith(name)) continue;
                at += name.Length;
                while (at < text.Length && char.IsWhiteSpace(text[at])) at++;
                if (at < text.Length && text[at] == ':')
                {
                    int type = ++at;
                    while (at < text.Length && text[at] is not ('=' or ';')) at++;
                    if (at == type) continue;
                }
                if (at >= text.Length || text[at] != '=') continue;
                int end = IndexOf(text, ';', ++at);
                if (end <= at || end == start + length && start > 0) continue;
                (start, length) = (at, end - at);
            }
            return length > 0;
        }

        /// <summary>The names in <c>fn name(</c>.</summary>
        internal static IEnumerable<string> FunctionNames(string text)
        {
            for (int i = 0; (i = IndexOf(text, "fn", i)) >= 0;)
            {
                int name = SkipSpace(text, i += 2);
                if (name == i) continue;
                int end = SkipWord(text, name), next = SkipSpace(text, end);
                if (end > name && next < text.Length && text[next] == '(') { yield return text[name..end]; i = next; }
            }
        }

        /// <summary>The names in <c>var&lt;workgroup&gt; name :</c>.</summary>
        internal static IEnumerable<string> WorkgroupVariables(string text)
        {
            const string Declaration = "var<workgroup>";
            for (int i = 0; (i = IndexOf(text, Declaration, i)) >= 0;)
            {
                int name = SkipSpace(text, i += Declaration.Length);
                if (name == i) continue;
                int end = SkipWord(text, name), next = SkipSpace(text, end);
                if (end > name && next < text.Length && text[next] == ':') { yield return text[name..end]; i = next; }
            }
        }

        /// <summary>The names in <c>shared_12[</c>.</summary>
        internal static IEnumerable<string> SharedMemoryUses(string text)
        {
            const string Prefix = "shared_";
            for (int i = 0; (i = IndexOf(text, Prefix, i)) >= 0;)
            {
                int start = i, end = i += Prefix.Length;
                while (end < text.Length && char.IsAsciiDigit(text[end])) end++;
                int next = SkipSpace(text, end);
                if (end > i && next < text.Length && text[next] == '[') yield return text[start..end];
            }
        }

        static int SkipSpace(string text, int i) { while (i < text.Length && char.IsWhiteSpace(text[i])) i++; return i; }

        static int SkipWord(string text, int i) { while (i < text.Length && IsWord(text[i])) i++; return i; }
    }
}
