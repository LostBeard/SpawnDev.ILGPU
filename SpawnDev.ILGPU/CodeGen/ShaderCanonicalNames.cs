using System.Text;

namespace SpawnDev.ILGPU
{
    /// <summary>
    /// Makes a kernel's finished shader text deterministic: the same kernel compiled again gives byte-identical text
    /// (5.4.46). Used for WGSL (WebGPU) and GLSL (WebGL).
    /// <para>
    /// The generators name things after IR node ids, which come from counters shared by everything a context compiles. WGSL:
    /// helper functions <c>Name_{method.Id}</c>, labels <c>L_{method.Id}_n</c>, helper parameters <c>p_{param.Id}</c>,
    /// structs <c>struct_{type.Id}</c>, and IR block ids in comments. GLSL: <c>struct_{type.Id}</c> and helper functions
    /// <c>fn_{Name}_{method.Id}</c>. So the text of one kernel depended on what the context compiled before it. The text
    /// keys the WebGPU compiled-shader cache (and the browser's pipeline cache) and now the WebGL program id, so a kernel
    /// compiled again (its owner collected, a model switched back) missed them: a duplicate pipeline or GL program was kept
    /// and the browser compiled the shader again (ML 2026-11-23: an LLM switched away and back took the WebGPU shader cache
    /// from 57 to 75 shaders).
    /// </para>
    /// <para>
    /// Every identifier with a digits-only segment (<c>Name_123</c>, <c>Name_123_m0</c>, <c>L_57_3</c>) is renamed:
    /// identifiers of the same shape (digit segments masked: <c>Name_#_m0</c>) are numbered in order of first appearance,
    /// the first masked segment carrying the number and any further ones becoming 0. It is a renaming, not a rewrite: two
    /// shapes differ outside their masked segments and each shape gets its own range, so two names never collide. An
    /// optional filter limits the renaming to some shapes (GLSL: only the id-based ones, because the WebGL host builds
    /// uniform paths such as <c>field_{n}</c> from its own counters). Comments get the same renaming, and IR block
    /// references in them (<c>B124</c>) become <c>B#</c>. Names the host refers to go through <see cref="Rename"/>.
    /// </para>
    /// <para>
    /// The texts are long and this runs for each kernel that is compiled in the browser, whose .NET interprets regular
    /// expressions: three of them took a sixth of the time of a compile until 5.4.100. So the text is searched by hand, from
    /// one underscore to the next.
    /// </para>
    /// </summary>
    internal sealed class ShaderCanonicalNames
    {
        readonly Dictionary<string, string> _renames = new(StringComparer.Ordinal);
        readonly Dictionary<string, int> _nextIndex = new(StringComparer.Ordinal);
        readonly Dictionary<string, string>.AlternateLookup<ReadOnlySpan<char>> _renamesBySpan;
        readonly Func<string, bool>? _renameShape;
        readonly StringBuilder _shape = new();

        ShaderCanonicalNames(Func<string, bool>? renameShape)
        {
            _renameShape = renameShape;
            _renamesBySpan = _renames.GetAlternateLookup<ReadOnlySpan<char>>();
        }

        /// <summary>Canonicalizes <paramref name="source"/>; the returned instance renames host-side names the same way.</summary>
        /// <param name="source">The finished shader text (C-style comments).</param>
        /// <param name="names">The renaming that was applied.</param>
        /// <param name="renameShape">Which identifier shapes (digit segments masked as <c>_#</c>) to rename; null = all.</param>
        /// <param name="title">Stands in front of the result, and its names stay as they are.</param>
        public static string Canonicalize(ReadOnlySpan<char> source, out ShaderCanonicalNames names, Func<string, bool>? renameShape = null, string title = "")
        {
            names = new ShaderCanonicalNames(renameShape);
            using var result = new PooledText(title.Length + source.Length + 256);
            result.Append(title);
            while (true)
            {
                int start = FindComment(source);
                names.RenameIn(start < 0 ? source : source[..start], result);
                if (start < 0) return result.ToString();
                source = source[start..];
                int end = source[1] == '/' ? ShaderText.IndexOf(source, '\n') : ShaderText.IndexOf(source[2..], "*/");
                end = end < 0 ? source.Length : source[1] == '/' ? end : end + 4;
                names.RenameInComment(source[..end], result);
                source = source[end..];
            }
        }

        /// <summary>The canonical name of a generated identifier (unchanged when it has no digits-only segment).</summary>
        public string Rename(string name)
        {
            if (string.IsNullOrEmpty(name) || ShaderText.IndexOf(name, '_') < 0) return name;
            using var result = new PooledText(name.Length + 16);
            RenameIn(name, result);
            return result.ToString();
        }

        /// <summary>The place of the next // or /*, or -1.</summary>
        static int FindComment(ReadOnlySpan<char> text)
        {
            for (int i = 0, next; (next = ShaderText.IndexOf(text[i..], '/')) >= 0 && (i += next) + 1 < text.Length; i++)
                if (text[i + 1] is '/' or '*') return i;
            return -1;
        }

        /// <summary>Appends a part of the text with its identifiers renamed.</summary>
        void RenameIn(ReadOnlySpan<char> text, PooledText result)
        {
            int copied = 0, end = text.Length;
            for (int at = 0; at < end;)
            {
                int score = ShaderText.IndexOf(text[at..], '_');
                if (score < 0) break;
                score += at;
                at = score + 1;
                while (at < end && char.IsAsciiDigit(text[at])) at++;
                if (at == score + 1 || at < end && text[at] != '_' && ShaderText.IsWord(text[at])) continue;
                // only digits behind the underscore: look at the whole word
                int first = score;
                while (first > 0 && ShaderText.IsWord(text[first - 1])) first--;
                while (at < end && ShaderText.IsWord(text[at])) at++;
                var word = text[first..at];
                if (!IsIdentifier(word)) continue;
                result.Append(text[copied..first]).Append(NewName(word));
                copied = at;
            }
            result.Append(text[copied..]);
        }

        /// <summary>Appends a comment with its identifiers renamed and the numbers of its IR blocks left out.</summary>
        void RenameInComment(ReadOnlySpan<char> text, PooledText result)
        {
            int copied = 0, end = text.Length;
            for (int at = 0; at < end;)
            {
                if (!ShaderText.IsWord(text[at])) { at++; continue; }
                int first = at;
                while (at < end && ShaderText.IsWord(text[at])) at++;
                var word = text[first..at];
                int letters = 0;
                while (letters < word.Length && char.IsAsciiLetterUpper(word[letters])) letters++;
                if (letters is 1 or 2 && letters < word.Length && AreDigits(word[letters..]))
                {
                    result.Append(text[copied..(first + letters)]).Append('#');
                    copied = at;
                }
                else if (HasNumber(word) && IsIdentifier(word))
                {
                    result.Append(text[copied..first]).Append(NewName(word));
                    copied = at;
                }
            }
            result.Append(text[copied..]);
        }

        static bool AreDigits(ReadOnlySpan<char> text) { foreach (char c in text) if (!char.IsDigit(c)) return false; return true; }

        /// <summary>Whether a word is an identifier of a shader: ASCII, no digit in front.</summary>
        static bool IsIdentifier(ReadOnlySpan<char> word) => !char.IsAsciiDigit(word[0]) && System.Text.Ascii.IsValid(word);

        /// <summary>The end of the digits behind an underscore if nothing but digits is there up to the next underscore or the end, else 0.</summary>
        static int NumberEnd(ReadOnlySpan<char> word, int score)
        {
            int end = score + 1;
            while (end < word.Length && char.IsAsciiDigit(word[end])) end++;
            return end > score + 1 && (end == word.Length || word[end] == '_') ? end : 0;
        }

        static bool HasNumber(ReadOnlySpan<char> word)
        {
            for (int i = 0; i < word.Length; i++) if (word[i] == '_' && NumberEnd(word, i) > 0) return true;
            return false;
        }

        /// <summary>The new name of an identifier that has a number.</summary>
        string NewName(ReadOnlySpan<char> word)
        {
            if (_renamesBySpan.TryGetValue(word, out var renamed)) return renamed;
            _shape.Clear();
            for (int i = 0; i < word.Length;)
            {
                int end = word[i] == '_' ? NumberEnd(word, i) : 0;
                if (end > 0) { _shape.Append("_#"); i = end; }
                else _shape.Append(word[i++]);
            }
            var shape = _shape.ToString();
            if (_renameShape != null && !_renameShape(shape))
                return _renamesBySpan[word] = word.ToString();
            _nextIndex.TryGetValue(shape, out int k);
            _nextIndex[shape] = k + 1;
            int first = ShaderText.IndexOf(shape, '#');
            renamed = string.Concat(shape.AsSpan(0, first), k.ToString(System.Globalization.CultureInfo.InvariantCulture), shape[(first + 1)..].Replace('#', '0'));
            return _renamesBySpan[word] = renamed;
        }
    }
}
