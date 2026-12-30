using System.Buffers;

namespace SpawnDev.ILGPU
{
    /// <summary>
    /// A text that is being written, in an array from the pool (5.4.101). A shader's text can have hundreds of kilobytes. A copy of it for
    /// each step that changes it is a large object each time, and the browser's runtime frees those only when it collects everything.
    /// </summary>
    internal sealed class PooledText : IDisposable
    {
        char[] _chars;
        int _length;

        /// <summary>An empty text with room for so many characters. It grows when it needs more.</summary>
        public PooledText(int capacity) => _chars = ArrayPool<char>.Shared.Rent(Math.Max(capacity, 16));

        /// <summary>How many characters are written.</summary>
        public int Length => _length;

        /// <summary>What is written so far. Not to be kept: the next Append can move it.</summary>
        public Span<char> Span => _chars.AsSpan(0, _length);

        public PooledText Append(ReadOnlySpan<char> text)
        {
            if (_chars.Length - _length < text.Length) Grow(text.Length);
            text.CopyTo(_chars.AsSpan(_length));
            _length += text.Length;
            return this;
        }

        public PooledText Append(char c)
        {
            if (_length == _chars.Length) Grow(1);
            _chars[_length++] = c;
            return this;
        }

        void Grow(int more)
        {
            var larger = ArrayPool<char>.Shared.Rent(Math.Max(_length + more, _chars.Length * 2));
            Span.CopyTo(larger);
            ArrayPool<char>.Shared.Return(_chars);
            _chars = larger;
        }

        /// <summary>Leaves only the first characters.</summary>
        public void Truncate(int length) => _length = Math.Min(_length, length);

        /// <summary>Replaces every occurrence, as string.Replace does, in place. The replacement has to be shorter.</summary>
        public void Shorten(string what, string by)
        {
            if (by.Length >= what.Length) throw new ArgumentException("the replacement has to be shorter", nameof(by));
            var all = Span;
            int from = 0, to = 0;
            for (int at; (at = ShaderText.IndexOf(all[from..], what)) >= 0; from += at + what.Length)
            {
                if (from != to) all.Slice(from, at).CopyTo(all[to..]);
                by.CopyTo(all[(to + at)..]);
                to += at + by.Length;
            }
            if (from == 0) return;
            all[from..].CopyTo(all[to..]);
            _length = to + all.Length - from;
        }

        public override string ToString() => new(_chars, 0, _length);

        public void Dispose()
        {
            if (_chars.Length > 0) ArrayPool<char>.Shared.Return(_chars);
            _chars = [];
            _length = 0;
        }
    }
}
