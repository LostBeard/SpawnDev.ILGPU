using SpawnDev.ILGPU.WebGL.Backend;
using SpawnDev.ILGPU.WebGPU.Backend;
using System.Runtime.CompilerServices;
using System.Text;

namespace SpawnDev.ILGPU
{
    /// <summary>
    /// A line of a shader, given as an interpolated string: <c>AppendLine($"{target} = {value};")</c> (5.4.101). The compiler hands over the
    /// parts one after the other, and they are collected behind each other in the generator's <c>Line</c>, without a string for the line.
    /// They reach the shader only when the line is complete: a part can write lines of its own, and those stand before this one.
    /// </summary>
    [InterpolatedStringHandler]
    internal readonly ref struct LineText
    {
        readonly PooledText _text;
        readonly int _start;

        public LineText(int literalLength, int formattedCount, PooledText text)
        {
            _text = text;
            _start = text.Length;
        }

        public LineText(int literalLength, int formattedCount, WGSLCodeGenerator generator) : this(literalLength, formattedCount, generator.Line) { }

        public LineText(int literalLength, int formattedCount, GLSLCodeGenerator generator) : this(literalLength, formattedCount, generator.Line) { }

        public void AppendLiteral(string text) => _text.Append(text);

        public void AppendFormatted(string? text) => _text.Append(text);

        public void AppendFormatted(ReadOnlySpan<char> text) => _text.Append(text);

        public void AppendFormatted<T>(T value) => _text.Append(value?.ToString());

        public void AppendFormatted<T>(T value, string? format) =>
            _text.Append(value is IFormattable number ? number.ToString(format, null) : value?.ToString());

        /// <summary>Appends the line and its end, and takes it out of the text it was collected in.</summary>
        public void AppendTo(StringBuilder builder)
        {
            builder.Append(_text.Span[_start..]).AppendLine();
            _text.Truncate(_start);
        }
    }
}
