// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: NodeNames.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.IR;
using System.Collections.Generic;
using System.Text;

namespace ILGPU.Backends
{
    /// <summary>
    /// Numbers in the names of generated source code that do not depend on what else has
    /// been compiled. Nodes are numbered through the whole process, so a name with the id
    /// of a node differs from run to run, and a store of built programs (the driver's own
    /// as well) does not find the kernel again.
    /// </summary>
    internal static class NodeNames
    {
        /// <summary>
        /// Stands in front of the number of a node in a name until the source is complete.
        /// </summary>
        private const char Marker = '\u0001';

        /// <summary>
        /// Returns the part of a name that makes it unique in its source.
        /// <see cref="Number"/> has to be called at the end. A digit must not follow it.
        /// </summary>
        /// <param name="id">The id of the named node.</param>
        /// <returns>The unique part of the name.</returns>
        public static string GetSuffix(NodeId id) => Marker + id.ToString();

        /// <summary>
        /// Numbers the names of a complete source in the order they appear in.
        /// </summary>
        /// <param name="source">The complete source.</param>
        /// <returns>The final source.</returns>
        public static string Number(string source)
        {
            int marker = source.IndexOf(Marker);
            if (marker < 0)
                return source;

            var numbers = new Dictionary<long, int>();
            var result = new StringBuilder(source.Length);
            int position = 0;
            for (; marker >= 0; marker = source.IndexOf(Marker, position))
            {
                result.Append(source, position, marker - position);
                position = marker + 1;
                long id = 0;
                for (; position < source.Length && char.IsAsciiDigit(source[position]); ++position)
                    id = id * 10 + (source[position] - '0');
                if (!numbers.TryGetValue(id, out int number))
                    numbers.Add(id, number = numbers.Count);
                result.Append(number);
            }
            return result.Append(source, position, source.Length - position).ToString();
        }
    }
}
