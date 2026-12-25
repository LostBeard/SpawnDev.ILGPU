// ---------------------------------------------------------------------------------------
//                                   ILGPU Algorithms
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: EmptyViews.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Runtime;
using System;

namespace ILGPU.Algorithms
{
    /// <summary>
    /// How the algorithms treat views without elements (SpawnDev 5.4.99).
    /// </summary>
    static class EmptyViews
    {
        /// <summary>
        /// Returns true if the view has no elements, so that an algorithm has nothing to do.
        /// <see cref="IArrayView.IsValid"/> is false for such a view, too, and for one
        /// without a buffer, like that of a disposed buffer: this is a mistake and throws.
        /// </summary>
        public static bool IsEmpty<TView>(this TView view, string name)
            where TView : struct, IArrayView =>
            view.Buffer is null
            ? throw new ArgumentNullException(name)
            : view.Length < 1;
    }
}
