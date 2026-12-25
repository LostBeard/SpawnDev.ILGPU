// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: HostCheck.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using System;
using System.Diagnostics.CodeAnalysis;
using System.Runtime.CompilerServices;

namespace ILGPU
{
    /// <summary>
    /// Checks for code that runs on the host and in kernels: an exception on the host, a
    /// debug assertion (<see cref="Context.Builder.Assertions()"/>) in a kernel.
    /// </summary>
    /// <remarks>
    /// <see cref="System.Diagnostics.Trace.Assert(bool, string)"/> is the same in a kernel,
    /// but .NET ends the process on the host when it fails, in release builds, too.
    /// </remarks>
    public static class HostCheck
    {
        /// <summary>Checks an argument.</summary>
        /// <param name="condition">True, if it is valid.</param>
        /// <param name="message">What is wrong otherwise.</param>
        /// <exception cref="ArgumentOutOfRangeException">The condition is false.</exception>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static void Assert([DoesNotReturnIf(false)] bool condition, string message)
        {
            if (!condition)
                ThrowArgument(message);
        }

        /// <summary>Checks the index of an element.</summary>
        /// <param name="condition">True, if it is valid.</param>
        /// <param name="message">What is wrong otherwise.</param>
        /// <exception cref="IndexOutOfRangeException">The condition is false.</exception>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static void AssertIndex(
            [DoesNotReturnIf(false)] bool condition,
            string message)
        {
            if (!condition)
                ThrowIndex(message);
        }

        /// <summary>Checks that a number fits into its target type.</summary>
        /// <param name="condition">True, if it does.</param>
        /// <param name="message">What is wrong otherwise.</param>
        /// <exception cref="OverflowException">The condition is false.</exception>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static void AssertRange(
            [DoesNotReturnIf(false)] bool condition,
            string message)
        {
            if (!condition)
                ThrowRange(message);
        }

        /// <summary>Checks that an operation is possible.</summary>
        /// <param name="condition">True, if it is.</param>
        /// <param name="message">What is wrong otherwise.</param>
        /// <exception cref="InvalidOperationException">The condition is false.</exception>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static void AssertOperation(
            [DoesNotReturnIf(false)] bool condition,
            string message)
        {
            if (!condition)
                ThrowOperation(message);
        }

        // Not inlined: the checks are in the indexers of all views

        [DoesNotReturn]
        private static void ThrowArgument(string message) =>
            throw new ArgumentOutOfRangeException(null, message);

        [DoesNotReturn]
        private static void ThrowIndex(string message) =>
            throw new IndexOutOfRangeException(message);

        [DoesNotReturn]
        private static void ThrowRange(string message) =>
            throw new OverflowException(message);

        [DoesNotReturn]
        private static void ThrowOperation(string message) =>
            throw new InvalidOperationException(message);
    }
}
