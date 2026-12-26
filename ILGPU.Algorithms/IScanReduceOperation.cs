// ---------------------------------------------------------------------------------------
//                                   ILGPU Algorithms
//                        Copyright (c) 2019-2021 ILGPU Project
//                                    www.ilgpu.net
//
// File: IScanReduceOperation.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

namespace ILGPU.Algorithms.ScanReduceOperations
{
    /// <summary>
    /// Implements a scan or a reduction operation.
    /// </summary>
    /// <typeparam name="T">The underlying type of the scan operation.</typeparam>
    public interface IScanReduceOperation<T>
        where T : struct
    {
        /// <summary>
        /// Returns the name that OpenCL's functions for groups have for this operation:
        /// add, min or max. They are used in place of <see cref="Apply(T, T)"/> on devices
        /// that have them. Empty: OpenCL has no such operation, and
        /// <see cref="Apply(T, T)"/> is called, as on all other accelerators.
        /// </summary>
        string CLCommand { get; }

        /// <summary>
        /// Returns the identity value (the neutral element of the operation), such that
        /// Apply(Apply(Identity, left), right) == Apply(left, right).
        /// </summary>
        T Identity { get; }

        /// <summary>
        /// Applies the current operation.
        /// </summary>
        /// <param name="first">The first operand.</param>
        /// <param name="second">The second operand.</param>
        /// <returns>The result of the operation.</returns>
        T Apply(T first, T second);

        /// <summary>
        /// Performs an atomic operation of the form target =
        /// AtomicUpdate(target.Value, value).
        /// </summary>
        /// <param name="target">The target address to update.</param>
        /// <param name="value">The value.</param>
        void AtomicApply(ref T target, T value);
    }

    /// <summary>
    /// Holds the left and the right boundary of a scan operation.
    /// </summary>
    /// <remarks>
    /// They are meant for <c>ExclusiveScanNextIteration</c> and
    /// <c>InclusiveScanNextIteration</c> of the <see cref="GroupExtensions"/>, which
    /// continue a scan with the next elements of a group. The right boundary of an
    /// exclusive scan alone depends on the accelerator: some hold the last value of the
    /// scan in it, others the result with the element of the last thread. Use
    /// <c>AllReduce</c> for the sum of a group.
    /// </remarks>
    /// <typeparam name="T">The element type.</typeparam>
    public readonly struct ScanBoundaries<T>
        where T : struct
    {
        #region Instance

        /// <summary>
        /// Constructs a new scan-boundaries instance.
        /// </summary>
        /// <param name="leftBoundary">The left boundary.</param>
        /// <param name="rightBoundary">The right boundary.</param>
        public ScanBoundaries(T leftBoundary, T rightBoundary)
        {
            LeftBoundary = leftBoundary;
            RightBoundary = rightBoundary;
        }

        #endregion

        #region Properties

        /// <summary>
        /// The left boundary: the value of the first thread of the group.
        /// </summary>
        public T LeftBoundary { get; }

        /// <summary>
        /// The right boundary. After an inclusive scan it is the result of the scan of all
        /// values. After an exclusive scan it is what
        /// <see cref="GroupExtensions.ExclusiveScanNextIteration{T, TScanOperation}(T, T, T)"/>
        /// takes, with or without the value of the last thread, depending on the backend: use
        /// <see cref="GroupExtensions.ExclusiveScanWithTotal{T, TScanOperation}(T, out T)"/>
        /// for the result of all values.
        /// </summary>
        public T RightBoundary { get; }

        #endregion

        #region Object

        /// <summary>
        /// Returns the string representation of these boundary values.
        /// </summary>
        /// <returns>The string representation of these boundary values.</returns>
        public override string ToString() =>
            $"[{LeftBoundary}, {RightBoundary}]";

        #endregion
    }
}
