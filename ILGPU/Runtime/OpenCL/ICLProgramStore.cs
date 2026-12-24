// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: ICLProgramStore.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using System;

namespace ILGPU.Runtime.OpenCL
{
    /// <summary>
    /// Keeps the programs an OpenCL driver has built between two runs of a program (see
    /// <see cref="CLKernel.ProgramStore"/>).
    /// </summary>
    /// <remarks>
    /// A binary belongs to the source and the options it was built from, and to the device
    /// and the version of its driver. Both methods are called from several threads at once
    /// and must not throw.
    /// </remarks>
    public interface ICLProgramStore
    {
        /// <summary>
        /// Tries to find the binary of a program.
        /// </summary>
        /// <param name="device">The device the program is for.</param>
        /// <param name="source">The complete OpenCL C source.</param>
        /// <param name="options">The build options.</param>
        /// <returns>The binary, or null.</returns>
        byte[]? TryLoad(CLDevice device, string source, string options);

        /// <summary>
        /// Offers a program the driver has just built from its source.
        /// </summary>
        /// <param name="device">The device the program is for.</param>
        /// <param name="source">The complete OpenCL C source.</param>
        /// <param name="options">The build options.</param>
        /// <param name="binary">The binary.</param>
        /// <param name="buildTime">How long the driver took.</param>
        /// <param name="wasRefused">
        /// True, if the driver did not take the binary <see cref="TryLoad"/> returned.
        /// </param>
        void Save(
            CLDevice device,
            string source,
            string options,
            byte[] binary,
            TimeSpan buildTime,
            bool wasRefused);
    }
}
