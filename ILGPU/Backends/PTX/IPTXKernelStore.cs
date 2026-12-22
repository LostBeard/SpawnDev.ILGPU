// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: IPTXKernelStore.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Backends.EntryPoints;
using ILGPU.Runtime;

namespace ILGPU.Backends.PTX
{
    /// <summary>
    /// A finished PTX kernel: all a <see cref="PTXBackend"/> needs to hand it to an
    /// accelerator without running the compiler.
    /// </summary>
    public readonly struct PTXStoredKernel
    {
        /// <summary>
        /// Constructs a new stored kernel.
        /// </summary>
        /// <param name="ptxAssembly">The final PTX assembly code.</param>
        /// <param name="sharedMemory">
        /// The shared memory the kernel uses (the launcher needs it).
        /// </param>
        public PTXStoredKernel(
            string ptxAssembly,
            SharedMemorySpecification sharedMemory)
        {
            PTXAssembly = ptxAssembly;
            SharedMemory = sharedMemory;
        }

        /// <summary>
        /// Returns the final PTX assembly code.
        /// </summary>
        public string PTXAssembly { get; }

        /// <summary>
        /// Returns the shared memory the kernel uses.
        /// </summary>
        public SharedMemorySpecification SharedMemory { get; }
    }

    /// <summary>
    /// Keeps finished PTX kernels between two runs of a program (see
    /// <see cref="PTXBackend.KernelStore"/>).
    /// </summary>
    /// <remarks>
    /// The store alone decides whether a kernel it holds is still the one the compiler
    /// would generate: the kernel's code, the code it calls, the context's settings, the
    /// registered intrinsics and the device all take part. Both methods are called from
    /// several threads at once and must not throw.
    /// </remarks>
    public interface IPTXKernelStore
    {
        /// <summary>
        /// Tries to find a finished kernel.
        /// </summary>
        /// <param name="backend">The backend that needs the kernel.</param>
        /// <param name="entry">The entry point.</param>
        /// <param name="specialization">The kernel specialization.</param>
        /// <param name="kernel">The finished kernel (if any).</param>
        /// <returns>True, if the kernel can be used as it is.</returns>
        bool TryLoad(
            PTXBackend backend,
            in EntryPointDescription entry,
            in KernelSpecialization specialization,
            out PTXStoredKernel kernel);

        /// <summary>
        /// Offers a kernel the backend has just compiled.
        /// </summary>
        /// <param name="backend">The backend that compiled the kernel.</param>
        /// <param name="entry">The entry point.</param>
        /// <param name="specialization">The kernel specialization.</param>
        /// <param name="kernel">The finished kernel.</param>
        void Save(
            PTXBackend backend,
            in EntryPointDescription entry,
            in KernelSpecialization specialization,
            in PTXStoredKernel kernel);
    }
}
