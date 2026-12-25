// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: CLFaultHandlerScope.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using System;
using System.Runtime.InteropServices;

namespace ILGPU.Runtime.OpenCL
{
    /// <summary>
    /// Keeps .NET's signal handlers over a call into an OpenCL driver on Linux.
    /// </summary>
    /// <remarks>
    /// WORKAROUND: .NET turns the signals of a null access and of an integer division by
    /// zero into exceptions. Intel's driver for processors (2026.22.12) installs the crash
    /// handlers of its compiler for the whole process when an accelerator is created, and
    /// leaves them there: from then on such an exception ended the program, even one that
    /// the program catches.
    /// </remarks>
    internal unsafe ref struct CLFaultHandlerScope
    {
        #region Constants

        /// <summary>
        /// SIGILL, SIGTRAP, SIGABRT, SIGBUS, SIGFPE and SIGSEGV on Linux.
        /// </summary>
        private static ReadOnlySpan<byte> Signals => new byte[] { 4, 5, 6, 7, 8, 11 };

        private const int NumSignals = 6;

        /// <summary>
        /// Room for one struct sigaction, which has 152 bytes in 64-bit programs. It is
        /// only passed back, never looked into behind its first field, the handler.
        /// </summary>
        private const int ActionSize = 256;

        #endregion

        #region Static

        [DefaultDllImportSearchPaths(DllImportSearchPath.SafeDirectories)]
        [DllImport("libc", EntryPoint = "sigaction", ExactSpelling = true)]
        private static extern int SetSignalAction(
            int signal,
            byte* action,
            byte* oldAction);

        /// <summary>
        /// True on Linux, if its C library is found by this name.
        /// </summary>
        private static readonly bool IsSupported = CanAskForHandlers();

        private static bool CanAskForHandlers()
        {
            if (!OperatingSystem.IsLinux())
                return false;
            try
            {
                byte* current = stackalloc byte[ActionSize];
                return SetSignalAction(Signals[0], null, current) == 0;
            }
            catch (Exception e) when (
                e is DllNotFoundException || e is EntryPointNotFoundException)
            {
                return false;
            }
        }

        #endregion

        #region Instance

        private fixed byte actions[NumSignals * ActionSize];
        private fixed bool isKnown[NumSignals];

        /// <summary>
        /// Remembers the current handlers.
        /// </summary>
        public CLFaultHandlerScope()
        {
            if (!IsSupported)
                return;
            fixed (byte* saved = actions)
            {
                for (int i = 0; i < NumSignals; ++i)
                {
                    isKnown[i] = SetSignalAction(
                        Signals[i],
                        null,
                        saved + i * ActionSize) == 0;
                }
            }
        }

        #endregion

        #region IDisposable

        /// <summary>
        /// Puts the handlers back which the driver has replaced.
        /// </summary>
        public void Dispose()
        {
            if (!IsSupported)
                return;
            byte* current = stackalloc byte[ActionSize];
            fixed (byte* saved = actions)
            {
                for (int i = 0; i < NumSignals; ++i)
                {
                    byte* before = saved + i * ActionSize;
                    if (isKnown[i] &&
                        SetSignalAction(Signals[i], null, current) == 0 &&
                        *(IntPtr*)current != *(IntPtr*)before)
                    {
                        _ = SetSignalAction(Signals[i], before, null);
                    }
                }
            }
        }

        #endregion
    }
}
