using System;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    public abstract partial class BackendTestBase
    {
        [MethodImpl(MethodImplOptions.NoInlining)]
        static void AllocateAndDispose(Accelerator accelerator, int count)
        {
            for (int i = 0; i < count; i++) accelerator.Allocate1D<int>(16).Dispose();
        }

        /// <summary>
        /// <see cref="Accelerator.GetLiveChildObjects"/> has every buffer that is in use, and not those that were collected, which
        /// <see cref="Accelerator.NumberChildObjects"/> still counts. SpawnDev.ILGPU.ML asks it whether a decode step still creates objects.
        /// </summary>
        [TestMethod]
        public async Task LiveChildObjects_AreThoseThatExist() => await RunTest(async accelerator =>
        {
            using var first = accelerator.Allocate1D<int>(16);
            using var second = accelerator.Allocate1D<float>(16);
            const int Gone = 200;
            AllocateAndDispose(accelerator, Gone);
            // in single-threaded browser .NET the finalizers run only after control returns to the event loop
            for (int round = 0; round < 3; round++)
            {
                GC.Collect();
                GC.WaitForPendingFinalizers();
                await Task.Delay(50);
            }
            var live = accelerator.GetLiveChildObjects();
            if (live.Count(o => ReferenceEquals(o, first)) != 1 || live.Count(o => ReferenceEquals(o, second)) != 1)
                throw new Exception("a buffer that is in use is not among the live objects, or is there twice");
            int registered = accelerator.NumberChildObjects;
            if (live.Length > registered) throw new Exception($"{live.Length} live objects of {registered} registered ones");
            // Not all of them: the collector may keep the last ones, which a register or the stack still names
            if (registered - live.Length < Gone / 2)
                throw new Exception($"{Gone} buffers were disposed and collected, but only {registered - live.Length} of {registered} registered objects are gone");
        });
    }
}
