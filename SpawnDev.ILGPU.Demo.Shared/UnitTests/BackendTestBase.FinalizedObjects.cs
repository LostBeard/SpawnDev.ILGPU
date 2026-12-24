using System;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Threading;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Objects that are collected without having been disposed: on CUDA and OpenCL their finalizers must neither wait for the accelerator nor
    // call into the driver. On a GeForce 940MX cuModuleUnload never came back on the finalizer thread, which held the
    // accelerator's lock, and nothing on the device went on (Worf, BrainSpawn, 2026-12-24).
    public abstract partial class BackendTestBase
    {
        [MethodImpl(MethodImplOptions.NoInlining)]
        static void AbandonBuffersAndAStream(Accelerator accelerator, int buffers, int bytes)
        {
            for (int i = 0; i < buffers; i++) accelerator.Allocate1D<byte>(bytes).MemSetToZero();
            accelerator.CreateStream();
        }

        protected static void CollectAndFinalize(string what)
        {
            for (int round = 0; round < 3; round++)
            {
                GC.Collect();
                if (!Task.Run(GC.WaitForPendingFinalizers).Wait(5000)) throw new Exception($"{what}: a finalizer does not end within 5 s");
            }
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        static void AbandonAPageLock(Accelerator accelerator, IntPtr memory, int bytes) => accelerator.CreatePageLockFromPinned<byte>(memory, bytes);

        // The memory of an abandoned page lock goes to somebody else, who locks it again: the driver refuses a second lock.
        [TestMethod]
        public async Task FinalizedObjects_AnAbandonedPageLockIsReleasedBeforeTheNext() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL))
                throw new UnsupportedTestException("Page locks call into a driver on CUDA and OpenCL only");
            const int bytes = 1 << 22;
            await accelerator.SynchronizeAsync();
            var expected = new byte[bytes];
            for (int i = 0; i < bytes; i++) expected[i] = (byte)(i * 13 + (i >> 9));
            using var buffer = accelerator.Allocate1D<byte>(bytes);
            var memory = System.Runtime.InteropServices.Marshal.AllocHGlobal(bytes);
            try
            {
                System.Runtime.InteropServices.Marshal.Copy(expected, 0, memory, bytes);
                AbandonAPageLock(accelerator, memory, bytes);
                CollectAndFinalize("a page lock");
                if (accelerator.NumberFinalizedObjects < 1) throw new Exception("the page lock was not collected");
                using (var again = accelerator.CreatePageLockFromPinned<byte>(memory, bytes))
                {
                    if (accelerator.NumberFinalizedObjects != 0) throw new Exception("the abandoned page lock is still there");
                    buffer.View.CopyFromPageLockedAsync(again);
                    await accelerator.SynchronizeAsync();
                }
                var got = await buffer.CopyToHostAsync<byte>();
                for (int i = 0; i < bytes; i++)
                    if (got[i] != expected[i]) throw new Exception($"byte {i} = {got[i]}, expected {expected[i]}");
            }
            finally { System.Runtime.InteropServices.Marshal.FreeHGlobal(memory); }
        });

        [TestMethod]
        public async Task FinalizedObjects_AreReleasedByWhoUsesTheAccelerator() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL))
                throw new UnsupportedTestException("Releases call into a driver on CUDA and OpenCL only");
            const int buffers = 5, bytes = 1 << 20;
            await accelerator.SynchronizeAsync();
            long before = accelerator.AllocatedDeviceBytes;
            AbandonBuffersAndAStream(accelerator, buffers, bytes);

            // another thread is busy in the accelerator meanwhile
            var root = typeof(Accelerator).GetField("syncRoot", BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(accelerator)!;
            using ManualResetEventSlim held = new(), release = new();
            var busy = new Thread(() => { lock (root) { held.Set(); release.Wait(); } }) { IsBackground = true };
            busy.Start();
            held.Wait();
            try { CollectAndFinalize("the accelerator is busy"); }
            finally { release.Set(); busy.Join(); }

            int waiting = accelerator.NumberFinalizedObjects;
            if (waiting < buffers + 1) throw new Exception($"{waiting} objects wait for their release, expected {buffers} buffers and a stream at least");
            if (accelerator.AllocatedDeviceBytes < before + (long)buffers * bytes) throw new Exception("the memory of the buffers does not count any more, but it was not released yet");

            using var next = accelerator.Allocate1D<byte>(16);
            if (accelerator.AllocatedDeviceBytes != before + 16) throw new Exception($"after the next allocation {accelerator.AllocatedDeviceBytes - before} bytes are allocated, expected 16");
            if (accelerator.NumberFinalizedObjects < 1) throw new Exception("the stream was released by an allocation, not by a synchronization");

            accelerator.DefaultStream.Synchronize();
            if (accelerator.NumberFinalizedObjects != 0) throw new Exception($"{accelerator.NumberFinalizedObjects} objects are left after a synchronization of a stream");
            AbandonBuffersAndAStream(accelerator, buffers, bytes);
            CollectAndFinalize("nothing is busy");
            accelerator.Synchronize();
            if (accelerator.NumberFinalizedObjects != 0) throw new Exception($"{accelerator.NumberFinalizedObjects} objects are left after a synchronization of the accelerator");
            if (accelerator.AllocatedDeviceBytes != before + 16) throw new Exception($"{accelerator.AllocatedDeviceBytes - before} bytes are allocated at the end, expected 16");

            // and what still waits when the accelerator is disposed goes with it (the end of this test)
            AbandonBuffersAndAStream(accelerator, buffers, bytes);
            CollectAndFinalize("before the accelerator is disposed");
        });
    }
}
