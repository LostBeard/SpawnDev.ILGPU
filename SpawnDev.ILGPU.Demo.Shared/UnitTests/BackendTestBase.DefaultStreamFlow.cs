using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Accelerator.WithDefaultStream counts for the flow that opened it. It was replaced for the whole accelerator until 5.4.102: while a chat model
    // recorded its step, a voice on the same accelerator launched into the stream that records.
    public abstract partial class BackendTestBase
    {
        [TestMethod]
        public async Task WithDefaultStream_CountsForTheFlowThatOpenedIt() => await RunTest(async accelerator =>
        {
            var usual = accelerator.DefaultStream;
            using var one = accelerator.CreateStream();
            using var two = accelerator.CreateStream();
            string Name(AcceleratorStream stream) => stream == usual ? "usual" : stream == one ? "one" : stream == two ? "two" : "another";
            void Check(string where, AcceleratorStream want)
            {
                if (accelerator.DefaultStream != want) throw new Exception($"{where}: the default stream is '{Name(accelerator.DefaultStream)}', expected '{Name(want)}'");
            }
            TaskCompletionSource Signal() => new(TaskCreationOptions.RunContinuationsAsynchronously);
            TaskCompletionSource opened = Signal(), looked = Signal(), lookedInside = Signal(), closed = Signal();

            async Task Beside()     // started before the scope: another flow
            {
                await opened.Task;
                Check("another flow, during the scope", usual);
                using (accelerator.WithDefaultStream(two)) { await Task.Yield(); Check("another flow, in its own scope", two); }
                Check("another flow, behind its own scope", usual);
                looked.SetResult();
                await closed.Task;
                Check("another flow, behind the scope", usual);
            }
            async Task Inside(AcceleratorStream want)     // started from the scope, goes on when it is over
            {
                await Task.Yield();
                Check("a flow started from the scope", want);
                lookedInside.SetResult();
                await closed.Task;
                Check("a flow started from the scope, which is over", usual);
                using (accelerator.WithDefaultStream(two)) Check("its own scope afterwards", two);
                Check("behind its own scope", usual);
            }
            var beside = Beside();
            Task inside;
            var outer = accelerator.WithDefaultStream(one);
            try
            {
                Check("in the scope", one);
                await Task.Yield();
                Check("in the scope, behind an await", one);
                opened.SetResult();
                await Task.WhenAny(looked.Task, beside);
                Check("in the scope, while another flow had one", one);
                inside = Inside(one);
                using (accelerator.WithDefaultStream(two))
                {
                    Check("a scope in the scope", two);
                    await Task.Yield();
                    Check("a scope in the scope, behind an await", two);
                }
                Check("behind the inner scope", one);
                await Task.WhenAny(lookedInside.Task, inside);
            }
            finally { outer.Dispose(); closed.SetResult(); }
            Check("behind the scope", usual);
            outer.Dispose();
            Check("closed twice", usual);
            await beside;
            await inside;
            default(Accelerator.DefaultStreamScope).Dispose();

            // and the launches follow it
            using var data = accelerator.Allocate1D<int>(100);
            data.MemSetToZero();
            await accelerator.SynchronizeAsync();
            var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(DefaultStreamFlowKernel);
            using (accelerator.WithDefaultStream(one)) { kernel(100, data.View); await one.SynchronizeAsync(); }
            kernel(100, data.View);
            await accelerator.SynchronizeAsync();
            var got = await data.CopyToHostAsync<int>();
            for (int i = 0; i < got.Length; i++) if (got[i] != 2 * (i + 1)) throw new Exception($"element {i} = {got[i]}, expected {2 * (i + 1)}");
        });

        static void DefaultStreamFlowKernel(Index1D i, ArrayView<int> data) => data[i] += i + 1;
    }
}
