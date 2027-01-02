using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using SpawnDev.SpawnJS.Cryptography;
using SpawnDev.ILGPU;
using SpawnDev.ILGPU.Demo.Shared.UnitTests;
using SpawnDev.UnitTesting;

// Buffers that grow where they are (CudaGrowingBuffer1D). NVIDIA's documentation does not say whether a kernel, a copy or a fill may run over the border of two pieces, nor what becomes of
// kernels and recorded graphs when the end is mapped or taken away meanwhile: these tests do.
public partial class CudaTests
{
    static void GrowAddKernel(Index1D i, ArrayView<int> data, int amount) => data[i] += amount;
    static void GrowSlowKernel(Index1D i, ArrayView<int> data, int steps) { int v = data[i] + i; for (int k = 0; k < steps; k++) v = v * 1664525 + 1013904223; data[i] = v; }

    const int GrowPiece = 2 << 20;     // 2 MB, the granularity of every card so far

    static CudaGrowingBuffer1D<int> Growing(Accelerator accelerator, long pieces, long mapped, long pieceBytes = GrowPiece)
    {
        if (!accelerator.SupportsGrowingBuffers()) throw new UnsupportedTestException("no CUDA virtual memory management");
        return ((CudaAccelerator)accelerator).AllocateGrowing1D<int>(pieces * GrowPiece / 4, mapped * GrowPiece / 4, pieceBytes);
    }

    [TestMethod]
    public async Task GrowingBuffer_KernelsCopiesAndFills_RunOverTheBorders() => await RunTest(async accelerator =>
    {
        const int piece = GrowPiece / 4;
        using var data = Growing(accelerator, 1000, 1);
        var address = data.NativePtr;
        data.Grow(3L * piece);
        if (data.NativePtr != address || data.MappedLength != 3L * piece || data.Length != 1000L * piece) throw new Exception($"{data.MappedLength} of {data.Length} elements are there");
        var want = new int[2 * piece];
        for (int i = 0; i < want.Length; i++) want[i] = i * 7 + 3;
        var view = data.View.SubView(piece / 2, want.Length);     // parts of all three pieces
        view.CopyFromCPU(want);
        void Check(string what, Func<int, int> of)
        {
            var got = new int[want.Length]; view.CopyToCPU(got);
            for (int i = 0; i < got.Length; i++) if (got[i] != of(i)) throw new Exception($"{what}: element {i} = {got[i]}, expected {of(i)}");
        }
        Check("a copy", i => want[i]);
        accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, int>(GrowAddKernel)(want.Length, view, 5);
        Check("a kernel", i => want[i] + 5);
        using (var other = accelerator.Allocate1D<int>(want.Length)) { other.View.CopyFrom(view); view.MemSetToZero(); Check("a fill", i => 0); view.CopyFrom(other.View); }
        Check("copies on the device", i => want[i] + 5);
        await Task.CompletedTask;
    });

    [TestMethod]
    public async Task GrowingBuffer_CountsWhatItHolds_AndKeepsTheRest() => await RunTest(async accelerator =>
    {
        const int piece = GrowPiece / 4;
        long before = accelerator.AllocatedDeviceBytes;
        var data = Growing(accelerator, 1000, 0);
        void Holds(string when, long pieces)
        {
            long counted = accelerator.AllocatedDeviceBytes - before;
            if (data.HeldBytes != pieces * GrowPiece || counted != data.HeldBytes) throw new Exception($"{when}: {data.HeldBytes} bytes, counted {counted}, expected {pieces * GrowPiece}");
        }
        Holds("made with nothing", 0);
        data.Grow(1); Holds("one element", 1);
        data.Grow(4L * piece); Holds("four pieces", 4);
        data.Grow(2L * piece); Holds("grown to less", 4);
        data.View.SubView(0, 4L * piece).MemSet(7);
        if (data.Shrink(piece + 1) != 2L * GrowPiece) throw new Exception("not two pieces given back"); Holds("shrunk", 2);
        if (data.Shrink(2L * piece) != 0) throw new Exception("something given back"); Holds("nothing to give back", 2);
        data.Grow(3L * piece); Holds("grown again", 3);
        if (data.View.SubView(0, 2L * piece).AsContiguous().GetAsArray().Any(v => v != 0x07070707)) throw new Exception("what stayed has changed");

        // more than any card has: an error, and the buffer is as it was. One piece, so that the test does not fill the card first.
        using (var large = Growing(accelerator, 64L << 9, 1, 64L << 30))
        {
            bool refused = false;
            try { large.Grow(large.Length); } catch (CudaException) { refused = true; }
            if (!refused || large.HeldBytes != GrowPiece) throw new Exception($"64 GB: refused {refused}, {large.HeldBytes} bytes");
            large.View.SubView(0L, (long)piece).MemSetToZero();
        }
        // what reaches further than the memory is told, before the card gives up the context
        void Refused(string what, Action action)
        {
            try { action(); } catch (ArgumentOutOfRangeException) { return; }
            throw new Exception($"{what} behind the end was not refused");
        }
        Refused("a fill", () => data.View.MemSetToZero());
        Refused("a copy to it", () => data.View.SubView(3L * piece - 1, 2).CopyFromCPU(new int[2]));
        Refused("a copy from it", () => data.View.SubView(3L * piece, 1).CopyToCPU(new int[1]));
        Refused("growing", () => data.Grow(data.Length + 1));
        data.Dispose();
        if (accelerator.AllocatedDeviceBytes != before) throw new Exception($"{accelerator.AllocatedDeviceBytes - before} bytes are still counted");
        await Task.CompletedTask;
    });

    [TestMethod]
    public async Task GrowingBuffer_ChangesBesideKernelsAndGraphs() => await RunTest(async accelerator =>
    {
        const int piece = GrowPiece / 4, rounds = 20;
        using var data = Growing(accelerator, 1000, 1);
        var slow = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, int>(GrowSlowKernel);
        var begin = data.View.SubView(0, piece).AsContiguous();
        begin.MemSetToZero(); slow(piece, begin, 20000); var want = begin.GetAsArray();
        for (int round = 0; round < rounds; round++)
        {
            begin.MemSetToZero();
            slow(piece, begin, 20000); accelerator.DefaultStream.Flush();
            data.Grow((2L + round % 5) * piece);                                       // beside the kernel
            data.View.SubView(piece, piece).MemSetToZero();
            if (round % 2 == 1) data.Shrink(piece);                                    // has to wait for it
            if (!begin.GetAsArray().AsSpan().SequenceEqual(want)) throw new Exception($"round {round}: a kernel's result is wrong");
        }
        if (!CudaStream.SupportsGraphCapture) return;
        using var stream = (CudaStream)accelerator.CreateStream();
        var add = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<int>, int>(GrowAddKernel);
        begin.MemSetToZero(stream); add(stream, piece, begin, 1); stream.Synchronize();
        stream.BeginCapture(CudaStreamCaptureMode.ThreadLocal);
        add(stream, piece, begin, 1);
        bool refused = false;
        try { data.Grow(data.Length); } catch (InvalidOperationException) { refused = true; }
        Exception? other = null; var thread = new Thread(() => { try { data.Grow(8L * piece); } catch (Exception e) { other = e; } });      // another thread may, as with any buffer. No await: this thread has to end the recording
        thread.Start(); thread.Join(); if (other != null) throw new Exception($"another thread could not grow a buffer during the recording: {other.Message}", other);
        using var graph = stream.EndCapture();
        if (!refused) throw new Exception("the recording thread could grow a buffer");
        using var exec = graph.Instantiate();
        exec.Launch(stream); data.Grow(16L * piece); exec.Launch(stream); stream.Synchronize(); data.Shrink(piece); exec.Launch(stream); stream.Synchronize();
        var got = begin.GetAsArray();
        for (int i = 0; i < got.Length; i++) if (got[i] != 4) throw new Exception($"the recorded graph: element {i} = {got[i]}, expected 4");
        await Task.CompletedTask;
    });
}
