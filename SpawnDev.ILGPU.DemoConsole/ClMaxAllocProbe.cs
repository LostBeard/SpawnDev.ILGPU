using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.OpenCL;

/// <summary>
/// `cl-max-alloc-probe`: does this OpenCL driver enforce CL_DEVICE_MAX_MEM_ALLOC_SIZE? Accelerator.MaxBufferLengthInBytes (5.4.66)
/// refuses a larger buffer on OpenCL; if the driver allocates AND uses larger buffers, that refusal would take away buffers that
/// worked. Creates CLMemoryBuffer directly (past AllocateRaw's check) at the limit, limit + 64 MiB and 2 x limit (when that fits the
/// device memory), writes the first and last byte with a kernel (a driver may create the buffer lazily) and reads them back.
/// </summary>
static class ClMaxAllocProbe
{
    static void EndsKernel(Index1D i, ArrayView<byte> data)
    {
        int t = i;
        if (t == 0) data[0] = 7;
        else data[data.Length - 1] = 9;
    }

    public static async Task<int> Run(string[] args)
    {
        using var context = Context.Create(b => b.OpenCL());
        foreach (var device in context.GetCLDevices())
        {
            using var acc = (CLAccelerator)device.CreateAccelerator(context);
            long limit = acc.MaxBufferLengthInBytes;
            Console.WriteLine($"[cl-max-alloc] {acc.Name} ({device.Vendor}): CL_DEVICE_MAX_MEM_ALLOC_SIZE {limit} ({limit >> 20} MiB), global memory {acc.MemorySize} ({acc.MemorySize >> 20} MiB)");
            var kernel = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>>(EndsKernel);
            foreach (long size in new[] { limit, limit + (64L << 20), 2 * limit })
            {
                if (size > acc.MemorySize - (256L << 20))
                {
                    Console.WriteLine($"[cl-max-alloc]   {size} bytes: skipped (over the device memory less 256 MiB)");
                    continue;
                }
                try
                {
                    using var buffer = new CLMemoryBuffer(acc, size, 1);
                    var view = buffer.AsArrayView<byte>(0, size);
                    kernel(2, view);
                    acc.Synchronize();
                    var head = new byte[1];
                    var tail = new byte[1];
                    view.SubView(0, 1).CopyToCPU(head);
                    view.SubView(size - 1, 1).CopyToCPU(tail);
                    bool ok = head[0] == 7 && tail[0] == 9;
                    Console.WriteLine($"[cl-max-alloc]   {size} bytes ({size >> 20} MiB): created, kernel ran, read back first={head[0]} last={tail[0]} -> {(ok ? "WORKS" : "WRONG DATA")}");
                }
                catch (Exception e)
                {
                    Console.WriteLine($"[cl-max-alloc]   {size} bytes ({size >> 20} MiB): FAILED {e.GetType().Name}: {e.Message}");
                }
            }
        }
        await Task.CompletedTask;
        return 0;
    }
}
