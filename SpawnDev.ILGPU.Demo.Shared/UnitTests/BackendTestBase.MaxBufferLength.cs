using System;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using ILGPU.Runtime.OpenCL;
using SpawnDev.ILGPU.Wasm;
using SpawnDev.ILGPU.WebGL;
using SpawnDev.ILGPU.WebGPU;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Accelerator.MaxBufferLengthInBytes + BufferTooLargeException (5.4.66). SpawnGen's LTX-Video at 1024x768x185 asked
    // WebGPU for a 7,679,508,480-byte buffer (Lore, 2026-12-07): Allocate1D returned, and the run failed later with 55
    // validation errors ("Buffer size ... exceeds the max buffer size limit (2147483648)", then every bind group and
    // submit). Callers had no backend-neutral number to tile by, and nothing refused the buffer where it was asked for.
    public abstract partial class BackendTestBase
    {
        /// <summary>The number each backend must report, read independently of the code that sets it.</summary>
        [TestMethod(Timeout = 60000)]
        public async Task MaxBufferLength_IsTheBackendsRealLimit() => await RunTest(async accelerator =>
        {
            long got = accelerator.MaxBufferLengthInBytes;
            long want;
            string source;
            switch (accelerator)
            {
                case WebGPUAccelerator webgpu:
                {
                    using var limits = webgpu.NativeAccelerator.NativeDevice!.Limits;
                    long maxBuffer = limits.MaxBufferSize ?? throw new Exception("the GPUDevice reports no maxBufferSize");
                    long maxBinding = limits.MaxStorageBufferBindingSize ?? throw new Exception("the GPUDevice reports no maxStorageBufferBindingSize");
                    want = Math.Min(maxBuffer, maxBinding) & ~3L;
                    source = $"granted maxBufferSize {maxBuffer}, maxStorageBufferBindingSize {maxBinding}";
                    break;
                }
                case WebGLAccelerator:
                {
                    int maxTexture = ((WebGLILGPUDevice)accelerator.Device).NativeDevice.MaxTextureSize;
                    long side = Math.Min(16384, maxTexture);
                    want = Math.Min(int.MaxValue, side * side * 4);
                    source = $"MAX_TEXTURE_SIZE {maxTexture}";
                    break;
                }
                case WasmAccelerator wasm:
                    want = Math.Min(int.MaxValue, (wasm.MaxLinearMemoryPages - 2) * 65536L);
                    source = $"MaxLinearMemoryPages {wasm.MaxLinearMemoryPages}";
                    break;
                case CudaAccelerator:
                    want = accelerator.MemorySize;
                    source = $"device memory {accelerator.MemorySize}";
                    break;
                case CLAccelerator:
                    // CL_DEVICE_MAX_MEM_ALLOC_SIZE: at least max(1/4 of the global memory, 128 MiB) by the spec, at most all of it
                    if (got <= 0 || got > accelerator.MemorySize || got == long.MaxValue)
                        throw new Exception($"OpenCL: MaxBufferLengthInBytes {got} is not a CL_DEVICE_MAX_MEM_ALLOC_SIZE of a device with {accelerator.MemorySize} bytes");
                    if (got < Math.Min(accelerator.MemorySize / 4, 128L * 1024 * 1024))
                        throw new Exception($"OpenCL: MaxBufferLengthInBytes {got} is under the spec's minimum for {accelerator.MemorySize} bytes of memory");
                    Console.WriteLine($"[MaxBufferLength] OpenCL {accelerator.Name}: {got} bytes of {accelerator.MemorySize}");
                    await Task.CompletedTask;
                    return;
                case { AcceleratorType: AcceleratorType.CPU or AcceleratorType.Velocity }:
                    want = IntPtr.Size == 4 ? int.MaxValue : long.MaxValue;
                    source = $"{IntPtr.Size * 8}-bit process memory";
                    break;
                default:
                    throw new UnsupportedTestException($"{accelerator.AcceleratorType}: no independent source for its buffer limit");
            }
            Console.WriteLine($"[MaxBufferLength] {accelerator.AcceleratorType} {accelerator.Name}: {got} bytes ({source})");
            if (got != want)
                throw new Exception($"{accelerator.AcceleratorType}: MaxBufferLengthInBytes = {got}, expected {want} ({source})");
            await Task.CompletedTask;
        });

        /// <summary>
        /// A buffer over the limit is refused where it is asked for, with both numbers, and nothing is allocated; the
        /// accelerator still allocates afterwards. Where the limit is long.MaxValue (CPU, Velocity) the request is one whose
        /// byte count does not fit a long.
        /// </summary>
        [TestMethod(Timeout = 60000)]
        public async Task MaxBufferLength_OverTheLimitThrowsBeforeAllocating() => await RunTest(async accelerator =>
        {
            long limit = accelerator.MaxBufferLengthInBytes;
            long allocatedBefore = accelerator.AllocatedDeviceBytes;

            void ExpectRefused(string what, long expectedRequest, Action allocate)
            {
                try
                {
                    allocate();
                }
                catch (BufferTooLargeException e)
                {
                    if (e.RequestedBytes != expectedRequest || e.MaxBytes != limit || e.AcceleratorType != accelerator.AcceleratorType)
                        throw new Exception($"{what}: BufferTooLargeException(requested {e.RequestedBytes}, max {e.MaxBytes}, {e.AcceleratorType}), expected (requested {expectedRequest}, max {limit}, {accelerator.AcceleratorType})");
                    if (accelerator.AllocatedDeviceBytes != allocatedBefore)
                        throw new Exception($"{what}: AllocatedDeviceBytes moved from {allocatedBefore} to {accelerator.AllocatedDeviceBytes}: something was allocated");
                    return;
                }
                throw new Exception($"{what}: allocated a buffer past MaxBufferLengthInBytes = {limit} without throwing");
            }

            if (limit == long.MaxValue)
            {
                ExpectRefused("Allocate1D<long>(long.MaxValue / 4)", long.MaxValue, () => accelerator.Allocate1D<long>(long.MaxValue / 4).Dispose());
            }
            else
            {
                long over = limit + 256;
                ExpectRefused($"Allocate1D<byte>({over})", over, () => accelerator.Allocate1D<byte>(over).Dispose());
                long ints = (over + 3) / 4;
                ExpectRefused($"Allocate1D<int>({ints})", ints * 4, () => accelerator.Allocate1D<int>(ints).Dispose());
                ExpectRefused($"AllocateRaw({over}, 1)", over, () => accelerator.AllocateRaw(over, 1).Dispose());
            }

            // still usable
            using var small = accelerator.Allocate1D(new[] { 1, 2, 3, 4 });
            var back = await small.CopyToHostAsync<int>();
            if (back[3] != 4) throw new Exception($"after the refusal a small buffer read back {back[3]}, expected 4");
        });

        static void MaxBufferLengthEndsKernel(Index1D i, ArrayView<byte> data)
        {
            // threads 0-3 write the first 4 bytes, threads 4-7 the last 4: one store site each
            int t = i;
            if (t < 4)
                data[t] = (byte)(t + 11);
            else
                data[data.Length - 8 + t] = (byte)(t + 21);
        }

        /// <summary>
        /// A buffer of exactly the limit is allocated, BOUND to a kernel that writes its first and last bytes, and read
        /// back: the limit is one a kernel can use, not only one createBuffer accepts (WebGPU: maxStorageBufferBindingSize,
        /// Wasm: the linear memory). Runs alone at the end of a PMT run (DeviceExclusive: up to 2 GiB of device memory).
        /// </summary>
        [TestMethod(Timeout = 300000)]
        public async Task MaxBufferLength_AtTheLimitAllocatesAndBinds_DeviceExclusive() => await RunTest(async accelerator =>
        {
            long limit = accelerator.MaxBufferLengthInBytes;
            if (limit == long.MaxValue)
                throw new UnsupportedTestException($"{accelerator.AcceleratorType}: no per-buffer limit (process memory)");
            if (accelerator.TryGetFreeMemory(out long free) && free < limit)
                throw new UnsupportedTestException($"{accelerator.AcceleratorType}: the limit is {limit} bytes and {free} are free (on CUDA the limit is the device's whole memory)");

            using var buffer = accelerator.Allocate1D<byte>(limit);
            if (buffer.LengthInBytes != limit)
                throw new Exception($"a buffer of the limit has {buffer.LengthInBytes} bytes, expected {limit}");
            var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>>(MaxBufferLengthEndsKernel);
            kernel(8, buffer.View);
            // The 64-bit SubView: the buffer can have more than int.MaxValue elements (OpenCL on an RTX 4070: 3,219,521,536 bytes), and
            // ILGPU's 32-bit SubView / indexer overloads Trace.Assert (FailFast) on such a view even for an int-range sub view.
            var head = await buffer.View.SubView(0L, 8L).CopyToHostAsync<byte, Stride1D.Dense>();
            var tail = await buffer.View.SubView(limit - 8, 8L).CopyToHostAsync<byte, Stride1D.Dense>();
            for (int k = 0; k < 4; k++)
            {
                if (head[k] != k + 11) throw new Exception($"byte {k} of the {limit}-byte buffer = {head[k]}, expected {k + 11}");
                if (head[k + 4] != 0) throw new Exception($"byte {k + 4} = {head[k + 4]}, expected 0 (nothing wrote it)");
                if (tail[k] != 0) throw new Exception($"byte {limit - 8 + k} = {tail[k]}, expected 0 (nothing wrote it)");
                if (tail[k + 4] != k + 25) throw new Exception($"byte {limit - 4 + k} of the {limit}-byte buffer = {tail[k + 4]}, expected {k + 25}");
            }
            Console.WriteLine($"[MaxBufferLength] {accelerator.AcceleratorType}: a {limit}-byte buffer allocated, bound and read back");
        });
    }
}
