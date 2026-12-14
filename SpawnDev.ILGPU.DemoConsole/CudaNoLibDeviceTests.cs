using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using SpawnDev.SpawnJS.Cryptography;
using SpawnDev.UnitTesting;
using SpawnDev.ILGPU.Demo.Shared.UnitTests;

/// <summary>
/// The shared backend suite on CUDA WITHOUT the CUDA toolkit's LibDevice: what every machine with only the NVIDIA driver
/// runs (most of them). The ILGPU 5.4.75 gate on NV1080 (driver only, RTX 2060) failed math tests that pass on a machine
/// with the toolkit: log2 / sin / cos fell back to lg2.approx / sin.approx / cos.approx, and f64 log to ILGPU.Algorithms.
/// This lane runs that configuration on every machine, so it is tested wherever the gate runs.
/// </summary>
public class CudaNoLibDeviceTests : BackendTestBase
{
    public CudaNoLibDeviceTests(IPortableCrypto crypto, SpawnDev.WebTorrent.WebTorrentClient webTorrentClient) : base(crypto, webTorrentClient) { }
    protected override string BackendName => "CUDA (no LibDevice)";

    protected override Task<(Context context, Accelerator accelerator)> CreateAcceleratorAsync()
    {
        // LibDevice("", "") turns LibDevice off even where the toolkit is installed
        var context = Context.Create(builder => builder.Cuda().LibDevice("", "").EnableAlgorithms());
        var cudaDevices = context.GetCudaDevices();
        if (cudaDevices.Count == 0)
        {
            context.Dispose();
            throw new UnsupportedTestException("No CUDA devices found");
        }
        var accelerator = cudaDevices[0].CreateAccelerator(context);
        return Task.FromResult<(Context, Accelerator)>((context, accelerator));
    }
}
