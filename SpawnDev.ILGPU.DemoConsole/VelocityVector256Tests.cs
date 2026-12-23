using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Velocity;
using SpawnDev.SpawnJS.Cryptography;
using SpawnDev.ILGPU.Demo.Shared.UnitTests;

/// <summary>
/// The Velocity backend with 256-bit vectors: a wider device type of <see cref="VelocityTests"/>, and since 5.4.23 the device
/// AllAccelerators registers where the hardware runs 256-bit vectors (VelocityContextExtensions.PreferredDeviceType).
/// </summary>
public class VelocityVector256Tests : BackendTestBase
{
    public VelocityVector256Tests(IPortableCrypto crypto, SpawnDev.WebTorrent.WebTorrentClient webTorrentClient) : base(crypto, webTorrentClient) { }
    protected override string BackendName => "VelocityVector256";

    protected override Task<(Context context, Accelerator accelerator)> CreateAcceleratorAsync()
    {
        var context = Context.Create(builder => builder
            .Velocity(VelocityDeviceType.Vector256)
            .EnableAlgorithms());
        var accelerator = (VelocityAccelerator)context.GetVelocityDevice(0).CreateAccelerator(context);
        // Every launch runs the vectorized code: by default a launch of up to 64 threads, and some wider ones, run the kernel's own IL, and a fault in
        // the vectorized code stays hidden there. VelocityTests keeps the default.
        accelerator.HostLaunchMaxThreads = 0;
        accelerator.AdaptiveHostLaunches = false;
        return Task.FromResult<(Context, Accelerator)>((context, accelerator));
    }
}
