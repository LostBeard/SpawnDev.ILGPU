using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Velocity;
using SpawnDev.SpawnJS.Cryptography;
using SpawnDev.ILGPU.Demo.Shared.UnitTests;

/// <summary>
/// The scalar variant of the Velocity backend (two lanes per warp, no SIMD vectors): the fallback device type of <see cref="VelocityTests"/>. It is
/// not registered in the default lane list (see Program.cs): it runs the same tests through a second set of operations.
/// </summary>
public class VelocityScalar2Tests : BackendTestBase
{
    public VelocityScalar2Tests(IPortableCrypto crypto, SpawnDev.WebTorrent.WebTorrentClient webTorrentClient) : base(crypto, webTorrentClient) { }
    protected override string BackendName => "VelocityScalar2";

    protected override Task<(Context context, Accelerator accelerator)> CreateAcceleratorAsync()
    {
        var context = Context.Create(builder => builder
            .Velocity(VelocityDeviceType.Scalar2)
            .EnableAlgorithms());
        var accelerator = (VelocityAccelerator)context.GetVelocityDevice(0).CreateAccelerator(context);
        // Every launch runs the vectorized code: by default a launch of up to 64 threads, and some wider ones, run the kernel's own IL, and a fault in
        // the vectorized code stays hidden there. VelocityTests keeps the default.
        accelerator.HostLaunchMaxThreads = 0;
        accelerator.AdaptiveHostLaunches = false;
        return Task.FromResult<(Context, Accelerator)>((context, accelerator));
    }
}
