using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.WebGPU.Backend;
using SpawnDev.SpawnJS;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnDev.ILGPU.WebGPU;

/// <summary>
/// A captured plan that can stop on the device and go on where it stopped, without the host waiting in between.
/// </summary>
/// <remarks>
/// For work that depends on something only the host can bring, and rarely needs it: a mixture-of-experts model whose experts are not all on the
/// device, for example. Some dispatches of the plan are ROUTERS. A router looks whether everything is there. If not, it writes a number other
/// than -1 into the step word, and nothing behind it changes anything any more. The host reads the word, brings what is missing, sets the word
/// back to -1 and calls <see cref="ReplayFromAsync"/> with that router, which runs a second time: it must give the same results then.
/// <para>
/// How to: call <see cref="WebGPUAccelerator.EnableStoppablePlansAsync"/> before the kernels are loaded, capture a plan, and note
/// <see cref="WebGPUDispatchPlan.DispatchCount"/> before each router is launched: that is its entry. Then
/// <see cref="WebGPUDispatchPlan.MakeStoppableAsync"/>. Offsets changed with <see cref="WebGPUDispatchPlan.PatchCopyDstOffsetsAsync"/>, groups changed with
/// <see cref="WebGPUDispatchPlan.PatchGroupsAsync"/> and scalars
/// changed with <see cref="WebGPUDispatchPlan.PatchScalarInt"/> count here too. The plan has to stay alive.
/// </para>
/// <para>Designed and first built by Lore for SpawnDev.ILGPU.ML.</para>
/// </remarks>
public sealed class WebGPUStoppablePlan : IDisposable
{
    private readonly WebGPUAccelerator _accelerator;
    private readonly WebGPUDispatchPlan _plan;
    private readonly SpawnJSObject _stoppable;
    private readonly int[] _routers;
    private bool _disposed;

    internal WebGPUStoppablePlan(WebGPUAccelerator accelerator, WebGPUDispatchPlan plan, SpawnJSObject stoppable, int[] routers)
    {
        _accelerator = accelerator;
        _plan = plan;
        _stoppable = stoppable;
        _routers = routers;
    }

    /// <summary>The entries of the routers in the plan, ascending.</summary>
    public IReadOnlyList<int> Routers => _routers;

    /// <summary>
    /// Submits the plan from an entry on: 0, or the router it stopped at. Returns the number of entries. Like
    /// <see cref="WebGPUDispatchPlan.ReplayAsync"/> it does not wait for the device; read the step word to learn whether it ran to the end.
    /// </summary>
    /// <param name="entry">0, or one of <see cref="Routers"/>.</param>
    public Task<int> ReplayFromAsync(int entry)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _plan.ThrowIfUnusable();
        // Behind the first router a program that is skipped cannot be made up for, so only a router is a place to go on from.
        if (entry != 0 && System.Array.BinarySearch(_routers, entry) < 0)
            throw new ArgumentOutOfRangeException(nameof(entry), entry, "A stoppable plan starts at entry 0 or at one of its routers.");
        _accelerator.FlushPendingCommands();      // work launched before this call comes first, as in ReplayAsync
        return Task.FromResult(SpawnJSRuntime.Instance.Call<SpawnJSObject, int, int, int>(
            "ilgpuWebGPUPlan.replayStoppable", _stoppable, entry, WebGPUBackend.MaxReplayPassesPerSubmit));
    }

    /// <summary>Releases the stoppable form. The plan it was made of stays.</summary>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        try { SpawnJSRuntime.Instance.CallVoid("ilgpuWebGPUPlan.releaseStoppable", _stoppable); } catch { }
        _stoppable.Dispose();
    }
}
