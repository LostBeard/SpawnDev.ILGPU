using System;
using System.Collections.Generic;
using System.Linq;
using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.OpenCL;

namespace SpawnDev.ILGPU;

/// <summary>
/// Declarative set of backend capabilities a consumer requires from an accelerator.
///
/// Wire up per-property flags based on what your kernels actually need (atomics for
/// sub-word writes, shared memory for tiled reductions, native f64 for numerics where
/// Dekker emulation is too slow, etc.). Pass an instance into
/// <see cref="AcceleratorRequirementsExtensions.EnumerateCompatibleDevices"/> or
/// <see cref="AcceleratorRequirementsExtensions.CreatePreferredAccelerator"/> and
/// backends that don't satisfy the full required set are filtered out deterministically.
///
/// Motivation: the 6-backend matrix (see <c>SpawnDev.ILGPU/CLAUDE.md</c>) is non-uniform.
/// WebGL has no atomics / shared memory / barriers; WebGPU + WebGL have no native f64/i64.
/// Consumers that silently land on an unsupported backend get subtly-wrong output (e.g.
/// SpawnDev.Codecs VP9 iDCT 4x4 kernel on WebGL: compiles, runs, returns garbage bytes
/// because sub-word writes go through atomic RMW). Making requirements explicit catches
/// this at selection time instead of after a debugging session.
///
/// This class is the SELECTION gate. The complementary kernel-compile guard - an
/// <c>UnsupportedKernelFeatureException</c> thrown when a user pins directly to an incapable
/// backend despite this mechanism - is shipped for the WebGL atomics
/// (<c>GenericAtomic</c>/<c>AtomicCAS</c>), in-kernel group/warp Scan/Reduce, and (5.4.63) shared memory,
/// <c>Group.Barrier</c> and <c>Group.Broadcast</c> in a launch with more than one thread per group (refused at
/// launch). WebGL stores go to their computed address since 5.4.7 (see <see cref="RequiresScatterStores"/>); the
/// one store shape it cannot capture, one store site writing several elements in one thread, fails the dispatch.
/// For requirements without a guard, a consumer that pins to a backend not meeting its own requirements surfaces
/// the mismatch downstream via wrong output or <c>CapabilityNotSupportedException</c> depending on the path.
/// </summary>
public sealed class AcceleratorRequirements
{
    /// <summary>
    /// Kernel uses <c>Atomic.*</c> operations (Add, CompareExchange, Min, Max, etc.) OR
    /// writes to sub-word views (<c>ArrayView&lt;byte&gt;</c>, <c>ArrayView&lt;short&gt;</c>,
    /// etc.) where the codegen synthesises atomic RMW. True rules out WebGL.
    /// </summary>
    public bool RequiresAtomics { get; init; }

    /// <summary>
    /// Kernel uses <c>SharedMemory.Allocate</c> / <c>SharedMemory.GetDynamic</c>.
    /// True rules out WebGL.
    /// </summary>
    public bool RequiresSharedMemory { get; init; }

    /// <summary>
    /// Kernel uses <c>Group.Barrier</c>. True rules out WebGL.
    /// </summary>
    public bool RequiresBarriers { get; init; }

    /// <summary>
    /// Kernel uses Float16 (<c>ILGPU.Half</c>). Every backend supports this (native or
    /// emulated) per the f16-emulation-plan; set to true as documentation rather than
    /// a filter. Use <see cref="RequiresFloat16Native"/> to rule out emulated paths.
    /// </summary>
    public bool RequiresFloat16 { get; init; }

    /// <summary>
    /// Kernel must run on NATIVE Float16 hardware. Rules out backends where Float16 is
    /// emulated: WebGL (always emulated), Wasm (always emulated), WebGPU adapters without the
    /// <c>shader-f16</c> feature (or with <c>WebGPUBackend.ForceEmulatedF16</c> set), OpenCL devices
    /// without <c>cl_khr_fp16</c>. Leaves CPU / CUDA and native-capable WebGPU / OpenCL.
    /// </summary>
    public bool RequiresFloat16Native { get; init; }

    /// <summary>
    /// Kernel uses BFloat16 (<c>ILGPU.BFloat16</c>, "brain float"). Every backend supports it -
    /// always emulated (top-16-bits-of-fp32 + round-to-nearest-even). The conversion is portable
    /// bit-manipulation on every backend including CUDA (4.13.0+ uses basic integer ops, NOT the
    /// sm_80+ native <c>cvt.*.bf16</c>, so bf16 runs on pre-Ampere cards too). There is no
    /// native-vs-emulated split, so this is a no-op documentation filter like
    /// <see cref="RequiresFloat16"/> - it never rules out a backend.
    /// </summary>
    public bool RequiresBFloat16 { get; init; }

    /// <summary>
    /// Kernel uses the 8-bit float <c>ILGPU.Float8E4M3</c> (E4M3FN: 1/4/3, bias 7, no Inf, saturates
    /// to +-448 - the FP8 forward/inference format). Every backend supports it - always emulated
    /// (1-byte storage, f32-register compute, portable conversion on every backend incl. CUDA). Like
    /// <see cref="RequiresBFloat16"/> this is a no-op documentation filter - it never rules out a backend.
    /// </summary>
    public bool RequiresFloat8E4M3 { get; init; }

    /// <summary>
    /// Kernel uses the 8-bit float <c>ILGPU.Float8E5M2</c> (1/5/2, bias 15, IEEE Inf/NaN - the FP8
    /// backward/gradient format). Every backend supports it - always emulated (1-byte storage,
    /// f32-register compute, portable conversion on every backend incl. CUDA). Like
    /// <see cref="RequiresBFloat16"/> this is a no-op documentation filter - it never rules out a backend.
    /// </summary>
    public bool RequiresFloat8E5M2 { get; init; }

    /// <summary>
    /// Kernel uses the 4-bit float <c>ILGPU.Float4E2M1</c> (E2M1FN: 1/2/1, bias 1, no Inf/NaN, 16 finite
    /// codes {0,.5,1,1.5,2,3,4,6}, saturates to +-6 - the NVFP4/MXFP4 element format). Every backend can
    /// LOAD it - always emulated, TRUE packed 4-bit storage (<c>[PackedBits(4)]</c>, 2 nibbles/byte,
    /// f32-register compute, portable conversion on every backend incl. CUDA). Like <see cref="RequiresBFloat16"/>
    /// this is a no-op documentation filter for the TYPE - it never rules out a backend. To gate the
    /// in-kernel packed STORE (fail-loud on CPU + WebGL), use <see cref="RequiresPacked4Store"/>.
    /// </summary>
    public bool RequiresFloat4E2M1 { get; init; }

    /// <summary>
    /// Kernel uses the packed 4-bit signed integer <c>ILGPU.QInt4</c> (-8..7, <c>[PackedBits(4)]</c>,
    /// 2 nibbles/byte). Every backend can LOAD it; like <see cref="RequiresFloat4E2M1"/> this is a no-op
    /// documentation filter for the TYPE. Gate the in-kernel packed STORE with <see cref="RequiresPacked4Store"/>.
    /// </summary>
    public bool RequiresQInt4 { get; init; }

    /// <summary>
    /// Kernel uses the packed 4-bit unsigned integer <c>ILGPU.QUInt4</c> (0..15, <c>[PackedBits(4)]</c>,
    /// 2 nibbles/byte). Every backend can LOAD it; like <see cref="RequiresFloat4E2M1"/> this is a no-op
    /// documentation filter for the TYPE. Gate the in-kernel packed STORE with <see cref="RequiresPacked4Store"/>.
    /// </summary>
    public bool RequiresQUInt4 { get; init; }

    /// <summary>
    /// Kernel STORES into a packed 4-bit view (<c>ArrayView&lt;Float4E2M1&gt;</c> / <c>QInt4</c> / <c>QUInt4</c>),
    /// or radix-sorts one. Writing a 4-bit nibble is a read-modify-write of the enclosing 32-bit word, which
    /// requires an atomic word RMW - so it is supported on CUDA, OpenCL, WebGPU, and Wasm, but is FAIL-LOUD on
    /// WebGL (no atomics) and CPU (the managed reference indexer cannot address a sub-byte element). Set this
    /// to filter CPU + WebGL out at selection time, instead of relying on the compile-time fail-loud throw.
    /// (LOAD-only kernels do not need this - decode is read-only and works on all 6 backends.)
    /// </summary>
    public bool RequiresPacked4Store { get; init; }

    /// <summary>
    /// Kernel uses Float64 (<c>double</c>). True is compatible with every backend - WebGPU
    /// and WebGL run Float64 through Dekker emulation (see <c>CLAUDE.md</c>). Use
    /// <see cref="RequiresFloat64Native"/> to rule out emulated paths when the performance
    /// hit is unacceptable or exact IEEE 754 semantics matter.
    /// </summary>
    public bool RequiresFloat64 { get; init; }

    /// <summary>
    /// Kernel must run on NATIVE Float64 hardware. Rules out WebGPU and WebGL (emulated
    /// via Dekker). Leaves CPU / CUDA / OpenCL / Wasm.
    /// </summary>
    public bool RequiresFloat64Native { get; init; }

    /// <summary>
    /// Kernel requires strict IEEE 754 double-precision arithmetic.
    ///
    /// Distinct from <see cref="RequiresFloat64Native"/>: every backend can satisfy strict
    /// f64, just not all at the same speed.
    ///   - CPU / CUDA / OpenCL / Wasm: strict f64 is native; accepted unchanged.
    ///   - WebGPU / WebGL: strict f64 uses <see cref="F64EmulationMode.Ieee"/> (binary64 in integer arithmetic,
    ///     every operation bit-identical to .NET). The default <see cref="F64EmulationMode.Dekker"/> (~48-53 bit
    ///     mantissa) and <see cref="F64EmulationMode.Ozaki"/> (~96 bits between operations, rounded only on stores)
    ///     do not give .NET's per-operation results.
    ///
    /// <para>Selection accepts every backend except an OpenCL device without fp64. When
    /// <c>CreatePreferredAcceleratorAsync(requirements)</c> picks WebGPU or WebGL it creates the accelerator with
    /// <c>F64Emulation = Ieee</c>. The synchronous
    /// <see cref="AcceleratorRequirementsExtensions.CreatePreferredAccelerator"/> does not configure the
    /// browser backends. An existing <c>WebGPUAccelerator</c> / <c>WebGLAccelerator</c> can switch with its
    /// <c>F64Mode</c> property (affects kernels compiled afterwards). P2P dispatch carries the requested
    /// mode in <c>KernelDispatchRequest.F64Mode</c>.</para>
    ///
    /// <para>This is a CORRECTNESS CONTRACT, not a preference. A consumer that sets this
    /// flag and dispatches to a Dekker backend gets silently-wrong numbers. Setting the
    /// flag tells the runtime to refuse such backends rather than ship wrong precision.</para>
    /// </summary>
    public bool RequiresFloat64Strict { get; init; }

    /// <summary>
    /// Kernel uses Int64 (<c>long</c>). True is compatible with every backend (emulated
    /// on WebGPU/WebGL). Use <see cref="RequiresInt64Native"/> for no-emulation.
    /// </summary>
    public bool RequiresInt64 { get; init; }

    /// <summary>
    /// Kernel must run on NATIVE Int64 hardware. Rules out WebGPU and WebGL (emulated).
    /// </summary>
    public bool RequiresInt64Native { get; init; }

    /// <summary>
    /// Kernel uses 64-bit atomic operations (<c>Atomic.Add(ref long, long)</c> etc.).
    /// Rules out WebGL (no atomics at all) and OpenCL devices without the
    /// <c>cl_khr_int64_base_atomics</c> + <c>cl_khr_int64_extended_atomics</c> extensions.
    /// </summary>
    public bool RequiresInt64Atomics { get; init; }

    /// <summary>
    /// Kernel uses <c>Warp.Shuffle</c> / <c>Group.Broadcast</c> or other subgroup (warp) primitives.
    /// Rules out WebGL, WebGPU adapters without the <c>subgroups</c> feature, and OpenCL devices without the
    /// Khronos/Intel subgroup extensions. CUDA always passes. Wasm (emulated warps, <c>WarpSize</c> 8) and CPU
    /// (simulated warps) pass: they produce the same results, without hardware warp speed.
    /// </summary>
    public bool RequiresSubGroups { get; init; }

    /// <summary>
    /// Kernel calls <c>Warp.Shuffle</c> / <c>ShuffleDown</c> / <c>ShuffleUp</c> / <c>ShuffleXor</c>. Stricter than
    /// <see cref="RequiresSubGroups"/> on OpenCL: subgroups without the shuffle extensions (<c>cl_khr_subgroup_shuffle</c>,
    /// or Intel's <c>cl_intel_subgroups</c>) cannot compile a shuffle - NVIDIA's OpenCL is one. Rules out WebGL and WebGPU
    /// adapters without <c>subgroups</c>. CUDA, CPU and Wasm (emulated warps) pass. Combine with
    /// <see cref="RequiredWarpSize"/> when the kernel's lane arithmetic assumes a width (a 32-lane xor reduction).
    /// </summary>
    public bool RequiresWarpShuffle { get; init; }

    /// <summary>
    /// The device's warp / subgroup size must be exactly this (0 = any). CUDA reports 32; Wasm emulates 8; WebGPU and
    /// OpenCL report what the adapter / device does (AMD is often 64, Intel 8-32, and 0 when the device does not say).
    /// </summary>
    public int RequiredWarpSize { get; init; }

    /// <summary>
    /// The kernel shuffles within aligned groups of this many lanes (0 = no such need): its lane is its thread index
    /// modulo this (e.g. <c>tid &amp; 31</c>, or 32-thread groups), its <c>ShuffleXor</c> offsets stay below it, and it never
    /// reads <c>Warp.WarpSize</c> / <c>Warp.LaneIdx</c>. That holds on any device whose every subgroup is a whole multiple of
    /// this many lanes (a power of two): a 32-lane xor reduction runs on a 32-wide NVIDIA warp and on a 64-wide AMD wave
    /// alike, which <see cref="RequiredWarpSize"/> (the warp is EXACTLY that wide) rejects. Implies
    /// <see cref="RequiresWarpShuffle"/>'s shuffle support, without its fixed-width condition on WebGPU.
    /// </summary>
    public int RequiresWarpShuffleLanes { get; init; }

    /// <summary>
    /// Kernel has a store SITE (one store instruction) that writes several different elements of an output buffer in
    /// one thread, e.g. a store inside a per-thread loop over elements (an FWHT butterfly pass, a per-thread fill
    /// loop). True rules out WebGL.
    ///
    /// <para>WebGL writes through transform feedback, which captures one value per store site per thread. Since 5.4.7
    /// each site's computed element address is captured with it (a base and constant per output, a stored-site mask)
    /// and the readback writes the value there, so on WebGL these all work: stores at computed indices
    /// (<c>buf[b + i0] = x; buf[b + i1] = y;</c>, <c>dst[perm[i]] = src[i]</c>), several store sites per thread,
    /// conditional stores (a site not taken leaves its element unchanged), and a thread reading back its own store.
    /// What it cannot capture fails loudly: a site that stores two different elements in one thread fails the
    /// dispatch with an error naming the output; an element outside the view fails the dispatch; a kernel whose
    /// store sites need more transform feedback components than the device has is refused at load
    /// (<c>UnsupportedKernelFeatureException</c>). Several threads storing the same element: the highest thread
    /// wins, a race as on every GPU backend. Every other backend (WebGPU, Wasm, CUDA, OpenCL, CPU) supports
    /// arbitrary in-kernel stores.</para>
    ///
    /// <para>Note: WebGL CAN still scatter at the HOST/algorithm layer via the render-to-texture
    /// path (<c>WebGLAccelerator.Scatter</c> / <c>IScatterProvider</c>, used by RadixSort) - this
    /// flag is specifically about IN-KERNEL stores a consumer writes in their own kernel body.</para>
    /// </summary>
    public bool RequiresScatterStores { get; init; }

    /// <summary>
    /// No requirements - every backend passes. Equivalent to <c>new AcceleratorRequirements()</c>.
    /// </summary>
    public static AcceleratorRequirements None { get; } = new();
}

/// <summary>
/// Extension methods that bridge <see cref="AcceleratorRequirements"/> into the ILGPU
/// device enumeration + accelerator creation paths.
/// </summary>
public static class AcceleratorRequirementsExtensions
{
    /// <summary>
    /// Returns every device on the context whose backend satisfies the given requirements,
    /// in the context's native device order (unchanged from <see cref="Context.Devices"/>).
    /// Never throws - callers that need a single pick call
    /// <see cref="CreatePreferredAccelerator"/> instead.
    /// </summary>
    public static IReadOnlyList<Device> EnumerateCompatibleDevices(
        this Context context, AcceleratorRequirements requirements)
    {
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(requirements);
        return context.Devices.Where(d => d.Satisfies(requirements)).ToList();
    }

    /// <summary>
    /// Create an accelerator on the best compatible device, ranked by
    /// <see cref="DevicePreference.OrderByPreference"/> (CUDA, then discrete OpenCL GPUs,
    /// then integrated OpenCL GPUs, then other OpenCL devices, then CPU).
    /// Throws <see cref="NotSupportedException"/> when no backend satisfies the
    /// requirements - the caller's kernel genuinely can't run on this host.
    /// </summary>
    public static Accelerator CreatePreferredAccelerator(
        this Context context, AcceleratorRequirements requirements)
    {
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(requirements);
        var compatible = context.EnumerateCompatibleDevices(requirements);
        if (compatible.Count == 0)
        {
            throw new NotSupportedException(
                $"No compatible accelerator found for requirements: {requirements.Describe()}. " +
                $"Available devices: {string.Join(", ", context.Devices.Select(d => d.AcceleratorType))}.");
        }
        var preferred = compatible.OrderByPreference()[0];
        return preferred.CreateAccelerator(context);
    }

    /// <summary>
    /// True when the device's backend supports every capability flag set on the
    /// requirements instance. Lookup is constant-time per flag.
    /// </summary>
    public static bool Satisfies(this Device device, AcceleratorRequirements requirements)
    {
        ArgumentNullException.ThrowIfNull(device);
        ArgumentNullException.ThrowIfNull(requirements);
        var backend = device.AcceleratorType;

        if (requirements.RequiresAtomics && !HasAtomics(backend)) return false;
        if (requirements.RequiresSharedMemory && !HasSharedMemory(backend)) return false;
        if (requirements.RequiresBarriers && !HasBarriers(backend)) return false;
        if (requirements.RequiresFloat16 && !HasFloat16(device)) return false;
        if (requirements.RequiresFloat16Native && !HasFloat16Native(device)) return false;
        if (requirements.RequiresBFloat16 && !HasBFloat16(device)) return false;
        if (requirements.RequiresFloat8E4M3 && !HasFloat8(device)) return false;
        if (requirements.RequiresFloat8E5M2 && !HasFloat8(device)) return false;
        if (requirements.RequiresFloat4E2M1 && !HasFloat4(device)) return false;
        if (requirements.RequiresQInt4 && !HasFloat4(device)) return false;
        if (requirements.RequiresQUInt4 && !HasFloat4(device)) return false;
        if (requirements.RequiresPacked4Store && !HasPacked4Store(backend)) return false;
        if (requirements.RequiresFloat64 && !HasFloat64(device)) return false;
        if (requirements.RequiresFloat64Native && !HasFloat64Native(device)) return false;
        if (requirements.RequiresFloat64Strict && !HasFloat64Strict(device)) return false;
        if (requirements.RequiresInt64 && !HasInt64(backend)) return false;
        if (requirements.RequiresInt64Native && !HasInt64Native(backend)) return false;
        if (requirements.RequiresInt64Atomics && !HasInt64Atomics(device)) return false;
        if (requirements.RequiresSubGroups && !HasSubGroups(device)) return false;
        if (requirements.RequiresWarpShuffle && !HasWarpShuffle(device)) return false;
        if (requirements.RequiredWarpSize > 0 && device.WarpSize != requirements.RequiredWarpSize) return false;
        if (requirements.RequiresWarpShuffleLanes > 0 && !HasWarpShuffleLanes(device, requirements.RequiresWarpShuffleLanes)) return false;
        if (requirements.RequiresScatterStores && !HasScatterStores(backend)) return false;
        return true;
    }

    /// <summary>
    /// True when kernels on <paramref name="device"/> can call <c>Warp.Shuffle</c> with lanes really exchanging values
    /// across a fixed warp of <see cref="Device.WarpSize"/> lanes (WebGL's shuffle is the identity of a 1-lane warp, and
    /// a WebGPU accelerator without subgroups emulates a warp as the whole workgroup: both false) (and, with <paramref name="warpSize"/>
    /// &gt; 0, the warp is exactly that wide): <see cref="AcceleratorRequirements.RequiresWarpShuffle"/> +
    /// <see cref="AcceleratorRequirements.RequiredWarpSize"/>, without a backend type check in the consumer.
    /// </summary>
    public static bool SupportsWarpShuffle(this Device device, int warpSize = 0) =>
        device.Satisfies(new AcceleratorRequirements { RequiresWarpShuffle = true, RequiredWarpSize = warpSize });

    /// <inheritdoc cref="SupportsWarpShuffle(Device, int)"/>
    public static bool SupportsWarpShuffle(this Accelerator accelerator, int warpSize = 0)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        if (warpSize > 0 && accelerator.WarpSize != warpSize) return false;
        // A WebGPU accelerator created without the subgroups feature emulates a "warp" as the whole workgroup
        // (Warp.WarpSize = workgroup_size.x in the kernel), so there is no fixed width to promise.
        if (accelerator is WebGPU.WebGPUAccelerator webGpu && !webGpu.Backend.HasSubgroups) return false;
        return accelerator.Device.Satisfies(new AcceleratorRequirements { RequiresWarpShuffle = true });
    }

    /// <summary>
    /// True when kernels on <paramref name="device"/> can shuffle within aligned groups of <paramref name="lanes"/> lanes
    /// (<see cref="AcceleratorRequirements.RequiresWarpShuffleLanes"/>): every subgroup the device runs is a whole multiple
    /// of <paramref name="lanes"/> wide (a power of two). A 32-lane xor reduction in 32-thread groups, or over
    /// <c>tid &amp; 31</c>, never reading <c>Warp.WarpSize</c>, needs this and not an exactly-32-wide warp: it runs on a
    /// 64-wide AMD wave too. (SpawnDev.ILGPU.ML gated such kernels on SupportsWarpShuffle(acc, 32); when 5.4.56 made a
    /// 64-wide RX 590 report WarpSize 64, its 512-wide VAE attention fell to a far slower kernel and the device hung.)
    /// </summary>
    public static bool SupportsWarpShuffleLanes(this Device device, int lanes) =>
        device.Satisfies(new AcceleratorRequirements { RequiresWarpShuffleLanes = lanes });

    /// <inheritdoc cref="SupportsWarpShuffleLanes(Device, int)"/>
    public static bool SupportsWarpShuffleLanes(this Accelerator accelerator, int lanes)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        // a WebGPU accelerator without the subgroups feature emulates a warp as the whole workgroup: no lanes to promise
        if (accelerator is WebGPU.WebGPUAccelerator webGpu && !webGpu.Backend.HasSubgroups) return false;
        return accelerator.Device.SupportsWarpShuffleLanes(lanes);
    }

    // ──────────────────────────────────────────────────────────────────────────
    // Backend capability matrix. Per-feature logic lives here so the CLAUDE.md
    // table and this file stay aligned in one place. All methods are pure + cheap.

    private static bool HasAtomics(AcceleratorType backend) => backend switch
    {
        AcceleratorType.WebGL => false,
        _ => true,
    };

    private static bool HasSharedMemory(AcceleratorType backend) => backend switch
    {
        AcceleratorType.WebGL => false,
        _ => true,
    };

    private static bool HasBarriers(AcceleratorType backend) => backend switch
    {
        AcceleratorType.WebGL => false,
        _ => true,
    };

    // In-kernel scatter / multi-element-per-thread output stores. WebGL Transform-Feedback
    // captures one output record per vertex at the thread's own slot, so a kernel that writes
    // a computed output index or more than one element per thread is structurally unsupported
    // (the WebGL codegen throws UnsupportedKernelFeatureException for it). Every other backend
    // supports arbitrary in-kernel stores.
    private static bool HasScatterStores(AcceleratorType backend) => backend switch
    {
        AcceleratorType.WebGL => false,
        _ => true,
    };

    // In-kernel STORE into a packed 4-bit view (Float4E2M1/QInt4/QUInt4) or a packed-4-bit radix sort.
    // Writing one nibble is a read-modify-write of the enclosing u32 word, needing an atomic word RMW.
    // WebGL has no atomics; the CPU backend runs the literal managed reference indexer, which cannot
    // address a sub-byte element. Both fail-loud at compile time - this gate filters them at selection.
    // CUDA/OpenCL/WebGPU/Wasm do the atomic word RMW. (LOAD is read-only and works on all 6 backends.)
    private static bool HasPacked4Store(AcceleratorType backend) => backend switch
    {
        AcceleratorType.WebGL => false,
        AcceleratorType.CPU => false,
        _ => true,
    };

    private static bool HasFloat16(Device device)
        => device.Capabilities?.Float16 ?? true; // every shipped backend supports Float16 via emulation

    // Every backend supports BFloat16 (always emulated; portable bit-manip conversion on every
    // backend incl. CUDA). No native-vs-emulated split, so this is always true.
    private static bool HasBFloat16(Device device) => true;

    // Every backend supports FP8 (Float8E4M3 + Float8E5M2) - always emulated (1-byte storage,
    // f32-register compute, portable conversion on every backend incl. CUDA). Always true.
    private static bool HasFloat8(Device device) => true;

    // Every backend can LOAD FP4 (Float4E2M1) - always emulated, TRUE packed 4-bit storage (2 nibbles/
    // byte, [PackedBits(4)], v4.14.0+), f32-register compute, portable conversion on every backend incl.
    // CUDA. Always true for the type itself. NOTE: this gates the type, not the packed STORE - in-kernel
    // packed stores are fail-loud on CPU + WebGL (no atomics / managed nibble write); RequiresPacked4Store
    // (HasPacked4Store) is the selection gate for those.
    private static bool HasFloat4(Device device) => true;

    private static bool HasFloat16Native(Device device)
    {
        // Native-or-nothing: CUDA (SM_53+), OpenCL w/ cl_khr_fp16, WebGPU whose adapter offers shader-f16.
        // WebGPU: the adapter's features are known at enumeration and the accelerator requests shader-f16
        // whenever the adapter has it, so the adapter list is what the accelerator will get. Until 2026-10-13
        // WebGPU was always rejected here, so a browser kernel that asked for native f16 fell through to ILGPU's
        // CPU accelerator on the UI thread. ForceEmulatedF16 (test flag) is read live, as the accelerator does.
        if (device.Capabilities is CLCapabilityContext cl)
            return cl.Float16Native;
        if (device.Capabilities is global::ILGPU.Runtime.Cuda.CudaCapabilityContext cuda)
            return cuda.Float16Native;
        // 5.4.58: an adapter whose native f16 a probe in this process found unrounded (NativeF16Mode.Auto) runs Half emulated.
        if (device is WebGPU.WebGPUILGPUDevice webGpu)
            return webGpu.AdapterSupportsShaderF16 && !WebGPU.Backend.WebGPUBackend.ForceEmulatedF16
                && !WebGPU.WebGPUF64ReassociationProbe.IsKnownF16Unrounded(WebGPU.WebGPUAccelerator.AdapterKey(webGpu));
        return device.AcceleratorType == AcceleratorType.CPU
            || device.AcceleratorType == AcceleratorType.Cuda;
    }

    private static bool HasFloat64(Device device) => device.AcceleratorType switch
    {
        // Dekker emulation covers WebGPU + WebGL (per CLAUDE.md feature matrix).
        AcceleratorType.WebGPU => true,
        AcceleratorType.WebGL => true,
        AcceleratorType.OpenCL => device.Capabilities is CLCapabilityContext cl ? cl.Float64 : true,
        _ => true,
    };

    private static bool HasFloat64Native(Device device) => device.AcceleratorType switch
    {
        AcceleratorType.WebGPU => false,
        AcceleratorType.WebGL => false,
        AcceleratorType.OpenCL => device.Capabilities is CLCapabilityContext cl && cl.Float64,
        _ => true,
    };

    // Strict IEEE 754 f64. Native-f64 backends always satisfy. WebGPU/WebGL devices
    // are accepted at the device level - the actual switch to Ozaki happens at
    // accelerator-create time inside CreatePreferredAcceleratorAsync, which passes
    // F64Emulation = Ozaki when RequiresFloat64Strict is set. The user can also
    // pre-configure Ozaki by passing options to CreateAcceleratorAsync directly.
    private static bool HasFloat64Strict(Device device) => device.AcceleratorType switch
    {
        AcceleratorType.OpenCL => device.Capabilities is CLCapabilityContext cl && cl.Float64,
        // Every other backend can satisfy strict f64: native on CPU/CUDA/Wasm,
        // via Ozaki on WebGPU/WebGL.
        _ => true,
    };

    private static bool HasInt64(AcceleratorType backend) => true; // emulated everywhere needed

    private static bool HasInt64Native(AcceleratorType backend) => backend switch
    {
        AcceleratorType.WebGPU => false,
        AcceleratorType.WebGL => false,
        _ => true,
    };

    private static bool HasInt64Atomics(Device device) => device.AcceleratorType switch
    {
        AcceleratorType.WebGL => false,
        AcceleratorType.OpenCL => device.Capabilities is CLCapabilityContext cl && cl.Int64_Atomics,
        _ => true,
    };

    // A correctness gate: can this backend RUN Warp.* / Group.Broadcast correctly. Wasm emulates warps (WarpSize 8,
    // shared-memory exchange) and the CPU accelerator simulates them; both match the other backends, so they pass
    // (until 2026-10-13 both were rejected). WebGPU needs the adapter's 'subgroups' feature, read at enumeration
    // (the accelerator requests it whenever the adapter has it). WebGL has no shared memory or barriers at all.
    private static bool HasWarpShuffle(Device device) => device.AcceleratorType switch
    {
        AcceleratorType.WebGL => false,
        AcceleratorType.OpenCL => device.Capabilities is CLCapabilityContext cl && cl.SubGroups && cl.SubGroupShuffle,
        // a fixed subgroup width too: with a range the compiler picks the width, so there is no WarpSize to promise
        AcceleratorType.WebGPU => device is not WebGPU.WebGPUILGPUDevice webGpu || (webGpu.AdapterSupportsSubgroups && webGpu.HasFixedSubgroupSize),
        _ => true,
    };

    /// <summary>
    /// Shuffles within aligned <paramref name="lanes"/>-lane groups: a power of two, shuffle support, and the NARROWEST
    /// subgroup the device can run is a multiple of it (WebGPU: <c>subgroupMinSize</c>, which may be below WarpSize on an
    /// adapter with a range; elsewhere the fixed warp size: CUDA 32, Wasm's emulated 8, OpenCL's reported size).
    /// </summary>
    private static bool HasWarpShuffleLanes(Device device, int lanes)
    {
        if (lanes <= 0 || (lanes & (lanes - 1)) != 0) return false;
        if (device.AcceleratorType == AcceleratorType.WebGPU)
        {
            if (device is not WebGPU.WebGPUILGPUDevice webGpu) return false;
            int min = webGpu.SubgroupMinSize;
            return webGpu.AdapterSupportsSubgroups && min >= lanes && min % lanes == 0;
        }
        return HasWarpShuffle(device) && device.WarpSize >= lanes && device.WarpSize % lanes == 0;
    }

    private static bool HasSubGroups(Device device) => device.AcceleratorType switch
    {
        AcceleratorType.WebGL => false,
        AcceleratorType.OpenCL => device.Capabilities is CLCapabilityContext cl && cl.SubGroups,
        AcceleratorType.WebGPU => device is not WebGPU.WebGPUILGPUDevice webGpu || webGpu.AdapterSupportsSubgroups,
        _ => true,
    };

    /// <summary>Short human-readable summary for diagnostics.</summary>
    public static string Describe(this AcceleratorRequirements r)
    {
        var flags = new List<string>();
        if (r.RequiresAtomics) flags.Add("Atomics");
        if (r.RequiresSharedMemory) flags.Add("SharedMemory");
        if (r.RequiresBarriers) flags.Add("Barriers");
        if (r.RequiresFloat16) flags.Add("Float16");
        if (r.RequiresFloat16Native) flags.Add("Float16Native");
        if (r.RequiresBFloat16) flags.Add("BFloat16");
        if (r.RequiresFloat8E4M3) flags.Add("Float8E4M3");
        if (r.RequiresFloat8E5M2) flags.Add("Float8E5M2");
        if (r.RequiresFloat4E2M1) flags.Add("Float4E2M1");
        if (r.RequiresQInt4) flags.Add("QInt4");
        if (r.RequiresQUInt4) flags.Add("QUInt4");
        if (r.RequiresPacked4Store) flags.Add("Packed4Store");
        if (r.RequiresFloat64) flags.Add("Float64");
        if (r.RequiresFloat64Native) flags.Add("Float64Native");
        if (r.RequiresFloat64Strict) flags.Add("Float64Strict");
        if (r.RequiresInt64) flags.Add("Int64");
        if (r.RequiresInt64Native) flags.Add("Int64Native");
        if (r.RequiresInt64Atomics) flags.Add("Int64Atomics");
        if (r.RequiresSubGroups) flags.Add("SubGroups");
        if (r.RequiresWarpShuffle) flags.Add("WarpShuffle");
        if (r.RequiredWarpSize > 0) flags.Add($"WarpSize={r.RequiredWarpSize}");
        if (r.RequiresWarpShuffleLanes > 0) flags.Add($"WarpShuffleLanes={r.RequiresWarpShuffleLanes}");
        if (r.RequiresScatterStores) flags.Add("ScatterStores");
        return flags.Count == 0 ? "(none)" : string.Join(", ", flags);
    }
}
