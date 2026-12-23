using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Velocity;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;

/// <summary>
/// Structs as values in Velocity's vectorized code, at every optimization level. O1 and O2 take most structs apart before the code is written, O0 does not, and no other
/// test compiles at O0: a 64-bit field behind a 32-bit one was written as a 32-bit value, and a struct in a struct was read with the outer struct's fields.
/// </summary>
public class VelocityStructValuesTests
{
    struct Mixed { public int A; public long B; public byte C; public double D; public float E; }
    struct Pair { public long X; public int Y; }
    struct Outer { public int Head; public Pair Inner; public int Tail; }

    static long Fields(int i, long v)
    {
        var m = new Mixed { A = i, B = v, C = 7, D = i * 0.5, E = i };
        if ((i & 1) == 0)
        {
            m.B = v * 3 + 0x100000000L;
            m.A = i + 5;
        }
        else if ((i & 2) == 0)
        {
            m.D = i * 4;
            m.C = (byte)i;
            m.E = 2;
        }
        for (int k = 0; k < (i & 3); k++)
        {
            m.B += m.A;
            m.D += 0.25;
            m.E -= 1;
        }
        return m.B ^ ((long)m.A << 20) ^ m.C ^ (long)(m.D * 4) ^ ((long)m.E << 40);
    }

    static long Nested(int i, long v)
    {
        var o = new Outer { Head = i, Tail = 3, Inner = new Pair { X = v, Y = i * 2 } };
        if (i % 3 == 0)
        {
            Pair p;
            p.X = v + 0x500000000L;
            p.Y = i - 9;
            o.Inner = p;
        }
        for (int k = 0; k < (i & 3); k++)
        {
            var q = o.Inner;
            q.X += k + o.Tail;
            q.Y ^= 5;
            o.Inner = q;
        }
        return o.Inner.X ^ ((long)o.Inner.Y << 33) ^ o.Head ^ ((long)o.Tail << 50);
    }

    static void FieldsKernel(Index1D i, ArrayView<long> values, ArrayView<long> output) => output[i] = Fields(i, values[i]);
    static void NestedKernel(Index1D i, ArrayView<long> values, ArrayView<long> output) => output[i] = Nested(i, values[i]);

    static async Task Check(Accelerator accelerator, string what, Action<Index1D, ArrayView<long>, ArrayView<long>> kernel, Func<int, long, long> expected)
    {
        const int N = 1000;
        var values = new long[N];
        for (int i = 0; i < N; i++) values[i] = i * 0x123456789L - 77;
        using var valueBuf = accelerator.Allocate1D(values);
        using var outBuf = accelerator.Allocate1D<long>(N);
        accelerator.LoadAutoGroupedStreamKernel(kernel)(N, valueBuf.View, outBuf.View);
        await accelerator.SynchronizeAsync();
        var got = await outBuf.CopyToHostAsync<long>();
        for (int i = 0; i < N; i++)
        {
            long want = expected(i, values[i]);
            if (got[i] != want) throw new Exception($"{what}: thread {i}: {got[i]}, expected {want}");
        }
    }

    static async Task AtEveryLevel(VelocityDeviceType deviceType)
    {
        foreach (var level in new[] { OptimizationLevel.O0, OptimizationLevel.O1, OptimizationLevel.O2 })
        {
            using var context = Context.Create(builder => builder.Velocity(deviceType).Optimize(level));
            using var accelerator = (VelocityAccelerator)context.GetVelocityDevice(0).CreateAccelerator(context);
            // Always the vectorized code, never the kernel's own IL
            accelerator.HostLaunchMaxThreads = 0;
            accelerator.AdaptiveHostLaunches = false;
            await Check(accelerator, $"fields at {level}", FieldsKernel, Fields);
            await Check(accelerator, $"a struct in a struct at {level}", NestedKernel, Nested);
        }
    }

    [TestMethod]
    public Task StructValues_AtEveryLevel_VelocityScalar2() => AtEveryLevel(VelocityDeviceType.Scalar2);

    [TestMethod]
    public Task StructValues_AtEveryLevel_VelocityVector128() => AtEveryLevel(VelocityDeviceType.Vector128);

    [TestMethod]
    public Task StructValues_AtEveryLevel_VelocityVector256() => AtEveryLevel(VelocityDeviceType.Vector256);
}
