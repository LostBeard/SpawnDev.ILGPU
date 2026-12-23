using System.Reflection;
using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.CPU;
using ILGPU.Runtime.Velocity;
using ILGPU.IR.Transformations;
using SpawnDev.ILGPU;

// Offline.exe <output folder>: for each kernel of the class K its WGSL and GLSL, and what .NET itself gives for it (expected.json).
// Offline.exe velocity <first kernel> <step>: every <step>-th kernel on the Velocity devices of this CPU against .NET. A kernel that does not end cannot be
// stopped, so the program prints "next <kernel>" for the next call and ends.
const int n = 512;
var random = new Random(1109);
var data = Enumerable.Range(0, 256).Select(_ => random.Next(int.MinValue, int.MaxValue)).ToArray();
if (args[0] == "velocity") return Velocity(int.Parse(args[1]), int.Parse(args[2]));
string dir = args[0];
Directory.CreateDirectory(dir);
using var context = Context.Create(b => b.CPU());
using var cpu = context.CreateCPUAccelerator(0);
using var d = cpu.Allocate1D(data);
using var o = cpu.Allocate1D<int>(n);
var results = new Dictionary<string, int[]>();
var verify = new HashSet<string> { "ctx:verify" };
var webgpuProfile = CapabilityProfiles.WebGPUBaseline with { EnabledFeatures = verify };
var webglProfile = CapabilityProfiles.WebGL2Baseline with { EnabledFeatures = verify };
int failed = 0, refused = 0;
foreach (var kernel in typeof(K).GetMethods(BindingFlags.Public | BindingFlags.Static | BindingFlags.DeclaredOnly).Where(IsKernel))
{
    // Barrier<seed> is FlowKernel<seed> with a barrier in front: no barrier outside a kernel, and none in GLSL
    bool barrier = kernel.Name.StartsWith("Barrier");
    var run = (barrier ? typeof(K).GetMethod("FlowKernel" + kernel.Name[7..])! : kernel).CreateDelegate<Action<Index1D, ArrayView<int>, ArrayView<int>>>();
    o.MemSetToZero();
    for (int t = 0; t < n; t++) run(t, d.View, o.View);
    results[kernel.Name] = o.GetAsArray1D();
    foreach (bool webgl in barrier ? new[] { false } : new[] { false, true })
        try
        {
            var source = ShaderCompiler.Generate(kernel, webgl ? webglProfile : webgpuProfile).Source ?? "";
            File.WriteAllText(Path.Combine(dir, kernel.Name + (webgl ? ".glsl" : ".wgsl")), source.Replace("\r", ""));
        }
        catch (NotSupportedException e) when (barrier && e.Message.Contains("goto into a loop")) { refused++; }
        catch (Exception e)
        {
            failed++;
            Console.WriteLine($"{kernel.Name} {(webgl ? "GLSL" : "WGSL")}: {e.GetType().Name} {e.Message.Split('\n')[0]}");
        }
}
File.WriteAllText(Path.Combine(dir, "expected.json"), JsonSerializer.Serialize(new { data, n, results }));
Console.WriteLine($"{results.Count} kernels, {failed} shaders not generated, {refused} refused (a barrier in a kernel with a goto into a loop)");
return failed == 0 ? 0 : 1;

static bool IsKernel(MethodInfo method) => method.ReturnType == typeof(void) && method.GetParameters()[0].ParameterType == typeof(Index1D);

int Velocity(int first, int step)
{
    using var context = Context.Create(b => b.CPU());
    using var host = context.CreateCPUAccelerator(0);
    using var hostData = host.Allocate1D(data);
    using var want = host.Allocate1D<int>(n);
    var levels = new[] { OptimizationLevel.O2, OptimizationLevel.O1, OptimizationLevel.O0 };
    var contexts = levels.Select(level => Context.Create(b => b.AllVelocity().Optimize(level).DebugConfig(enableIRVerifier: true))).ToArray();
    var devices = contexts.SelectMany(c => Enumerable.Range(0, c.GetDevices<VelocityDevice>().Count).Select(i => (Accelerator)c.CreateVelocityAccelerator(i))).ToArray();
    var buffers = devices.Select(device => (Data: device.Allocate1D(data), Got: device.Allocate1D<int>(n))).ToArray();
    var kernels = typeof(K).GetMethods(BindingFlags.Public | BindingFlags.Static | BindingFlags.DeclaredOnly).Where(IsKernel).ToArray();
    int wrong = 0;
    for (int k = first; k < kernels.Length; k += step)
    {
        string name = kernels[k].Name;
        var run = (name.StartsWith("Barrier") ? typeof(K).GetMethod("FlowKernel" + name[7..])! : kernels[k]).CreateDelegate<Action<Index1D, ArrayView<int>, ArrayView<int>>>();
        want.MemSetToZero();
        for (int t = 0; t < n; t++) run(t, hostData.View, want.View);
        var expected = want.GetAsArray1D();
        for (int v = 0; v < devices.Length; v++)
        {
            string where = $"{name} on {devices[v].WarpSize} lanes at O{(int)devices[v].Context.Properties.OptimizationLevel}";
            var (input, got) = buffers[v];
            var task = Task.Run(() =>
            {
                got.MemSetToZero();
                devices[v].LoadAutoGroupedStreamKernel(kernels[k].CreateDelegate<Action<Index1D, ArrayView<int>, ArrayView<int>>>())(n, input.View, got.View);
                devices[v].Synchronize();
                return got.GetAsArray1D();
            });
            try
            {
                if (!task.Wait(10_000))
                {
                    Console.WriteLine($"{where}: does not end\nnext {k + step}");
                    Console.Out.Flush();
                    System.Diagnostics.Process.GetCurrentProcess().Kill(); // the kernel's thread can keep Exit from ending
                }
                int bad = Enumerable.Range(0, n).Count(t => task.Result[t] != expected[t]);
                if (bad == 0) continue;
                Console.WriteLine($"{where}: {bad} of {n} threads wrong");
            }
            catch (AggregateException e) { Console.WriteLine($"{where}: {e.InnerException!.GetType().Name} {e.InnerException.Message.Split('\n')[0]} {e.InnerException.StackTrace?.Split('\n')[0].Trim()}"); }
            wrong++;
        }
    }
    Console.WriteLine($"Velocity: {Math.Max(0, (kernels.Length - first + step - 1) / step)} kernels on {string.Join(", ", devices.Select(device => device.WarpSize).Distinct())} lanes at O2, O1 and O0, {wrong} wrong");
    return wrong == 0 ? 0 : 1;
}
