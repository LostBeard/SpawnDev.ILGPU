using System.Reflection;
using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.CPU;
using SpawnDev.ILGPU;

// Offline.exe <output folder>: for each kernel of the class K its WGSL and GLSL, and what .NET itself gives for it (expected.json).
const int n = 512;
string dir = args[0];
Directory.CreateDirectory(dir);
var random = new Random(1109);
var data = Enumerable.Range(0, 256).Select(_ => random.Next(int.MinValue, int.MaxValue)).ToArray();
using var context = Context.Create(b => b.CPU());
using var cpu = context.CreateCPUAccelerator(0);
using var d = cpu.Allocate1D(data);
using var o = cpu.Allocate1D<int>(n);
var results = new Dictionary<string, int[]>();
int failed = 0, refused = 0;
foreach (var kernel in typeof(K).GetMethods(BindingFlags.Public | BindingFlags.Static | BindingFlags.DeclaredOnly).Where(m => m.ReturnType == typeof(void)))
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
            var source = ShaderCompiler.Generate(kernel, webgl ? CapabilityProfiles.WebGL2Baseline : CapabilityProfiles.WebGPUBaseline).Source ?? "";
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
