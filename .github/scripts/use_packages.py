"""Uses the packages as a customer does: a library that embeds its shaders and a program that runs kernels, both with nothing but the packages.

    python .github/scripts/use_packages.py <folder with the packages> <version>
"""
import os, subprocess, sys, tempfile
packages, version = os.path.abspath(sys.argv[1]), sys.argv[2]
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, '..', '..', 'Scripts', 'WgslScreen'))
import embedded_shaders
work = tempfile.mkdtemp(prefix='use-packages-')


def write(name, text):
    path = os.path.join(work, name); os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f: f.write(text)


def run(*command):
    r = subprocess.run(command, cwd=work, capture_output=True, text=True, encoding='utf-8', errors='replace')
    if r.returncode: sys.exit(f'failed ({r.returncode}): {" ".join(command)}\n{r.stdout[-6000:]}\n{r.stderr[-3000:]}')
    return r.stdout


write('nuget.config', f'''<configuration><packageSources><clear /><add key="nuget.org" value="https://api.nuget.org/v3/index.json" /><add key="new" value="{packages}" /></packageSources></configuration>''')
write('Kernels/Kernels.csproj', f'''<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><TargetFramework>net10.0</TargetFramework><AllowUnsafeBlocks>true</AllowUnsafeBlocks>
<SpawnDevPrecompileShaders>true</SpawnDevPrecompileShaders><SpawnDevPrecompilePackaging>Embedded</SpawnDevPrecompilePackaging></PropertyGroup>
<ItemGroup><PackageReference Include="SpawnDev.ILGPU" Version="{version}" /></ItemGroup></Project>''')
write('Kernels/Kernels.cs', '''using ILGPU; using ILGPU.Runtime; using SpawnDev.ILGPU; using SpawnDev.ILGPU.CodeGen; using System; using System.Numerics;
namespace Library;
public static unsafe class Kernels
{
    [PrecompiledKernel(AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void Rotate(Index1D i, ArrayView<Vector3> data, ArrayView<int> parts)
    {
        data[i] = Vector3.Transform(data[i], Quaternion.CreateFromYawPitchRoll(0.25f * i, 0.5f, 1f));
        int value = 0x04030201 + i; parts[i] = ((byte*)&value)[1] + (MathF.Asin(0.5f) > 0.5235f ? 100 : 0);
    }
}
''')
write('App/App.csproj', '''<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><OutputType>Exe</OutputType><TargetFramework>net10.0</TargetFramework></PropertyGroup>
<ItemGroup><ProjectReference Include="../Kernels/Kernels.csproj" /></ItemGroup></Project>''')
write('App/App.cs', '''using ILGPU; using ILGPU.Algorithms; using ILGPU.Runtime; using ILGPU.Runtime.CPU; using ILGPU.Runtime.Velocity; using Library; using SpawnDev.ILGPU; using System; using System.Linq; using System.Numerics;
int failed = 0;
void Check(bool good, string what) { Console.WriteLine((good ? "PASS " : "FAIL ") + what); if (!good) failed++; }
using var context = Context.Create(b => b.CPU().Velocity().EnableAlgorithms());
foreach (var device in context.Devices)
{
    using var accelerator = device.CreateAccelerator(context);
    var input = Enumerable.Range(0, 500).Select(i => new Vector3(i, 1, -i)).ToArray();
    using var data = accelerator.Allocate1D(input); using var parts = accelerator.Allocate1D<int>(input.Length); using var empty = accelerator.Allocate1D(new int[0]);
    accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<Vector3>, ArrayView<int>>(Kernels.Rotate)(input.Length, data.View, parts.View); accelerator.Synchronize();
    var got = data.GetAsArray1D(); var bytes = parts.GetAsArray1D();
    Check(Enumerable.Range(0, input.Length).All(i => (got[i] - Vector3.Transform(input[i], Quaternion.CreateFromYawPitchRoll(0.25f * i, 0.5f, 1f))).Length() < 1e-3f), device + ": System.Numerics");
    Check(Enumerable.Range(0, input.Length).All(i => bytes[i] == ((0x04030201 + i) >> 8 & 255) + 100), device + ": a byte of an int, Asin");
}
var bundle = EmbeddedShaderBundles.Get(typeof(Kernels).Assembly);
Check(bundle is { Entries.Count: > 0 } && bundle.Entries.All(e => e.Source!.Contains("@compute")), "the library's embedded shaders are found and unpacked: " + (bundle is null ? "no shaders" : string.Join(", ", bundle.Entries.Select(e => $"{e.Meta.KernelId} {e.Source?.Length}"))) + "; resources: " + string.Join(", ", typeof(Kernels).Assembly.GetManifestResourceNames()));
Console.WriteLine($"RESULTS: Failed: {failed}");
return failed;
''')
build = run('dotnet', 'build', 'App', '-c', 'Release', '-v:n')
print('\n'.join('  ' + line.strip()[:300] for line in build.splitlines() if 'shader' in line.lower() or 'precompil' in line.lower()))
print(run('dotnet', 'run', '--project', 'App', '-c', 'Release', '--no-build').strip())
bundle = embedded_shaders.read(os.path.join(work, 'Kernels', 'bin', 'Release', 'net10.0', 'Kernels.dll'))
with open(os.path.join(here, '..', '..', 'SpawnDev.ILGPU', 'CodeGen', 'CapabilityProfile.cs'), encoding='utf-8-sig') as f: schema = f.read().split('CurrentSchemaVersion = ')[1].split(';')[0]
if not bundle or bundle['CodegenVersion'] != 'v' + schema or not bundle['Entries'] or any('@compute' not in e['Source'] for e in bundle['Entries']): sys.exit('embedded_shaders.py does not read the library\'s shader')
print(f'PASS embedded_shaders.py reads it, too: shader version {bundle["CodegenVersion"]}, {len(bundle["Entries"])} shaders')
