"""Builds the three packages (SpawnDev.ILGPU and its two forks) of this checkout into a folder, as versions of their own.

    python .github/scripts/pack_packages.py <folder> <suffix>       <version>-<suffix> of the wrapper and of the forks

For machines that are thrown away afterwards (GitHub): it writes the versions into the csproj files. Another repository can test an unreleased
SpawnDev.ILGPU this way: check this repository out into a folder, run this script, `dotnet nuget add source <folder>`, and refer to the version it prints.
"""
import os, re, subprocess, sys, time
out, suffix = os.path.abspath(sys.argv[1]), sys.argv[2]
root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
FORK, ALGORITHMS, WRAPPER = ('ILGPU/ILGPU.csproj', 'ILGPU.Algorithms/ILGPU.Algorithms.csproj', 'SpawnDev.ILGPU/SpawnDev.ILGPU.csproj')
os.makedirs(out, exist_ok=True)
versions = {}
for project in (FORK, ALGORITHMS, WRAPPER):
    path = os.path.join(root, project)
    with open(path, 'rb') as f: text = f.read()
    found = re.findall(rb'<Version>([^<]+)</Version>', text)
    if len(found) != 1: sys.exit(f'{project} has {len(found)} versions')
    # one that an earlier run wrote is taken as it is
    versions[project] = found[0].decode() if found[0].endswith(b'-' + suffix.encode()) else f'{found[0].decode()}-{suffix}'
    with open(path, 'wb') as f: f.write(text.replace(b'<Version>' + found[0] + b'</Version>', b'<Version>' + versions[project].encode() + b'</Version>'))


def dotnet(*arguments):
    start = time.time()
    if subprocess.run(['dotnet', *arguments, '-c', 'Release', '--nologo', '-v', 'q', '-clp:ErrorsOnly'], cwd=root).returncode: sys.exit('failed: dotnet ' + ' '.join(arguments))
    print(f'{time.time() - start:5.0f} s  dotnet {" ".join(arguments[:2])}', flush=True)


# all of them are built before they are packed: the forks make a package on every build, and `dotnet pack` alone would then pack what lies in bin
for project in (FORK, ALGORITHMS, WRAPPER): dotnet('build', project)
for project in (FORK, ALGORITHMS): dotnet('pack', project, '-o', out)
dotnet('pack', WRAPPER, '-o', out, '-p:PackPrecompilerTool=true')
packages = sorted(n for n in os.listdir(out) if n.endswith('.nupkg'))
print(*packages, sep='\n')
if len(packages) != 3: sys.exit(f'{len(packages)} packages instead of 3')
if os.environ.get('GITHUB_OUTPUT'):
    with open(os.environ['GITHUB_OUTPUT'], 'a') as f: f.write(f'version={versions[WRAPPER]}\nfork={versions[FORK]}\n')
