"""Random control flow through the WGSL and GLSL generators, without a GPU and without a browser.

    py -3 Scripts/ControlFlowTests/offline.py <first seed> <kernels> [output folder] [--structs]

Writes the kernels (gen_flow_kernels.py), generates their shaders, runs those in Node (run_shaders.js) and compares the results with
.NET. Velocity, the CPU backend, runs the kernels themselves, on 2 to 16 lanes and at every optimization level. With --structs the kernels
also change a local struct; run_shaders.js does not know structs, so their shaders are only checked by naga. Both verify the IR after every pass. Of 16 seeds, 8 are
kernels, 4 are functions with a view and 4 are functions without; a third of them also jumps backwards (loops with two entries), a third
has do-while loops. The kernels come a second time with a barrier in front (`Barrier<seed>`, WGSL only): WebGPU has another writer for
those. If naga is there, it checks each WGSL file too. Exit code 0: every result is right and no shader has a block twice. 560 seeds take
about a minute. Try other seeds after every change to the structured walkers (WGSLKernelFunctionGenerator, GLSLCodeGenerator,
CodeGen/Structured*) or to Velocity's passes."""
import os, pathlib, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from gen_flow_kernels import Gen, STRUCTS

here = pathlib.Path(__file__).resolve().parent
structs = "--structs" in sys.argv
if structs: sys.argv.remove("--structs")
first, count = int(sys.argv[1]), int(sys.argv[2])
out = pathlib.Path(sys.argv[3] if len(sys.argv) > 3 else pathlib.Path(tempfile.gettempdir()) / "ilgpu-control-flow").resolve()
if out.exists() and not (out / "Kernels.cs").exists() and any(out.iterdir()): sys.exit(f"{out} is not empty and not from this script")
shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True)

text = []
for seed in range(first, first + count):
    form = seed // 4 % 4; gen = Gen(seed, back=seed // 16 % 3 == 1, do=seed // 16 % 3 == 2, structs=structs)
    text.append(gen.kernel() if form < 2 else gen.function(form == 2))
    if form < 2: text.append(text[-1].replace(f"FlowKernel{seed}(", f"Barrier{seed}(").replace("{\n", "{\n                Group.Barrier();\n", 1))
if structs: text.insert(0, STRUCTS)
body = "\n\n".join(text).replace("        static ", "        public static ")
(out / "Kernels.cs").write_text("using System.Runtime.CompilerServices;\nusing ILGPU;\nusing ILGPU.Runtime;\n\npublic static class K\n{\n" + body + "\n}\n", encoding="utf-8")

build = subprocess.run(["dotnet", "build", str(here / "Offline"), "-c", "Release", "-v", "q", "-nologo", f"-p:KernelsFile={out / 'Kernels.cs'}"],
    capture_output=True, text=True, encoding="utf-8", errors="replace")
if build.returncode: sys.exit("\n".join(sorted({line.strip() for line in build.stdout.splitlines() if ": error " in line})[:20]) or build.stdout[-2000:])
exe = str(here / "Offline" / "bin" / "Release" / "net10.0" / ("Offline.exe" if os.name == "nt" else "Offline"))

def velocity(first, step=4):
    """every <step>-th kernel on Velocity; a kernel that never ends there ends the program: go on behind it"""
    text, bad = [], 0
    while True:
        run = subprocess.run([exe, "velocity", str(first), str(step)], capture_output=True, text=True, encoding="utf-8", errors="replace")
        text += [line for line in run.stdout.splitlines() if not line.startswith("next ")]
        bad += run.returncode != 0
        if "\nnext " not in run.stdout or bad > 5: return text + run.stderr.splitlines()[:5], bad
        first = int(run.stdout.rsplit("next ", 1)[1])

cpu = ThreadPoolExecutor(4); velocity_runs = [cpu.submit(velocity, first) for first in range(4)]
generated = subprocess.run([exe, str(out)]).returncode
right = 0 if structs else subprocess.run(["node", str(here / "run_shaders.js"), str(out)]).returncode

naga = os.environ.get("NAGA_EXE") or shutil.which("naga") or str(pathlib.Path.home() / ".cargo" / "bin" / "naga.exe")
invalid = 0
if pathlib.Path(naga).exists():
    files = sorted(out.glob("*.wgsl"))
    with ThreadPoolExecutor(8) as pool:
        for file, run in zip(files, pool.map(lambda f: subprocess.run([naga, str(f)], capture_output=True, text=True, encoding="utf-8", errors="replace"), files)):
            if run.returncode:
                invalid += 1
                if invalid <= 5: print(file.name, run.stderr[:600].encode("ascii", "replace").decode())
    print(f"naga: {len(files) - invalid} of {len(files)} valid")
else: print("naga: not found, WGSL not validated")
for run in velocity_runs: print("\n".join(run.result()[0]))
sys.exit(1 if generated or any(run.result()[1] for run in velocity_runs) or right or invalid else 0)
