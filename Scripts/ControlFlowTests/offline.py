"""Random control flow through the WGSL and GLSL generators, without a GPU and without a browser.

    py -3 Scripts/ControlFlowTests/offline.py <first seed> <kernels> [output folder]

Writes the kernels (gen_flow_kernels.py), generates their shaders, runs those in Node (run_shaders.js) and compares the results with
.NET. Of 16 seeds, 8 are kernels, 4 are functions with a view and 4 are functions without; a third of them also jumps
backwards (loops with two entries), a third has do-while loops. The
kernels come a second time with a barrier in front (`Barrier<seed>`, WGSL only): WebGPU has another writer for those. If naga is there, it checks each WGSL
file too. Exit code 0: every shader is right and has no block twice. 3,000 kernels take about 100 seconds.
Try other seeds after every change to the structured walkers (WGSLKernelFunctionGenerator, GLSLCodeGenerator, CodeGen/Structured*)."""
import os, pathlib, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from gen_flow_kernels import Gen

here = pathlib.Path(__file__).resolve().parent
first, count = int(sys.argv[1]), int(sys.argv[2])
out = pathlib.Path(sys.argv[3] if len(sys.argv) > 3 else pathlib.Path(tempfile.gettempdir()) / "ilgpu-control-flow").resolve()
if out.exists() and not (out / "Kernels.cs").exists() and any(out.iterdir()): sys.exit(f"{out} is not empty and not from this script")
shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True)

text = []
for seed in range(first, first + count):
    form = seed // 4 % 4; gen = Gen(seed, back=seed // 16 % 3 == 1, do=seed // 16 % 3 == 2)
    text.append(gen.kernel() if form < 2 else gen.function(form == 2))
    if form < 2: text.append(text[-1].replace(f"FlowKernel{seed}(", f"Barrier{seed}(").replace("{\n", "{\n                Group.Barrier();\n", 1))
body = "\n\n".join(text).replace("        static ", "        public static ")
(out / "Kernels.cs").write_text("using System.Runtime.CompilerServices;\nusing ILGPU;\nusing ILGPU.Runtime;\n\npublic static class K\n{\n" + body + "\n}\n", encoding="utf-8")

build = subprocess.run(["dotnet", "build", str(here / "Offline"), "-c", "Release", "-v", "q", "-nologo", f"-p:KernelsFile={out / 'Kernels.cs'}"],
    capture_output=True, text=True, encoding="utf-8", errors="replace")
if build.returncode: sys.exit("\n".join(sorted({line.strip() for line in build.stdout.splitlines() if ": error " in line})[:20]) or build.stdout[-2000:])
generated = subprocess.run([str(here / "Offline" / "bin" / "Release" / "net10.0" / ("Offline.exe" if os.name == "nt" else "Offline")), str(out)]).returncode
right = subprocess.run(["node", str(here / "run_shaders.js"), str(out)]).returncode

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
sys.exit(1 if generated or right or invalid else 0)
