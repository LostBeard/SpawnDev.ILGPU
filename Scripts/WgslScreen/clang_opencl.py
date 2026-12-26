"""clang_opencl.py <folder with .cl files> [--refused <name>,...]

Clang reads every kernel the screen wrote with --opencl, for a device without the optional parts of OpenCL 3.0: no generic pointers, no C11
atomics on all of a device, no work-group functions. Clang is the front end of all open OpenCL drivers, so what it refuses no user of such a
device could load. --refused: kernels that must not compile (a name each, without .cl). Exit code 1: another one is refused, or one of these is not.
"""
import argparse, concurrent.futures, os, pathlib, re, shutil, subprocess, sys

p = argparse.ArgumentParser(); p.add_argument("folder"); p.add_argument("--refused", default=""); p.add_argument("--clang", default=shutil.which("clang") or r"C:\Program Files\LLVM\bin\clang.exe")
a = p.parse_args()
HAS = ["cl_khr_fp64", "cl_khr_fp16", "cl_khr_int64_base_atomics", "cl_khr_subgroups", "__opencl_c_fp64", "__opencl_c_int64", "__opencl_c_subgroups"]
COMMAND = [a.clang, "-x", "cl", "-cl-std=CL3.0", "-target", "spir64", "-Xclang", "-cl-ext=-all," + ",".join("+" + e for e in HAS), "-fsyntax-only", "-Wno-everything"]
files = sorted(pathlib.Path(a.folder).glob("*.cl"))
if not files: sys.exit(f"no .cl files in {a.folder}")
print(subprocess.run([a.clang, "--version"], capture_output=True, text=True, check=True).stdout.splitlines()[0])


def check(file):
    r = subprocess.run([*COMMAND, str(file)], capture_output=True, text=True, errors="replace")
    errors = [re.sub(r"^.*?\.cl:", "line ", l) for l in r.stderr.splitlines() if "error:" in l]
    return file.stem, errors or ([r.stderr[-300:]] if r.returncode else [])


with concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool: refused = {name: errors for name, errors in pool.map(check, files) if errors}
expected = {n for n in a.refused.split(",") if n}
for name in sorted(refused.keys() - expected): print(f"REFUSED {name}: " + "; ".join(refused[name][:3]))
for name in sorted(expected - refused.keys()): print(f"NOT refused, as it should be: {name}")
print(f"{len(files)} kernels, {len(refused)} refused, {len(refused.keys() & expected)} of them as expected")
sys.exit(1 if refused.keys() ^ expected else 0)
