"""dxc_chrome.py <folder or .wgsl>... [--than <folder>] [--jobs N] [--timeout S] [--out file.tsv]

Compiles every WGSL shader as Chrome does on Windows: to HLSL, then with DXC at shader model 6.8, validator included. naga writes the
HLSL here (Chrome: Tint), so a shader naga cannot read is reported as "naga" and is not a failure of DXC.
--than: leaves out shaders with the same text as the file of the same name in that folder (what a change did not touch).
Runs at idle priority. Exit code 1: DXC refused a shader or did not finish one.

An example it finds: DXC made an invalid program of loops that set a flag where their counter ends them (ILGPU 5.4.96, found by
Geordi). Shader model 6.2, Tint and naga all took those shaders.
"""
import argparse, concurrent.futures, os, pathlib, shutil, subprocess, sys, tempfile, time

p = argparse.ArgumentParser(); p.add_argument("paths", nargs="+", type=pathlib.Path); p.add_argument("--than", type=pathlib.Path)
p.add_argument("--jobs", type=int, default=4); p.add_argument("--timeout", type=int, default=120); p.add_argument("--out", type=pathlib.Path)
a = p.parse_args()


def newest_dxc():
    kits = pathlib.Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Windows Kits/10/bin"
    return max(kits.glob("10.*/x64/dxc.exe"), default=None, key=lambda f: [int(n) for n in f.parent.parent.name.split(".")])


naga = os.environ.get("NAGA_EXE") or shutil.which("naga") or str(pathlib.Path.home() / ".cargo/bin/naga.exe")
dxc = os.environ.get("DXC_EXE") or newest_dxc()
if not dxc: sys.exit("dxc.exe not found: install the Windows SDK or set DXC_EXE")
files = sorted((f for x in a.paths for f in (x.glob("*.wgsl") if x.is_dir() else [x])), key=lambda f: -f.stat().st_size)
total = len(files)
if a.than: files = [f for f in files if not ((a.than / f.name).exists() and (a.than / f.name).read_bytes() == f.read_bytes())]
if not files:
    print(f"nothing to compile ({total} shaders found)"); sys.exit(0 if a.than and total else 1)


def run(*command):
    return subprocess.run([str(c) for c in command], capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=a.timeout, creationflags=getattr(subprocess, "IDLE_PRIORITY_CLASS", 0))


def check(f):
    start = time.time()
    with tempfile.TemporaryDirectory(prefix="dxc_chrome_") as folder:
        wgsl, hlsl = pathlib.Path(folder, "k.wgsl"), pathlib.Path(folder, "k.hlsl")
        wgsl.write_text("\n".join(l for l in f.read_text(encoding="utf-8").split("\n") if not l.startswith("enable ")), encoding="utf-8")
        try:
            r = run(naga, wgsl, hlsl, "--shader-model", "62")
            if not hlsl.exists(): return f, "naga", time.time() - start, ((r.stderr or r.stdout).strip().split("\n") or [""])[0][:200]
            r = run(dxc, "-T", "cs_6_8", "-E", "main", "-HV", "2018", "-enable-16bit-types", "-Zpr", "-Gis", "-O3", "-no-warnings",
                    "-opt-disable", "structurize-loop-exits-for-unroll", "-Fo", hlsl.with_suffix(".dxil"), hlsl)
        except subprocess.TimeoutExpired: return f, "TIME", time.time() - start, f"over {a.timeout} s"
        lines = [l for l in (r.stdout + r.stderr).splitlines() if "error:" in l and "validation errors" not in l]
        return f, "ok" if r.returncode == 0 else "FAIL", time.time() - start, "" if r.returncode == 0 else (lines or [f"exit code {r.returncode}"])[0][-200:]


start = time.time()
with concurrent.futures.ThreadPoolExecutor(a.jobs) as pool: results = list(pool.map(check, files))
count = {s: sum(r[1] == s for r in results) for s in ("ok", "FAIL", "TIME", "naga")}
if a.out: a.out.write_text("".join(f"{r[0].name}\t{r[1]}\t{r[2]:.1f}\t{r[3]}\n" for r in results), encoding="utf-8")
for r in results:
    if r[1] in ("FAIL", "TIME"): print(f"{r[1]}  {r[0].name}  {r[2]:.0f} s  {r[3]}")
print(f"{total} shaders, {total - len(files)} unchanged, {len(files)} compiled in {time.time() - start:.0f} s with {dxc}: "
      + ", ".join(f"{n} {s}" for s, n in count.items()))
sys.exit(1 if count["FAIL"] or count["TIME"] else 0)
