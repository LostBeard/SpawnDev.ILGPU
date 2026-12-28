"""console_tests.py <DemoConsole executable> <test, or start of the name of tests>[,...] [--alone <part of a name>,...] [--repeat N] [--one <part of a name>,...] [--skip <part of a name>,...] [--limit <seconds per test>]

Runs tests of SpawnDev.ILGPU.DemoConsole, a process each, four at a time; those that measure times (--alone, default "Adaptive,BarrierWarmUp") one after
another at the end, N times each; --one: one after another, too, but once (many threads that wait for each other). DemoConsole exits 0 also when a test fails, so its TEST line decides. Exit code 1: a test failed, gave no
result, or nothing ran. The time of each test goes into console-durations.json (as pmt-durations.json of the browser tests).
"""
import argparse, concurrent.futures, json, pathlib, subprocess, sys, time

p = argparse.ArgumentParser(); p.add_argument("exe"); p.add_argument("tests"); p.add_argument("--alone", default="Adaptive,BarrierWarmUp"); p.add_argument("--repeat", type=int, default=1); p.add_argument("--one", default=""); p.add_argument("--skip", default="")
p.add_argument("--limit", type=int, default=600)     # seconds per test: what the slow ones allow themselves, [TestMethod(Timeout = 600000)]
a = p.parse_args()
exe = pathlib.Path(a.exe).resolve(); a.exe = str(exe if exe.is_file() else exe.with_name(exe.name + ".exe"))     # Windows starts only the full name
want, alone = a.tests.split(","), [x for x in a.alone.split(",") if x]
names = [l.strip() for l in subprocess.run([a.exe], capture_output=True, text=True, timeout=120).stdout.splitlines() if "." in l and " " not in l.strip()]
todo = [n for n in names if any(n.startswith(w) for w in want)]; skip = [n for n in todo if any(x in n for x in a.skip.split(",") if x)]; todo = [n for n in todo if n not in skip]
if skip: print("NOT RUN here:", ", ".join(skip), flush=True)
print(len(names), "tests known,", len(todo), "to run", flush=True)


def one(name):
    start = time.time()
    try: r = subprocess.run([a.exe, name], capture_output=True, text=True, timeout=a.limit)
    except subprocess.TimeoutExpired: return name, "TIMEOUT", "", a.limit
    line = [l for l in r.stdout.splitlines() if l.startswith("TEST: ")]
    for l in r.stdout.splitlines():
        if "[report]" in l: print(f"  {name}: {l.strip()[:900]}", flush=True)     # the times a test measured
    if not line: return name, f"NO RESULT, exit code {r.returncode}", (r.stdout + r.stderr)[-600:], time.time() - start
    d = json.loads(line[-1][6:])
    text = "ok" if d["Result"] == 2 else d["ResultText"]
    return name, "skipped" if d["Result"] == 3 or text.startswith(("Skip", "Unsupported")) else text, d.get("Error") or d["ResultText"], time.time() - start


def told(name):     # said at once: a run that is cut off has said what it knew
    r = name, result, error, seconds = one(name)
    if result not in ("ok", "skipped") or name in timed + once: print(f"  {name}: {result}, {seconds:.1f} s" + (f"\n      {str(error)[:700]}" if result != "ok" else ""), flush=True)
    return r


timed = [n for n in todo if any(x in n for x in alone)]; once = [n for n in todo if n not in timed and any(x in n for x in a.one.split(",") if x)]
with concurrent.futures.ThreadPoolExecutor(4) as pool: results = list(pool.map(told, [n for n in todo if n not in timed + once]))
results += [told(n) for _ in range(a.repeat) for n in timed] + [told(n) for n in once]
pathlib.Path("console-durations.json").write_text(json.dumps([{"name": n, "ms": round(s * 1000)} for n, r, _, s in results if r != "skipped"]))
count = {r: sum(x[1] == r for x in results) for r in ("ok", "skipped")}
print(f"RESULTS: Failed: {len(results) - sum(count.values())} Passed: {count['ok']} Skipped: {count['skipped']}")
sys.exit(1 if len(results) > sum(count.values()) or not count["ok"] else 0)
