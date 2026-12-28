"""turns.py <rounds>: runs the tests of $TESTS with the builds ../turn0, ../turn1 ... of $COMMITS by turns and prints the median of every time that they report."""
import os, platform, re, statistics, subprocess, sys

commits, tests, rounds = os.environ["COMMITS"].split(), os.environ["TESTS"].split(), int(sys.argv[1])
exe = "SpawnDev.ILGPU.DemoConsole" + (".exe" if os.name == "nt" else "")
times = {}
for r in range(rounds):
    for test in tests:
        for k in range(len(commits)):
            folder = os.path.abspath(f"../turn{k}/SpawnDev.ILGPU.DemoConsole/bin/Release/net10.0")
            text = subprocess.run([os.path.join(folder, exe), test], cwd=folder, capture_output=True, text=True, encoding="utf-8", errors="replace").stdout
            report = [line for line in text.splitlines() if "[report]" in line]
            if not report:
                sys.exit(f"{test} of {commits[k]} reports nothing:\n{text[-1500:]}")
            for n, (label, number, unit) in enumerate((t for line in report for t in re.findall(r"([^,:]*?) ([\d.]+) (ms|us)\b", line.replace("[report] ", "")))):
                times.setdefault((test, n, label.strip(), unit), {}).setdefault(k, []).append(float(number))
def processor():
    """Its name: gather, for one, is many times slower on some Intel processors than on others."""
    if os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    with open("/proc/cpuinfo", encoding="utf-8") as info:
        return next((line.split(":")[1].strip() for line in info if line.startswith("model name")), platform.processor())

print(f"[turns] {platform.system()}, {processor()}, {os.cpu_count()} processors, median (lowest to highest) of {rounds} rounds; " + "; ".join(f"{k} = {c}" for k, c in enumerate(commits)))
for (test, n, label, unit), by in times.items():
    print(f"[turns] {test.split('.')[-1]}, {label}, {unit}: " + " | ".join(f"{statistics.median(v):.2f} ({min(v):.2f} to {max(v):.2f})" for k, v in sorted(by.items())))
