"""compare_screens.py <old run folder> <new run folder>

Compares two outputs of Screen for the same assembly and options, one per ILGPU version: kernels whose status changed, shaders whose
text changed, and the sizes. Exit code 1: a kernel that gave a shader with the old version gives none with the new one, or nothing was
generated at all. Not counted: an ungrouped kernel with functions of a group in OpenCL C. Up to 5.4.100 the screen's device had them built
in; one without them needs shared memory, which such a kernel does not have, as on CUDA.
"""
import pathlib, sys


def rows(folder):
    lines = (folder / "results.tsv").read_text(encoding="utf-8").splitlines()
    head = lines[0].split("\t")
    return {r["id"]: r for r in (dict(zip(head, l.split("\t"))) for l in lines[1:])}


def shaders(folder):
    return {f.name: f.read_bytes().replace(b"\r\n", b"\n") for x in ("*.wgsl", "*.glsl", "*.ptx", "*.cl") for f in folder.glob(x)}


old, new = (pathlib.Path(a) for a in sys.argv[1:3])
a, b, sa, sb = rows(old), rows(new), shaders(old), shaders(new)
both = a.keys() & b.keys()
for name, r, s in (("old", a, sa), ("new", b, sb)):
    count = {}
    for x in r.values(): count[x["status"]] = count.get(x["status"], 0) + 1
    print(f"{name}: {len(r)} kernels, " + ", ".join(f"{v} {k}" for k, v in sorted(count.items())) + f"; {len(s)} shaders, {sum(map(len, s.values())):,} bytes")
lost = [i for i in sorted(both) if a[i]["status"] == "OK" != b[i]["status"]]
refused = [i for i in lost if any(n.endswith(".cl") for n in sb) and b[i]["message"].startswith("Shared memory is not supported by implicitly grouped kernels")]
lost = [i for i in lost if i not in refused]
if refused: print(f"refused as on CUDA, group functions in an ungrouped kernel: {len(refused)}")
won = [i for i in sorted(both) if a[i]["status"] != "OK" == b[i]["status"]]
text = [i for i in sorted(both) if a[i]["status"] == b[i]["status"] == "EXCEPTION" and a[i]["message"][:80] != b[i]["message"][:80]]
bad = [i for i in sorted(b.keys() - a.keys()) if b[i]["status"] in ("CRASHED", "TIMEOUT")]
for title, ids in (("NO SHADER ANY MORE", lost), ("a shader now", won), ("another exception", text), ("new kernel, crashed or timed out", bad)):
    if ids: print(f"{title}: {len(ids)}")
    for i in ids[:40]: print(f"  {i}: {a.get(i, b[i])['status']} -> {b[i]['status']} {b[i]['exception_type']} {b[i]['message'][:160]}")
same = sa.keys() & sb.keys()
changed = sorted((n for n in same if sa[n] != sb[n]), key=lambda n: len(sa[n]) - len(sb[n]))
print(f"text: {len(same) - len(changed)} the same, {len(changed)} changed, {len(sb.keys() - sa.keys())} new, {len(sa.keys() - sb.keys())} gone; "
      f"changed ones {sum(len(sa[n]) for n in changed):,} -> {sum(len(sb[n]) for n in changed):,} bytes")
for n in changed[:12] + [n for n in changed[12:][-8:]]: print(f"  {len(sb[n]) - len(sa[n]):+8,} bytes of {len(sa[n]):,}  {n}")
sys.exit(1 if lost or bad or not sb else 0)
