"""Writes kernels with random control flow (forward gotos, loops with break / continue, gotos out of loops, returns, switches)
as a test file: every backend's result is compared with the kernel run on the CPU accelerator.

    py -3 Scripts/ControlFlowTests/gen_flow_kernels.py <first seed> <kernels> <out.cs> [class suffix]

The committed file is `1 32`. For other seeds use offline.py, which needs no GPU and no test run (do not commit them).
Kind of a kernel by its number: 0 = no loops, no return, 1 = loops, 2 = loops and returns, 3 = returns, no loops. Each block has
its own constant, which may be in the shader once at most. After every 8 kernels' worth of seeds come two more as functions that
return the value (NoInlining): one that takes the view, one that computes its data (the emitters write those differently).
Four more (two kernels, one function of each form) also jump backwards, which gives loops with two entries, and have do-while
loops. The last four do that too and change a local struct on the way, by its fields, as a whole and through helpers. The first group of kernels also runs behind a barrier: WebGPU has another writer for
kernels with barriers."""
import random, re, sys

# What the kernels with a struct share: fields of 1, 4 and 8 bytes, a struct in it, and a helper too big to be inlined at once
STRUCTS = """        public struct FlowPair { public int P; public long Q; }
        public struct FlowState { public int X; public long Y; public byte Z; public FlowPair In; public int W; }

        static void FlowStep(ref FlowState s, ref int x, int v)
        {
            for (int k = 0; k < (v & 3) + 1; k++)
            {
                if ((v & 8) != 0) { s.Y += v * (long)x; s.X ^= k + v; }
                else if ((s.Y & 4) == 0) { s.Z = (byte)(s.Z + v); s.In.Q -= x; }
                else x += s.W;
                if ((s.X & 16) != 0) { s.In = new FlowPair { P = s.In.P + k, Q = s.Y ^ v }; continue; }
                s.W = s.W * 3 + k;
            }
        }

        static int FlowSum(FlowState s) => s.X ^ (int)s.Y ^ (int)(s.Y >> 32) * 5 ^ s.Z << 9 ^ s.In.P * 3 ^ (int)s.In.Q ^ (int)(s.In.Q >> 32) * 7 ^ s.W;
"""

class Gen:
    def __init__(self, seed, back=False, do=False, structs=False):
        self.structs = structs
        self.r = random.Random(seed); self.seed = seed; self.kind = seed % 4; self.back = back; self.do = do or back
        self.loops = self.kind in (1, 2); self.returns = 2 if self.kind in (2, 3) else 0
        self.label = 0; self.var = 0; self.marks = []; self.out = []

    def cond(self, depth=0):
        r = self.r
        if depth < 2 and r.random() < 0.45:
            return f"({self.cond(depth + 1)} {r.choice(['&&', '||'])} {self.cond(depth + 1)})"
        v = r.choice("abc"); w = r.choice("abc")
        return r.choice([f"({v} & 3) == {r.randrange(4)}", f"({v} & 7) < {r.randrange(1, 7)}", f"(({v} ^ {w}) & 5) != 0",
                         f"{v} > {w}", f"({v} & {1 << r.randrange(6)}) != 0", f"d[({v} + {r.randrange(99)}) & 255] < 0"])

    def work(self):
        r = self.r; mark = 1000003 + self.seed * 1009 + len(self.marks) * 7; self.marks.append(mark)
        x, y = r.sample("abc", 2)
        more = [] if not self.structs else r.choice([
            [f"s.Y = s.Y * 3 + {x};"], [f"s.X += {y};", f"s.Y -= {x};"], [f"s.Z = (byte)(s.Z ^ {x});"], [f"FlowStep(ref s, ref {y}, {x});"], [f"FlowStep(ref s, ref {y}, {x});"],
            [f"{y} ^= (int)(s.Y >> 5) + s.Z;"], [f"s.In.Q += {x};", f"{y} -= s.In.P;"], [f"s.In = new FlowPair {{ P = {y}, Q = s.Y + {x} }};"],
            [f"{{ var t = s; t.W ^= {y}; t.Y++; s = t; }}"], [f"{x} += FlowSum(s);"], []])
        return more + [f"{x} = ({x} ^ {mark}) + {y};",
                r.choice([f"{y} += d[({x} + {r.randrange(200)}) & 255] >> 3;", f"{y} = {y} * {r.choice([3, 5, 7])} - {x};", f"{y} ^= {x} << 1;"])]

    def emit(self, ind, s): self.out.append("            " + "    " * ind + s)

    def body(self, ind, loop_depth, outer, n):
        """n labelled blocks; `outer`: labels further on in the enclosing lists"""
        r = self.r; labels = []
        for _ in range(n): labels.append(f"L{self.label}"); self.label += 1
        used = set()
        lines = []
        for k in range(n):
            start = len(self.out)
            for s in self.work(): self.emit(ind, s)
            later = labels[k + 1:]
            if self.loops and loop_depth < 2 and r.random() < (0.45 if loop_depth == 0 else 0.25):
                self.loop(ind, loop_depth, later + outer)
            choice = r.random()
            targets = later * 3 + (outer if loop_depth > 0 else [])
            def jump():
                q = r.random()
                if loop_depth > 0 and q < 0.18: return "continue;"
                if loop_depth > 0 and q < 0.34: return "break;"
                if self.returns and q > 0.86:
                    self.returns -= 1
                    return f"{{ o[i] = a ^ {r.randrange(1000)}{' ^ FlowSum(s)' if self.structs else ''}; return; }}"
                return f"goto {r.choice(targets)};" if targets else None
            if choice < 0.12 and len(later) >= 3:
                cases = r.randrange(3, 5)
                self.emit(ind, f"switch ({r.choice('abc')} & {r.choice([3, 7])})"); self.emit(ind, "{")
                for c in range(cases):
                    j = jump() if r.random() < 0.8 else None
                    if j in ("break;", "continue;"): j = None
                    self.emit(ind + 1, f"case {c}: {j or r.choice('abc') + ' += ' + str(r.randrange(50)) + '; break;'}")
                self.emit(ind, "}")
            else:
                for _ in range(r.choice([1, 1, 2])):
                    j = jump()
                    if j: self.emit(ind, f"if ({self.cond()}) {j}")
                if self.back and r.random() < 0.5: self.emit(ind, f"if (--fuel > 0 && {self.cond()}) goto {r.choice(labels[:k + 1])};")
                if len(later) >= 2 and r.random() < 0.4: self.emit(ind, f"goto {r.choice(later[1:])};")
            lines.append(start)
        text = "\n".join(self.out)
        for k in reversed(range(n)):   # labels only where used: an unused one is a warning
            if f"goto {labels[k]};" in text: self.out.insert(lines[k], "            " + "    " * (ind - 1) + labels[k] + ":")

    def loop(self, ind, loop_depth, outer):
        r = self.r; v = f"n{self.var}"; self.var += 1; kind = r.randrange(4 if self.do else 3); limit = f"({r.choice('abc')} & 3) + 1"
        n = r.randrange(2, 5)
        if kind == 0:
            self.emit(ind, f"for (int {v} = {limit}; {v} > 0; {v}--)"); self.emit(ind, "{")
            self.body(ind + 1, loop_depth + 1, outer, n); self.emit(ind, "}")
        elif kind == 1:
            self.emit(ind, f"int {v} = {limit};"); self.emit(ind, f"while ({v} > 0)"); self.emit(ind, "{"); self.emit(ind + 1, f"{v}--;")
            self.body(ind + 1, loop_depth + 1, outer, n); self.emit(ind, "}")
        elif kind == 3:
            self.emit(ind, f"int {v} = {limit};"); self.emit(ind, "do"); self.emit(ind, "{")
            self.body(ind + 1, loop_depth + 1, outer, n); self.emit(ind, f"}} while (--{v} > 0{r.choice(['', f' && {self.cond()}', f' && {self.cond()}'])});")
        else:
            self.emit(ind, f"int {v} = {limit};"); self.emit(ind, "while (true)"); self.emit(ind, "{"); self.emit(ind + 1, f"if (--{v} < 0) break;")
            self.body(ind + 1, loop_depth + 1, outer, n); self.emit(ind, "}")

    def function(self, with_view):
        """The same as a function that returns the value, with a kernel that calls it."""
        text = self.kernel().split("\n", 2)[2].rsplit("\n", 1)[0]
        text = re.sub(r"\{ o\[i\] = ([^;]*); return; \}", r"{ return \1; }", text)
        text, n = re.subn(r"o\[i\] = ([^;]*);$", r"return \1;", text); assert n == 1
        if not with_view: text = re.sub(r"d\[([^\[\]]*) & 255\]", r"(((\1) & 255) * 73856093 ^ 19349663)", text)
        return "\n".join(["        [MethodImpl(MethodImplOptions.NoInlining)]",
            f"        static int FlowFunction{self.seed}(int i{', ArrayView<int> d' if with_view else ''})", "        {", text, "        }", "",
            f"        static void FlowKernel{self.seed}(Index1D i, ArrayView<int> d, ArrayView<int> o) =>",
            f"            o[i] = FlowFunction{self.seed}(i{', d' if with_view else ''});"])

    def kernel(self):
        self.body(1, 0, [], self.r.randrange(6, 10) if self.kind in (0, 3) else self.r.randrange(4, 7))
        head = [f"        static void FlowKernel{self.seed}(Index1D i, ArrayView<int> d, ArrayView<int> o)", "        {",
                f"                int a = d[i & 255], b = d[(i * 7 + {self.seed}) & 255], c = i;"]
        if self.back: head.append("                int fuel = 12;")
        if self.structs: head.append("                var s = new FlowState { X = b, Y = i * 0x123456789L, Z = 7, W = i };")
        return "\n".join(head + self.out + [f"                o[i] = a ^ (b * 31) ^ (c * 17){' ^ FlowSum(s)' if self.structs else ''};", "        }"])

def main():
    first, count, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; suffix = sys.argv[4] if len(sys.argv) > 4 else ""
    gens = []; kernels = []
    for s in range(first, first + count):
        g = Gen(s); kernels.append(g.kernel()); gens.append(g)
    for s in range(first + count, first + count + count // 8 * 2):
        g = Gen(s); kernels.append(g.function(s % 2 == 0)); gens.append(g)
    for s in range(first + len(gens), first + len(gens) + 4):
        g = Gen(s, back=True); kernels.append(g.kernel() if s % 4 < 2 else g.function(s % 2 == 0)); gens.append(g)
    for s in range(first + len(gens), first + len(gens) + 4):
        g = Gen(s, back=True, structs=True); kernels.append(g.kernel() if s % 4 < 2 else g.function(s % 2 == 0)); gens.append(g)
    tests = []
    for k in range(0, len(gens), 8):
        part = gens[k:k + 8]
        rows = "\n".join(f"            await FlowCheck(accelerator, FlowKernel{g.seed}, nameof(FlowKernel{g.seed}), new[] {{ {', '.join(map(str, g.marks))} }});" for g in part)
        tests.append(f"        [TestMethod]\n        public async Task RandomControlFlow{suffix}_{part[0].seed}_{part[-1].seed}() => await RunTest(async accelerator =>\n        {{\n{rows}\n        }});")
    plain = [g for g, k in zip(gens, kernels) if "FlowFunction" not in k and not g.back]
    # inlined: as a function of its own the kernel would have no barrier
    kernels = ["        [MethodImpl(MethodImplOptions.AggressiveInlining)]\n" + k if g in plain else k for g, k in zip(gens, kernels)]
    kernels += [f"        static void FlowBarrierKernel{g.seed}(ArrayView<int> d, ArrayView<int> o) => FlowKernel{g.seed}(BehindABarrier(), d, o);" for g in plain]
    for k in range(0, len(plain), 8):
        part = plain[k:k + 8]
        rows = "\n".join(f"            await FlowCheckBehindABarrier(accelerator, FlowBarrierKernel{g.seed}, FlowKernel{g.seed}, nameof(FlowKernel{g.seed}));" for g in part)
        tests.append(f"        [TestMethod]\n        public async Task RandomControlFlow{suffix}_BehindABarrier_{part[0].seed}_{part[-1].seed}() => await RunTest(async accelerator =>\n        {{\n"
            f"            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException(\"WebGL has no barriers\");\n{rows}\n        }});")
    text = f"""// Written by Scripts/ControlFlowTests/gen_flow_kernels.py {first} {count}: change the script, not this file.
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

#pragma warning disable CS0162 // unreachable code: a random goto may skip a block for good
#pragma warning disable CS0164 // unreferenced label

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{{
    // Random control flow against the kernel run on the CPU accelerator: forward gotos, loops with break and continue, gotos out
    // of loops, returns, switches; the last ones as functions that return a value. The checks are FlowCheck and FlowCheckBehindABarrier in BackendTestBase.StructuredJoins.cs.
    public abstract partial class BackendTestBase
    {{
{STRUCTS}
{chr(10).join(k + chr(10) for k in kernels)}
{(chr(10) + chr(10)).join(tests)}
    }}
}}
"""
    open(out, "w", encoding="utf-8", newline="\r\n").write(text)
    print(len(gens), "kernels,", text.count("\n"), "lines")

if __name__ == "__main__": main()
