"""Writes kernels with random nested expressions as a test file: values that wait on the evaluation stack while something with branches, side effects
or calls is computed behind them. Each kernel calls a method (every other pair of them is never inlined), and the expected values come from calling the same method in .NET.

    py -3 Scripts/ExpressionTests/gen_nested.py <first seed> <kernels> <out.cs> [suffix]

The committed file is `1 64`. Other seeds find more; do not commit them. Written after ILGPU counted the values on the stack wrong behind calls on classes
without fields (`EqualityComparer<T>`, `object`), which gave wrong numbers without an error (5.4.98)."""
import random, sys

HELPERS = """        public record struct NestPoint(int X, float Y);
        public record struct NestDeep(NestPoint P, long Z, byte B);
        [Flags] public enum NestFlags { None, A = 1, B = 2, C = 4 }
        public struct NestState { public int X; public long Y; public byte Z; public int Add(int v) { X += v; Y ^= v; return X - Z; } public readonly int Peek(int v, long w) => X * v + (int)(Y ^ w); }

        static int NestAdd3(int x, int y, int z) => x - y * 3 + z * 7;
        static int NestMixed(int x, long y, bool z, float w) => z ? x + (int)y : (int)w - x;
        static int NestOut(int x, out int y) { y = x ^ 21; return x + 5; }
        static int NestRef(ref int x, int y) { int old = x; x = y + (old & 3); return old; }
        static int NestIn(in NestDeep d, int x) => d.P.X * x + (int)d.Z;
        static T NestPick<T>(bool first, T x, T y) where T : unmanaged => first ? x : y;
        static bool NestSame<T>(T x, T y) where T : unmanaged, IEquatable<T> => x.Equals(y);
        static int NestHash<T>(T x, int y) where T : unmanaged => y - x.GetHashCode();
        static int NestOrder<T>(T x, T y) where T : unmanaged, IComparable<T> => x.CompareTo(y) < 0 ? 3 : x.CompareTo(y) > 0 ? 5 : 7;
        static int NestKind<T>(T x, int y) where T : unmanaged => x is int i ? i - y : x is long l ? (int)(l >> 3) + y : x is NestPoint { X: > 9 } p ? p.X : typeof(T) == typeof(float) ? y * 2 : y;
        [MethodImpl(MethodImplOptions.NoInlining)] static int NestFar(int x, NestPoint y, long z) => (x & 1) == 0 ? y.X + (int)z : x ^ (int)y.Y;
"""

class Gen:
    def __init__(self, seed): self.r = random.Random(seed * 7919 + 13); self.names = 0

    def pick(self, *options): return self.r.choice(options)()
    def leaf_int(self):
        r = self.r
        return r.choice(["a", "b", "c", "a", "b", "s.X", "p.X", "d.P.X", "(int)l", "(int)u", str(r.randrange(-9, 60)), f"t[{r.randrange(8)}]"])

    def int(self, n):
        if n <= 0 or self.r.random() < 0.08: return self.leaf_int()
        i, l, b, r, m = (lambda: self.int(n - 1)), (lambda: self.long(n - 1)), (lambda: self.bool(n - 1)), self.r, n - 1
        v = r.choice("abc")
        def out(): self.names += 1; q = f"q{self.names}"; return f"(NestOut({i()}, out int {q}) {r.choice('+-^')} {q})"
        def switch():
            k = r.randrange(3)
            if k == 0: return f"(({i()} & 3) switch {{ 0 => {i()}, 1 => {i()}, 2 => {i()}, _ => {i()} }})"
            if k == 1: return f"({i()} switch {{ > 20 => {i()}, 3 or 4 or 5 => {i()}, < -4 => {i()}, _ => {i()} }})"
            return f"({self.point(m)} switch {{ {{ X: > 7 }} => {i()}, {{ Y: < 90f }} => {i()}, _ => {i()} }})"
        return r.choice([
            lambda: f"({i()} {r.choice(['+', '-', '*', '^', '&', '|'])} {i()})", lambda: f"({i()} {r.choice(['+', '-', '^'])} {i()})",
            lambda: f"({i()} / (({i()} & 7) + 1))", lambda: f"({i()} {r.choice(['<<', '>>', '>>>'])} ({i()} & 15))",
            lambda: f"({b()} ? {i()} : {i()})", lambda: f"({b()} ? {i()} : {i()})", switch, out,
            lambda: f"{v}{r.choice(['++', '--'])}", lambda: f"{r.choice(['++', '--'])}{v}", lambda: f"({v} {r.choice(['=', '+=', '-=', '^=', '*='])} {i()})",
            lambda: f"t[{i()} & 7]", lambda: f"(t[{i()} & 7] {r.choice(['=', '+=', '^='])} {i()})", lambda: f"t[{i()} & 7]{r.choice(['++', '--'])}",
            lambda: f"(s.X {r.choice(['=', '+='])} {i()})", lambda: f"s.Add({i()})", lambda: f"s.Peek({i()}, {l()})",
            lambda: f"NestAdd3({i()}, {i()}, {i()})", lambda: f"NestMixed({i()}, {l()}, {b()}, ({i()} & 1023))", lambda: f"NestRef(ref {v}, {i()})", lambda: f"NestIn({self.deep(m)}, {i()})",
            lambda: f"NestPick({b()}, {i()}, {i()})", lambda: f"NestPick({b()}, {self.point(m)}, {self.point(m)}).X",
            lambda: f"NestHash({self.value(m)}, {i()})", lambda: f"NestAdd3({i()}, {self.value(m)}.GetHashCode(), {i()})", lambda: f"({i()} ^ {self.value(m)}.GetHashCode())",
            lambda: f"NestOrder({i()}, {i()})", lambda: f"NestOrder({l()}, {l()})", lambda: f"NestKind({self.value(m)}, {i()})", lambda: f"NestFar({i()}, {self.point(m)}, {l()})",
            lambda: f"({i()}).CompareTo({i()})", lambda: f"Math.Max({i()}, {i()})", lambda: f"Math.Min({i()}, {i()})",
            lambda: f"(({b()} ? (int?){i()} : null) ?? {i()})", lambda: f"(({b()} ? (int?){i()} : null) + {i()}).GetValueOrDefault({i()})", lambda: f"({i()}, {l()}, {i()}).Item{r.choice('13')}",
            lambda: f"(int){l()}", lambda: f"((byte){i()} + (sbyte){i()})", lambda: f"(int)({self.pointvar()}.Y * 2f)"])()

    def value(self, n): return self.r.choice([lambda: f"({self.int(n)})", lambda: f"({self.long(n)})", lambda: self.point(n), lambda: self.deep(n), lambda: f"((float)({self.int(n)} & 4095))"])()
    def pointvar(self): return self.r.choice(["p", "d.P"])

    def long(self, n):
        r = self.r
        if n <= 0: return r.choice(["l", "s.Y", "d.Z", "(long)a", "u", "7L"])
        i, l = (lambda: self.int(n - 1)), (lambda: self.long(n - 1))
        return r.choice([lambda: f"({l()} {r.choice(['+', '-', '*', '^'])} {l()})", lambda: f"({i()} * (long){i()})", lambda: f"({self.bool(n - 1)} ? {l()} : {l()})", lambda: f"(l {r.choice(['=', '+=', '^='])} {l()})",
            lambda: "l++", lambda: f"({l()} {r.choice(['<<', '>>'])} ({i()} & 31))", lambda: f"(long)(uint){i()}", lambda: f"NestPick({self.bool(n - 1)}, {l()}, {l()})", lambda: f"(s.Y ^= {l()})"])()

    def bool(self, n):
        r = self.r
        if n <= 0: return r.choice(["(a > b)", "((c & 1) == 0)", "(l < 0)", "f", "(p.X != 3)", "(s.Z > 9)"])
        i, l, b, m = (lambda: self.int(n - 1)), (lambda: self.long(n - 1)), (lambda: self.bool(n - 1)), n - 1
        return "(" + r.choice([lambda: f"{i()} {r.choice(['<', '>', '<=', '==', '!='])} {i()}", lambda: f"{l()} {r.choice(['<', '>=', '!='])} {l()}", lambda: f"{b()} && {b()}", lambda: f"{b()} || {b()}", lambda: f"!{b()}",
            lambda: f"{b()} ^ {b()}", lambda: f"{i()} is > 3 and < 40", lambda: f"{self.point(m)} == {self.point(m)}", lambda: f"{self.deep(m)} != {self.deep(m)}", lambda: f"({i()}, {l()}) == ({i()}, {l()})",
            lambda: f"NestSame({i()}, {i()})", lambda: f"NestSame({self.point(m)}, {self.point(m)})", lambda: f"((NestFlags)({i()} & 7)).HasFlag((NestFlags)({i()} & 7))", lambda: f"({i()}, (long){l()}).Equals(({i()}, (long){l()}))",
            lambda: f"f = {b()}", lambda: f"({b()} ? (int?){i()} : null) > {i()}"])() + ")"

    def point(self, n):
        r = self.r
        if n <= 0: return r.choice(["p", "d.P"])
        i = lambda: self.int(n - 1)
        return r.choice([lambda: f"new NestPoint({i()}, {i()} & 255)", lambda: f"({self.bool(n - 1)} ? {self.point(n - 1)} : {self.point(n - 1)})", lambda: f"(p = {self.point(n - 1)})", lambda: f"({self.pointvar()} with {{ X = {i()} }})", lambda: "p"])()

    def deep(self, n):
        r = self.r
        if n <= 0: return "d"
        return r.choice([lambda: f"new NestDeep({self.point(n - 1)}, {self.long(n - 1)}, (byte){self.int(n - 1)})", lambda: f"(d with {{ Z = {self.long(n - 1)} }})", lambda: f"({self.bool(n - 1)} ? {self.deep(n - 1)} : d)", lambda: "d"])()

    def statements(self, ind, count, depth):
        r = self.r; pad = "            " + "    " * ind; out = []
        for _ in range(count):
            k = r.random()
            if k < 0.16 and ind < 2:
                out += [f"{pad}if {self.bool(depth - 1)}", pad + "{"] + self.statements(ind + 1, r.randrange(1, 3), depth - 1) + [pad + "}"]
                if r.random() < 0.6: out += [pad + "else", pad + "{"] + self.statements(ind + 1, r.randrange(1, 3), depth - 1) + [pad + "}"]
            elif k < 0.28 and ind < 2:
                self.names += 1; v = f"n{self.names}"
                out += [f"{pad}for (int {v} = 0; {v} < {r.randrange(2, 5)}; {v}++)", pad + "{"] + self.statements(ind + 1, r.randrange(1, 3), depth - 1)
                if r.random() < 0.3: out.append(f"{pad}    if {self.bool(1)} {r.choice(['break', 'continue'])};")
                out.append(pad + "}")
            else:
                out.append(pad + r.choice([lambda: f"{r.choice('abc')} {r.choice(['=', '+=', '^='])} {self.int(depth)};", lambda: f"t[{self.int(1)} & 7] {r.choice(['=', '+='])} {self.int(depth)};", lambda: f"l {r.choice(['=', '+='])} {self.long(depth)};", lambda: f"p = {self.point(depth)};",
                    lambda: f"d = {self.deep(depth)};", lambda: f"f = {self.bool(depth)};", lambda: f"u ^= (uint){self.int(depth)};", lambda: f"s.Z = (byte){self.int(depth)};", lambda: f"(a, b) = ({self.int(depth - 1)}, {self.int(depth - 1)});"])())
        return out

def main():
    first, count, path = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; suffix = sys.argv[4] if len(sys.argv) > 4 else ""
    methods, tests = [], []
    for seed in range(first, first + count):
        g = Gen(seed); body = g.statements(0, g.r.randrange(3, 6), 3 + seed % 2)
        alone = seed // 2 % 2 == 1   # a function of its own: the shader generators have other code for those than for the kernel's body
        methods.append("\n".join((["        [MethodImpl(MethodImplOptions.NoInlining)]"] if alone else []) + [f"        static int Nest{seed}(int a, int b)", "        {", "            unchecked", "            {", "            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };",
            "            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;"] + body +
            ["            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;", "            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];", "            return sum;", "            }", "        }", "",
            f"        static void NestKernel{seed}(Index1D i, ArrayView<int> o) => o[i] = Nest{seed}(i % 11 - 2, i * 7 % 23);", ""]))
    for k in range(first, first + count, 8):
        last = min(k + 8, first + count) - 1
        rows = "\n".join(f"            await NestCheck(accelerator, wrong, NestKernel{s}, Nest{s}, {s});" for s in range(k, last + 1))
        tests.append(f"        [TestMethod]\n        public async Task RandomNested{suffix}_{k}_{last}() => await RunTest(async accelerator =>\n        {{\n            var wrong = new List<string>();\n{rows}\n            if (wrong.Count > 0) throw new Exception($\"{{wrong.Count}} of {last - k + 1} kernels: {{string.Join(\"; \", wrong)}}\");\n        }});\n")
    text = f"""// Written by Scripts/ExpressionTests/gen_nested.py {first} {count}: change the script, not this file.
using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

#pragma warning disable CS0162, CS0219, CS0675, CS0184, CS1717, CS1718, CS8518, CS8519, CS8520, CS8794 // code that is never reached, a sign that is extended, a test that is always true: it is random

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{{
    // Random nested expressions against the same method in .NET: values wait on the evaluation stack while choices, assignments, calls, comparisons of records and tuples are computed behind them.
    public abstract partial class BackendTestBase
    {{
{HELPERS}
        static async Task NestCheck(Accelerator accelerator, List<string> wrong, Action<Index1D, ArrayView<int>> kernel, Func<int, int, int> method, int number)
        {{
            const int n = 253;
            try
            {{
                using var o = accelerator.Allocate1D<int>(n);
                accelerator.LoadAutoGroupedStreamKernel(kernel)(n, o.View); await accelerator.SynchronizeAsync();
                var got = await o.CopyToHostAsync<int>(); int bad = 0, first = -1;
                for (int i = 0; i < n; i++) if (got[i] != method(i % 11 - 2, i * 7 % 23)) {{ if (first < 0) first = i; bad++; }}
                if (bad > 0) wrong.Add($"kernel {{number}}: {{bad}} of {{n}} values differ, the first at {{first}}: {{got[first]}}, .NET gives {{method(first % 11 - 2, first * 7 % 23)}}");
            }}
            catch (Exception e) {{ while (e.InnerException != null) e = e.InnerException; wrong.Add($"kernel {{number}}: {{e.GetType().Name}} {{(e.Message.Length > 200 ? e.Message[..200] : e.Message).ReplaceLineEndings(" ")}}"); }}
        }}

{chr(10).join(methods)}
{chr(10).join(tests)}    }}
}}
"""
    open(path, "w", encoding="utf-8", newline="\r\n").write(text); print(count, "kernels,", text.count("\n"), "lines,", len(text), "characters")

if __name__ == "__main__": main()
