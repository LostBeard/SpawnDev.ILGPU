# gen_loops.py <SpawnDev.ILGPU.Demo.Shared/UnitTests/BackendTestBase.CountedLoops.cs> writes that file: loops with constant bounds, whose rounds the compiler counts to unroll them.
# All kinds of variable (int, uint, long, ulong), step (+ - * / << >>, also with a negative constant), comparison (either side), bound (up to the ends of the type) and place of the comparison
# (for; do-while with the new or the old value; a break before the work, after it, or after the work with a branch in it).
# Python runs every candidate with the arithmetic of C# and keeps those that end after 1 to 40 rounds.
import random, sys

PER_KERNEL, KERNELS = 12, 16
random.seed(20261224)
TYPES = {'int': (32, True), 'uint': (32, False), 'long': (64, True), 'ulong': (64, False)}
COMPARE = {'<': lambda a, b: a < b, '<=': lambda a, b: a <= b, '>': lambda a, b: a > b, '>=': lambda a, b: a >= b, '!=': lambda a, b: a != b, '==': lambda a, b: a == b}
SWAP = {'<': '>', '<=': '>=', '>': '<', '>=': '<=', '!=': '!=', '==': '=='}

def wrap(v, bits, signed):
    v &= (1 << bits) - 1
    return v - (1 << bits) if signed and v >> (bits - 1) else v

def step(x, op, c, bits, signed):
    if op == '+': v = x + c
    elif op == '-': v = x - c
    elif op == '*': v = x * c
    elif op == '/': v = abs(x) // abs(c) * (1 if (x < 0) == (c < 0) else -1)
    elif op == '<<': v = x << c
    else: v = x >> c
    return wrap(v, bits, signed)

def rounds(x, op, c, compare, b, form, bits, signed):
    n = 0
    if form in ('for', 'break') and not COMPARE[compare](x, b): return 0
    while n <= 40:
        n += 1; old = x; x = step(x, op, c, bits, signed)
        if not COMPARE[compare](old if form in ('old', 'mid', 'if') else x, b): return n
    return 99

def literal(v, name, bits, signed):
    if signed and v == -(1 << (bits - 1)): return name + '.MinValue'
    return str(v) + {'int': '', 'uint': 'u', 'long': 'L', 'ulong': 'UL'}[name]

def candidate(name):
    bits, signed = TYPES[name]; low, high = (-(1 << (bits - 1)), (1 << (bits - 1)) - 1) if signed else (0, (1 << bits) - 1)
    op = random.choice(['+', '+', '-', '-', '*', '/', '<<', '>>'])
    c = random.choice({'+': [1, 1, 2, 3, 7, -1, -3], '-': [1, 1, 2, 3, 7, -1, -2], '*': [2, 3, -2], '/': [2, 3, 10], '<<': [1, 3, 8], '>>': [1, 3, 8]}[op])
    if c < 0 and not signed: c = -c
    places = [0, 0, 1, 5, 9, 10, 33, 100, 1000, low, low + 5, high, high - 6, high // 2, high // 2 + 1] + ([-1, -3, -10, -100, -1024] if signed else []) + ([1 << 40, 5000000000, 1 << 32] if bits == 64 else [])
    return op, c, random.choice(list(COMPARE)), wrap(random.choice(places) + random.choice([0, 0, 0, 1, 2]), bits, signed), random.choice(places), random.choice(['for', 'for', 'new', 'old', 'break', 'mid', 'mid', 'if']), random.random() < 0.25

loops, seen = [], set()
quota = {}
while len(loops) < PER_KERNEL * KERNELS:
    name = list(TYPES)[len(loops) % 4]; bits, signed = TYPES[name]
    op, c, compare, x, b, form, left = candidate(name)
    n = rounds(x, op, c, compare, b, form, bits, signed); key = (name, op, c < 0, compare, form)
    if n > 40 or (n < 3 and random.random() < 0.95) or quota.get(key, 0) >= 2 or (name, op, c, compare, x, b, form) in seen: continue
    quota[key] = quota.get(key, 0) + 1; seen.add((name, op, c, compare, x, b, form)); loops.append((name, op, c, compare, x, b, form, left, n))
# loops that a rewrite of the formula has to get right, whatever the random choice was
loops[:8] = [('int', '+', -1, '>', 9, 0, 'for', False, 9), ('int', '+', 3, '!=', 0, 9, 'for', False, 3), ('uint', '>>', 1, '!=', 1 << 31, 0, 'for', False, 32), ('uint', '+', 500000000, '<', 0, 3000000000, 'for', False, 6),
             ('ulong', '*', 3, '<', 3, 5000000000, 'for', False, 20), ('long', '<<', 4, '!=', 1, 1 << 40, 'for', False, 10), ('int', '-', -2, '<=', -7, 8, 'new', True, 8), ('ulong', '>>', 1, '>', 1 << 63, 0, 'for', False, 64)]

def text(i, loop):
    name, op, c, compare, x, b, form, left, n = loop; bits, signed = TYPES[name]
    lit = lambda v: literal(v, name, bits, signed); amount = str(c) if op in ('<<', '>>') else lit(c)
    test = f'{lit(b)} {SWAP[compare]} x' if left else f'x {compare} {lit(b)}'
    body = 'h = h * 31 + ' + ('x' if name == 'int' else '(int)x' if bits == 32 else '(int)(x ^ (x >> 32))') + ';'; update = f'x {op}= {amount}'
    if form == 'for': code = f'for ({name} x = {lit(x)}; {test}; {update}) {body}'
    elif form == 'new': code = f'{name} x = {lit(x)}; do {{ {body} {update}; }} while ({test});'
    elif form == 'break': code = f'{name} x = {lit(x)}; while (true) {{ if (!({test})) break; {body} {update}; }}'
    elif form == 'mid': code = f'{name} x = {lit(x)}; while (true) {{ {body} if (!({test})) break; {update}; }}'
    elif form == 'if': code = f'{name} x = {lit(x)}; bool more; do {{ if ((h & 1) == 0) {{ for (int k = h & 3; k >= 0; k--) h = h * 7 + k; }} {body} more = {test}; {update}; }} while (more);'
    else: code = f'{name} x = {lit(x)}; bool more; do {{ {body} more = {test}; {update}; }} while (more);'
    return f'        static int CountedLoop{i}(int h) {{ {code} return h; }}   // {n} round{"s" if n > 1 else ""}'

out = '''using System;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Written by Scripts/ExpressionTests/gen_loops.py. Do not edit by hand.
    // Loops with constant bounds against C#. The compiler counts their rounds and unrolls them; it counted wrong for a step with the other sign (x += -1), for an unsigned bound above int.MaxValue for 64-bit bounds and for a condition that leaves the loop,
    // and the copies of an unrolled loop divided and shifted unsigned variables as signed ones.
    public abstract partial class BackendTestBase
    {
        const int CountedLoopsPerKernel = ''' + str(PER_KERNEL) + ''';

'''
out += '\n'.join(text(i, l) for i, l in enumerate(loops)) + '\n\n'
for k in range(KERNELS):
    out += f'        static int CountedLoops{k}(int which, int h)\n        {{\n            switch (which)\n            {{\n'
    for j in range(PER_KERNEL): out += f'                {"default" if j == PER_KERNEL - 1 else f"case {j}"}: return CountedLoop{k * PER_KERNEL + j}(h);\n'
    out += f'            }}\n        }}\n        static void CountedLoopsKernel{k}(Index1D i, ArrayView<int> h, ArrayView<int> o) => o[i] = CountedLoops{k}(i % CountedLoopsPerKernel, h[i / CountedLoopsPerKernel]);\n\n'
out += '''        [TestMethod]
        public async Task CountedLoops_LikeCSharp() => await RunEmulatedTest(async accelerator =>
        {
            int[] seeds = { 0, 1, -7, 123456789 }; string wrong = ""; int bad = 0;
            using var h = accelerator.Allocate1D(seeds); using var o = accelerator.Allocate1D<int>(seeds.Length * CountedLoopsPerKernel);
            async Task Check(int first, Action<Index1D, ArrayView<int>, ArrayView<int>> kernel, Func<int, int, int> host)
            {
                try { accelerator.LoadAutoGroupedStreamKernel(kernel)((int)o.Length, h.View, o.View); await accelerator.SynchronizeAsync(); }
                catch (Exception e) { bad++; wrong += $" CountedLoopsKernel{first / CountedLoopsPerKernel}: {(e.InnerException ?? e).GetType().Name} {(e.InnerException ?? e).Message};"; return; }
                var got = await o.CopyToHostAsync<int>();
                for (int which = 0; which < CountedLoopsPerKernel; which++)
                    for (int s = 0; s < seeds.Length; s++)
                    {
                        int g = got[s * CountedLoopsPerKernel + which], w = host(which, seeds[s]);
                        if (g != w) { bad++; wrong += $" CountedLoop{first + which}({seeds[s]}) = {g}, C# {w};"; break; }
                    }
            }
'''
for k in range(KERNELS): out += f'            await Check({k * PER_KERNEL}, CountedLoopsKernel{k}, CountedLoops{k});\n'
out += '''            if (bad > 0) throw new Exception($"{bad} loops differ:{wrong}");
        });
    }
}
'''
open(sys.argv[1], 'w', encoding='utf-8', newline='\n').write(out)
print(len(loops), 'loops;', ', '.join(f'{t}: {sum(l[0] == t for l in loops)}' for t in TYPES))
