# ExpressionTests

Scripts that write test files which compare small pieces of C# in a kernel with the same C# in .NET. Change the script and write the file again, never edit the file.

| File | What |
|---|---|
| `gen_expressions.py` | A list of single expressions, each a kernel of its own: conversions, comparisons, `Math`, `MathF`, `BitOperations`. Writes `BackendTestBase.ExpressionsLikeDotNet.cs`. |
| `gen_loops.py` | Loops with constant bounds, whose rounds the compiler counts to unroll them. Writes `BackendTestBase.CountedLoops.cs`. |
| `gen_nested.py <first seed> <kernels> <out.cs>` | Random nested expressions: values wait on the evaluation stack while choices, assignments, `ref` and `out` calls, records, tuples, nullables and pattern matches are computed behind them. `1 64` gives the committed `BackendTestBase.RandomNested.cs`. |

Run `gen_nested.py` with seeds that were not used before after a change to the frontend (`ILGPU/Frontend`), and do not commit those files.
A kernel that ILGPU refuses with a clear message is a gap, a kernel with other values than .NET is a fault.
