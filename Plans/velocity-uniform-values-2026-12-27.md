# Velocity: values that are the same in every lane (2026-12-27, Data)

TJ approved: processor speed for ML comes from Velocity, not from AVX2 written by hand. Tuvok's half is kernels without barriers and with a layout for eight lanes, mine is the generated code.

## Where it stands (Tuvok, Yoda, 12 logical processors, one matrix of 16384 x 4096, median of 15)
| | Q8_0 | Q4_0 |
|---|---|---|
| the library's kernel today (six barriers) | 97 ms | 248 ms |
| `InterleavedImpl`, no barrier, a lane a row | 37.4 ms | 29.3 ms |
| `InterleavedGroupsImpl`, the same with a work group for eight rows | 37.9 ms | |
| the same layout by hand in AVX2 | 2.20 ms | 1.77 ms |

(Second run, 17:05.) A launch costs 1.5 to 2.9 us there, and the form with groups costs nothing measurable. So about 17 times lie in the code that Velocity makes of `InterleavedImpl`. That kernel (`SpawnDev.ILGPU.ML.DemoConsole/VelocityGemvBench.cs`) is the test case.

## What the generated code does (read in the source, NOT measured yet)
1. No value is known to be the same in all lanes. The loop counters `b` and `j`, `k`, `group * blocks` and every view's pointer are vectors.
2. An element address is a 64-bit multiply and add over all lanes: `Vector256.Multiply` on `long`, twice (AVX2 has no such instruction, .NET puts it together from 32-bit ones), for a factor that is 4.
3. `Load32` finds out at run time whether the lanes' addresses are consecutive, and if not, whether they are all the same: up to six compares and the mask test for each load. `x[k]` is the second case, so it pays for both.
4. The loops: a condition becomes two masks, each edge unites and intersects masks, each phi value is merged under the mask, also when all lanes always go the same way.

The inner loop of Q8_0 has one consecutive load, four loads of one address, four fused multiply-adds, and nothing in it diverges. Q4_0's has eight loads of one address for one consecutive load, so point 3 weighs more there.

## Step 0: measure before building
`DOTNET_JitDisasm` of the kernel's method, instructions of the inner loop counted by the four points above, and a hand-written C# version that adds them one at a time to `ByHand`. Both for Q8_0 and for Q4_0. That says which of 1 to 4 is worth what. If the list above is wrong, the plan changes here.

### First result: the parts by hand (12-27, GitHub, AMD EPYC 7763, one thread, Windows / Linux)
How many times the loop by hand each variant takes, median of three runs. Every variant gives the same bits.

| | Q8_0 | Q4_0 |
|---|---|---|
| by hand | 1.0 | 1.0 |
| points 1 and 2: counters and addresses for each lane | 4.4 / 4.9 | 4.4 / 4.3 |
| and point 3: the checks at each load | 11.4 / 12.3 | 10.1 / 11.4 |
| and point 4: masks and merged loop values | 12.9 / 14.5 | 11.8 / 13.0 |
| point 4 alone, on the loop by hand | 1.7 / 1.8 | 1.8 / 1.8 |

- Addresses and the checks at each load are most of it. Uniform values and consecutive loads (points 1 to 3) come first; the masks bring less than a factor of 2 and come after.
- Tuvok measured 17 times between Velocity without barriers and by hand, on another processor and with all threads. The parts make 12 to 14 here, so the list explains most of it, not surely all.
- **This is my rewriting of what the generated code does, not the generated code.** What that does is below, and it changes the order.

### Second result: the real machine code (12-27, Yoda, .NET 10, `DOTNET_JitDisasm=ILGPULauncher`, `InterleavedImpl` for Q8_0)
The kernels are compiled with full optimization. Two things cost much that were not on the list:
- **5. Most operations are calls.** `AddI32`, `FromScalarU32`, `MultiplyAddU64`, `ShlI32`, `Load32` and so on are marked `AggressiveInlining`, but the JIT refuses: **"too many locals"**, 4,096 times in one run of
  VELGEMV (event MethodJitInliningFailed). It stops inlining in a method with more than 512 locals. Each call passes its vectors through memory: of 767 instructions in the inner loop's range, slow paths included, 323 touch the stack.
- **6. Shifts are done lane by lane** (`ShlI32`, `ShrI32`: eight `shlx`, with an extract and an insert each), although AVX2 has `vpsllvd`, `vpsravd` and `vpsrlvd`. This kernel has seven for each word.
- Yoda's processor has AVX-512VL, so `Vector256.Multiply` on `long` is one instruction there (`vpmullq`). Point 2 costs less there than on the EPYC above.

**New order:** first 6 (small and safe), then 5 (the operations without locals of their own, or their intrinsics emitted directly; fewer locals for the values), measure again, and only then the analysis below.
Both help every Velocity kernel, not only those with uniform values.

### Third result: points 5 and 6 done, and the multiplication of point 2 (12-27, Yoda, VELGEMV, median of 15)
| | before | after |
|---|---|---|
| Q8_0, the library's kernel today | 85 ms | 59 ms |
| Q8_0, `InterleavedImpl` | 36 | 4.6 |
| Q4_0, the library's kernel today | 260 | 140 |
| Q4_0, `InterleavedQ4Impl` | 30 | 4.4 |
| by hand | 2.0 / 1.7 | |

- No call in a kernel is refused any more (4,096 before). What took the locals, per access: the pair of vectors that is an address, and its constructor's two arguments, for each of the four operations that made it. A kernel's own values are 90 to 393 locals.
- 2.3 to 2.6 times are left to the loop by hand. That is what the analysis below can bring for `InterleavedImpl` at most.
- **To measure again:** a launch of up to 64 threads runs as the kernel's own .NET code (`HostLaunchMaxThreads`), from a time when each operation was a call. A launch of 8 threads, each a loop of 8 with 32 multiplications, now takes 0.9 us vectorized and
  2.3 us that way. Kernels with branches (VP9 parser) have to be in that measurement.

### Fourth result: uniform values and uniform branches (12-27, Yoda, VELGEMV, six runs each, median of the medians)
| | before | with uniform values | by hand (AVX2) |
|---|---|---|---|
| Q8_0, a lane a row | 4.58 ms | 2.31 | 1.98 |
| Q8_0, in the file's own bytes, fp16 scales | 4.88 | 2.67 | 1.98 |
| Q4_0, a lane a row | 4.43 | 2.04 | 1.71 |
| Q4_0, in the file's own bytes, fp16 scales | 4.75 | 2.33 | 1.71 |
| Q8_0, the library's kernel today (six barriers) | 56.4 | 62.2 | |
| Q4_0, the library's kernel today (six barriers) | 137.8 | 145.6 | |

- 1.2 to 1.4 times are left to the loop by hand. Consecutive addresses (stage 2) can bring that at most.
- Report tests, best of three: kernels with branches 0.99 to 1.01, sorts 0.95 to 0.99, mathematics 0.97 to 1.03 of the time before.
- **The 7% of the kernel with six barriers, measured again** (12-28, Yoda alone, 23 runs of each build by turns, 15 launches a run; 95% range of the ratio by resampling):
  | | before | with uniform values | ratio |
  |---|---|---|---|
  | Q4_0, median of the medians | 132.5 ms | 133.4 | 1.01 (0.96 to 1.05) |
  | Q4_0, median of the best | 124.1 | 125.7 | 1.01 (0.98 to 1.05) |
  | Q8_0, median of the medians | 56.7 | 63.3 | 1.12 (1.04 to 1.66) |
  | Q8_0, median of the best | 53.6 | 54.5 | 1.02 (1.00 to 1.04) |
  Q4_0 did not get slower. Q8_0 can run as fast as before, but typically takes 61 ms and not 56. Not the JIT: it refuses no kernel in either build (the assumption written here before was wrong).
- **Q8_0 with barriers has two speeds, about 56 and about 95 ms, in both builds: a warm-up** (12-28, 01:05). .NET compiles the code between a kernel's barriers (VelocityGroupBarrier and what calls it) quickly first and well only
  later; a launch takes 95 ms until then, about the first second. With DOTNET_TieredCompilation=0 (18 runs) or 60 launches (4 runs) no median is near 95 ms. Not the choice of the team count: it chose one team in 16 of 16 runs.
  Benchmarks of kernels with barriers: set DOTNET_TieredCompilation=0 or leave out the first second.
- **First try against the warm-up: AggressiveOptimization on the barrier, the group loop and the context's helpers. NOT good enough, not merged** (branch data/velocity-warm). BarrierWarmUp_Report on GitHub, 4 processors, six runs each, ms a launch,
  launches 11 to 50 and later ones: Linux 3.4 and 2.6 before, 2.2 and 2.2 with it; Windows 3.2 and 2.6 before, 3.2 and 3.2 with it in four runs of six (2.6 and 2.6 in two). Before and after ran on different machines of the same kind.
  This kernel does not have the 1.7 times of ML's, so the methods that matter there may be others. Next: list which methods .NET compiles again during the first second of VELGEMV (runtime events MethodLoadVerbose), and try those, on Yoda with ML's kernel.
- **The real cause, found 12-28, 05:25: the JIT does not optimize this kernel at all.** `DOTNET_JitStdOutFile=<file> DOTNET_JitDisasmSummary=1` shows "[Tier-0 switched MinOpts, IL size=62420, code size=162967]" for the kernel with
  six barriers, and FullOpts for all others (3,800 to 5,300 bytes). Above 60,000 bytes of IL .NET compiles a method without optimization, for good, and says nothing. So every operation is a call, and until .NET has compiled those small
  methods well (0.7 to 1.1 s; its background compiler has ILGPU's own compiler in the queue before them) a launch takes 100 ms and not 55. Every run has that phase; the median of 15 launches falls on one side or the other.
  AggressiveOptimization on the barrier does nothing for it (8 launches: 101 and 98 ms, six runs each): data/velocity-warm is dropped.
- What the 62,420 bytes were: 547 shifts by a constant at 24 bytes (a vector of counts, masked, then the shift lane by lane), 5,057 accesses to locals above number 255 at 4 bytes, 2,467 calls that only change a vector's type at 5.
  Branch data/velocity-small-il: a constant shift is one instruction (7 bytes), `CompactILEmitter` gives the most used locals the short numbers and leaves a value on the stack that is stored and loaded once at once.
  The JIT has five such limits (compiler.h of .NET 10, DEFAULT_MIN_OPTS_*): 60,000 bytes, 20,000 instructions, 2,000 blocks, 2,000 locals, 8,000 uses of locals. This kernel had 15,728 instructions and about 7,300 uses.
- **Measured with the shorter code** (12-28, 06:05, Yoda, seven runs of each by turns, median of the medians): the kernel has 40,201 bytes and is optimized. Q8_0 63.1 -> 43.2 ms (60 launches), 99.7 -> 68.8 (the first 8);
  Q4_0 135.1 -> 128.7 and 153.5 -> 145.4. So the missing optimization was a third of Q8_0's time and not the reason for the 20 times to the kernel without barriers. A sampling profile shows the threads of this kernel nearly
  only in SignalAndWait (the sampler prefers such places). What the barriers cost: see `velocity-barrier-groups-2026-11-15.md`. The JIT limits were already
  known from `velocity-jit-method-budget-2026-11-15.md` (no gain on the VP9 loop filter then); here they cost a third.
- Locals of the type their accesses want (branch data/velocity-typed-locals, all tests green): 960 bytes less, the same machine code. Not merged. Block-local values share their locals between integers and floats, so most have no
  type that fits.
- Without that warm-up, 12 runs of each build by turns: Q8_0 1.05 (0.99 to 1.15), Q4_0 1.04 (1.00 to 1.09) times as long with uniform values. A few percent at most; not looked into further.
- `Docs/velocity.md` has times from before the work of 12-27. Measure its two tables again in the same quiet time.
- Each rule of the analysis was left out once; every one is noticed by a kernel of VelocityUniformValuesTests. The rule for irregular loops never applies: VelocityLoopLatches and SingleEntryLoops leave none.

## Design
**An analysis, `VelocityLaneShapes`** (beside `VelocityMasks`), gives every value one of three shapes:
- *uniform*: the same in all active lanes. Constants, kernel parameters, the group and grid sizes; an operation whose operands are all uniform; a load from a uniform address; a phi value whose arguments are uniform and whose edges are chosen by uniform branches.
- *consecutive*: `uniform + lane * constant`. The thread index; sums, differences and products of it with uniform values; element addresses with such an index.
- *varying*: everything else, as today.

A fixed point over the blocks, starting optimistic, so that loop counters come out uniform.

**Emission**
- A uniform value lives in a scalar IL local, computed with scalar IL. It is broadcast where a vector is needed.
- A consecutive address keeps a scalar base. With all lanes active the load is one vector load without any check, otherwise a masked one from the same base (`Avx2.MaskLoad`), and the same for stores.
- A load from a uniform address is one scalar load and a broadcast.
- A uniform branch is a real branch: all active lanes go one way, the target gets the block's mask as it is, and the phi values on the edge are plain moves.

**`i / 8` and `i % 8`**: uniform and consecutive only if a warp begins at a multiple of its size. Velocity chooses the group size of implicitly grouped kernels itself, so that can be guaranteed there; it has to be stated by the entry point, not assumed. With 16 lanes `i / 8` stays varying and takes today's path.
**This can wait**: Tuvok's `InterleavedGroupsImpl` uses an explicit group for eight rows, where `Grid.IdxX` is uniform and `Group.IdxX` consecutive as they stand.

## What must not break
- A value of a loop used after it, when lanes leave at different times, is not uniform outside (the loop-closed locals of `CollectLoopLiveOuts` stay).
- Scalar integer division throws where the vector form gives a result; so do `int.MinValue / -1` and a load by a block without active lanes. A uniform operation runs only in a block that has active lanes, and division keeps the vector path's rules.
- Atomics and operations between threads are never uniform, whatever their operands.
- Barriers: after one, each warp goes on for itself, uniform means "within the warp".
- The method size limits of the JIT (`velocity-jit-method-budget-2026-11-15.md`): scalar locals make methods smaller, not larger.

## Gates
Velocity lanes at 128, 256 and 512 bits; the random kernels (they compare with the plain CPU backend); new tests for each rule above, each seen to fail with that rule taken out; ML's processor lane with checksums; `VELGEMV` before and after. Kernels that diverge must not get slower (LocalWork, VP9 loop filter).

### Fifth result: a matrix that fits in the cache (12-28, GitHub, 4 processors, `RowsOfEight_Report`, best of 40, each test alone)
VELGEMV's matrix (16384 x 4096) gives the loop by hand and the kernel the same 30 GB/s, so it probably measures the memory. This one is 896 x 512 for 64 input rows.

| ms, Windows / Linux | input row from the thread's index | from `Grid.IdxX` | by hand |
|---|---|---|---|
| Vector256 | 6.08 / 6.76 | 2.67 / 3.67 | 1.78 / 2.16 |
| Vector128 | 9.08 / 13.13 | 4.13 / 6.29 | 3.47 / 4.06 |

- ML's `InterleavedRows` takes the row from the thread's index (`m = i / N`): told Tuvok, the change is in the kernel.
- 1.5 to 1.7 times are left on Vector256. In the machine code of the inner loop (Windows, AVX-512VL processor), per turn: four sums merged under the loop's mask, the test whether a lane is active, a test of the same condition before
  each of the four loads of the input, and the sums and the loaded word kept on the stack, partly because their old values stay alive for the merge. How much each costs is not measured.
- ~~Next: a loop that all its lanes leave together needs no merge.~~ Done on 12-28, and it holds for every loop with one header and one latch: a lane that does not take the back edge has left the loop, and behind the loop it reads
  its exit local (`VelocityCodeGenerator.IsDeadInOtherLanes`). By turns on one machine (7 rounds, medians, `velocity-turns.yml`), from `Grid.IdxX`: Vector256 2.96 -> 2.65 ms on Linux, 3.42 -> 3.59 on Windows (3.17 to 4.22, noise);
  Vector128 4.44 -> 4.28 and 5.72 -> 5.44. By hand 1.9 / 2.6 and 3.1 / 4.4. So the merge was only a small part of what is left.
- ~~Next: read the machine code of the inner loop again; left are the test whether a lane is active and the same test before each uniform load.~~ Done on 12-28 (`VelocityActiveBlocks`): 17% less with 8 lanes, 26% with 4.

### Sixth result: stage 2, consecutive values (12-28, `VelocityCodeGenerator.Lines.cs`)
- A value "first lane's number + lane" keeps the first number as a scalar. No fixed point over the phis: the thread index, `Group.IdxX`, the X coordinate of an implicit index, plus and minus uniform values, and element addresses.
- No check for an index that wraps around: an active lane's index is inside the view. A 32-bit index converted to 64 bits counts only as an index itself, and never from `uint`: `(uint)(i - 3)` wraps in lanes that are not active.
- A row of a group can end within a warp: `first + lanes <= Group.Dimension.X` is tested once for each warp, so the rows of 8 x 8 groups are vectors too.
- **The slow way must not be a call.** It almost never ran, but the JIT kept the loop's vectors in memory because of it. With 4 lanes it is inlined, with 8 it is `MaskLoad`, or a gather where a row ends. That gave more than the
  addresses: RowsOfEight from the group's index, 8 lanes, Linux: 4.06 ms before, 2.95 without comparing addresses, 1.51 without the call; Windows 1.98, 1.63, 0.87. The loop by hand takes 1.9 and 3.0, so it is no lower limit.
- Left: with 16 lanes, for bytes and shorts with 8 lanes, and for stores the slow way is still a call. The general `Load32`, for places that do not follow each other, still ends in one as well. Indices that go through a phi
  (`p += n` in a loop) and `2 * i` are no lines yet.

### Seventh result: what a slow kernel of ML showed (12-28)
Tuvok's recurrence of the Gated DeltaNet (`GatedScanKernel` in `VelocityVectorCodeTests`) had 103 of its operations left as calls. What was behind it:
- The JIT's reason is "too many locals", not its budget: it inlines nothing more into a method with 0.9 * 1,024 locals (`lvaHaveManyLocals`; the 512 above are from an older .NET), and a forced inline at the top level is allowed over the budget.
- That was the smaller part. **The code fell through every block, also without lanes**, so the `exp` and `log` of a branch nobody takes were computed each time. Now a block that can run without lanes and has 8 operations or more
  asks first (`VelocityCodeGenerator.EmptyBlocks.cs`), except where it enters, leaves or repeats a loop, or has a barrier or a call: those have to run without lanes, too.
- `exp`, `log` and so on were eight scalar calls. The vector versions compute in `double` (`VecOperations.ttinclude`, region Math). .NET's own ones were no choice: `exp(0)` is 1.0000001 there.
- A method of its own starts unoptimized (tier 0) and stays so for 100 ms and more, while the kernel around it is optimized at once: with the vector versions as plain methods, `exp` was slower than before. `AggressiveOptimization`.
- Left: a jump over a whole branch with several blocks, or with a loop, is still one test for each block.

### Eighth result: launches (12-28)
- Host trials: a launch that measures the slower path gives it a slice (1 ms, or a quarter of the time Velocity needs), not everything. First ten launches of a vector kernel 438 -> 118 ms on Linux. First prompt of chat models on Yoda (Tuvok,
  tokens/s): Gemma 4 E2B 30.6 -> 64.8, Qwen2.5 0.5B 50 -> 165, Dory 4B 6.8 -> 17.5; without any trials 73, 199 and 19.
- Workers look for the next launch for 100 us before they sleep, and a launch wakes only as many as it needs. Yoda, 256 threads: 4.6 -> 1.8 us, after a pause of 50 us 22.6 -> 1.8. Slower there: 65,536 threads without a pause 8.5 -> 10.0 us,
  twelve busy workers without a pause 8.7 -> 10.9. Open.
- **The vector functions broke repeatable results** (Tuvok found it with two identical runs of a language model): a trial gave some threads to .NET's `exp`, which rounds differently. A kernel with one of the nine functions never runs on the host now. The host
  cannot use ours: it runs the kernel's own .NET method, where `MathF.Exp` is a direct call. In the same place: `sin`, `cos` and `pow` left the whole vector to .NET when one lane was out of range, so a last bit depended on the neighbours, even on
  lanes that were not active; and `sin(-0)` and `tanh(-0)` were `+0`. **For the next function: compare the bits of small, large and trial launches and with other neighbours (`SameBits`), not only the distance from the exact value.**

### Thirteenth result: planes and spaces (12-28, `EmitNextGroup`, `EmitFlatCoordinate`)
- `Grid` and `Group` indices divided in each warp, for a kernel over `Index2D` ten times, half of them as vectors, which means lane by lane. Now the kernel's loop counts: the index of the group in each dimension, and the threads of the group that are done. Only kernels that ask for them have the
  counters. In a group of one dimension, which every implicitly grouped kernel has, `Y` and `Z` are the same in all lanes.
- So `Y` and `Z` are flat values (fifth result) whose flag costs nothing: the launch knows it. `y * width + x` is a line. A store is enough to make that worthwhile here; where lanes have to be compared (`i / n`), it still takes a load.
- Left: groups with rows (`Index2D` groups, 2.7 ms for a million threads) divide vectors lane by lane.

### Fourteenth result: which launches run alone (12-28, `VelocityKernel.NoteTime`)
- Tuvok found launches of 1,536 threads at 6.5 instead of 4.0 us. While the workers sleep, a launch of up to 8 us runs alone. Launches that follow each other then never woke them. Now 8 us count only after a pause.
- The estimate was the most of the last launches, also of those with workers. Beside them the caller measures up to ten times too much, and a launch that belongs on the caller (72 threads, 0.6 us) stayed with the workers (1.3). Now only times measured alone count, and after 32 launches with
  workers one begins alone.
- **Measure launches with .NET warmed up.** The first loops of the report took twice as long as later ones with four times the threads, because .NET had not optimized the launch code yet: three explanations and two changes were wrong before `DOTNET_TieredCompilation=0` showed it.

### Twelfth result: no second compilation for kernels that hardly run (12-28, `VelocityKernel.MakeTrial`, `HostKernelAfterSeconds`)
- The question was why a model's first prompt is slower with trials than without. A report with 24 different kernels (`VelocityLaunches_FirstOnes_Report`) says: nearly all of it is launch 1 (4.1 against 7.9 ms), the compilation of the .NET path. The slices of the trials are the rest (0.3 to
  0.4 against 0.13 ms in launches 2, 4, 6 and 8).
- A launch before that begins with a probe: the two blocks Velocity runs in a trial anyway. If the rest would take long, the kernel is compiled at once and the probe is a trial. So a kernel that is a hundred times faster on the host still gets there in its first launch.
- The accelerator keeps its kernels: two loads of the same method are one `VelocityKernel`, with its trials. A test that needs a fresh kernel needs a fresh accelerator or has to run first.
- The counter of the threads left in a group (eleventh result) could be broken without any test failing: no test had groups without barriers that are no multiple of a warp. `VelocityGroups_OfAnySize_RunEveryThreadOnce` has them.

### Twelfth result: a thread takes half a microsecond of work at a time (12-28, `VelocityChunkRunner.GetStep`, `VelocityKernel.ChooseWidePath`)
- Launches of 1,536 threads took 3.6 to 6.8 us, and differently in each start of the program. Three explanations were wrong (the .NET path, the expected time, cache lines). Counters in a throwaway build showed the same decisions in fast and slow starts, only longer chunks: all processors waited for each other at the counter the chunks come from.
- So a thread takes as many chunks at once as make half a microsecond (`StepTicks`), counted from `TicksPerThread`. 1,536 threads 3.9 -> 2.0 us, 6,144 threads 3.9 -> 1.9, `Exp` and `Tanh` 6.5 -> 3.7. Measured again in ML by Tuvok: 3.9 -> 2.3 and 3.9 -> 2.0, no model slower.
- The choice for the host now holds for launches of up to four times the measured size (`HostSizeMargin`). A kernel that was faster there with 72 threads had kept that path for 1,536.
- **Put in counters first.** Each of the three wrong explanations cost more than the counters did.
- Not tested: kernels whose threads need very different times.

### Eleventh result: the calling thread works, and the loop of a kernel has no divisions (12-28, `VelocityChunkRunner`, `VelocityKernelFunctionGenerator`)
- What a launch cost after a pause was the time until a worker was awake (13 to 46 us). The caller could not work itself because of its stack (`VelocityBigFrame`: frames of more than 1 MB). `NoteFrame` measures the real frame: the distance between the stack before the kernel and
  that of a method it calls. A kernel of one line has some hundred bytes, the test's large one 144 KB with 4 lanes. `TryEnsureSufficientExecutionStack` promises 128 KB.
- A launch runs on the caller alone if it is expected to take less than 2 us, or 8 when the workers sleep (`TicksPerThread`, the most of the last launches, slowly forgotten); if it takes longer after all, the workers come after the first chunk.
- **Then large launches were 8 to 20% slower, and it was not the caller**: a variant in which it only waited was as slow. The check whether to measure the frame was in `BeginIteration`, once per warp. So: nothing may be in that loop that can be outside. Two divisions were in it,
  too (`globalIndex % groupDim`, in the loop and in `BeginIteration`); a counter of the threads that are left in the group replaces both. That is where most of the time of light kernels had gone.
- Left: `Grid` and `Group` indices of explicitly grouped kernels still divide in each warp (`EmitGroupIndex`, `EmitGridIndex`).

### Tenth result: scattered reads and writes (12-28, `Load32` ... `Store64` in `VecOperations.ttinclude`)
- 8 lanes. All lanes active: eight plain accesses in one expression. Not all: gather for 4 and 8 bytes, a call for the others and for writes. No branch for each lane, because .NET stops optimizing a method with more than 2,000 blocks.
- Floats 4.36 -> 2.53 ms, doubles 4.55 -> 2.71, floats for two thirds of the lanes 7.04 -> 4.98 (EPYC 7763, Linux). A gather for all lanes was as fast on AMD; plain accesses, because gather is slow on many Intel processors (microcode against Downfall).
- **Who measures writes: give each processor a part of its own.** With all of them writing to the same 4,096 floats the times went from 3.8 to 9.3 ms from run to run, and said nothing.
- `turns.py` prints the processor's name now, and every `[report]` line of a test.
- Left: 16 lanes, and writes for some of the lanes.

### Ninth result: `i / n` and `i % n` (12-28, `VelocityCodeGenerator.Lines.cs`)
- "This can wait" above is over, and no aligned warps are needed: the quotient and the remainder are computed as vectors and compared once. *Flat* (all lanes have the first one's number) is a flag, like "the row does not end within the warp".
  Sums, differences and products of flat values with uniform ones stay flat; what each lane adds is a vector that does not change in an inner loop. A flat read is one scalar read and a broadcast if the flag is set, else a gather.
- RowsOfEight with the row from the thread's index: 7.18 -> 1.43 ms (Windows, 8 lanes), from the group's index 1.09. Medians in the changelog.
- Only values that lead to a read get the comparison (`LeadsToLoad`), so a remainder used for a condition costs nothing more.
- Left: `(t + e) * C + c` with `t = i / C, c = i % C` is `i + e * C` and could be a line without a flag; stores to flat places; 16 lanes still end in a call when the flag is not set.
