# SpawnDev.ILGPU Changelog

This file tracks notable changes per release. The README's "Recent Highlights" section links here for the full version history.
## 5.4.105 (forks 2.4.60) - not released

- **New (CUDA): a buffer that grows and shrinks where it is.** `cudaAccelerator.AllocateGrowing1D<T>(length, mapped)` reserves the addresses of the full length and puts memory behind the first elements only; `Grow(length)` adds to it and
  `Shrink(length)` gives back. Nothing is copied, and views, launched kernels and recorded graphs stay valid: for what has a largest size that is rarely needed, such as the memory of a long chat. 512 MB more take 3 to 5 ms, giving them back 5 to 7
  (RTX 2060, Windows); kernels are as fast as on an ordinary buffer. `accelerator.SupportsGrowingBuffers()` says whether it works. A kernel that reaches behind the memory ends the CUDA context, as with every illegal address; copies and fills throw.
  Tests `GrowingBuffer_*`.
- **New: `MemoryBuffer.HeldBytes`,** the device memory behind a buffer now. The same as `LengthInBytes`, but for a growing buffer.

## 5.4.104 (forks 2.4.59) - 2027-01-01

- **Fixed (WebGPU in Safari and on every iPhone): the memory of destroyed buffers comes back before more is needed.** WebKit keeps it until the bind groups that named the buffers are garbage collected, and does not hurry: an iPhone that
  loaded a large model again held both and froze. After 128 MB of destroyed buffers `SynchronizeAsync` now has the browser collect, which takes 10 to 100 ms (`WebGPUBackend.CollectAfterDestroyedBytes`). A collection that does not come within 1.5 s is tried again after 32 MB more, and what it left stays counted. An app that frees much and then
  allocates much should wait for the device between the two. Found by Worf (BrainSpawn). Test `WebGPU_MuchDestroyed_TheBrowserCollectsItsGarbage`.
- **`WebGPUBufferAccounting.PeakBytes`, `ResetPeak()` and `DestroyedBytes`:** the most that was held at one time, with what WebKit still holds of destroyed buffers. What an iPhone has to bear.
- **Fixed (WebGPU): a device that the browser takes away with the reason "destroyed" counts as lost.** Safari on an iPhone gives this reason when it takes the device for its memory. `IsDeviceLost` stayed false and
  `DeviceLost` did not come, so an app waited for ever. Only our own `Dispose` is no loss. Test `WebGPU_ADeviceThatOthersDestroy_CountsAsLost`.
- **Fixed (WebGPU): `MaxStorageBufferBindings` is what the device was granted.** On an app's own device (`CreateFromExternalDevice`) it was always 10, and on a default device the adapter's number, although both can grant
  only 8. Test `WebGPU_MaxStorageBufferBindings_IsWhatTheDeviceWasGranted`.
- **Faster (WebGPU): kernels that read through sub-views in a loop.** The offsets of the buffer and the views are added up before the index is, so that the shader compiler can take that sum out of the loop. An attention kernel with 16
  sub-views, Chrome on an RTX 4070: 1,942 -> 1,792 us. Kernels without sub-views are written as before. Test `SubViews_ReadInALoop_OverViewsWithAnOffset`.

## 5.4.103 (forks 2.4.59) - 2026-12-31

- **Fixed: a large kernel could end the process with a stack overflow while it was compiled.** A value that is loaded early and read late was looked up with one nested call for every block between. A kernel with thousands of packed dot
  products (`IntrinsicMath.Dot4U8Packed`) has thousands of such blocks. The lookup is a loop now along blocks that follow each other. Test `Kernel_WithManyInlinedCalls_NeedsNoDeepStack`.
- **New: `IntrinsicMath.Fast.Div(float, float)`**, the hardware's division chosen per call, for kernels that need no correctly rounded one: within 4 ulp (test `FastDiv_WithinBound`).
- **WebGPU: a recorded launch can get another number of groups** (`WebGPUDispatchPlan.PatchGroupsAsync`). A step whose work grows is recorded with room for the most and launches the groups that have something to do. Tests
  `DispatchPlan_PatchGroups_LaunchesThatMany` and `StoppablePlan_*`.
- **Fixed (CUDA): a variable that `CudaAsm.Emit(..., out x)` writes lost the values the kernel assigns to it itself.** `float x = 0; if (p) CudaAsm.Emit(..., out x);` and `CudaAsm.Emit(..., out x); x = x + 1;` gave wrong
  results without an error. An output into a new name that nothing else assigns was right. Several statements can write one variable now without a detour through memory. Test `CudaAsm_AVariableOfAStatement_KeepsItsOwnAssignments`.
- **CUDA: `view[i + 3]` is the address of `view[i]` and a fixed distance,** where every constant distance had an index and an address of its own. For loads and stores only. On an RTX 4070 SpawnDev.ILGPU.ML writes up to 1.6 % faster; Llama 3.1 8B Q4_K_M reads a prompt 4.6 % faster, Qwen3 1.7B Q8 up to 1.8 % slower. Test
  `FixedDistances_FromOneAddress_ReachTheRightElements`.
- **WebGPU: a buffer that is destroyed takes its bind groups along.** Safari keeps the memory of a destroyed buffer while a bind group refers to it, and the batch's cache kept up to 16,384 of them, so a run that destroys buffers could
  grow until the page ended. Test `BindGroupCache_ADestroyedBuffer_TakesItsGroupsAlong`.
- **Fixed (CUDA): recording a graph could end the process.** With `CudaStreamCaptureMode.Global` the driver ends the process with an access violation when any thread, on any accelerator, allocates, frees, waits or page-locks meanwhile:
  a chat that recorded its step and a training beside it. `Global` is now the same as `ThreadLocal`, with which other threads can do all of that, and the graph is the same. On the recording thread itself these calls throw an
  `InvalidOperationException` now instead of ending the process, and what it disposes is released after the recording. Only the thread that began a recording can end it. Tests `CudaGraph_OtherThreadsWork_DuringARecording` and
  `CudaGraph_TheRecordingThread_GetsAnErrorInsteadOfACrash`.
- **Fixed (CUDA): `Accelerator.Synchronize()` on another thread destroyed a recording,** and failed itself. While a stream records, it now waits for the streams one by one. Test `CudaGraph_WaitingForTheAccelerator_DuringARecording_WaitsForAll`.
- **New: `Accelerator.WatchNewObjects()`** counts the buffers, streams and kernels that one flow creates, while others use the same accelerator. Test `WatchNewObjects_CountsThoseOfItsFlow`.
- **`Accelerator.WithDefaultStream` counts for the flow that opened it.** It replaced the default stream of the whole accelerator: when a chat model recorded its step on CUDA and something else on the same accelerator launched from
  another thread, those launches went to the recording stream, and into its graph. Tests `WithDefaultStream_CountsForTheFlowThatOpenedIt` and `CudaGraph_LaunchesOfOtherThreads_StayOutOfTheRecording`.
- **Fixed (WebGPU and WebGL, Safari 26, Blazor WebAssembly with AOT): shaders with wrong names,** which Safari refuses ("unresolved identifier 'v_362'", "redeclaration of '_k_13'"). The likely cause is a fault of Safari's optimizing
  WebAssembly compiler ([WebKit 316918](https://bugs.webkit.org/show_bug.cgi?id=316918)): .NET's text search, which works with vectors, misses characters once it was called often. On Apple's graphics ILGPU now searches its texts one character after
  the other. Other .NET code of an application can meet the same fault. `<WasmEnableSIMD>false</WasmEnableSIMD>` in the application's project builds .NET without vectors. Test `ShaderText_PlainSearch_FindsTheSame`.
- **Cuda: single operations of a recorded graph can be changed between replays** (`CudaStream.BeginCapture(mode, keepOperations: true)`, `CudaGraph.Operations`, `CudaGraphExec.SetLaunch` and `SetCopy`): the arguments and the number of groups of a launch, the addresses and the length of a copy. So a step that differs from the last one only in a position, as when a language model writes, is recorded once and replayed. See [Dispatch plans](Docs/dispatch-plan-capture-replay.md). Tests `CudaGraph_ChangedOperations_MatchOrdinaryLaunches` and `CudaGraph_Operations_AreListedAndGuarded`.
- **WebGPU: a device without memory can be told from a fault in a kernel.** The next wait or read throws a `WebGPUOutOfMemoryException` (an `InvalidOperationException`, as before) when the browser had no memory for a buffer. Chrome on Windows often gives no error on a full card, and gets slow instead. Test `WebGPU_OutOfMemory_IsAnExceptionOfItsOwn`.
- **Fixed (WebGPU): a recorded step did not show a struct argument, or the dimensions of a 2D or 3D view.** `WebGPUDispatchPlan.ScalarSnapshots` had the packed scalars only. A program that finds what changes from step to step by comparing two recordings, as SpawnDev.ILGPU.ML does, missed a position in a struct, and every replayed step used the recorded one. They have snapshots of their own now, so a dispatch can have several. Found by Tuvok. Test `DispatchPlan_StructAndDimensions_AreInTheSnapshots`.
- **Fixed (WebGPU, only with `WebGPUBackend.EnableBindGroupCaching`, which is off by default): a launch with a struct argument, or with a 2D or 3D view, could run with the values of an earlier launch.** Such launches are not cached. Test `BindGroupCache_StructAndDimensions_AreThoseOfTheLaunch`.
- **Fixed (Cuda): a kernel that CUDA refuses hid its own error.** When the accelerator was disposed after it, "invalid resource handle" took the place of the assembler's message. Test `Tests_KernelThatFailsToLoad_KeepsItsErrorAndTheAccelerator`.
- Cuda: a kernel can read and write a page-locked array itself, without a copy (`PageLockedArray1D.ArrayView`). It always could; now it has a test and a place in [Memory and buffers](Docs/memory-and-buffers.md).

## 5.4.102 (forks 2.4.58) - 2026-12-28

- **Fixed (Blazor WebAssembly with AOT): `Reduce` of `Half` could end the page of an application that never calls it,** with `Assertion at ... loader.c:1826`. Mono's AOT compiler makes an instance for `object` of a generic
  call with one open and one fixed type argument, and the delegates of such an instance can end the runtime at any later search for a method. Three calls had that form. How to avoid it in your own code is in
  [Limitations](Docs/limitations.md), and `Scripts/PartlyOpenCalls` finds such calls in a compiled library.
- WebGL: a launch that fails names its kernel and the number of its threads. The error arrives at a later synchronize, often after other kernels, and gave only the number of the output.
  Test `StoreAddress_OneSiteManyElements_RunsOrIsRefusedOnWebGL`.
- Velocity: large kernels run faster. .NET compiles a method of more than 60,000 bytes of IL without any optimization, and does not say so. Kernels are up to a third smaller now: a shift by a constant is one
  instruction, and values take the short forms of IL. ML's kernel for Q8_0 matrices went from 62,420 bytes to 40,201 and runs 1.46 times as fast (63 to 43 ms).
- **Velocity: a branch no lane takes is jumped over.** Its code ran in every case, with only the reads and writes left out, so an expensive branch cost its full time even when no thread ever took it. The recurrence of a Gated
  DeltaNet with such a branch: 298 to about 35 ms on Linux, 325 to about 20 on Windows (GitHub, 4 processors). Test `VelocityKernel_AnArmNoLaneTakes_CostsNoTime_Vector256`.
- **Velocity: `Exp`, `Exp2`, `Log`, `Log2`, `Log10`, `Sin`, `Cos`, `Tanh` and `Pow` of `float` are computed for whole vectors**, 1.5 to 4.6 times faster than one lane at a time, and closer to the exact value: of 7.3 million numbers from the
  whole range of `float`, each result of `Exp`, `Log` and `Tanh` is the nearest `float`, which .NET's `MathF` misses for 29 to 6,802 of them. **Results can differ in the last bit from earlier versions and from the CPU backend.** Large angles and
  powers of negative numbers still go lane by lane. A kernel with one of these functions always runs as vector code, also in a small launch: as .NET code it would give other last bits. So the same number has the same result in every launch.
  Tests `VelocityMath_MatchesDouble_*` and `VelocityMath_SameNumber_SameBits_*` (27 functions).
- Velocity: while it measures whether a kernel is faster as .NET code, a launch gives that path only a slice when it is the slower one. Whole launches ran there, a hundred times slower for matrix kernels: a chat model's first prompt took
  three times as long. The first ten launches of a kernel made for vectors: 438 to 118 ms on Linux, 440 to 186 on Windows. Test `VelocityKernel_FirstLaunches_AreNotSlowedByTheTrials_Vector256`.
- **Velocity: kernels over `Index2D` and `Index3D` take 60 to 87% less time when they do little in each thread.** The place of a thread was computed with several divisions for every 4 or 8 threads, some of them lane by lane; it is counted now. And an element at `y * width + x`, or at an
  index of an `ArrayView2D`, is read and written with its neighbours as one vector. A million threads that scale a number each (GitHub, medians of 5 rounds by turns, in two steps on different processors): with 4 lanes 3.1 to 1.4 and 1.4 to 0.8 ms on Linux, 3.7 to 1.4 and 1.7 to
  0.8 on Windows; with 8 lanes 2.7 to 0.6 and 0.6 to 0.45. Tests `VelocityGroups_OfThreeDimensions_HaveTheirCoordinates`, and `PlaneElements` and `SpaceElements` in `VelocityUniformValues_MatchTheCpu_*`.
- **Velocity: a kernel is compiled for the .NET path only when it has used some time.** To measure which path is faster, each kernel was compiled a second time in its first launch, about 4 to 5 ms. Now it first has to have used four times what such a compilation takes, or a launch has to
  show with its first threads that it will take long (`VelocityAccelerator.HostKernelAfterSeconds`; 0 = in the first launch, as before). Eight launches each of 24 kernels (GitHub, medians of 3 rounds by turns): 234 to 119 ms on Linux, 286 to 140 on Windows, as fast as with the
  trials off. Tests `AdaptiveHostLaunch_*`.
- **Velocity: launches of some thousand short threads take half the time.** All processors took their threads from one counter, in portions so small that they mostly waited for each other there. A processor takes at least half a microsecond of work at a time now: 1,536 threads of a small kernel
  3.9 -> 2.0 us, 6,144 threads 3.9 -> 1.9, 1,536 threads with an exponential function and a hyperbolic tangent 6.5 -> 3.7 (Ryzen with 12 threads).
- Velocity: a kernel that ran small launches as plain .NET code, because that was faster for them, did the same with large ones for its next 1,024 launches or more. 1,536 threads of a small kernel took 10 us each that way instead of
  2.3. That choice holds for launches of up to four times the measured size now; a larger one measures again.
- **Velocity: a launch of a few threads costs about 0.5 us instead of 7, and also after a pause.** The calling thread works on its launch now; it only waited. A launch that is over before a worker could help runs on it alone. The stack of a calling thread can be small, so the first
  launch of a kernel measures the kernel's frame on a worker, and only kernels with a frame of at most 64 KB (`VelocityKernel.FrameBytes`) run on the calling thread. Worker threads look for the next launch for 100 us before they sleep, and a launch wakes only as many of them as it needs.
  GitHub, 4 processors, 72 threads after a pause of 400 us: 20 to 0.5 us on Linux, 26 to 46 before and 0.4 to 0.6 now on Windows. Tests `VelocityLaunches_*`.
- **Velocity: kernels with little work in each thread take 33 to 61% less time.** The loop over the warps of a kernel divided two integers in each turn, 4 or 8 threads. A million threads that scale a number each, with 4 lanes (medians of 5 rounds by turns): 554 to 371 us
  (EPYC 7763), 544 to 282 (Xeon 8573C), 433 to 223 (Xeon 6973P), 401 to 155 (EPYC 9V45).
- **Velocity: kernels that compute their place as `row = i / n, column = i % n` read rows as one value and columns as one vector.** The quotient and the remainder are compared once, not the addresses at each read. A matrix in rows of eight, the input
  row from the thread's index (GitHub, 7 rounds by turns, Windows / Linux): 7.18 to 1.43 / 8.12 to 2.62 ms with 8 lanes and 15.07 to 2.84 / 19.14 to 5.15 with 4. Tests: `RowsAndColumns`, `RowsBefore` and `RowsInALoop` in
  `VelocityUniformValues_MatchTheCpu_*`.
- **Velocity: with 8 lanes, reads and writes in places that do not follow each other need no call any more**, which had kept the vectors of a loop in memory. When all lanes are active they are plain accesses in line, when some are not, a read of 4 or 8 bytes is AVX2's
  gather. GitHub, medians of rounds by turns: floats, doubles and floats for some of the lanes take 18 to 43% less time (three AMD processors), bytes 16 to 31% (two AMD, one Intel), writes 31 and 40% (two AMD). Tests: `ScatteredPlaces_*`, where a lane that is not active points far outside the memory.
- Velocity: the constant in `x[k + 3]` with an `int` index goes into the address of the element. A matrix in rows of eight: 6 to 12% faster on one of GitHub's machines, no difference on another. Test: `IndexAndConstant` in
  `VelocityUniformValues_MatchTheCpu_*`.
- Velocity: comparisons that are true for NaN (every negated condition is one), `IsNaN`, `IsInfinity` and `IsFinite` are vector instructions, no longer one lane at a time. Tests `VelocityComparisons_WithNaNs_MatchTheHost_*`.
- Velocity: operations that are methods of their own are optimized from their first call on. .NET ran them unoptimized for the first 100 ms or more.
- **Velocity: elements that follow each other are read and written as one vector, without comparing their addresses**: `a[i]`, `a[i + n]`, the rows of groups with one and more dimensions, all sizes from bytes to doubles (bytes and
  shorts were read lane by lane). A read by some of the lanes is one instruction with AVX2 instead of a call, which had kept the vectors of a loop in memory. GitHub, medians of rounds by turns, Windows / Linux: a matrix of 896 x 512
  times 64 vectors 1.98 to 0.87 / 4.06 to 1.51 ms with 8 lanes and 4.37 to 2.39 / 5.77 to 3.32 with 4, the scores of 8 queries with 4096 keys 0.32 to 0.14 / 0.52 to 0.23 ms. The index has to be an `int` that is the thread's index
  plus or minus something all lanes have in common. Tests `VelocityUniformValues_MatchTheCpu_*`.
- Velocity: the values of a loop are assigned as a whole in each turn, not merged with those of the lanes that have left the loop. A matrix of 896 x 512 times 64 rows takes 5% less time with 4 lanes, and
  with 8 lanes 10% less on one machine and the same on another. Tests `VelocityUniformValues_MatchTheCpu_*`.
- Velocity: conversions between 8, 16 and 32 bit integers, and between the narrow ones and `float`, are vector code. They took every lane out of the vector and put it back. A byte or short that all lanes read is widened before it
  becomes a vector. Attention scores with BFloat16 keys read as `ushort` take as long as with `float` keys: 0.81 to 0.39 ms on Windows, 0.59 to 0.32 ms on Linux (GitHub, 7 rounds by turns). All 32 conversions are compared with C#'s casts.
- Velocity: a block of a kernel asks whether it has an active lane only where it can run without one, before it reads memory for all lanes and before it turns back in a loop. Most loop bodies cannot. The same matrix takes 17% less
  time again with 8 lanes and 26% with 4 (Windows on GitHub, 7 rounds by turns). The same tests, with kernels whose addresses point nowhere when there is no lane.
- Velocity: `Half` and `BFloat16` are converted with vector instructions, when read, written and rounded. Every lane was taken out of the vector and put back. Scores of 8 queries with 4,096 keys of 64 numbers, keys in `BFloat16`:
  0.35 ms instead of 1.04, as with keys in `float`; in `Half` 0.41 instead of 1.76. The results are the same bits. Tests `VelocityNarrowFloats_EveryCode_MatchHost_*`. The 8-bit and 4-bit floats still go lane by lane.
- Velocity: a shuffle between lanes (`Warp.Shuffle`, `ShuffleXor`, `ShuffleUp`, `ShuffleDown`) is one instruction with AVX, AVX2 and AVX-512. It took each lane out of the vector and put it back. Tests
  `VelocityShuffle_AnyLane_MatchesHost_*`.
- Velocity: a kernel that is still too large for .NET to optimize is named in the debug output (`Trace`), with the limit it exceeds.

## 5.4.101 (forks 2.4.57) - 2026-12-27

- **Velocity: up to 15 times faster code for the processor.** A matrix of 16384 x 4096 packed weights times a vector, with kernels of SpawnDev.ILGPU.ML on a Ryzen with 12 logical processors: 2.3 ms instead of 36 (Q8_0) and 2.0 instead of 30 (Q4_0) with a
  kernel without barriers, 62 instead of 85 and 146 instead of 260 with one that has them. By hand in AVX2 it takes 2.0 and 1.7. The results are the same.
  - .NET's JIT inlines nothing more into a method once that has 512 locals. The operations a kernel is made of brought so many that most of the later ones stayed calls, with their vectors passed through memory. Now operations on 32-bit lanes are .NET's
    own vector functions, of which the JIT makes an instruction each, the others bring fewer locals, and an access lane by lane is a method of its own. Test `VelocityKernel_ManyReads_JitStillInlinesTheOperations_Vector256` asks the JIT.
  - Shifts use the processor's shifts with a count for each lane (AVX2, AVX-512). They took every lane out of the vector and put it back. Tests `VelocityShifts_EveryLaneItsOwnCount_MatchHost_*`.
  - A value that is the same in every lane is computed once: loop counters, sizes, the addresses made of them, and what is read there. A branch that all lanes take the same way is a branch, without masks. Half of the time above was that. Tests
    `VelocityUniformValues_MatchTheCpu_*`, 18 kernels compared with the CPU backend, one or more for each way in which a value only looks the same.
  - The address of an element whose size is a power of two is shifted, not multiplied: AVX2 has no multiplication of 64-bit lanes.
- **Worked around (WebGPU on NVIDIA cards): two local arrays that change places in a loop could give wrong numbers.** `var x = c ? a : b; var y = c ? b : a;` before the loop or in it: NVIDIA's
  driver (32.0.16.2114, RTX 4070) translates such loops wrongly when it knows both numbers a start is chosen from. The same shader is right on Microsoft's software renderer. In random loops of that kind up to nine of ten were wrong. The numbers are now
  written so that no compiler knows them, and none is. Tests `LocalArrays_ChosenThenSwappedInALoop`, `LocalArrays_TurnedByAFlag`.
- **Fixed (WebGL on Windows): a loop that asks "is everything equal so far?" was left out.** `int same = 1; for (...) if (a != b) same = 0;` gave 1 for every thread. FXC, the shader compiler of Direct3D 11, removes a loop that sets a variable to 0 which
  started at a constant other than 0, of any type, and says nothing. The generated shader was right. Such start values are now written so that FXC cannot know them; pure counters stay as they were. Measured with random loops against the same in JavaScript
  (Chrome, Direct3D 11): 803 of 8,000 were wrong before, none is now. WebGPU uses that compiler only with old graphics drivers, and the shaders are guarded there as well. Found by Tuvok with a kernel of SpawnDev.ILGPU.ML. Tests `LoopFlag_*`.
- **Fixed (WebGL): `Asin`, `Acos`, `Atan`, `Sinh`, `Cosh` and `Tanh` are within 1 ulp of .NET, for `float` and for `double` (which has `float`'s precision there).** They were GLSL's own, and these are poor on Direct3D: `Asin(0)` was 6.8e-5, `Sinh(1e-7)`
  1.19e-7, `Atan(NaN)` a quarter of pi, `Acos` up to 801 ulp off and `Cosh` 61. Now they are GLSL functions with the formulas that WebGPU and CUDA have, like `Pow` and `Atan2` before. `Exp` stays GLSL's own, its error grows with `|x|` to 58 ulp (see
  `Docs/kernels.md`). `MathMode.Fast` keeps the short ones. A shader that calls `Atan2` no longer carries `Pow` and `Log2`. Test `MathFunctions_All_Float_MatchHost` checks them on WebGL as well now.
- **Fixed (WebGPU): the second accelerator of a `Context` wrote other code than the first.** `GroupExtensions.Reduce` and `AllReduce` became another shader there, float sums could differ in the last digit, and an operation of your own was refused with an
  `UnsupportedKernelFeatureException`. The browser backends registered functions after each had taken its copy of the table, so they reached only the next one. They are gone, 1,700 lines, and with them the public classes `WebGPUIntrinsics`,
  `WebGLIntrinsics`, `WasmIntrinsics` and the handlers `Generate...` that only they used (`GenerateAbs`, `GenerateRound` and so on in `WGSLCodeGenerator` and `GLSLCodeGenerator`). Test `SecondAccelerator_ComputesTheSame`.
- **Fixed (WebGPU, WebGL): a method without a body became the shader function whose name is a part of its own.** A kernel that calls such a method, one of the runtime or of native code, cannot run on a device and is refused. But an extern method
  `LogEntry` was compiled as `log`, and `ReadMaxSpeed` as `max`. Test `Kernel_CallingAMethodWithoutBody_FailsLoudly`.
- **Shader schema version 17** (`CapabilityProfile.CurrentSchemaVersion`): shaders that a library carries from an older version are compiled again when they are first used. Build such a library anew.
- **OpenCL: devices without the optional parts of OpenCL 3.0, such as those of Mesa's driver (Rusticl) for AMD, Intel and Apple GPUs on Linux.** No kernel compiled there: ILGPU used C11 atomics, pointers without a named address space and work-group
  functions, which OpenCL 3.0 made optional, without asking the device. It asks now (`CLCapabilityContext.GenericAtomics`, `GroupFunctions`). Without them atomics are those of OpenCL 1.2, reductions, scans and broadcasts of a group go through shared
  memory, functions with a view as parameter are inlined, and a choice between two memories is a branch. Atomics on 64 bits, which that driver does not have, are a `CapabilityNotSupportedException`. The test suite runs on it on GitHub, on a
  processor; a graphics card with this driver was not at hand. What the driver itself cannot do is in [OpenCL](Docs/backends.md#opencl).
- **WebGPU, WebGL: a kernel is compiled in 41 % less time in the browser.** 33 kernels (radix sort, scans and reductions) take 2.48 seconds instead of 4.25 in .NET WebAssembly without AOT, before the browser compiles the shader (both versions in turn on
  one machine, medians of four), with half as many garbage collections.
  - The finished shader text was searched with regular expressions, which .NET interprets there: 24 % of the time. It is searched by hand now, character by character and not by the rules of a language. Test `ShaderText_SearchesMatchTheRegularExpressions`.
  - So were the passes that move declarations to where WGSL needs them, another fifth. One scanner finds the statements (`WgslStatements`), the last three passes work on one list of the names in a function (`WgslFunctionBody`), and all places of a
    module are filled in at once (`WgslModule`). Tests `WgslStatements_MatchTheRegularExpressions`, `WgslFunctionBody_UnusedVariablesLetsAndConstants`, `WgslModule_FillsInThePlaces`.
  - A shader's lines are put together without a string for each, and its text is copied half as often. Such copies are large objects, and the browser's runtime frees those only when it collects everything. Test `ShaderText_LinesFromTheirParts`.
- **All backends: assertions that are turned off are no longer in a kernel's code.** The indexers of views and strides check their arguments with assertions. Without `Context.Builder.Assertions()` the backends removed them at the very end, and until then
  they kept their 64-bit comparisons alive and hindered the optimizer. Of 945 WebGPU shaders of SpawnDev.ILGPU.ML 283 are shorter now, and 30 longer, because more loops are unrolled; their code has half as many calls of the emulated 64-bit integers
  (4,956, before 9,422). Test `DebugAssertRemoval_NoAssertionsInTheOptimizer`.
- **WebGPU: less memory for shader texts.** `WebGPUBackend.AllGeneratedWGSL` keeps the last 100 texts, not all since the start. The properties of a `WGSLEntry` are found when they are read; its constructor has four parameters now.
- **OpenCL: reductions and scans with an operation of your own.** An `IScanReduceOperation` for which OpenCL has no function (`CLCommand` is empty) was refused, in kernels and in `CreateReduction` and `CreateScan`, while all other backends call its `Apply`.
  So was one for structures or for 8 and 16 bits. They work now: in a group through shared memory, in a warp through shuffles, or through broadcasts on devices without them (AMD's driver). See [An Operation of Your Own](Docs/advanced-patterns.md#an-operation-of-your-own). Tests `Algorithms_OwnOperation`,
  `WarpGroupOperations_*`. For backends: an `IntrinsicImplementation` can depend on the type arguments of a call (`CanHandleTypeArguments`; `CLIntrinsic.Devices`, `TypeArguments`).
- **Fixed (OpenCL): shuffles need both extensions.** A device with only one of `cl_khr_subgroup_shuffle` (any lane) and `cl_khr_subgroup_shuffle_relative` (up and down) counted as one with shuffles, and the functions of the other did not compile.
  `CLAccelerator.NoSubGroupShuffleSwitch` makes any OpenCL device one without shuffles, for tests.
- **CPU accelerator: a kernel's arguments can have types that are not public.** The class that holds them lies in an assembly made at runtime, and .NET refused it such types: "Access is denied ... Ensure type is publicly visible". All other backends took them.
  It ended every `CreateReduction` with a private operation. Test `Algorithms_OwnOperation`.
- **Fixed (OpenCL): `MemoryFence` was a barrier.** It waited for all threads of the group. When only some of them called it, the group hung or the driver crashed (PoCL did). It is a fence now, which waits for nobody. Tests `MemoryFence_*`.
- **Fixed (WebGPU): `MemoryFence` in a branch that only some threads take** gave a shader that the browser refuses, as WGSL has no fence, only the barrier of a whole group. In a kernel without atomics no thread can see the order of another one's
  accesses, and the fence goes. With atomics it is a barrier where all threads get to it, and an `UnsupportedKernelFeatureException` where they do not. See [WebGPU](Docs/backends.md#webgpu-backend).
- The shader screen (`Scripts/WgslScreen`) writes OpenCL C, too (`--opencl`), and on GitHub checks the compiler's code after every pass for every backend.

## 5.4.100 (forks 2.4.56) - 2026-12-26

- **WebGPU, WebGL: views and addresses chosen between different buffers.** `var v = c ? a : b;`, `(from, to) = (to, from);` in a loop, a view of shared memory or of a buffer, `ref (c ? ref a[i] : ref b[j])`, the address of one of two local
  variables: CUDA, OpenCL, Wasm and the CPU backends always ran these, the browsers' GPU backends refused them, because WGSL and GLSL have no pointer variables. Now two numbers are chosen, which memory it is and where in it the view starts, and each use
  is a branch for each memory it can be; accesses that follow each other share one. On WebGL views chosen between parts of ONE view work now, too. New pass `BranchOnChosenMemory`, tests `ChosenMemory_*`; see
  [Views and Addresses Chosen at Run Time](Docs/limitations.md#views-and-addresses-chosen-at-run-time-webgpu-webgl).

- **New: `accelerator.MeasureLaunches()`** tells how long the device takes for each launch, on CUDA, OpenCL (in a context with `Profiling()`), WebGPU (with timestamp queries), Wasm and the CPU backends:
  `using var measurement = accelerator.MeasureLaunches(); ... Console.WriteLine(await measurement.TakeAsync());` gives every launch, the totals of each kernel and the longest launch. On a graphics card that also drives the screen one launch must
  not take longer than two seconds on Windows, and nothing told which one it was. While nobody measures, a launch costs one comparison more. See [Finding the Launch That Takes Too Long](Docs/kernels.md#finding-the-launch-that-takes-too-long).
  While a Cuda stream records a graph, launches are counted and not measured (`LaunchReport.NotMeasured`): a marker in a graph never gets a time, and NVIDIA's driver ended the process when it was asked for
  one (found by Worf on a GeForce 940MX; an RTX 4070 with driver 621.14 does the same). Tests `LaunchMeasurement_*`, `CudaGraph_RecordedWhileLaunchesAreMeasured`.
- **Fixed (CUDA): `AddProfilingMarker` on a stream that records a graph is refused** with an `InvalidOperationException`. The marker went into the graph, and to measure with it was an error or a crash in the driver.
  Test `CudaGraph_AProfilingMarkerInARecording_IsRefused`.
- **Fixed (OpenCL on NVIDIA): the time between two marks of `AddProfilingMarker`** was 0 or a number without meaning. ILGPU marked with a barrier, and NVIDIA's driver gives the event of a barrier no times (621.14). It is a marker command now.
  Test `ProfilingMarkers_TimeBetweenTwoMarks`.
- **`try` with `finally` in kernels, and with it `using` and `foreach` over a struct enumerator that has `Dispose`.** All of it was refused as an unknown IL instruction. No exception runs through a kernel, so a `finally` block is code on the way out of
  its `try` block, and each `return`, `break` or `continue` that leaves the block gets a copy of it (new `FinallyBlocks` in the frontend, all backends). A `catch` block is still refused, now with a message that says so. Tests `FinallyBlocks_*`; see
  [Exceptions in Kernels](Docs/kernels.md#exceptions-in-kernels-5498).
- **Kernels with a `DelegateSpecialization` parameter can have long loops, be generic, and pass the delegate on.** Such a kernel is written anew for each delegate. The new code kept the short branches of the C# compiler, although in browsers
  other instructions got longer there (.NET's code generator for WebAssembly writes six bytes for a parameter), so a kernel with a longer loop ended in "KeyNotFoundException: Arg_KeyNotFoundWithKey, -97", a branch target cut to one byte. A generic kernel ended
  in "BadImageFormatException", in browsers it stopped .NET for the whole page. The rewriter now follows the delegate through the evaluation stack and the locals, so it can also be kept in a local, passed to static methods (as
  `DelegateSpecialization<T>` or as the delegate itself) and called in a `switch` or a `finally` block. A delegate that is chosen at run time is refused with a message. Tests `DelegateKernels_*`.
- **Radix sort: less than a third of the time for long arrays on a Mac** (GitHub's M1, WebGPU): 8,388,608 ints in 20 ms instead of 66, pairs of ints in 41 instead of 77; 1,048,576 ints in 4.2 instead of 9.2. When the elements are moved, the threads of a
  group say in a table of bits which kind of element they have, and each counts the like ones before it: two barriers an element and thread, where a group sorted blocks of four elements per thread by two bits at a time before. The order of
  equal elements stays as it was. The working memory has the same size.
- **`Atan` takes less than half the time on GPUs when neighbouring threads have different arguments** (M-series Mac, WebGPU: 2.8 ms instead of 7.1 for 67 million calls; for `double` 5.5 instead of 9.7). The threads that a GPU runs in step go through all
  branches that one of them needs, and four branches had a division each. Now the branches choose what to divide, and there is one division. `Tanh` and `Sinh` of `double` (CUDA, OpenCL, Wasm) have one exponential function for all threads in the same way, not
  three. The results are the same bit for bit (compared for all floats and 300 million doubles). New lines in `MathCost_Report`.
- **`Atan2` divides once, not up to twice, takes a third less time on Macs (WebGPU: 3.0 ms instead of 4.4 for 67 million calls), and is more exact.** It compares the coordinates first, chooses what to divide, and adds up all parts of the angle in one step. The largest error is as before (1.5 ulp), but 5.6 % of the results are not
  the float nearest to the exact angle, before 12.5 % (400 million points in all quadrants and sizes); for `double` 4.8 % and before 14.1 %. Test `Atan2_PairsOfSpecialNumbers_MatchHost`.
- **WebGPU: a scan in a kernel without `EnableWebGPUAlgorithms()` says so.** The message was "report the missing intrinsic". The other backends' message names the browser calls too. Test `Scan_WithoutEnabledAlgorithms_NamesTheCall`.
- **WebGPU: each constant is written once in a kernel's shader, not each time the code uses it.** Unrolled and inlined code has thousands of `let v_41 : i32 = i32(1);`. The shaders of 60 kernels of SpawnDev.Codecs have
  19 % less text, and a browser builds their pipelines in 16 % less time with Direct3D 12 (19.4 s, now 16.3), 12 % less with Vulkan, 6 % less with Metal. Test `WgslLetValues_BranchySteps_MatchOracle_AndWgslUsesLets`.
- **Fixed (WebGPU on Macs, all versions so far): a constant of type `double` in a kernel was now and then garbage while a web page was drawing.** A 0.0 was then what another program had left in a register,
  such as the colour 128/255: a sum over a group started from there. With an animated page beside it, up to 178 of 675,000 launches on a real Mac were wrong. It happened where our function that turns the bits of a double into floats got a constant, and only
  while that function used `ldexp`; why is not known, a small shader with `ldexp` alone is right. Constants are plain numbers in the shader now, and the function works without `ldexp`. Doubles loaded from a buffer were not affected.
- **WebGPU and WebGL: a `double` loaded from a buffer keeps one bit more (Dekker mode, the default).** What two floats can hold is loaded exactly: 2^53 - 1 (the largest exact integer) came in as 2^53. The mean error of other
  numbers is half of what it was. It costs one addition per load. Test `F64Emulation_SumsOfTwoFloats_AreLoadedExactly`.
- **WebGPU, WebGL: products and quotients of `double` with a factor above 8.3e34 were NaN.** An emulated `double` has the range of a `float`, up to 3.4e38, but a factor was split into its upper and lower half with
  4097 times the factor, and that overflowed. The halves are taken from its bits now: the same results everywhere else (30 million products compared), and a multiplication and two subtractions less for each factor.
  Tests `F64Emulation_LargeFactors_...`.
- **WebGPU: constants of type `double` are numbers in the shader.** Each one was a call that split the bits of the double into two or four floats, some 40 operations each time the shader ran and for the driver's compiler to go through; WebGL had the numbers
  already. Test `F64_Constants_LikeLoadedValues`.
- **Shader schema version 15** (`CapabilityProfile.CurrentSchemaVersion`): shaders that a library carries from an older version are compiled again when their kernels are first used, because the sort's kernels have changed.
- **WebGPU: `Atomic.CompareExchange` and `Interlocked.CompareExchange` of `long`, `ulong` and `double`**, and with them operations of your own (`Atomic.MakeAtomic`) on 64-bit elements. They were refused, because WebGPU has 32-bit atomics only; now
  they work under the locks that `Min`, `Max` and `Exchange` have. Tests `Atomic_64Bit_CompareExchangeByManyThreads`, `Atomic_Interlocked64_LikeTheHost`.
- **WebGPU and WebGL: a launch without threads does nothing at all.** It went to the device with 0 workgroups or 0 vertices, with its arguments, its pipeline and its place in the batch.

## 5.4.99 (forks 2.4.55) - 2026-12-25

- **Radix sort: eight bits per pass instead of two, on all backends but the CPU debug backend and WebGL**, which sort in other ways. 32-bit keys take 4 passes instead of 16. A pass counts the 256 kinds of elements in each group, scans the
  counters, and moves every element once: it is read three times and written once for eight bits, before it was read and written twice for two. The groups sort small numbers in their shared memory, not the elements, so pairs and structures of
  any size need no more of it. Each thread works on four elements at a time, in groups of up to 256 threads, because the scans over a group cost the same for one element per thread and for four; in long sorts a group works on four such blocks
  with one set of counters. The working memory has another size: take it from `ComputeRadixSortTempStorageSize` as before; the size for the largest number of elements is enough for every smaller one (test `Algorithms_WorkingMemoryForMoreElements`). From 524,288 elements on each pass is submitted on its own in browsers, so that no command buffer gets long.
  8,388,608 ints on an RTX 4070 take 2.3 ms on CUDA and 2.4 on OpenCL, pairs of ints 3.6 ms.
- **WebGPU: `Reduce`, scans, radix sorts and random fills use up to 65,536 threads instead of 4,096.** They launch as many threads as the device says it has, and WebGPU does not tell; the guess was 16 processors with one group each, so
  most of a larger GPU had nothing to do. On a Mac with an Apple GPU (Chrome), 5.4.98 against 5.4.99 for 8,388,608 ints: radix sort 1,957 ms and 11.3 ms, pairs 1,976 ms and 14.2 ms, scan 57 ms and 1.6 ms; for 1,048,576 ints: 247 ms and 1.8 ms, 7.5 ms and
  0.6 ms (`AlgorithmCost_Report`). `Accelerator.NumMultiprocessors` is 64 and `MaxNumThreadsPerMultiprocessor` 1,024 now. `RNG` has more generators for it: the numbers of a seed are others than before on WebGPU.
- **Scans take two launches and nothing else** on WebGPU, OpenCL and Velocity: between them they allocated a buffer, copied and submitted, for an order that launches of a stream have anyway. Each thread scans 16 consecutive elements between two
  barriers, before it was one (on all backends but WebGL).
- **New: `GroupExtensions.ExclusiveScanWithTotal`**, an exclusive scan over a group that also gives the group's total. It costs what the scan alone costs (on OpenCL one broadcast more); a scan and an `AllReduce` need twice the barriers. The
  scans and `GroupExtensions.RadixSort` use it. Test `WarpGroupOperations_GroupsOfManySizes`.
- **`MathF.Pow` with a third of the instructions and a smaller error**: at most 0.8 ulp off instead of 1.1, on WebGPU and on CUDA without NVIDIA's libdevice. On an RTX 40 about 105 machine instructions run for a call instead of about 330 (counted, not
  timed). On the Mac with WebGPU a call takes 0.045 ns, before 0.263. On an RTX 2060 without libdevice 0.021 ns on CUDA, before 0.049, and 0.04 on WebGPU, before 0.18; 1.75 % of the results are not the nearest float, before 10.4 % (`x` from exp(-6) to exp(6), exponents
  from -8 to 8).
- **WebGPU and WebGL: a correctly rounded `/` in less than half the time**, and `MathF.Sqrt` in the same way. Both take the device's own result and correct it by its exact remainder. Before, a division was a long division in integers, and a
  square root a loop over its 25 bits. Checked against .NET on 341 million values, subnormal ones included. A division on a Mac with an Apple GPU, 5.4.98 and now: 0.056 and 0.025 ns on WebGPU, 0.073 and 0.019 ns on WebGL
  (`DivisionCost_CorrectlyRounded_Report`).
- **`Log`, `Log2` and `Log10` without a division** on WebGPU, WebGL and CUDA without libdevice: a polynomial in its place, and errors that are a little smaller (at most 0.83, 0.85 and 0.82 ulp). On the same Mac with WebGPU a `Log` took
  0.057 ns and takes 0.006, a `Log2` 0.058 and 0.007.
- **`Exp`, `Sinh`, `Cosh`, `Asin` and `Acos` (for the most part) without a division, `Tanh` with one at most**, on WebGPU and on CUDA without libdevice (which has another `Exp`), and no less exact. Largest errors in ulp, before and now: `Exp` 0.90 and 0.88, `Sinh` 1.80 and
  0.88, `Cosh` 1.33 and 0.99, `Tanh` 2.16 and 1.31, `Asin` 2.96 and 1.10, `Acos` 0.90 and 0.88. ns a call on the same Mac with WebGPU, 5.4.98 and now: `Exp` 0.066 and 0.007, `Sinh` 0.121 and 0.007, `Cosh` 0.106 and 0.007, `Tanh` 0.121 and 0.020,
  `Asin` 0.115 and 0.010, `Acos` 0.102 and 0.015, and, by the new division alone, `Atan` 0.052 and 0.030, `Atan2` 0.086 and 0.056 (`MathCost_Report`).
- **WebGPU: `Group.Barrier()` makes a group wait once, not twice.** WGSL has one barrier for shared memory and one for buffers, and each `Group.Barrier()` was written as both. The compiler now looks at the memory used before and after a barrier and writes the one
  that is needed, both, or none. A group scan has 5 barriers instead of 8. On the Mac our sorts and scans gained less than the runs differ among themselves; other GPUs are not measured yet. Test `Barrier_OnlyTheMemoryThatNeedsIt`.
- **Fixed: `Unique` gave wrong results on WebGPU, and none for large views.** Its groups waited for each other, which WebGPU does not promise to work: on a Mac 1,568 of 20,000 different numbers were left. One thread of a group collected the elements in shared
  memory, too many for a million ints: WebGPU refused the shader, and OpenCL on a CPU ran out of resources. `Unique` is two launches now in which every thread works. On that Mac 65,536 ints take 0.29 ms instead of 9.1, and 8,388,608 take 1.3 ms. The working
  memory holds the elements: take its size from `ComputeUniqueTempStorageSize` as before. Tests `Algorithms_Unique`, `Algorithms_WithoutElements`.
- **Fixed: `Reduce` of `Half` on a stream of one's own.** Two of its three launches went to the default stream, so on CUDA and OpenCL nothing put them in order with the third. It also copied all elements to 32 bits first, in a buffer it left to the garbage
  collector. The kernel loads the halves itself now, views with a stride work, too, and the result of nothing is the identity. Test `Algorithms_ReduceHalf`.
- **Fixed: `MathF.Asin` was up to 2 ulp too large between 0.5 and 0.975**, on CUDA without libdevice and since 5.4.98 on WebGPU: it mixed the constants of two versions of fdlibm. Test `MathFunctions_All_Float_MatchHost`.
- **`Round` without a number of digits is one instruction on CUDA** (`cvt.rni`); it was a routine with branches. On all backends it multiplied and divided by 1 before.
- **Fixed: an exclusive scan of several rounds in groups of one thread** (`ExclusiveScanWithBoundaries` and `ExclusiveScanNextIteration`) counted elements twice on the CPU and Velocity. Test `WarpGroupOperations_GroupsOfOneAndTwoThreads`.
- **WebGPU: reductions and scans of a group take about 32 steps instead of 255 in a group of 256 threads.** One thread combined all values while the others waited. Now blocks of 16 threads (32 in groups of more than 512) combine theirs at the same time, and one
  thread the results of the blocks. `Reduce`, all scans and the radix sort use them. Sums of floats can differ in their last bits from before, because they are added in another order. Test `WarpGroupOperations_GroupsOfManySizes`.
- **The algorithms take views without elements.** Sorting, scanning, transforming or filling nothing does nothing, as `Array.Sort` does; a reduction of nothing is the identity of its operation (0 for a sum), and `Unique`
  finds 0 elements. Most of them threw an `ArgumentNullException`, and on WebGL some did not. A view without a buffer, such as that of a disposed buffer, still throws. Test `Algorithms_WithoutElements`.
- **`CreatePermutation` works.** The working memory the library computed for it was too small for itself, so it threw on every backend; behind that, lengths that are not a multiple of the group size reached past the end
  of the view, and groups of more than 1,024 threads lost elements. It now sorts random numbers together with the places of the elements and fetches them in that order: right for every length and element type. The size from
  `ComputePermutationTempStorageSize` is larger than before. `ComputePermutationKernel2SharedMemorySize`, a detail of the old way, is gone. Test `Algorithms_Permutation`.
- **`GroupExtensions.RadixSort` and `Permute`, `WarpExtensions.RadixSort` and `Permute`:** wrong for warps of 2 threads, and in a group for more warps than a warp has threads. The sort in a group needs only the elements
  themselves in shared memory. Tests `Algorithms_SortInsideAGroup`, `_SortInsideAWarp`, `_PermuteInsideAGroup`, `_PermuteInsideAWarp`.
- **Random integers from large ranges reach every value.** `RandomExtensions.Next` took a `float` (24 bits) for `long` and `ulong` ranges beyond 2^23 and a `double` for the small ones, the wrong way round; `int` ranges beyond
  2^23 had the same gaps, and a range wider than the type's positive half overflowed. 64-bit ranges use no `double` any more. Ranges up to 2^23 give the numbers they gave before. Test `Algorithms_RandomRanges`.
- `ComputeRadixSortPairsTempStorageSize` is right for more than 268 million pairs (an `int` overflowed), and the sizes of working memory for nothing are answered instead of refused.
- **Views with a stride in the algorithms.** `Initialize`, `Sequence`, `Transform`, `Reduce`, the scans, the radix sorts and `CreatePermutation` took the length of the memory behind a view with a stride for its number of elements: with every third element in the view
  they read and wrote two thirds past its end, and a scan refused a dense target that was long enough. A radix sort of such a view failed with "Cannot bind to the target method" when it was created. Test `Algorithms_ViewsWithAStride`.
- **One shared value: `ref var x = ref SharedMemory.Allocate<T>();`** made an invalid shader on WebGPU. It is an array of length 1 for every backend now. Test `GroupModel_OneSharedValue`.
- **Sparse matrices:** `CreateSparseMatrixShapeConverter` gave a longest row of 0 or never ended when the number of rows was no multiple of the group size, because the threads without a row left before a barrier.
  Test `Algorithms_SparseMatrix`.
- **Random numbers in warps of more than 128 threads** (OpenCL on processors, where a whole group is one warp): a third of the threads had the state of another thread, and gave the same numbers. Smaller warps give the numbers they gave
  before. Test `Algorithms_RandomNumbers`.
- **`ConcurrentStreamProcessor`** uses as many streams as it is told to: it took one per processor instead when that was more, and with one processor (as in a browser) it had none and threw. Test `Algorithms_ConcurrentStreams`.
- **`AllocatePageLocked1D/2D/3D` and `CreatePageLockFromPinned` work in browsers**, as ordinary memory: a browser has no page locks. Test `Memory_PageLockedArrays_ToTheDevice`.
- **The particle swarm optimizer (`PSO`) runs in browsers and on OpenCL.** It finds the best result of a group with shared memory and two barriers now, without operations of a warp. On WebGPU those made an invalid shader, and OpenCL has none for
  a comparison of one's own. Test `Algorithms_Optimizer`.
- **`WarpExtensions.Reduce`, `AllReduce` and the scans on WebGPU use shuffles between the threads of a subgroup** instead of shared memory and barriers of the whole group. Each warp can use them by itself now (`if (Warp.WarpIdx == 0)`), as on CUDA,
  which was an invalid shader before; on Wasm, too, where it waited for ever for the other warps. WebGPU devices without subgroups still need all warps of the group. Test `WarpGroupOperations_SomeWarpsOnly`.
- **Wasm: warps that take different numbers of steps.** A thread that had ended while another warp of its group went on never came back from its next call, so `RNG.FillUniform` and `CreatePermutation` hung until the
  dispatcher gave up after two minutes; and a warp with fewer `Warp.Barrier()` steps than the others passed the next `Group.Barrier()` without waiting for them. Test `GroupModel_WarpsWithDifferentSteps`.
- **Tables of constants in kernels:** `ReadOnlySpan<int> table = [2, 3, 5];`, `"text"u8`, a property `static ReadOnlySpan<byte> Table => [...]`, `stackalloc int[] { 1, 2, 3 }`, and constants for a `params ReadOnlySpan<T>`, for all number types
  and enumerations. .NET reads them from the memory of the assembly; a kernel gets them as an array of the thread, filled once at its beginning. Spans of an array (`Span<int> s = array`, `array.AsSpan(1, 2)`) and `Fill`, `Clear`, `Reverse`,
  `IndexOf`, `Contains` and `SequenceEqual` compile, too, and so do `CopyTo` and `TryCopyTo` (also within one array), `LastIndexOf`, `Count`,
  `StartsWith`, `EndsWith`, `fixed (T* p = span)`, `MemoryMarshal.Cast` and `AsBytes`. New section in `Docs/kernels.md`.
- **Arrays in structures, on all backends:** inline arrays (`[InlineArray(4)]`), which is also what C# makes of `Span<int> a = [x, y, z]` and of `params ReadOnlySpan<int>`, were structures with one element and wrong. Fixed buffers
  (`fixed int V[4]`) did not work in WebGPU and WebGL kernels. Both can be variables, arguments, static readonly values and parts of a buffer. In a buffer, WebGPU and WebGL need a constant index, or a copy of the structure: `Docs/kernels.md`.
- **Fixed: comparisons of addresses.** WebGPU and WebGL kernels compared places within each array: `a == b` was true for two arrays, and `p == null` for the address of a first element. Two pieces of memory that a
  kernel knows to be different are never equal now, and an address of memory is never null, on all backends (CUDA and OpenCL can count from 0 in local memory, too). If two views are the same buffer is not known in a
  shader: such a kernel is refused there. `Unsafe.AreSame`, `IsAddressLessThan`, `IsAddressGreaterThan`, `IsNullRef`, `array != null` and `fixed (int* p = array)` compile now. Tests `Pointers_LikeDotNet`, `Pointers_ComparedAcrossBuffers`.
- **`null` pointers in kernels, on all backends:** `int* best = null; ... if (best == null || *p < *best) best = p;`, `flag ? p : null`, `null` as an argument or in a field, and `Unsafe.NullRef`. WebGPU and WebGL refused them, OpenCL C did not
  compile, and the frontend failed on `flag ? p : null`. A pointer that can be null has a `bool` beside it now, because the number 0 is a good address of a thread's own memory on CUDA. New in `Docs/kernels.md`. Test `Pointers_Null`.
- **Fixed (WebGPU): a kernel that uses all of the shared memory by itself did not compile** (32 KB: "workgroup storage exceeded") if a loop or an `if` with a barrier inside depends on a buffer. WGSL wants the decision of such a branch in a
  shared variable, for which there was no room. It now borrows the first element of one of the kernel's shared arrays for that moment and puts it back. Test `SharedMemory_AllOfIt`.
- **Pointers in fields of a structure can be moved** (`cursor.At++`): they were read as a number without a type. And a pointer chosen from two kinds of memory (a buffer or a local variable) has a type for both.
- **Building a library with embedded shaders opens no graphics driver.** The precompiler initialized CUDA and OpenCL for every shader, although it only writes text: a build on a machine whose driver hung waited for ever. Test
  `PrecompileWorkFolderTests.Context_OpensNoDriver`.
- **Fixed: the prefix `unaligned.` in the code of a kernel** (C# writes it in front of the copy for `stackalloc int[] { 1, 2, 3 }`, .NET in `Unsafe.ReadUnaligned`): its alignment was read as an instruction, a 4 as "load argument 2". Such a kernel
  did not compile, or loaded a value too many. An error of the original ILGPU, too.
- **WebGPU, fixed: functions with shared memory of their own** (reductions, scans, your own helpers) took a field of one of their parameters for a field of the kernel's parameter with the same number: a shader the browser refuses
  (`Optimizer`), or a wrong value. And an early `return` out of nested loops in such a function ran the code behind the loops. They are inlined like all other functions now, with one array for all calls as before.
- **OpenCL, fixed: memory written as one type and read as another one** (`view.Cast<int, short>()`, pointers, `MemoryMarshal.Cast`) could give the old value: C compilers assume that two types never share memory. All pointers of a kernel say now
  that they may. An error of the original ILGPU, too. Tests `Pointers_PartsOfABuffer`, `Spans_Casts`.
- **OpenCL, fixed: dynamic shared memory of structures.** A kernel that read its length did not compile (`CL_BUILD_PROGRAM_FAILURE`), also in the original ILGPU. Test `Algorithms_Optimizer`.
- **OpenCL, fixed: wrong values from kernels with dynamic shared memory, or with shared memory in a function that is not inlined, on CPU devices.** The pointer to that memory was one variable for all groups, so groups that ran at the
  same time could use each other's memory (Intel's driver: 23 of 120 launches wrong). And `SharedMemory.Allocate<T>()` without a length did not compile in such a function.
- **WebGPU:** the message about a shader the browser refuses shows the lines around the error.
- **Velocity: `Warp.Barrier()` waits for the threads of its warp only.** It waited for the whole group, so warps that take different numbers of steps passed each other's barriers, and a `Group.Barrier()` behind them let threads
  read shared memory too early. It costs nothing now, which makes random numbers (`RNGView.Next`) faster. Test `GroupModel_WarpsWithDifferentSteps`.
- **Wasm:** `LongIndex2D` and `LongIndex3D` as kernel arguments. Test `GroupModel_ExplicitLaunch_FirstArgumentOfAnyType`.
- **OpenCL without sub-groups (NVIDIA's driver): kernels that use `Warp` compile.** They ended in `CL_BUILD_PROGRAM_FAILURE` ("Unresolved extern function 'get_sub_group_size'"), and with them all of `RNG`, `CreatePermutation` and random fills.
  On such a device a warp is one thread now: `Warp.WarpSize` and `Accelerator.WarpSize` are 1, and shuffles, broadcasts, reductions and scans of a warp give the thread its own value. The `AppContext` switch `ILGPU.OpenCL.NoSubGroups`
  (`CLAccelerator.NoSubGroupsSwitch`) makes any OpenCL device such a one, for tests. Found by `Algorithms_RandomNumbers` and `Algorithms_Permutation` on an RTX 4070.
- **WebGL: `float.MaxValue` and `float.MinValue` as constants of a kernel arrived as plus and minus infinity.** Nine decimal digits of the largest float are a little more than it (3.40282347E+38), and ANGLE makes infinity of a number above it. "Start with
  `float.MinValue` and take the larger" gave infinity where there was nothing to take. Found by Tuvok with ONNX's pooling. Test `FloatLiterals_BitForBit`.
- **CUDA: `InclusiveScanWithBoundaries` and `ExclusiveScanWithBoundaries` gave the sum of the first warp as the left boundary**, not the value of the group's first thread as on the CPU, WebGPU and Wasm (a fault of the original ILGPU). After an exclusive
  scan OpenCL gave the neutral element there. It is the first thread's value on all backends now. Tests `WarpGroupOperations_GroupsOfManySizes` and `_GroupsOfOneAndTwoThreads`, which had not run on CUDA before.
- **CUDA: a function that is not inlined and chooses between a view of shared memory and one of global memory read a wrong address.** The compiler left such a parameter "shared" inside of a view whose type said "generic", so the chosen
  view was read with a generic access at the bare shared address: wrong values or an invalid address, without a message. A function that returns either of the two did not compile, and Debug builds of ILGPU stopped at every function that takes a view of
  shared memory. The parameter is converted now, and stays shared where nothing else is mixed in: of 1,470 test kernels the PTX of all others is the same as before. In every version since March 2026. Found by compiling all test kernels for CUDA
  without a GPU, which the workflow `shader-screen.yml` does from now on (`Screen --ptx`). Tests: `SharedViews_InAFunction_ChangePlaces`, `SharedViews_InAFunction_SharedOrGlobal`, `SharedViews_OneFunctionForSharedAndGlobal`.
- **Fixed: a Debug build of ILGPU stopped at `if (CudaAsm.IsSupported)`** on CUDA and OpenCL with an internal compiler error. The packages are Release builds and were right.
- **WebGPU: the same view for several parameters.** `multiply(n, target, source, source)` and kernels that work in place, `scale(n, data, data)`, were refused ("Storage buffer aliasing detected"), because WebGPU does not
  take one buffer for two bindings that may be written. Such a launch gets a variant of the shader in which the two are one binding. Overlapping parts of a buffer are fine, too, when the kernel only reads them. Only a
  write to one of two different parts that overlap is still refused. Tests `AliasedViews_*`.
- **WebGPU: launches in a stream from `CreateStream()`.** Only the default stream's launches were submitted before a buffer was disposed or read by the host. With another stream the submit failed ("... is not held - it was disposed
  while a dispatch still referenced it") or the host read a buffer before its launch. Test `Streams_WorkOfAnotherStreamIsSubmittedInTime`.
- **WebGPU: working memory of a group taken as bytes and cast to one type** (`SharedMemory.AllocateDynamic<byte>()`, `Cast<T>()`), as `GroupExtensions.RadixSort` does it, compiles: it is declared as an array of that type. Several
  types in one memory stay refused. Test `Algorithms_SortInsideAGroup`.
- **WebGPU: `Atomic.Min`, `Max` and `Exchange` of `long`, `ulong` and `double`, and `Add` of `double`, lost updates on Apple's GPUs** when several threads worked on one element. WebGPU has no 64-bit atomics, so they work under a lock, and WGSL's
  atomics order nothing between different memory cells: a thread with the lock could load the halves from before the last one's stores. They now go through functions that see the memory's latest number, and the lock is released when they are done.
  Elements behind the 64th took a lock outside of the lock buffer, which only browsers that limit an index by themselves turned into one that is there. `Add`, `And`, `Or` and `Xor` of a parameter that has a lock take it, too. Found by the whole WebGPU suite on GitHub's Macs.
- **WebGPU: kernels with 64-bit atomics under a lock could stop the GPU on Macs** when thousands of threads wanted a few elements (12,000 threads and six elements: 5 ms on one Mac, seconds or a lost device on others). Such a launch goes to the GPU in portions of 4,096
  threads now, so that no group that holds a lock is put aside for others: 262,144 threads and one element take 61 to 110 ms, a million threads on 4,000 elements 7 ms instead of 16. Threads that the GPU runs in step go for a lock one after the other. And `Min` and `Max` without a used result look first whether they change anything. Tests `Atomic_64Bit_*`, docs `atomic-operations.md`.
- **`MathF.Pow` of a negative subnormal number** is NaN (or has its sign, with an integer exponent) also on GPUs that compare such numbers as 0.
- **WebGPU: `WebGPUDispatchPlan.ReplayTimedAsync` runs the plan on devices without timestamps, too.** It said that it cannot measure and launched nothing, so the results were those of the replay before.
- **WebGL: emulated doubles keep their precision whatever else is in the shader.** A double is a sum of two floats there, and the second one is a rounding error. D3D's shader compiler (WebGL on Windows) may regroup the steps that compute it; then it is 0,
  and the double has the precision of a float. Which steps it regroups changes with the rest of the shader: 5.4.97 was right in our tests, and a new logarithm in the same shader was enough to make `Acosh` and `Log1P` wrong. Now no step is left to the compiler or
  the driver, as on Apple GPUs since 5.4.78. One heavy kernel with doubles took 33 s to compile instead of 26 (RTX 2060). Test `MathFunctions_WithoutILBody_Double_MatchHost` counts the right bits now, `F64Arithmetic_RandomOperands_KeepTheLowHalf` is new, and `browser-lanes.yml` runs WebGL's
  tests with D3D's compiler, too.
- **Fixed: kernels with scans, reductions and warp functions after `ReleaseCompilerCaches`.** After a release, a kernel with such a function did not compile if the function was new to the program, and the exception said nothing about the reason (a
  `NullReferenceException`, or an `ArgumentNullException` for `key`). WebGPU, Wasm, OpenCL and Velocity did so, since 5.4.44. In a browser SpawnDev.ILGPU.ML releases the caches after the first run of a model, and SpawnDev.Codecs after loading its
  kernels, so a second model or another kernel could fail there. The release forgets a backend's own compiled functions now, too: they refer to types that it drops. And an error in one of these functions is the error that a kernel's load throws.
  Tests `Context_ClearCacheDefault_GroupAndWarpFunctionsCompileAfter` and `_SpecializedKernelWithGroupFunctions`.
- **Shader schema version 14** (`CapabilityProfile.CurrentSchemaVersion`): shaders that a library carries from an older version are compiled again when their kernels are first used, because some of the algorithms above compute something else now.
- Tests for the algorithms that had none: `Algorithms_*` compares fills, sequences, transforms, reorderings, histograms, permutations, random numbers and the providers of scans and sorts with .NET on every backend.
- Depends on SpawnDev.SpawnJS 3.0.22 (was 3.0.14). The demo runs on ASP.NET Core 10.0.16 and SpawnDev.WebTorrent 4.2.27, which have security fixes.

Known fault, in all versions so far: on Macs a constant of type `double` in a WebGPU kernel can be garbage in rare launches (1 in about 4,000 to 400,000) while something else draws. Fixed in the source of 5.4.100, which follows soon.

Gates (passed / failed / skipped): development machine (RTX 4070), all lanes, 14259 / 0 / 1614. RTX 2060 without libdevice (Lore): CUDA 1307 / 0 / 139; WebGL 1094 / 1 / 349, where one test went over its time limit while the driver built
its shaders for the first time (alone it takes 2.5 s; it is split in 5.4.100). On GitHub's machines, all without a failure: WebGPU on Metal 1302 and in Node on Linux 1305, OpenCL on PoCL 1273 and on Intel's CPU driver 1283, Velocity 1281, Wasm 1391,
WebGL 1090, and 1090 on Direct3D's software renderer.
SpawnDev.ILGPU.ML's ONNX operator tests, before the last fixes: WebGL 36 / 0, Intel's OpenCL 43 / 0 (Tuvok).

## 5.4.98 (forks 2.4.54) - not published on its own, part of 5.4.99

- **Velocity: a kernel that its vector code runs much slower than the processor's own code is found out inside its first wide launch, not after it.** Velocity measures both ways for wide
  launches and keeps the faster one, but each measured launch ran to its end on one way: a step of the LZ4 compressor of SpawnDev.Codecs (256 threads of very different length in one loop) took 15.3 s
  that way and 0.1 s the other. Now each launch while the choice is open begins with a trial: both ways run two of its first four blocks of threads. When Velocity is
  slower by half, the rest of the launch goes the other way; when it is four times slower, all later launches do. The trials also overrule the measurements when a kernel works in rounds and one way got the full
  rounds and the other the empty ones. One-dimensional launches only. `VelocityKernel.Trials` and `ChosenByTrial` show what happened. Tests `AdaptiveHostLaunch_*`. (Found and measured by Geordi)
- **`Accelerator.GetLiveChildObjects()`**: the buffers, streams and kernels that still exist, for finding out what a program keeps or keeps creating. `NumberChildObjects` counts
  the ones that are gone, too, until its list is cleaned up. Test `LiveChildObjects_AreThoseThatExist`. (Asked for by Tuvok)
- **`AcceleratorStream.Flush()` and `Accelerator.Flush()` work on CUDA and OpenCL.** They did nothing there, because launches were taken to start as they are made. The drivers may collect
  them, and Windows resets a device when one submission takes longer than two seconds, which a slow chip reaches with many launches in a row. Flush has them submitted without waiting: `clFlush`,
  and on CUDA a query of the stream (nothing while a graph is captured, which a query would spoil). Tests `*_Flush_StartsTheWork`, `CudaGraph_FlushDuringACapture_LeavesTheGraphValid`.
  (Asked for by Tuvok, measured by Worf)
- **The shaders that a library carries in its DLL stay packed until one is needed.** They were stored as plain JSON, and the first use of any kernel of the library read all of them into strings,
  those for other devices, too, which were kept for good. SpawnDev.Codecs 1.1.20 has 82 of them: 22 MB in its DLL, and 40 MB more as strings. Now each is packed by itself, 2.5 MB in all,
  and unpacked when its kernel is compiled. Measured with those 82 in .NET WebAssembly (interpreted): the first use of a kernel reads 0.4 MB in 35 ms instead of 40 MB in 315 ms. A library gets this by building with this version; the JSON of older ones is still read. The resource's name is `SpawnDev.ILGPU.PrecompiledShaders.bin`
  now. Tests `PrecompiledShaders_BundleFormat_RoundTrips`, `PrecompiledShaders_EmbeddedLibrary_UnpacksOnlyWhatIsUsed`. (Found by Lore)
- **Shader schema version 11** (`CapabilityProfile.CurrentSchemaVersion`): shaders that an older version built into a library, or that a browser kept from an earlier visit, count as stale, because some of
  them compute what is fixed below. Their kernels compile when they are first used until the library is built with this version.
- **Pointers in kernels count as they do in C#.** `*(p + i)`, `p[-1]`, `p++`, `(byte*)p + 1`, `q - p`, pointers to structures, and `Unsafe.Add`, `Subtract`, `AddByteOffset`, `SubtractByteOffset` and `ByteOffset`.
  C# compiles them to additions of bytes, and ILGPU divided the bytes by the size of the target: `((byte*)p)[1]` of an int pointer read byte 0, a structure whose size is no power of two was read at the wrong place,
  and `q - p` did not compile. In the browser (WebGPU and WebGL have no pointers) indices, fields and shifts take their place, also for the bytes of a number, a float read as an int, and a pointer chosen at run time or moved in a
  loop; what cannot be done there (writing a part of a number into a buffer) is refused with a clear message, where WebGL gave wrong numbers. Tests `Pointers_LikeDotNet`, `CudaAsm_GlobalAddress_FromAsPointer`.
- **`stackalloc` in kernels**: an array like `new T[n]`, with a constant length.
- **A wrong sub-view, index or stride on the host throws an exception.** These checks were `Trace.Assert` calls, and .NET ends the whole process when one fails, in release builds, too: `view.SubView(9)` of 8 elements
  closed the program without a chance to catch it. Now they throw (`ArgumentOutOfRangeException`, `IndexOutOfRangeException`, `OverflowException` for the range of an int, `InvalidOperationException`). In a kernel they
  stay debug assertions. `HostCheck` is public for your own code that runs in both places. `view.SubView(view.Length)`, the empty rest, is allowed, as with a span. Test `HostChecks_ThrowInsteadOfEndingTheProgram`.
- **A launch with a negative size, or one over the range of an int, is refused by every backend.** In the browser it was not: `kernel(-5000000)` on WebGPU became a launch of thousands of millions of threads, and one over 2^32 + 16
  threads ran the first 16. `new KernelConfig(new Index2D(-2, -3), ..)` was taken as 6 groups. Test `ImpossibleLaunch_Throws`.
- **NEW: `System.Numerics` in kernels.** `Vector2`, `Vector3`, `Vector4`, `Quaternion`, `Plane`, `Matrix3x2` and `Matrix4x4`: about 350 constructors, operators and functions, from `new Vector3(x, y, z)` to `Matrix4x4.Invert` and `Quaternion.Slerp`, with the results of .NET. .NET computes them with vector instructions of the processor, which a kernel compiler cannot follow. Tests `Numerics_*`.
- **NEW: record structures and value tuples can be compared in kernels.** `a == b`, `a != b`, `Equals` and `GetHashCode` of a `record struct`, `Equals` and `CompareTo` of a tuple, and `EqualityComparer<T>.Default` / `Comparer<T>.Default` written directly give the values of .NET (NaN equals NaN in `Equals`). C# compares the fields through these comparers, objects with virtual methods, so every `==` of a record was refused. A field whose type does not implement `IEquatable<T>` is refused with its name.
- **NEW: type tests in generic kernels.** `typeof(T) == typeof(int)`, `value is int i`, a `switch` over types, `(float)(object)value`, `typeof(T).IsEnum` and `flags.HasFlag(x)`. The compiler knows the answers and removes the branches for other types before it looks at what they contain, so
  .NET's own generic code works, too: the generic numbers (`T.CreateChecked(x)`, `T.Max(a, b)`, `T.PopCount(x)` with `INumber<T>` and `IBinaryInteger<T>`), `Nullable<T>.Value`, `Convert.ToInt32(x)`, and indexing and `foreach` of a `Span<T>` over `stackalloc`. Such a kernel ended in an internal error. Tests `Boxing_*`; [Generic Code](Docs/kernels.md#generic-code-5498).
- **NEW: a `throw` in a kernel ends its method**, which returns the default value of its type, and its caller goes on. Before, a kernel was refused when it, or anything it called, contained a `throw`, reached or not. The code that creates the exception and its text is removed. With
  `Context.Builder.Assertions()` it is an assertion that fails, and the CPU backend, which runs .NET code, throws. Test `Boxing_ThrowEndsTheMethod`; [Exceptions in Kernels](Docs/kernels.md#exceptions-in-kernels-5498).
- **NEW: local functions that use variables of the method around them**, and `DateTime`, `TimeSpan` and other structures with an automatic layout, whose fields are where .NET really places them. Test `Records_AutomaticLayouts_LikeDotNet`.
- **FIX (every backend): a wrong value after a call on a class without fields**, such as `EqualityComparer<T>.Default.Equals(a, b)` or `x.GetHashCode()` of a number, when another value waited on the evaluation stack across a branch, as in `f(x, x.GetHashCode(), a ? 1 : 2)`. ILGPU counted one value too few and
  took the wrong one, or ended with a `NullReferenceException`. It checks the count at the end of every block now and refuses to go on when it is wrong. Tests `Records_*`. (An old fault of ILGPU itself)
- **FIX: array literals in kernels.** `bool[] b = { true, false, true };` held wrong values on every backend: an element was true when it or one of the three values behind it was (an old fault of ILGPU itself). `new[] { 3, 1, 4 }` did not compile on WebGPU and WebGL ("unhandled IR value
  type 'ArrayToViewCast'"), nor did `int[,] a = { { 1, 2 }, { 3, 4 } };`. Test `LocalArray_Literals_MatchDotNet`.
- **FIX (WebGPU): `Asin`, `Acos` and `Atan` are accurate on every device.** They were WGSL's own functions, for which WGSL allows an error of up to 4096 ulp (`atan`) or 6.8e-5 (`asin`, `acos`): `MathF.Asin(0.5f)` was 0.52339 instead of 0.52360 on
  Mesa's software driver. They are ILGPU's own functions now, like `Exp`, `Tanh`, `Pow` and `Atan2` since 5.4.75; `MathMode.Fast` keeps WGSL's. Tests `MathFunctions_*`.
- **FIX (WebGPU): `Math.Min`, `Math.Max` and `Math.Clamp` of two `ulong` in a helper that is not inlined compared them as signed numbers**: `Math.Min(5UL, ulong.MaxValue)` was `ulong.MaxValue`. And the exclusive or of two bools (`a ^ b`) in such
  a helper was written as WGSL's `^`, which knows no bools, so that the shader did not compile. In the kernel's own code both were right: ILGPU wrote arithmetic and comparisons in two places, which had to be mended separately. Both use the same code now.
  **WebGL**: `/` and `%` of 64-bit integers, and `(Half)` of a `double`, in such a helper did not compile ("no matching overloaded function found").
  Tests `Expressions_*_InFunctions_LikeDotNet`, the expressions of `Expressions_*` once more in functions of their own, and `RandomNested_*`, 64 random kernels with values that wait on the evaluation stack (`Scripts/ExpressionTests`).
- **FIX (OpenCL): kernels that Intel's compiler refused.** The address of a structure inside a structure had the type of its first field ("incompatible pointer types"), and a comparison of two `Half` that is
  true for NaN called `isunordered` with a `half` and a `float` ("ambiguous"). NVIDIA's compiler and PoCL take both. Found by running the tests with Intel's OpenCL driver for processors, which
  `console-tests.yml` now does as well.
- **FIX (Velocity): `true` in memory was the byte 255, not 1**, seen through a pointer to a local `bool` (`*(byte*)&flag`). Test `Pointers_LikeDotNet`.
- **FIX: `ReconstructFromElementIndex` of the general strides.** It ignored the stride in 1D, divided the wrong coordinate in 2D and multiplied the strides in 3D. Test `Strides_General_ElementBackToIndex`.
- **FIX: a buffer made from an array without elements (`Allocate1D(new T[0])`, and the ones for two and three dimensions) is a buffer like any other.** It had no memory at all: disposing of it threw a
  `NullReferenceException`, and clearing the view of any empty buffer an `ArgumentNullException`. These are old faults of ILGPU. Such buffers of two and three
  dimensions also keep their extents now (0 x 5 was 0 x 0), and extents with a 0 can be allocated: `Allocate2DDenseX<T>(new LongIndex2D(0, 5))` failed with "yStride out of range".
  Tests `EmptyArray_*`. (Found by Tuvok)
- **FIX (OpenCL on Linux): a null access or an integer division by zero stays an exception after Intel's driver for processors is loaded.** .NET makes these exceptions from signals. That driver installs
  crash handlers of its own for the whole process when an accelerator is created and leaves them there: from then on such an exception ended the program, anywhere in it, even when it was caught.
  ILGPU now puts .NET's handlers back after the calls that load or start a driver's compiler. PoCL does not do this. Test `OpenCL_NullAccessAndDivisionByZero_StayExceptions`. (Suspected by Tuvok, measured here)
- **FIX (WebGL): the first argument of a grouped kernel can be of any type.** Unless it was an `Index1D`, `Index2D` or `Index3D` it was declared as an `int`: a `LongIndex1D`, `long`, `double`, `float` or structure in
  that place did not compile. An old fault, found by the shader screen. Test `GroupModel_ExplicitLaunch_FirstArgumentOfAnyType`.

## 5.4.97 (forks 2.4.53) - 2026-12-25

- **WebGPU: captured plans that stop on the device and go on where they stopped** (`WebGPUAccelerator.EnableStoppablePlansAsync`,
  `WebGPUDispatchPlan.MakeStoppableAsync`, `WebGPUStoppablePlan`). For work that rarely needs something only the host can bring, such as an expert of a
  mixture-of-experts model: nothing is read back in between, and nothing behind a stop changes anything. See `Docs/dispatch-plan-capture-replay.md`.
  Test `StoppablePlan_StopsAndGoesOn_MatchesAReplayWithoutStops`. (Designed and first built by Lore.)
- **FIX (WebGPU in Chrome and Edge on Windows): some kernels with a loop that is left in several ways did not compile, or the device was lost** ("DXC compile
  failed"), since 5.4.96. An example is a search that returns from inside a loop, in a kernel that reads the same buffer afterwards. Microsoft's shader compiler
  makes an invalid program of such a loop when it sets a flag where its counter ends it; ILGPU writes no such flag any more. Shaders that a library has built in
  advance have to be built again. Tests `LoopFirstExit_*`. (Found and taken apart by Geordi)
- **FIX (WebGPU): a helper that gets the same `LocalMemory` array, or the same `ref` variable, for two of its parameters** and writes to it, such as a transform in place, did not
  compile in Chrome when it was not inlined ("invalid aliased pointer argument"). It gets the array once now, with an offset for each parameter. Shaders with such a call
  that a library has built in advance have to be built again. Test `LocalViewHelpers_OneArrayForTwoParameters_MatchHost`. (Found by Geordi)
- **FIX (WebGPU in Chrome on Android and Linux): an array created in a loop of a kernel** (`var t = new float[8];`) **kept what the last pass had written.** WGSL says that it starts at zero in every
  pass; Chrome did that once per call on Vulkan, until [its change of 2026-11-24](https://github.com/google/dawn/commit/a61a46bb8). ILGPU writes the zeros out now, which is right in every version.
  Tests `LocalArray_*`, on Dawn with Vulkan (`node-webgpu-tests.yml`).
- **WebGPU: a launch during `PrecompileAsync` waits for that build.** A launch that came before the pipeline was ready started the same build again, so starting the builds together
  with a download could cost time instead of saving it. `WebGPUAccelerator.BuildingPipelineCount` says how many pipelines the browser is building, for a progress line on a first visit.
  Tests `DeferredPipelines_ALaunchDuringPrecompileWaitsForThatBuild`, `DeferredPipelines_AFailedPrecompileLeavesTheCache`. (Found and asked for by Tuvok)
- **WebGPU in Firefox: waiting for the device takes a millisecond, not a tenth of a second.** Firefox before 164 looks for finished GPU work every 100 ms only,
  and at every submit ([Mozilla bug 1870699](https://bugzilla.mozilla.org/show_bug.cgi?id=1870699)). While a program waits for a read-back or for
  `SynchronizeAsync`, ILGPU submits nothing again and again there; other browsers are left alone. Measured in Firefox 157 on an RTX 2060:
  a read-back of 80 bytes takes 1 ms instead of 100, and work of 20 to 27 ms is noticed after 21 to 26 ms instead of 101. In a program that reads back a lot this adds up:
  Qwen4 in ILGPU.ML answers with 6.7 to 7.7 tokens a second instead of 1.3 to 1.6, with the same words. Test `HurriedWaits_*`. (Found and measured by Lore)
- **WebGPU: comparisons of floats without short circuits.** A comparison that must be right for NaN looks at the bits of both values first, and joined the
  checks with `||` and `&&`. Chrome's software adapter (SwiftShader) did not finish a kernel with 42 of them within a minute; with `|`, and one integer comparison per check,
  it is compiled and has run after 0.35 s (ILGPU.ML's `FloorGroupImpl`, on GitHub's Windows machine). The other side of a constant or of a converted integer needs one check only. WebGL has the shorter checks too. `BFloat16`, FP8 and
  4-bit values are compared this way as well: NaN was not looked at. Shaders that a library has built in advance with an older version are not used any more: rebuild it. Tests `FloatCompares_*` (found by Worf, measured by Tuvok).
- **FIX (every backend but the CPU): a comparison with a constant on its left side was wrong for NaN.** `1 < x` was true and `!(1 >= x)` false for an `x` that is
  not a number: ILGPU puts the constant on the right side, and took "less" with swapped sides for "less" negated. `!(a < b)` of two constants with a NaN among
  them, as in a helper that is called with constants, was wrong too. Tests `FloatCompares_*`. (An old fault of ILGPU itself)
- **FIX (every backend but the CPU): a comparison that becomes a float was not 1 but 1.4e-45,** the smallest number above zero: `float x = a < b ? 1 : 0;`, which the C# compiler makes
  a comparison and a conversion in a Release build. `a < b ? 1f : 0f` was right. Test `ComparisonArithmetic_ComparisonsAsFloats_MatchHost`. (An old fault of ILGPU itself, found through the
  fix of [ILGPU's issue 1615](https://github.com/m4rs-mt/ILGPU/issues/1615) for its version 2.0)
- **FIX (WebGL in Chrome on Android and Linux): `%` of negative whole numbers was wrong.** `-7 % 3` was 2 and `1 % -8` was -7: GLSL ES leaves `%` undefined when a number is negative,
  and Chrome's Vulkan path gives the result the sign of the divisor. ILGPU writes `x - x / y * y` now, which is C#'s result everywhere. Direct3D was right before.
  Test `SignedRemainder_NegativeOperands_MatchHost`.
- **FIX (WebGPU, WebGL): `x % y` of doubles could be `y` for an exact multiple,** such as `-1234.5 % 1234.5`, on a GPU whose division is not exact: the quotient came out just below the
  whole number. A finite `x % Infinity` was NaN and is `x` now, and the result has the sign of `x` for a zero too. `Math.Abs(-0.0)` is `0.0`. Test `DoubleRemainders_MultiplesAndTies_MatchHost`.
- **FIX (every backend but OpenCL and the CPU): `XMath.IEEERemainder` is exact.** A rounded quotient decided which of two equally near multiples is taken, and large quotients lost the
  result: `FloatRemainder.IEEERemainder` computes it without one. Tests `FloatIeeeRemainder_IsExact`, `DoubleRemainders_MultiplesAndTies_MatchHost`.
- **FIX (WebGL): a sort or a scan asked for up to 268 MB of working memory, whatever its size.** `ComputeRadixSortTempStorageSize`, `ComputeRadixSortPairsTempStorageSize` and
  `ComputeScanTempStorageSize` counted one element for each vertex a draw call may have; WebGL's own sort and scan never look at that memory. A few bytes now.
  Test `SortAndScan_WorkingMemoryOfAFewElements_IsSmall`.
- **FIX (CPU): threads that return from a kernel while the others of their group go on to a barrier.** A thread that was done could get the turn once more and never take it, so a launch
  hung now and then, on a busy machine sooner or later. With several groups in a row, such a thread began the next group while its own was still at work, and got the shared memory of another group;
  `Group.BarrierAnd` counted it, too. A group begins now when all threads
  of the one before have returned, in both modes of the CPU accelerator, and the shared memory of a group is freed with it, not at the end of the launch.
  The mode `Parallel` has a barrier of its own, as fast as .NET's `Barrier`, whose threads can miss a wake-up and then sleep for up to 10 s.
  Tests `CPU_Barrier_*`, `CPU_WarpBarrier_*`, `GroupBarrier_ThreadsThatReturnInSomeGroupsOnly`. (An old fault of ILGPU itself)
- **FIX (Velocity): `Accelerator.CurrentType` was `CPU` in a kernel whenever Velocity ran the launch as the kernel's own code on the processor,** which it does with small launches
  and with wide ones that are faster that way, since 5.4.92. It is `Velocity` in every launch now. Test `AcceleratorCurrentType_InKernel_IsTheBackendsType`.
- **FIX (CUDA, OpenCL, CPU, Velocity, Wasm with barriers): a launch over no threads threw a `DivideByZeroException`** or an error of the driver, for example a kernel over a list that is
  empty this time. It does nothing now, on every backend. Tests `EmptyLaunch_*` (found by Geordi on Velocity).
- **FIX (WebGPU): an index launch of a kernel loaded with its own group size** (`LoadImplicitlyGroupedStreamKernel`) reached only the first elements when the size
  was below 64 (8 x 8 in 2D, 4 x 4 x 4 in 3D), and launched groups for nothing when it was above. Test `OwnGroupSize_ReachesEveryElement`.
- **FIX (CUDA): a `switch` could give wrong numbers, without an error.** When a case or the default goes straight to a place where values from several ways meet (the head of a loop, the code behind the switch), these values
  have to be set on the way. The default did not set them, and every case set those of all the others, too. Each way sets its own now, as on OpenCL. Tests `SwitchEdges_*`, `SwitchToOneBlock_*`. (An old fault of ILGPU itself)
- **FIX: a switch whose cases all go to the same place** left one argument for each case in the values behind it when the compiler made a plain jump of it. The IR
  verifier (off by default) refused such a method. Tests `SwitchToOneBlock_*`; found by the random kernels of `Scripts/ControlFlowTests`.
- **A kernel that is loaded for the second time is kept.** Code that loads a kernel on every call and holds it for that one launch (`accelerator.LoadAutoGroupedStreamKernel<...>(K)(n, view)`) had it compiled anew after every garbage
  collection, without a sign of it. The accelerator now keeps the 512 to 1,024 kernels that were loaded again last, until `ClearCache`; a kernel that is loaded once lives as long as somebody holds it, as before.
  The same speech program loads 91 kernels now, and loaded 215 without this rule. `Accelerator.MaxNumberOfKeptKernels`, 0 keeps none. A kernel that was disposed is not given out by the cache any more. Tests `KernelLifetime_*`. (Found by Worf and Tuvok in ILGPU.ML)
- **FIX (CUDA, OpenCL): an object that was collected without `Dispose` could stop everything on the device.** Its finalizer released it, that is, called the driver while it held the accelerator's
  lock. On a GeForce 940MX (driver 430.63) `cuModuleUnload` of an abandoned kernel never came back there, and every other thread waited for the lock: a program that speaks and listens hung in 5 of 5 runs, and in none of 6 now. A buffer that was collected while a stream recorded a graph in global
  mode ended the process with an access violation in the driver (RTX 4070). Finalizers do not call the driver any more: the next allocation or page lock releases abandoned buffers and page locks, a synchronization
  everything else once no stream has work left, on the thread that uses the accelerator, without the lock, and not during a capture. `Accelerator.NumberFinalizedObjects` says how many wait. Tests `FinalizedObjects_*`, `CudaGraph_FinalizersDuringACapture_*`. (Found by Worf)
- **FIX (OpenCL): a `[NoInlining]` function with a parameter of type `Half`, `BFloat16` or FP8** did not compile ("use of undeclared identifier"). Test
  `NoInliningHelper_SmallFloatParameters`.
- **WebGPU: the replay of a captured plan puts a run of dispatches into one compute pass**, as every other launch does since 5.3.1. It opened a pass for each.
  A replay of 1,024 small dispatches is encoded in 3.6 ms instead of 7.1 (Dawn on GitHub's software Vulkan, median of 11 each, in turn). `WebGPUBackend.BatchSinglePass = false` restores the
  old way, for the next replay already. Test `DispatchPlan_ReplayInOnePassOrInOnePassEach_*`.
- **CUDA, OpenCL, Velocity: struct variables handed to a helper by reference are kept in registers** when the helper is inlined late, as on WebGPU and WebGL.
  They stayed in local memory. A kernel of six large helpers that share one struct of eight fields: 1,284 loads and stores of local memory in the PTX, none now; the PTX has 48 KB instead of 108, the OpenCL source 92
  instead of 184. On an RTX 4070 it runs in 7.6 ms instead of 7.8 to 8.1 (CUDA) and 7.6 instead of 7.7 to 7.9 (OpenCL): NVIDIA's compiler had removed most of it by itself.
- **FIX (OpenCL): two threads that launched the same kernel at the same time got each other's arguments**: wrong numbers, without an error, for example when two
  models work at once. An OpenCL kernel object keeps the arguments of its next launch; the launcher holds a lock from the first argument to the launch now.
  Measured on an Intel HD 620: 3 to 56 of 600 launches wrong before, none now, and no loss of speed. Test `ConcurrentLaunches_OfOneKernel_KeepTheirArguments`. (Found by Worf)
- **OpenCL: `OpenCLKernelStore` keeps the programs the driver has built on disk** (opt-in, desktop, `Docs/precompiled-shaders.md`). Intel's driver on Windows
  keeps none: a language model (Qwen3 0.6B on an HD 620) read its first prompt of 22 tokens in 25.0 s in every start; from the second start on it takes 2.3 s now (33 programs,
  1.2 MB on disk). Tests `OpenCLKernelStore_*`. (Asked for by Worf's numbers, measured by Worf)
- **CUDA, OpenCL: the same kernel has the same source in every run.** Names carried numbers that are counted through the whole process, and the struct types came in the
  order in which threads asked for them, so a driver that does keep its programs often did not find them again.
- **OpenCL: page-locked arrays are page-locked.** `AllocatePageLocked1D` and `CreatePageLockFromPinned` did nothing on OpenCL. On a GPU with its own memory
  the driver locks the array now (`CLPageLockScope`): copies from and to it go straight to the device and return at once. Measured with the driver alone, an
  RTX 4070 and 64 MB: 26 GB/s both ways instead of 10.7 up and 9.2 down, and the call returns after about 8 us instead of 6-7 ms. As on CUDA, a copy is not done
  when it returns: wait before you change or read the array (`Synchronize`). Disposing the array waits by itself. Memory that cannot be locked (integrated GPUs,
  arrays above `MaxBufferLengthInBytes`, memory that is locked already) is copied as before; there, too, disposing the array waits now: it freed the memory under a running copy. Tests `OpenCL_PageLocked_*`. (Tuvok)
- **OpenCL: no barrier in front of every launch and copy.** ILGPU's queues keep the order of their commands by themselves; each barrier cost about 1 us in the
  driver, where a launch costs 7. A stream made from a queue of yours (`CLAccelerator.CreateStream(queue, ...)`) keeps them, as it may run its
  commands in any order. Test `OpenCL_CommandsKeepTheirOrder`.
- **FIX (every backend): a loop inside one arm of an `if` could end the program with a stack overflow** while the kernel was compiled, for example `if (n > 0) do { ... } while (--n > 0);`. The compiler made one
  block of the `if` and its loop. Tests `IfConversion_*`. The next points are of the same kind: old faults of ILGPU itself, found by going through the
  [changes for ILGPU 2.0](https://github.com/m4rs-mt/ILGPU/pulls) and trying each of them here.
- **FIX (every backend but the CPU): the rounds of a loop with constant bounds were counted wrong,** and the loop was unrolled with that number: 11 rounds instead of 9 for `for (int i = 9; i > 0; i += -1)`,
  4 rounds for `i != 10` with a step of 3, a wrong number for unsigned bounds above `int.MaxValue` and for 64-bit bounds beyond 32 bits, one round when a condition in the middle leaves the loop
  (`if (i >= 9) break;`). The copies of an unrolled loop divided and shifted a `uint` as an `int`. The count is exact now, or the loop stays a loop. A `do .. while` loop with too many rounds to unroll it completely (38, for instance) ended the compilation with a `NullReferenceException`. An unrolled loop that shifts a 64-bit number
  (`for (ulong x = 1UL << 63; x > 0; x >>= 1)`) gave wrong numbers on Velocity. Tests `CountedLoops_LikeCSharp`: 192 generated loops against C#.
- **FIX (every backend but the CPU): small expressions that differ from C#.** `char` had no place among the numbers: `(int)c` was negative above 32767, a static `char` and a `char` parameter did not compile. `bool` values that a Release build compares with a number
  (`(a > b ? 1 : 0) < 2`) were compared as bools. A `static readonly byte` or `ushort` was read with a sign. `x - -0f` gave `-0`. `Round(x, MidpointRounding.ToPositiveInfinity)` lost the sign of a zero, and `Round(x, 2)` left floats from 1e7 to 1e8 alone.
  On WebGL `Math.Min` and `Math.Max` of `uint` compared signed numbers, and a `char` parameter was 0. On Wasm a logarithm to the base 0, 1 or infinity was a number instead of NaN.
  `Math.Abs(int.MinValue)` ended a launch of Velocity's scalar code with an exception; it is `int.MinValue` in a kernel, as on every other device.
  Tests `Expressions_*`, `StaticReadonly_SmallTypes`: 170 generated expressions against .NET.
- **FIX (WebGPU, WebGL, Wasm): local arrays that are chosen while the kernel runs,** as in `var t = a; a = b; b = t;` in a loop, or `(c ? a : b)[i]`, did not compile. Arrays of one length become one, and their part is chosen. Tests `LocalArrays_*`.
- **FIX (every backend but the CPU): `System.Threading.Interlocked` in a kernel does what it does on the host.** `Add`, `Increment` and `Decrement` return the new value (they returned the old one, as `ILGPU.Atomic` does), and `CompareExchange` had its last two arguments
  exchanged. A kernel that was written around this has to be changed. Tests `Atomic_Interlocked32_LikeTheHost`, `Atomic_Interlocked64_LikeTheHost`.
- **FIX (WebGPU): `CompareExchange` of a `uint`, and `Exchange` and `CompareExchange` of a `float`,** did not compile. The compare-exchange of WGSL may also fail without a reason, and then looked as if it had stored the value; it is repeated now.
- **FIX (CUDA, Velocity, CPU): `AllReduce` and `Reduce` in a group whose size is not a multiple of the warp size** (100, 20 or 3 threads on CUDA) also added what a shuffle returns from threads that do not exist. `WarpExtensions` had the same fault, and on CUDA
  the right boundary of `InclusiveScanWithBoundaries` left out the last warp. The library itself uses full warps only. Tests `WarpGroupOperations_*` have such groups now.
- **FIX (OpenCL): `Group.BarrierAnd` and `BarrierOr` are barriers.** They called `work_group_all` and `work_group_any`, which do not order memory, and `BarrierAnd` was false for a group of 8 threads that all said true (NVIDIA). In a loop, `BarrierPopCount` could give the count of the
  next round. Tests `PredicateBarrier_*`, `GroupBarrier_SeveralWarps_*`.
- **FIX (every backend but the CPU): a tuple in a tuple, and a structure that holds one, were read from the wrong places.** .NET puts the inner tuple of `(int, (int, int))` 8 bytes from the start, not 4, and reorders the fields of a structure with a tuple in it.
  ILGPU finds out where the fields really are now. Tuples as kernel parameters (CUDA, Velocity) ended in "cannot be marshaled as an unmanaged structure". A structure that holds a tuple beside a view is refused if .NET moves its fields. Tests `Tuples_*`.
- **FIX (WebGPU, WebGL, Wasm, Velocity): structures with room between or behind their fields** (`Size`, or a structure with one inside). As values they did not compile on Velocity, their buffers had another layout in the browser, and on Wasm the unused bytes ran into the next field.
  `Interop.OffsetOf` counted them wrong, and a static readonly one was incomplete. Tests `Structures_*`.
- **FIX (OpenCL on NVIDIA): `Reduce` and `AllReduce` with a minimum or maximum in a group whose size is not a multiple of 32** gave 0 for the minimum of positive and the maximum of negative
  numbers. NVIDIA's `work_group_reduce_min` and `work_group_reduce_max` count the threads that are missing in the last 32 as 0 (driver 621.14, 54 of 756 cases wrong without ILGPU). Such a group uses the scan of its last thread now; groups of 32, 64, ... are as before. Test `WarpGroupOperations_GroupReduce`.
- **FIX (CUDA, WebGPU, Wasm): group operations in a loop.** `Group.Broadcast` (CUDA) and `GroupExtensions.AllReduce` (all) read the result while a faster thread could already write its value of the next round to the same place. On CUDA `AllReduce` needs two barriers
  instead of three now. The operations of `WarpExtensions` had the same fault on Wasm and on WebGPU devices without subgroups, and read beyond the group when its last warp is not full. Tests `WarpGroupOperations_*InALoop`.
- **FIX (OpenCL, Velocity): `view[(long)u]` with a `uint` from 2^31 on** was the element at the negative `int` with the same bits: outside of the buffer. Test `LongBuffer_UnsignedIndex`.
- **New in kernels:** `float.Clamp`, `Math.Sign` of floats, `CopySign` of whole numbers, `Math.IEEERemainder`, `BitOperations.Log2` and `RoundUpToPowerOf2`, `Interlocked.Read`, `Unsafe.AsRef`, `Unsafe.SizeOf`, `Unsafe.BitCast` between numbers (`BitConverter.SingleToUInt32Bits`, `float.IsEvenInteger`, `MathF.BitIncrement`),
  `MathF.ReciprocalEstimate` and `ReciprocalSqrtEstimate`, whose .NET code calls itself: Velocity ended with a stack overflow. Any other function of .NET that calls itself is refused with its name. The vector and fixed-point types of `ILGPU.Algorithms` can be compared with `==` and `!=`.
- **FIX, with a change of behaviour: fixed-point numbers (`FixedInt2DP` and the others).** A conversion from a whole number is that number: `(FixedInt2DP)21` was 0.21, and `Min`, `Max` and `Abs` of the fixed-point vectors went through it. A conversion from a float rounds (5.29 became 5.28).
  `ToString`, `TryFormat` and `Parse` agree with each other, with negative numbers, cultures and values out of range. Tests `FixedPoint_*`.
- **FIX: `AlignTo`.** On the host, a part of a buffer was cut where the whole buffer is aligned. In a kernel, a constant alignment did not compile on CUDA, and Velocity aligned nothing. In the browser, where a kernel cannot see addresses, `AlignTo` in a kernel throws `UnsupportedKernelFeatureException` now: the shader did not compile, and Wasm ignored the alignment. So does an element of a fixed buffer on WebGPU and WebGL. WebGL accepts structures with one field and a size of their own as parameters. Tests `Views_AlignTo_*`.
- **A structure with `Pack = 1`, 2 or 4 whose fields move by it is refused in a buffer** (`NotSupportedException`). A kernel has its fields at their natural places and read other bytes than the host had written. A packing that moves nothing is fine, and so is
  `Size`. Test `Structures_WithASizeOrPacking`.
- **The tests of the OpenCL backend run on GitHub, too** (`console-tests.yml`, with [PoCL](https://portablecl.org) on the processor): a second driver beside NVIDIA's.
- **The packages `SpawnDev.ILGPU.Fork` and `SpawnDev.ILGPU.Algorithms.Fork` have the SpawnDev icon.** (Found by Seven)

Gates: development machine (RTX 4070), all lanes, 13012 / 0 / 1554; SpawnDev.ILGPU.ML's kernel tests on every lane with 5.4.97-local.6 447 / 8 / 129, the 8 a fault of ML's own check of model files (Tuvok).

## 5.4.96 (forks 2.4.52) - 2026-12-23

Gates: development machine (RTX 4070), all lanes, 12378 / 0 / 1443; SpawnDev.ILGPU.ML's tests on 5.4.96-local.7 2651 / 0 / 318 (Tuvok); SpawnDev.Codecs' changed kernels on 5.4.96-local.7
all right (Anakin). In the WGSL of both libraries only the place of some declarations differs between local.7 and this version.

- **FIX (WebGPU, WebGL): branches and loops of some shapes gave wrong results or never ended.** WGSL and GLSL have no `goto`, so the kernel's control flow
  is written as nested ifs and loops, and these shapes went wrong, without an error (an endless loop on WebGPU ends in a lost device):
  a `return` in a case of a `switch` that stands in one arm of an `if` (the other arm skipped everything after the `if`);
  an inner loop with a `break` at the very end of an outer loop's body (endless);
  a `do ... while` in another loop with a `goto` to the end of the outer loop's body (endless);
  two nested loops left at once for two different places (code after the loops was missing);
  on WebGPU, a `do ... while` in another loop with a `return` that stores something first (the store was lost), or with another loop right behind the two;
  on WebGPU, `for (;; step) { if (a) continue; if (b) continue; break; }` (endless);
  on WebGPU, a loop body whose arms share a tail while one arm can also `break` and `continue` (endless);
  on WebGL, a `[NoInlining]` function with an early `return` before a loop (it returned 0).
  A helper that is inlined counts too: its `return` in nested loops leaves them all at once.
  One algorithm (`StructuredFlowWriter`) writes every function now, except WebGPU kernels with barriers, which keep the older writer, corrected: it knows
  WGSL's rules for conditions around a barrier. Tests `StructuredJoins_*` (21) and `RandomControlFlow_*`: 48 generated kernels and functions with random jumps,
  loops, switches and returns, 4 of them with a struct that is changed on the way, 32 of them also behind a barrier. `Scripts/ControlFlowTests` compares thousands more with .NET, without a GPU.
- **FIX (every backend but the CPU): a conditional value could become 1 when another conditional follows it in the same expression.**
  `f(kind == 3 ? type : type != 0 ? 1 : 0, kind == 3 ? 3 : 2)` passed 1 for a `type` of 2: the C# compiler makes `type != 0 ? 1 : 0` a plain comparison, and
  ILGPU took the whole value for a `bool`. It needs an integer in one arm and a comparison in the other, and a second conditional before the value is used.
  5.4.3 corrected the same fault for a value that is used at once. Test `NestedTernary_WaitingForTheNextArgument_MatchesDotNet` (found by Anakin and Geordi in
  SpawnDev.Codecs' AV1 encoder).
- **WebGPU, WebGL: code that several paths run into is written once.** A mixed condition such as `if (a || (b && c)) continue;` copied the rest of the loop body
  into every path, and nested ones multiplied: a shader could be many times larger than its kernel, and slow to build. Such a block stands behind a flag
  now. Kernels written without `continue`, `break` or early `return` for this reason no longer need that (found by Geordi in SpawnDev.Codecs).
- **FIX (WebGPU, WebGL): a `goto` into a loop from outside** did not compile in a function that reads a view.
- **FIX (WebGPU): a local struct in a kernel with a `goto` into a loop** did not compile ("no definition in scope") when a field's address is taken in one
  block and used in another, as in `s.Total += Work(x)` with a loop in `Work`. Test `LocalStructFields_InALoopWithTwoEntries_MatchesDotNet`.
- **FIX (WebGL): 8 and 16-bit elements (`byte`, `sbyte`, `short`, `ushort`, `Half`, `BFloat16`, FP8, 4-bit types) read through an address from an earlier
  block gave wrong values, without an error.** `ref var e = ref items[i]; for (..) if (..) sum += e;` and `items[i] += Work(x)` with a loop in `Work`
  read a whole 32-bit word at the element's index. Loads and stores in the block that computes the address were right.
- **FIX (WebGL, WebGPU): an address chosen at run time**, as in `ref var e = ref (c ? ref items[i] : ref items[j]);` or an `e = ref items[k];` in a loop.
  WebGL took the element's index for its value, without an error; WebGPU's shader did not compile. Both choose the index now (a new pass,
  `ChooseElementIndices`), within one view, its sub-views, the same field of its elements, or one array of the kernel. An address that can lie in
  different buffers, or be that of a local variable, is refused with an `UnsupportedKernelFeatureException`. Tests `ChosenAddress_*`.
- **FIX (WebGL): a kernel that counts the bits of one value twice** (`LeadingZeroCount`, `TrailingZeroCount`, `PopCount`) did not compile
  ("redefinition"), nine kernels of SpawnDev.Codecs among them.
- **FIX (WebGPU, WebGL, Wasm): `LeadingZeroCount`, `TrailingZeroCount` and `PopCount` of a `long` or `ulong`.** The kernel did not compile on WebGPU and
  Wasm; WebGL looked at the low 32 bits only, without an error. Tests `BitCounts_*`.
- **FIX (WebGL): an element of a view of 64-bit values in a kernel with a `goto` into a loop** did not compile ("undeclared identifier") when it is loaded
  in one block and stored in another. Tests `ElementAddress_*`: 7 element types, on every backend.
- **FIX (WebGPU): a `[NoInlining]` function whose first parameter is a struct** did not compile when it reads the fields of a copy: they were taken for
  those of the kernel's index. Test `FieldAddress_InAFunction_UsedInALaterBlock`.
- **FIX (Velocity): structs at `OptimizationLevel.O0`.** A 64-bit field behind a 32-bit one was written as a 32-bit value, and a struct in a struct got
  wrong fields; `Scalar2` stopped with an `InvalidProgramException`. O1 and O2 (the default) take structs apart first and were right. Tests
  `StructValues_AtEveryLevel_*`. The test lanes `VelocityScalar2` and `VelocityVector256` always run the vectorized code now.
- **FIX (Velocity): a loop with more than one entry (a `goto` into it)** gave wrong results or never ended. Velocity runs the lanes of a warp through all
  blocks together, which needs one entry per loop. A new pass (`SingleEntryLoops`) gives every loop one; kernels without such loops are not changed.
- **FIX (all backends): a view that a loop changes on only one of its paths (`if (..) v = v.SubView(1);`) could be the view of the round before**, or no
  view at all in the first round. The pass that works out where a view's memory lies (`InferAddressSpaces`) converted the view one block too late. Velocity
  stopped with a `NullReferenceException`. Test `GroupModel_LoopCarriedView_IsTheViewOfThisIteration`.
- **FIX (WebGPU): a part of a view that is chosen at run time (`(a ? x : y).SubView(..)`)** did not compile when its length was read.
- **FIX (WebGPU): operations between the threads of a warp or a group.** `Warp.Broadcast` took lane 0's value, whatever lane was asked for. Broadcasts of
  different types in one kernel, and of a struct, did not compile; nor did, without subgroups, `Warp.Shuffle*` and `Warp.Broadcast` of a 64-bit value.
  Without `EnableWebGPUAlgorithms`, 64-bit reductions in groups of more than 128 threads (64 with Ozaki emulation) wrote past the end of their array.
  Tests `WarpGroupOperations_*`: every operation, 8 element types, up to 256 threads.
- **FIX (WebGPU): `GroupExtensions` and `WarpExtensions` take as much shared memory as the group needs.** Every reduction and scan had an array of 2,048
  elements (1,024 for a warp), whatever the group size. With `double` in Ozaki emulation that is 32 KB, all that most devices have, so a kernel with two of
  them, or with one and an array of its own, failed.
- **FIX (WebGPU): the length of a dynamic shared array (`SharedMemory.GetDynamic<T>()`) was 0 in the kernel.** Loops over it did nothing.
- **FIX (CPU, CUDA, OpenCL, WebGPU, Wasm): `GroupExtensions` in a group with two or three dimensions.** `Reduce` and `AllReduce` took only the threads of the
  first row, or mixed the rows, and on CUDA scans were wrong too: the helpers counted the threads by `Group.DimX`. Groups with one dimension were right,
  except reductions on Velocity's `Scalar2` device in groups of more than 128 threads: they wrote past the end of their array.
- **FIX (OpenCL, Velocity): `Group.Broadcast` in a group with two or three dimensions** took the value of another thread, or of none.
- **FIX (Wasm): `Warp.Broadcast` took the value of a thread of the group's first warp**, in every warp.
- **FIX (Wasm): the length of a view that is assigned in more than one branch or changed by a loop.** Reading it was refused, and a function that is not
  inlined got 0 for it.
- **FIX (OpenCL, CUDA): one device whose driver fails no longer hides the others.** Its error ended the search for devices, so a new `Context` listed none
  of that kind. Such a device is left out alone, with a line in the trace output (found by Worf in BrainSpawn).
- **FIX (OpenCL): a launch with more than 2^31 threads in one dimension** (10 million groups of 256, for example) kept the GPU busy without end: the number
  of threads was computed with 32 bits, came out negative, and the driver (NVIDIA) took it for an enormous one. Test `OpenCL_MoreThreadsThan32Bits`.
- **OpenCL: a second accelerator of an Intel device builds no test programs.** ILGPU builds two small programs to learn a device's warp size and whether
  subgroups work; the answers are kept for the life of the process now. With the drivers of one laptop (Intel 31.0.101.2145, NVIDIA 430.63) a few programs
  built for the Intel device can break CUDA and NVIDIA's OpenCL in the process, without ILGPU too; creating two accelerators was enough. Creating them 12
  times over no longer loses the NVIDIA device in 9 of 10 runs there. Building kernels for the Intel device still can: on such a machine create one
  `Context` per process and keep it, or use one of the two devices per process.
- **FIX (Wasm): shared memory.** An array of 64-bit elements behind one with an odd number of 32-bit elements lay at an address that traps ("operation does
  not support unaligned accesses"), and the values of broadcasts and shuffles lay in the kernel's dynamic shared memory, on top of its elements. Test
  `WarpGroupOperations_BroadcastsBesideSharedArrays`.
- **FIX (Wasm): a kernel with barriers that failed left its other threads waiting for the one that failed**, each with a processor core at 100 %, until the
  accelerator was disposed, and every failure added more. The next dispatch uses the same memory, so they could also change its results or keep it from
  ending. They stop at their next barrier now, and a dispatch that fails is over when all its workers have answered. The workers of an endless kernel that
  the watchdog gives up are ended, and the memory is used again when they are gone (Chromium takes up to two seconds). Tests
  `Wasm_FailedBarrierDispatch_StopsItsWorkers`, `Wasm_EndlessKernel_EndsItsWorkers`.
- **FIX (WebGPU, WebGL, Wasm): shaders generated on the desktop (the build-time precompiler) could differ from run to run**, or fail with "Operations that
  change non-concurrent collections must have exclusive access", for a kernel with a helper that stays a function: the two were generated in parallel and
  share tables. A browser has one thread and was not affected. Test `GeneratedShader_KernelWithHelper_IsTheSameEveryTime`.
- **The IR verifier (`Context.Builder.DebugConfig(enableIRVerifier: true)`) checks that a value is computed on every path to its use**, and names the pass and
  the value that broke a rule.
- **FIX (all backends): an array of more than 32 elements used in the block it is created in did not compile** (`var t = new float[64];` and `t[0] = 1f;`
  right after it, or a short loop that unrolls there): `InternalCompilerException` / `NullReferenceException` in `LoadArrayElementAddress` (Tuvok,
  SpawnDev.ILGPU.ML's attention heads of 64). The loop that zeroes a large array was inserted while the values behind the array were still to be lowered.
  Test `LocalArray_LargeArrayUsedInItsOwnBlock_MatchesDotNet` (10 shapes; 8 of them failed on every desktop backend and on Wasm).
- **FIX (WebGPU, WebGL): arrays with several dimensions created in a kernel (`new float[3, 5]`) used only their first index**, so all elements of a row were
  one element: wrong numbers without an error. `Length` and `GetLength(constant)` of an array did not compile. A length that is not a compile-time
  constant is refused now, as on the other backends (it gave an array of one element).
- **FIX (WebGL; WebGPU in `[NoInlining]` helpers): an array created in a loop kept what the last pass had written.** It starts at zero in every pass now.
- **FIX (WebGL): a field of an element of an array created in a kernel (`t[i].B = 7`)** was lost when stored and 0 when read, and so was a struct inside an
  element or inside a local struct (`t[i].Inner = p`).
- **FIX (Wasm): the elements of an array of structs created in a kernel did not start at zero** but with the bytes at the start of the linear memory.
  Test for these four: `LocalArray_RanksLengthsLoopsAndStructs_MatchDotNet`.
- **FIX (stored WebGPU / WebGL / Wasm kernels): a `static readonly` value computed at startup can differ in the next session, and the stored shader still had
  the old one** compiled in. A stored shader records the values of the static fields its kernel reads now, and one with other values is generated again
  (`ShaderArtifactCache.StaleRejected`). With `StaticFieldMode.MutableStaticFields` kernels are not stored at all: a second accelerator in the same session
  could get the values of the first. Tests `ShaderStore_ChangedStaticReadonlyValue_IsGeneratedAgain`, `ShaderCache_MutableStaticField_NewContextGetsTheCurrentValue`.
- **FIX (WebGPU, WebGL, Wasm): a 2D or 3D view whose rows do not lie directly behind each other read and wrote other elements, without an error**: a part of
  a wider view, padded rows, or (on all three) the layouts `Stride2D.DenseY`, `Stride2D.General`, `Stride3D.DenseZY` and `Stride3D.General`. WebGPU and WebGL
  sent only the extents and used the width as the distance between rows, so writing to a part of a view also changed elements outside it. The kernels use
  the view's own strides now, as CUDA, OpenCL and the CPU always did. Views with a stride in one dimension (`Stride1D.General`) and views passed to a helper
  that is not inlined were wrong too. Tests `ViewStrides_*`.
- **FIX (WebGPU, WebGL, Wasm): numbers next to a view in a struct argument** could arrive as another field's value: a `long`, an `Index2D` or a private field
  beside an `ArrayView`. One description of an argument's fields (`KernelArgumentFields`) serves the shader and the launch now. Tests `ViewInAStruct_*`.
- **FIX (WebGPU, WebGL, Wasm): empty views.** WebGPU refused a launch with an empty view into a buffer another argument uses ("Storage buffer aliasing
  detected"). `ArrayView.Empty`, a default view, empty 2D views, and empty views in a struct argument work. Tests `EmptyView_*`.
- **FIX (CUDA): a `bool` kernel argument next to a smaller one.** After a `byte` it arrived as true when it was false or stopped with "misaligned address", and
  an argument behind the two could make the launch fail with "too many resources requested for launch". Tests `BoolArguments_*`.
- **FIX (WebGL): an `Index1D` or `LongIndex1D` passed as an ordinary argument arrived as 0.** Test `DirectLaunch_SameResultsAsTheGeneralPath`.
- **FIX (WebGPU, Wasm, OpenCL; new on WebGL): `Half`, `BFloat16`, FP8 and FP4 fields of a struct** are read and written where the host has them. WebGPU gave a
  buffer of such structs the shader language's own layout (4 bytes a field), Wasm had the width of `Half` only, and OpenCL declared the fields as `float`
  (`Half` only on devices without `cl_khr_fp16`): the numbers were wrong without an error, in buffer elements and on some backends in arguments. WebGL
  refused such a struct. Next to a 64-bit field WebGPU refused it too. Tests `SmallFloatFields_*`.
- **FIX (CUDA): an FP8 or FP4 field of a struct moved two bytes instead of one**: a store at an even offset wrote over the field behind it, and an access at an
  odd offset stopped with "misaligned address". Neighbouring `BFloat16` or `bool` fields of an aligned struct are no longer loaded as a vector.
- **FIX (Velocity, CPU): an FP4 or QInt4 field accessed through its address (`view[i].P`)** was taken for an element of a packed view, which has two values in a
  byte: Velocity read outside the buffer, and the CPU backend refused the store.
- **FIX (WebGPU, WebGL): a struct argument without views arrives as the host has it.** WebGPU read its bytes with the shader language's own layout (wrong
  after the first `byte`, `short` or small float field, and for `double`), WebGL sent a `long` or `double` as one 32-bit number and lost the fields after a
  `Half`. The captured variables of a lambda had the same faults. Tests `StructArgument_*`.
- **FIX (CUDA, OpenCL, WebGPU, WebGL, Wasm): the value of a struct whose only field is a `byte`, `ushort` or `char` was read with a sign** (200 as -56).
- **FIX (WebGL): fields smaller than 4 bytes in a struct whose size is no multiple of 4** could be read from another byte of their word: the browser's shader
  compiler (ANGLE / Direct3D) got the byte position of `i * 6 + 3` wrong. A `[NoInlining]` helper that converts to or from FP8 or FP4 did not compile.
  Tests `ByteOffsets_*`, `SmallFloatFields_EveryCode`.
- **FIX (WebGPU on Windows, where the browser compiles with FXC): bytes, 4-bit values and small struct fields could be read from another place in their
  word.** FXC, Direct3D's old shader compiler, computes `((i * 6 + 3) & 3) * 8` as the constant 8. Browsers use it for WebGL, and for WebGPU where the newer
  DXC cannot run (graphics hardware below shader model 6). Chrome with DXC switched off: 5 of 12 byte tests were wrong, none are now. The generated WGSL and GLSL
  write `<< 3`, which FXC compiles right. C# code in a kernel was never affected: ILGPU turns such a multiplication into a shift. Shaders written by hand
  should use the shift too. `PMT_DAWN_DISABLE=use_dxc` runs the WebGPU tests with FXC. Tracked in
  [#13](https://github.com/LostBeard/SpawnDev.ILGPU/issues/13), with a [test page](https://lostbeard.github.io/webgl-fxc-byte-shift-test/) for other devices.
- **FIX (Wasm): struct arguments.** Small floats captured by a lambda were 0. A struct argument behind a `Half`, `BFloat16`, FP8 or FP4 argument could be
  written with the layout of the wrong parameter. In a kernel with barriers a struct with 64-bit fields behind another struct could lie at an address
  that its atomic loads trap on.
- **FIX (WebGPU): a launch with more than 65,535 groups in X runs exactly its groups** (found by Tuvok). WebGPU takes at most 65,535 in one dimension, so
  such a launch was sent as full rows: 70,001 groups ran as 131,070, and `Grid.DimX` counted them. Kernels that did not check the index against their data
  did extra work or wrote past it. A 2D launch whose X has no divisor that fits (a prime, for example) was refused. The surplus groups return at once now,
  `Grid.DimX` is the launch's, and `Grid.IdxY` / `Grid.IdxZ` stay 0 in a launch with groups in X only. Tests `SurplusGroups_*`.
- **PERF (WebGPU): a launch with 1D views and plain numbers is written straight from its arguments**, without the objects the general path builds. Every number type counts:
  also `sbyte`, `short`, `ushort`, `Half`, `BFloat16`, FP8 and FP4.
  `WebGPUBackend.DirectLaunch = false` switches it off, `WebGPUAccelerator.DirectLaunches` counts. Tests `DirectLaunch_*`.
  7 views + 2 ints, interpreted .NET in Chrome: 4 to 5 us a launch, 12 to 15 us without it in the same run; such a launch allocates no .NET memory.
  `WebGPUAccelerator.DispatchLog` gives the launches of one batch the same `Timestamp`, and setting `MaxDispatchLogSize` empties it.
- **Shader schema version 7** (`CapabilityProfile.CurrentSchemaVersion`): shader bundles built with an older version count as stale, and their kernels compile
  at run time until the library is rebuilt with this version.
- **PERF (WebGPU): a kernel launch costs over a third less host time.** Which argument goes to which binding or scalar slot was worked out again at every
  launch, although it never changes for a kernel; the first launch's result is kept now. 7 views + 2 ints, interpreted .NET in Chrome: 12-13 us a launch,
  18-20 us with the reuse switched off in the same run. Kernels with a struct argument (view fields, for example) keep working the layout out.
  About 1 us of the gain is smaller things: a kernel remembers the shader of its last launch, and the buffer overlap check does less.
  `WebGPUBackend.ReuseArgumentLayout = false` switches it off, `WebGPUAccelerator.ArgumentLayoutReuses` counts. Test `ArgumentLayout_RelaunchesUseTheirOwnViewsAndScalars`.
- **FIX (all backends): a loop with a constant number of rounds around a helper that stays a call was unrolled as if the call cost nothing**, up to 64
  copies of it. A helper stays a call when it is `NoInlining`, or when its kernel is already too large for more inlining. A browser inlines every one of
  those calls when it builds the pipeline (found by Geordi in SpawnDev.Codecs). A VP8 encoder's kernels: 250,043 lines of WGSL with ILGPU 5.4.94, 145,352 now;
  its first key frame on WebGPU, compiling included, 310 s and 119 s (RX 590, measured by Anakin). A call counts as its whole target now, so such a loop stays a loop; one around a small helper still unrolls.
  WebGL keeps unrolling the ones that store through a view, because it can write one element per store and thread
  (`LoopUnrolling.StoringCallsOnly`). Tests `UnrollCallCost_LargeHelperStaysInALoop_SmallHelperUnrolls`,
  `UnrollCallCost_StoreInALoopAroundALargeHelper_WritesEveryElement`.
- **NEW (CUDA): `CudaKernelStore.Enabled = true` keeps the PTX of compiled kernels on disk**, and the next start of the program loads them without
  running the compiler (off by default). A stored kernel is used only while its code, the static values it reads, the context's settings, the
  registered intrinsics and the device's architecture are unchanged. Docs: `Docs/precompiled-shaders.md`. ILGPU core: `PTXBackend.KernelStore`
  (`IPTXKernelStore`), `PTXBackend.IntrinsicsFingerprint`. Tests `CudaKernelStoreTests`. Measured by Lore with SpawnDev.ILGPU.ML on an RTX 2060 (i7-4770),
  the driver's own cache warm in both cases: first prompt of a Qwen4 cut to 3 blocks (61 kernels, 6,000 tokens) 4.7 s without the store, 2.6 s with it;
  of a 1.2 MB model (52 kernels) 1.9 s and 0.44 s. The first start, which writes the kernels, takes as long as one without the store.
- **CHANGE (WebGPU profiling): `WebGPUBackend.ProfileBatchSubmitCallers` needs `ProfileSubmitCallers = true` now.** `EnableDispatchProfiling` alone took a stack
  trace at every submit, and its time counted for the code around the submit (Tuvok saw D-FINE-S's heavy nodes much slower with the counters on).
- PMT: `PMT_WEBGPU_VERIFY=on` checks the packed scalars and the argument layout of every WebGPU launch against the reference code. The WebGPU lane passes
  with it and without it (1090 / 0 / 44 each).
- **FIX (Wasm): a dispatch queued behind one that failed never let go of its buffers.** It does not run, and it kept its claim on the buffers' contents, so
  every later host write to one of them made a full copy that stayed in memory until the buffer was disposed. Only after a failed dispatch (a trap). Test
  `Wasm_Serialized_FailedDispatch_LaterOnesReleaseTheirBuffers`.
- **The Wasm backend requires WebAssembly SIMD now.** Every current browser has it, and Blazor's default build does not start without it. In a browser
  without it there is no Wasm device: `WasmILGPUDevice.UnsupportedReason` says so, and backend selection goes on to the next backend. An app published
  with `WasmEnableSIMD=false` keeps the Wasm backend where the browser has SIMD, and its kernels use it there. Test `WasmSimd_IsRequiredAndDetected`.

## 5.4.95 (forks 2.4.51) - 2026-12-22

Gates: development machine (RTX 4070), all lanes, 11133 / 0 / 1364; SpawnDev.ILGPU.ML's expert and quantized tests on all seven lanes 510 / 0 / 66 (Tuvok, on 5.4.95-local.5: the same code).

- **FIX (WebGPU): a view of structs that does not start on a multiple of 256 bytes read and wrote the wrong elements.** A binding starts on such a multiple;
  the rest of the view's start travels as an offset the shader adds to its index. For elements the shader reads as a whole (16-byte structs bound as `vec4`,
  and every other struct of 32-bit fields) the host sent that offset in 32-bit words: a 4-float view at byte 192 used element 48 + i instead of 12 + i
  (Tuvok, SpawnDev.ILGPU.ML's Qwen4 experts). The kernel's metadata now says how many words an element has. Structs with 64-bit or 8/16-bit fields, primitive
  elements and whole buffers were right. Tests `StructSubView_*` (direct, in a struct argument, 2D, through a helper; read and write; 8, 12, 16 and 20 bytes).
- **FIX (WebGPU, WebGL, Wasm): `AsAligned` on a view inside a kernel (`AsAligned16()` and the like) is the same view everywhere now.** On WebGPU it hid the
  view it was made from: the shader indexed the bare binding, without the view's start and packing (silent wrong elements), and its `Length` was invalid
  WGSL. On WebGL the `Length` of an aligned sub-view was the whole parameter's, and two stores through different aligned sub-views could count as one
  address; on Wasm the length of an aligned view chosen at run time was refused. Tests `AsAligned16_*`.
- **FIX (WebGPU): `Length` of a view chosen at run time (`c ? a : a.SubView(..)`) when the choice is a whole kernel parameter.** It counted the padding
  before a view that does not start on a multiple of 256 bytes. Test `AsAligned16_ChosenAtRunTime_StartsAtTheChosenView`.
- **FIX (WebGL): whole elements of a 2D / 3D view of structs, and of a view of structs inside a struct argument,** can be read and written. The shader did
  not compile. Tests `StructSubView_2D_StartsAtTheView`, `StructSubView_InStructArgument_*`.
- **FIX (CUDA): `ArrayView.CopyTo` between overlapping ranges of one buffer gave wrong bytes for large ranges, without an error** (2 MB moved by 4 KB; 1000
  bytes came out right): one CUDA copy is undefined for them. **OpenCL** refused such a copy (`CL_MEM_COPY_OVERLAP`). Both behave like memmove now, on CUDA
  also inside a graph capture. Tests `CopyTo_LargeOverlappingRanges_LikeMemmove`, `CudaGraph_OverlappingCopies_ReplayLikeMemmove`.
- **Shader schema version 4** (`CapabilityProfile.CurrentSchemaVersion`): embedded shader bundles built with an older version lack the element size, so they
  count as stale and those kernels compile at run time until the library is rebuilt with this version.
- **FIX (WebGPU): `ArrayView.CopyTo` between two SubViews of one buffer.** It threw ("Source and destination are the same buffer": WebGPU's
  copyBufferToBuffer forbids it, and the byte-copy kernel cannot bind one buffer twice with a write); SpawnDev.Codecs' VP8 encoder hit it (Geordi). Such a
  copy now goes through a scratch buffer, which also makes overlapping ranges right (memmove). Test `CopyTo_SubViewsOfOneBuffer_LikeMemmove` on every backend.
- **PERF (Wasm, buffer homes): a pipeline candidate whose layout ends past the memory runs serialized at its homes** instead of starting a packed pipeline,
  which wrote back and dropped every held range: SpawnDev.ILGPU.ML's Kokoro did that once a sentence, 419 ranges / 549 MB (Tuvok run 259). Test
  `ResidentBuffers_CandidatePastMemoryEnd_NoPackedPipelineStart` (without the change: 6 ranges written back). Wasm lane 1089 / 0 with homes on and off.
- **FIX (Wasm, buffer homes, since 5.4.93): the linear memory no longer creeps up to its limit.** Buffer contents kept in the linear memory between
  dispatches may use a window above the homes: `WasmAccelerator.HeldRangeWindowBytes` (64 MB), or 4 x the bytes of the dispatch at hand. Before, a buffer
  that found no gap went past the highest one kept: SpawnDev.ILGPU.ML's Kokoro went from ~330 MB to the 1 GB limit, where small dispatches no longer
  ran as a pipeline (Tuvok run 262). Test `ResidentBuffers_ManyHeldRanges_MemoryStaysInWindow` (200 live outputs: 1130 pages, 3174 without the window).
- **PERF (Wasm, buffer homes): a pipeline start writes back only the buffers the pipeline reads and what its layout covers**, not every buffer kept in the
  linear memory (Kokoro: 587 MB a sentence, Tuvok run 262). Test `ResidentBuffers_PipelineStart_WritesBackOnlyWhatItTouches`; the random-chain test also
  runs with a small window and with host writes of a part of a buffer.
- **PERF (Wasm, buffer homes): small dispatches whose layout ended just past the memory ran serialized forever.** Such a dispatch now grows the memory
  enough for the next ones to run as a pipeline.
- **PERF (Wasm): the item loop of a kernel without barriers runs inside its module** (exported as `kernel_range`) instead of in the worker's JS. The JS loop is
  one function for all kernels of an argument count: once a page had run several, every item cost a generic call. A light kernel after others: 15 -> 2 ns an item
  (one worker); 1200 small dispatches like a pooled TTS sentence: 1515 -> 970 ms; a chain of 600: 950 -> 600 ms;
  a sentence of SpawnDev.ILGPU.ML's Kokoro: 2862 -> 2582 ms, the same audio bit for bit (Tuvok run 285). Kernels with much work an item are unchanged
  (matrix multiply, both loops in one page). `WasmBackend.KernelLoopInModule` (default on) is read when a kernel is compiled and at every dispatch, so loaded
  kernels can be measured both ways. Tests `ModuleLoop_OnAndOff_MatchHost` (red with one item too many, and with a wrong thread index),
  `ModuleLoop_OnAndOff_Report`; `WasmWorkers_HeavyThreads_Report` times both loops. Wasm lane 1093 / 0, and 1090 / 0 with homes and SIMD off.
- PMT: `PMT_WASM_HOMES=off` runs a sweep with buffer homes off. Wasm lane with the three changes above: 1091 / 0 with homes on and off.
- Wasm: `ResidencyDiagnostic` names why a pipelined dispatch was laid out packed with homes on ("pipelined laid out packed: <reason>").
- Wasm: `WasmAccelerator.StagedHostWriteBytesPeak` (also in `ResidencyDiagnostic`): the most bytes of staged host writes that waited behind work in flight at once; it also shows live buffers (count, MB) and host-write snapshots (MB).

## 5.4.94 (forks 2.4.50) - 2026-12-21

Gates: development machine (RTX 4070) 10984 / 0 / 1334; Wasm lane 1087 / 0 with homes on and off; SpawnDev.ILGPU.ML's AOT demo loads SD Turbo (Tuvok).

- **FIX (Wasm, AOT): many host writes or device copies queued behind work in flight no longer overflow the stack** ("RangeError: Maximum
  call stack size exceeded"). Each was a task awaiting the one before; when the work ahead finished they completed as one chain of inline
  continuations, as deep as the queue. The interpreter keeps those frames on its own heap; AOT keeps them on the Wasm stack. SpawnDev.ILGPU.ML's
  SD Turbo died at 86 % of its UNet upload (hundreds of streamed `CopyFromJS` chunks; found and traced by Tuvok). Queued operations now join one
  batch that a single loop applies in order. Test `OrderedHostWrites_ManyQueued_InOrderAtShallowStack` (2,000 writes behind a dispatch:
  47 frames deep; the old chain, 12,937). Wasm lane 1087 / 0 with homes on and off.

## 5.4.93 (forks 2.4.50) - 2026-12-21

Gates: development machine (RTX 4070) 10983 / 0 / 1324; Wasm lane 1086 / 0 with homes on and off.

Measured with buffer homes on against off (5.4.93-local.3, settled): SpawnDev.ILGPU.ML's qwen2.5 decode 728-742 -> 400-405 ms a token (5.4.91:
641-677), Kokoro even (~3.0 s a sentence; Tuvok run 257); SpawnDev.Codecs' Wasm jobs equal or faster, outputs identical: VP9 decode 358 -> 343 ms,
VP9 encode 513 -> 520 (within the runs' ranges), AV1+Opus decode 1526 -> 1347, FLAC decode 33 -> 20, WebP lossy decode 50 -> 43 (Geordi).

- **PERF (Wasm, buffer homes on): a buffer's range stays in the linear memory until something needs it there or in the buffer.** Each serialized
  dispatch wrote back and dropped the held range of every other buffer without a home (a model's pooled intermediates), although it did not
  touch their memory; the next reader copied them in again. Now only a range the dispatch writes over (its own buffer ranges, or its scratch,
  struct, shared and barrier regions) goes back; the layout puts a buffer whose range is still held back where it is, places the others around
  the held ranges (growing the memory once, within the homes' budget) and starts the dispatch's own regions past them. Host reads, host writes
  and device copies sync their buffer as before. Report `ResidentBuffers_PooledSentence_Report` (576 homed weights, a pool of 6 x 1 MB, 1,200
  steps): write-backs 1,200 MB -> 6 MB a sentence, 4,799 of 4,800 dispatches find their buffers in place, 844-885 -> 737-757 ms a sentence
  (homes off 879-966). Red check: keeping every range regardless fails 3 Wasm tests. Design reviewed by Tuvok (ML) and Geordi (Codecs).
- `ResidencyDiagnostic` counts write-backs by cause, with their bytes.
- **PERF (Wasm): `SynchronizeAsync` no longer writes every range held in the linear memory back to its buffer.** Whatever reads a buffer syncs
  that buffer first: ILGPU's copies, and now also the public `WasmMemoryBuffer.SharedBuffer` and `TypedArrayView` getters (ILGPU's own code
  uses raw accessors that do not). It wrote back ranges nobody read: 13.2 GB across SpawnDev.Codecs' Wasm jobs, which sync once a frame
  (Geordi, 5.4.93-local.1). Red check: getters without the sync fail `BufferResidency_EveryHostAccessSeesKernelResults` at its first host read.
- PERF (Wasm): ranges held away from a home are kept sorted by place, so a dispatch finds the ones it writes over, and a free place around
  them, by binary search instead of a pass over every held range. With lazy write-back a model keeps hundreds of them: SpawnDev.ILGPU.ML's Kokoro
  ran 31 % slower with homes on (layout +0.33, held ranges +0.14 ms a dispatch; Tuvok run 256). Report `ResidentBuffers_LongChainWithoutWaits_Report`
  (300 outputs alive, homes on): layout 0.22-0.25 -> 0.03-0.05 ms, held ranges 0.13 -> 0.01 ms a dispatch.

## 5.4.92 (forks 2.4.50) - 2026-12-21

Gates: development machine (RTX 4070) 10983 / 0 / 1324; Wasm lane 1086 / 0 with homes on and off; SpawnDev.Codecs' three trapping Wasm tests pass (Geordi).

- **FIX (Wasm, buffer homes, the default since 5.4.91): a view could be laid out at an odd address, and an atomic on it trapped** ("operation does
  not support unaligned accesses"; SpawnDev.Codecs' WebP encoder and weight-pack kernels, Geordi). When a large buffer stayed in place, the others
  were placed from the end of the last home, which is odd after a byte buffer of odd length; such a place could then also be kept. The start is now
  rounded up to 8, an unaligned place is never kept, and every layout is checked: a view not at a multiple of 8 throws a clear error instead of a trap
  in a worker. Test `ResidentBuffers_OddLengthHome_NextViewAligned` (without the rounding: buffer 1 at 15133). Workaround on 5.4.91:
  `WasmAccelerator.KeepBuffersResident = false`.
- `WasmDispatchProfile` times write-backs (deferred copy-outs) and counts their bytes.

## 5.4.91 (forks 2.4.50) - 2026-12-20

Gates: development machine (RTX 4070) 10982 / 0 / 1314; Wasm lane 1085 / 0 with homes on and off.

- **PERF (Wasm): buffer homes (`WasmAccelerator.KeepBuffersResident`) are ON by default again.** Buffers read again and again (a model's
  weights) keep a place in the linear memory and are copied in once. Off since 5.4.88 because SpawnDev.ILGPU.ML's Kokoro ran 6-7x slower; with the
  fixes since (5.4.89-5.4.91, below), measured on against off: qwen2.5 decode 705-709 -> 641-677 ms a token, Kokoro even (~2,900 ms a sentence,
  Tuvok runs 240-244); SpawnDev.Codecs (Geordi, outputs identical): AV1+Opus decode 1444 -> 1361 ms, VP9 decode 337 -> 337, AV1 encode
  1436 -> 1408, VP9 encode 486 -> 482, FLAC encode 18 -> 18, FLAC decode 28 -> 17, PNG encode 267 -> 272 (within the run's range), WebP
  lossy encode 1847 -> 1795, decode 45 -> 38. Set it false for the 5.4.90 behaviour.
- Wasm buffer homes (off by default): `ResidencyDiagnostic` names which test laid a dispatch out packed and dropped every home (over the budget, past
  1 GB, a pipeline candidate past the memory end or before a memory exists, then not pipelined).
- Wasm buffer homes (off by default): a pipeline candidate that does not join the pipeline (not worth one, a busy gate, a snapshot) is laid out
  again as the serialized dispatch it becomes. Laid out packed, because its homes reached past the memory, it dropped every home: SpawnDev.ILGPU.ML's
  qwen2.5 with homes on copied its weights in again ~3,200 times a block of 8 tokens (Tuvok run 239). Planned as a candidate, it also never made new
  homes, so a stream of small launches never gave its buffers one. Test `ResidentBuffers_CandidateNotPipelined_KeepsHomes` (without the second layout:
  homes 2 -> 0); Wasm lane 1084 / 0 with homes on and off.
- PERF (Wasm buffer homes, off by default): a dispatch with buffers that get no home (a model's pooled intermediates) no longer lists every home
  to lay itself out: with ~580 homes (SpawnDev.ILGPU.ML's Kokoro) that took ~0.09 ms a dispatch, homes on +6 % a sentence with no copy-in lost
  (Tuvok run 241). Homes are committed by a binary search instead of a scan of every home for each buffer. Report
  `ResidentBuffers_PooledSentence_Report` (576 weights, a pool of 6, 1,200 steps): layout 0.095 -> 0.010 ms a dispatch, homes on 858-892 ->
  740-760 ms a sentence (off 743-840). `WasmDispatchProfile` names the residency parts of prepare (layout, homes commit, held ranges).
- Wasm: `ResidencyDiagnostic` also counts why small flat dispatches did or did not pipeline (spread by measured cost, serialized work pending,
  not worth a pipeline, memory too small, gate busy, no free worker, started, joined).

## 5.4.90 (forks 2.4.50) - 2026-12-20

Gates: development machine (RTX 4070) 10980 / 0 / 1294; Wasm lane 1083 / 0 with the homes forced on; BrowserStack Mac (Apple GPU), WebGPU and WebGL lanes
1943 / 0 / 289.

- **Wasm buffer homes (`KeepBuffersResident`, still off by default): ranges held at their homes survive a pipeline start.** Every pipeline start dropped them,
  so with homes on qwen2.5's weights were copied in again after each pipeline (`ResidencyDiagnostic`: 2,471-3,670 copy-ins of homed buffers a run,
  Tuvok). Keeping every held range, as first written, also kept ranges of buffers without a home past the homes, where the pipeline puts its other buffers:
  a later serialized dispatch found one "in place" and read another buffer's bytes (ILGPU's Reduce, both switches on: a minimum of 0 instead of 1). Now only
  ranges AT their home are kept (`WasmResidency.FlushAllKeepHomed`), and each pipelined dispatch drops only the held ranges its own buffers overlap
  (`DropOverlapping`): dropping all of them whenever a pipelined dispatch planned a new home still copied qwen's weights in at almost every dispatch
  (~3,600 homed copy-ins a run, 5.4.90-local.1).
- Homes on, the residency's bookkeeping no longer scans every held range at each dispatch: held ranges are kept by buffer, the few not at their home
  apart, a planned dispatch whose buffers all have homes skips the plan, and overlaps are found in the sorted homes (qwen2.5's serialized dispatches
  took ~0.16 ms more to prepare with ~1,200 held ranges). With homes and this on: Reduce and the tiny-budget chains 11 / 0 (7 failures
  before), the Wasm lane 1082 / 0.
- Homes on, a device copy into a buffer whose range is held in the linear memory (a KV-cache append) writes the same bytes to the held range and keeps it:
  dropping it copied the whole cache in again after each token (qwen2.5: 509 of the last ~1,000 homed copy-ins a run). This applies with homes off too, where
  a range is held between consecutive serialized dispatches. A pipeline candidate no longer plans new homes: they pushed its layout past the memory, and the
  packed fallback dropped every held range (2,020 homed copy-ins in qwen's first run, 395 in the second). Test
  `ResidentBuffers_DeviceCopyIntoHomedCache_MatchHost` (fails without the second write); Wasm lane 1083 / 0 with homes on and off.
- **FIX (precompiler, Windows): an embedding build no longer leaves its copy of the assembly in the temp folder.** The tool loads a copy, which stays locked
  until it exits, so its own clean-up always failed: 3,024 folders, 16 GB on one machine (found by Tuvok). Each run now deletes the folders of ended runs
  (the folder name carries the process id; older ones without it after an hour), so at most the last run's stays. Test
  `PrecompileWorkFolderTests`; three runs of the tool: one folder after each.

## 5.4.89 (forks 2.4.50) - 2026-12-18

Gates: development machine (RTX 4070) 10978 / 0 / 1284; Wasm lane 1082 / 0 alone with the homes forced on.

Buffer homes (`KeepBuffersResident`) stay OFF by default: on SpawnDev.Codecs' Wasm jobs they gain (VP9 decode 355 -> 336 ms, WebP decode 45 -> 37, FLAC
decode 26 -> 17) except VP9 encode (476 -> 498). The read-only analysis below is a gain with them off: qwen2.5 on Wasm 796-812 -> 739-748 ms a token,
Kokoro 3.0 -> 2.9 s a sentence with ~2,700 fewer write-backs (Tuvok, 12 threads).

- **PERF (Wasm): a memory grow no longer makes every worker compile every kernel again.** The host forgot which workers held which kernel module
  at each grow, so each kernel got a new id and was compiled on every worker at its next use; a grow keeps the memory (and its id), so the modules
  and instances stay valid. It also reset the measured kernel times (`SizeWorkersByCost`). A new memory still starts over. Checked with a grow
  forced on every dispatch (`WasmBackend.ForceGrowEachDispatch`) over the radix sorts, the random chains and the buffer tests: 11 / 0.
- **FIX (Wasm, buffer homes, off by default): only buffers used again and again get a home.** 5.4.87 gave every buffer one, so
  SpawnDev.ILGPU.ML's Kokoro filled the memory to its 1 GB cap with ~1,200 intermediates: 794 grows (each a recompile, see above), then 585-810
  evictions a sentence and a starved pipeline (170 -> 22 pipelined): 3.2 -> 21 s (`ResidencyDiagnostic`, Tuvok). A buffer now gets a home once
  4 serialized dispatches in a row have only read it (`WasmResidency.HomeFromUse`; a dispatch that may write it, or a host write, starts the count
  over): weights within a pass, intermediates never, also not pooled ones written at each reuse (counting every use still homed SpawnDev.ILGPU.ML's
  pool buffers: Kokoro 3.0 -> 4.0 / 6.6 s). The others are packed past the homes. Report `ResidentBuffers_LongChainWithoutWaits_Report` (300 outputs alive: the memory no
  longer grows, homes on 909-923 against off 923-981 ms). `KeepBuffersResident` stays off by default until the models agree.
- `WasmAccelerator.ResidencyDiagnostic`: homes, held ranges found in place, write-backs, evictions, pages, memory grows, pipelined dispatches.
- PERF (Wasm): the read-only analysis (`WasmParamAccess`) also follows the view fields of structure parameters: `ArrayView1D<T, Stride1D.Dense>`
  (a view and its extent, the parameter shape of SpawnDev.ILGPU.ML) counted as written, so ML's inputs were written back at every wait and never
  got a home. Test `ReadOnlyBuffers_ArrayView1DParameters` (with every parameter called read-only, three tests fail).
- `ResidencyDiagnostic` also counts copy-ins of buffers that have a home. Homes on, every pipeline start still drops the ranges held at homes (so qwen2.5's
  weights are copied in again after each pipeline): keeping them is written but switched off (`KeepHomesAcrossPipelines`, internal), because with it
  ILGPU's Reduce tests read a minimum of 0 instead of 1 with homes on; with it off they pass.
- Homes on: buffers without a home keep the place the previous dispatch gave them above the homes (as `KeepBuffersInPlace` without homes): packed
  afresh at each dispatch, SpawnDev.Codecs' VP9 decode ran 328 -> 355 ms with homes on.

## 5.4.88 (forks 2.4.50) - 2026-12-18

Gates: development machine (RTX 4070) 10976 / 0 / 1264; Wasm lane 1080 / 0 alone.

- **FIX (performance regression of 5.4.87, Wasm): `WasmAccelerator.KeepBuffersResident` is off by default.** With the buffer homes on,
  SpawnDev.ILGPU.ML's Kokoro text to speech on Wasm ran 6-7x slower (one sentence: 3.2-3.4 s with them off, 20-22 s on; a SynchronizeAsync after
  every node made it fast again, so something builds up over a long chain without a wait). Its qwen2.5 decode gains from them (830 -> 628 ms a
  token), so they stay available: set `WasmAccelerator.KeepBuffersResident = true`. Off is 5.4.86's behaviour.
- **PERF (Wasm): a serialized dispatch posts to each worker in one interop call.** Each worker got a message object whose every property, and every
  element of its arrays, crossed to JavaScript in a call of its own, with the worker script as text: 0.036 ms a worker. The script now goes by id
  and the numbers in one packed header; the worker receives the same message. Posting to 10 workers 0.36 -> 0.23 ms; a light dispatch on one
  worker 0.36 -> 0.26 ms. Report `WasmDispatchProfile_Serialized_Report` (`WasmDispatchProfile` now also reports the serialized answers: host
  handling and the workers' kernel loop time).
- **FIX (performance, Wasm): with buffer homes on, pipeline candidates left the pipeline.** A pipelined dispatch joins only a memory already large
  enough, and laid out at homes a dispatch could reach past its end: 47 of SpawnDev.Codecs' 234 pipelined VP9-encode dispatches (the motion-search
  pyramid) became serialized, the encode 8 % slower than with homes off. A pipeline candidate whose homes do not fit the memory is laid out packed.

## 5.4.87 (forks 2.4.50) - 2026-12-18

Gates: development machine (RTX 4070) 10975 / 0 / 1254; Wasm lane 1079 / 0 alone. **Regression: Kokoro on Wasm 6-7x slower with the homes on (the default); 5.4.88 turns them off by default.** SpawnDev.ILGPU.ML's qwen2.5 0.5B (Q8_0) decoding on Wasm, 12 threads:
830 ms a token with the homes off, 627-628 ms with them on (copy-in 0.418 -> 0.178 ms a dispatch); 1071 ms on 5.4.84.

- **PERF (Wasm): buffers keep a home in the linear memory across dispatches.** A kernel runs on copies of its buffers in the linear memory, and only
  a range the previous dispatch left at the same place was found again, so a model's weights were copied in at every launch (qwen2.5 0.5B: about
  500 MB a token). Each buffer now gets its own place, kept across serialized dispatches, and finds its bytes still there whatever ran in between,
  unless the memory needed the room: the homes take at most half the maximum linear memory, the least recently used go first (written back), and
  a dispatch that does not fit is laid out packed. The places are planned before the memory's gate and taken under it, so another accelerator on
  the same memory cannot meet an eviction. A dispatch zeroes only its own regions, past every home, also in the pipeline worker (it zeroed
  every gap up to its end: with a 64 MB home below, each small pipelined dispatch took 14 ms). Pipelined dispatches do not keep homes. 24 weight buffers of 2 MB read in turn, serialized, a wait every round: 11.2-11.6 -> 7.5-7.7 ms a round. Switch:
  `WasmAccelerator.KeepBuffersResident`. Tests `ResidentBuffers_TinyBudget_RandomChains_MatchHost` (homes evicted all the time, host writes and
  reads, buffer copies, waits, pipelining on and off; it found a held range a packed layout had left outside any home), report
  `ResidentBuffers_WeightsLoop_Report`.

## 5.4.86 (forks 2.4.50) - 2026-12-18

Gates: development machine (RTX 4070) 10973 / 0 / 1234; Wasm lane 1077 / 0 and WebGL lane 874 / 0 alone.

- **FIX (correctness, WebGL): a write through a view held in a struct was lost, with no error.** The IR unwraps a struct whose only field is a
  view to that view; the input binding mirrored that, the output mapping did not, so the kernel's result never reached the buffer. Outputs now
  find that view, and an output that finds no buffer throws instead of being skipped. Test `ReadOnlyBuffers_EveryWriteReachesTheHost`.
- **PERF (Wasm): buffers a kernel only reads are not written back.** After a dispatch a buffer's range stays in the linear memory, marked dirty, and
  is copied back to the buffer when the host or another path needs it. Every buffer was marked dirty, so waiting for a kernel that reads large
  weights wrote them all back. A view parameter now counts as read-only only when every use of it, and of every address derived from it, is a
  read (`WasmParamAccess`; a store, an atomic, a call, a view in a struct, a pointer turned into an integer: written). Tests
  `ReadOnlyBuffers_EveryWriteReachesTheHost` (written directly, through a NoInlining helper, an atomic, a SubView, a Cast, a view in a struct, with
  host writes between) and `ReadOnlyBuffers_AreNotWrittenBack`; calling every parameter read-only fails three tests.

## 5.4.85 (forks 2.4.50) - 2026-12-18

Gates: development machine (RTX 4070) 10961 / 0 / 1224. Wasm radix sort tests inside the gate 159 s (5.4.84: 180, 5.4.83: 170): 5.4.84's slower
reading was not the barrier rule.

- **FIX (performance, Wasm): the measured time of a kernel is kept per set of its scalar arguments.** 5.4.83 kept it per kernel and thread count, so
  one kernel launched with the same number of threads over different shapes (SpawnDev.ILGPU.ML's quantized multiply gave every shape about 128
  threads) shared one entry, and the last shape measured gave its time to all: a heavy one could run on one worker, a light one on all of them.
  The key now also holds a hash of the scalar arguments (numbers and plain structs; views and the index are left out). A shape not measured yet
  still starts from the kernel's last time per thread. Test `WasmWorkers_SizedByMeasuredWork` (light and heavy launches alternating; it fails
  with the arguments left out of the key).
- `WasmAccelerator.SpreadFromMs` (default 1.5): the measured time from which a kernel without barriers gets more workers than its thread count
  gives. Report `WasmSpreadThreshold_Report` (a chain of light pipelined kernels with a medium one of 54 threads between them).

## 5.4.84 (forks 2.4.50) - 2026-12-17

Gates: development machine (RTX 4070) 10960 / 0 / 1214. Wasm lane alone 1074 / 0, also with every barrier dispatch forced onto one worker. Its
radix sort tests: 160-161 s with the barrier rule off, 145-147 s with it on, run alone; inside this gate they took 1-2.5 s longer each than in
the 5.4.83 gate (under investigation).

- **PERF (Wasm): a dispatch over large buffers does not start a pipeline when the program waits for it soon.** The pipeline worker copies its
  buffers in anew for every pipeline, while the serialized path finds those of the previous dispatch still in place. Against that the pipeline
  saves about 0.2 ms a dispatch. A pipeline now starts only when copying the bound buffers (about 8 MB a ms) costs less than that saving times
  the number of dispatches the program queued before it last waited. A copy and a kernel over a 64 MB buffer, then SynchronizeAsync: 19.8 ->
  8.5 ms; with a barrier kernel 30.6 -> 11.4 ms. 25 such pairs before a wait stay pipelined (20 ms), and small dispatches are unchanged.
- **PERF (Wasm): a small kernel with barriers runs on one worker when that is faster.** Every worker took a slice of the threads of each group,
  and all of them met at every barrier, so a dispatch of a few small groups (a codec's wavefront step) cost about 1 ms on 10 workers, against
  0.2-0.4 ms on one. Per kernel and shape (groups, group size), a dispatch that took less than 3 ms on the pool is now timed on one worker too,
  and the faster runs. Each counts as the fastest of its last 8 runs (interference only adds time; an average kept a few slow runs for hundreds of
  dispatches), runs in which a worker first compiled the module are not counted, and the other choice is timed again every 32nd dispatch while
  the two are close, every 256th otherwise. A heavy barrier kernel (a radix sort pass) is never tried on one worker. Test kernel with three
  barriers, ms a dispatch: 3 x 16 threads 0.81-0.83 -> 0.22-0.23, 3 x 64 0.89-0.97 -> 0.23-0.24, 16 x 64 1.01 -> 0.26, 64 x 64 1.51-1.52 ->
  0.43-0.44; the Wasm radix sort tests 160-161 -> 145-147 s. SpawnDev.Codecs' WebP lossy encoder 2258 -> 2071 ms. Switches:
  `WasmAccelerator.ChooseBarrierWorkersByTime`, `WasmAccelerator.BarrierMinThreadsPerWorker`. Test `WasmBarrierWorkers_Report`.

## 5.4.83 (forks 2.4.50) - 2026-12-17

Gates: development machine (RTX 4070) 10959 / 0 / 1204. Whole models on Wasm with SpawnDev.ILGPU.ML, its new kernels in all runs, and
the two changes below: Depth Anything at 518 x 518 6.9 s without the first, 3.3 s without the second, 2.8 s with both; background removal
(RMBG) at 1024 x 1024 11.9 / 7.3 / 5.5 s.

- **PERF (Wasm): the number of workers follows the work, not only the number of threads.** A kernel without barriers got one worker per 65,536
  threads (`WasmAccelerator.NonBarrierMinItemsPerWorker`), whatever a thread costs, so a kernel of few threads with much work each (a
  matrix multiply, a convolution) ran on one. The workers now report the time of their kernel loop, and the next dispatch of that kernel and
  thread count gets a worker per 0.4 ms of it, from 1.5 ms on and never fewer than before. The first dispatch still goes by the thread
  count. Matrix multiply in Chrome, 10 workers, 32 columns per thread: 512 x 512 x 512 9.6 -> 3.1 ms, 400 x 384 x 1536 20.6 -> 4.7 ms;
  15 x 640 x 1024 (1.2 ms) and smaller stay on one worker. Switch: `WasmAccelerator.SizeWorkersByCost`. Test `WasmWorkers_SizedByMeasuredWork`.
- **PERF (Wasm): large buffers stay in place between dispatches.** A kernel runs on a copy of its buffers in the linear memory, and a buffer still at
  the same place from the previous dispatch is not copied again. Buffers were packed in argument order, so in a chain (a -> b, b -> c) each
  one moved, and was copied out and in, whole, at every step. A buffer of 64 KB or more now keeps its place and the others go around it.
  25 pairs of small dispatches over a 64 MB buffer: 653 -> 23 ms. Switch: `WasmAccelerator.KeepBuffersInPlace`. Tests
  `BufferPlacement_RandomChains_MatchHost`, `WasmPairLatency_Report`.

## 5.4.82 (forks 2.4.50) - 2026-12-17

Gates: development machine (RTX 4070) 10943 / 0 / 1154. SpawnDev.ILGPU.ML's matrix multiply, convolution and fusion tests and one voice cloning run
on every backend: 306 / 0.

- **PERF (Wasm): SIMD within one thread.** A loop that keeps sums over a few neighbouring f32 elements (`c0 += x * b[w]; c1 += x * b[w + 1];
  ...`, the inner loop of a matrix multiply or convolution) now runs four of them as one v128 operation; until now only neighbouring
  THREADS were joined. The results keep their bits (no fused multiply-add, same order). It takes loop-carried sums built from +, -, *, /
  and multiply-add over consecutive loads and shared factors; kernels with barriers, and groups with a store between their loads, stay
  scalar. Matrix multiply in Chrome (on 1-2 workers: so few threads get no more): 512 x 512 x 512 with 32 columns per thread 23.9 -> 9.2-10.3 ms, 400 x 384 x 1536 with 8
  columns 24.5 -> 16.2 ms. In SpawnDev.ILGPU.ML, with its kernels rewritten for it: matrix multiply 512 x 512 x 512 27 -> 10 ms, 3 x 3
  convolution of 32 channels at 256 x 256 83 -> 39 ms. How many neighbouring elements to take (8, 16, 32) is worth measuring: data that lies
  a power of two apart competes for the same cache lines. With rows of 1,024 floats a matrix multiply with 8 columns got slower
  (2.5 -> 4.2 ms) and 16 and 32 got faster; those convolutions were fastest with 8. Switch: `WasmBackend.WithinThreadSimd`. Tests
  `WithinThreadSimd_*`.

## 5.4.81 (forks 2.4.50) - 2026-12-17

Gates: development machine (RTX 4070) 10930 / 0 / 1134; BrowserStack Mac (Apple, Chrome) WebGPU and WebGL lanes 1937 / 1 / 257 (5.4.80: 5 failures): the one test finds its
WebGL context lost late in the lane, as on 5.4.80, and passes in a small run.

- **FIX (correctness, Wasm): a barrier inside a loop in a helper function.** A kernel calls a helper that waits at barriers again
  and again until the helper is done. It made a fixed number of calls, the barriers written in the helper plus one, so a
  barrier in a loop left the helper unfinished and the kernel went on with its result (0), with no error. The call is now
  repeated until the helper says it is done, also for a helper that returns nothing and for a helper inside a helper. A helper
  that is one straight block of code with a barrier compiled to an invalid module; it runs now. Wasm lane 1063 / 0.
  Tests `BarrierInLoopInsideHelper_EveryPassRuns`, `LongSums_ThreadIndependentLoop_MatchHost`.
- **PERF / FIX (WebGL): a host write into part of a buffer uploads only that part.** Every `CopyFromCPU` / `MemSet` on a sub-view
  uploaded the whole buffer's texture again. 10,000 small writes into buffers growing to 25 MB: 13.3 s -> 1.8 s on an RTX 4070; on an
  Apple GPU they ended in a lost context after 72 s. Test `PartialHostWrites_OnlyTheirRangeChanges_KernelReadsThem`.
- Tests: `DispatchTimestamps_DrainReturnsWhileTheProducerKeepsDispatching` sizes its dispatches on the device (about 60 ms each): its fixed
  1,000,000 iterations per thread ran into macOS's GPU time limit on Apple GPUs.
- Test `HelperCalledWithLiteralAndRuntimeValue_UsesTheLiteral`: an Apple Metal compiler bug (WebKit 329094, M3 and later) gives a
  helper the wrong argument when the run-time values come from a uniform buffer. ILGPU's WebGPU kernels read storage buffers
  and are right; the test keeps it so.

## 5.4.80 (forks 2.4.50) - 2026-12-16

Gates: development machine (RTX 4070) 10898 / 0 / 1133; BrowserStack Mac (Apple, Chrome) WebGPU and WebGL lanes 1928 / 5 / 256: three fail there on 5.4.78 too, two lost the
GPU and pass alone; WebGPU lane here with the Apple guard forced on 1070 / 0 / 20; all 1,303 SpawnDev.Codecs WebGPU tests on a Mac:
no failure from ILGPU.

- **FIX (correctness, WebGPU on Apple GPUs): 64-bit sums in a loop.** Apple's Metal compiler doubles an emulated 64-bit sum
  when the loop depends only on constants and buffer contents and another of its sums is added to once more after it
  (reproduced in 12 lines of plain WGSL on an Apple M4; 5.4.78 fixed the same bug on WebGL). An implicitly grouped kernel
  avoids it through its exit for surplus threads; an explicitly grouped one (`KernelConfig`) has none. The 64-bit values
  that enter a loop now go through an OR with an opaque zero made from the workgroup number, once, before the loop
  (`WebGPUBackend.GuardAppleCompiler`, on for Apple adapters and for those whose vendor the browser hides; other devices get
  the code they had). Test `LongSums_ThreadIndependentLoop_MatchHost`.
- **FIX (correctness, precompiled shaders): a device's guards reach offline generation.** `ShaderCompiler` ignored the
  profile's error-term guard, so the precompiler found every WebGPU shader independent of it and a guarded device (a Mac)
  could load unguarded embedded code for emulated doubles and the accurate float math. The guard's key is now
  `wgsl:f64-guarded-v2`: bundles built on 5.4.79 or older no longer match a guarded device, whose kernels compile at run time
  until the library is rebuilt. Other devices are not affected. Test `PrecompiledShaders_DeviceGuards_ReachTheCode`.
- **FIX (precompiled shaders): a WebGPU kernel that uses neither f16 nor subgroups gives the same WGSL on every device.**
  `enable f16;` was written wherever the device has f16, and a blank line wherever it has f16 or subgroups, so the precompiler
  counted such kernels as dependent on both: libraries shipped a copy per preset, and Apple Macs (f16 emulated, subgroups on)
  matched none, 0 of SpawnDev.Codecs' 68 (found by Geordi). `enable f16;` is now written only for a module that uses f16.
  All 68 match now, and SpawnDev.Codecs.dll went from 44.6 to 29.3 MB with no change to the project.
  Test `PrecompiledShaders_DeviceFeatures_OnlyWhereUsed`.
- **NEW: preset `WebGPU-Dekker-Subgroups`** (`CapabilityProfiles.WebGPUSubgroups`), the combination Apple Macs have, for
  libraries whose kernels do use subgroups. Not in the default profile list: add it to `SpawnDevPrecompileProfiles`.
- **NEW: the precompiler warns about a WebGPU kernel with more than 10 storage buffer bindings**, which many devices do not load.
- Tests / tooling: PlaywrightMultiTest names its own time limit when it stops a test process (it read as "exited with code
  -1"), and runs the two-lane Velocity radix sorts last, one at a time: beside other CPU-heavy tests the 4M sort had not
  finished after 20 minutes in the 5.4.79 gate (66 seconds alone).

## 5.4.79 (forks 2.4.50) - 2026-12-16

Gates: development machine (RTX 4070) 10882 / 1 / 1115; the one failure, `VelocityScalar2Tests.RadixSortDescending4MTest`,
was stopped at the test runner's 1,200 s limit while sharing the CPU with the other lanes, and passes alone on the same
commit in 66 s (no Velocity code changed). BrowserStack Mac (Apple M6) canary, atan2 and double set 8 / 0 / 2; reciprocal,
negative zero and math set on WebGPU and WebGL 20 / 0.

- **FIX (correctness, WebGPU and WebGL): `1f / x` is .NET's, bit for bit.** The optimizer turns a literal 1 over x into
  its own operation, and both browser backends emitted that with the GPU's division, which WGSL and GLSL ES let be 2.5
  ulp off: on an RTX 4070, 14 % of random x were 1 ulp off (`1f / 33`). It now uses the same correctly rounded division as
  `a / b` (`MathMode.Fast` keeps the GPU's). On Apple WebGL the compiler also rewrote `1f / x < 0f` to `x < 0f`, so the
  usual test for a negative zero said no (SpawnDev.ILGPU.ML's hand-written atan2 gave +pi for atan2(-0, -1), Tuvok).
  Cost: a reciprocal now costs what `a / b` does, and cold compiles of math-heavy shaders take about 12 % longer.
  Tests `FloatReciprocal_CorrectlyRounded_MatchesHost`, `NegativeZero_ByTheSignOfItsReciprocal_MatchesHost`.
- **Codegen schema version 3**: shader bundles embedded by a library built with an older SpawnDev.ILGPU are stale (they hold
  the old reciprocal); their kernels compile at run time until the library is rebuilt on 5.4.79.
- **FIX (WebGL on Apple GPUs): a dispatch the GPU aborted throws instead of returning zeros.** When a thread runs a very
  long loop, an Apple GPU can abort the draw within milliseconds and report nothing: its results are zeros, the context
  is not reported lost, every later draw returns zeros, and later shader compiles fail without a log. That is what broke
  SpawnDev.ILGPU.ML's benchmark page (InstanceNorm over a whole 224 x 224 plane per thread). On an Apple GPU the backend now
  runs a small draw with a known answer when a dispatch's whole output is zero and before a host readback, throws naming
  the kernel, and refuses later dispatches of that accelerator with the same reason. Limits and how to split such a loop:
  Docs/kernels.md. A page the browser refuses a WebGL context (Chrome does after a few aborts) gets an error that says so.
- **NEW: `WebGLAccelerator.DebugDispatchCanary`** (off by default): the known-answer draw after every GPU operation; the first
  wrong one is reported with the operation and the 40 before it.
- Tests: WebGL tests fail, not skip, when WebGL worked earlier in the page and is gone; `Loop_RunsPast100000Iterations`
  skips on Apple WebGL (its threads loop 500000 times, which that GPU aborts).

## 5.4.78 (forks 2.4.50) - 2026-12-15

Gates: development machine (RTX 4070) 10848 / 0 / 1095; BrowserStack Mac (Apple M4 / M6, Chrome 159) WebGL double and
loop tests 18 / 0, WebGL lane 859 / 2 / 230 (the two open Mac items; the lane had 18 failures on 5.4.77).

- **FIX (correctness, WebGL on Apple Metal): emulated doubles lost their low half.** ANGLE's Metal backend regrouped
  the error terms of the double-float library: `l - (s * u_one - c)` became `(l + c) - s`, which reuses `s` and cancels
  to 0, so a double loaded, stored, converted or added came back as its float value (`(double)int.MaxValue` =
  2147483648, `Math.Truncate(1e15)` = 999999986991104; Apple M4 / M6 on BrowserStack). Multiplying by the opaque
  `u_one` cannot stop that; on an Apple GPU every rounded sum and error-term subtraction now also goes through
  `_f64_keep` (an OR with a zero the compiler cannot see, as the WGSL library's `_f32_opq`). BrowserStack Mac, the WebGL
  double tests that failed: 21 of 23 pass (the two left are not doubles). Apple GPUs only
  (`WebGLBackend.GuardAppleCompiler`, set from the renderer string; part of the kernel cache key and the precompiled
  profile): on every device it roughly doubled D3D's compile time of heavy double kernels (a libm test 38 s -> 87 s cold
  on an RTX 4070, and one failed to link under load; now 39 s). Test `AppleGuard_FollowsRenderer_AndGlslFollowsFlag`.
- **Wasm backend without SharedArrayBuffer: skipped with a reason instead of a TypeError.** The Wasm backend runs
  kernels on workers sharing one `WebAssembly.Memory`, which needs `SharedArrayBuffer`, which browsers give only a
  cross-origin isolated page. On a page without it (an iPad on BrowserStack where the demo's isolation service worker
  did not take effect) the device was registered anyway and the first allocation failed with "TypeError: undefined is
  not a constructor". New `WasmILGPUDevice.IsSupported` / `UnsupportedReason`: the device is not registered there
  (backend selection skips Wasm, as WebGPU without an adapter), `WasmAccelerator.Create` throws a
  `NotSupportedException` naming the COOP / COEP headers, and the demo's benchmarks and Wasm tests show that reason.
- **FIX (robustness, WebGPU): an abandoned buffer no longer breaks the next submit.** A pending batch record names the
  buffers it uses by their JS id. A buffer dropped without `Dispose` right after a small upload (a failed model load
  on an Apple Mac: SpawnGen / ML 5.8.73, found by Lore and Tuvok) could be finalized before the batch was submitted,
  and the next unrelated submit then failed "upload target ... is not held". Each record now holds every object it
  names until the batch is submitted. Test `AbandonedBufferWithPendingUpload_NextSubmitStillWorks` (red without the
  fix on both WebGPU lanes; finalizers in browser .NET run only after a return to the event loop, so the test yields).
- **FIX (correctness, WebGL on Apple Metal): 64-bit integer loops.** Apple's Metal shader compiler (through ANGLE)
  miscompiled a loop carrying emulated 64-bit (`uvec2`) accumulators: each iteration also added the previous counter
  (`NoInliningCompressShapedLoopBitExactTest`; reproduced in a bare WebGL2 page on an Apple M4 and M6, where ANGLE's
  translated Metal source was faithful, so the bug is in Apple's compiler; several hand-written loops of the same shape
  were right). Integer vector values carried across a loop's back edge now go through an OR with the opaque zero on an
  Apple GPU (the same switch), which fixed it. Scalar counters are left alone: guarding them too hid them from the loop analysis. BrowserStack Mac WebGL
  lane: 2 failures left of 18 this morning (`Loop_RunsPast100000Iterations` returns zeros there without the guard too,
  and the next test's compile then fails); local WebGL lane unchanged (861 / 0, 42 s).
- WebGL: a lost context, or a shader compile that fails with no log, now says so (with the source) instead of
  "Vertex shader compile error: ". On ANGLE over Apple's Metal a draw the GPU aborted for running too long left later
  compiles failing silently (`Tests23_InstanceNormShape_24Iterations`, now 64 x 64 instead of 256 x 256: the test
  guards the 24-iteration buffer pattern, and its 32 threads looping 131072 times each ran past Apple's GPU time limit).
- Tests / tooling: PlaywrightMultiTest treats Playwright's 30 s limit on one state check as "not finished yet" (a long
  D3D compile in Chrome's GPU process held up the page, and a passing test was reported as "did not finish within
  600 s"), and starts every Blazor publish from an empty folder (old fingerprinted files had grown to 6.9 GB). It bounds every page poll and the single-pass runner's wait on the host: a page whose
  main thread never yields no longer stalls a lane past its time limit (Tuvok found it in an ML gate: 63 min).

## 5.4.77 (forks 2.4.50) - 2026-12-15

Gates: development machine (RTX 4070) 10836 / 0 / 1085; BrowserStack Macs (Apple M4 / M6, Chrome 159) math set (float and
double MathFunctions on WebGPU and WebGL) 19 / 0, full browser suite 3991 / 30 / 353 (5.4.75: 3752 / 50 / 560; the 30 are
open Mac items, the two that repeat fail the same on 5.4.76).

- **FIX (accuracy, WebGPU on Apple Metal and other compilers that regroup float math).** WGSL lets a device's compiler
  reassociate and fuse float operations (spec 15.7.5), and Apple's Metal does: it cancelled the error terms the accurate
  math is built from. On an Apple M6 (Chrome 159, BrowserStack) `MathF.Cos(100)` was 24 ulp off and |x| near 2000 5.6e-5,
  `Sinh(88.7)` NaN, `Cosh(88.7)` 53 ulp, `Pow` up to 14 ulp. Where ILGPU's probe finds such a compiler
  (`WebGPUBackend.GuardF64ErrorTerms`), the sin / cos range reduction and every rounded value of the error-free transforms
  (TwoSum, the Veltkamp split, two-product, the double-float add and multiply, the two-step scalings near overflow) go
  through an XOR with a zero the compiler cannot see. New public `IntrinsicMath.Accurate.Keep(float)`: that guard on such a
  device, the identity everywhere else (CUDA, OpenCL, Velocity, Wasm, WebGL redirect it). WebGPU `MathF.Sinh` / `Cosh` now
  use the accurate versions (WGSL's own: sinh(1e-7) = 1.19e-7 on Metal). On the BrowserStack Mac the float and double
  `MathFunctions_*` tests pass on WebGPU (before: sin / cos / tan / sinh / cosh / pow failed); new test
  `MathFunctions_Float_ReassociationGuardOn_MatchHost` runs the float set with the guard forced on, and checks the WGSL holds it.
- **FIX (accuracy, WebGL on Apple Metal).** The GLSL sin / cos range reduction keeps each step (cos(100) 24 ulp on an
  Apple M6), and atan2 tests zeros by their bits: a GPU that flushes subnormals compared a subnormal y equal to 0 and
  returned y (`atan2(3.9e-39, 9.8e-39)` = 3.9e-39 on an Apple M4).
- Tests: `FloatContraction_PlainMulAdd_*` and `FloatConstantChains_AreNotRegrouped` skip on a WebGPU device whose compiler
  regroups float math (the probe), as on WebGL: WGSL allows it there, and ILGPU's own order is checked on every other device.

## 5.4.76 (forks 2.4.49) - 2026-12-15

Gates: development machine (RTX 4070) 10834 / 0 / 1076; BrowserStack Mac (Apple M6, Chrome 159) VecShared 14 / 0;
SpawnDev.ILGPU.ML WebGPU lane on the release candidate 1255 / 0 / 63, and its Mac set 20 / 20 (Depth Anything 3 matches the
reference again).

- **FIX (correctness, WebGPU): a data race in shared arrays viewed as 16-byte elements.** WGSL 8.5.1.3: "A write access
  to a component of a vector may access all of the memory locations associated with that vector", so lanes of one
  workgroup `vec4` written by different invocations race. ILGPU declared a shared array viewed both as 32-bit scalars and
  as 16-byte elements (or holding a 16-byte struct the WGSL types as a vec4) as `array<vec4<S>>` and wrote single lanes
  into it. Apple's Metal does what the spec allows (a lane store is a read-modify-write of the vector): an Apple M6 in
  Chrome 159 on BrowserStack lost 64-191 of 256 values in a raw-WGSL probe, the VecShared_* tests read zeros, and
  SpawnDev.ILGPU.ML's 128x128 linear and flash attention were wrong, so Depth Anything 3's depth was uncorrelated with the
  reference. Such arrays are now declared as scalar arrays and their 16-byte elements are read and written lane by lane, on
  every device (`WebGPUBackend.ScalarBackedVec4Shared`, true by default). Test `VecShared_Wgsl_NoVec4WorkgroupArrays`
  (red-checked); the VecShared tests pass on the BrowserStack Mac. An array written only as whole 16-byte elements keeps
  `array<vec4>` and its single 16-byte accesses (`VecShared_WholeElementWrites_KeepVec4AndMatchHost`). Cost where a kernel
  writes single lanes: SpawnDev.ILGPU.ML on an RTX 4070 (WebGPU) D40 attention +19 %, a 4096x2048->8192 linear +15 %
  (ML restages those tiles to whole-float4 writes, which keep vec4).
- **Codegen schema version 2** (`CapabilityProfile.CurrentSchemaVersion`): embedded shader bundles are matched on it alone,
  so a library built with an older SpawnDev.ILGPU would have served its old vec4 shaders (the race above) under 5.4.76.
  Bundles built before 5.4.76 are now stale: those kernels compile at run time until the library is rebuilt.
- Tests / tooling: PlaywrightMultiTest runs the browser lanes on BrowserStack Automate (`PMT_REMOTE=browserstack`,
  `PMT_BS_SESSIONS`, `PMT_BS_CAPS`; one page evaluation per test with a keepalive), which found the bug above.

## 5.4.75 (forks 2.4.49) - 2026-12-14

The first gate on a machine with the NVIDIA driver but not the CUDA toolkit (NV1080: i7-4770 4C/8T, RTX 2060) failed 26
tests that every gate on the development machine (toolkit installed, 12 threads) passed. All four causes are fixed here.

Gates: development machine (RTX 4070, CUDA toolkit) 10809 / 0 / 1057; NV1080 (driver only) 10799 / 11 / 1078, the 11 all
time limits under the gate's full CPU load (10 VelocityScalar2 radix sorts, one WebGL test; each passes alone: 84 s, 3 s);
SpawnDev.ILGPU.ML full gate on the release candidate 8440 / 1 / 825 (the 1 a new test's own limit).

- **FIX (correctness): accurate math on CUDA without the toolkit's LibDevice** (most CUDA machines). The PTX backend emitted
  `lg2.approx` / `sin.approx` / `cos.approx` with no range reduction (`Log2(0.99999994f)` 23,947,836 ulp off, `sin(-1994.874f)`
  2.7e-4 off), and with ILGPU.Algorithms most functions went to CORDIC loops (`Math.Log2(1.0)` = -5.4e-16; a kernel calling
  15 math functions did not finish compiling in 20 minutes). New `IntrinsicMath.Accurate`: float and double sin / cos / tan
  (Cody-Waite plus Payne-Hanek over a 2/pi table computed with exact integers), log / log2 / log10, exp / expm1 / exp2,
  sinh / cosh / tanh, asin / acos / atan / atan2, pow; plain arithmetic, no arrays, no loops. Every float input and 16M
  double samples checked on the host: 1-4 ulp. Registered for PTX when LibDevice is not loaded; Algorithms' `PTXMath`
  delegates to it. New test lane `CudaNoLibDeviceTests`: the whole shared suite with LibDevice off (1066 pass).
- **FIX (correctness, all backends): the IR builder regrouped float constant chains.** `(x op c1) op c2` became
  `x op (c1 op c2)` for floats too: `y * 2f * 2^127` compiled to `y * inf`, `v + 2^24 + 1` to `v + 16777217`; float
  `x + 0` became `x` (wrong for -0) and `0 - x` became `-x` (wrong for +0). Now only integers, pointers and float min / max
  regroup. Test `FloatConstantChains_AreNotRegrouped` (float and double; red-checked).
- **FIX (correctness): WebGPU / WebGL math.** New test `MathFunctions_All_*_MatchHost` (15 functions, float and double,
  every lane) found: sin / cos / tan of large arguments 0 / 1 (`sin(1e30)`), 65 ulp at 12998 (the Cody-Waite pieces' products
  were inexact), tanh 114 ulp, exp 53 ulp near overflow, pow up to 13 ulp; WebGL asin / acos / atan hundreds of ulp, sinh / tanh
  near 0. Now: five exact pieces of pi/2 and a u32-only Payne-Hanek past 102943 in the WGSL / GLSL sincos; exp / tanh / pow /
  atan2 redirected to `BrowserAccurateMath` on WebGPU (not inlined: one copy per shader; WebGL: see the workaround below).
  WebGPU's pow is `IntrinsicMath.Accurate.PowWithoutFma` (exact products by Dekker splitting; WGSL's fma is emulated on
  64-bit integers): 0.30 -> 0.06 ns per call on an RTX 4070, still 1 ulp on the host and at most 5 on WebGPU.
  `SoftFma` is no longer inlined (WGSL of a pow kernel 573K -> 93K chars). GLSL `IsNaN` / `IsInf` are bit tests and assign
  a bool target directly (an int-to-bool assignment did not compile).
- **WORKAROUND (WebGL math).** NVIDIA's Direct3D 11 driver (Chrome's and Firefox's WebGL path on Windows)
  miscompiles shaders that hold the C# accurate functions next to the log helpers, with interleaved transform feedback:
  the accurate atan2 returned 0 / NaN / Infinity (ANGLE's HLSL is the same as a shader that is right; AMD, Intel and WARP
  are right; https://github.com/LostBeard/webgl-d3d11-tf-miscompile, NVIDIA bug 7244104,
  https://issues.chromium.org/issues/596544067), and with the accurate exp a softmax cross-entropy's log returned NaN
  (SpawnDev.ILGPU.ML training on 5.4.75-local.2, Tuvok; test `SoftmaxCrossEntropy_LoopExpThenLog_MatchesHost`). So on
  WebGL exp / tanh / sinh / cosh / asin / acos / atan stay GLSL's own, as in 5.4.74 (poor on D3D: asin(0) = 6.8e-5,
  sinh(1e-7) = 1.19e-7; the accuracy test reports them there; accurate GLSL versions are next), and pow / atan2 are GLSL
  helpers `_f32_pow` /
  `_f32_atan2`: .NET's special cases (GLSL's own gave pi/4 for atan2 of a NaN, and on 5.4.74 WebGPU and WebGL gave
  `pow(-1, 2.5)` = 1, not NaN: about half of ML's PowScalar inputs were off, Tuvok), atan2 musl's on a correctly rounded quotient (1 ulp; GLSL's atan was ~3e-5 off on D3D),
  pow `exp2(y * log2|x|)` with the accurate log2 (within about |y log2 x| ulp, 108 measured; GLSL's pow lost every digit for
  a base near 1 and a huge exponent). Emulated doubles use them too; `MathMode.Fast` keeps the bare GLSL functions.
- **FIX: WebGPU kernels with Half arithmetic on the emulated path did not compile** ("cannot assign to 'let v_50'"): each
  emulated Half result is rounded in place, which a WGSL `let` cannot take; it is now rounded inside the declaration. The
  emulated path is the one a device whose native f16 does not round takes, Apple Metal among them (BrowserStack Mac, TJ:
  the Half group scan / reduce kernels failed there); a machine with native f16 never compiled it. Test
  `AlgorithmHalfScanAndReduce_WebGPUEmulatedF16`. `AcceleratorRequirements_Browser_*` compares "native f16" with what the
  kernels use (shader-f16 enabled and rounded), not with the enabled feature.
- **NEW: `IntrinsicMath.Fast.Exp(float)`**, the hardware exp chosen per call (exp2 of x log2 e) for kernels that
  normalize it away (softmax, attention): within 4 + 1.25 |x| ulp on every backend (test `FastExp_WithinBound`), while
  `MathF.Exp` stays accurate. Accurate-default cost on an RTX 4070 per call: exp 0.015 ns (WebGPU), 0.001 (CUDA).
- **Velocity group barrier under CPU contention (improved, not solved).** A waiting warp spun, then yielded forever; it now
  blocks after a bounded spin and is woken by the releasing warp. RadixSortAscending1_4M on 12 threads: 32.2 -> 21 s alone,
  171.6 -> 141.9 s with four concurrent. On a 4-core / 8-thread machine running four CPU-lane test processes at once
  (NV1080, the gate) the VelocityScalar2 radix sorts still pass the 1200 s test limit, as in 5.4.74: open.
- Tests: `MathCost_Report` (ns per call of 13 functions per lane; browser lanes also with `MathMode.Fast`); the accuracy
  report names the worst input of pow / atan2 and measures a flushed subnormal against the flushed reference.
- Tests / harness: CuRand tests skip without the toolkit's `curand64_*.dll` (as nvJPEG); PMT runs desktop test processes at
  BelowNormal and no longer loses a result line printed late under load (SpawnDev.UnitTesting 2.5.9).

- **The store records the group sizes a shader was dispatched at, and the warm-up prebuilds those pipelines.** An explicitly
  grouped kernel loaded without a `KernelSpecialization` compiles at the default group size; a dispatch at another size
  rewrites its WGSL and builds that pipeline at first use (most of ML's ~230 explicitly grouped loads, Tuvok). The persistent
  store (and the record of used embedded shaders) now keeps those sizes per shader (`GroupSizes`), and
  `PrecompileStoredShadersAsync()` replays the same rewrite and builds them, so such a kernel pays only its first-ever visit,
  for every consumer, with no call-site change. Test `PersistentStore_RecordsDispatchedGroupSizes_NextVisitPrebuildsThem`
  (red-checked: without it the warm-up builds 1 pipeline of 3).
- Diagnostics: `ilgpuWebGPUPlan.deferredLabels` names the kernels built deferred (on a warm visit, the ones nothing prebuilt).

## 5.4.74 (forks 2.4.48) - 2026-12-12 - deferred pipeline builds on by default; precompiler Ieee + dedup

Gate (full default, deferral ON, 651d305d, RTX 4070, Chrome, 74 min): 10,733 cases, 9,782 passed, 0 failed, 951 skipped. Forks
2.4.48 unchanged. MEASURED with the precompiler changes (Geordi / Lore, Codecs on the 2060): all 21 WebP kernels match, including
the Ieee-scope VP8L ones; SpawnGen's cold LTX WebP warm-up 43.7 -> 27.1 s.

- **NEW: `WebGPUBackend.DeferPipelineBuilds`** (ON by default): a kernel pipeline that is not built yet is built in the
  background (`createComputePipelineAsync`) and the dispatch batches that use it are queued until it is ready, while the host
  keeps recording; every new pipeline of a run builds in parallel instead of one at a time inside the GPU queue at its first
  use. Ordering is kept: while work is queued, every queue operation on the device (submit, writeBuffer, writeTexture,
  copyExternalImageToTexture, onSubmittedWorkDone) and every buffer mapAsync / destroy waits behind it, including those of
  other code on the same device; a queued batch keeps its own references to the objects it names; an error in a queued
  batch is thrown at the next `SynchronizeAsync`. Not while capturing a dispatch plan, not for kernels with dynamic shared
  memory. Tests `DeferredPipelines_IssueOrderIsKept` (red-checked: with the queue hook off an upload lands before the queued
  kernel), `DeferredPipelines_TimestampsStillReportEveryDispatch`. MEASURED (Lore, SD 1.5, Chrome, RTX 2060, true first visit):
  first UNet call 7,554 -> 3,621 ms, KSampler 34.5 -> 30.6 s; warm return visit unchanged. Diagnostics: `ilgpuWebGPUPlan`
  `deferredPipelines`, `deferredBatches`, `destroysDeferred` / `destroysDeferredDone`.
- **Precompiler: Ieee f64 mode and dedup.** The f64-mode dimension now includes `Ieee` (Codecs compiles its VP8L encoder inside
  `F64EmulationScope.Use(Ieee)`), so f64-free kernels match Ieee-scope devices and f64 kernels ship an Ieee variant. A shader
  identical to one already shipped that serves the same devices is no longer embedded twice (the test library: 6 -> 4).

## 5.4.73 (forks 2.4.48) - 2026-12-12 - fix: embedded shaders the last visit used are prebuilt again; bind-group cache by identity

Gate (full default, 0fd309cf, RTX 4070, Chrome, 74 min): 10,713 cases, 9,778 passed, 0 failed, 935 skipped. Forks 2.4.48 unchanged.

- **FIX (5.4.72 regression): pipelines of embedded precompiled shaders were no longer built ahead.** A kernel served from a
  library's embedded bundle is never generated, so the persistent store never recorded it, and `PrecompileStoredShadersAsync()`
  skips embedded shaders unless asked: SD 1.5's heavy kernels (embedded since ML loads them with `GroupSize`) built their
  pipelines at first dispatch again (RTX 2060, Chrome: first UNet call 0.7 -> 5.7 s, Lore / Tuvok). The store now records the
  embedded shaders a visit USED (`ShaderCacheExport.EmbeddedUsed`: assembly, kernel id, profile and spec key, aged like stored
  shaders; not their code), a first use of one triggers the store's rewrite, and the next visit's
  `PrecompileStoredShadersAsync()` registers those bundles and builds exactly those pipelines. Test
  `PersistentStore_RecordsUsedEmbeddedShaders_NextVisitPrebuildsThem`.
- **Bind-group cache keyed by object identity.** The batch's bind-group cache keyed bindings by SpawnJS hold id; the same GPU
  buffer reaching a batch under a new hold id (a new .NET wrapper of it) missed. It keys on the objects now. Test
  `BindGroupCache_SameBufferUnderANewHoldId_Hits`. Diagnostics for steady-state misses: `ilgpuWebGPUPlan.bgTrace = true`
  records every miss's key and raw ids in `ilgpuWebGPUPlan.bgMissKeys` (Plans/webgpu-bindgroup-cache-misses-2026-12-11.md).

## 5.4.72 (forks 2.4.48) - 2026-12-11 - libraries ship precompiled shaders; precompiled shaders match real devices; pipelines built ahead

Gate (full default, 453fa76e, RTX 4070, Chrome, 84 min): 10,693 cases, 9,774 passed, 0 failed, 919 skipped. Forks 2.4.48 unchanged.

- **FIX: build-time precompiled shaders never matched a real device.** A device's profile key carries values no build can
  know (warp width, max threads per group, binding limit, f64 mode, optional WGSL features; measured on an RTX 4070 in Chrome:
  `f64m=Ozaki|warp=32|maxtg=1024|maxsb=0` plus `wgsl:packed_4x8_integer_dot_product`), and exact matching meant no preset
  shader, Content or Embedded, was ever used. The precompiler now regenerates each kernel with each such value changed; a
  value that leaves the shader and its metadata byte-identical is a wildcard for that kernel, the others ship one shader per
  value. Runtime matching (`ProfileKeyMatch`) ignores a shader's wildcards and registers it under the device's key. Red-checked:
  exact matching fails the new test (0 hits, 1 miss).
- **NEW: `[PrecompiledKernel(..., GroupSize = N)]`** for explicitly grouped kernels loaded with
  `LoadStreamKernel(kernel, new KernelSpecialization(N))`: precompiled explicitly grouped at that size and keyed as that load,
  so it hits and its dispatches use the shipped shader as is. Without a specialization an explicitly grouped kernel compiles at
  the default group size (64) and a dispatch with another size rewrites its WGSL and builds a pipeline nobody prebuilt: SD 1.5's
  first UNet call spent ~5.5 s in nine such builds inside the GPU process (Lore's Chrome trace, RTX 2060). Also:
  `PrecompileStoredShadersAsync(includeEmbedded: true)` registers the loaded libraries' embedded shaders first and builds
  their pipelines too; OPT-IN, because a library ships kernels an app may not run (Tuvok, MobileNetV2: first visit 1.7 -> 2.8 s,
  return 170 -> 500 ms when on by default). For a first visit, `PrecompileAsync(kernel, KernelSpecialization)` (NEW) builds the
  pipeline of exactly the kernels the app is about to run, under the specialized load's key (an embedded hit, nothing
  generated). MEASURED (Lore, RTX 2060, SD 1.5, ML specialized loads): first UNet call 7.2-7.5 -> 2.2 s, CLIP first run
  ~4.5 -> 0.9 s, the nine GPU-process stalls gone. Tests `PrecompiledShaders_EmbeddedGroupSize_HitsAndFirstDispatchBuildsNothing`,
  `PrecompileAsync_Specialization_FirstDispatchUsesThePipeline` (red-checked).
- **FIX: the app's ILGPU context cost precompiled shaders their match.** A context with floating-point contraction (ML's)
  adds `ctx:fpcontract` to the device key; a library's shaders, built with a default context, missed every kernel (ML 0 of 12;
  Codecs under SpawnGen on an RTX 2060, Lore). WGSL generation never reads contraction (only PTX/OpenCL/GLSL do), so it is
  now one more value the precompiler varies, and a wildcard for every WebGPU kernel. The build-time generator also applies a
  profile's `ctx:` settings to its context now (it ignored them), and `<SpawnDevPrecompileContext>` (e.g. `math=Fast`) builds
  with settings that do change the code. Diagnostics: `EmbeddedShaderBundles.LogMatching = true` logs per library how many
  embedded shaders match the device and, on none, each shader's key and wildcards; `EmbeddedShaderBundles.Explain(...)`.
  Test `PrecompiledShaders_ContextSettings_AppliedAndMatched` (red-checked both halves).
- **NEW: `Embedded` precompile packaging for libraries**: `<SpawnDevPrecompilePackaging>Embedded</SpawnDevPrecompilePackaging>`
  adds the precompiled shaders to the library's own DLL as one resource (`SpawnDev.ILGPU.PrecompiledShaders.json`; Mono.Cecil
  in the precompiler tool, output and obj assembly, idempotent; strong-name-signed assemblies refused). ILGPU registers them by
  itself the first time one of the DLL's kernels is looked up (`EmbeddedShaderBundles`): no Configure, no fetch, per assembly,
  works in workers. Asked for by Tuvok (ML) and Geordi (Codecs). Test `PrecompiledShaders_EmbeddedLibrary_HitsWithNoSetup`
  (red-checked: without the resource it fails).

- **NEW: `WebGPUAccelerator.PrecompileStoredShadersAsync(includeShadersUnusedLastVisit = false)`**: builds the pipelines of the
  shaders imported from a previous visit, in the background and in parallel (`createComputePipelineAsync`), so their first
  dispatches find a ready pipeline. A warm shader store saved the WGSL translation but not the pipeline build, which a first
  dispatch does inside the GPU queue one at a time (Tuvok / Lore: SD 1.5's first UNet call in Chrome on an RTX 2060 waited
  ~5.8 s on the GPU with every shader warm, growing with each new kernel). No kernel delegates needed: a stored shader is the WGSL
  its dispatch compiles. By default only shaders the previous visit used; skips other device profiles, this session's own
  shaders and kernels with dynamic shared memory. Stored entries now carry the entry point name (`EntryPointName`) so a
  precompiled pipeline has the dispatch's label. Test `PrecompileStoredShaders_FirstDispatchFindsTheBuiltPipeline`.

## 5.4.71 (forks 2.4.48) - 2026-12-11 - PersistentShaderCache keeps its store across deploys

Gate (full default, a826289, RTX 4070, Chrome, 77 min): 10,643 cases, 9,764 passed, 0 failed, 879 skipped. Forks 2.4.48 unchanged.

- **`PersistentShaderCache`: a new deploy keeps the store.** The store's file name included the app's build id (entry assembly
  MVID), so every SpawnGen deploy started every visitor cold (Lore, RTX 2060: 4.8 s and 8.2 s page blocks on SD 1.5's first run
  with no store). The name is now the ILGPU build + the app's assembly NAME: stale shaders are still rejected one by one by their
  recorded build ids, and apps sharing an origin keep separate stores.
- **Aging:** an exported shader carries `UnusedVisits` (0 when the exporting visit used it, the imported count + 1 otherwise, the
  same however often a visit exports); `PersistentShaderCache.MaxUnusedVisits` (10) leaves out shaders past it, so kernels an
  app no longer has do not stay in its store for good. New `ShaderArtifactSerializer.ExportCacheTo(stream, maxUnusedVisits)` /
  `ExportCacheToAsync(stream, maxUnusedVisits)`; the existing overloads export everything as before. Test
  `ShaderExport_UnusedShadersAgeOut_UsedOnesStartOver`.

## 5.4.70 (forks 2.4.48) - 2026-12-11 - GPU timestamps for eager WebGPU dispatches

Gate (full default, f87ff8c, RTX 4070, Chrome, 82 min): 10,633 cases, 9,762 passed, 0 failed, 871 skipped. Forks 2.4.48 unchanged.

- Depends on SpawnDev.SpawnJS 3.0.14 (was 3.0.13).
- **NEW: GPU timestamps for eager WebGPU dispatches** (`WebGPUBackend.EnableDispatchTimestamps`,
  `WebGPUAccelerator.DrainDispatchTimestampsAsync()` -> `DispatchTimestampReport`: per dispatch kernel, group size, workgroups
  and GPU ns, plus per-kernel count / total / mean / max). Asked by Tuvok: LTX-Video's eager VAE decode took 60+ minutes
  GPU-bound in Chrome on an RTX 2060 and nothing could name the slow kernel (`EnableDispatchProfiling` is CPU-side;
  `ReplayTimedAsync` needs a captured plan). Each timed dispatch gets its own compute pass with begin / end `timestampWrites`
  in query sets of 4096, resolved at the end of its batch and mapped in the background; the batch is split when the switch
  changes, so every batch is timed entirely or not at all. Batched path only, devices with `timestamp-query`.
  Docs/dispatch-plan-capture-replay.md. Test `DispatchTimestamps_EagerDispatches_TimedPerKernel` (WebGPU lanes; red-checked
  with the JS timing off: "0 timed passes but 9 timed dispatches were recorded").
  **Drains return what is read and keep the rest** (Tuvok: a periodic drain during a 257-frame LTX decode never returned,
  because it waited for every readback, including those of batches submitted while it waited). `DrainDispatchTimestampsAsync(
  waitForPending)`: true (default) waits only for work submitted before the call, false returns at once; each dispatch is
  returned once, in order. Tests `DispatchTimestamps_PartialDrains_ReturnEachDispatchOnceInOrder` and
  `..._DrainReturnsWhileTheProducerKeepsDispatching` (red-checked with the old drain under a GPU backlog: it returned only when
  the producer stopped). WebGPU lanes 2069/0/32.

## 5.4.69 (forks 2.4.48) - 2026-12-09 - PersistentShaderCache.ResetForTest public

Gate (full default, b19caaa, RTX 4070, Chrome, 79 min): 10,603 cases, 9,756 passed, 0 failed, 847 skipped. Forks 2.4.48 unchanged.

- `PersistentShaderCache.ResetForTest()` is public (was internal): a consumer's test simulates a return visit with it plus
  `ShaderArtifactCache.Clear()` (Tuvok, ML's store forwards to this one).

## 5.4.68 (forks 2.4.48) - 2026-12-09 - PersistentShaderCache

Gate (full default, f744672, RTX 4070, Chrome, 77 min): 10,603 cases, 9,756 passed, 0 failed, 847 skipped. Forks 2.4.48 unchanged.

- **NEW: `PersistentShaderCache` (browser WebGPU, opt-in).** Every page load translated each kernel from IL to WGSL again in the page's
  .NET: Codecs' WebP warm-up (~229 kernels) took ~26 s on an RTX 4070 and ~66 s on an RTX 2060, nearly all of it that translation
  (Geordi). The session export / import already existed (`ShaderArtifactSerializer`, 5.3.2+) and SpawnDev.ILGPU.ML had its own OPFS store;
  this is that store for every library on a page. `PersistentShaderCache.Enabled = true` before creating the WebGPU accelerator: the
  stored shaders are imported during `WebGPUAccelerator.CreateAsync` (awaited before it returns), and the store is rewritten in the
  background once the page stops generating new ones. The file is streamed both ways in 1 MB pieces, never whole in the .NET heap.
  Docs/precompiled-shaders.md, "Automatic: PersistentShaderCache". Test
  `PersistentShaderCache_StoresThenReimports_TheKernelThisPageGenerated` (WebGPU lanes; red-checked: with the export hook off it fails
  "nothing was stored"). MEASURED (Codecs, Geordi, RTX 4070, Chrome WebGPU, Dawn's disk cache cleared): the WebP encoder warm-up
  (231 kernels) 32.6 s cold -> 15.0 s with the store (9.9 MB, imported in 183 ms), encode byte-identical.
- **NEW: `ShaderArtifactSerializer.ExportCacheToAsync(stream)`**: the export for a stream that is only written asynchronously (an OPFS
  file), in chunks as the JSON is produced.

## 5.4.67 (forks 2.4.48) - 2026-12-08 - Wasm barrier kernels: one locals save per function; WebGPU mid-body loop exits

Gate (full default, 9bc2476, RTX 4070, Chrome, 73 min): 10,593 cases, 9,754 passed, 0 failed, 839 skipped. Forks 2.4.48 unchanged
(already on nuget.org). ML end to end (Tuvok, run 43): `AttnOp_FusedAttention_TiledFlashRoute_MatchesCPU` on the Wasm lane with ML's
Wasm route-around removed, 3/0 (it failed at the 18 MB CrossD80 function in the ML 5.8.59 gate). Codecs (Geordi): the four VP8L
group kernels pass Dawn/Tint (they failed on 5.4.66).

- **FIX (Wasm): a kernel with many barriers compiled to a Wasm function past V8's 7,654,321-byte limit** ("Compiling function #0
  failed: size > maximum function size"). A Wasm kernel with barriers runs in phases and saves its locals at each yield; the save
  block was spliced in at EVERY barrier site. ML's Trellis2 tiled attention `CrossD80` had a 42,676-byte save at 386 sites: 16.5 MB
  of an 18,130,194-byte function, so ML routed Wasm around the tiled attention kernel (Tuvok). Every yield site already sets the
  state and `yielded = 1` and branches to the function's exit, and nothing in between writes a saved local, so the save now runs
  ONCE there (the else arm of the completion check) with exactly the same values. `CrossD80`: 186,113 bytes (97x smaller); it
  validates and compiles in V8. Less code per phase for every barrier kernel on Wasm. Test
  `ManyBarrierSites_LocalsLiveAcrossAll_MatchHost_WasmSaveOncePerFunction` (64 barrier sites, 16 values live across all of them:
  13,503 bytes, was 188,770). DemoConsole `wasm-size-ext <assembly> <type> <method> [groupSize]` measures any kernel's Wasm module.

- **FIX (WebGPU): a break / return / continue in the MIDDLE of a loop body whose condition reads storage, in a loop with a barrier,
  made Tint reject the module** ("'workgroupBarrier' must only be called from uniform control flow ... reading from read_write
  storage buffer may result in a non-uniform value"). Only the loop HEADER's exit took the uniform path; a mid-body one was emitted
  plain, and so was an `if` whose arm leaves the loop (`if (p[k] == stop && i >= 3) break;` lowers to nested `if`s). Now every exit
  whose arm can leave the loop (break / return / continue, found on the IR: ArmLeavesLoop) is resolved when the loop body is complete: taken from invocation 0 through `workgroupUniformLoad` when the loop has
  a barrier anywhere (a barrier in the loop already requires every thread to leave it together), the plain condition otherwise.
  Codecs' four VP8L group kernels (`if (s == maxS) break;`, `if (cand[1] == 0) break;`) never ran on browser WebGPU (Geordi, Dawn/Tint
  offline). Test `MidBodyLoopExit_OnMemoryValue_WithBarriers_CompilesAndMatchesHost`.

## 5.4.66 (forks 2.4.48) - 2026-12-08 - MaxBufferLengthInBytes; WebGPU [ExclusiveWordWrites] + plain read-only sub-word views; smaller WGSL

Gate (full default, e65a85a, RTX 4070, Chrome, 85 min): 10,573 cases, 9,736 passed, 2 failed, 835 skipped. The 2 failures were the new
WebGL runs of the `SubWordScratchCost` timing reports, whose scratch loop is the one store shape WebGL rejects by design
(`RequiresScatterStores`); they now skip on WebGL (rerun: 2 pass, 2 skip). No failure in library code.

Reported by Lore (SpawnGen): LTX-Video at 1024x768x185 frames asked WebGPU for a 7,679,508,480-byte buffer. `Allocate1D` returned, and the
run failed later with 55 validation errors ("Buffer size ... exceeds the max buffer size limit (2147483648)", then every bind group and
submit). Callers had no backend-neutral number to tile by.

- **NEW: `Accelerator.MaxBufferLengthInBytes`** (also `Device.MaxBufferLengthInBytes`, `IDevice`): the largest single buffer the
  accelerator can allocate AND bind. WebGPU: min(granted `maxBufferSize`, granted `maxStorageBufferBindingSize`) rounded down to 4, read
  from the GPUDevice after `requestDevice` (its fallbacks can end on a default device); WebGL: min(16384, `MAX_TEXTURE_SIZE`)^2 * 4;
  Wasm: (`MaxLinearMemoryPages` - 2) * 64 KiB (a dispatch copies each bound buffer whole into the linear memory); CUDA: device memory;
  OpenCL: `CL_DEVICE_MAX_MEM_ALLOC_SIZE`; CPU / Velocity: `long.MaxValue` (`int.MaxValue` in a 32-bit process). `WebGPUDevice` gains
  `MaxStorageBufferBindingSize`; `Device.PrintInformation` prints the limit.
- **NEW: `BufferTooLargeException`** (an `ArgumentOutOfRangeException`, with `RequestedBytes`, `MaxBytes`, `AcceleratorType`): `AllocateRaw`
  and every Allocate1D/2D/3D throw it for a buffer over the limit before allocating anything and before the memory-pressure reclaim
  (freeing memory cannot make it fit). A byte count that overflows a long throws it too (it used to wrap).
- **Measured (RTX 4070, Chrome):** WebGPU 2,147,483,644 (granted maxBufferSize 2,147,483,648 but maxStorageBufferBindingSize
  2,147,483,644: an exactly-2 GiB buffer was creatable and not bindable), WebGL 1,073,741,824, Wasm 1,073,610,752, OpenCL 3,219,521,536
  (NVIDIA enforces CL_DEVICE_MAX_MEM_ALLOC_SIZE: +64 MiB fails CL_INVALID_BUFFER_SIZE, `DemoConsole -- cl-max-alloc-probe`), CUDA 12,878,086,144.
- **Note:** a view with more than int.MaxValue elements (an OpenCL or CUDA buffer near its limit) needs the 64-bit `SubView(long, long)` /
  `LongIndex1D` overloads; ILGPU's 32-bit `SubView` / indexer / `IntExtent` `Trace.Assert` (FailFast) on such a view.
- **PlaywrightMultiTest:** tests named `*_DeviceExclusive` run in Phase C with `Tests_MemoryPressure_*`; device-exclusive Wasm tests no
  longer ALSO run in Phase B (the second Run of an already-passed row read as "never ran"); a renderer crash is logged (`page.Crash`);
  `PMT_CONSOLE_ALL=1` writes every browser console line to `WGSLDumps/browser_console.log`.
- Tests (`BackendTestBase.MaxBufferLength.cs`, every backend): the limit equals the backend's own source read independently; limit + 256
  bytes throws with both numbers and allocates nothing; a buffer of exactly the limit is allocated, bound to a kernel that writes its first
  and last bytes, and read back (Phase C). Scoped run 27/0/5 (CPU/Velocity: no cap; CUDA at-limit: the limit is all of the memory);
  red-checked (check removed, WebGPU binding cap removed: 10 fail).
- Docs: `Docs/memory-and-buffers.md` "The Largest Single Buffer".
- **WebGPU: a helper taking a 64-bit view (`ArrayView<long>` / `<ulong>` / `<double>`) is emitted ONCE as a WGSL function** (per
  binding tuple) instead of being copied into every call site. The helper-function view ABI took 8/16/32-bit elements only, so
  `[MethodImpl(NoInlining)]` on such a helper had no effect: Codecs' VP8L `FastSLog2(ArrayView<long> tables, uint v)` was ~100k
  characters of WGSL per call site (one kernel 1.02M; Geordi). Test `WideViewHelper_LongAndDoubleViews_EmittedOnceAndMatchHost`
  (offsets at both levels: the kernel's view a sub-view of a larger buffer, the helper called with a sub-view of it).
- **NEW (WebGPU, sub-word views): `[ExclusiveWordWrites]` + plain words for never-written views.** Every written byte / short /
  bf16 / FP8 / FP4 view was `array<atomic<u32>>` (stores atomicOr + atomicAnd, every load an atomicLoad). Geordi measured Codecs'
  WebP stages 3-6x slower than PTX; a latency-bound per-thread byte scratch is 1.7-1.9x slower than int scratch on WebGPU (CUDA 1.3x)
  (`SubWordScratchCost_LatencyBoundChase_Report`). Now (a) a never-written view of ANY sub-word type is a plain `array<u32>` read
  with plain loads (was Float16 only); (b) a written view whose parameter carries `[ExclusiveWordWrites]` (a promise: no two
  invocations write elements of one 4-byte word concurrently) is a plain `array<u32>` with load/mask/store stores and plain loads.
  Not applied (stays atomic) to a view coalesced, a struct field, an `Atomic.*` target, or handed to a separately generated helper
  function; a view passed to a view helper this generator emits as a function (once per binding tuple, addressing the kernel's
  binding directly) IS covered (Geordi: Codecs' Intra4Preds kept 3 of 7 WebP stages atomic in -local.5; test
  `PlainSubWord_ThroughViewHelperFunctions_PlainAndMatchHost`).
  Tests `PlainSubWord_ReadOnlyViews_PlainLoadsAndMatchHost`, `PlainSubWord_ExclusiveWordWrites_PlainStoresAndMatchAtomicTwin`.
  Docs: data-type-support.md "WebGPU: plain words where they are safe".
- **FIX (WebGPU): `Group.BarrierOr` / `BarrierAnd` / `BarrierPopCount` now also order STORAGE writes** (`storageBarrier()` with
  their first `workgroupBarrier()`, as `Group.Barrier()` already did): plain storage stores made before one (int views, and now
  `[ExclusiveWordWrites]` byte views) were not guaranteed visible to the group's other lanes after it. Test
  `PlainSubWord_ExclusiveWritesVisibleAfterGroupBarriers` (per-lane writes, barrier, lane 0 reads all; both barrier kinds).
  Measured with the opt-in: latency-bound byte scratch 13 ms vs 26-29 ms atomic (int scratch 15.5 ms).
- **FIX (WebGPU / WebGL, shader size): a `return` inside a loop plus later early returns repeated the rest of the function in every arm.**
  After such a loop its exits are dispatched as `if (flag == 0) { rest } else { return path }`, a region ending at the function's bare exit;
  `StructuredReturnMerge.FindMerge` counted every early return in it as skipping the merge, found none, and merged at the exit. A region end
  that is a code-free return path now counts as returning. Geordi's repro: 48,059 -> 10,777 characters of WGSL (Codecs' Opus AssembleKernel
  437k vs 24k with one exit; CELT 0.5-0.9M; first use in Chrome tens of seconds on an RTX 2060). Test `EarlyReturnDuplication_AllExits_MatchHost`.
- **NEW (Tuvok, SpawnDev.ILGPU.ML LtxVae): `ArrayView<T>.CopyToHostAsync(T[] destination, long destinationOffset)`** (and the
  `ArrayView1D<T, TStride>` form) on every backend: reads the view's bytes straight into the caller's array at an offset, for assembling one
  host array from several device views (tiles, channel planes) without a copy per piece. The `T[]`-returning `ArrayView` overload now goes
  through it, so on WebGPU / WebGL / Wasm it copies the JS window into the result directly (`TypedArray.Read<T>`) instead of `ReadBytes()`
  plus a cast copy. Test `ArrayViewCopyToHost_IntoDestinationAtOffset_ChannelPlanes` (3 x 262,144 floats, sentinels around each plane).

## 5.4.65 (forks 2.4.47, unchanged) - 2026-12-02 - SpawnDev.SpawnJS 3.0.13; WebGL BufferRetypeCount

Gate: 9632/0/831 (the first full gate with PMT Phase C; both device-exclusive MemoryPressure tests pass), ML downstream (5.8.58 on
5.4.65-local.1) 8244/0/714.

- **Depends on SpawnDev.SpawnJS 3.0.13** (was 3.0.12): `Array<T>` foreach / LINQ and ranged `ToArray` / `ToList` in one interop call.

- **WebGL: `WebGLAccelerator.BufferRetypeCount`** counts texture-format changes (a whole-texture re-upload each). New test
  `WebGLTextureRetypes_KvCacheLoop_NoneAfterWarmUp_TypePunCounted`: a Half KV-cache decoder loop must make 0 format changes after its warm-up
  step; a float/int type pun over one buffer proves the counter counts (b4de583).
- **PlaywrightMultiTest: Phase C.** Tests that fill the GPU's memory on purpose (`Tests_MemoryPressure_*`, `IsDeviceExclusive`) run LAST,
  one at a time, after the browser has closed: they read the whole device's free memory, and the browser's GPU process skewed it (the 5.4.64
  gate's one failure). Through the 5.4.65 gate: 2 tests, both pass (845c9ea).

## 5.4.64 (forks 2.4.47) - 2026-12-02 - WebGL: Half / BFloat16 / FP8 outputs with several store sites store their bits

Release gate (full default, code b737e28, RTX 4070, Chrome, 68 min): 10,453 cases, 9,630 passed, 1 failed, 822 skipped. The failure is
again CudaTests.Tests_MemoryPressure_ReclaimsIdleMemoryBeforeAllocating ("free device memory fell to 148 MiB"), this time in PMT's isolated
Phase A2, so concurrency with the other lanes was not the whole cause (it measures the whole device's free memory; the browser's GPU process
from Phase A still holds memory); it passed 3 of 3 alone, and 5.4.64 changes only WebGL shader generation. Making the test independent of
other processes' memory is a follow-up. Downstream: SpawnDev.ILGPU.ML full sweep (ML aa3cbafe = 5.8.56) on 5.4.64-local.1: 8,958 cases,
8,244 passed, 0 failed, 714 skipped, the same pass count as ML 5.8.56's own gate.

Reported by Tuvok (SpawnDev.ILGPU.ML): on WebGL, GgufBatchDecoder with its default Half KV cache emitted token 0 every step; the same
decoder with an f32 cache produced the reference text.

- **FIX (WebGL, silent wrong results): a Half, BFloat16 or FP8 output written from two or more store sites stored `int(value)` instead of
  the value's bit pattern.** A sub-word float must reach transform feedback as its bits (`int(_f32_to_f16(v))`); only outputs with ONE store
  site did that, so with two sites a Half 41 was stored as the integer 41 and read back as the Half bits 0x0029 (2.4E-06).
  SpawnDev.ILGPU.ML's `QkvPostImpl` writes each K pair from two store sites, so every K of a Half cache was garbage (V, one site, was right).
  One helper now produces the encoded value for every store path. The sub-word store-address readback itself (base + constant in elements,
  the element's own bytes) was checked and is correct.
- **FIX (WebGL): packed FP4 / QInt4 stores are refused on every store path** (the multi-site path skipped the refusal), and a store the
  generator cannot place (a pointer crossing blocks) throws instead of being silently dropped; no suite kernel reaches it.
- Every existing suite shader is byte-identical (3,304): none had a multi-site sub-word float store, which is why no gate caught this.
- New tests (`BackendTestBase.SubWordComputedStores.cs`, all backends; Half, ushort, byte, plus BFloat16 and FP8 for the two-site shape):
  `StoreImpl`'s shape (a 64-bit `row * kvC + c` index into two outputs), `QkvPostImpl`'s (a branch writing a pair to one output or one
  element to the other), a permutation with a conditional store writing odd elements only (the other half of each word must keep its value),
  and a production-size round trip (a 128 x 1024 cache, 8 steps of write a row then read every row). Red-checked: before the fix the two-site
  test failed on WebGL with "Half element 3 = 2.4437904E-06, expected 41", and reverting only the multi-site encoding reproduces it.
  WebGL / WebGPU / NoSubgroups lanes: 2,874 passed, 0 failed, 239 skipped (every 5.4.63 outcome kept, +10 new tests a lane).

## 5.4.63 (forks 2.4.47) - 2026-12-01 - WebGL and WebGPU: unsupported kernel features fail loudly; QR from JS image types

Release gate (full default, code 5b5e5c2, RTX 4070, Chrome, 71 min): 10,413 cases, 9,590 passed, 1 failed, 822 skipped. The
failure, CudaTests.Tests_MemoryPressure_ReclaimsIdleMemoryBeforeAllocating ("free device memory fell to 0 MiB"), passed 3 of 3 alone:
the test fills the GPU's memory on purpose, and in PMT's Phase A the browser WebGPU and OpenCL lanes allocate on the same card in that
window. PMT now runs such tests alone in a Phase A2 (39b7605). Downstream: SpawnDev.ILGPU.ML full sweep (ML d2a25f79 = 5.8.54) on
5.4.63-local.1: 8,951 cases, 8,236 passed, 0 failed, 715 skipped, the same pass count as ML 5.8.54's own gate (the local package
predates the QR change, which ML does not use).

The WebGL backend compiled some kernels into shaders that silently computed something else: an IR value the GLSL generator did not
handle was skipped, and WebGL (one thread per fragment, no shared memory, no barriers) ran group-cooperative kernels as if each thread
were alone. Every such case now throws, or is implemented when it is only index arithmetic.

- **FIX (silent wrong results, WebGL): an unhandled IR value now THROWS** (`NotSupportedException` naming the value) when the kernel
  loads, instead of compiling to a shader without it. `SubViewValue` is an explicit no-op (WebGL views are texture offsets).
- **FIX (silent wrong results, WebGL): `SharedMemory`, `Group.Barrier` and `Group.Broadcast` throw `UnsupportedKernelFeatureException`
  at LAUNCH** when a group has more than one thread. They were per-thread arrays, a no-op and the thread's own value. In a one-thread
  group those are exactly right, so kernels that only LOAD (e.g. tiled MatMul variants loaded on every backend) are unaffected and
  one-thread launches still run. Dynamic shared memory is refused at load (a GLSL array needs a constant length). Warp barrier and
  broadcast need nothing: a WebGL warp is one thread.
- **FIX (silent wrong results, WebGL): 2D / 3D grids and groups.** The shader now decodes Y and Z for grid and group indices; an
  Index1D / 2D / 3D launch is a grid of one-thread groups (before, `Grid.GlobalIndex` was 0 in every thread). The grid / group formulas
  moved to the shared generator and the uniforms to the top of the shader, so non-inlined helpers read the right values.
- **FIX (silent wrong results, WebGL): an explicit kernel whose first parameter is `Index1D`** shifted every other argument one binding
  up, so its stores landed nowhere (all zeros). That argument is now skipped, as WebGPU does.
- **FIX (WebGPU, forks 2.4.47): a `[NoInlining]` helper that reads a grid / group / warp index or dimension** referenced `main`'s
  builtins and the pipeline failed validation. `InlineAddressParameterCalls` now inlines helpers that read device constants.
- WebGPU: the void-value skip before the IR switch is gone; `DebugAssertOperation` and `WriteToOutput` are explicit cases. Every
  existing suite kernel's WGSL is byte-identical.
- 7 WebGL tests that skipped as "no workgroup model" now run and pass. New tests (`BackendTestBase.GroupModel.cs`,
  `BackendTestBase.ViewCast.cs`), passing on CPU, Velocity, CUDA, OpenCL, Wasm, WebGPU and WebGL. Red-checked: with the WebGL changes
  reverted, all 8 group-model WebGL tests fail; the explicit-Index1D test read all zeros; the helper test failed on both WebGPU lanes.
- Offline: of the suite's kernels, WGSL changed only for the new helper test; GLSL changed by the uniform move (741), the grid / group
  index lines (52), and the two dynamic-shared kernels now refused at load.
- KNOWN (consumers): four SpawnDev.ILGPU.ML kernels are cross-thread reductions that were silently wrong on WebGL and now throw at
  launch there (`FusedDequantMatMul.RepackQ8_0GroupedImpl`, `GgufBatchDecoder.HeadNorm` / `HeadNormQk`,
  `LtxKernels.ChannelStatsImpl` + `Gemma3Kernels.StatsImpl`, `SkinTokensKernels.GemvImpl`); ML is giving each a real WebGL path.
- **FIX (silent wrong results, CPU): `Grid.GlobalIndex`, `Grid.Idx` and `Group.Idx` in an implicitly grouped Index2D / 3D launch
  now match the kernel's index.** The runtime grid's X is padded to whole groups while the kernel's index was rebuilt over the user's
  extent, so every row after the first was shifted ((19, 0) at (0, 1) for a 19-wide launch). Every element was still visited once;
  only reads of `Grid.*` / `Group.*` were wrong. 1D and explicit launches are unchanged.
- **FIX (silent wrong results, WebGPU / WebGL / Wasm): an explicitly grouped kernel's `Index1D` / `2D` / `3D` parameter is the value
  passed.** WebGPU read the thread's global index (and an `Index2D` one produced invalid WGSL); WebGL failed to compile; Wasm read the
  thread index, also for a plain `int` first parameter, which shifted every other argument by one.
- **FIX (silent wrong results, browser backends): the shader artifact cache** keyed a method by kernel id, profile and specialization
  only, so the same Index-first method loaded auto-grouped and then explicitly in one session got the first load's shader. The key now
  ends in `/explicit` for that one shape; every other key is unchanged, so build-time manifests stay valid.
- NEW: `kernel-dump --all-browser` also writes `<name>.explicit.wgsl` / `.glsl` for Index-first kernels.
- **NEW (QR, browser): decode straight from JS image types, no frame through .NET.** `QRCode.DecodeAsync` / `DecodeBytesAsync`
  take a browser image source (`<video>` from a camera, `<img>`, canvas, `OffscreenCanvas`, `ImageBitmap`, `VideoFrame`,
  `ImageData`; through `ExternalImageCopier`, so on WebGPU source -> texture -> buffer on the GPU, with an optional copier to reuse
  in a scan loop), an `ImageData`, a JS typed array of RGBA bytes (`IBrowserMemoryBuffer.CopyFromJS`), or packed RGBA already on the
  device. Requested by Lore (SpawnGen invite scanning) and Lenticulous (its `RobotService` copied every frame into .NET).
- **NEW (QR, browser): render to JS types.** `QRCode.GenerateImageDataAsync` / `RenderImageDataAsync` /
  `GenerateImageDataWithLogoAsync` return an `ImageData` (RGBA, read back device -> JS); `QRCode.GenerateToDevice` /
  `QRRenderer.RenderToDevice` return the packed-RGBA device buffer for `ICanvasRenderer.PresentAsync` (no readback). Colors stay
  ARGB everywhere: the two constants are converted on the host (`QRRenderer.ArgbToRgba`), so the kernel does no extra work. A logo
  (`ImageData`) is composited on the GPU (`QRRenderer.ApplyLogoOnDevice`).
- **NEW (QR): raw payload bytes.** `QRCode.EncodeMatrix(byte[])`, `GetModuleCount(byte[])` and `DecodeBytes` / `DecodeBytesAsync`:
  a binary payload round-trips exactly at 8 bits a byte (a 191-byte invite needs a smaller code than its 382-char hex text).
- **NEW (QR): numeric and alphanumeric modes.** Text of digits only, or only of `0-9 A-Z space $ % * + - . / :`, is encoded in
  numeric (3.3 bits a character) or alphanumeric (5.5) mode instead of byte mode (8): smaller codes. Other text is unchanged
  (UTF-8, byte mode). `QREncoder.TextMode` reports the choice.
- **FIX (silent wrong results, QR): non-ASCII text came back garbled.** The encoder writes text as UTF-8 but the decoder turned each
  byte into a char (ISO-8859-1), so "Café" decoded as "CafÃ©". Decoding now yields the payload bytes; the string forms read them as
  UTF-8 (falling back to ISO-8859-1 for bytes that are not UTF-8, so nothing is lost).
- QR tests: `QR_Bytes_RoundTrip_BinaryPayload`, `QR_Utf8Text_RoundTrip`, `QR_AlphanumericAndNumericModes_SmallerAndRoundTrip` (all
  lanes), `QR_JS_GenerateImageData_RgbaOrder_DecodesBack`, `QR_JS_DecodeFromImageSources_BinaryPayload` (OffscreenCanvas and
  VideoFrame), `QR_JS_GenerateImageDataWithLogo_Decodes` (browser lanes). Every QR test on every lane: 284 passed, 0 failed, 18
  skipped (the browser-only tests on desktop lanes). Red-checked: the old ISO-8859-1 decode gives "CafÃ©"; colors not converted give
  B and R swapped (240,232,208 read as 208,232,240); mode detection off puts hex text in byte mode.
- New test `GroupModel_ExplicitLaunch_IndexParameterIsThePassedValue`; the implicit-launch group-model test covers CPU in 2D and
  adds 3D.

## 5.4.62 (forks 2.4.46) - 2026-11-30 - Sub-word loads keep their sign in every view shape

Release gate (full default, code c5a47bb): 10,263 cases, 9,452 passed, 0 failed, 811 skipped (RTX 4070, Chrome); +330 cases vs
5.4.61 = the 33 new tests on each lane. Downstream: SpawnDev.ILGPU.ML full sweep (ML cfb722b2) on 5.4.62-local.1: 8,916 cases, 8,205
passed, 0 failed, 711 skipped.

Reported by Tuvok (SpawnDev.ILGPU.ML): after 5.4.61, UINT8 loaded exactly on CUDA, OpenCL, CPU and WebGL, but on WebGPU a byte 255 came
back as 4294967295.

- **FIX (silent wrong results, WebGPU): a `byte` / `ushort` / `QUInt4` view inside a struct parameter loaded sign-extended.**
  `WGSLKernelFunctionGenerator.PreScanEmulatedParameters` took a sub-word element's sign from the kernel parameter's .NET type, and only
  for a view passed directly as a parameter. An `ArrayView1D<byte, Stride1D.Dense>` is bound as a struct field on WebGPU, so its bytes
  loaded sign-extended (255 became -1, and 4294967295 after 5.4.61's unsigned convert). Each view inside a struct is now matched to its
  .NET field, so byte, ushort and QUInt4 load zero-extended there. The 5.4.61 tests read only `ArrayView<T>` passed directly.
- **FIX (silent wrong results, WebGPU / WebGL): reinterpreting an unsigned sub-word value as signed kept the unsigned value.**
  `PrecisionConvert.ConvertToSingle((sbyte)byteValue)` and `(long)(sbyte)b` gave 255 instead of -1. A byte or short source is now
  re-extended by the convert's own sign before every widening (WGSL and GLSL), as Wasm already did.
- **FIX (WebGL): a QInt4 / QUInt4 view inside a struct read a whole texel per element** instead of one 4-bit value.
- **FIX (silent wrong results, CUDA / OpenCL): a QUInt4 view inside a struct loaded sign-extended** (code 15 came back as -1); the PTX and
  OpenCL converts now re-extend the 4-bit value by its sign.
- KNOWN: Wasm refuses a packed 4-bit view inside a struct with a clear error (unchanged); that one test skips on Wasm.
- New tests (`BackendTestBase.ByteLoadViewShapes.cs`, 33): byte, sbyte, ushort and short through every view shape (`ArrayView<T>`,
  `ArrayView1D<T, Stride1D.Dense>`, a sub-view at an offset, a struct-parameter view, the generic `INumber<T>` path, a plain cast) into
  float (cast and PrecisionConvert / NumericConvert), int, uint, and some to long and double; the four sign reinterprets; QUInt4 in
  `ArrayView1D` and in a struct. Red-checked: with the fix removed, 28 fail (20 WebGPU, including Tuvok's 4.2949673E+09; 8 WebGL), and the
  QUInt4-in-struct test failed on CUDA and OpenCL before the PTX / OpenCL change. Offline: of 899 suite kernels, loads changed only for
  sub-word views inside structs; every other change is a convert re-extension that leaves an already-extended value unchanged; every
  changed WGSL file passes naga validation.

## 5.4.61 (forks 2.4.45) - 2026-11-30 - Unsigned integer conversions keep their sign

Release gate (full default, code dcc6efc): 9,933 cases, 9,122 passed, 1 failed, 810 skipped (RTX 4070, Chrome); +140 cases vs 5.4.60 = the
14 new tests on each lane. The failure, `CudaTests.Tests_MemoryPressure_ReclaimsIdleMemoryBeforeAllocating`, is the known VRAM contention
with the browser lanes (free device memory fell below its headroom); it passes alone (1.73 s, 1.80 s). Downstream: SpawnDev.ILGPU.ML full sweep
(ML 0d9f0ac4) on 5.4.61-local.1: 8,909 cases, 8,197 passed, 1 failed, 711 skipped; the failure,
`OpenCLTests.TensorView_ConstructsFromShape`, was CL_OUT_OF_RESOURCES while creating the OpenCL context (before any kernel) and passes alone
twice.

Reported by Tuvok (SpawnDev.ILGPU.ML) with a standalone repro: ML's streaming loader could not claim ONNX UINT8 weights.

- **FIX (silent wrong results): `PrecisionConvert.ConvertToSingle<T>` / `ConvertFromSingle<T>` and `NumericConvert.ToFloat32` / `ToFloat64`
  converted unsigned integer types as SIGNED on the GPU backends.** Bytes {0, 1, 127, 128, 200, 255} became [0, 1, 127, -128, -56, -1] on
  CUDA, OpenCL and WebGPU (the CPU accelerator was right, and a plain `(float)b` was right only because the load zero-extends). These methods
  are `[ConvertIntrinisc]` with no flags, and the frontend built the convert with the attribute's flags alone. Now, when an intrinsic declares
  no flags, the sign follows the instantiated method: a byte / ushort / uint / ulong parameter adds SourceUnsigned, such a return adds
  TargetUnsigned. Intrinsics with explicit flags, and every flag-free non-generic one (Half, BFloat16, Float8, Float4, QInt4, QUInt4), are
  unchanged (all audited: none takes or returns an unsigned integer).
- **FIX (silent wrong results): a float converted to `byte` / `ushort` and stored saturated as signed on CUDA and OpenCL.**
  `byteView[i] = (byte)200f` stored 127 on CUDA; `(ushort)50000f` stored 32767 on CUDA and OpenCL. A store carries no sign and the IR rebuilt
  the unsigned narrowing as a signed one; it now does that only when the source is an integer.
- **FIX (silent wrong results, WebGPU / WebGL): `(byte)longValue` kept all low 32 bits, and float-to-`uint` stopped at 2^31** (`(uint)3e9f`
  gave 2147483520).
- **FIX (Debug builds): a kernel compile error crashed the process** through an assert in `Method.Builder.Dispose`, hiding the real error.
- New tests on every backend (`BackendTestBase.PrecisionConvertIntegers.cs`, 14): all eight integer types through buffer loads, computed
  values, constants and a sub-view helper, a generic uint8 / int8 dequant kernel over 262,144 elements, float-to-unsigned stores, and
  NumericConvert. Red-checked: with the rule off, 19 desktop and 20 browser tests fail (CUDA, OpenCL, WebGPU, WebGL, Wasm, Velocity's dequant).

## 5.4.60 (forks 2.4.44) - 2026-11-30 - Accelerator.CurrentType everywhere; inline PTX never silently skipped

Release gate (full default, code 2acb11a): 9,793 cases, 8,983 passed, 0 failed, 810 skipped (RTX 4070, Chrome); +50 cases vs
5.4.59 = the 5 new tests on each lane. Downstream: SpawnDev.ILGPU.ML full sweep (ML 39019551) on 5.4.60-local.1: 8,867 cases,
8,156 passed, 0 failed, 711 skipped (identical to 5.4.59).

- **FIX (trimmed apps, CUDA): `CudaAsm.IsSupported` was always false in a trimmed app, even on CUDA.** The placeholder getter of
  `Accelerator.CurrentType` returned the literal `AcceleratorType.CPU`, which the trimmer treats as a constant: it replaced every
  call in a trimmed assembly with `CPU` (the linked `CudaAsm.get_IsSupported` became `ldc.i4.0 ldc.i4.2 ceq ret`). A guarded
  inline-PTX path therefore never ran on CUDA in a trimmed app (every Blazor app, and trimmed desktop apps); it took the C#
  fallback. The getter now reads a field the trimmer cannot fold. New test `AcceleratorCurrentType_IsNotFoldedByTheTrimmer`
  reads the IL that actually runs (the trimmed `ILGPU.dll` in the browser lanes).
- **FIX: `Accelerator.CurrentType`, and so the documented `if (CudaAsm.IsSupported) { CudaAsm.Emit(...) } else { fallback }`
  guard, compiles on WebGPU, WebGL and Wasm.** The browser backends never specialized the accelerator type: WebGPU and Wasm threw
  "unhandled IR value type 'AcceleratorTypeValue'" and WebGL wrote an undeclared identifier. A `BrowserAcceleratorSpecializer`
  now folds it to the backend's own type. On every backend the comparison built on it is folded too (the desktop specializer
  replaced the operand but left `compare(const, const)`, so the guarded PTX branch reached every code generator), and Wasm now
  removes branches on constant conditions before code generation, as WebGPU and WebGL already did.
- **FIX (silent wrong results): an UNGUARDED `CudaAsm.Emit` (inline PTX) compiled to nothing on WebGPU, WebGL, Wasm, OpenCL and
  Velocity.** It now fails to load there: `UnsupportedKernelFeatureException` ("CudaAsm.Emit (inline PTX)", with the guard as the
  remedy) on the browser backends, `NotSupportedException` with the same text on OpenCL and Velocity. The CPU accelerator runs the
  kernel's own IL, so it loads and `CudaAsm.Emit` throws at launch (unchanged). Wasm's list of void values that need no code no
  longer contains it.
- New tests on every backend: `CudaAsm_IsSupportedGuard_RunsPtxOnCudaAndTheFallbackElsewhere`,
  `AcceleratorCurrentType_InKernel_IsTheBackendsType`, `CudaAsm_Unguarded_RunsOnCudaAndFailsToLoadElsewhere`,
  `CudaAsm_DeadArmBehindAConstant_IsDroppedOnEveryBackend`, `AcceleratorCurrentType_IsNotFoldedByTheTrimmer`. Red-checked per fix.
  Offline before / after: every suite kernel's WGSL, GLSL and Wasm is byte-identical except the new tests, four CUDA-only suite
  kernels that no longer compile for the browser (their tests skip off CUDA before loading), and two Wasm kernels
  (`InfProbesKernel`, `RefStructHelpersKernel`) that lost dead constant branches (their tests pass on every lane).
- `DemoConsole kernel-dump --wasm-runtime <Method>` compiles through a real `WasmAccelerator`; `--all-browser` writes each kernel's
  WGSL and GLSL to disk for diffing builds.
- KNOWN: WebGL's fallback for an IR value it has no code for still writes a comment instead of throwing (WebGPU and Wasm throw).

## 5.4.59 (forks 2.4.43) - 2026-11-29 - 16-byte shared-memory reads on WebGPU, OpenCL and Wasm; Wasm never silently skips IR

Release gate (full default, code acdd621): 9,743 cases, 8,932 passed, 1 failed, 810 skipped (RTX 4070, Chrome). The failure,
`VelocityScalar2Tests.RadixSortDescending4MTest`, is the test process exiting (-1) without reporting a result; it passes alone
(62 s, twice) and no CPU or Velocity code changed. The first 5.4.59 gate (8eefdbd) found the Wasm bug below.
Downstream: SpawnDev.ILGPU.ML full sweep (ML 39019551) on 5.4.59-local.1: 8,867 cases, 8,156 passed, 0 failed, 711 skipped.

Reported by Tuvok (SpawnDev.ILGPU.ML) while giving the tiled GEMM 16-byte shared-memory reads (+45% on CUDA via `ld.shared.v4`).

- **FIX (WebGPU): writing one field of a 16-byte struct element in shared memory (`s[i].X = v`, through an `AsAligned16`
  view) generated invalid WGSL** ("invalid vector swizzle character"). The struct is a `vec4<f32>` there, and WGSL forbids a
  pointer to a vector component, so a field address into a vec4 element is now the lane reference itself (`(*e).x`).
- **NEW (WebGPU): a shared float / int / uint array can be cast to a 16-byte struct of four of them**
  (`SharedMemory.Allocate<float>(n).Cast<F4>().AsAligned16()`), which threw "unhandled IR value type 'ViewCast'". Such an
  array is declared `array<vec4<S>, ceil(n/4)>`: a 16-byte element at an index known to be a multiple of 4 is one 16-byte
  workgroup access, a scalar access is `s[i >> 2u][i & 3]`. A 16-byte element of a sub view at a run-time offset is read lane
  by lane (correct, not vectorized): cast the whole shared array for the vector access. Any other shared `ViewCast` fails
  with a message naming the cast. The WGSL of the 815 other suite kernels is byte-identical to 5.4.58.
- **PERF (OpenCL): 16-byte (and 8-byte) struct reads and writes of static shared memory through an aligned view are one
  `float4` / `int4` access.** Vector accesses were emitted for global memory only; shared arrays are now declared with the
  alignment the pointer analysis gives them (as the PTX backend's `.shared .align N`). Kernels with dynamic shared memory keep
  scalar shared accesses (its alignment is not declared). 2048^3 tiled GEMM, RTX 4070: vec reads 3.01 -> 2.47 ms (CUDA 3.24).
- **FIX (Wasm, silent wrong results): `ArrayView.Cast` was never generated.** The Wasm code generator's IR switch had no
  `ViewCast` case and its default SKIPPED unknown values, so the cast view's address stayed 0 and every element of it read and
  wrote the bottom of linear memory instead of the array. It is generated now (the cast view keeps its source's base address
  and strides by the cast element), with the length of a cast view scaled by the element sizes, packed 4-bit sources
  addressed by byte, and views inside struct parameters using the real element size.
- **CHANGE (Wasm): an IR value the Wasm backend has no code for now THROWS** (`NotSupportedException`: "Wasm backend:
  unhandled IR value type ..."), matching WebGPU, instead of compiling to a module that computes wrong values. Void values
  that need no code are an explicit list (`DebugAssertOperation`, `WriteToOutput`, `LanguageEmitValue`). An offline scan of
  all 856 suite kernels (both control-flow modes, SIMD on and off) found `ViewCast` was the only value that reached the old
  default. `DemoConsole kernel-dump --all-wasm <dir>` now reports compile failures and exits non-zero.
- New tests on every backend (bit-exact against a host reference): `VecShared_StructArrayFieldWrites_MatchHost`,
  `VecShared_FloatArrayCastToF4_ReadAndWrite_MatchHost`, `VecShared_SubViewCastToF4_RuntimeAndConstantOffset_MatchHost`,
  `VecShared_TiledGemmVecReads_ExactVsScalarAndHost` (vec equals scalar equals host; on OpenCL the source must hold
  `local float4`). Red-checked per fix.
- KNOWN: inline PTX (`LanguageEmitValue`, `CudaAsm`) is still a silent no-op on Wasm, WebGPU and WebGL. ML guards its inline
  PTX with host-side CUDA checks. Making it throw needs `CudaAsm.IsSupported` verified to fold on those backends first
  (otherwise an unfolded dead branch would throw); tracked for a later release.

## 5.4.58 (forks 2.4.42) - 2026-11-29 - Half is rounded on devices whose native f16 is not

Release gate (full default, code c276340): 9,703 cases, 8,897 passed, 0 failed, 806 skipped, 67 min (RTX 4070, Chrome);
+10 cases vs 5.4.57 = the new NativeF16 test on each lane. The longer run is desktop CPU-lane overlap (e.g.
`VelocityScalar2Tests.GlobalInclusiveScanAtScaleTest` 64 -> 492 s with no CPU or Velocity code changed between the two
gates). Downstream: SpawnDev.ILGPU.ML full sweep on 5.4.58-local.1 8,096 passed, 0 failed, 659 skipped (identical to
5.4.57).

- **FIX (WebGPU, silent wrong results): `Half` results are rounded to f16 on devices whose native f16 returns f32
  precision.** WGSL requires an f16 result to be an f16 value; measured 2026-11-28, some devices return the unrounded f32:
  Mesa's Vulkan drivers drop the rounding of an f32 -> f16 -> f32 conversion (Intel HD Graphics 620 on Mesa 25.0.7 ANV,
  llvmpipe), and the same Intel GPU on Intel's Windows driver 31.0.101.2145 (D3D12 and Vulkan) also leaves f16 division
  unrounded, in Chrome, Edge and Firefox alike, at default settings. ILGPU's native `Half` path rounds by converting to
  f16, so on those devices `(float)(Half)x`, `Half` products and quotients came back unrounded (on the Intel HD 620 in
  Chromium: 2 / 3 / 74 / 4096 of 4096 sums / differences / products / quotients). Reported upstream as Chromium
  [591244206](https://issues.chromium.org/issues/591244206) and [gfx-rs/wgpu#11161](https://github.com/gfx-rs/wgpu/issues/11161),
  repro [webgpu-f16-roundtrip-test](https://github.com/LostBeard/webgpu-f16-roundtrip-test).
- **NEW: `WebGPUBackendOptions.NativeF16` (`NativeF16Mode.Auto` default, `On`, `Off`) and
  `WebGPUBackend.NativeF16Unrounded`.** With Auto, the probe that accelerator creation already runs for
  `F64ErrorTermGuard.Auto` also converts, multiplies and divides a few f16 values on a device with `shader-f16` (inputs from
  a buffer, so no compiler folds them); a device whose results are not f16 values gets the emulated `Half` path
  (`HasShaderF16` false, `Capabilities.Float16Native` false), which rounds explicitly and is correct on those devices. A
  device that rounds keeps native f16 with the same code and cache keys as 5.4.57 (`NativeF16Unrounded` joins the
  compiled-kernel cache key only when true). The f16 check adds statements to the same probe shader, no new pipeline or
  dispatch; on a device without `shader-f16` it is not compiled. `On` = native without asking (5.4.57 behaviour), `Off` =
  always emulated. `CreateFromExternalDevice` starts emulated and switches after the probe answers, like the f64 guard.
  `AcceleratorRequirements.RequiresFloat16Native` is false for an adapter a probe in this process found unrounded.
- New test `NativeF16_Auto_NativeOnlyWhereItRounds`: `Half` conversion, product and quotient on the accelerator as
  created must equal .NET's `System.Half`; an accelerator forced to native (`NativeF16 = On`) on the same device reports
  whether native rounds, and Auto may choose native only where native is right. RTX 4070 (D3D12): Auto native, native
  rounds. Mesa llvmpipe: Auto emulated; forced native 2,047 of 3,072 wrong. The three llvmpipe failures listed under
  5.4.56 (`HalfRoundTrip_FloatToHalfToFloat_RoundsAsDotNet`, `LowPrecisionArithmetic_HalfAndBFloat16_RoundEachResult`,
  `LowPrecisionFromDouble_RoundsOnce`) pass. `F64ErrorTermGuard_AutoProbe_CreationCost_Report` now compares the default,
  the f64 probe alone (5.4.57) and no probe.
- Verified on the device it is for: the Intel HD Graphics 620 laptop on Windows 10 (driver 31.0.101.2145), GitHub Pages
  demo of e168286, Chrome 158 and Firefox 161 at default settings, `WebGPUTests` and `WebGPUNoSubgroupsTests`: 28 of 28
  pass (the new test, the four Half / low-precision tests, the f64 guard tests). The probe there:
  `f32(f16(23.191122))` = 23.191122, `(1 + 2^-10)^2` = 1.0019541, `1/3` = 0.33333334 (all f32 precision), so Auto chose
  emulated f16; forced native got 3,071 of 3,072 wrong. Accelerator creation in Chrome, median of 5: default 49.6 ms,
  f64 probe only 42.8 ms, no probe 43.2 ms (`WebGPUNoSubgroupsTests`: 35.3 / 36.3 / 31.5 ms). The same device also showed
  `F64ErrorTermGuard.Auto` choosing per browser: Chrome keeps the unguarded error-free transforms (guard off), Firefox
  (wgpu/naga) loses 6 of 6 (guard on), and the f64 tests pass in both.

## 5.4.57 (forks 2.4.42) - 2026-11-28 - Shuffles within aligned lane groups on any subgroup width

Release gate (full default, code 2ee20b8): 9,693 cases, 8,895 passed, 0 failed, 798 skipped, 59 min (RTX 4070, Chrome);
+10 passed vs 5.4.56 = the new lanes test on each lane. Downstream: SpawnDev.ILGPU.ML 5.8.41 full sweep on 5.4.57-local.2
(the four register-kernel gates switched to `SupportsWarpShuffleLanes(acc, 32)`) 8,096 passed, 0 failed, 659 skipped; on
the RX 590 (64-wide AMD wave) FLUX 3 Klein passes in 137 s and all 17 browser examples pass. Real Mesa hardware (Intel HD
Graphics 620, Mesa 25.0.7 ANV, Chromium 158, the GitHub Pages demo of 38be953): the F64ErrorTermGuard.Auto probe finds the
unguarded error terms lost (6 of 6) and turns the guard on; every f64 low-half test passes; no subgroups feature there, so
no lane counts are claimed and both shuffle tests pass.

- **NEW: `AcceleratorRequirementsExtensions.SupportsWarpShuffleLanes(acc, lanes)` and
  `AcceleratorRequirements.RequiresWarpShuffleLanes`.** True when shuffles exist and every subgroup the device runs is a
  whole multiple of `lanes` wide (a power of two; on WebGPU the adapter's `subgroupMinSize`, elsewhere the fixed warp
  size). It is the condition of a kernel that shuffles within aligned `lanes`-lane groups (its lane is `tid & (lanes - 1)`
  or it runs `lanes`-thread groups, its `ShuffleXor` offsets stay below `lanes`, and it never reads `Warp.WarpSize` /
  `Warp.LaneIdx`): such a 32-lane reduction runs on a 32-wide NVIDIA warp and on a 64-wide AMD wave alike.
  `SupportsWarpShuffle(acc, 32)` keeps its meaning (the warp is EXACTLY 32 wide). **Why now:** 5.4.56 made WebGPU's
  `WarpSize` the adapter's real subgroup width, so a 64-wide RX 590 reports 64 and SpawnDev.ILGPU.ML's
  `SupportsWarpShuffle(acc, 32)` gates (register attention, Q4_K / Q6_K GEMV, GQA) turned false there: FLUX 3 Klein's VAE
  attention (one 512-wide head) fell to a far slower kernel and hung the device (DXGI_ERROR_DEVICE_HUNG; Lore, SpawnGen,
  ML 5.8.40). Proven by Lore's A/B on the RX 590 (adapter: amd gcn-4, subgroups 64 / 64), same SpawnGen commit and ML 5.8.39:
  ILGPU 5.4.55 passed (237 s), 5.4.56 hung at the VAE, 5.4.56 with WarpSize forced to 32 (a diagnostic build) passed (233 s).
  5.4.57-local.2 with ML 5.8.41-local.2 (the gates switched to `SupportsWarpShuffleLanes(acc, 32)`): passed in 137 s with no
  device loss, faster than live 5.4.55 there (151 s) and the forced-32 diagnostic, so the real WarpSize 64 plus the lanes
  gate is a net win on the 64-wide AMD wave.
  ML moves those gates to the lanes form (Tuvok checked each kernel is lanes-safe). Test
  `WarpShuffleLanes_AlignedLaneGroups_SumAsClaimed`: for every lane count a device claims, an xor butterfly over
  `tid & (lanes - 1)` in `lanes`-thread and 64-thread groups gives each thread its aligned group's sum.
- **FIX (forks; CPU accelerator, and Velocity kernels it runs on the host): a warp shuffle in a group smaller than the warp
  no longer hangs.** The sequential CPU multiprocessor's warp barrier scheduled over the full `WarpSize` lanes, so in a
  4-thread group on the 8-wide CPU warp (or a partial last warp) it handed the baton to a lane that does not exist (the
  activity set keeps the bits of an earlier, larger launch) and every thread waited forever; it now schedules over the
  warp's own size. Found by the new lanes test: `CPUTests` and `VelocityVector256Tests` hung in 4-thread groups (thread
  stacks: every worker in `SequentialProcessor.WarpBarrier`).
- **KNOWN, now reported upstream: WebGPU native f16 on Vulkan + Mesa drops the f16 rounding** (see 5.4.56). Chromium issue
  [591244206](https://issues.chromium.org/issues/591244206), with the standalone repro
  [webgpu-f16-roundtrip-test](https://github.com/LostBeard/webgpu-f16-roundtrip-test). Measured on real hardware: Intel HD
  Graphics 620 with Mesa 25.0.7 ANV, in Chromium 158 and in Dawn directly, and in Firefox 146 (wgpu/naga, a different WGSL
  compiler) on the same GPU. `f32(f16(x))` comes back unrounded while `quantizeToF16(x)` and a stored f16 are correct.
  In this library on that GPU: native-f16 `Half` arithmetic is off in 2 / 3 / 74 / 4096 of 4096 sums / differences /
  products / quotients; BFloat16 and the emulated-f16 path are correct. D3D12 (Chrome and Firefox) is correct.

## 5.4.56 (forks 2.4.41) - 2026-11-28 - Emulated doubles survive a reassociating shader compiler

Release gate (full default, code a176e0f): 9,683 cases, 8,885 passed, 0 failed, 798 skipped, 64 min (RTX 4070, Chrome). Downstream:
SpawnDev.ILGPU.ML (Tuvok) full sweep on 5.4.56-local.2: 8,090 passed, 0 failed, 658 skipped (its two WebGL tests that failed on
5.4.55 pass). Node WebGPU suite: RTX 4070 D3D12 881 / 0 (3 of 3 runs); Mesa llvmpipe 878 / 3 (the 3: native f16, upstream).

- **FIX (WebGPU Dekker and Ozaki doubles; silent wrong results on Mesa): the error terms are kept.** Both modes build a
  double from f32 error-free transforms (TwoSum, Veltkamp split, two-product), and WGSL lets an implementation
  reassociate floating-point operations (spec 15.7.5, "An implementation may reassociate operations"). Mesa's shader
  compiler (NIR) does: in `s = a + b; e = b - (s - a)` it turns `s - a` into `b` although `s` was rounded, so every error
  term came out 0 and a double kept only its f32 part (0.1 stored as 0.10000000149011612, (double)int.MaxValue as
  2147483648, 12345678.75 truncated to 12345679). Measured on llvmpipe (Mesa 25.2.8) through Dawn's Vulkan backend, the
  setup of the Node WebGPU CI job: 17 of its 19 failures. Chrome on Linux runs WebGPU on Vulkan, and the Mesa Vulkan
  drivers share that compiler. Every rounded intermediate inside an error-free transform now goes through `_f32_opq`, its
  bits XOR a zero read from `_scalar_params` (no compiler can prove it zero), so no rewrite can span two roundings. The
  zero is read from the read-only buffer directly: through a `var<private>` the value would be possibly non-uniform and
  a barrier under a branch on a double would stop compiling (new test
  `F64_BarrierUnderBranchOnDouble_CompilesAndKeepsLowHalf`). The guard lives in its own constant (`F64OpaqueFunctions`),
  appended to the Dekker and Ozaki libraries only: Ieee mode is integer arithmetic and reserves no slot. WebGL already
  had the same protection (`u_one`). New `F64Cost_MultiplyAddChain_Report`: 262,144 chains of 1,024 dependent double
  multiply-adds checked against .NET to 1e-10 relative, with a [report] of the first load and ns per multiply-add.
  On llvmpipe, without the guard 10 of the 14 `F64` tests fail (both new ones included); with it 14 of 14 pass, and the
  Node WebGPU suite there goes from 19 failures to 3 (the 3 are native `shader-f16` Half rounding, below).
  **The guard is applied only where it is needed** (it costs time: an f64 multiply-add chain on an RTX 4070 through D3D12,
  whose compiler keeps the error terms, ran 0.054 ns unguarded and 0.085 guarded). New option
  `WebGPUBackendOptions.F64ErrorTermGuard` (`Auto` default, `On`, `Off`) and property `WebGPUBackend.GuardF64ErrorTerms`. With
  `Auto`, `WebGPUAccelerator.CreateAsync` runs the library's own unguarded TwoSum, Fast2Sum and split + two-product once
  on f32 inputs whose exact sum and product an f32 cannot hold (`WebGPUF64ReassociationProbe`: one small shader and one
  readback, started as soon as the device exists so it overlaps the rest of the creation; the answer is kept per adapter
  for the process) and guards only a device whose compiler breaks them: llvmpipe chose the guard on, the RTX 4070 (D3D12,
  in Node and in Chrome 159) off, where the generated code, its cache keys and the build-time precompiled shaders are
  those of 5.4.55 (the key entry `wgsl:f64-guarded` exists only on a guarded device; f64 multiply-add chain 0.0545 vs
  0.0543 ns, first kernel load unchanged). A probe that fails guards (correct everywhere). What `Auto` costs at accelerator
  creation (`F64ErrorTermGuard_AutoProbe_CreationCost_Report`): Chrome 159, warm, 53.2 ms against 44.0 with `Off`; Node +
  Dawn D3D12, the first creation in a process, about 258 against 232 ms. `Off` skips the probe (an app that knows its
  device does not reassociate pays nothing). The first probe took ~330 ms of shader compile (the IEEE load / store and
  Ozaki's f64_mul in it); it now compiles the three primitives only.
  `CreateFromExternalDevice` (synchronous) starts guarded and switches when the probe answers. Test
  `F64_GuardF64ErrorTerms_SwitchSelectsTheLibrary` checks the WGSL both ways and that Auto never leaves a device unguarded
  where unguarded doubles are wrong.
- **FIX (browser backends): the async kernel loads return to the event loop behind everything already queued.**
  `Load*KernelAsync` yielded with `Task.Delay(1)`, which rides the .NET runtime's single JS timer: when that timer had been
  scheduled before a timer the page had just queued (other .NET timers pending, as in a long run), the load's compile came
  due in the same tick and ran first. `KernelLoadAsync_YieldsToBrowserBeforeCompile` failed about one full Node WebGPU run
  in three (and in browser suites on 2026-11-08). The yield is now a JS `setTimeout(0)` registered at the load, so timers
  queued before it run first (FIFO); 3 of 3 full Node runs green after.
- **FIX (WebGPU): `WebGPUComputeShader.SetBuffer` no longer creates a bind group with only the bindings set so far.** It
  rebuilt the bind group on every call, so binding a shader's two buffers in two calls raised a validation error ("Number
  of entries (1) did not match the expected number of entries (2)") that failed the next dispatch. The bind group is now
  built once, when the shader is dispatched. Found by the reassociation probe, the first internal user of two bindings.
- **FIX (WebGL): a `[MethodImpl(NoInlining)]` helper can divide, take `MathF.Sqrt` / `Sin` / `Cos` / `Tan` / `Log` /
  `Log2` / `Log10`, and call a helper emitted after it.** GLSL declares before use, and helpers are emitted above the
  kernel header that defines the correctly rounded `_f32_div_rn` / `_f32_sqrt_rn` and the accurate trig / log, so the
  shader failed: "'_f32_div_rn' : no matching overloaded function found" (Tuvok, SpawnDev.ILGPU.ML
  `Trellis2.KernelMath.Activate` (SiLU, GELU erf): every DiT activated Linear on WebGL). Helpers now forward-declare those
  functions (the placeholder still emits their definitions only when something calls them), and every helper's signature
  is declared at the top of the shader, after the struct definitions (a helper calling a later helper failed the same
  way). New test `HelperFunction_FloatDivisionSqrtSinLog_CompileAndMatchHost` (SiLU, tanh ratio, sqrt + sin + log, a helper
  calling a helper): 12 / 12 lanes; with the fix reversed WebGL fails. All 620 `Helper` tests pass on every lane.
- **KNOWN (WebGPU native f16 on Mesa, not fixed here): `(float)(Half)x` can come back unrounded.** Mesa's NIR has a
  fast-math rule `~f2f32(f2f(a)) -> f2f32(a)` that drops the f16 rounding of an f32 -> f16 -> f32 round trip; WGSL
  requires it (15.7.6: the result "is one of those two values" of the f16 type). llvmpipe: `f32(f16(602.2358))` =
  602.2358 (an RTX 4070 on D3D12: 602). Three tests fail on llvmpipe (`HalfRoundTrip_FloatToHalfToFloat_RoundsAsDotNet`,
  `LowPrecisionArithmetic_HalfAndBFloat16_RoundEachResult` (Half division), `LowPrecisionFromDouble_RoundsOnce` (Half)).
- **FIX (WebGPU): `accelerator.WarpSize` is the adapter's subgroup width.** It was 32 on every adapter while a kernel's
  `Warp.WarpSize` is the runtime `subgroup_size`: Mesa's llvmpipe runs 8-wide subgroups, so a shuffle checked at width
  32 came out wrong (`WarpShuffle_CapabilityMatchesWhatTheBackendRuns`). Now 32 clamped into
  [`GPUAdapterInfo.subgroupMinSize`, `subgroupMaxSize`] (an RTX 4070 reports 32 / 32, so nothing changes there), and
  `SupportsWarpShuffle()` / `RequiresWarpShuffle` hold only on an adapter with one fixed width.
## 5.4.55 (forks 2.4.41) - 2026-11-27 - Built on SpawnJS 3.0.12

- **Depends on SpawnDev.SpawnJS 3.0.12 (was 3.0.8).** The package declared SpawnDev.SpawnJS >= 3.0.8, so an app on
  SpawnDev.ILGPU without its own SpawnJS reference resolved 3.0.8 and got none of SpawnJS 3.0.9-3.0.12: about 650 KB
  smaller trimmed apps and the trim-descriptor fix for derived options classes (3.0.9 / 3.0.10), no CA1416 warnings in a
  browser app (3.0.11), `AppBaseUri` under Node (3.0.12). Found by Bones upgrading SpawnScene: `obj/project.assets.json`
  showed SpawnJS 3.0.8 and the build gave 3,200 CA1416 warnings. No code change. The SpawnJS reference now carries a
  comment: every SpawnJS release bumps it.
## 5.4.54 (forks 2.4.41) - 2026-11-26 - A persisted shader is never used after its code changed

- **FIX (WebGPU, `ShaderArtifactSerializer.ExportCache` / `ImportCache`; silent wrong results): an imported shader is used
  only while the code it was generated from is the same build.** The cache key (kernel signature, device profile,
  SpawnDev.ILGPU version) does not see a kernel's body, so an app that persisted its shaders and was then rebuilt with a
  changed kernel, or a changed helper the kernel calls, without a SpawnDev.ILGPU update, loaded the OLD shader under the same
  key and computed the old thing. Each exported entry now records the assemblies its shader was generated from (name and
  build id): the kernel's, those of every method in its call closure walked from the IL (so inlined helpers count), those
  of the generic arguments (a constrained call such as `TReduction.Apply` lands in the type argument's assembly), and
  SpawnDev.ILGPU's and the ILGPU fork's (local builds can share a version). A lookup checks them against the loaded
  assemblies; any difference drops the entry and the kernel is generated again (`ShaderArtifactCache.StaleRejected`).
  Framework assemblies are stamped as a whole, dynamic assemblies are walked but not stamped (their build id is new every
  emit; what they call is stamped), and a kernel whose closure cannot be walked is not exported. Found by Tuvok while
  wiring SpawnDev.ILGPU.ML's cold start to a persisted cache (MobileNetV2 first run 279-326 ms -> 45-60 ms with it).
  `PrecompiledShaders_ExportImport_EarlyHitSkipsIrAndDispatches` now also imports an export whose kernels' assembly
  "was rebuilt" (another build id): both kernels are generated again and correct.
- **NEW: `ShaderArtifactSerializer.ExportCacheTo(Stream)`, `ImportCacheFrom(Stream)`, `ImportCacheFromAsync(Stream)`**: the
  export written as UTF-8 straight into a stream (OPFS, a file) and read back from one, without the export as a single string.
  With many kernels that string is megabytes (4.35 MB in a page holding SpawnDev.ILGPU.ML's whole suite, about 13 MB transient
  with its UTF-8 copy) and ran a browser page's heap out (Tuvok). The string forms stay; both forms write and read the same JSON.

## 5.4.53 (forks 2.4.41) - 2026-11-26 - Per-dispatch GPU times from a timed replay

- **NEW (WebGPU): `WebGPUDispatchPlan.ReplayTimedAsync()` also returns one row per dispatch**, in plan order, with its
  workgroup counts: `"dispatches":[{"label","ms","wg":[x,y,z]},...]` beside the per-label `"kernels"` totals. The totals
  cannot show which SHAPE of a kernel is slow (a GEMM's late small layers launching too few workgroups to fill the GPU);
  the rows show it in one timed replay. Asked for by SpawnDev.ILGPU.ML (Tuvok) for MobileNetV2's convolutions. The dispatch
  helper's version is 6 (a page that already loaded version 5 takes the new copy). Per-pass times want Chrome's
  `--enable-webgpu-developer-features` (timestamps are otherwise quantized to 100 us).

## 5.4.52 (forks 2.4.41) - 2026-11-26 - WebGPU dispatch batching and dispatch plans under Node

- **FIX (WebGPU, outside a page): the dispatch helper script loads under Node** (a .NET WebAssembly console app with WebGPU
  from Dawn, see Examples/08-NodeWebGPU). The library imports `webgpuDispatchPlan.js` from the app's
  `_content/SpawnDev.ILGPU/`; a console app has no page URL and does not deploy packages' `_content` files, so the import
  failed, quietly. Without the helper, WebGPU dispatch batching was off (one submit per dispatch) and dispatch plans
  (`BeginDispatchCapture`, `ReplayAsync`) threw `UriFormatException`. When the URL is missing or nothing is served there, the
  library now imports the same script embedded in its assembly, as a `data:` module. Browsers still load it from
  `_content/` first (a page's Content-Security-Policy may refuse `data:` scripts). Found by the new headless Node test host
  (`SpawnDev.ILGPU.NodeTests`): the four dispatch-plan tests and `ScalarArena_ManyDispatchesOneBatch_OverflowAndReuse`
  ("batching off") pass under Node now.
- Tests: a test that needs something only a page has (a `document`, `OffscreenCanvas`, `ImageData`, `VideoFrame`) checks
  for it and skips with the reason (`RequireJsGlobal`); `KernelLoadAsync_YieldsToBrowserBeforeCompile` takes `setTimeout`
  from `globalThis`, so it also tests the yield under Node.
- Headless Node suite (RTX 4070, Node 24.15.0, npm `webgpu` 0.6.2): 876 passed, 0 failed, 22 skipped of 898 (was 870 / 11 / 17), 113 s. The 22 skipped are other backends' tests and the 5 that need a page.

## 5.4.51 (forks 2.4.41) - 2026-11-26 - How much of the allocated memory is idle

- **NEW: `accelerator.ReclaimableDeviceBytes()`** (`MemoryPressure`): the sum of `ReclaimableBytes` of the registered
  `IDeviceMemoryReclaimer`s, the idle memory (returned pool buffers) they could give back now; part of
  `AllocatedDeviceBytes`, so allocated minus this is what live things hold. SpawnDev.ILGPU.ML's model residency measures a
  model that does not report its size as its allocated growth, which also counted the idle scratch its first run left in the
  pools (Lore's RX 590 run: 7.3 GB of "kept models" with 4.9 GB allocated in all); with this it subtracts the reclaimable
  growth. Reads each holder's count without waiting for it. Test `MemoryBudget_ReclaimableBytesSumTheHolders`.

## 5.4.50 (forks 2.4.40) - 2026-11-25 - A device memory budget for every backend

- **NEW: `Accelerator.DeviceMemoryBudgetBytes` and `Accelerator.AllocatedDeviceBytes`.** Only CUDA could report free device
  memory, so on WebGPU, WebGL, Wasm, OpenCL and the CPU backends the memory-pressure reclaim (`MemoryPressure`, used by
  SpawnDev.ILGPU.ML's buffer pools) had nothing to measure against and switched itself off on the first allocation. An
  application can now set a budget (null by default: unchanged); `AllocatedDeviceBytes` counts the buffers allocated through
  the accelerator and not disposed yet, and `TryGetFreeMemory` answers budget minus that (on CUDA the smaller of that and the
  driver's number). Then an allocation that would pass the budget first takes back idle pooled memory, least recently used
  first, on every backend. Setting a budget also forgets an earlier free-memory answer, so a reclaim that had switched itself
  off runs again (without that, even CUDA kept a cached "plenty free" from before the budget). The counter cannot see other
  pages, processes or memory a backend allocates for itself, so a budget must leave room for them. Asked for by SpawnGen
  (Lore) for keeping models loaded while there is room; SpawnDev.ILGPU.ML's model residency (Tuvok) sets this budget.
- **NEW: free device memory on AMD OpenCL** (`CL_DEVICE_GLOBAL_FREE_MEMORY_AMD`, when the device has
  `cl_amd_device_attribute_query`). Other OpenCL vendors have no such query and answer from the budget. Checked by Lore on
  an RX 590 (8 GB) after release: 8,128 MiB free, then 7,104 / 6,080 / 5,056 after each 1 GiB buffer, 8,128 again after
  disposing them (not checked: memory held by another process).
- Tests `MemoryBudget_AllocatedBytesFollowEveryBuffer` and `MemoryBudget_FreeMemoryAndReclaimFollowTheBudget` (the second
  red on CPU, CUDA and OpenCL without the reset of the earlier answer).

## 5.4.49 (forks 2.4.39) - 2026-11-25 - A failed kernel compile no longer breaks later kernels

- **FIX (all backends): a kernel that fails to compile leaves no helper behind without a body.** 5.4.46 removed a failed
  compile's own methods from the context, but not the helpers it CALLED: a call declares the helper and queues its body, and
  the failure cleared the queue, so the helper stayed declared without a body. Every later kernel that called it, and every
  kernel after that one, failed (`NullReferenceException` in DeadCodeElimination). One intentional failure (`throw` or an
  unsupported intrinsic in a kernel an app tries and catches) was enough: of the 1,098 void static methods of SpawnDev.Codecs
  1.1.4 compiled one after another in one context, 5.4.48 compiled 30; 5.4.49 compiles 1,057 (the other 41 do not compile
  on their own). A failure in the optimizer, right after, removes that compile's methods too instead of leaving them
  half-transformed. The same for intrinsic implementations. Test
  `Context_FailedKernelCompile_HelperItCalledStillUsable` (red on 5.4.48). Generated WGSL of all 2,911 kernels of the suite,
  ILGPU.ML and Codecs 1.1.4 is byte-identical to 5.4.48.

## 5.4.48 (forks 2.4.38) - 2026-11-24 - WebGPU: 5.4.47 left a generator placeholder in some shaders

- **FIX (WebGPU, regression in 5.4.47): no generator placeholder left in the WGSL.** 5.4.47's barrier-under-a-condition change
  puts a placeholder where the condition of an early return (a "guard clause") reads a view, and fills it in when the
  kernel's body is done. A helper that takes a view is emitted as a WGSL function through the same routine, in the MIDDLE of
  the kernel's body; finishing the helper looked for the kernel's placeholders in the helper's text, did not find them and
  forgot them, so the shader was submitted with `if (/*__UFIF0__*/) {` and Chrome rejected it ("unable to parse expression"),
  with "Invalid ComputePipeline" on every launch after. Needs a guard clause whose condition reads a view AND a later call of
  a view-taking helper that stays a function. 28 of SpawnDev.Codecs 1.1.4's 1,057 kernels (DeflateKernels.PlanKernel,
  WebPEncodeKernels.EmitCodeKernel, JpegKernels.ScanMarkersKernel, VP8 / VP9 stages and others), 0 of ILGPU.ML's 1,047 and 0
  of the ILGPU suite's, which is why 5.4.47's checks passed. Lore found it in SpawnGen on an RX 590. Only the sites a body
  adds are resolved at its end now. Test `GuardReadFromAView_ThenAViewHelper_CompilesAndRuns` (red on 5.4.47, its shader
  keeps the placeholder).
- **A placeholder still there after generation is a compile error** naming it, not an invalid shader (WebGPU).
- PlaywrightMultiTest keeps the browser's console, failed requests, boot state and a screenshot when the test page never
  shows its test table (`WGSLDumps/init_failure_*`).

## 5.4.47 (forks 2.4.38) - 2026-11-24 - WebGPU: barriers under a condition read from a view; cleaner WGSL

- **FIX (WebGPU): a barrier inside `if (n < N)` with `N` read from a view compiles.** WGSL's uniformity analysis treats
  every load from read_write storage as non-uniform, and ILGPU binds views read_write (read-only views are off because
  algorithm kernels bind sub-views of one buffer to several parameters), so a barrier under a condition that reads a
  view was rejected: "'workgroupBarrier' must only be called from uniform control flow". ILGPU.ML's Q4_K GEMV (one group
  per output column, `if (n < N)` around barriers, `N = p[2]`) has been gated off WebGPU for it since 2026-10-19 (it
  is not ML's default there: since 2026-10-31 single-row Q4_K takes faster kernels before that gate, so no decode speedup
  follows from this fix alone). When an `if` condition reads memory only at group-uniform addresses
  (kernel views at indices built from parameters, group ids and constants; nothing per-thread: no thread index, shuffle,
  atomic, private memory or helper call) and an arm contains a barrier, the generator now takes the condition from
  invocation 0 through a per-`if` workgroup flag and `workgroupUniformLoad` (`BeginUniformIf`), as it already did for a
  loop's break (`_uf_break_flag`). Returning guard clauses (`if (n >= N) return;` before barriers) too. A barrier under
  the condition already requires it to be the same for every thread of the group on every backend, so no correct kernel
  changes. In a loop, a barrier comes before invocation 0 rewrites its flag. Conditions that ARE per-thread are left as
  they are (the suite's `GroupEarlyReturnKernel`, `if (t >= active) return;`, stays unsupported on WebGPU by design).
  Checked with Tint (Dawn through Node, `@kmamal/gpu`, adapter without shader-f16/subgroups) over every ILGPU.ML kernel
  (1,047) and the suite (802): both Q4_K GEMVs now compile, nothing new fails (the remaining failures are the CUDA-only
  inline-PTX / shared-address kernels and two CUDA-only shuffle kernels, as before). Test
  `Barrier_UnderConditionReadFromAView_CompilesAndRuns` (GEMV shape + guard clause, exact against a CPU reference on
  every backend with barriers): red on WebGPU without the change (Tint rejects both kernels), green on WebGPU,
  WebGPU-no-subgroups, Wasm, CPU, Velocity x3, CUDA, OpenCL.
- **FIX (WebGPU): no unreachable trailing `return;`.** A function body ending in a `loop` that only leaves through
  `return` (a C# `while (true)` with returns inside) was followed by the function's trailing `return;`; Chrome logged
  "warning: code is unreachable" once per shader module (TRELLIS.2 `DeviceRemesher.Link` / `UnionImpl`, Lore's RX 590
  console). A bare `return;` right before a function's closing brace is dropped (only void functions have one).
- **FIX (WebGPU): one line ending in the generated WGSL.** The emulation library's function texts are C# literals that
  carry the source file's CRLF; trimming only `\n` off them left lone `\r`s (67 in a small kernel), which Tint counts as
  line breaks: its warning/error line numbers pointed past the end of the text, and the same kernel gave different text
  built on Windows than elsewhere. The WGSL is now `\n` only. Test `WebGPU_GeneratedWgsl_NoCarriageReturn_NoTrailingReturn`
  (red without the change: 67 CRs and a trailing return).
- DemoConsole: `clearcache-wgsl --unreachable` dumps every kernel's WGSL (`SCAN_DUMP=<dir>`, `SCAN_ASM=<dlls>` for another
  assembly such as ILGPU.ML, `SCAN_NO_FEATURES=1` for an adapter without shader-f16/subgroups) for a Tint pass.

## 5.4.46 (forks 2.4.38) - 2026-11-23 - The same kernel compiled again gives the same code; a failed kernel no longer breaks the context

- **FIX (WebGPU): byte-identical WGSL for the same kernel.** The WGSL generators named helper functions, labels, helper
  parameters and structs after IR node ids (`Name_1063214`, `L_57_3`, `p_88`, `struct_1101153`), and comments carried IR
  block ids. The ids come from counters shared by everything a context compiles, so the text of one kernel depended on what
  was compiled before it. The text is the key of the accelerator's compiled-shader cache and of the browser's pipeline cache:
  a kernel compiled again (its owner collected, a model switched back, after `ReleaseCompilerCaches`) missed both, kept a
  duplicate pipeline and paid another D3D shader compile (ML: an LLM switched away and back took the shader cache from 57
  to 75 shaders). The finished WGSL is now renamed canonically (`ShaderCanonicalNames`): every identifier with a numeric
  segment is renumbered per shape in order of first appearance, and the names the host uses (dynamic shared-memory
  override constants, coalesce bindings, struct names in the scalar-packing manifest) are renamed with the same map.
- **FIX (WebGL): byte-identical GLSL, and the same GL program for it.** The GLSL named structs and helper functions
  after IR ids too (`struct_{id}`, `fn_{Name}_{id}`), and every compiled kernel got a new glWorker program id, so a
  kernel compiled again was linked again and the worker kept both programs. The GLSL's id-based names are canonical now
  (only those: the host builds `u_param{N}_f{M}` and struct member paths `field_{n}` from its own counters), and the
  program id comes from the text (SHA-256 of the GLSL, never a string hash): the same GLSL gets the same program.
  Wasm needed nothing more: with the IR fix below its module bytes were already identical (794 of 794 kernels).
- **FIX (all backends): a kernel's IR no longer depends on the compile history.** `IRContext.Optimize` optimized a
  kernel and the helpers new to the context in one pass, so the kernel inlined a helper's RAW IR; a kernel compiled after
  another caller of that helper inlined its OPTIMIZED IR. Same kernel, different code (5 of the 799 suite kernels, e.g. an
  extra constant, a different variable order). It now optimizes in levels, every method after the methods it calls: the
  order every kernel sharing an already-compiled helper always got. Call cycles are optimized together as before.
  Compile time of the 799 suite kernels, each in a fresh context, interleaved A/B: about 4% more (8.47 -> 8.85 s,
  8.71 -> 9.07 s).
- **FIX (all backends): one kernel that fails to compile no longer breaks every later kernel load in the context.**
  When the IL frontend rejected a kernel (a class allocation, an unresolved `DelegateSpecialization`...), the methods it
  had declared stayed in the context with half-built bodies and never optimized, so every later compile tried to
  optimize them too and threw a NullReferenceException in IfConversion: after one failed kernel, no kernel new to the
  context could be loaded (a page that tried an unsupported kernel and fell back lost every kernel after it). A failed
  code-generation phase now removes every method it declared. Found by the determinism scan: compiling every suite
  kernel in one context, 250 of them failed only because an earlier kernel had; with the rollback 0 do, and a second
  compile of each kernel in the same context succeeds for all of them (it failed for all 549 before). Test
  `Context_FailedKernelCompile_NextNewKernelStillCompiles` (every lane).
- **TEST: `BrowserShader_SameKernelCompiledAgain_ByteIdenticalText`** (WebGPU, WebGL): for a kernel whose helper is
  inlined and one whose helper stays a function, A from an empty IR cache, then B (sharing A's helper) alone, then A
  again; the WGSL / GLSL must be byte-identical (and the WebGL program id the same) and the kernels must still compute
  the right values. DemoConsole `clearcache-wgsl --all [webgpu|webgl|wasm]` compiles every suite kernel in its own
  fresh context and again all of them in one shared context (reverse order) and compares the raw output. WebGPU: 197 of
  799 kernels differed before, 5 with the names fixed alone, 0 now. WebGL: 139 of 748 before, 0 now. Wasm: 0 of 794.

## 5.4.45 (forks 2.4.37) - 2026-11-22 - Kernel lifetime in the browser: dropped kernels freed everywhere, reloads rebuilt from generated code

Kernel lifetime in the browser: kernels are freed with their owner on every backend, and a kernel loaded again is rebuilt
from the code this page already generated. Weak kernel lifetime + `ReleaseCompilerCaches` + the shader-artifact cache on
every browser backend (TJ's decision, 2026-11-22, after Codecs / ML / ILGPU measured model and codec switches).

- **FIX (WebGPU): a dropped kernel is freed.** The dispatch path's shader-resolve cache was keyed by the compiled kernel
  object in a plain dictionary, so every kernel ever dispatched lived as long as the accelerator, unlike every other
  backend (ILGPU's kernel cache is weak by design). A kernel that came back through a path outside the accelerator's
  compiled-kernel cache (a `SpecializedValue` kernel after its owner was collected) was compiled again while the old copy
  stayed held: one more dead kernel per reload. The cache is keyed weakly now (`ConditionalWeakTable`).
- **NEW (Wasm, WebGL): the shader-artifact cache.** Every generated Wasm module / GLSL shader is kept in the process-wide
  `ShaderArtifactCache` with what its compiled kernel needs, so a kernel loaded again after its owner was collected, or
  after `ReleaseCompilerCaches` dropped the context's IR, is rebuilt BEFORE ILGPU builds its IR: no IR, no code
  generation (WebGPU has done this since 5.3.2). A rebuilt WebGL kernel keeps its GL program id, so the GL worker reuses the
  program it already linked; a rebuilt Wasm kernel uses the same module bytes, so the workers reuse their compiled module.
  Before: a Codecs VP9 decoder re-created after a GC recompiled its 3 kernels in 1.9 s on Wasm with the release on
  (0.2 s without it); an ML depth model reloaded in ~0.95 s on Wasm and ~3.9 s on WebGL after a release.
  Cross-session export (`ShaderArtifactSerializer.ExportCache`) stays WebGPU-only.
- **FIX (artifact cache key): the context's code-generation settings are part of it.** The cache is process-wide, but
  its key ignored the context properties that change the generated code (optimization level, math mode, inlining,
  floating-point contraction, static field / array modes, debug symbols, assertions, IO), so two contexts with different
  settings in one page could be served each other's shader. Non-default values now enter the profile's feature set
  (default contexts keep their keys, so precompiled manifests still match). Wasm's own switches (SIMD, barrier style,
  local compaction, structured control flow, yield escape, memory maximum) and WebGL's f64 mode are in its key too.
- **FIX (Wasm): a module-cache flush no longer strands an older accelerator.** A fresh accelerator's first dispatch can
  tell the shared workers to drop every cached module (`ModuleCacheFlushThreshold`); an accelerator still alive from before
  kept believing its workers held its kernels and did not send them again: "Module not cached for kernelId N" (a test
  class keeps one accelerator across its tests while other tests create their own). It surfaced when the same compiled
  kernel outlived the flush; with the artifact cache a reloaded kernel reuses the same module bytes, so every reload after
  a flush hit it (the first 5.4.45 gate: three BFloat16 radix sorts and `WasmBinaryDump_RadixSort`). A process-wide flush
  epoch now makes every entry recorded before a flush forget its workers and send its module again. Test
  `Wasm_ModuleCacheFlush_OlderLiveAccelerator_ResendsItsModule` (A dispatches, a fresh B flushes, A dispatches again):
  without the fix "Module not cached for kernelId 1".
- **TEST: `KernelLifetime_DroppedKernel_IsFreed_BrowserRebuildsFromArtifactWithoutCompiling`** (every lane, with and
  without a release): the dropped kernel's launcher is collected, the reload goes to the backend (the accelerator no
  longer held it), and on WebGPU / Wasm / WebGL it compiles nothing and skips the IR. Red-checked: with the old
  WebGPU resolve cache "the kernel outlived its owner"; without the Wasm / WebGL hooks "compiled 1, IR-skipped 0".
  `PrecompiledShaders_ProfileBuilders_ProduceIdenticalKeyStrings` covers Wasm and WebGL too.

## 5.4.44 (forks 2.4.37) - 2026-11-22 - ReleaseCompilerCaches: free the compiler cache after loading kernels, from any thread

- **NEW: `accelerator.ReleaseCompilerCaches()`** releases the compiler's cached copy of your kernel code: the IR and type
  information a `Context` keeps for every method it has compiled from your assemblies, for its whole life. Call it after a
  batch of kernel loads. In a browser page, where the context lives as long as the page, that cache is what filled the .NET
  heap: SpawnDev.Codecs' lossy WebP encoder (about 20 kernels) adds 20.1 MiB on Wasm and 28.4 MiB on WebGPU, of which this
  frees 16.1 and 19.6 MiB (Geordi's out-of-memory reports on the Codecs Wasm lane, measured 2026-11-20; `ClearCacheMode.Everything`
  frees nothing more, and the launcher assembly holds nothing significant). It is `Context.ClearCache(ClearCacheMode.Default)`
  with documentation. Safe: kernels loaded before it keep running and kernels loaded after it compile (test
  `Context_ClearCacheDefault_LoadedKernelsKeepRunning_NewOnesCompile`, every backend). Cost: the first kernel loaded after it
  takes about 5 to 15 ms longer (it re-imports the code it shares with earlier kernels), so call it per batch, not per load.
  Not automatic: code that loads kernels lazily between dispatches (a model's first inference) would pay that on every load.
- **FIX: `Context.ClearCache` (and so `ReleaseCompilerCaches`) is thread-safe.** It ran with no exclusion against a kernel
  load on another thread: the context's code-generation lock covers only the IR build, and the backend compile runs after it,
  so the clear could empty the IR methods, the type unification and the CPU backend's argument mapper under a live compile
  (Geordi, reading the source before SpawnDev.Codecs called it from parallel warm-ups, 2026-11-22). A context-wide compile
  lock now spans every compile from its IR build to its finished code (compiles share it; `ClearCache` takes it alone).
  Test `Context_ClearCacheDefault_WhileAnotherThreadLoadsKernels_EveryKernelCorrect` (16 kernel loads on one thread while
  another releases in a loop, desktop lanes; a browser has one .NET thread): without the lock every desktop lane fails with
  an internal compiler error after about 6 releases; with it, 16 correct kernels across 2,000 to 80,000 releases.
- **FIX: the argument mapper's type table is locked.** One mapper serves every accelerator of its backend (all CPU
  accelerators of a context share one), and loads on two accelerators compile in parallel, so two threads could add to its
  dictionary at once.
- **TEST: `Context_ClearCacheDefault_SpecializedKernelCompilesNewValuesAfter`**: a `SpecializedValue` kernel loaded before
  a release compiles values first launched after it, on every backend.

## 5.4.43 (forks 2.4.36) - 2026-11-20 - WebGL: buffers tiled to the device texture limit (browsers without a GPU)

- **FIX (WebGL): browsers without a usable GPU could not run kernels on buffers over 8192 texels.** WebGL keeps a buffer in a
  2D texture of fixed-width rows, and the width was a constant 16384 (`glWorker.js`). On a device whose `MAX_TEXTURE_SIZE` is
  lower, every such buffer got an illegal texture: Chrome with `--disable-gpu` runs WebGL on SwiftShader, and the kernel failed
  with "buffer N has no valid GPU texture (INVALID_VALUE uploading its 16384xH int texture)" (Lore: SpawnGen's SD-Turbo graph
  in a browser with no WebGPU, 2026-11-20). The row width is the device's `MAX_TEXTURE_SIZE` now (at most 16384; kernels read it
  from the `u_paramN_tileW` uniform already), and a buffer too large even then reports that limit. Test
  `WebGL_BufferWiderThanATextureRow_EveryElementRoundTrips` (3,000,000 ints through a kernel): on the software path it fails
  with the old width (the same INVALID_VALUE) and passes with the new one.
- **TEST: `PMT_SOFTWARE_GL=1`** runs the test browser as one without a usable GPU (`--disable-gpu`, WebGL on SwiftShader, no
  `--disable-software-rasterizer`), for tests aimed at that path.

## 5.4.42 (forks 2.4.36) - 2026-11-20 - Browser buffer readbacks are owned copies everywhere

- **FIX: `IBrowserMemoryBuffer.CopyToHostUint8ArrayAsync`, called directly on a Wasm or WebGL buffer, returns an owned copy.**
  5.4.41 made the `ArrayView` / `MemoryBuffer` readback extensions owned, but the interface method itself still returned a view
  of the buffer's `SharedArrayBuffer` (Wasm) or CPU mirror (WebGL), though its doc said "copies ... to a new Uint8Array". A
  result a caller kept changed when the buffer was written again (Geordi, SpawnDev.Codecs: an encoded file kept in JS changed
  with the next encode, lossless and lossy, on Wasm). Library code that reads the bytes at once (the typed view readback, the
  canvas renderer) uses an internal view instead, so it copies nothing extra. Test: `ViewReadback_Uint8Array_ExactBytes_OwnedCopy`
  now also calls the interface method directly and checks its result after the buffer is overwritten.

## 5.4.41 (forks 2.4.36) - 2026-11-20 - Read a view into a JS Uint8Array; readbacks take native buffers and return owned copies

- **NEW: `ArrayView<T>` / `ArrayView1D<T, Stride1D.Dense>.CopyToHostUint8ArrayAsync()`** copies exactly a view's bytes to a
  new JS `Uint8Array` (browser backends: never through the .NET heap). For views an API returns without their buffer
  (Lore, SpawnGen: SpawnDev.Codecs' `EncodeAnimationToDeviceAsync` result kept in JS).
- **FIX: the `MemoryBuffer` readbacks (`CopyToHostAsync<T>`, `CopyToHostUint8ArrayAsync`, `CopyToHostTypeArrayAsync<T>`) threw
  `InvalidCastException` for the native buffer behind a view** (`((IContiguousArrayView)view).Buffer`): they cast the buffer
  to `IArrayView`, which a `MemoryBuffer1D` is and a backend buffer is not. They take either now, and `CopyToHostAsync<T>`
  counts elements as `LengthInBytes / sizeof(T)` (a backend buffer counts its own element size).
- **FIX: the `Uint8Array` / TypedArray readbacks return an owned copy on Wasm and WebGL.** They returned a view of the
  buffer's `SharedArrayBuffer` (Wasm) or its CPU mirror (WebGL), so a later write to the buffer, or the next readback of
  it, changed a result already handed out (and some browser APIs refuse shared memory). WebGPU already returned a copy.
  Tests `ViewReadback_Uint8Array_ExactBytes_OwnedCopy` (browser lanes: byte and int sub-views, the native-buffer call,
  results unchanged after the buffer is overwritten; the WebGL copy fix was found by it) and
  `NativeBufferBehindView_CopyToHostAsync_CountsInT` (every lane). Red on the old readbacks: `InvalidCastException`.

## 5.4.40 (forks 2.4.36) - 2026-11-19 - Browser: a view address read as long no longer aborts the .NET runtime (Mono interpreter bug)

- **FIX (browser): a view's address read as `long` on the host could abort the page's .NET runtime, or come back with
  a garbage high word.** `LoadEffectiveAddressAsPtr` was `new IntPtr(Unsafe.AsPointer(ref ...))`. In the browser's .NET
  runtime (the Mono interpreter on wasm32) `conv.i8` of a managed pointer emits its conversion without operands and
  leaves the value typed as a 4-byte pointer (`transform.c`, `CEE_CONV_I8` / `STACK_TYPE_MP`, .NET 10.0.14 and `main`;
  the neighbouring `CEE_CONV_U8` case is right). Once a caller inlined the address (the interpreter inlines at tier-up,
  after code gets hot), `(long)` of it read 8 bytes from a 4-byte value (right low word, garbage high word: the root of
  5.4.39's sub-view copy failures), or, stored into a `long` local, aborted the runtime: `[MONO] .../interp/transform.c:1132`
  (g_error "Store local stack type mismatch"), after which every later test in the page "never ran". The address is now
  integer arithmetic on the buffer's native pointer (the same value), never a managed pointer, so every caller's
  conversion of it is an ordinary one, `ToInt64()` included. Plain BCL code reproduces the runtime bug without ILGPU:
  `(long)(IntPtr)Unsafe.AsPointer(ref Unsafe.AsRef<byte>(p))` returns `0x0000003200000000` for p = 0 in the browser.
  Test `EffectiveAddress_WidenedToLong_HotLoop_MatchesIndex` (20,000 sub-view addresses widened to `long`, every lane):
  with the old code it aborts the runtime on WebGPU and Wasm; with the fix it passes everywhere.
  Reported upstream as dotnet/runtime#137923 (standalone repro: github.com/LostBeard/dotnet-wasm-aspointer-long-test);
  tracked here as #11.

## 5.4.39 (forks 2.4.35) - 2026-11-19 - Wasm: device copies between sub-views fixed in busy pages

- **FIX (Wasm): a device copy between sub-views could throw "Target copy range [...) exceeds target buffer size" with
  a garbage target offset in a busy page.** `WasmMemoryBuffer.CopyTo` widened the target view's 32-bit address straight
  to `long`; once the path was hot (after many earlier copies in the page) the browser runtime produced it with garbage
  high bits, low word right (`[30064771072, ...)` = 7 * 2^32, `[412316860744, ...)` = 96 * 2^32 + 328; Geordi,
  SpawnDev.Codecs WebP / AV1 ALPH, 2026-11-19), the same "wrong once hot" class as dotnet/runtime#136688. The target
  offset now goes through `(int)` like the source offset, which was always right (buffers are 32-bit offsets in the
  linear memory). Test `DeviceCopy_SubViewsAtOffsets_BothDirections` (offset sub-views both directions, CopyTo and
  CopyFrom, 600 hot copies; all 10 lanes) covers the copy paths; the failure itself needs a busier page than one test
  makes, so the red / green proof is Geordi's Codecs recipe: on 5.4.38 8 Wasm failures (two runs), on 5.4.39-local.1
  24/24 passed (two runs).
- **TEST: `SpecializedValue_SelectsItsBranch_EveryValue`.** A `SpecializedValue<int>` parameter selecting one of four code
  paths, every value launched twice interleaved, on every lane. The only other SpecializedValue test needs shared memory,
  so WebGL had never run a specialized kernel; it does (all 10 lanes pass). On WebGPU, which counts its shaders, 4 distinct
  values compile exactly 4 shaders (one per value, the other branches folded away): asserted. For SpawnDev.Codecs' 9-op Celt
  test kernel, whose cold WebGL compile takes ~28 s. The shader count is taken with the suite's 64-shader cache cap lifted (at the cap each new shader
  evicts one, so the full gate first read "0 shaders for 4 values").

## 5.4.38 (forks 2.4.35) - 2026-11-19 - Math / MathF Log2, Cbrt, Asinh, Acosh, Atanh in kernels; accurate WebGPU / WebGL log; two silent-zero fixes; browser AOT builds

- **Release sweep** (bea6186 = 5.4.38-local.2's code, full default PMT, 58.3 min, exclusive): 9,442 total / 8,686 passed /
  0 failed / 756 skipped (5.4.37: 9,402 / 8,646 / 0 / 756; +40 = the 4 new tests x 10 lanes); +4.4% wall time on the
  last quiet sweep (5.4.36), Phase B (Wasm) 476 s (478). ML gate (Tuvok, full ML sweep on 5.4.38-local.2, ML 74c81faa):
  7,812 / 0 / 495 of 8,307, ZERO outcome changes vs 5.4.37 (WebGPU, WebGL and Wasm identical), no
  UnsupportedKernelFeatureException anywhere, all lanes 0.95 - 0.99x. Codecs gate (Geordi, on 5.4.38-local.2): VP9 WGSL
  size budget passes with all 12 kernels char-identical to 5.4.37; WebGPUCodecsTests 1,226 / 0 / 2 (as 5.4.37);
  WebGLCodecsTests 404 / 1 / 1, the 1 a cold-compile timeout of a test kernel whose GLSL is identical under 5.4.37 and
  5.4.38 (449,460 chars each), limit raised in Codecs.
- **FIX (WebGPU; silent wrong results): `if (a || b) { .. } else if (c) return ..;` whose arms meet before the if ends.**
  The short-circuit flag lowering (5.4.30) emitted the else arm first and the flagged arm after it, assuming the two
  only meet at the if's merge. With early returns the merge is the function's exit join, and both arms can fall into a
  common block first: the else arm took that block and everything after it, and the flagged arm emitted only its own
  phi copies, so the result kept its default 0 (musl's log1pf has this shape: `IntrinsicMath.Log1P(-0.5f)` returned 0 on
  WebGPU; GLSL and Wasm were right). Such CFGs now take the plain if/else walk, which duplicates the common blocks
  into both arms. Only kernels that were miscompiled change. Test `ShortCircuit_ArmsConvergeBeforeMerge_AllEmitters`
  (loop-aware walker, plain kernel and helper; red on both WebGPU lanes without the fix: "got 0").
- **FIX: `Math` / `MathF.Log2`, `Cbrt`, `Asinh`, `Acosh` and `Atanh` in a kernel.** They have no IL body and were not
  remapped, so a kernel calling one failed to compile (CUDA: `ptxas fatal: Unresolved extern function 'Log2'`, Tuvok;
  Velocity / Wasm / OpenCL compile errors; WebGPU silently produced 0, see the open item below). An audit of every
  `Math` / `MathF` member found exactly these five without an IL body or a remap. `Log2` now maps to the Log2F IR op;
  the others to ports of musl's libm in the new `ILGPU/IntrinsicMath.Libm.cs` (MIT, plus the Sun notice of the
  FreeBSD-derived files), which also adds the public `IntrinsicMath.Log1P(float / double)`. The float `Cbrt` is our own
  (exponent split, three Newton steps in float, no double: WebGPU / WebGL emulate double, and `cbrt(1e-30f)` came out 0
  through musl's double steps): at most 1 ulp from the correctly rounded result on every positive float (.NET's own
  `MathF.Cbrt`: 2). `Log2F`'s host implementation is `Math.Log2` now (was `Math.Log(x, 2)`). Test
  `MathFunctions_WithoutILBody_Float_MatchHost` / `_Double_MatchHost` (1,048,605 float bit patterns, 262,144 doubles):
  worst error 3 ulp on every lane (limits 3 / 3); WebGPU / WebGL accept flushed subnormals, and their double lane is held
  to the documented emulation contract (f32 range, ~48 bits, transcendentals in f32). Red without the remaps.
- **FIX (WebGPU / WebGL; inaccurate results): `MathF.Log` / `Log2` / `Log10` / `Math.Log(a, b)` near 1.** The native
  log / log2 have an absolute error near 1 (WGSL and GLSL ES allow it; D3D has it): `log2(0.99999994)` was -1.18e-8 for
  -8.6e-8, 24 million ulp, and Log10 was `log(x) / 2.302585093`. f32 log / log2 / log10 now go through
  `_f32_log` / `_f32_log2` / `_f32_log10` (WGSL + GLSL emulation libraries, emitted when called; FreeBSD msun e_logf.c /
  e_log2f.c / e_log10f.c): at most 1 ulp from the correctly rounded result on every non-negative float (measured in
  C#), and 1 ulp on WebGPU / WebGL. Emulated-double log uses them too. `MathMode.Fast` keeps the native functions.
  Red with the native functions: WebGL `Log2(0.99999994)` 23,947,836 ulp.
- **PERF (browser AOT build time): `ArgumentMapper` no longer recurses through nested generic struct types.** Mapping a
  struct argument wrapped each nesting level in `StructureSource<StructureSource<...>>` /
  `StructureTarget<...>`, so `MapInstance` was unbounded polymorphic recursion: mono's AOT (browser, WasmDedup) cannot
  bound it statically and expanded every root combination to its generic depth limit (~31), and most of the dedup pass
  (~73 of ~91 min for SpawnDev.ILGPU.ML's demo) normalised those wrapper signatures (Bones' mono-aot-cross profile).
  New `FieldPathSource<TRoot>` / `FieldPathTarget<TRoot>` hold the field path in an array; the walk's instantiations
  are fixed per root type. The emitted IL is byte-identical: DemoConsole `launcher-il-dump` (argument-mapping IL for
  structs nested to depth 6 with view fields, every field printed with its declaring type) diffs empty against 5.4.37,
  and 50 lines with the field path reversed. Standalone repro without ILGPU (Bones, github.com/LostBeard/mono-wasm-aot-gsharedvt-recursion, .NET 10.0.14):
  the MonoAOTCompiler task took 8,050 s with the old recursive shape and 5.15 s with the field-path shape (210 more
  instances, ~1,560x the time). ML demo, measured after the release (Bones, ML c2504e33 on 5.4.38 from nuget.org,
  browser AOT, WasmDedup on, local .NET 10.0.14): the whole MonoAOTCompiler task took 71 s; the aot-instances pass alone
  took ~91 min before (89 min on GitHub; 54,728 instances emitted at 19.2 ms each, now 53,952 at 0.19 ms). The whole demo
  publish went from 2 h 40 min (GitHub) to 1,004 s, part of it SpawnDev.ILGPU.ML moving its kernels to their own assembly.
- **FIX (WebGPU / WebGL; silent wrong results): a call the generator cannot implement fails to compile.** WGSL and GLSL
  emitted it as a zero (`// Call: X (Unmapped)`) and ran: before the remap above, `MathF.Cbrt` came out 0 on WebGPU
  where Velocity / Wasm / CUDA / OpenCL refused the kernel. Both now throw `UnsupportedKernelFeatureException` naming
  the call (WebGL already threw for in-kernel scan / reduce). No suite kernel reached the fallback: the new DemoConsole
  `kernel-dump --all-browser` compiles all 829 suite kernels to WGSL and GLSL and lists every unmapped call (none; the
  new test's kernel is found, so the scan sees them). Test `Kernel_CallingAMethodWithoutBody_FailsLoudly` (an
  InternalCall with no body: every backend must fail to compile, launch or synchronize).
- **NOTE (not ILGPU): the browser .NET runtime's `Math.Acosh` returns finite values for some negative inputs**
  (`Math.Acosh(-6603.9004)` = -12.696, `Math.Acosh(-2343069.94)` = 7.897; -2 gives NaN; desktop .NET: NaN). Mono calls
  libc `acosh`, i.e. emscripten's bundled musl, whose older acosh dropped the sign bit for |x| >= 2; fixed in emscripten
  (issue emscripten-core/emscripten#28164, closed 2026-11-04, a backport of musl's fix), not yet in the emscripten .NET 10
  ships. The libm test's reference uses the definition (NaN below 1); ILGPU's own Acosh is the fixed musl version.

## 5.4.37 (forks 2.4.34) - 2026-11-18 - CUDA: page locks made off the accelerator's thread; Wasm: kernel instances reused across dispatches

- **Release sweep** (d786a00 = 5.4.37-local.1's code, full default PMT, 65.7 min): 9,402 total / 8,646 passed /
  0 failed / 756 skipped (5.4.36: 9,401 / 8,645 / 0 / 756; +1 = the new page-lock test). Phase B (Wasm) 478 s, same as
  5.4.36; Phase A slower under two single-core AOT jobs running alongside (no CPU / Velocity code changed). ML gate
  (Tuvok, full ML sweep on 5.4.37-local.1, ML b42c66e5): 7,812 / 0 / 495 of 8,307, zero Pass -> Fail vs 5.8.22 on
  5.4.36; Wasm lane 1,109 / 64 identical, 1.057x. Codecs gate (WasmCodecsTests on 5.4.37-local.1, Codecs 8294dde):
  1,226 / 0 / 2 of 1,228, every outcome identical to 5.4.36, 52.3 min (5.4.36: 52.7).
- **FIX (CUDA): a page-locked array made off the accelerator's thread threw "invalid device context".**
  `Accelerator.CreatePageLockFromPinned` (behind `AllocatePageLocked1D`) did not bind the accelerator before
  `cuMemHostRegister`, which acts on the calling thread's current context, so it worked only where the context was
  already current (AllocateRaw, CreateStream, LoadKernel and every dispose bind; this one did not). Found by Tuvok:
  SpawnDev.ILGPU.ML streamed weight blocks rented on `Task.Run` threads (intermittent: a pool thread may already have
  the context current). It now binds first; the other backends' `OnBind` is empty. Test
  `CudaTests.Tests_PageLocked_AllocateAndDisposeOnAnotherThread` (64 MB, allocated and disposed on brand-new threads,
  device round trip), red-checked: without the bind it fails with that exception.
- **TEST INFRA (PMT): a `dotnet publish` is killed only when it goes silent, not after a flat 300 s.** A cold first
  publish in a fresh clone (package restore) runs past 300 s while still progressing; PMT killed it and refused the whole
  run ("NO BROWSER PAGE"). Now: killed after `PMT_DOTNET_IDLE_SECONDS` without output (default 600) or past the overall
  limit (`PMT_PUBLISH_TIMEOUT_SEC`, else `PMT_DOTNET_MAX_SECONDS`, default 3600); an AOT publish skips the idle kill.
  Port of Tuvok's ML 4ad4125c. Checked: idle 2 s kills both publishes; AOT with idle 2 s is killed only at its 20 s
  overall limit; defaults green.
- **FIX (Wasm worker): kernel instances are reused across dispatches again.** The worker dropped its cached instances
  whenever `d.memory.buffer` differed from the last message's, but a posted `WebAssembly.Memory` deserializes to new
  objects on every message, so every dispatch re-instantiated its kernel (found with the 5.4.36 residency bug, which had
  the same comparison). The host now numbers each memory it creates and sends the number (`mid`) with every dispatch;
  the worker keys its instances on it (a grow keeps the number). Safe to reuse: the generated modules declare no
  globals, so an instance's only state is the shared memory. Measured quiet, interleaved A/B (`LaunchCost_WasmPoolSize`):
  no difference beyond noise; kept because it removes per-dispatch instantiation work. WasmTests 938 / 0 / 57.
- **TEST: `LaunchCost_WasmPoolSize` runs the sizes forward and reversed and times each launch call.** It explains the
  5.4.36 table's odd 1 MB row (~1.5 ms/launch, residency on or off): one launch call of 53 - 56 ms when 1 MB is the
  second size measured, the other 39 fast; measured reversed, 1 MB costs 0.15 ms/launch like the rest. A one-time stall
  early in the run, not a cost of the size.

## 5.4.36 (forks 2.4.33) - 2026-11-17 - Wasm: buffers stay in the linear memory between dispatches

- **Release sweep** (4420d55 = 5.4.36-local.1's code, full default PMT, 55.8 min): 9,401 total / 8,645 passed /
  0 failed / 756 skipped (5.4.35: 9,381 / 8,634 / 0 / 747). ML gate (Tuvok, Wasm lane on 5.4.36-local.1): 1,105 / 0 /
  64, no Pass -> Fail, every training / backward test 1.6 - 2.05x faster (Training_StepsDoNotGrowThePool 14.0 -> 6.8 s).
- **PERF (Wasm): a dispatch no longer copies every argument buffer into the linear memory and back out.** Each dispatch
  zeroed its memory region, copied each argument buffer in (the whole buffer: a kernel's touched range is unknown),
  ran, and copied it back out, so a small launch over a big buffer paid three passes over it: a 64-thread kernel over
  a 32 MB buffer took 12.6 ms per launch, and SpawnDev.Codecs' VP9 wavefront stages (about 46 tiny launches per 1080p
  frame over the frame pool) ran 81x (reconstruction) and 221x (loop filter) slower than on WebGPU (Geordi). Now the
  buffers stay in the linear memory after a dispatch: the next dispatch that uses a buffer at the same place skips its
  copy-in, and the bytes go back to the buffer's SharedArrayBuffer only when something needs them there (a host read
  or write, a memset, a device copy, a dispatch with a different layout, the pipeline starting, SynchronizeAsync, a
  pipelined answer). Both paths: the serialized one (`WasmResidency`) and the pipeline worker (`WorkerPool.cs`). And
  the zeroing skips the buffer ranges (each is in place or overwritten by its copy-in). Switch:
  `WasmAccelerator.EnableBufferResidency` (default true). Diagnostics: `BufferResidencyHits`, `BufferResidencyWriteBacks`.
- Test `BufferResidency_EveryHostAccessSeesKernelResults` (every backend, CPU model: host reads, host writes while work
  is pending, memset, device copies both ways, alternating layouts, and on Wasm a direct SharedArrayBuffer read after
  SynchronizeAsync; asserts the serialized path skipped copy-ins). Red-checked: without the worker's write-back before
  an answer a pipelined launch's result is lost; without the host's write-back before an ordered host write the
  launch's result is lost outside the written range. Measured (`LaunchCost_WasmPoolSize`, quiet machine, residency
  on / off): 32 MB pool 0.25 / 12.46 ms per launch, 8 MB 0.18 / 2.25, 64 KB 0.38 / 0.65; the Wasm RadixSort tests are
  unchanged (4M 27.8 / 28.4 s). WasmTests 938 / 0 / 57. SpawnDev.Codecs' VP9 every-frame part 1 on Wasm (Geordi, 1,178
  frames, mean ms per frame, 5.4.35 -> 5.4.36-local.1): reconstruction 1,101 -> 20.7 (53x), loop filter 1,144 -> 66.8
  (17x), parse 10.10 -> 5.41; bit-exact; the test went from ~45 min to 2 min 39 s. Codecs gate (Geordi, WasmCodecsTests
  on 5.4.36-local.1): 1,230 / 0 / 2 in 52 min 43 s (5.4.35: 4 h 1 min); the four VP9 every-frame parts 158 / 161 / 139 /
  182 s (were 2,426 / 3,077 / 2,273 / 3,148).

## 5.4.35 (forks 2.4.33) - 2026-11-17 - Wasm: a buffer disposed with work still queued on it no longer throws

- **Release sweep** (da4739b = 5.4.35-local.1's code, full default PMT, 56.5 min): 9,381 total / 8,634 passed /
  0 failed / 747 skipped (5.4.34: 9,371 / 8,624 / 0 / 747; +10 = the new test across its lanes). Codecs gate (Geordi,
  WasmCodecsTests on 5.4.35-local.1): 1,223 / 0 / 2, both 5.4.34 failures gone (Mp3 GaplessLength; the Lz4 40 MB
  out-of-memory after earlier tests, the same bug's fallout). ML gate (Tuvok, Wasm lane on 5.4.35-local.1): 1,101 /
  0 / 62, identical to 5.4.34's lane, same wall time (1.003x), no memory-pressure timeouts.
- **FIX (Wasm; "RangeError: offset is out of bounds"): disposing a buffer while work queued on it had not run yet.**
  Legal ILGPU (CUDA's free and WebGPU's destroy wait for queued work), but `WasmMemoryBuffer` released its
  SharedArrayBuffer at once, so a queued kernel's copy into or out of the buffer built a view over the released
  reference (a zero-length array) and the copy threw. Found by SpawnDev.Codecs' 1.1.0 sweep (Geordi): Mp3EncoderGpu's
  `using var` scratch buffer went out of scope before the encoder's final SynchronizeAsync; one extra sync anywhere
  before the dispose hid it. Dispose now releases the buffer's JS objects after the work queued before it has finished.
  Test `DisposeWithPendingWork_QueuedWorkCompletes` (every backend: a scratch buffer written by a kernel, read, written
  by the host and read again, all queued, then disposed before the sync; red on Wasm without the fix with the same
  RangeError).

## 5.4.34 (forks 2.4.33) - 2026-11-15 - double -> Half / bf16 / FP8 / FP4 rounds once; WebGPU / WebGL emulated doubles load correctly at small and huge magnitudes; WebGPU / WebGL accurate sin / cos / tan; CPU accelerator barrier-kernel launches ~10x cheaper

- **Release sweep** (d41863f = 5.4.34-local.2's code, full default PMT, 60.5 min): 9,371 total / 8,624 passed /
  0 failed / 747 skipped (5.4.33: 9,331 / 8,592 / 1 / 738). ML gate (Tuvok, SpawnDev.ILGPU.ML full default sweep on
  5.4.34-local.2): 7,748 passed / 0 failed / 482 skipped, no Pass -> Fail against 5.4.33-local.1, every backend 3 - 6%
  faster (CPU 0.954x, Velocity 0.939x), the in-kernel rope test green on all 7 lanes. Codecs gate (Geordi, on
  5.4.34-local.2): CUDA / OpenCL / Velocity 767 / 0 / 3 each, CPU accelerator full class 3,396 / 0 / 9, browser
  (WebGPU full class, Wasm encoders, WebGL MDCT / IMDCT / CELT / Vorbis / MP3) 1,344 / 0 / 2.
- **PERF (CPU accelerator): a launch of a kernel with barriers, shuffles or shared memory cost about 15 ms of dispatch,
  whatever its size.** Every launch woke all runtime threads of every multiprocessor (12 x 64 on a 12-thread CPU)
  through one accelerator-wide monitor (PulseAll: they convoy through its lock) and passed them through a start and an
  end barrier; a trace put 96% of such launches' CPU time there and 2% in the kernel. A launch now wakes only its
  groups' threads, each on its own monitor, only on the multiprocessors that get groups, and the last thread of each
  multiprocessor reports the end. Empty barrier kernel, 64 threads per group: 17.6 -> 1.7 ms per launch (1 group),
  18.6 -> 4.5 ms (17 groups). SpawnDev.Codecs' VP9 loop filter, 1080p, on the CPU accelerator: 891 -> 190 ms per frame
  (Geordi's vp9-lf-bench A/B, same Codecs commit; Velocity and CUDA unchanged). Execution itself is unchanged (Sequential still runs one lane at a time, Parallel all at
  once). Lane-independent kernels already took the lane loop (0.07 ms). Test `CpuLaunch_ChangingShapes_EveryLaneOncePerLaunch`
  (every lane once per launch and every lane at its group's barrier, over launches whose shape changes every time).

- **FIX (WebGPU / WebGL; inaccurate results): MathF.Sin / Cos / Tan of large arguments.** The native sin / cos, which D3D
  evaluates without argument reduction, were 2.7e-4 off at |x| = 2000 and 3.6e-7 in [-pi, pi] (SpawnDev.ILGPU.ML's rope
  tables, Tuvok). f32 sin / cos / tan now reduce to the nearest multiple of pi / 2 (Cody-Waite, three parts) and use
  Cephes' polynomials: at most 1.19e-7 off in both ranges, like CUDA / OpenCL / Wasm (5.96e-8). Past |x| = 102943 the
  native functions; MathMode.Fast keeps the native ones. Test `Trig_LargeArguments_MatchHost` (every backend, bound
  2.5e-7; red with the native functions).
- **FIX (wrong rounding): a double converted to Half, BFloat16, FP8 E4M3 / E5M2 or FP4 E2M1 rounded twice** (to float,
  then to the type) on every backend except Wasm, and in the managed operators (`(Half)someDouble` on the host and the CPU
  accelerator). A double just above a midpoint of the type became that exact midpoint in float and then tied to even, the
  wrong way (host operators wrong on 1,739 to 1,767 of 4,096 midpoints per type). Now each demotes with round-to-odd first
  (`LowPrecisionRounding.DemoteRoundToOdd`; PTX cvt.rz + sticky; OpenCL `_f64_to_f32_rto`; WGSL / GLSL `f64_to_f32_rto` in
  all three f64 modes; Velocity `RoundToOddAtFloatPrecision64`, exact for float-subnormal results too), so the one rounding
  is to the type, as `System.Half` does from a double. Test `LowPrecisionFromDouble_RoundsOnce` (every backend; WebGPU /
  WebGL in each of Dekker, Ozaki and Ieee).
- **FIX (silent wrong values): WebGPU / WebGL Dekker and Ozaki loaded a double outside the f32 exponent range as
  1.m x 2^-126 or 1.m x 2^127, whatever its exponent** (1e-300 as 1.6e-38, 1e300 as 2.5e38; kernel constants the same).
  A double below the f32 range loads as the nearest f32 (a subnormal or zero); one above it as 2^128 - 2^103, the
  smallest double that rounds to f32 infinity, so it stays finite (`double.IsInfinity(double.MaxValue)` is false, as
  `DoubleIsInfinityIntrinsicTest` requires) while `(float)` gives infinity as .NET does.
- **FIX (lost precision): WebGPU Dekker and Ozaki dropped the low 29 bits of every double below 2^-79.** D3D lowers WGSL
  `ldexp(x, k)` to `x * exp2(k)`, and `exp2(k)` below 2^-126 flushes to 0; the scale is applied in two halves now.
- **FIX: `(float)-0.0` was +0 on WebGPU / WebGL Dekker and Ozaki** (-0 + 0 is +0; on WebGL the load's own
  `uintBitsToFloat(sign)` zero also came out +0 under D3D, so a zero now takes the integer-built path).
- **FIX (NaN): WebGPU / WebGL Dekker and Ozaki loaded a double within half an f32 ulp of 2^128 as (Inf, -Inf)**, NaN in
  everything after: the renormalising sum overflowed. Such a double keeps its components unrenormalised now (and the
  Dekker store keeps the low part), so `(float)` gives float.MaxValue or infinity as .NET does.
- **FIX (wrong rounding): WebGPU / WebGL Ozaki `(float)someDouble` summed the four components left to right**, so a
  double just past an f32 midpoint (by less than 2^-29 relative) tied to even the wrong way (1 in 7 of the cases near a
  midpoint, in simulation). Now x + y is rounded with its exact remainder, and on a tie the components below decide.
- **DOCS:** `F64EmulationMode.Dekker` / `Ozaki` state their range: f32's exponent range (above it 2^128 - 2^103), and
  on GPUs that flush f32 subnormals (D3D) the low components stop at 2^-126. `Ieee` holds every double.
- Test `DoubleToSingle_RoundsToNearest_AcrossTheFloatRange` (every backend; WebGPU / WebGL in each f64 mode).
- PlaywrightMultiTest honors a test's declared `data-test-timeout` (`ProjectTest.DeclaredTimeoutMs`).
- Tests: the two new tests on every lane (WebGPU / WebGL in Dekker, Ozaki and Ieee), each fix red-checked by disabling
  it; regression filter Double / F64 / Float64 / Ozaki / Dekker / LowPrecisionFromDouble 503 tests, 477 passed, 0 failed.

## 5.4.33 (forks 2.4.32) - 2026-11-15 - low-precision values round like .NET: conversions into bf16 / FP8 / FP4 and every Half / bf16 / FP8 / FP4 arithmetic result

Release sweep (full default, code 91cd8e9 = 5.4.33-local.1): 9,331 cases, 8,592 passed, 1 failed, 738 skipped, 68 min. The
failure, `CudaTests.Tests_MemoryPressure_ReclaimsIdleMemoryBeforeAllocating` ("free device memory fell to 0 MiB" while the
browser lanes shared the GPU), passed alone right after and in the 5.4.32 sweep.

Gates on 5.4.33-local.1: SpawnDev.ILGPU.ML full sweep 7,705 passed, no outcome, tolerance or timing change vs ML 5.8.17
on 5.4.31 (2 failures were fixture folders missing from the test worktree; 17/17 on rerun); SpawnDev.Codecs CUDA /
OpenCL 567/0, WebGPU 1,218/0, Wasm encoders 58/0, WGSL size budget unchanged.

- **FIX (silent wrong results): a conversion into bf16, FP8 E4M3, FP8 E5M2 or FP4 E2M1 was the identity on CUDA, OpenCL,
  WebGPU, WebGL and Wasm.** These types live in an f32 register on those backends and were rounded only at a store to a
  buffer of the type, so `(float)(BFloat16)x` returned `x`. Found by SpawnDev.ILGPU.ML (Tuvok): an exact bf16 hi + lo split
  of FLUX.1 Krea's fp16 biases got lo = 0 (the Half twin was fixed in 5.4.32). Each conversion now encodes and decodes
  with the same helpers the loads and stores use; a double source is first demoted with round-to-odd. WebGL's FP8 / FP4
  decoders also lost the sign of a decoded -0 through ANGLE / FXC (fixed with an opaque zero). Test:
  `LowPrecisionRoundTrip_FloatToTypeToFloat_RoundsAsHost` (8,192 values per type, bit-exact against the host).
- **FIX (silent wrong results): Half / bf16 / FP8 / FP4 arithmetic results were not rounded to the type.** The managed
  operators compute `(T)((float)a op (float)b)`; a backend that holds the type in an f32 kept the f32-exact result until a
  store. Of 4,096 random operand pairs, Half + - * / differed from .NET on 3,344 / 3,362 / 4,085 / 4,077 (OpenCL without
  `cl_khr_fp16`, WebGL, Wasm) and bf16 on 3,339 / 3,317 / 3,985 / 3,996 (CUDA, OpenCL, WebGL, Wasm). Every arithmetic or
  call result of such a type is now rounded in place (`RoundLowPrecisionResult` in the PTX, OpenCL, WGSL, GLSL and Wasm
  generators). Native f16 (CUDA, OpenCL with `cl_khr_fp16`, WebGPU with `shader-f16`) already rounds per operation.
  - WebGPU, emulated Half (no `shader-f16`): `(Half)x` was also the identity there; now rounded (1,139 to 1,362 of 4,096
    results were 1 ulp off).
  - WebGPU, native f16: division is not correctly rounded in WGSL (1,160 of 4,096 quotients 1 ulp off). It is now computed
    as `f16(_f32_div_rn(f32(a), f32(b)))`, which equals .NET (division in float, then one rounding to f16, is exact
    rounding because 24 >= 2 * 11 + 2). `MathMode.Fast` keeps the native division.
  - Test: `LowPrecisionArithmetic_HalfAndBFloat16_RoundEachResult` (all lanes, WebGL included: the stores are positional)
    and `..._WebGPUEmulatedF16`. Red-checks: every backend failed it before its fix, and disabling the GLSL and Wasm hooks
    brings back the counts above. Filtered all-lane run of every Half / bf16 / FP8 / FP4 / precision / rounding / division
    test: 1,078 passed, 0 failed, 63 skipped.
- **OpenCL: a kernel that fails to compile now carries the driver's build log in the `CLException` message.** It went
  only to a `Trace` listener, so the exception said `CL_BUILD_PROGRAM_FAILURE` and nothing else.
- KernelDump also writes the WebGPU baseline profile (`.baseline.wgsl`: emulated f16, no subgroups) for offline `naga`
  checks.

## 5.4.32 (forks 2.4.31) - 2026-11-14 - silent wrong-result fixes (fp32 division / sqrt on OpenCL, WebGPU, WebGL; float -> Half on OpenCL, Wasm, WebGL; WebGPU irreducible control flow); Wasm structured control flow; Velocity host-path speed

Release sweep (full default, code 889d890): 9,301 cases, 8,571 passed, 0 failed, 730 skipped, 56 min (RTX 4070, Chrome).
Verified outside this repo: SpawnDev.ILGPU.ML (Tuvok) on 5.4.32-local.1 / .2: Wasm lane 1,094 / 0 with structured control
flow on and off (counter-proven), fp32 -> fp16 hi + lo split bit-exact on all seven lanes; SpawnDev.Codecs (Geordi) on
local.1 - .3: CUDA / OpenCL / WebGPU / Wasm / CPU / Velocity gates green, encoded bytes identical, VP9 Velocity 512x512
inter frame ~785 -> 252-259 ms, key ~170 -> 103-122 ms, CUDA unchanged, CPU accelerator key frame +4%.


- **PERF (Wasm): a function without barriers is emitted with wasm's own `block` / `loop` / `if` and direct `br`.**
  Until now every multi-block function went through a `loop` + `br_table` state machine over all of its blocks
  (needed only by a kernel that yields at a barrier), and the cost of a branch grew with the function's size:
  one thread, a loop of xorshift steps each followed by a data-dependent branch, ns per step for 12 / 120 / 960
  steps: desktop CPU accelerator 1.65 / 1.73 / 2.32, Wasm 2.66 / 3.85 / 22.76. New file
  `Wasm/Backend/WasmStructuredControlFlow.cs` (N. Ramsey, "Beyond Relooper", ICFP 2022, iterative, on the
  dominator tree). It applies to functions with no barrier-like value, no phase mode and a reducible graph; the
  rest keep the state machine. Switch: `WasmBackend.StructuredControlFlow` (default true); diagnostic
  `WasmBackend.StructuredFunctionCount`; PMT: `PMT_WASM_SCF=off` runs a sweep with it off.
  - Offline: all 802 test-suite kernels compile both ways and pass `wasm-validate` (298 use structured control
    flow). Wasm lane, back to back on an idle machine: off 467 s, on 456 s, 925 passed / 0 failed both times.
  - Tests: `BackendTestBase.StructuredControlFlow_*` (10 branchy kernels against the same C# on the host, every
    backend: if / else chains, nested loops with continue / break / break out of both, do-while, a switch in a
    loop, values swapped through phis, a kernel return in a loop, a multi-block helper with a result, a long
    branch chain, an irreducible goto graph, a struct store between blocks) and
    `WasmTests.StructuredControlFlow_OnAndOff_MatchHostAndTakeTheirPath` (each kernel with the path on and off;
    fails if the expected path was not taken). Red-checks: swapping the `if` arms and dropping the phi copies of
    back edges both fail them.
  - Also in the state machine: the block map counted a state for a struct store to global memory (a disabled
    yield) that the emitter never creates, so a block after such a store would have been one state off. No suite
    kernel reaches it (struct stores are split into field stores first); the count is gone.
- **FIX (WebGPU, silent wrong results): a kernel with irreducible control flow (two entries into one loop, a
  `goto` into a cycle) lost the code after that region**: no result was stored, every thread read 0
  (`StructuredControlFlow_IrreducibleGoto_MatchesHost`). Such a kernel is now a state machine
  (`loop { switch (current_block) }`, entry block at function scope); with barriers it throws a
  `NotSupportedException` naming the kernel instead. No other suite kernel takes that path.
- **FIX (OpenCL; silent wrong results): fp32 division and square root are correctly rounded, as .NET computes
  them.** OpenCL C allows 2.5 ulp for `/` and 3 ulp for sqrt unless a program is built with
  `-cl-fp32-correctly-rounded-divide-sqrt`, and drivers use that: AMD RX 590 gave 24f / 48 = 0.49999997, which put
  13,110 of 27,648 entries of SpawnDev.ILGPU.ML's nearest-upsample table on the wrong source row (FLUX.2 VAE decode
  0.27 relRMS wrong; found by Lore and Tuvok), and NVIDIA's OpenCL (RTX 4070) differed from .NET in 7,808 of 16,384
  quotients / roots of the new test. Programs are now built with that option when the device reports
  `CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT` (`CLDevice.SupportsCorrectlyRoundedDivideSqrt`; the RX 590 and the RTX 4070
  both do), except under `MathMode.Fast` (as on PTX, which already emits `div.rn` / `sqrt.rn`). Switch
  `CLAccelerator.CorrectlyRoundedFp32DivideSqrt` (default true).
  - Tests: `FloatDivision_AndSqrt_CorrectlyRounded_MatchHost` (every backend, bit-exact against .NET: integer ratios
    such as 24 / 48, random normal operands, sqrt, floor(i * a / b)) and
    `OpenCLTests.OpenCL_CorrectlyRoundedDivideSqrt_OnAndOff` (every OpenCL device; RTX 4070: 7,808 mismatches with the
    option off, 0 with it on; AMD RX 590, run by Lore at 5300733: 7,812 off, 0 on, both tests pass).
- **FIX (OpenCL without cl_khr_fp16, Wasm, WebGL; silent wrong results): a conversion to Half rounds to fp16.** With Half emulated
  in a `float`, the conversion was `(float)(float)x`: float -> Half -> float was the identity (RTX 4070: 8,711 of 8,716
  values of the in-register round trip came back unrounded; reported by Tuvok for SpawnDev.ILGPU.ML's exact fp16 hi + lo
  split; measured with the new test's kernel, also on a 5.4.31 build: 8,711 / 8,716 unrounded. ML's own split kernel
  rounded on 5.4.31 OpenCL (his first report did not reproduce on a clean build); why that kernel shape escaped is not
  known). The conversion now rounds through `vstore_half_rte` / `vload_half` (IEEE round to
  nearest even, core OpenCL; a double rounds once when the program has fp64). The Half bit-pattern helpers behind
  `Interop.FloatAsInt(Half)` (Half radix sort) use them too: the old encoder truncated and the old decoder flushed fp16
  subnormals to 0. Test: `HalfRoundTrip_FloatToHalfToFloat_RoundsAsDotNet` (every backend; bit-exact against .NET over
  normals, fp16 subnormals, exact ties, overflow; with the fix off OpenCL fails 8,711 / 8,716).
  - Wasm and WebGL had the same identity conversion (the same test failed 8,711 / 8,716 on both): Wasm now rounds
    through its IEEE f16 emitters (moved to `WasmCodeGenerator` so every function generator has them; a double source
    is demoted with round-to-odd, so the fp16 rounding is the single one), WebGL through `_f16_to_f32(_f32_to_f16(..))`.
    WebGPU already rounded. ML's own split kernels (`Sd_HiLoSplit_RoundsOnEveryBackend`, 3 x 4,096 values, bit-exact
    against System.Half): 5.4.31 red on Wasm and WebGL (4,095 of 4,096 low halves wrong, worst relative error 4.7e-4),
    5.4.32 green on all seven lanes (worst 1.19e-7).
  - Known, not changed here: double -> Half rounds twice on the CPU accelerator / host (`ILGPU.Half`'s operator is
    `(Half)(float)d`) and on WebGL / WebGPU emulated f64, once on CUDA / OpenCL / Wasm (as `System.Half`). Rare (a
    double within float precision of an fp16 midpoint); the managed operator should round once.
- **FIX (WebGPU, WebGL; silent wrong results): fp32 division and square root are correctly rounded, as .NET.**
  WGSL and GLSL ES allow 2.5 ulp for f32 `/` (and sqrt is no better), and D3D uses it: on an RTX 4070 4,529 of 16,384
  quotients and 3,060 roots of `FloatDivision_AndSqrt_CorrectlyRounded_MatchHost` differed from .NET (3 / 1920 one ulp
  high), the same class of error as the OpenCL fix above. There is no compiler option in the browser, so the emitters
  call `_f32_div_rn` / `_f32_sqrt_rn` (WGSLEmulationLibrary / GLSLEmulationLibrary `F32CorrectlyRoundedFunctions`):
  exact u32 arithmetic on the bit patterns (long division of the significands in 8-bit chunks, restoring integer
  square root, round to nearest even, subnormals, zeros, infinities and NaN as IEEE). Checked offline against numpy
  float32 on 300,000 random divisions and 300,000 roots (subnormals included): 0 differences; the test passes on
  WebGPU, WebGPU without subgroups and WebGL. `MathMode.Fast` keeps the hardware `/` and `sqrt()`. Cost: a division
  is now three u32 divisions and some integer work. Wasm (`f32.div` / `f32.sqrt`) was already exact.
  - Known, not changed here: an f32 `%` on WebGPU / WebGL is still `a - b * trunc(a / b)`, not the exact fmod .NET
    computes.
- **PERF (Velocity host path, CPU accelerator): ArrayView's element accessors are optimized from the first call.**
  Velocity runs small launches (up to `HostLaunchMaxThreads`) and adaptively chosen wide ones through the IL backend,
  which calls the kernel's own method. The runtime compiles it at tier 0 first, and in a large kernel ArrayView's
  indexers (and `LoadEffectiveAddress`) were tier-0 CALLS (the JIT stops inlining in a big body). They are now
  `AggressiveOptimization | AggressiveInlining` (still inlined into small kernels). One-thread branch-cost probe, ns per
  step for loop bodies of 12 / 120 / 960 steps: 1.65 / 7.9 / 13 before, 1.69 / 2.17 / 3.88 now. SpawnDev.Codecs VP9
  (Geordi, quiet machine, same commit): Velocity 512x512 inter frame 787 -> 245 ms, key frame -30..38%, decode parse
  ~20% faster; CPU accelerator encode +5% (key frame 71 -> 74 ms; accessors opted out of tier-1 PGO), decode faster.
  - Opt-in, OFF by default: `VelocityAccelerator.OptimizedHostKernels` runs a copy of a static kernel method in a
    `DynamicMethod` (new `OptimizedMethodCopy`: compiled fully optimized at once, every metadata token re-issued through
    `DynamicILInfo` in the method's generic context; an instance method, exception handling or `calli` keeps the
    original). It reaches 2.28 ns at 960 steps in the probe, but the JIT does not inline callees into the copy: Codecs'
    `Vp9MotionSearchKernels.RefineKernel` (8-tap convolve helpers) ran its refine stage at 690 ms per frame with the copy,
    94 ms without (JIT summary: without the copy the callees stay tier-0 stubs because the kernel's tier-1 / OSR code
    inlines them; with it they become standalone tier-1 methods, called for real). Diagnostic `OptimizedHostKernelCount`.
  - Test: `VelocityTests.HostLaunch_RunsAnOptimizedCopyOfTheKernel_SameResults` (asserts the switch is off by default;
    with it on, generic kernels over int / double and a switch with a return in a loop are copied and give the host's
    results; off: no copy, same results). Red-check: copies disabled -> fails.
- **FIX (Velocity): a `switch` with a case that leaves its loop (a return, a `goto` out) threw** in
  `VelocityBlockScheduling` ("Skip this case for now"), and the message itself failed to format (a
  `FormatException` hid it). New `VelocityLowerLoopSwitches` turns such a switch into a chain of `if` branches, one
  per distinct target, before the scheduling passes (`StructuredControlFlow_SwitchInLoop_MatchesHost`).
## 5.4.31 (forks 2.4.30) - 2026-11-13 - two silent wrong-result fixes (unsigned division by a power of two on every compiled backend; signed overflow on OpenCL); CUDA: division by a constant power of two as shifts

Release sweep (full default, code 8c5ec9e): 9,156 cases, 8,428 passed, 0 failed, 728 skipped, 53 min (RTX 4070, Chrome).
Verified outside this repo on 5.4.31-local.1: SpawnDev.Codecs 4ddefa44 (AV1, VP9 and VP8 encoder families, file
encoder) CUDA 217 / 0, OpenCL 217 / 0, Velocity 217 / 0, encoded bytes identical to 5.4.30; AV1 keyframe encode
832x480 on CUDA 6.31 -> 6.15 ms (the tile kernel's PTX has 45 `div` / `rem` instead of 96), on OpenCL 5.09 -> 5.12 ms
(the wrap-around fix costs nothing measurable there).

- **FIX (CUDA, OpenCL, Velocity, WebGPU, WebGL, Wasm; silent wrong results): an unsigned division by a constant
  power of two is a LOGICAL shift.** The IR rewrites `x / 2^k` of an unsigned `x` to a shift, and the shift it
  created did not carry the unsigned flag: it was an arithmetic shift, which fills with the sign bit. Every
  dividend with its top bit set came out wrong: `4294967295u / 2u` gave 4294967295 (2147483647 is right), and the
  same for `ulong`. The CPU accelerator was not affected (it runs the kernel's IL). One line in
  `ILGPU/Static/BinaryMathOperations.xml` (the shift now gets the operation's flags).
  - Tests (every backend, host oracle): `DivisionByConstant_Int32_MatchesHost`, `DivisionByConstant_Int64_MatchesHost`:
    signed and unsigned division and remainder by constants (powers of two up to 2^30 / 2^62 / 2^63, their
    negatives, and 3, 7, 10, 1000 as controls) over 96 / 64 values around every boundary. With the fix switched
    off they fail on all nine compiled lanes and pass on the CPU accelerator; 22 / 0 with it.
- **PERF (CUDA): a signed or unsigned division or remainder by a constant power of two (or its negative) is shifts
  and masks.** The assembler behind PTX does not reduce `div.s32 r, a, 16`: it is a real division. Measured with
  `int-op-cost` (RTX 4070, 1,048,576 threads x 2,000 iterations of a small generator loop): the loop alone 0.63 ms,
  with `x / 16` 3.95 ms before and 1.03 ms now (`x >> 4`: 0.75 ms). `.NET` results exactly: the quotient rounds toward
  zero, the remainder has the sign of the dividend. Switch: `PTXCodeGenerator.ReduceDivisionByPowerOfTwo` (default
  true). Divisors that are not powers of two are still divisions (3.95 ms for `x / 7`; NVIDIA's OpenCL compiler
  does that one in 1.46 ms): open.
  - The same tests check the PTX on CUDA: no `div` / `rem` left for powers of two, the division kept for `x / 7`,
    and 4 `div` + 5 `rem` back with the switch off.

- **FIX (OpenCL, silent wrong results): signed `+`, `-`, `*`, `<<` and unary `-` wrap around.** The backend emitted
  them as signed `int` / `long` operations, and in OpenCL C (as in C) signed overflow is undefined: a compiler may
  assume it never happens. NVIDIA's did. `x = (x * 1664525 + 1013904223) & 0x7FFFFFFF` lost its mask (a product and
  a sum of non-negative values "cannot" be negative), `(x + y) < x` became `y < 0`. A kernel that relies on
  wrap-around (hashes, random generators, checksums, fixed-point code) could return other values on OpenCL than on
  CUDA, the CPU and the browser backends, with no error. The operations are now computed in the unsigned type of
  the same width, where wrap-around is defined, and converted back (`(int)((uint)a * (uint)b)`); 8 and 16 bit types,
  unsigned ones included, go through `uint` because C promotes them to `int` first.
  - Found with the new DemoConsole probe `int-op-cost` (the cost of integer operations in a kernel loop): its
    checksums on OpenCL differed from CUDA's and from a host computation in 7 of 9 variants (every variant that
    masks the generator's value).
  - Tests (every backend, host oracle): `IntegerWraparound_Int32_MatchesHost`, `IntegerWraparound_Int64_MatchesHost`
    (64 x 64 and 40 x 40 value pairs through 12 expressions each, among them `(x + 1) > x`, `(x + y) < x`,
    `(x * 2) / 2`, `-x` at the minimum, a shift into the sign bit, and the masked generator loop). Before the fix
    both failed on OpenCL only (`(x + y) < x with x = 1, y = 2147483647: 0, expected 1`).

## 5.4.30 (forks 2.4.29) - 2026-11-12 - WebGPU / WebGL: 64-bit index arithmetic computed in 32 bits; WebGPU on NVIDIA: submit after a kernel with large function-scope arrays (workaround, issue #10)

Verified outside this repo on 5.4.30-local.2: SpawnDev.Codecs 4affcf4 (Geordi, RTX 4070) WebGPU lane 1,194 passed, 0
failed, 2 skipped; WebGL lane 405 passed, 0 failed, 1 skipped; the 282 VP9 WebGPU tests took 1,243.3 s on 5.4.30-local.1
and 1,106.1 s on local.2 (11.0% less, same machine and day, nothing else running). On 5.4.30-local.1: the original VP9
parse kernel (1,656 ints of function-scope arrays) passes with the NVIDIA flush and loses the device with it switched off.
Release sweep (full default, code 29f2ea9): 9,116 cases, 8,388 passed, 0 failed, 728 skipped, 54 min (RTX 4070, Chrome).

- **PERF (WebGPU, WebGL; shader size, compile time, speed): 64-bit integer arithmetic whose low 32 bits are all that is
  read is computed in 32 bits.** Both backends emulate 64-bit integers (a library function per operation, which the
  D3D shader compiler inlines), and both index views with 32 bits. `view[(long)i * stride + offset]`, a sub-view offset
  and `(int)` / `(short)` / `(byte)` casts of `long` arithmetic paid an emulated add / multiply per operation for bits
  that were then dropped. New IR pass `NarrowLowWordArithmetic` (forks): a 64-bit add, subtract, multiply, and / or /
  xor, negate, not or constant left shift EVERY reader of which reads the low word (directly, or through other such
  values, phis and selects) is computed on the low words of its operands; results are identical. A value with a
  full-width reader (a comparison, a right shift, a division, a store) is untouched.
  - Switches (default true): `WebGPUBackend.NarrowInt64LowWordArithmetic`, `WebGLBackend.NarrowInt64LowWordArithmetic`.
  - `kernel-dump --no-narrow` (DemoConsole) dumps a kernel without it.
- **PERF (WebGPU, WebGL): the emulated signed 64-bit multiply is one unsigned multiply.** `i64_mul` negated both
  operands and the result around `u64_mul` (three `i64_neg`, each an `i64_add`); the low 64 bits of a product do not
  depend on the signs. 63 lines per call after inlining, now 22.
- **PERF (WebGPU, WebGL): a 64-bit product of two widened 32-bit values is a 32 x 32 -> 64 multiply.** When both
  operands of a `long` multiply are an `int` (or `uint`) converted to 64 bits, or a constant in that range - the
  `(long)x * cosine` of fixed-point transforms - the generators emit `i64_mul_i32` / `u64_mul_u32` (four 16-bit partial
  products; the general multiply adds the two cross products of the high words).
- Measured offline (no GPU; `ShaderCompiler.Generate`, WebGPU baseline profile; fully inlined line count = what the D3D
  compiler sees), all 568 kernels of SpawnDev.Codecs c7d83bd, every one naga-valid before and after: 1,827,417 ->
  1,342,153 lines in total (the two multiply changes alone, narrowing off: 1,605,707). AV1 encode step 77,268 ->
  43,141, VP8 encode wavefront 66,785 -> 28,894, SILK output 62,937 -> 32,355, VP9 encode wavefront 55,606 -> 26,819,
  AV1 decode step 42,104 -> 24,560. One kernel grew (Deflate emit, 1,686 -> 1,709). The 652 suite kernels: 214,611 ->
  206,131, all naga-valid.
  - Tests (all backends, host oracle): `LowWordNarrowing_ViewIndexArithmetic_MatchesHost` (intermediates far outside 32
    bits that cancel, a loop-carried and a selected 64-bit index, a sub-view offset; on WebGPU also: no emulated
    add / subtract / multiply left in the kernel, and at least 10 with the switch off) and
    `LowWordNarrowing_CastsAndFullWidthReaders_MatchHost` (casts of results that do not fit 32 bits, shifts by 31 / 32 /
    40 and by a run-time count, values read in both their low word and all 64 bits, signed products of every sign
    combination read in their high bits, products of widened 32-bit operands: both signs, constants down to
    int.MinValue, unsigned operands above 2^31).

- **WORKAROUND (WebGPU, NVIDIA only): the batch is submitted right after a kernel whose function-scope arrays exceed
  4096 bytes per thread.** On an NVIDIA RTX 4070 (Chrome, Edge, Chrome Canary; D3D12), a kernel holding more than 6608
  bytes of such arrays per thread, followed by ANY other dispatch in the same submit, leaves the device to die later, on
  the next large kernel, with `DXGI_ERROR_DEVICE_HUNG`; a submit right after that kernel prevents it. RTX 2060, GeForce
  940MX, RX 590, Intel HD 620 and Firefox (wgpu) on the 4070 are not affected. Reported upstream as
  https://issues.chromium.org/issues/585125915, tracked in https://github.com/LostBeard/SpawnDev.ILGPU/issues/10, public
  test page https://lostbeard.github.io/webgpu-device-hung-test/. The workaround will be removed when upstream is fixed.
  - `WebGPUBackend.NvidiaLargeFunctionArrayFlush` (default true) and `NvidiaLargeFunctionArrayFlushBytes` (default 4096; the
    measured edge is 6608, the margin covers NVIDIA GPUs not tested).
  - The measure comes from the finished WGSL (`WgslFunctionArrays.EstimateBytes`, exposed as
    `WebGPUCompiledKernel.FunctionArrayBytes`): `function` and `private` arrays, an upper bound, so it also holds for
    kernels rebuilt from the shader artifact cache.
  - `WebGPUAccelerator.IsNvidiaAdapter` (the device's `adapterInfo.vendor`, else the adapter's), `StreamSubmitCount` and
    `LargeFunctionArrayFlushCount` (diagnostics).
  - A captured dispatch plan keeps the boundary: the dispatch record's 7th slot marks "submit after", and `replay` /
    `replayTimed` end the command buffer there (`WebGPUDispatchPlan.SubmitBoundaryCount`).
  - Tests: `LargeFunctionArray_ThenFollowUp_MatchesOracle` (all backends), `LargeFunctionArray_NvidiaFlush_SubmitsRightAfterKernel`
    and `LargeFunctionArray_DispatchPlan_KeepsSubmitBoundary` (WebGPU: one submit right after the kernel on NVIDIA, none
    with the switch off or under the threshold), `WgslFunctionArrays_Measure`. Red-check (hook disabled): both WebGPU
    guards fail ("workaround flushes 0", "plan has 0 submit boundaries, expected 1").
- **FIX (packaging): the release notes on the nuget.org listing name the version that ships.** The package's
  `PackageReleaseNotes` read "v5.4.16" on 5.4.17 through 5.4.29 (nothing checked it; found while verifying the 5.4.30
  nupkg before the push). New `Directory.Build.targets`: build error `SDPKG001` when notes that start with a version
  name a different one than `<Version>` (prerelease suffix ignored). Red-check: the target with `Version=9.9.9` fails
  with SDPKG001; the real version passes. No code change against the sweep's commit.

## 5.4.29 (forks 2.4.28) - 2026-11-12 - (byte)(int)f and similar conversion chains keep the int's low bits (were saturated on CUDA)

Verified outside this repo on 5.4.29-local.1: SpawnDev.Codecs (Geordi) CUDA repro gives 254 for 254.9 (was 127), and its
float RGB -> RGBA8 frames-to-video helper on CUDA now matches Velocity / CPU exactly (worst 30.0 dB, identical file sizes).
Release sweep (full default, code 2a7b206): 9,056 cases, 8,344 passed, 0 failed, 712 skipped, 54 min (RTX 4070, Chrome).

- **FIX (forks, IR; seen on CUDA): `(byte)(int)f` and the like keep the low bits of the INT, not a saturated float.** When a
  conversion is built from another conversion, an integer narrowing of an integer narrowing is folded into one. The float
  types sort after the integers in `BasicValueType`, so a float SOURCE matched that case too: `(byte)(int)f` became one
  float-to-8-bit conversion, which PTX implements as saturating, so every value >= 128 came out 127 on CUDA
  (SpawnDev.Codecs' float RGB -> RGBA8 kernel: 13.8 dB on CUDA against 30 dB elsewhere; Geordi 2026-11-12), and
  `(int)(long)d` became one double-to-int conversion, wrong beyond the int range. The fold now never goes through a float.
  `FloatToNarrowInt_ThroughInt_KeepsTheLowBits` (all backends): (byte) / (sbyte) / (short) / (ushort) of (int)f and
  (int)(long)d against C#; passes on CUDA, OpenCL, CPU, Velocity, Velocity Vector256 and the 6 browser lanes. Red-check
  (fold restored): CUDA fails with "(sbyte)(int)128.2: got 127, expected -128" (the CPU accelerator runs the IL itself).

## 5.4.28 (forks 2.4.27) - 2026-11-11 - Velocity (Vector256 / 512): consecutive and shared-element loads as one access (matmul ~21% faster); WebGPU: preloaded byte kernels survive a GC; Accelerator.LoadedKernelCount

Verified outside this repo on 5.4.28-local.1: SpawnDev.Codecs (Geordi) full WebGPU lane 1,188 passed, 0 failed, its
warm-up guard (built on loads) passes. Release sweep (full default, code 00557dc): 9,046 cases, 8,334 passed, 0 failed, 712 skipped, 53 min (RTX 4070,
Chrome). Two earlier sweeps of this release were red and found the four fixes below the PERF entry (the WebGPU in-kernel
view length, its scalar-slot drift for kernels with by-value struct parameters, the Wasm IntLength local; and SpawnDev.ILGPU.ML's
sweep found the DelegateSpecialization launcher cache).

- **FIX (WebGPU): a kernel with a by-value struct parameter reads its later scalar slots from the right place.** The
  generator reserves each parameter's scalar slots (view offsets, view counts) BEFORE it writes the kernel body, and the
  header that the host packs from assigns them again after. The reservation skipped by-value struct parameters (bound as
  buffers, which the header gives an offset slot), so every later slot of the body was off by one per struct: in
  `Autolykos2.MineKernel` (`header`, `target` are structs) the winningCount offset and the winningNonces length were read
  from other parameters' slots. While those slots only held zero offsets nothing showed; with the length fix below the
  length read 0 and `Autolykos2_Mine_SmallN_FindsKnownHits` lost its hit on both WebGPU lanes (the second 5.4.28 sweep).
  The reservation now covers every parameter with its own binding, and the header THROWS if a slot it assigns differs
  from the reserved one ("WGSL scalar slots drifted"), so a mismatch can no longer be silent.
- **FIX (Wasm): `IntLength` of a view in a SIMD-emitted kernel compiles.** `IntLength` is an Int32 view-length node, but
  its local was always i64; the scalar code coerces by the local's type, the SIMD emitter types by the IR and splatted the
  i64 local with `i32x4.splat` (an invalid module: `o[i] = v.IntLength` of an `ArrayView<long>`, found by the new
  `SubViewLength_*` test). The local now takes the node's width; and the SIMD emitter falls back to scalar for a uniform
  64-bit value (it has no 4-lane splat for one).
- **FIX (forks): a `DelegateSpecialization` kernel launches through ITS accelerator's launcher.** The router cached the
  typed launcher of each specialized kernel in a static dictionary keyed by `accelerator.GetHashCode()`; object hash codes
  are not unique, so a new accelerator whose hash matched a disposed one's got the disposed one's launcher and failed
  ("Creating compute shader 'Kernel_BroadcastBinaryKernel_Specialized': this WebGPU accelerator has been disposed",
  SpawnDev.ILGPU.ML's `Vad_Reset_ReproducesTheStreamExactly` on WebGPU, only in suite order; Tuvok 2026-11-11). Now a
  `ConditionalWeakTable` keyed by the accelerator object, so an accelerator's launchers also go when it is collected.
  A hash collision cannot be forced in a test; the existing DelegateSpecialization tests run on every backend, and ML's
  suite (which hit it) re-runs on 5.4.28. (Found on the way: the unused `DelegateSpecializationHelper` caches a kernel by
  method pair with no accelerator in the key; it has no callers.)
- **FIX (WebGPU): `view.Length` / `IntLength` read inside a kernel is the view's own length for a host SubView at any
  offset.** WebGPU binds a storage buffer from the 256-byte boundary below the view (the binding offset alignment) and
  sizes the binding to include that padding; the kernel took a view parameter's length from `arrayLength()` of the
  binding, so a view not starting on a 256-byte boundary read its length too large by the padding (an `ArrayView<int>`
  SubView at element 1: 1,001 for 1,000). Indexing was right (the element offset is added at every access), so only
  kernels that read the length were affected: e.g. `o[(i * 7) % o.IntLength]` wrote the wrong elements. Found by the new
  `ContiguousAccess_ScatterAndGather_MatchHost` in the first 5.4.28 release sweep (both WebGPU lanes failed). The true
  element count, which the host already computed, now goes to the kernel in a scalar slot for every view whose length
  the kernel reads (direct view parameters, any element type; and every `ArrayView1D` view field), where before only
  packed-4-bit, sub-word and packed-struct views had one. `SubViewLength_HostSubViewAtAnyOffset_ReadsItsOwnLength` (all
  backends): `ArrayView<int>` / `<long>` / `<float>` and `ArrayView1D<int>` SubViews at offsets 0, 1, 3, 31, 32, 33, 63,
  64, 65 (64 ints = 256 bytes) and several lengths; passes on the 4 WebGPU lanes, and
  `ContiguousAccess_ScatterAndGather_MatchHost` passes there now. Red-check (the generator change reverted): both browser
  WebGPU lanes fail, and the FIRST failure was a second form of the same bug: `ArrayView<long>.SubView(0, 1)` read length
  2. 64-bit elements are emulated as two u32 words on WebGPU and `arrayLength()` counted words, so a 64-bit view's
  in-kernel Length was doubled at ANY offset; the true-count slot fixes that too.

- **PERF (forks, Velocity, Vector256 / Vector512): a warp's loads and stores of consecutive elements are one vector
  access; a warp's loads of one shared element are one scalar load.** Velocity loaded and stored every lane separately
  (a masked scalar access per lane). Now a 4- or 8-byte load or store whose lanes are all active and address consecutive
  elements (the thread-indexed `view[i]`) is one `VectorN.Load` / `Store`, and a load whose lanes are all active and read
  the same element (a uniform index, e.g. a matrix row value the warp shares) is one scalar load broadcast to the warp;
  any other warp takes the per-lane path, so results are unchanged. Only for warps of 8+ lanes: on Vector128's 4 lanes the
  per-lane path is cheap and the checks did not pay off. MEASURED (RTX 4070 desktop, 12 logical, quiet, interleaved x3,
  median of 9, identical checksums) on Vector256: matmul 256 0.79x, random gather 0.74x, fma (3 loads + store) 0.87x,
  long copy, heavy-math and strided kernels unchanged. Without the broadcast case (an earlier version) matmul was ~16%
  slower: its broadcast loads paid a failing contiguity check. Tests `ContiguousAccess_*` (all backends): Int32 / Int64
  partial last warps and views at odd elements with guard elements around them, divergent lanes not written, scatter /
  gather, broadcast loads with divergent stores. Red-checks (run while Vector128 still had the fast paths): the all-lanes-active
  check dropped -> 6 failures on Velocity and Velocity Vector256 (partial warps, divergent lanes); a wrong broadcast value
  -> the broadcast test fails on both.

- **FIX (WebGPU): the byte copy / fill kernels preloaded at accelerator creation are held, so a GC no longer drops
  them.** An unaligned byte `MemSet` / copy runs a small kernel; `WebGPUAccelerator.CreateAsync` precompiles both so the
  synchronous call never compiles on the page thread (5.4.x, Codecs' sync-compile guard). The precompile only put them in
  the accelerator's compiled-kernel cache, which holds weak references, and the launchers were stored at the first use:
  a GC in between dropped them, and that first unaligned MemSet loaded a kernel again (a shader-artifact cache hit, or a
  synchronous compile with that cache off). Found by SpawnDev.Codecs' warm-up guard on the new `LoadedKernelCount`
  (WebP lossy `EncodeAsync` loaded 1 kernel after its warm-up and a GC.Collect, Geordi 2026-11-11). The preload now also
  loads and holds both launchers for the accelerator's lifetime. `WebGPU_PreloadedByteKernels_SurviveGC`: a fresh
  accelerator, GC.Collect, an unaligned MemSet and an unaligned copy load no kernel and give the right bytes. Passes on
  the 4 WebGPU lanes; red-check (launchers not held): both browser WebGPU lanes fail with "an unaligned MemSet / copy
  after a GC loaded 2 kernel(s)".
- **NEW (forks): `Accelerator.LoadedKernelCount` (and `Backend.LoadedKernelCount`).** The kernels an accelerator loaded that
  its own kernel cache did not hold: compiled, OR rebuilt from SpawnDev.ILGPU's process-wide shader-artifact cache
  (WebGPU / WebGL / Wasm), which another accelerator in the page may have filled. `CompiledKernelCount` does not move on
  such an artifact hit (by design: it tells a compile from a hit), so a check such as "the warm-up loads every kernel and
  the work after it loads none" built on it passed or failed depending on what ran earlier in the process (SpawnDev.Codecs'
  FLAC warm-up guard on a fresh WebGPU accelerator counted +0 after an earlier FLAC test, Geordi 2026-11-11). Counted in the
  two public `Backend.Compile` entry points (the accelerator's kernel load and the specialization cache), which never call
  each other. `LoadedKernelCount_CountsLoadsIncludingArtifactHits` (all backends): a new kernel +1, a reload +0, after
  `ClearCache` +1 again with `CompiledKernelCount` moving no more than it. Red-check: the load-path increment removed ->
  "LoadedKernelCount +0, expected +1".

## 5.4.27 (forks 2.4.26) - 2026-11-11 - Velocity: barrier kernels pick their team count per kernel (VP9 loop filter -21%, full VP9 vector set 1,456 -> 987 s); CUDA: dynamic shared memory above 48 KB a block

Verified outside this repo on 5.4.27-local.1 / local.2: SpawnDev.Codecs (Geordi) VP9 stage table and full Velocity
EveryFrame (below); SpawnDev.ILGPU.ML (Tuvok) on local.2: its int8 GEMM V2 launched with 96 KB of dynamic shared memory
(sized from `MaxSharedMemoryPerGroupOptIn`) and computed the right results (it failed at launch before).
Release sweep (full default, code cca86b9): 8,986 cases, 8,282 passed, 0 failed, 704 skipped, 54 min (RTX 4070, Chrome).

- **PERF (forks, Velocity): barrier kernels use idle processors when that is faster, chosen per kernel.** A group of
  more than one warp with barriers runs as a team of warp threads; teams that fit on the processors
  (`processors / warps`) can leave cores idle, e.g. groups of 8 warps on 12 processors run as one team with 4 cores
  idle. One more team oversubscribes slightly, and its waits then yield at once. That is faster when the work between
  barriers dominates and slower when barriers do (a barrier-bound microbenchmark at that shape: 2.25x slower), so each
  kernel measures both per launch shape: a warm-up launch per count, then 3 timed launches per count, alternating and
  normalized per group. It switches only on a 1.1x median margin and keeps its previous choice inside the margin;
  it measures again after 1,024 launches. Launch shapes are kept apart because a kernel launched with different group
  counts (VP9's loop filter: the luma plane, then the smaller chroma planes) has different work per group.
  `VelocityAccelerator.AdaptiveTeamCount` (default true), `TeamCountDecisions` (diagnostic).
  SpawnDev.Codecs VP9 decode (ab21440, ComfyUI 252 frames, bit-exact), loop filter ms/frame on Vector256: 84.1 ->
  64.7 / 66.6 (always-extra-team: 64.3); Vector128 unchanged (its groups already exceed the processors).
  velbarrier steady state unchanged: it keeps the fitting teams where the extra team loses.
  `VelocityTests.AdaptiveTeamCount_GroupsThatDoNotDivideTheProcessors_DecideAndKeepResults`: groups of
  (processors - 1) warps, the right results while measuring and after, one decision after 8 launches, none with the
  option off. Red-check: adaptive branch off -> "0 team-count decisions after 8 launches, expected 1".
  Gate (Geordi, Codecs master, ComfyUI, interleaved 5.4.26 / 5.4.27 / 5.4.27 / 5.4.26, bit-exact): Vector256 loop filter
  81.2 / 81.8 -> 64.2 / 63.9 ms/frame, reconstruction unchanged (noise), 9 decisions; Vector128, CPU accelerator and
  CUDA unchanged. Full Velocity EveryFrame on Vector256 (311 files, 5,000 frames == libvpx): 1,456 -> 987 s.
- **NEW (forks, CUDA): dynamic shared memory above 48 KB a block.** CUDA launches a kernel with more than 48 KB of
  shared memory in all only after `cuFuncSetAttribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES)`; ILGPU never
  set it, so `SharedMemoryConfig.RequestDynamic` above the default failed at launch with `CudaException: invalid
  argument`. A kernel is now opted in on its first launch that asks for more than it can use (once per new maximum; a
  plain compare on every other launch), up to the new `CudaDevice` / `CudaAccelerator.MaxSharedMemoryPerGroupOptIn`
  (`CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN`: 99 KB on Ada, 227 KB on Hopper; the default limit on a
  driver that does not report it). Static shared memory stays capped at 48 KB by PTX, so the large stage buffers of a
  tensor-core GEMM go in `SharedMemory.GetDynamic`. Asking for more than the device allows throws a
  `NotSupportedException` that names the limit. Requested by SpawnDev.ILGPU.ML (Tuvok) for int8 / f16 GEMMs (llama.cpp's
  MMQ uses ~100 KB a block). `CudaTests.DynamicSharedMemory_Above48KB_OptInAndLimit`: 32 KB, 64 KB, 96 KB, 56 KB and the
  device maximum, 16 KB static + 64 KB dynamic in one kernel, and over the limit. Red-check: the opt-in removed from
  the launch path -> `CudaException: invalid argument` at the 64 KB launch.

## 5.4.26 (forks 2.4.25) - 2026-11-11 - Velocity: wide launches of branchy kernels pick the faster path per kernel (VP9 reconstruction 5-7x faster)

Verified outside this repo on 5.4.26-local.1 (Geordi, SpawnDev.Codecs ab21440): VP9 stage table interleaved, no regression
on any lane (Velocity V256 recon 50.4 -> 9.3, V128 70.5 -> 10.3 ms/frame; CPU accelerator and CUDA unchanged), and
VelocityCodecsTests.Vp9Decode_EveryFrame_MatchesLibvpx on Vector256 bit-exact on all 311 files (1,456 s; the old
Velocity lane did not finish within 3,700 s), and on Vector128 (1,761 s).

- Release sweep (RTX 4070, all lanes, default exclusions, code = 80e075a): **8,984 cases, 8,280 passed, 704 skipped,
  0 failed, 48.7 min**. Earlier local build: 5.4.26-local.1 (forks 2.4.25-local.1).

- **PERF (forks, Velocity): wide launches of branchy kernels run up to 20x faster - each kernel picks its faster path.**
  A launch of a kernel without group synchronization or shared memory can run as Velocity's vectorized code or as the
  kernel's own IL on Velocity's internal host accelerator. Vectorized code wins on uniform arithmetic; the IL wins on
  branchy serial per-thread code, where lanes diverge and loads are per-lane gathers. Small launches (up to
  `HostLaunchMaxThreads`) already took the host; now every wider launch is measured per kernel: one warm-up launch per
  path, then 3 timed launches per path, alternating and normalized per thread. The host is chosen only when its median
  is 1.25x faster, and the choice is measured again after 1,024 wide launches (a shelved first attempt used one sample
  per path and picked wrong on noise). `VelocityAccelerator.AdaptiveHostLaunches` (default true; false keeps wide
  launches on Velocity), `VelocityKernel.WideLaunchesOnHost` (the choice, a diagnostic).
  The host accelerator now has one multiprocessor per logical processor (groups in parallel, the default CPU device's
  shape): it had ONE, so a wide launch on it used a single core. Small launches are unchanged within noise.
  SpawnDev.Codecs VP9 decode (Codecs ab21440, ComfyUI 252 frames, bit-exact to libvpx), reconstruction ms/frame:
  Vector256 51.2 -> 9.6, Vector128 217 -> 10.6 (the plain CPU accelerator: 5.0); loop filter (barrier kernel)
  unchanged. Found by profiling: 31% of Velocity's CPU there was barrier spinning, and the Vec256 helper calls were
  under 1%. `VelocityTests.AdaptiveHostLaunch_WideLaunchesChooseAPath_SameResults` checks the mechanics, not the winner,
  since that depends on the kernel and the machine: 8 measuring launches with 4 on the host, then the chosen path, the
  same results every launch, nothing on the host when the option is off. Red-check: with the adaptive branch off, "no
  path chosen after 8 wide launches".
## 5.4.25 (forks 2.4.24) - 2026-11-10 - WebGPU value helper with an early return in a loop no longer falls off the end; no stack overflow on self-reaching reference types

Verified outside this repo on 5.4.25-local.1: SpawnDev.Codecs WebGPU lazy-load guard with the BCn + VP9 warm-ups and the
BCn encode/decode work passed (fails on 5.4.24 with the BC7 missing-return error), VP9 WebGPU bit-exact (Geordi).

- Release sweep (RTX 4070, all lanes, default exclusions, code = 773ec6b): **8,983 cases, 8,279 passed, 704 skipped,
  0 failed, 48.6 min**. Earlier local build: 5.4.25-local.1 (forks 2.4.23).

- **FIXED (WebGPU): "missing return at end of function" for a value-returning helper with an early return inside a
  loop inside an if.** The structured walker ran a loop's exits (normal and returning) up to their common
  post-dominator. When one exit returns, that is the function's exit, past the merge of the if the loop sits in, so the
  if's merge, the rest of the function and the final `return` were emitted inside the loop's arm only. The other arm
  then stopped at the merge, already visited, and fell off the end of the WGSL function: the shader module failed to
  compile. In a void kernel the same walk was correct. Found by SpawnDev.Codecs' WebGPU lazy-load guard:
  `Bc7EncoderGpu.CellCompression` (`if (!one) { for (..) { ..; if (best == 0) return 0; } } if (p) {..} return best;`,
  Geordi). The exits now stop at the caller's merge, and a return-only exit emits its return in place. All 567
  SpawnDev.Codecs kernels and 804 SpawnDev.ILGPU.ML kernels: naga-valid; only the affected kernel's WGSL changed.
  `EarlyReturnInLoop_*` tests (helper as a function and inlined, vs the kernel on the CPU accelerator, data that takes
  both the early return and the tail; red-check: fix off -> WebGPU fails at dispatch with GPU errors).
- **FIXED (forks): a reference type that reaches itself through its fields no longer overflows the stack.**
  `TypeInformationManager` resolved a compound type's fields recursively; a delegate's fields lead back to its own types,
  so `ShaderCompiler.Generate` on a kernel with a `DelegateSpecialization<TDelegate>` parameter (SpawnDev.ILGPU.ML
  `ElementWiseKernels.BroadcastBinaryKernel`, hit by an offline screen of every ML kernel) killed the process. A type
  reached again while it is being resolved now gets an opaque, non-blittable, not-a-kernel-parameter entry, and such a
  kernel throws a managed exception (`NotSupportedException`: class type not supported).
  `ShaderCompiler_DelegateSpecializationParameter_ThrowsInsteadOfStackOverflow` (red-check: guard off -> stack overflow).
## 5.4.24 (forks 2.4.23) - 2026-11-10 - WebGPU / WebGL short-circuit condition bodies emitted once (VP9 InterPredict WGSL 78k -> 34k lines), CUDA graph fork / join (`CudaStream.WaitFor`)

Verified outside this repo on 5.4.24-local.1: SpawnDev.Codecs' whole VP9 decoder on WebGPU bit-exact vs libvpx
(Geordi, Codecs 24f7c1e, Chrome GPU process 1.03 GB); SpawnDev.ILGPU.ML WebGPU + WebGL lanes 2,180 passed, 0 failed
(Tuvok).

- Release sweep (RTX 4070, all lanes, default exclusions, code = 9e5a86b): **8,953 cases, 8,249 passed, 704 skipped,
  0 failed, 49.9 min**. Earlier local build: 5.4.24-local.1 (forks 2.4.23-local.1).

- **FEATURE (forks, CUDA): `CudaStream.WaitFor(CudaStream other)`: cross-stream dependencies, and fork / join inside a
  graph capture.** Records an event on `other` and makes this stream wait on it (`cuStreamWaitEvent`, newly bound; the
  host does not block). Inside a capture, `side.WaitFor(main)` forks (the side stream joins main's capture, and its
  launches become a parallel graph branch) and `main.WaitFor(side)` joins before `EndCapture`, so independent kernels of
  one captured step can overlap on the GPU (Tuvok: the q/k Q4_K and v F16 GEMVs of a decode layer). One event per
  waiting stream, created on first use and destroyed with the stream. `cuStreamWaitEvent` resolves on its own, so an
  old driver without it keeps graph capture. `CudaTests.CudaGraph_ForkJoinCapture_BothBranchesReplay`.
- **PERF (WebGPU, WebGL): a short-circuit condition's body is emitted once, not once per operand.** Release IL compiles
  `if (a || b) body` (and `if (a && b) x else body`, and longer chains) to branch blocks that each jump to the same
  body block. The structured WGSL and GLSL walkers emitted that block, loops included, in every arm that reached it, and inlining
  multiplied it per call site: SpawnDev.Codecs' VP8 bool decoder `Fill` (`if (x < 0 || bitsLeft != 0) { while (..) }`)
  repeated its refill loop at every inlined call site (Geordi). The chain is now lowered to a flag
  (`var sc = false; if (a) { sc = true; } else { if (b) { sc = true; } else { other } } if (sc) { body }`), with each
  edge's phi moves where the edge is taken; the else arm runs inside the chain, so an operand's value it uses
  (`if (a || (t = d[i]) > k) .. else use(t)`) stays in scope. Code-free edge-split blocks between a condition and the
  body are looked through, and a loop header as the shared block (a Release `while` jumps straight to its condition)
  keeps its back edges.
  SpawnDev.Codecs 3a20c7c VP9 decoder (offline, naga-valid): InterPredict 78,067 -> 33,563 lines, Wavefront 115,219 ->
  73,853, Parse 59,417 -> 42,945, CompressedHeader 7,738 -> 7,309. `ShortCircuit_*` tests (7 shapes vs the kernel on the
  CPU accelerator; on WebGPU / WebGL the WGSL / GLSL loop count; red-check: lowering off -> 2-4 loops where 1-2 are
  expected, in both languages).
## 5.4.23 (forks 2.4.22) - 2026-11-09 - WebGPU view / reference / LocalMemory helpers as functions (VP9 WGSL up to 8x smaller), Inliner trivial-method fix (constant branches folded in large kernels), Velocity Vector256 by default, LocalMemory view Length and bool XOR fixes, Velocity small-launch host path

- **PERF (forks, Velocity): small launches run ~40x faster.** Velocity executes each IR operation as a call into a
  warp-type helper with lane masks: right for wide launches, ~60x slower than the IL backend for a few threads that each
  run a long serial loop (SpawnDev.Codecs' VP9 parse: 1,105 ms/frame on Velocity vs 3.4 on the CPU accelerator; Geordi).
  A launch of at most `VelocityAccelerator.HostLaunchMaxThreads` threads (default 64; 0 disables) of a kernel without
  group synchronization or shared memory now runs on an internal CPU accelerator (the kernel's own IL) shaped like the
  Velocity device (its warp size, its maximum group); arguments are boxed only on that path. One-thread bool-decoder loop:
  402.6 -> 10.0 ns per iteration (CPU accelerator 7.0), identical results. `HostLaunchCount` counts them.
  `ArrayView` host access now accepts Velocity buffers (native host memory too). `VelocityTests.HostLaunch_SmallLaunchesRunOnTheHost_SameResults`
  (1 and 8 threads go to the host, 4,096 do not, 0 disables, a barrier kernel never does; red-check: disabled by default
  -> 0 host launches).
- **PERF (WebGPU, forks): a helper taking views is emitted ONCE per binding tuple, not inlined at every call site.**
  WGSL cannot pass a pointer to a binding through one function for every buffer (each binding has its own declared type:
  `array<T>`, packed `array<atomic<u32>>` for sub-word elements, a coalesced or body-struct field binding, and its own
  offset slot), so every view-taking helper was copied into every call site: SpawnDev.Codecs' VP9 decoder kernels reached
  33-87 MB of WGSL and lost the device in Tint (Geordi). `InlineAddressParameterCalls(keepGlobalViewCalls: true)` (WebGPU)
  now keeps a call to a `[NoInlining]` / over-budget helper when each view argument is a sub-view of a parameter (of the
  kernel, or of an enclosing kept helper), the helper has no atomics, barriers, warp / broadcast operations, grid / group
  indices or shared memory, and the kernel has no atomics. The WebGPU kernel generator emits such a helper as
  `fn <name>_m<k>(hv0_vo : i32, [hv0_vl,] ..., scalars...)` for each distinct tuple of kernel bindings its views index:
  each view parameter is an element offset (and, when read, a length) relative to its kernel binding, so every access
  keeps that binding's own handling; nested helpers chain the offsets. The body goes through the kernel body pipeline
  (structured walker, scoping post-process, dead-var and let passes); a return from inside a loop returns its value.
  16 call sites of a 30-line helper: 1,481 -> 651 WGSL lines (one call site: 146 -> 516, of which ~370 are the i64
  emulation library the helper's 64-bit `Length` parameter pulls in; it is a fixed cost per kernel).
  SpawnDev.Codecs 64a88db VP9 decoder (offline, naga-valid): InterResidual 67,308 -> 44,093 lines, IntraWave 72,122 ->
  48,719.
  A `ref` to a LOCAL variable (a structure or scalar of the kernel or of a kept helper) is kept the same way: the
  parameter is `ptr<function, T>`, the call passes `&v` (a kept helper hands its own pointer on). SpawnDev.Codecs' VP9
  parse helpers all take `ref Vp8BoolDecoderGpuState`. `RefStateHelpers_LocalStructByReference_MatchHost` (the kernel's
  state by reference, a helper passing its reference on with an early return from a loop, a `ref int` accumulator).
  A view of a LOCAL array (`LocalMemory.Allocate`) is kept too (5.4.23-local.3): the parameter is
  `ptr<function, array<T, N>>` plus an element offset (and length), one function per array type, forwarded from helper to
  helper. `LocalViewHelpers_LocalMemoryThroughHelpers_MatchHost` (whole arrays and sub-views, a helper handing its local
  view on to one reading its `Length`, stores through the helper, an early return, byte and int arrays).
  SpawnDev.Codecs 31a1073 (its parse state in LocalMemory): Parse 684,927 -> 113,564 lines (72.9 -> 9.0 MB).
  Variable names in the WebGPU generator now come from one counter that only grows: inlining used to restart it at 10,000
  x (inlining count) and restore it after, so a body of more than 10,000 values could reuse a name of another type in the
  same function (found on VP9 InverseTransformAdd emitted as a function).
  `ViewHelper_ManyCallSitesWithSubViews_MatchesHost` (+ the size gate on the WebGPU lane),
  `ViewHelper_BindingShapesThroughHelpers_MatchHost` (byte views with their true length, an early return from a loop,
  stores only through a helper, an `ArrayView1D` parameter, a call inside a loop, two tuples of one helper, a helper
  calling a helper).
- **FIXED (WebGPU, latent until the item above): the body-struct / direct-output scan credited a store inside a helper
  to the KERNEL parameter with the helper parameter's index** (a store through helper parameter 1 marked kernel parameter
  1 as written), so a buffer written only inside a kept helper could have stayed in a direct-parameter coalesce group,
  whose concatenated binding is not written back. Unreachable before (a helper taking an address was always inlined). It
  now maps each helper parameter to the kernel (parameter, field) behind its argument, per call site, as the atomic and
  stored-parameter scans already did.
- **FIXED (WebGPU, WebGL): XOR of two bools (`a ^ b` on `bool`) generated `^`, which neither WGSL nor GLSL defines for
  bool** - an invalid shader (naga: "ExclusiveOr can't work with Bool"; ANGLE: "no operation '^' exists that takes ...
  'bool'"; found in SpawnDev.Codecs' VP9 ParseBlock). It is `!=` now, also where the result widens to an int.
  `BoolXor_TwoComparisons_MatchHost` (all lanes; red-check: the old WGSL fails naga, and the new test failed WebGL first).
- **FIXED (WebGPU, Wasm, WebGL): the `Length` of a LocalMemory view was wrong where it was not folded away** - read in the
  kernel, inside an inlined helper taking the view, or passed to a Wasm helper function. A local array's view traces to no
  kernel parameter: WebGPU emitted `arrayLength(&v_arr)` (an invalid shader), WebGL emitted 0 (a loop to `view.Length`
  silently ran zero times, or the draw failed with INVALID_OPERATION), Wasm passed 0 to helpers (`k % view.IntLength`
  trapped "remainder by zero"). The length is now the view's own length operand on all three. Found by
  `LocalViewHelpers_LocalMemoryThroughHelpers_MatchHost`; `LocalMemory_ViewLength_InKernelAndHelper_MatchHost`,
  `_ByteArray_MatchHost`, `_NestedHelpers_MatchHost`.
- **FIXED (forks, all backends): `if (default(TStruct).Flag)` could stay an unfolded branch, and the warp operation in its
  untaken arm reached the generator** ("Subgroup shuffle requires SubGroupShuffle capability" in the OpenCL generator;
  SpawnDev.ILGPU.ML's GQA attention on NVIDIA OpenCL, Tuvok). The Inliner's cumulative budget (2,048 IL per kernel)
  counted every inlined call; once a large kernel had used it up, even the 2-instruction getter stayed a call, so the
  condition was a call result, not a constant. Trivial methods (at most 32 IL instructions: getters, constants, small
  wrappers) now always inline and do not count against the budget. `ConstantBranch_AtExhaustedInliningBudget_
  FoldsAwayItsWarpOperation` (1,024 two-instruction calls fill the budget exactly; red-check: OpenCL throws Tuvok's
  error), plus two shapes that already folded (`_OnStructTypeParameter_`, `_AfterInliningBudget_`).
  The WebGPU / WebGL kernel pipelines also run unreachable-code elimination after their late inlining pass (a getter
  inlined there can turn a branch condition into a constant; the offline ShaderCompiler path showed it).
- **PERF (WebGPU, forks): Inliner budget survivors that take views / references stay WGSL functions** instead of being
  re-inlined by the WebGPU pipeline. SpawnDev.Codecs' VP9 CompressedHeaderKernel (25f0cdc) inlined ~30 DiffUpdate copies
  into one function of 8,118 vars x 7,483 branches and took Chrome's GPU process past 3 GB in Tint within 5 s; with
  survivors kept: 39,415 lines, 1.16 GB peak, Tint 0.9 s. Measured per kernel in an isolated Chrome (Plans/view-helpers-as-
  functions-2026-11-09.md). Note: on D3D12, DXC inlines HLSL functions again, so first-use pipeline time still scales with
  the inlined size (Parse, Wavefront remain heavy).
- **PERF (forks, Velocity): `AllAccelerators()` registers Velocity with 256-bit vectors where the hardware runs them
  (AVX2)**, else 128-bit (`VelocityContextExtensions.PreferredDeviceType`). A group with barriers runs one thread per
  warp; Vector256 halves the warps: a 64-thread wavefront barrier step 9.9 -> 1.6 us, 256 groups 16.0 -> 1.0 us (12
  processors), and twice the lanes per operation. `builder.Velocity()` keeps its devices (Scalar2, Vector128). The
  VelocityVector256Tests lane is back in the default lane list: 803 passed, 0 failed.
- **TEST: `WebGPU_InvalidShader_FailsTheReadbackWithoutASync`** accepts the shader's follow-on submit error on the
  SECOND readback too (the browser delivers the two errors in either order; each is reported once; the third readback
  must succeed). Seen once in the 5.4.23 WebGPU lane under load.

- Release sweep (RTX 4070, all lanes, default exclusions, code = 3364bac): **8,882 cases, 8,178 passed, 704 skipped,
  0 failed, 46.7 min** (VelocityVector256Tests back in the lane list). Earlier local builds: 5.4.23-local.1 (Velocity host
  path), -local.2 (view / ref helpers, bool XOR), -local.3 (LocalMemory views, LocalMemory view Length).

## 5.4.22 (forks 2.4.21) - 2026-11-09 - Warp.Shuffle capability (SupportsWarpShuffle), OpenCL device subgroup caps, WebGL phi-cycle and typed-exception fixes

- **NEW: `AcceleratorRequirements.RequiresWarpShuffle` + `RequiredWarpSize`, and `device.SupportsWarpShuffle(width)` /
  `accelerator.SupportsWarpShuffle(width)`** - a backend-neutral "can Warp.Shuffle exchange values across a fixed warp
  (of this width)", so a consumer needs no backend type check (Tuvok: SpawnDev.ILGPU.ML's Q4_K GEMV shuffle had to test
  `CLAccelerator.Capabilities.SubGroupShuffle`; NVIDIA's OpenCL has subgroups but no shuffle). False on WebGL (its shuffle
  is the identity of a 1-lane warp), on OpenCL without `cl_khr_subgroup_shuffle` / Intel subgroups, and on a WebGPU
  accelerator created without the `subgroups` feature (its emulated warp is the whole workgroup while it reports the
  device's 32 - found by the new test). `WarpShuffle_CapabilityMatchesWhatTheBackendRuns` (all lanes: when true, a
  rotate-by-one shuffle matches the host at `accelerator.WarpSize`).
- **FIXED (forks, OpenCL): device-level subgroup capabilities were always false** before an accelerator existed, so
  `AcceleratorRequirements.RequiresSubGroups` ruled out every OpenCL device. `CLCapabilityContext(CLDevice)` now reads
  `cl_khr_subgroups` / `cl_intel_subgroups` and the shuffle extensions (the accelerator still probes and narrows them).
- **FIXED (WebGL): a cycle of view phis overflowed the stack in code generation** (SpawnDev.Codecs' VP9 ParseKernel); and
  an `UnsupportedKernelFeatureException` thrown while helper functions are generated in parallel arrived wrapped in an
  `InternalCompilerException` (b33ed2e).
- **FIXED (repo): T4 drift.** 9b5e94d edited the generated `ILGPU/Static/CapabilityContext.cs` without its template; the
  template now carries the change (c7f2081, 6704ef0; regenerated output identical but for one indent).
- Release sweep (RTX 4070, all lanes, default exclusions, code = 5.4.22-local.1 c07e1e3 + docs): **7,921 cases, 7,286
  passed, 634 skipped, 1 failed, 67 min**. The failure, `WebGPU_InvalidShader_FailsTheReadbackWithoutASync`, is a message
  check: the readback threw as it must, but under the sweep's load the browser reported the follow-on "Invalid
  CommandBuffer ... Submit" before the shader's validation error; 3 isolated reruns pass.

## 5.4.21 (forks 2.4.20) - 2026-11-09 - CUDA: accurate float exp without the toolkit, one-instruction math never a LibDevice call; Wasm: big kernels compile (local reuse); -0f on WebGPU / WebGL; culture-independent codegen

- **CUDA prefill since 5.4.19 (the "known, for 5.4.21" in 5.4.20) - explained, not a regression of correctness.** 5.4.19
  started finding CUDA 13's LibDevice, so `MathF.Exp` became LibDevice's `__nv_expf`: a call to a separate function
  (ptxas does not inline it: 34 calls in SpawnDev.ILGPU.ML's flash-prefill kernel) and 1.93 ulp at most. Before, on this
  machine, it was ILGPU.Algorithms' `ex2.approx(x / ln 2)`: inline but up to **63.8 ulp** (measured over every float
  input on an RTX 4070; the product rounds before the exponential, so the error grows with |x|). Tuvok's split on 5.4.20:
  with LibDevice 232 / 7,388 tok/s short / long prefill, without 270 / 7,698, so LibDevice was the whole 15%. The faster
  number came from the less accurate exp, so LibDevice stays; ML gets its speed back by calling `XMath.Exp2` in its
  log2-domain softmax (294 / 7,534 tok/s with LibDevice; Tuvok). Measured, 4M threads x 256 exp: LibDevice 1.38-1.47 ms,
  Algorithms 0.57 ms, and every inline accurate exp tried (a degree-7 polynomial at 0.94 ulp, Cody-Waite + `ex2.approx`
  at 2.07 ulp) 1.7-2.2 ms - none beat LibDevice's call on speed and accuracy together.
- **FIXED (forks, CUDA without the toolkit): float exp up to 63.8 ulp off, or not compiling at all.** Without LibDevice
  (most machines have the driver, not the toolkit) float `Exp` was Algorithms' `ex2.approx(x / ln 2)`, and without
  Algorithms either it failed to compile. New `PTXAccurateMath.Exp`: n = round(x / ln 2), f = x - n ln 2 in two fused
  steps, `ex2.approx` on |f / ln 2| <= 0.5, exponent add, an exact two-step scaling for overflow and subnormal results:
  **2.07 ulp, overflow / underflow / NaN / infinities exact**, inline. Used when LibDevice is not loaded; Algorithms'
  `PTXMath.Exp(float)` (and with it its Sinh, Cosh, Tanh, Pow) uses it. `CudaTests.MathFExp_AccurateWithOrWithoutLibDeviceOrAlgorithms`
  (4 configurations, <= 2.1 ulp; red-check: the old Algorithms exp fails at 62.7 ulp).
- **FIXED (forks, CUDA with the toolkit): one-instruction math was a call to a separate function.** Floor, Ceiling, Sqrt
  (f32, f64), Exp2 (f32) and Rsqrt (f32, f64) no longer go through LibDevice: each is one PTX instruction (`cvt.rmi` /
  `cvt.rpi` / `sqrt.rn` exact; LibDevice's own `__nv_exp2f` / `__nv_rsqrtf` / `__nv_rsqrt` bodies are exactly
  `ex2.approx.f32` / `rsqrt.approx.f32` / `.f64`), so results are unchanged and the call is gone (222 of SpawnDev.ILGPU.ML's
  895 kernels had such calls). Algorithms no longer replaces Floor / Ceiling with multi-instruction C#.
  `CudaTests.LibDevice_SingleInstructionMath_CompilesWithoutCalls` (offline PTX; red-check: Floor via LibDevice = a call).
- **FIXED (Wasm): a large kernel failed with "local count too large".** The generators give every IR value its own Wasm
  local and never reuse one; SpawnDev.Codecs' VP9 loop filter (`Vp9LoopFilterKernels.WavefrontKernel`, heavy inlining)
  declared 68,382 and V8 rejects more than 50,000 per function (Geordi). New `WasmLocalCompaction`, a pass over each
  finished function body: a local whose every touch is inside one basic block and starts with a write shares a per-type
  slot with others (linear scan); every other local keeps its own; untouched ones are dropped. It reads only the
  bytecode, so it is independent of the state machine, spills and helpers; an instruction it cannot decode fails the
  compile. Geordi's kernel: 68,382 -> 8,300 locals (helper 12,183 -> 1,767), V8 compiles it; with it off, V8 fails with
  his exact error. SpawnDev.ILGPU.ML's 895 kernels: 455,814 -> 153,429 locals. `WasmBackend.CompactLocals` (default on);
  the compile info line shows locals before -> after. `WasmTests.Wasm_KernelOverV8LocalLimit_CompilesAndMatchesHost`
  (61,443 -> 4 locals, host-exact).
- **FIXED (WebGPU, WebGL, OpenCL): a negative-zero constant came out as +0.** WebGPU / WebGL printed `-0f` as `-0.0`,
  the negation of `0.0`, which the shader compiler folds to +0 (SpawnDev.ILGPU.ML's HalfToFloat(0x8000); Tuvok); a
  constant bit pattern (`bitcast<f32>(0x80000000u)`, `uintBitsToFloat(0x80000000u)`) was folded to +0 as well (measured).
  Now a value the compiler cannot prove zero is OR-ed in, like the Inf / NaN literals: WGSL `_f32_neg_zero()` (the
  runtime-zero helper), GLSL `uintBitsToFloat(0x80000000u | uint(gl_VertexID >> 31))`, also for the -0 hi component of an
  emulated `-0.0` on WebGL. OpenCL printed a whole double without a decimal point (`-0`, `2`), which C reads as an
  INTEGER literal, so `-0.0` became +0.0; it now appends `.0` like the float overload. `NegativeZeroConstant_KeepsSignBit`
  (float and double, all lanes; failed on WebGPU, WebGL and OpenCL before).
- **FIXED (every backend that generates source): code generation used the caller's culture.** Numbers were printed with
  `ToString("G9")` / `$"{x}"` under `CultureInfo.CurrentCulture`: in a comma-decimal culture 0.5f printed as `0,5` (WebGL:
  "'constructor' : too many arguments"; WebGPU: shader errors), and ICU cultures such as sv-SE print a minus as U+2212.
  `Backend.Compile` now generates under the invariant culture and restores the caller's culture afterwards.
  `CodegenUnderCommaDecimalCulture_MatchesHost` (all lanes; red-checked both ways: the original code fails on WebGPU,
  WebGPU-no-subgroups and WebGL, and the culture scope alone - with the float printers still culture-dependent - passes).
- **FIXED (WebGPU): the first unaligned MemSet / device copy compiled a kernel synchronously on the page thread.**
  Their unaligned head / tail bytes are moved by byte kernels, loaded lazily at the first such call (both are
  synchronous APIs); SpawnDev.Codecs' sync-compile guard caught one compile at the first unaligned MemSetToZero after
  every codec had warmed up (Geordi). `WebGPUAccelerator.CreateAsync` now precompiles both (kernel cache + async
  pipeline); `CreateFromExternalDevice` is synchronous and keeps the load at first use.
  `WebGPUTests.UnalignedMemSetAndCopy_CompileNothingAfterCreate` (red-check without the preload: 2 kernels compiled).
- 5.4.21-local.1 (forks 2.4.20-local.1) = cb4e79c (CUDA), ceaf3d5 (Wasm locals), 57a87f7 (-0, culture); SpawnDev.ILGPU.ML
  on it (Tuvok, qwen3:1.7b Q8_0 CUDA prefill): 293 / 7,691 tok/s short / long with LibDevice, 293 / 7,687-7,702 without
  the toolkit - the same accurate math on every machine, +7% / -0.5% against 5.4.18's 64-ulp exp.
- Release sweep (RTX 4070, all lanes, default exclusions, code = ff98ffc): **7,903 cases, 7,269 passed, 634 skipped,
  0 failed, 45.5 min** (5.4.20: 7,247 passed, 45.8 min).

## 5.4.20 (forks 2.4.19) - 2026-11-09 - CUDA: a branch on the thread index was marked warp-uniform; F64EmulationScope (per-load f64 mode)

- **FIXED (forks, CUDA, O2 - the default since 5.4.9): a branch directly on an implicitly grouped kernel's index was
  emitted as `bra.uni`.** The uniformity analysis started every kernel parameter as warp-uniform, the thread index too,
  so `if (i < n)` / `if (i >= n) return;` - a condition on `i` itself, not on a value loaded through it - was declared
  non-divergent, and ptxas may then take one path for the whole warp. In a warp that straddles the condition the other
  side's threads ran the wrong code: SpawnDev.Codecs' VP9 plane pack wrote 28 wrong bytes, exactly the U-plane threads of
  the one warp that also held Y threads (Geordi). Any CUDA kernel that branches on its index where a warp can straddle the
  boundary was exposed. The index parameter now starts divergent (`Uniforms.Apply(method, threadIndexParameter)`).
  `DivergentWarp_Int64DivRemIndex_MatchesHost` (all lanes; the reporter's kernel and two variants), and the PTX-level
  `CudaTests.O2_PtxBranchesOnThreadDependentValues_AreNotUniform` now includes a branch on the index.
- **NEW (WebGPU, WebGL): `F64EmulationScope.Use(mode)`** - compiles the kernels loaded inside it with that f64 mode,
  without changing the accelerator's `F64Mode`: `using (F64EmulationScope.Use(F64EmulationMode.Ieee)) k = await
  acc.LoadAutoGroupedStreamKernelAsync(...)`. An `AsyncLocal`: it follows the call through its awaits but not into other
  loads interleaved on the browser thread (flipping `accelerator.F64Mode` around an awaited load would leak into them).
  For SpawnDev.Codecs' FLAC LPC kernels: Ieee for two kernels, the fast default for the rest (Geordi).
- **FIXED (forks, browser backends): a kernel compiled under one f64 mode was handed out after the mode changed.** The
  compiled-kernel cache was keyed by entry point and specialization only; it now includes the backend's new
  `Backend.KernelCacheVariant` (the f64 mode on WebGPU / WebGL, 0 elsewhere). `F64EmulationScope_ModePerLoad_IndependentOfInterleavedLoads`.
- DemoConsole `ptx-dump [O0|O1|O2] [file] [divpack]` dumps this kernel's PTX offline.
- Release sweep (RTX 4070, all lanes, default exclusions, code = 5.4.20-local.1 d0e8ae6): **7,881 cases, 7,247 passed,
  634 skipped, 0 failed, 45.8 min** (5.4.19: 53.1 min, 7,235 passed). Known, for 5.4.21: SpawnDev.ILGPU.ML CUDA short
  prefill is ~15% slower than on 5.4.18 since 5.4.19 (Tuvok; LibDevice now found under CUDA 13, or the per-edge phi
  binding - being split).

## 5.4.19 (forks 2.4.18) - 2026-11-08 - CUDA nested-loop miscompile fixed; awaitable kernel loads; F64EmulationMode.Ieee (bit-exact double on WebGPU and WebGL); WebGL loop-continue fix; CUDA 13 LibDevice

- **FIXED (forks, CUDA): a loop nest compiled wrong.** The PTX generator moved a conditional branch's phi values into
  place BEFORE the branch when it judged that safe (`PhiBindings.NeedSeparateBindingsFor` exempted a phi whose sources
  include the other target), but the other edge could still read the old value. In a `while` around a `do { } while ((x -=
  n) > 0 && --c >= 0)` the outer counter's `ireg + 1` was written on the edge back into the inner loop too, so it advanced
  once per inner iteration (SpawnDev.Codecs' MP3 decoder decoded wrong on CUDA only; Geordi). Phis are now bound per
  edge whenever any belongs to another block, as OpenCL and Velocity already did. Only Roslyn **Release** IL produced the
  failing block shape: a probe built in Debug was correct. `NestedLoop_InnerDoWhileShortCircuit_MatchesHost` (PMT
  publishes Release); before the fix, from the same Release build, 8 of 10 cases were wrong.
- **FIXED (WebGL): a branch that continues an ENCLOSING loop from inside a nested loop was dropped.** The structured
  walker checked "already emitted" before "outside the open loop", so an `if` after a nested loop whose arm jumps to the
  enclosing loop's header emitted an empty arm and the inner loop never ended (the same kernel: 9 of 10 cases 0). Both arms
  now leave the loop (flagged break) or `continue`; and an if's true-edge phi copies are emitted inside its arm, not before
  the `if` (they ran on the false edge too).
- **NEW (every backend): `LoadAutoGroupedStreamKernelAsync` / `LoadStreamKernelAsync`** (1 to 14 parameters, same launcher
  delegates as the synchronous loaders). On the browser backends the load returns to the event loop before the
  synchronous IL compile, so a page that loads many kernels keeps painting and answering input between them, and on
  WebGPU an auto-grouped kernel's pipeline is built with `createComputePipelineAsync` during the load instead of
  synchronously at its first launch. Measured (WebGPU, non-AOT): a DeformConv-size kernel took 489 ms to compile plus 313 ms
  of pipeline creation at the first launch, all on the page's thread; SpawnGen froze 30-104 s while SpawnDev.Codecs loaded
  ~112 kernels (Lore). New `Accelerator.BeforeKernelCompileAsync` / `AfterAutoGroupedKernelLoadAsync` hooks.
  `KernelLoadAsync_LauncherMatchesCpu` (all lanes; on WebGPU the load adds the shader to the cache and the first launch
  adds none), `KernelLoadAsync_YieldsToBrowserBeforeCompile` (see `CompiledKernelCount` below).
- **NEW (WebGPU, WebGL): `F64EmulationMode.Ieee`** - `double` as its IEEE-754 bit pattern in integer arithmetic. Every
  operation rounds to nearest even at 53 bits with subnormals, like .NET: + - * /, Sqrt, `%` and Math.IEEERemainder
  (exact), Math.FusedMultiplyAdd (one rounding), Floor / Ceiling / Truncate / Round, conversions, comparisons, Min / Max are
  bit-identical to desktop .NET. Transliterated from a C# reference checked against .NET on 4M operand sets per operation
  (ties, subnormals, overflow, specials; seven deliberate mutations all caught); on the GPU
  `F64Ieee_Ops_BitExactWithDotNet` matches on 8,192 operand sets x 20 operations on WebGPU and WebGL. Transcendentals stay
  f32 as in the other modes. `AcceleratorRequirements.RequiresFloat64Strict` now selects Ieee on WebGPU and WebGL;
  P2P WebGPU peers advertise "Ieee" and are strict only with it. Ozaki's documentation claimed "strict IEEE 754": it keeps
  ~96 bits between operations and rounds only on stores, so register-resident chains differ from .NET (SpawnDev.Codecs FLAC
  LPC chose different coefficients on WebGPU; Geordi). The browser's own .NET (Mono WASM) is NOT the oracle: it returns +0
  for fma(4.87e-304, -1.24e-309, 0) where IEEE and desktop .NET give -0, and does not saturate double -> long.
- **FIXED (WebGPU, WebGL, Ozaki): comparisons looked at two of a double's three components** (24 + 24 + 5 significand
  bits), so doubles differing in their low bits compared equal (`F64Ozaki_Compare_FullSignificand`: 4,548 of 24,576 wrong
  on both backends before the fix). They now compare by the sign of the difference.
- **FIXED (WebGPU, every f64 mode): a double reduction identity** (e.g. Max's `-double.MaxValue`) was emitted as the raw
  IEEE halves read as Dekker's (hi, lo) floats, and as a two-argument vec4 for Ozaki; it now goes through
  `f64_from_ieee754_bits`. **WebGL: a double multiply-add inside a `[NoInlining]` helper** was computed per vector
  component; it now uses the f64 helpers.
- **FIXED (forks, CUDA 13): LibDevice was not found.** CUDA 13 moved `nvvm64_*.dll` to `nvvm\bin\x64`; the silent
  auto-detection searched `nvvm\bin` only, so double `Math.Cos` (any LibDevice math) failed to compile without
  Algorithms (Geordi). Both folders are searched, and a missing folder is "not found" instead of an exception.
  `CudaTests.LibDevice_AutoDetected_DoubleCosCompilesWithoutAlgorithms` (red-check: fails with the old search).
- **FIXED (forks, CUDA, any machine where LibDevice is found): a kernel that uses a LibDevice function both directly and
  in a `[NoInlining]` helper failed to load** ("Call to '__ilgpu__nv_floor' requires call prototype / Unknown symbol").
  The same wrapper was written into the NVVM module twice, NVVM rejected the redefinition, and the PTX backend silently
  dropped every LibDevice function. Found by this release's first sweep (6 CUDA tests: f64 math, `%`, the fused-FFN GELU),
  once the CUDA 13 fix let LibDevice load on this machine. Each wrapper is emitted once, and an NVVM failure now throws
  with NVVM's log instead of surfacing later as a driver JIT error. `DemoConsole -- nvvm-probe` replays the NVVM step.
- **NEW (forks): `Accelerator.CompiledKernelCount`** - kernels the accelerator's backend has compiled (a cache hit does
  not count); `KernelLoadAsync_YieldsToBrowserBeforeCompile` reads it from a JS `setTimeout(0)` registered before the
  load: still the count from before the load on all four browser lanes (it is one higher with the yield removed - the
  red-check fails on all four, which timing the browser task could not show on WebGL).
- Diagnostics in DemoConsole: `ptx-dump [O0|O1|O2] [file]` (offline PTX, no device), `ptx-variant-run` (a kernel's PTX as
  generated vs edited, on CUDA), `ieee-wgsl <dir>` (WGSL + GLSL of the f64 test kernels in each mode, for naga / ANGLE).
- Release sweeps (RTX 4070, all lanes, default exclusions): the first (826a9b8) 7,225 passed / 10 failed - the six CUDA
  LibDevice failures and four async-load test flaws above, all fixed; the second (code = 9b636bd) **7,863 cases, 7,235
  passed, 628 skipped, 0 failed, 53.1 min** (5.4.18: 52.6 min, 7,197 passed; the 55 new cases are this release's tests).

## 5.4.18 (forks 2.4.17) - 2026-11-08 - float math rounds like .NET on every backend; exact FusedMultiplyAdd; MultiplyAddEstimate; WebGL floor/int in loop nests

- **CHANGED (forks; CUDA, OpenCL, WebGL): a float multiply followed by an add is no longer contracted into one fused
  multiply-add by default.** PTX add/sub/mul carry `.rn` (ptxas may not fuse them), OpenCL C sets
  `#pragma OPENCL FP_CONTRACT OFF`, and WebGL hides each f32 product from ANGLE's D3D compiler (a bit round-trip through an
  integer OR with a value it cannot prove zero) - GLSL ES 3.0 has no `precise`. Every float operation now rounds on its own,
  as .NET, the CPU accelerator, Velocity, Wasm and WebGPU already did. Found by Geordi (SpawnDev.Codecs FLAC LPC: 2 of 26
  files differed from FFmpeg on CUDA and OpenCL, the same bytes on both). **Opt back in** with
  `Context.Builder.EnableFloatingPointContraction()` (`ContextProperties.FloatingPointContraction`) - separate from
  `MathMode.Fast`, which also swaps in approximate transcendentals. **Measured cost** (RTX 4070, `DemoConsole -- fma-ab`,
  median of 20): a dependent `acc = acc * m + c` chain, no difference (CUDA 0.607 vs 0.600 ms, OpenCL 0.612 vs 0.602 ms);
  a 4096 x 4096 GEMV `sum += a * x`, CUDA 1.340 ms strict vs 1.085 ms with contraction (+23%), OpenCL 0.454 vs 0.480 ms
  (none). `float.MultiplyAddEstimate` under the strict default runs at the fused speed (CUDA 0.599 ms).
- **FIXED (forks + every backend): `Math.FusedMultiplyAdd` / `MathF.FusedMultiplyAdd` in a kernel round once, bit-identical
  to .NET.** They had no device mapping on CUDA / OpenCL / Velocity, and the frontend could not handle a three-argument
  math intrinsic at all ("The math intrinsic with 3 arguments is not supported"), so `IntrinsicMath.CPUOnly.FMA` was never
  callable either; Wasm and WebGL multiplied then added. Now: PTX `fma.rn`, OpenCL `fma`, Velocity
  `Vector*.FusedMultiplyAdd`, CPU `Math(F).FusedMultiplyAdd`; Wasm, WebGL and WebGPU f32 compile `SoftFma` (new, public):
  `FusedMultiplyAddF32` (round-to-odd through f64, Wasm), `FusedMultiplyAddF32Integer` (integer arithmetic only, WebGL and
  WebGPU - WGSL `fma()` does not promise one rounding) and `FusedMultiplyAddF64` (Wasm; ported from Go's `math.FMA`, BSD
  licence notice in the file). Host-verified bit-exact against .NET on 16M cases each, ~0.5M of them exact ties.
  Also: `IRBuilder` folded a float multiply-add with constant factors as a product THEN an add (two roundings); it now
  folds all-constant f32/f64 with `Math(F).FusedMultiplyAdd` and never splits a float `MultiplyAdd`.
- **NEW (forks + every backend): `float.MultiplyAddEstimate` / `double.MultiplyAddEstimate` in kernels** - a new IR op
  (`TernaryArithmeticKind.MultiplyAddEstimate`): one hardware fma where there is one (CUDA `fma.rn`, OpenCL `fma`, WebGPU
  `fma`, Velocity `Vector*.MultiplyAddEstimate`), multiply then add where there is not (Wasm, WebGL). The fast form for
  hot loops that do not need bit-exactness (SpawnDev.ILGPU.ML is moving its GEMM/attention loops to it).
- **FIXED (WebGL): `floor` / `ceil` and float -> int conversions were dropped inside loop nests.** ANGLE's D3D compile treated
  a value built in a loop from loop indices plus a buffer load as a whole number: `floor(-0.5)` came back -0.5 and
  `(int)-0.5` kept its fraction, from correct GLSL (the same code outside a loop was right). It broke
  SpawnDev.ILGPU.ML's DeformConv on WebGL for every fractional offset (Tuvok, ML 5.8.7 release sweep). Their operands now
  go through the same opaque bit round-trip. `DeformConv_FractionalOffsets_BilinearCorners_MatchCpu` (a copy of the ML
  kernel with per-step probes), `DeformConv_Bisect_*`. Red-checked: without the change, fy - floor(fy) was 0 for 25 of 25.
- Tests: `FloatContraction_PlainMulAdd_RoundsEachOperationLikeDotNet`, `..._ExplicitFusedMultiplyAdd_RoundsOnceLikeDotNet`,
  `..._MultiplyAddEstimate_IsHardwareFmaOrMultiplyAdd`, `..._OptIn_ChangesGeneratedCode` (all lanes; 31/31 pass where they run).
- Release sweep (RTX 4070, all lanes, default exclusions, code = 5.4.18): 7,808 test cases, 7,197 passed, 611 skipped, 0 failed,
  52.6 min. Against the 5.4.17 sweep no test is gone and nothing changed outcome; the 63 new cases are the 7 new tests on 9
  lanes (56 pass, 7 skip: the generated-code check runs on CUDA and OpenCL only).

## 5.4.17 (forks 2.4.16) - 2026-11-08 - WebGPU dispatch-plan capture scoped to its async flow; folded uint -> float fix

- **FIXED (forks, every IR backend): a constant-folded unsigned 32-bit integer converted to float came out sign-extended.**
  `IRBuilder.CreateConvert` folded an Int8/16/32/64 constant to Float32/Float64 through `UInt64Value` / `Int64Value`, but
  the raw value of an Int32 constant is its sign-extended long: `(float)x` of a folded uint 3000000000 (raw -1294967296)
  under `conv.r.un` became `(ulong)-1294967296` = 1.8446744E+19. Any uint >= 2^31 that ILGPU could fold was wrong on CUDA,
  OpenCL, Velocity, WebGPU, WebGL and Wasm; loaded or non-foldable values, and the CPU accelerator (which runs the IL),
  were right. The fold now reads the constant at its own width (signed or unsigned), as the integer-target fold already
  did. Found by Lore through SpawnGen's GLSL-to-ILGPU compiler (ComfyUI's Film Grain shader hashes with uint and divides by
  `float(0xffffffffu)`). `Conversion_FoldedIntegerConstantToFloat_MatchesHost` (all lanes): 14 folded cases, signed and
  unsigned 8/16/32/64-bit, bit-exact against .NET. Red-checked: without the fix 5 of 14 are wrong on all 8 IR lanes.
  `PMT_FILTER=Conv`: 146 passed, 0 failed.
- **FIXED (WebGPU): a dispatch-plan recording captured OTHER async flows' work.** `BeginDispatchCapture` set an
  accelerator-wide slot and a plain static, and every dispatch/copy/clear/upload site consulted them, so any flow that
  dispatched during the capture window was recorded and re-run by every replay. In AssistZ (Riker, ML 5.8.5, RX 590,
  2026-11-06) YOLO's capture recorded 280 dispatches where a quiet capture gives 250 while the video and audio loops ran,
  and the video loop's `WebGPUExternalImageCopier.CopyToBuffer` threw "cannot run while a WebGPU dispatch plan is
  recording" from a flow that recorded nothing. The recording is now scoped to the async flow that called
  `BeginDispatchCapture` (`AsyncLocal`): the record sites use `RecordingPlan` (this flow's plan, if it is this
  accelerator's active one), other flows dispatch normally with batching, and the copier refuses only inside the
  recording flow. `ActiveDispatchPlan` is flow-scoped too. Still one capture per accelerator at a time.
  `EndDispatchCapture` from a flow that did not begin the capture (e.g. Begin inside an `async` helper, whose AsyncLocal
  change is undone on return) now disposes the plan, frees the accelerator and throws, instead of returning a plan
  that recorded none of the caller's work. Tests (both WebGPU lanes): `DispatchPlan_Capture_IgnoresOtherAsyncFlows`
  (a flow started before the capture dispatches mid-window: plan = 3 dispatches, replay leaves its output untouched,
  it sees no active plan) and `DispatchPlan_EndFromNonOwnerFlow_ThrowsAndFreesAccelerator`. Red-checked: with the
  accelerator-wide slot restored the plan records 5, not 3. Requested by Tuvok for SpawnDev.ILGPU.ML (which scopes its
  own capture statics the same way).
- **FIXED (WebGPU): creating a compute shader on a device that cannot be used threw a bare `NullReferenceException`.**
  A disposed SpawnJS wrapper has a null `JSRef`, and every GPU wrapper method is a one-line `JSRef!.Call(...)` that the
  interpreter inlines, so a dead `GPUDevice` (or a null pipeline) surfaced as an NRE naming only `WebGPUComputeShader`'s
  constructor. Both constructors now get the device through `WebGPUNativeAccelerator.RequireDevice`, which throws
  `ObjectDisposedException` naming either the disposed accelerator or a `GPUDevice` wrapper disposed behind a live
  accelerator, and they check `createShaderModule` / `createComputePipeline(Async)` / `getBindGroupLayout(0)` for null.
  Found as one intermittent in SpawnDev.ILGPU.ML 5.8.4's full sweep (`Vad_SpeechPad_MovesTheSegmentStartEarlier`, ~2,250
  tests into the shared-page WebGPU lane, not reproducible alone); the next occurrence will say which object was gone.
  `WebGPU_DisposedAccelerator_ShaderCreationThrowsObjectDisposed` (both WebGPU lanes): launching on a disposed accelerator
  throws `ObjectDisposedException`. Red-checked: without the change both lanes fail with `NullReferenceException`.

- Release sweep (RTX 4070, all lanes, default exclusions, code = 5.4.17): 7,745 test cases, 7,141 passed, 604 skipped, 0 failed,
  53 min. Against the 5.4.16 sweep no test is gone and nothing changed outcome; the 36 new cases are the 4 new tests on 9 lanes.
  Packages verified before the push: every DLL stamped `+530bde53`, and the folded-uint repro run against the `ILGPU.dll` extracted
  from the Fork nupkg (SpawnDev.ILGPU.Fork 2.4.16-local.1 had shipped a stale DLL without that fix).

## 5.4.16 (forks 2.4.15) - 2026-11-05 - Unsafe.AsPointer in kernels (inline PTX can address shared memory)

- **NEW (every backend's frontend; meaningful on CUDA; forks): `(ulong)Unsafe.AsPointer(ref x)` inside a kernel** gives the address the
  reference holds as an integer (a `PointerAsIntCast`). On CUDA a `SharedMemory` allocation's pointer is a shared-state-space address, so
  this is the operand inline PTX needs to ADDRESS memory: `ldmatrix`, `cp.async`'s destination, `ld.shared`. `CudaAsm` could not express it
  before (its ref-parameter mode loads the value, not the address), which kept SpawnDev.ILGPU.ML's tensor-core GEMMs on scalar shared loads
  and register-staged copies. Other backends have no flat addresses to hand out; there the value is backend-defined and must not be used.
  `CudaAsm_SharedAddress_FromAsPointer` (CUDA): `ld.shared` through the address over 2 groups, and `ldmatrix.x1`'s fragment layout lane by
  lane (sm_75+). Found by Tuvok tuning SpawnDev.ILGPU.ML's LoRA training GEMMs (2026-11-05).
- SpawnDev.SpawnJS 3.0.7 -> 3.0.8 (adds DisplayMediaStreamOptions.WindowAudio; no change ILGPU uses).
- Release sweep (RTX 4070, Chrome 156, all lanes, code = 5.4.16): 7,709 test cases, 7,126 passed, 583 skipped, 0 failed. Against the
  5.4.15 sweep no test is gone and nothing changed outcome; the 9 new cases are CudaAsm_SharedAddress_FromAsPointer on 9 lanes (runs on
  CUDA). The first full run's browser lanes never started (Chrome ERR_CACHE_READ_FAILURE on the `_framework` .wasm files from the
  persistent PMT profile's HTTP cache); its desktop lanes stand, and the browser lanes and DefaultTests were rerun after clearing that cache.

## 5.4.15 (forks 2.4.14) - 2026-11-03 - in-kernel sub-views of emulated Half (OpenCL) and packed 4-bit views (OpenCL, Velocity, Wasm) start at the right element; ArrayView.Cast throws on a misaligned start and counts bits for packed views; WebGL: 64-bit sub-views at a nonzero element; ICanvasRenderer sizes the canvas to the frame; OpenCL: aligned 16 / 8-byte struct loads and stores are vector accesses; WebGPU: AsAligned16 int4 / uint4 views load as vec4; a nested struct field of a struct element loads and stores on WebGPU and WebGL; WebGPU: plain loads and stores of an atomic view field compile; an invalid shader fails the readback; WebGL: Atomic.Add it cannot emulate throws, a buffer first written by a device copy reads as its real type, GL errors throw

- Release sweep (RTX 4070, Chrome 156, all lanes, code = 5.4.15): 7,700 test cases, 7,125 passed, 575 skipped, 0 failed (46m07s; 5.4.14 was 7,032/0/568 in 48m00s). Against the 5.4.12 gate no test is gone; against the 5.4.15-local.5 sweep nothing changed outcome and the 9 new cases are CanvasRenderer_SizesTheCanvasToTheFrame on 9 lanes. Real-hardware check of the consumer stack: SpawnDev.AI.Server 1.4.0-local.18 on 5.4.15-local.5 passed Vertex's GPU category on an RTX 2060 (sm_75), 77/0.

- 5.4.15 (the canvas fix, after local.5): `CanvasRenderer_SizesTheCanvasToTheFrame` (a 96x37 then a 40x200 frame to an unsized canvas; canvas size and bottom-right pixel checked): passes on the 4 browser lanes (WebGPU, WebGPU without subgroups, WebGL, Wasm), skips on desktop. Red with the old renderers on all 4: "after presenting a 96x37 frame the canvas is 300x150".
- **FIXED (WebGPU, WebGL, Wasm / CPU renderer): `ICanvasRenderer.PresentAsync` sizes the attached canvas to the frame.** No renderer set the display canvas's `width` / `height`, so a frame presented to a canvas the caller had not sized landed on the default 300x150 drawing buffer: the top-left 300x150 of a 960x889 frame, stretched by CSS (Riker, AssistZ). The canvas is resized only when the frame size changes; CSS still sets the displayed size. The renderer takes its own canvas handle from its 2D context, so disposing the wrapper passed to `AttachCanvas` stays fine.
- 5.4.15-local.5 sweep (RTX 4070, Chrome 156, all lanes, 45m04s): 7,691 test cases, 7,121 passed, 570 skipped, 0 failed. Against the local.4 sweep no test is gone; the only change is `CudaTests.Tests_MemoryPressure_ReclaimsIdleMemoryBeforeAllocating` failed -> passed (the card was shared then, as noted there); the 18 new cases are this release's two tests on 9 lanes.
- 5.4.15-local.5 (forks 2.4.14-local.3): found by Tuvok through SpawnDev.ILGPU.ML's batch decoder (F16 KV cache sliced per sequence in the kernel; on OpenCL batched steps gave NaN logits and CL_INVALID_COMMAND_QUEUE). `EmulatedSubWordView_InKernelSubView_ReadAndWriteInPlace` (Half / BFloat16 / FP8 E4M3 / E5M2 sub-views at 261 and 1000 made INSIDE the kernel, read + write, everything outside checked) and `PackedQUInt4_InKernelSubView_ReadsItsOwnElements` (sub-views at 262 and 1000): 28 passed on all 9 lanes. Red-checked: before the fixes the packed test failed on Wasm, Velocity and VelocityScalar2 ("got 7, expected 13 (element 524 holds 7)"); with the OpenCL change reverted both fail on OpenCL ("Half in-kernel SubView(261, 1000) on OpenCL, element 261: got 7, expected 2").
- **FIXED (OpenCL without `cl_khr_fp16`, which includes NVIDIA; forks): an emulated Half sub-view made inside a kernel (`view.SubView(off, n)[i]`) read and wrote element 2 * off + i.** The element address was `&base[idx]` on the `float*` the emulated Half computes in, so it stepped 4 bytes per element. A load or store of that address was right (it is emitted from the remembered base and index), but an address that became the base of another one carried the doubled offset. It is now computed in half units, `(float*)((half*)base + idx)`. The kernel-argument twin of this was fixed in 5.4.13.
- **FIXED (OpenCL, Velocity, Wasm; forks + wrapper): a packed 4-bit (`QInt4` / `QUInt4` / `Float4E2M1`) sub-view made inside a kernel read element 2 * off + i.** OpenCL used the nibble index as a byte index (`&base[idx]` on `uchar*`; now `&base[idx >> 1]`); Velocity and Wasm, whose packed addresses count nibbles (2 * byte + index), doubled an address that already counted nibbles. CUDA, WebGPU, WebGL and CPU were right. As on the host, a packed sub-view must start on a byte (an even element).
- 5.4.15-local.4 sweep (RTX 4070, Chrome 156, all lanes, 54m38s): 7,673 test cases, 7,102 passed, 570 skipped, 1 failed. Against gate5412.trx no test is gone; changed: WebGL ManyViews' skip (local.1) and `CudaTests.Tests_MemoryPressure_ReclaimsIdleMemoryBeforeAllocating` ("free device memory fell to 74 MiB"). That test fills the card to within 1 GB of full while another process (an interactive Chrome, 1.2 GB, 34% GPU) was allocating; alone it failed the same way on the local.4 code AND on the unchanged local.3 code (0 MiB), so it is the shared card, not this change. To re-run on a quiet card.
- 5.4.15-local.4 (forks 2.4.14-local.2): found by Tuvok reading ArrayView.Cast (2026-11-02). `ViewCast_*` (4 tests) on all 9 lanes: 36 passed, 0 failed. Red-checked: against local.3 on CPUTests the misaligned-start and packed tests fail with the old Cast ("returned a view of Length 2 instead of throwing", "an 8-nibble view .Cast<byte>() has Length 8, expected 4"); with the WebGL change reverted, both 64-bit tests fail on WebGLTests ("long[0] = 0x3030303020202020, expected 0x4040404030303030").
- **FIXED (every backend, host side; forks): `ArrayView.Cast<T2>()` on a view that does not start on a whole `T2` silently started EARLY.** The new start index was `Index * ElementSize / NewElementSize` in integer division, so a `float` view at element 1 `.Cast<long>()` began at float 0 and every element read through it was shifted by 4 bytes (on a device the same view is a misaligned pointer). It now throws `ArgumentException` naming the offset; cast the whole view, then take the sub-view in `T2` units. Code that hits the exception was reading the wrong data before.
- **FIXED (every backend, host side; forks): `ArrayView.Cast<T2>()` of a packed 4-bit view (`QInt4`, `QUInt4`, `Float4E2M1`) counted nibbles as bytes.** `ElementSize` of a packed type is 1, so N nibbles cast to `byte` gave a view of N bytes (twice the data, running past the buffer) and a sub-view at nibble 2k started at byte 2k instead of k. Cast now works in bits (`BitsPerElement`); whole-byte types are unchanged.
- **FIXED (WebGL): a 64-bit (`long` / `ulong` / `double`) sub-view at a nonzero element read the wrong elements.** WebGL emulates a 64-bit element as two texels, and the view's element offset (`u_paramN_offset`) was added to the texel index unscaled, so element 0 of a sub-view at element k was read from element k/2 (half an element early for odd k). Stores were right (the worker places them at `Index * ElementSize` bytes). Found by `ViewCast_FloatSubViewToLong_StartsAtTheRightElement`; `ViewCast_LongSubViewAtOddElement_ReadsItsOwnElements` covers a native `long` buffer.
- 5.4.15-local.3 (forks 2.4.14-local.1): found through SpawnDev.ILGPU.ML's Q4_K decode GEMV (Tuvok 2026-11-02; Data asked for the OpenCL change): 128-bit loads took it from 135 to 411-460 GB/s on CUDA, ~10% on OpenCL, ~1% on WebGPU. `VectorAccess_AlignedStructs_LoadStore_Correct_AndVectorOnOpenCL` and `VectorAccess_MisalignedStruct_StaysScalar_AndCorrect` (+ `AsAligned16_StructOf4_SumsCorrectly`) on all 9 lanes. Red-checked on OpenCL: without the codegen change the aligned test fails (no `global float4*` in the kernel); without the alignment gate the misaligned test fails on NVIDIA with "OpenCL error: -9999" at the synchronize (the undefined behaviour the gate exists for). The OpenCL lane in full: 832 cases, 771 passed, 61 skipped, 0 failed (16m18s); against the 5.4.12 gate no test is gone or changed outcome (+11 = later versions' new tests, two of them this version's). Both WebGPU lanes in full (WGSL changed): 1,669 cases, 1,645 passed, 24 skipped, 0 failed (12m20s); the WebGL lane in full (GLSL changed): 853 cases, 665 passed, 188 skipped, 0 failed (7m42s); against the 5.4.12 gate no test is gone and none changed outcome except WebGL ManyViews (passed -> skipped in 5.4.15-local.1). Red-checked on WebGPU: without the nested-field change the misaligned test fails; on WebGL it failed before its fix (invalid GLSL).
- **NEW (OpenCL; forks): a global load or store of a struct of four (two) 32-bit fields of one type (float / int) whose address is aligned to its size is ONE `float4` / `int4` (`float2` / `int2`) access**, unpacked into (built from) the fields: what PTX does with `ld.v4` / `st.v4`. Before, the OpenCL backend dereferenced the struct pointer and the driver issued four 32-bit accesses, so `AsAligned16()` (and any aligned `F4`-style view) bought nothing on OpenCL. Decided by the pointer alignment analysis PTX uses (now computed by the OpenCL backend at O1 and above; global views are 16-byte aligned: an element index is in whole elements from the buffer start), never by the type alone: a 16-byte struct at a 4-byte-aligned address (a field of a 20-byte element) stays scalar, because an unaligned vector access is undefined in OpenCL C. Shared and private memory keep scalar accesses (their arrays are not declared vector-aligned).
- **NEW (WebGPU): `AsAligned16()` on a view of a struct of four `int` / `uint` binds it as `array<vec4<i32>>` / `array<vec4<u32>>`**, one 128-bit load or store, as four-`float` structs already did (`array<vec4<f32>>`). Opt-in through the `AsAligned16()` call, as before.
- **FIXED (WebGPU): loading or storing a nested struct field of a struct element (`var v = buf[i].Inner;`, `buf[i].Inner = v;`) produced invalid WGSL.** WGSL structs are flattened (every leaf is a `field_N`), so the field address became a pointer to the nested struct's FIRST leaf and the load `let v : struct_N = *p;` assigned an `f32` to a struct (Dawn rejects the pipeline). Such an address is now a (struct, first field, field count) triple: a load assembles the nested value from its flattened fields, a store writes them, a field address inside it offsets into it.
- **FIXED (WebGL): the fields of a nested struct loaded from a struct element (`buf[i].Inner.A`) read as the view's buffer alias, 0 and `u_paramN_length`** (invalid GLSL: "cannot convert from 'uniform highp int' to 'highp float'"). The view-parameter detection of `GetField` traced through the load and the field address back to the view parameter; a value loaded through a field address is element data.

- 5.4.15-local.1: found through SpawnDev.ILGPU.ML (Tuvok 2026-11-01: the face decode kernel's counter, then the batch decoder's candidate slots on WebGL). Red-checked: without each fix its test fails on its lane (WebGPU readback returned the old buffer; WebGPU pipeline invalid under Tint; WebGL counter 0). `AtomicIntBuffer_AppendSlotAndPlainStore_MatchesOracle` on all 9 lanes: 8 passed, WebGL skipped by refusing the kernel. The WebGPU, WebGPUNoSubgroups and WebGL lanes in full (RTX 4070, Chrome 156): against the 5.4.14 gate no test is gone and one changed outcome, `ManyViews_11Views_HeightmapPattern_Test` on WebGL: it had PASSED on wrong output (its kernel allocates slots with `Atomic.Add`; WebGL gave every thread slot 0 and the test checked one value), and WebGL now refuses that kernel. The test now requires exactly one vertex per thread (red-checked on the old WebGL output) and passes on the other 8 lanes. WebGPU 823 passed / 12 skipped, WebGPUNoSubgroups 814 / 12, WebGL 660 / 187 plus that one.
- 5.4.15-local.2: found through SpawnDev.ILGPU.ML's DeviceVectorIndex on WebGL (Tuvok 2026-11-01). `KernelOutput_AfterTwoGrowthsAndManySmallHostWrites_IsWritten` (its exact buffer sequence): red on WebGL before (9,997 of 10,000 outputs left at 0, no error), green on all 9 lanes after; the WebGL lane in full: 661 passed, 188 skipped, 0 failed, no test gone, and no GL error left pending before any dispatch in the whole lane.
- **FIXED (WebGL): a buffer whose first use was a device copy, scatter or memset kept a FLOAT texture, and a kernel reading it as int / uint silently wrote nothing.** Such a buffer was created in the worker with the default type before any kernel bound it; a later kernel bound an `isampler2D` to the `R32F` texture, the draw failed with `INVALID_OPERATION`, and its transform feedback read back as "nothing stored", so every output kept its old value. The buffer's texture is now re-created in the type the kernel reads it as, from the same bytes.
- **FIXED (WebGL): a GL error during a dispatch or a texture upload is an exception, never silent zeros.** A failed draw throws ("the kernel draw failed (INVALID_OPERATION over N vertices)") with each bound buffer's shader sampler type next to its texture format; a failed texture upload (`OUT_OF_MEMORY`) marks the buffer, and a dispatch that binds it throws. Errors left by earlier calls are reported in the console instead of being discarded.
- **FIXED (WebGPU): a view parameter used with `Atomic.*` AND plain loads / stores produced an invalid pipeline when the view is a struct field - `ArrayView1D<T, Stride1D.Dense>` is one.** The binding is declared `array<atomic<T>>`, but the plain accesses were emitted as `*p = v` / `*p` (an `i32` assigned to an `atomic<i32>`), which Chrome's Tint rejects; naga accepts it. The atomic scan records struct-field atomics per field, and the check that routes plain accesses to `atomicStore` / `atomicLoad` only looked at whole parameters. Also covers emulated 64-bit atomic fields. 5.4.9 fixed the same shape for `ArrayView<uint>` / `ArrayView<float>` (bitcasts).
- **FIXED (WebGPU): an invalid shader no longer reads as a kernel that ran.** The browser only warns about an invalid pipeline, the launch returns and the kernel does nothing; shader errors were raised only by `SynchronizeAsync`, so code whose readback is its fence (no sync before `CopyToHostAsync`) got the buffer's OLD contents back as the result. Every WebGPU readback now raises the pending shader error (`InvalidOperationException` naming the shader and the WGSL error), the same check `SynchronizeAsync` makes. Test: `WebGPU_InvalidShader_FailsTheReadbackWithoutASync`.
- **FIXED (WebGL): `Atomic.Add` that the WebGL emulation cannot do throws `UnsupportedKernelFeatureException` instead of giving a wrong answer.** WebGL2 has no atomics; `Atomic.Add` is emulated by summing each thread's 32-bit integer increment into element 0 of the view after the draw. It silently returned 0 as the old value (a slot allocator put every item in slot 0), dropped the add on a buffer the kernel also stores to, summed float bits as integers, and piled `Atomic.Add(ref hist[bin], 1)` into bin 0. Each of those now throws at compile time naming the reason; the one shape it can do (unused result, int / uint, element 0 of an atomic-only view) is unchanged. Declare `RequiresAtomics = true` to keep such kernels off WebGL.

## 5.4.14 (forks 2.4.13) - 2026-10-31 - packed 4-bit sub-views passed to kernels start at the right element; packed 8-bit dot products (dp4a / dot4I8Packed)

- Release sweep (RTX 4070, Chrome 156, all lanes, code = 5.4.14-local.2): 7,600 test cases, 7,032 passed, 568 skipped, 0 failed (48m00s; 5.4.13 was 6,987/0/559 in 49m17s). No test changed outcome and none is gone; the 54 new cases are this release's regression tests. Released for SpawnDev.ILGPU.ML's W8A8 attention (Tuvok): Wan 2.2 Turbo in Chrome WebGPU, transformer 5.0 s to 3.9 s per step.
- 5.4.14-local.2 (forks 2.4.13-local.2): the packed dot product. `PackedDot_*` on all 9 lanes: 22 passed, 7 skipped (the benchmark is WebGPU-only), 0 failed. Both WebGPU lanes in full (the WebGPU shader cache key changed): 1,660 test cases, 1,636 passed, 24 skipped, 0 failed; against the 5.4.13 gate no test is gone or changed outcome (+12 = this version's new tests). The first full WebGPU run failed the three `PrecompiledShaders_*` key-drift guards: the runtime lookup profile (`ProfileForThisBackend`) lacked the new feature that `CapabilityProfiles.FromAccelerator` had; fixed.
- **NEW (every backend; forks): `IntrinsicMath.Dot4I8Packed(uint a, uint b, int acc)` and `Dot4U8Packed(uint a, uint b, uint acc)`**, the dot product of four packed signed / unsigned 8-bit integers plus an accumulator (byte 0 is the lowest byte), wrapping on 32-bit overflow. CUDA sm_61+ runs it as one `dp4a.s32.s32` / `dp4a.u32.u32`, WebGPU as `dot4I8Packed` / `dot4U8Packed` when the browser's WGSL compiler has the `packed_4x8_integer_dot_product` language feature (read from `navigator.gpu.wgslLanguageFeatures` when the accelerator is created; part of the shader cache key), and every other backend (CPU, Velocity, OpenCL, Wasm, WebGL, and WebGPU without the feature) as an exact four-term multiply-add (`IntrinsicMath.Dot4I8PackedSoftware` / `Dot4U8PackedSoftware`, which sign-extend with `((byte ^ 0x80) - 0x80)`: a shift into the sign bit is undefined in GLSL ES); all give the same bits. The two calls are `[IntrinsicImplementation]` methods with a mapping on every backend, so the call survives the frontend inliner to reach the backend. `accelerator.Capabilities.PackedInt8DotProduct` says whether the native instruction is used. `WebGPUBackend.ForceEmulatedPackedInt8Dot` (test switch) forces the WGSL expansion. For SpawnDev.ILGPU.ML's 8-bit attention (Tuvok). Tests `PackedDot_Dot4I8AndU8_MatchHost` (4,096 cases, edge bytes -128 / 127 / 255, accumulators that overflow both ways, against an independent host oracle), `PackedDot_CapabilityMatchesGeneratedCode` (dp4a in the PTX on sm_61+, dot4I8Packed in the WGSL exactly when the feature is reported, the forced expansion gives the same results; it failed on CUDA and WebGPU while the call was still being inlined) and the WebGPU micro-benchmark `PackedDot_WebGPU_NativeVsExpansionBenchmark`: RTX 4070, Chrome 156, 1M threads x 1024 iterations x 16 MACs: dot4I8Packed 2.90-2.95 ms, the expansion 4.33-4.49 ms, the same loop in f32 3.50-4.88 ms.

- 5.4.14-local.1 (forks 2.4.13-local.1): the CUDA, OpenCL, Velocity, VelocityScalar2, CPU and Wasm lanes in full (RTX 4070): 5,018 test cases, 4,672 passed, 346 skipped, 0 failed (44m14s); each lane is its 5.4.13 gate count plus the three new tests, no test changed outcome. The new tests plus every QInt4 / FP4 / Int4 test on all 9 lanes: 295 cases, 265 passed, 30 skipped, 0 failed.
- **FIXED (CUDA, OpenCL, Velocity, Wasm; forks): a sub-view of a packed 4-bit view (`QInt4`, `QUInt4`, `Float4E2M1`) at a nonzero offset read and wrote the wrong elements and could write past the view into neighbouring buffers** (listed as KNOWN in 5.4.13). Two elements share a byte, but every byte address of a view was `Index * ElementSize`, and `ElementSize` is 1 for these types, so a sub-view at element k started at byte k instead of k / 2. `ArrayView.LoadEffectiveAddress` (the pointer CUDA and Velocity pass to a kernel, and the CUDA / Velocity / CPU copy addresses), the OpenCL kernel argument mapping and copy offsets, and the Wasm sub-view offsets now count bits. WebGPU and WebGL already did, and the CPU accelerator's own element access was right. A device pointer cannot start inside a byte, so `SubView` of a packed view now throws `ArgumentOutOfRangeException` at an odd element offset, on every backend. OpenCL's packed store (`_qint4_store`) also took its 32-bit word as `(atomic_uint*)base + (index >> 3)`, a misaligned atomic once a view starts on an odd byte (CL error -9999 on NVIDIA); it now finds the word from the element's absolute nibble address. Also fixed on OpenCL: a copy between a host view and a device view took its length from the whole host buffer rather than the view. Tests `PackedSubView_EvenOffsets_ReadMatchesHost` (QInt4 and FP4 reads through sub-views at 0, 2, 1024 and 3000), `PackedSubView_EvenOffsets_WriteInPlace` (chunked in-place writes and a neighbouring buffer that must not change; the packed-store backends) and `PackedSubView_OddOffset_Throws`: before the fix, reads and writes were wrong on CUDA, OpenCL, Velocity, VelocityScalar2 and Wasm (`SubView(2, 1000)` element 0 read element 4), and no backend threw.

## 5.4.13 (forks 2.4.12) - 2026-10-30 - Velocity: O2 (the default) no longer runs loop-invariant code inside loops; OpenCL: a Half sub-view passed to a kernel no longer writes past its end

- Release sweep (RTX 4070, Chrome 156, all lanes, code = 5.4.13-local.3): 7,546 test cases, 6,987 passed, 559 skipped, 0 failed (49m17s; 5.4.12 was 6,977/0/559 in 45m25s). No test changed outcome and none is gone; the 10 new cases are this release's regression tests. SpawnDev.ILGPU.ML's full gate on the same code (Tuvok): 7,264 passed, 0 failed, 259 skipped; the OpenCL SD merge is exact.
- 5.4.13-local.3 (forks 2.4.12-local.2): `EmulatedSubWordView_SubViewArguments_ReadAndWriteInPlace` on all 9 lanes (9 passed, 0 failed); red on OpenCL before the fix.
- **FIXED (OpenCL without `cl_khr_fp16`, which includes NVIDIA; forks): a `Half` sub-view passed to a kernel started at twice its offset, so the kernel read and wrote the wrong elements and wrote past the view into the rest of its buffer and into neighbouring buffers.** OpenCL kernels take each view as a pointer parameter, and the code maps it to the view's field by adding the sub-view's element offset. The cast to the field type came before the add, and the emulated Half field is `global float*`: `(global float*)view_0 + offset` stepped 4 bytes per 2-byte element. FP8 had the opposite mismatch, a `global float*` parameter and a `uchar*` field, and came out right only because of that same cast order. Every emulated view parameter is now declared by its storage type (`half`, `ushort` for BFloat16, `uchar` for FP8, FP4 and the packed 4-bit integers), and the offset is added before the cast. Found by Tuvok: SpawnDev.ILGPU.ML's SD merge blends a 50.6M-element Half tensor in 2^24-element `SubView` chunks and corrupted other tensors on OpenCL (CUDA was right; one launch over the whole tensor was right). Test `EmulatedSubWordView_SubViewArguments_ReadAndWriteInPlace` (Half, BFloat16, FP8 E4M3 / E5M2 sub-views at 261 and 1000, read through one and written through another, everything outside them checked): on OpenCL before the fix, element 261 of the Half destination was untouched.
- KNOWN, not fixed in this release (fixed in 5.4.14): a sub-view of a packed 4-bit view (`QInt4`, `QUInt4`, `Float4E2M1`) at a nonzero offset addresses the wrong bytes on every backend (the offset is applied as bytes, not nibbles), and an odd offset has no byte address at all. Use offset 0. Plan: even offsets map to byte offset / 2 on every backend, an odd offset throws at `SubView`; tests on all 9 lanes.
- 5.4.13-local.2 (forks 2.4.12-local.1, unchanged): depends on SpawnDev.SpawnJS 3.0.7 (was 3.0.5): 3.0.6 made wrappers cheap with `EnableIDisposableWatcher` on (the watcher cost 250 ms to 3 s per GPU call in SpawnDev.Codecs' browser suite), and 3.0.7 fixes `MediaDevices.GetUserMedia(bool, bool)` in trimmed apps.
- 5.4.13-local.1 (forks 2.4.12-local.1): the VelocityTests, VelocityScalar2Tests, VelocityLocalLimitTests and OptimizationLevelO2Tests lanes: 1,641 test cases, 1,526 passed, 115 skipped, 0 failed (27m03s); against the 5.4.12 gate no test is gone or changed outcome, and the one new case is the regression test. CUDA and OpenCL code is unchanged (the SpawnDev.Codecs BC7 encoder's PTX is byte-identical, its OpenCL identical except type numbering).
- **FIXED (Velocity at `OptimizationLevel.O2`, the default since 5.4.9; forks): loop-invariant values ran once per loop iteration, so O2 was up to 1.76x slower than O1.** O2's code placement puts each value at the common dominator of its uses, which is inside a loop whenever all the uses are. It moved back into the innermost loop everything `LoopInvariantCodeMotion` had just hoisted out. ptxas and the OpenCL compiler hoist that code again, so CUDA and OpenCL never showed it. Velocity's IL runs as placed. In SpawnDev.ILGPU.ML's naive Conv2D kernel, the output column `r % outW` (an integer remainder per lane) and about 20 address multiplies ran on every kx step: style-mosaic's 16 Conv nodes took 4.3 s at O2 against 2.5 s at O1 (Tuvok). Code placement has a new option, `CodePlacement.KeepValuesOutOfLoops`, that never moves a value into a loop that does not already contain it, and the Velocity backend turns it on (`Optimizer.AddBackendOptimizations` has an overload that takes it). It stays off for the other backends: on CUDA, keeping the values out of loops made the BC7 encoder slower at O2 (5.0 to 5.7 ms), because ptxas makes better use of the shorter live ranges. On Velocity, style-mosaic (224x224, warm) now takes 2.6 s at O2, down from 4.3 s (O1 2.5 s; Tuvok, ML on 5.4.13-local.1), and the conv kernel at O2 runs as fast as at O1 (residual 3x3 at 56x56x128: 264 to 151 ms, O1 147 to 163; 9x9: 184 to 104 ms, O1 102), and a 262,144-key radix sort runs 7 % faster on Scalar2 and 10 to 20 % faster on Vector128. Test `OptimizationLevelO2Tests.O2_NaiveConv_NotSlowerThanO1_VelocityVector128` times the kernel at O1 and O2 in one process (interleaved, best of 5, fails above 1.3x) and checks both against the host. Without the fix it failed at 1.58x.
## 5.4.12 (forks 2.4.11) - 2026-10-29 - CUDA / OpenCL: a loop exit no longer reads the back edge's phi temporaries; every IR backend: sub-word conversions and return values keep their sign, multiplied / shifted loops unroll the right number of times; WebGPU: a loop that starts with a switch compiles, an if-arm that goes back to its loop's header no longer runs the code after the if; Velocity: loops that exit from both arms of an if, and kernels of more than 65,536 values

- Release sweep (RTX 4070, Chrome 156, all lanes, `6d4f1fd`): 7,536 test cases, 6,977 passed, 559 skipped, 0 failed (45m25s; the 5.4.12-local.4 sweep was 6,921/0/559 in 47m31s). No test changed outcome and none is gone; the 56 new cases are this release's regression tests. Found and verified with SpawnDev.Codecs (Geordi): the CELT encoder byte-identical to libopus on CUDA, OpenCL, Velocity, WebGPU and Wasm, and every Codecs lane green (desktop on local.8, browser on local.9).
- 5.4.12-local.9 (forks 2.4.11-local.8): the WGSL loop-header switch fix (`54a81d7`); `LoopHeaderSwitch_DoWhileStartingWithASwitch_MatchesHost` on all 9 lanes (9 passed, 0 failed); the WGSL of all 480 SpawnDev.Codecs kernels: exactly the 5 with exit-less loops change, none has an exit-less loop now.
- 5.4.12-local.8 (forks 2.4.11-local.7): the return-value sign fix (`6aa4f62`); the 10 `SubWord*` tests on all 9 lanes: 90 passed, 2 skipped, 0 failed; the Velocity, VelocityScalar2 and Wasm lanes: 2,362 passed, 158 skipped, 0 failed (27m00s), each lane its earlier count plus the 3 new tests, no test changed outcome.
- 5.4.12-local.7 (forks 2.4.11-local.6): the CUDA, OpenCL, WebGPU, WebGPUNoSubgroups and WebGL lanes (RTX 4070, Chrome 156, `9a157b5`): 4,125 test cases, 3,803 passed, 322 skipped, 0 failed (about 22 min); the Velocity, VelocityScalar2 and Wasm lanes passed on the trip-count change (2,355 passed, 158 skipped, 0 failed), and `EdgePhiBindings_*` on all 9 lanes.
- 5.4.12-local.6 (forks 2.4.11-local.5): `ComparisonArithmetic_NegNotAddOfComparisons_MatchHost` on all 9 lanes (11 test cases, 0 failed); the frontend change touches only a neg / not of a comparison.
- 5.4.12-local.5 (forks 2.4.11-local.4): the VelocityTests, VelocityScalar2Tests and VelocityLocalLimitTests lanes (the code generation that changed): 1,628 test cases, 1,513 passed, 115 skipped, 0 failed (20m36s); both Velocity lanes passed their local.4 counts, no test changed outcome.
- 5.4.12-local.4 (forks 2.4.11-local.3): full sweep, all lanes (RTX 4070, Chrome 156): 7,480 test cases, 6,921 passed, 559 skipped, 0 failed (47m31s; 5.4.11 was 6,877/0/558 in 43m56s). Each lane passed its 5.4.11 count plus this release's new tests; no test changed outcome.
- 5.4.12-local.3 (forks 2.4.11-local.2): the CUDA, OpenCL, Velocity, VelocityScalar2 and Wasm lanes (RTX 4070): 4,141 test cases, 3,869 passed, 272 skipped, 0 failed (39m30s); each lane passed its 5.4.11 count plus the four new tests (`LoopExits_*` x2, `StructView*` x2), no test changed outcome.
- 5.4.12-local.2 (forks 2.4.11-local.1, unchanged): the WebGPU, WebGPUNoSubgroups and WebGL lanes (RTX 4070, Chrome 156): 2,462 test cases, 2,254 passed, 208 skipped, 0 failed (20m58s); each lane passed its earlier count plus the new tests; `StructViewMethod_LeftACall_MatchesHost` passes on all 9 lanes.
- 5.4.12-local.1 (forks 2.4.11-local.1): the Velocity, VelocityScalar2, WebGPU and WebGPUNoSubgroups lanes (RTX 4070, the lanes whose code generation changed): 3,246 test cases, 3,107 passed, 139 skipped, 0 failed (27m13s). Each lane passed its 5.4.11 count plus the two new tests; no test changed outcome.
- **FIXED (WebGPU): a loop whose header ends in a switch compiled to `loop { }` with no exit, which Tint rejects.** A do-while whose body starts with an inlined switch helper ends its loop header in a `SwitchBranch`. The WGSL structured walker emitted a loop header's body only for an if or unconditional terminator. For a switch it emitted the header's own values and silently dropped the switch, the rest of the body and the loop's exit test. The result was `loop { }` with no `break`. Tint rejects that ("loop does not exit"), so the kernel's pipeline was invalid in the browser; naga accepts it, so an offline naga screen passed. The header's switch now goes through the walker's switch emitter (arms to the merge, back edges as `continue`, exits as breaks), and the rest of the body follows from the merge. Any other header terminator now throws instead of vanishing. Found through SpawnDev.Codecs: libopus `icwrs` / `cwrsi` (`do { ...; i += CELT_PVQ_U(n - j, k); ... } while (j > 0)`, whose row start is a switch) in the CELT encoder's and decoder's band kernels. Of all 480 Codecs kernels' WGSL, exactly the 5 that had exit-less loops change (31 loops), and the other 475 are byte-identical. Test `LoopHeaderSwitch_DoWhileStartingWithASwitch_MatchesHost`: its kernel's WGSL failed Tint on local.8 and compiles with the fix; green on all 9 lanes.
- **FIXED (every IR backend; forks; a regression in 5.4.12-local.4 through local.7): a helper's `byte` / `ushort` return value with its top bit set came back sign-extended.** `return (byte)crc;` with crc = 0x95 was -107 in the caller. The frontend narrowed a return value to the return type with no sign (`ret` popped without `TargetUnsigned`, where arguments of unsigned parameter types have it). local.4's `CreateConvert` then widened an 8- or 16-bit conversion result by that result's own sign rather than by the sign the caller asked for, which comes from the managed type (a `byte` call result is zero-extended). A widening now always takes the requested sign, and `ret` narrows to an unsigned return type unsigned. Found through SpawnDev.Codecs (Geordi): `FlacCrcGpu.Compute8` returns the header CRC-8 as a `byte`, so every FLAC frame whose CRC-8 was 0x80 or more failed its CRC check (status 2) on CUDA and Velocity. local.1 and local.3 were right; local.4 through local.7 were wrong. Test `SubWordReturnValues_ReadByTheCaller_MatchHost` (inlined and non-inlined `byte` / `ushort` / `sbyte` / `short` helpers, read as int / long and compared with a loaded byte): on local.7, Velocity got 8, 8, 5 and 10 of 16 threads wrong in the CRC, compare and two `ushort` cases.
- **FIXED (CUDA, OpenCL; forks): a conditional branch whose two edges bind different phis could give the second edge stale or garbage values.** A loop latch such as `sp--; if (sp == 0) break;` binds the loop header's phis on the back edge and the exit block's phis on the exit edge, from the same values. A value that passes through the loop unchanged binds to itself on the back edge, so it is first saved to a temporary. The PTX and OpenCL code generators emit one edge's moves and then the other's, and they kept the first edge's temporaries for the second edge, which does not run the first edge's moves. The exit read registers that only an earlier pass over the back edge had written, or that nothing had written: stale or garbage values (the same PTX gave different garbage from run to run), and a kernel whose loop then never ended. The temporaries are now dropped between the two edges. Also fixed in OpenCL: a `switch` emitted its phi moves after the switch statement, where no case runs them, so a case that jumps straight to a block with phis (`case 2: break;` with a value set before the switch) read stale values. Each case now binds its own edge's phis before its `goto`. Found through SpawnDev.Codecs: the CELT band encoder (`quant_partition` as an iterative loop) corrupted its range coder state and hung on CUDA and OpenCL, while Velocity and the CPU accelerator matched libopus. Inserting debug writes moved the bug around, and a dataflow check of the PTX for registers read before any write found it. Tests `EdgePhiBindings_LoopLatchExit_MatchHost` (8 stage sequences) and `EdgePhiBindings_SwitchCaseToPhiBlock_MatchHost`: their kernels and data on 5.4.12-local.6 were wrong for 5 of 8 sequences on CUDA and OpenCL (stale values, and garbage that changed from run to run) and for all 14 selector-2 / 3 threads of the switch on OpenCL; green on all 9 lanes now.
- **FIXED (every IR backend; forks): a loop whose counter is multiplied, divided or shifted could unroll the wrong number of times, or fail to compile.** The loop unroller takes such a loop's trip count from `InductionVariableBounds.TryGetTripCount`, which worked on magnitudes. It miscounted negative sequences whose bound is a power of two: `for (x = -1; x > -1024; x *= 2)` ran 11 times unrolled, where IL runs it 10 times, a silent wrong result. It also took `Math.Abs` of a bound of `int.MinValue`, which threw an `OverflowException` at compile time, and for a factor of 1 or an end of 0 its counting loop could not finish. The trip count of such a loop now comes from running the loop's own 32-bit arithmetic, signed or unsigned as the IR's update and compare are. A loop that has not ended after 64 steps is not unrolled; linear loops are computed as before, in 64-bit arithmetic. Found through SpawnDev.Codecs: CELT encoder stage kernels with constant arguments did not compile. Test `MultiplicativeLoops_TripCount_MatchHost` (8 loops, multiply / divide / signed and unsigned shift, bounds at the power-of-two and `int.MinValue` edges): before the fix, the same loops in a probe miscounted on Velocity (2) or failed to compile (4).
- **FIXED (every backend that compiles kernels, seen on Velocity; forks): `-(c ? 1 : 0)` and `~(c ? 1 : 0)` of a comparison were the logical not.** Roslyn keeps `c ? 1 : 0` as the raw comparison (`clt` / `cgt` / `ceq` push an int32 0 or 1), so `-(a < 0 ? 1 : 0)` is `clt; neg` and `~(a < b ? 1 : 0)` is `clt; not`. The frontend held the comparison as a bool and made the IL `neg` / `not` a Neg / Not of that bool: Velocity computed 1 for `-(a < 0 ? 1 : 0)` with a >= 0 and 0 with a < 0, where IL gives 0 and -1. A unary neg / not now widens a bool operand to int32 first, as IL does. Found through SpawnDev.Codecs: libopus' `ec_laplace_encode` takes `s = -(val < 0)` for the sign, so the CELT encoder's coarse energy was wrong on Velocity. Test `ComparisonArithmetic_NegNotAddOfComparisons_MatchHost` (neg, not, add, sub, mul and shift of comparisons): before the fix, the same expressions in a probe were wrong for every thread on Velocity in the neg / not forms.
- **FIXED (Velocity, forks): a kernel with more than 65,536 IR values was invalid IL** ("Common Language Runtime detected an invalid program" at launch, on every Velocity device). Velocity compiles a kernel to one .NET method with a warp-wide local per IR value, and IL has at most 65,536 locals (`ldloc` takes a 16-bit index; ILGPU's emitter only asserted it in Debug builds). A value used only in its own block now takes a local from a per-type pool and gives it back after its last use in the block. Blocks are emitted once each, and every loop iteration recomputes a block's values before using them, so each block starts with the whole pool free. Values used by a phi, after their loop or in another block keep a local of their own, and so does a shared local that an alias carries past its block. Found through SpawnDev.Codecs: the CELT encoder, one thread per `celt_encode_with_ec` call. Tests `VelocityLocalLimitTests.Velocity_KernelWithMoreValuesThanIlLocals_MatchesHost_Vector128` / `_Scalar2`: one block of about 114,000 values from nested `AggressiveInlining` helpers. They were invalid IL before the fix and equal the host after.
- **FIXED (every IR backend: CUDA, OpenCL, Velocity, WebGPU, WebGL, Wasm; forks): conversions through 8- and 16-bit integer types could come out with the wrong sign.** IL keeps every sub-word value on the evaluation stack extended to 32 bits by its own type, and `conv.u8` / `conv.r.un` read that 32-bit value as unsigned. ILGPU's IR has no unsigned types, and `IRBuilder.CreateConvert` lost the sign of a narrow conversion's result in four ways. A same-type sign change was an identity, so `(int)(ushort)(short)x` sign-extended. The widening of a folded conversion took the inner conversion's source sign, so `(int)(short)(ushort)x` zero-extended (libopus' `SHL16`, `(short)(ushort)((ushort)a << shift)`). Two widenings of different signs folded into one, so `(long)(uint)(short)x` sign-extended to 64 bits. And a 32-bit conversion's sign won over the instruction's, so `(long)(uint)(int)l` sign-extended and `(long)(int)(uint)l` zero-extended. `CreateConvert` now widens an 8- or 16-bit conversion result by that result's sign and a 32- or 64-bit one by the requested sign, folds two widenings only when they extend the same way, and re-derives a narrowing whose sign changes. `conv.i1` / `u1` / `i2` / `u2` also push their result extended to 32 bits (`MakeConvert`), as sub-word loads already did, so the stack never holds a narrow value. The CPU accelerator runs the IL and was right. Found through SpawnDev.Codecs: the CELT encoder's pitch gain (`celt_rsqrt_norm`) was wrong on CUDA, OpenCL and Velocity. Test `SubWordConversionChains_MatchHost` (22 chains against the host): the same chains in a probe were 20 wrong on CUDA, OpenCL and Velocity before the fix and all equal after.
- **FIXED (`OptimizationLevel.O2`, CUDA / OpenCL, forks): a view inside a struct that was stored to local memory and loaded back was read as local memory.** The pointer address-space analysis gave a loaded value the address space of the pointer it was loaded through, not that of what was stored. So a struct holding a global view, kept in a local alloca (it is the `this` of a method left a call) and then passed by value to a helper, had its view inferred local. At O2, `InferKernelAddressSpaces` specialized the helper's parameter to local: CUDA read the global table with `ld.local` (an illegal memory access, confirmed with compute-sanitizer) and OpenCL read through a `__private` pointer (wrong values). A load of an address-space dependent type is now generic in every pointer it holds (`PointerAddressSpaces.TryMerge`), so no specialization assumes where it points. O1 does not run the inference and is unchanged. Found through SpawnDev.Codecs: the CELT band decode passes its packed mode tables (`CeltModeGpu`) into non-inlined helpers; with the fix all 10 CELT decoder fixtures are bit-exact on CUDA and OpenCL. Test `StructView_ByValueThroughHelpers_MatchesHost`: CUDA faulted and OpenCL got 64 of 64 wrong before, green on all 9 lanes.
- **FIXED (WebGPU, WebGL): a method of a struct holding a view, left a call by the Inliner, generated an invalid shader.** A call the Inliner does not inline (`[MethodImpl(NoInlining)]`, or any call once the kernel's cumulative inlining budget of 2048 IL instructions is spent) takes the struct's address for `this`, so SSA construction keeps the struct in memory. The WebGPU and WebGL kernel transformers then inline the call (`InlineAddressParameterCalls`: a helper taking an address cannot be a WGSL / GLSL function), and no SSA pass ran after them: WebGPU wrote the struct as a WGSL `var` whose view field was an `i32` and then indexed that `i32` (naga: "Invalid sub-access into type"; Tint rejects the shader), and WebGL built a GLSL struct local from an undeclared view value and left the field loads out. Both transformers now run `SSAConstruction` and `LowerStructures` after the inlining. Found through SpawnDev.Codecs: the CELT band decode reads its packed tables through `CeltModeGpu.EBandsOf`, past the budget. Test `StructViewMethod_LeftACall_MatchesHost`: its WGSL failed naga before the fix and validates with it.
- **FIXED (Velocity, forks): a loop that leaves from both arms of an if / else hung, even with one thread.** `while (true) { if (s == 0) { ...; if (sp == 0) break; } else { ...; if (sp == 0) break; } }` never finished on Velocity (Vector128 and Scalar2, every optimization level). Velocity emitted the blocks in reverse post order, which put the first arm's exit block between two blocks of the loop body. Once no lane is left in a loop, its branch code jumps to the loop's first exit; that exit then fell through into the body, which jumped back to it, forever, with no lane active. Blocks are now emitted in an order that keeps each loop's members together (`VelocityMasks.EmissionOrder`: the blocks outside a loop that fall within its span move behind its last member). Found through SpawnDev.Codecs: the CELT band recursion (`quant_partition` as an explicit-stack loop) hung on Velocity and was bit-exact on the CPU accelerator. Tests `LoopExits_InBothArmsOfAnIf_MatchHost` and `LoopExits_ExplicitStackTreeWalk_MatchesHost`: both hung on both Velocity lanes before.
- **FIXED (WebGPU): an if-arm that went back to the loop's header could fall into the code after the if.** The WGSL structured walker takes, as the merge of an if inside a loop whose post-dominator is outside it, an arm that reaches the header (`ComputeIfMergeNode`'s fallback), even when the other arm goes back to the header on its own. That arm wrote its loop-carried values and ended without `continue`, so it ran the merge's code too. A back edge reached inside an arm now emits `continue;` (at the top level of the loop body the loop still continues by falling through to its end). Found through the same CELT recursion: in the explicit-stack tree walk the "pop and resume the parent" arm ran the "push the second child" code, and every walk deeper than one frame never ended (the test's iteration guard returned -1). Test `LoopExits_ExplicitStackTreeWalk_MatchesHost`: red on both WebGPU lanes before, green on all lanes (WebGL skips: scatter stores).

## 5.4.11 (forks 2.4.10) - 2026-10-29 - Wasm: ArrayView.Length in a helper function is the view's length, a byte or ushort widened to 64 bits or a float is unsigned; WebGL: a hoisted declaration no longer runs its value early, and a long kernel no longer overflows the browser's stack

- Release sweep (RTX 4070, all lanes, `a9d5f53`): 7,435 test cases, 6,877 passed, 558 skipped, 0 failed (43m56s; 5.4.10 was 6,849/0/558 in 57m32s). No test changed outcome; the 28 new cases are this release's regression tests.
- **FIXED (WebGL; forks): generating the GLSL of a long kernel could overflow the browser's stack** (`StackOverflowException` in `BuildConvertExpression` under `EmitIfBranch`, which takes the page's .NET runtime with it). Two recursions grew with the kernel's length: the GLSL structured walker emitted the continuation of every if and branch by a recursive call (N branches one after another nested N calls), and ILGPU's loop analysis (`Loops.StrongConnect`, Tarjan's SCC search, used by every backend) recursed once per block on the deepest path (355 frames for the SpawnDev.Codecs VP8 encoder wavefront kernel). The walker iterates over continuations and the SCC search keeps its own frame stack. The GLSL of all 430 Codecs kernels that generate is byte-identical before and after, and every one now generates on a 32 KB stack (Vp8EncodeWavefrontKernel overflowed 128 KB before). Found through SpawnDev.Codecs (Geordi): the WebGL VP8 transcode demo. Test `ShaderGenerationDepthTests.ThreeHundredSequentialBranches_GenerateOnASmallStack` (WebGL, WebGPU and Wasm on a 256 KB stack): the old GLSL generator overflowed it.
- **TESTS (PlaywrightMultiTest): a crashed page can no longer report later tests as passed.** A Blazor error now gives the next test a fresh page, `FATAL UNHANDLED EXCEPTION` marks the page's runtime dead, and a test whose row is unchanged after Run fails as "never ran". Ported from SpawnDev.Codecs (Geordi), where a stack overflow in the page froze it and every later test read its untouched row as PASS.
- **FIXED (WebGL): in a kernel with branches or loops, a value computed in a helper the WebGL generator inlines could be computed before its operands.** Multi-block kernels declare every variable at the top of `main`, and `TryEmitDeclaration` moved `type v = expr;` there with its initializer, so the first copy of `expr` ran at function entry, reading operands that still held 0, and the statement where the value belongs was skipped. Most values are pre-declared with a default and were not affected; the values of a helper ILGPU leaves as a call (the cumulative inlining budget is used up) and the GLSL generator then inlines itself were. A hoisted declaration now takes a default (a struct none) and the value is assigned in place. Found through SpawnDev.Codecs (Geordi): the AV1 16- and 32-point transforms (HalfBtf, `(long)w0 * in0 + (long)w1 * in1`) were wrong on WebGL from the first butterfly (`step[2]` = 0). Test `BackendInlinedHelper_InMultiBlockKernel_MatchesCpu` (the Codecs Av1ForwardAdst16 kernel against the CPU accelerator): red on WebGL before, green on all 9 lanes; WebGL lane 647 passed, 0 failed, 183 skipped.
- **FIXED (Wasm): a `byte` or `ushort` of 0x80 / 0x8000 or more widened to `long`, `ulong`, `float` or `double` came out sign-extended when it was read inside a helper function or through a sub-view.** The Wasm generator picks `i32.load8_u` over `i32.load8_s` only when it can trace the load to a kernel parameter declared `ArrayView<byte>` (the IR has one 8-bit integer type), so in a helper or through a sub-view the value arrived sign-extended in its i32, and the unsigned widening (`i64.extend_i32_u`) kept those high bits: 0xA1 became 0xFFFFFFA1. A conversion from an 8- or 16-bit source to a 64-bit or floating-point type now re-extends the source per its signedness first, as the 32-bit destination already did. Found through SpawnDev.Codecs (Geordi): `(ulong)buf[pos] << shift` in the VP8 bool decoder's fill helper put 0xFF bytes into its 64-bit window, so the VP8 keyframe decoder got nearly every Y pixel wrong on Wasm only. Test `SubWordWidening_InHelperAndSubView_IsUnsigned`: red on Wasm before (0xFFFF83F7 for 0x83F7), green on all 9 lanes; Wasm lane 835 passed, 0 failed, 43 skipped.
- **FIXED (Wasm): `ArrayView.Length` / `IntLength` in a helper that stays a call (not inlined) was 0.** A helper received a view as its pointer only, and its `GetViewLength` fell back to the constant 0, so `if (i < view.Length) view[i] = x` never stored and a bounds-checked write in any non-inlined helper was lost (the store of the kernel itself was fine). A view argument now passes its element count after its pointer, and the helper reads it: from a kernel view parameter, a sub-view, a choice of views, or the helper's own view parameter. A view whose length cannot be traced at the call (a phi of views) still passes 0, as before. Found through SpawnDev.Codecs (Geordi): on Wasm the VP8 / VP9 coefficient and keyframe encoders wrote all-zero bytes (their bool-coder helpers, `EncodeBool(ref state, outBuf, ...)`, are calls once the inlining budget is used) and the VP8 keyframe decoder produced a wrong Y plane, while every other backend was bit-exact. Test `RefStructState_ThroughNestedHelpers_MatchesHost` (a coder state passed `ref` through two non-inlined helpers that write a sub-view): red on Wasm before ("byte 0: 0, expected 77"), green on all lanes; Wasm lane 833 passed, 0 failed, 43 skipped.

## 5.4.10 (forks 2.4.9) - 2026-10-28 - CUDA: branches on thread-dependent values are no longer marked uniform at O2 (the 5.4.9 default)

- Release sweep (RTX 4070, all lanes, `546437e`): 7,407 test cases, 6,849 passed, 558 skipped, 0 failed (57m32s, with another test run sharing the PC for its first minutes; 5.4.9 was 6,831/0/557 in 47m13s). No test changed outcome; the 19 new cases are the divergent-branch tests. **Upgrade from 5.4.9 if you use CUDA.**
- **FIXED (CUDA at `OptimizationLevel.O2`, the default since 5.4.9; forks): kernels could compute wrong results because branches that differ between the threads of a warp were emitted `bra.uni`.** The PTX backend marks a branch uniform when ILGPU's `Uniforms` analysis (O2 only) calls its condition uniform, and ptxas may then evaluate the condition once per warp. The analysis followed data only: a phi of uniform values (a loop counter that threads leave at different iterations, `c ? 1 : 2` with a divergent `c`), an atomic's result and a load from one address all counted as uniform. Phis, atomics and loads are divergent now; an unconditional branch stays uniform. Found through SpawnDev.Codecs (Geordi) on 5.4.9: the CUDA JPEG Huffman kernels went wrong (8 of 84 encoder fixtures differ from Pillow, the decoder reports "a coefficient run passes the end of the block"); OpenCL and Velocity at O2 were right. Test `CudaTests.O2_PtxBranchesOnThreadDependentValues_AreNotUniform` (a loop counter, an atomic slot and a load of one word: 2, 1 and 1 conditional `bra.uni` before, none now) plus the run-time `DivergentBranch_OnLoopCounter_*` / `DivergentBranch_OnAtomicSlot_*` on every backend. Workaround on 5.4.9: `builder.Optimize(OptimizationLevel.O1)` (or `.Release()`).

## 5.4.9 (forks 2.4.8) - 2026-10-28 - WebGPU: plain loads and stores of a uint / float buffer that the kernel also updates with atomics compile; a workaround for an NVIDIA D3D12 driver miscompile of stores into function-scope arrays; WebGL: `ulong` compares are unsigned; every backend: a bool that folds to a constant can be turned into an int; `OptimizationLevel.O2`: a barrier race and OpenCL Half build failures fixed, and O2 is the default; Wasm: a memset between launches is ordered; OpenCL barriers fence local memory

- Release sweep (RTX 4070, all lanes, `68de46f`, O2 now the default): 7,388 test cases, 6,831 passed, 557 skipped, 0 failed (47m13s; 5.4.8 was 6,784/0/556 in 42m39s). No test changed outcome against the earlier green O2 sweep; the 9 new cases are `MemSetToZero_BetweenLaunches_IsOrdered`. Found and verified with SpawnDev.Codecs (Geordi): BC7 encode bc7enc-identical on WebGPU and correct on WebGL, Wasm GIF + WebP families 148 / 0.

- **BEHAVIOR CHANGE (forks): the default optimization level is `OptimizationLevel.O2`** (it was `Release`, O1, as in upstream ILGPU). O2 adds `IfConditionConversion` on every backend that compiles kernels, and on CUDA, OpenCL and Velocity kernel and local address-space inference, a second round of loop optimizations and aggressive code placement; CUDA also gets uniform analysis. Measured on an RTX 4070 (2026-10-27/28): a full sweep with O2 as the default passed (6,822 passed, 0 failed, 557 skipped) once the two O2 bugs below were fixed; the median test per lane took 0 to 5 % longer (WebGL 15 %); compiling the 434 SpawnDev.Codecs kernels took 12.8 -> 12.1 s (WGSL 1.7 -> 1.5, Wasm 8.4 -> 7.2, PTX 2.6 -> 3.3) and ptxas 25.2 -> 20.4 s (the big VP8 / VP9 / AV1 step kernels about 1.4 -> 0.7 s each); the Codecs BC7 encoder runs 31 % faster on CUDA (5.5 -> 4.2 ms at 1024x1024, 137 -> 75 registers: kernel parameters are typed global, so loads are `ld.global` instead of generic). `builder.Release()` or `builder.Optimize(OptimizationLevel.O1)` restores O1.
- **FIXED (OpenCL, forks): `Group.Barrier()` and group-level memory fences fenced only global memory.** They emitted `work_group_barrier(CLK_GLOBAL_MEM_FENCE)` (upstream ILGPU), and OpenCL orders only the address spaces the flags name, so shared memory written before the barrier was not guaranteed visible after it. They pass `CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE` now. NVIDIA fences everything at a barrier, so no test failed here; a driver that follows the flags could have.
- **TESTS: `PMT_DESKTOP_TEST_TIMEOUT_SEC` (default 1200) bounds one desktop test process** (`PMT_BROWSER_TEST_TIMEOUT_SEC` does the same for browser tests). It was a hard-coded 600 s, and the `VelocityScalar2Tests` radix sorts (94 to 445 s on a quiet lane) reached it when the cpu lane's other heavy tests overlapped them: two 5.4.9 sweeps failed five of them each.

- **FIXED (Wasm): `MemSetToZero()` (any synchronous memset) between two launches ran at once, under the kernel still running before it.** The Wasm memset filled the `SharedArrayBuffer` on the host immediately, while every other host write (`CopyFromCPU`, `CopyFromJS`) and device copy is queued after the dispatches before it. The earlier kernel's stores then landed on the zeros, and a kernel still reading the buffer read zeros. It now goes through the same ordered host-write queue when dispatches are pending, and fills at once otherwise. WebGPU, WebGL and the desktop backends already ordered it. Found through SpawnDev.Codecs (Geordi): the WebP lossless decoder zeroes its state at the start of each decode while the previous decode's kernels run, so every second decode on a reused decoder read garbage error codes (0x30010); the GIF encoder zeroes its histogram for each frame while the previous frame's median cut still reads it, and a count of 0 made Wasm trap "divide by zero" on animations. Test `MemSetToZero_BetweenLaunches_IsOrdered` (a whole buffer and a sub-view, three rounds): red on Wasm before (6 for 1), green on all 9 lanes; Wasm lane 830 passed, 0 failed, 43 skipped.
- **TESTS: a second full sweep with `OptimizationLevel.O2` as the default passed** (RTX 4070, 2026-10-28, uncommitted default): 6,822 passed, 0 failed, 557 skipped in 42m21s. The median test per lane took 0 to 5 % longer than at O1 (WebGL 15 %).
- **FIXED (`OptimizationLevel.O2`, CUDA / OpenCL / Velocity, forks): a load could move below a `Group.Barrier()`, a race.** O2's aggressive `CodePlacement` rebuilds each block bottom-up, so in `for (...) { shared[t] = x; Group.Barrier(); acc += shared[j]; Group.Barrier(); }` the add (the operand of the loop phi) and its shared load were placed first. `Movement` then checked the load's move against the memory values below it, but its sweep started one past the block's last memory value, the barrier that ends the body, and skipped it. The load landed after both barriers, where another thread may already have stored its next value. Velocity runs a group's warps one after another and got 191 of 192 outputs wrong; CUDA and OpenCL passed by running in near lockstep. The sweep now includes that value. Only `CodePlacement` uses `Movement`, and it runs only at O2, so O1 output does not change. Test `O2_BarrierLoop_SharedLoadStaysBetweenBarriers_VelocityScalar2` / `_VelocityVector128` (red before on both).
- **FIXED (`OptimizationLevel.O2`, OpenCL): every kernel that loads or stores an emulated `Half` failed to build.** At O2 buffer pointers are typed `global float*` (generic at O1), and `vload_half` / `vstore_half` with that pointer matched the generic and the global `half` overload alike: "call to 'vload_half' is ambiguous", `CL_BUILD_PROGRAM_FAILURE`. The pointer is now cast to a `half` pointer in its own address space. Test `OpenCLTests.O2_EmulatedHalf_LoadStore_Builds` (red before); the OpenCL lane at O1 is unchanged (743 passed, 0 failed, 60 skipped).
- **TESTS: `OptimizationLevelO2Tests`.** Every lane runs at the default O1. A full sweep with O2 as the default (RTX 4070, 2026-10-27) failed 50 tests that pass at O1: 42 OpenCL Half builds and 6 Velocity barrier kernels (the two fixes above; all 48 pass at O2 now), plus 2 more VelocityScalar2 radix sorts at the 600 s desktop per-test limit. CUDA, WebGPU, WebGL, Wasm and CPU had no new failures, and the median test took 0 to 7 % longer per lane.
- **FIXED (every backend, forks): a kernel that turned a bool into an int failed to compile when the bool folded to a constant.** `ulong best = ulong.MaxValue; bool differs = (best == ulong.MaxValue) | (x != 7); o[i] = differs ? 1 : 0;` threw `NotSupportedException: The type 'Int1' is not supported in the scope of this compare operation`. Roslyn makes the never-reassigned `best` the constant -1L, so the IR folds `differs` to `true`, and `differs ? 1 : 0` is IL `cgt.un differs, 0`: an ordered compare of two bool constants, which `IRBuilder`'s constant fold handled only for `==` and `!=` (`CompareOperations.tt`). It now orders false before true. The rewrite of a bool compared with a constant (`Compare.cs`) also treated every ordered kind as `!=`, which gave the wrong result for `b > true`, `b < false` and all four `<=` / `>=` forms; each kind now maps to the bool, its negation or a constant. Found while debugging the SpawnDev.Codecs BC7 encoder. Test `ConstantFlag_ToInt_MatchesHost`: red on CPU and Velocity before, green on all 9 lanes.
- **FIXED (WebGL): a `ulong` `<`, `<=`, `>` or `>=` compared as signed, and one inside a non-inlined helper did not compile.** ILGPU's IR has no UInt64 type: a `ulong` compare is an Int64 compare flagged unsigned. The WebGL kernel generator ignored the flag and called the signed `i64_lt` (and `i64_le`, `i64_gt`, `i64_ge`) of its 64-bit emulation, so `err < ulong.MaxValue` was `err < -1`, always false. The helper generator had no emulated 64-bit compare at all and emitted `uvec2 < uvec2` ("comparison operator only defined for scalars"). Both now pick `u64_lt` / `u64_le` / `u64_gt` / `u64_ge` for an unsigned compare, as WebGPU does. Found through SpawnDev.Codecs (Geordi): the BC7 encoder keeps its best error in a `ulong` that starts at `ulong.MaxValue`, never took a candidate on WebGL, and every block came out 0x40 then zeros. Test `UInt64Compare_AcrossSignBit_MatchesOracle` (kernel, helper, a constant operand and a running minimum, over 12 values across both sign bits): red on WebGL before, green on all 9 lanes. WebGL lane 642 passed, 0 failed, 182 skipped.

- **WORKAROUND (WebGPU on NVIDIA under D3D12): a store into a function-scope array (`LocalMemory`, a local array) inside a loop, at an index that is a choice between constants, wrote the wrong element.** On an RTX 4070 (driver 32.0.15.9621) in Chrome 156, Chrome Canary 157 and Edge 148, `cand[lowAt + c] = v` with `lowAt = subset == 0 ? 0 : 8` inside a loop with a runtime trip count wrote subset 0's values at index 8 and subset 1's at index 0. Reduced to 15 lines of plain WGSL (no ILGPU): `loop { ...; let lowAt = select(8, 0, subset == 0); cand[lowAt] = 100; ... }` stores at 8 on the GPU and at 0 on SwiftShader and in node Dawn (FXC). Chrome's dumped HLSL (Tint) and DXIL (DXC) are both correct, so the miscompile is in the driver's compile of the DXIL; an if/else, `8 * i32(i != 0)` or `select(9, 1, c) - 1` fail the same way (DXC folds them to the same select); a select without a zero arm, a load at such an index, or a storage-buffer store are correct. WebGPU now adds a zero to the index of such stores that no compiler can fold: `_ilgpu_oz`, read from a new always-zero `_scalar_params` slot (`ScalarPackingEntry.IsZeroSlot`) at kernel entry (`WGSLCodeGenerator.FunctionArrayIndex`). Only stores into function-scope arrays whose index is, past constant arithmetic and conversions, a select of two constants or a phi of constants take it, so indices that resolve after unrolling stay foldable (1 of SpawnDev.Codecs' 434 kernels). Found through SpawnDev.Codecs (Geordi): the BC7 encoder's candidate copy (`StoreCand`) gave G0 = 0 and A0 = 0 on WebGPU only, with bc7enc-identical results on every other backend; bisected with an in-page WebGPU-vs-CPU debug buffer, then by cutting the kernel down in C# and running each WGSL in an isolated Chrome. Test: `FunctionArrayStore_SelectIndexInLoop_MatchesOracle` (red on both WebGPU lanes without the workaround, green on all 9 backends with it).

- **FIXED (WebGPU): a kernel that updated a `uint` or `float` buffer with `Atomic.*` and also read or wrote it with plain loads / stores did not compile.** Such a buffer is declared `array<atomic<u32>>` (WGSL has no `atomic<f32>`, and unsigned atomics use `u32`) while the kernel's uint and float values are `i32` / `f32`. The atomic operations bitcast; the plain accesses did not, so `words[i] = 0` became `atomicStore(ptr<storage, atomic<u32>, read_write>, i32)` and a read `let v : i32 = atomicLoad(...)`, which Tint rejects ("no matching call to 'atomicStore(...)'"), and the pipeline was invalid. Plain loads and stores of these buffers now bitcast like the atomic operations (`AtomicHoldsU32` / `AtomicStoreValue` in `WGSLKernelFunctionGenerator`). Found through SpawnDev.Codecs (Geordi): the zlib lanes emitter (`EmitLanesKernel`) zeroes its bit words, ORs codes into them and reads bytes back; its WGSL fails under 5.4.8 and compiles with the fix (checked offline in Tint). Test: `AtomicBuffer_PlainStoreAndLoad_MatchesOracle` (uint: zero, Atomic.Or, read; float: store, Atomic.Add, read; CPU oracle): red on both WebGPU lanes before, green on 8 backends (WebGL skips: no atomics).

## 5.4.8 (forks 2.4.7) - 2026-10-27 - WebGPU: a thread reading a byte / half / nibble its owner is storing no longer sees 0, a shared array passed to a helper compiles; Wasm: a kernel with barriers that calls a void helper compiles

- Release sweep (RTX 4070, all lanes, `db7506e`): 7,340 test cases, 6,784 passed, 556 skipped, 0 failed (42m39s; 5.4.7 was 6,767/0/555 in 43m35s, no test changed outcome). The forks are unchanged (2.4.7). Found and verified with SpawnDev.Codecs (Geordi): its GDeflate encoder (PlanKernel) on Wasm and its WebP RGBA->YUV cleanup on WebGPU pass on 5.4.8.

- **FIXED (WebGPU): a thread that read a sub-word element (byte, sbyte, short, ushort, Half, BFloat16, FP8, FP4, QInt4, a packed struct field) while the thread owning it stored to it could read 0.** WebGPU keeps sub-word elements packed in `atomic<u32>` words, and a store was two atomics: `atomicAnd` cleared the element's bits, then `atomicOr` set them. That is safe for the neighbours sharing the word, but between the two the element is 0, and a reader at that moment got 0, even when the owner was storing the value it already held. Silent wrong values in any kernel that reads elements other threads store in the same dispatch. A store now SETS the new value's bits first (atomicOr) and then clears the bits it does not have (atomicAnd) (`WGSLCodeGenerator.SubWordAtomicStore`): both still touch only the element's bits, a store of the value the element already holds changes nothing at any moment, and many threads storing one value to one element agree. Only a read racing a store that CHANGES the element can see old | new, in a program whose read is racy anyway. A compare-exchange loop (old-or-new even then) was tried and MEASURED: it multiplied the D3D pipeline compile of kernels with many byte stores (node Dawn / FXC: Codecs Vp9EntropyStepKernel 78 s -> 289 s, a 256-store VP9 predictor 3.0 s -> 17.0 s); the new order compiles like the old one (81.7 s, 3.2 s) and costs the same two atomics. All 14 store sites (kernel and helper functions, every sub-word type, packed struct fields) use it. Found through SpawnDev.Codecs (Geordi): the WebP RGBA->YUV cleanup copies a block's first pixel into the transparent pixels of its run while that pixel's own thread stores it, and got Y = 0 where libwebp has 123 / 139 / 150 (WebGPU only). Test: `SubWordStore_ReadWhileOwnerStoresSameValue_NeverSeesZero` (byte and ushort, the leader in the reader's own word and in another): on WebGPU without the fix ~27,000-46,000 of 262,144 bytes per run read 0; green on all 9 backends with it.
- **FIXED (WebGPU): a shared-memory array passed to an inlined helper taking `ArrayView<T>` did not compile.** The address-space cast of the shared view declared an element-typed variable and assigned the workgroup pointer to it (`var v_c : i32; v_c = v_view;`, Tint: "cannot assign 'ptr<workgroup, array<i32, 16>, read_write>' to 'i32'"), so the pipeline was invalid ("Invalid BindGroupLayout ... due to a previous error"). The cast now aliases the view, as it already did for a view of a function-scope array. Caught by `VoidHelperInBarrierKernel_MatchesOracle` (5.4.8-local.1), whose WebGPU lanes failed.

- **FIXED (Wasm): a kernel with barriers that called a void, non-inlined helper (one with a loop) was an invalid module.** `WebAssembly.compile(): Compiling function #N failed: not enough arguments on the stack for drop (need 1, got 0)`, then `Module not cached for kernelId N` on the next dispatch. A barrier kernel runs in phase mode, and since helpers return their natural type (the yield flag moved to scratch[0]) a void helper is `-> nil`. Two leftovers of the old convention remained: the call site of a helper with no barrier still dropped a returned yield flag, and a void helper compiled in phase mode (one with its own barrier) still pushed it at its end ("type mismatch at end of function, expected [] but got [i32]"). Both removed. Every module either path touched was invalid before, so kernels that compiled are byte-identical. Found through SpawnDev.Codecs (Geordi): the GDeflate `PlanKernel`, whose lane 0 merges the tile's matches in a void helper between two barriers (WebGPU, CUDA, OpenCL, Velocity and CPU ran it). Checked offline with `wasm-validate`: that kernel and two minimal shapes were invalid before and are valid after. Test: `VoidHelperInBarrierKernel_MatchesOracle` (a void loop helper on lane 0 between barriers, and a void helper with its own barrier; CPU oracle; WebGL skips, no shared memory).

## 5.4.7 (forks 2.4.7) - 2026-10-27 - Velocity (the default desktop CPU backend): big kernels no longer overflow the stack, a lane that leaves a loop early keeps its own values, if/else loops keep the else arm's stores, Scalar2 bool NOT; WebGL stores go to their address, a thread reads back its own stores, constant zero divisors no longer drop every store, store readback 2x faster than 5.4.6; WebGPU / WebGL 64-bit division; WebGPU shared-memory atomics and lost sub-view writes

- Release sweep (RTX 4070, all lanes, `e1a1da9`): 7,322 test cases, 6,767 passed, 555 skipped, 0 failed (43m35s; 5.4.6 was 5,793/0/494 in 32m06s). The `VelocityScalar2Tests` lane is registered from this release on (+795 test cases; its radix sorts take 270 to 390 s each, most of the longer sweep). Found and verified with SpawnDev.Codecs (Geordi): its first full Velocity Vector128 lane on 5.4.7-local.11 passed 970 / 0, and the WebGL / WebGPU fixes below were confirmed on its kernels.

- **FIXED (Velocity, every vector width): a lane that left a loop early could see values of a LATER iteration after the loop.** A Velocity loop body keeps every value in one warp-wide local that each iteration overwrites, for every lane. A lane that has left is masked off in the next iterations, and a masked load gives it nothing. The exit block, which runs once all lanes are done, read what the last iteration left there. Silent wrong values whenever the lanes of a warp leave a loop at different iterations through an exit that uses a value of the body. Values of a loop that are used after it now get a second local, merged with the lanes that leave on every exit edge (loop-closed values, `CollectLoopLiveOuts` / `CaptureLoopExitValues` in `VelocityCodeGenerator`), and the blocks after the loop read that one. Found through SpawnDev.Codecs (Geordi): `Vp9KeyframeEncoderGpu_Batch_Unaligned_EqualsSingleFrameEncodes`, 4957 bytes instead of 4956 on Vector128 and Scalar2. The batch entropy kernel runs two frames in one warp. Bisected with a lock-step CPU / Velocity diff (wavefront recon identical, entropy tile different, then per step, per leaf, per transform), down to the end-of-block bit of a 4x4 block that ended at coefficient 14 while the other frame's ran to 16; it was coded with the probability loaded for a later coefficient. Test: `LoopExitValues_EarlyExitUsesBodyValue_MatchesOracle` (red on both Velocity lanes without the fix).
- **FIXED (Velocity, the default desktop CPU backend): a big kernel killed the process with a stack overflow (0xC00000FD).** A Velocity kernel is one JIT-compiled launcher method with a warp-wide local for every value, so the frame of a big, fully inlined kernel is large. SpawnDev.Codecs `Vp9FrameSequentialEncodeKernel` on Vector128 needs 1 to 2 MB (measured: it overflows a 1 MB thread and runs with 2 MB). The launch ran inline on the calling thread (`Parallel.For` with one chunk) or on thread pool threads, so every VP9 encode and the AV1 encoder and decoder crashed the process (Geordi, the first Vector128 run of the Codecs suite). Launches now run on Velocity's own worker threads with a 64 MB stack (`VelocityChunkRunner`; the barrier team runner's threads get the same). The stack is reserved address space, committed only as the kernel uses it. MEASURED: the 64x64 VP9 keyframe encode gives the same 5,714 bytes on Vector128, Vector256, Vector512 and Scalar2, and the AV1 encode / decode the same bytes on Vector128 and Scalar2, all from a default thread. Test: `Velocity_BigKernelFrame_LaunchFromSmallStackThread_MatchesOracle` (a generated chain of 3,000 values, launched from a thread with a 256 KB stack; on the old path the test process died with 0xC00000FD).
- **FIXED (Velocity Scalar2): the NOT of a `bool` was a bitwise NOT, and `flag = !flag` of a true flag stayed true.** The Scalar2 warps hold a bool's true as 1 (their compares give 1, their select tests `== 0`); the SIMD warps hold all ones, where a bitwise NOT is right. `~1 = -2` is nonzero, so on Scalar2 a negated true was still true: silent wrong values. A bool NOT is now `value == false` in the specializer's own bool form. Scalar2 is the FIRST device `Context.Builder.Velocity()` registers, and SpawnDev.Codecs' Velocity lane used it: `WebPLossyEncoderGpu` produced 0 of 222 files identical to libwebp (Geordi; bisected to PickBestIntra16's `bestIsA = !bestIsA` with a lock-step CPU / Velocity buffer diff after every launch). After the fix, CPU and Velocity Scalar2 give the same bytes for 1x1 (methods 3 and 4), 17x9, 70x50 and 64x64 pictures. Test: `BoolNot_FlipOfConstantPhiInBranch_MatchesOracle` (red on Scalar2 without the fix: `output[2] = 1, expected 0`).
- **TESTS: the `VelocityScalar2Tests` lane is registered** (it was commented out after a sample of 129 tests). First full run: 737 passed, 1 failed, 57 skipped. The failure was `RegisterAttnShuffleXor_MatchesCpuOracle`, whose butterfly reduces 4 lanes of one warp; Scalar2 warps have 2, so it now skips on warps narrower than 4. The production CPU default (`AllAccelerators`) is still Vector128, but `Velocity()` hands out Scalar2 first, so it needs the coverage.
- **FIXED (Velocity, the default desktop CPU backend): a kernel failed to compile with a `NullReferenceException` in `ILEmitterExtensions.GetFieldInfo` (from `EmitMerge` / `BindPhis`).** `GenerateCode(NullValue)` declared and zeroed a local for the FIRST null value of each type but aliased the value to the empty `local` that `TryGetValue` had returned, not the one it declared. A phi merging that null value read a local without a type. A small constant-indexed `LocalMemory.Allocate<byte>(8)` becomes a struct value that starts as the struct's null value, so two such arrays carried around a loop hit it. Found by SpawnDev.Codecs (Geordi, the first Velocity run of the Codecs suite): `Vp9KeyframeDecodeStepKernel` (`aboveChroma` / `leftChroma`), `GpuTranscodeDemo_Vp9_GradientFrame_RoundTripsViaGpuPair`. MEASURED offline: all 420 Codecs kernels compile on Velocity (1 failed before). Tests: `DefaultStruct_LocalByteArraysInLoop_MatchesOracle` (red without the fix: the same exception), `DefaultStruct_PhiWithDefaultArm_MatchesOracle`, `DefaultStruct_StoredDefault_MatchesOracle`.
- **FIXED (WebGPU): an `Atomic.*` on an element of a `SharedMemory` array failed shader creation** ("atomic operation is done on a pointer to a non-atomic"; the browser reported "Invalid BindGroupLayout"). WGSL atomics need an atomic element type and the workgroup array was declared `array<i32, N>`. A shared array that an atomic targets (through element addresses, views, sub-views and casts) is now `array<atomic<i32>, N>` / `array<atomic<u32>, N>`, and its plain loads and stores are `atomicLoad` / `atomicStore`. Other element types cannot be atomic in WGSL and are refused at compile time with `UnsupportedKernelFeatureException`. Found by SpawnDev.Codecs (Geordi): `WeightPackGpu.CompressCountKernel`'s per-group histogram (its parallel encoder's WebGPU path was down); both of its kernels now pass naga. Test: `SharedMemoryAtomics_GroupHistogram_MatchesOracle` (int counts and uint sums, 3 groups; red without the fix: 4 GPU errors at dispatch).
- **PERF (WebGL): store addresses no longer slow every dispatch down.** The two varyings per output that the store-address model of 5.4.7-local.3 added (group base, stored-site mask) tripled the transform feedback a dispatch reads back, and every value went through a per-element call and four byte copies. TJ noticed the 1.4M-key radix sort took 24 s where it used to take about as long as Wasm (~10 s). MEASURED over 800 dispatches of that sort: `getBufferSubData` 11.9 s for 13.4 GB, placement 6.7 s. Now:
  - An output with ONE store site at the thread's own element (`out[idx]` of a 1D auto-grouped kernel, a 32-bit int, uint or float) has no address varyings. Its value varying starts as the element's current value (one `texelFetch`), so a thread that does not store writes that value back.
  - The readback of such an output is one typed copy.
  - Every other output keeps the address model unchanged. 43 of the 419 SpawnDev.Codecs kernels take the own-element path (scope screen clean, same 4 generation failures).
  - WebGL radix sorts, 5.4.6 / 5.4.7-local.6 / now: 1.4M ascending 11.1 / 24.8 / 5.8 s; 1.4M descending 10.8 / 25.8 / 6.5 s; 4M descending 28.9 / 64.1 / 16.0 s; SpawnScene simulation 32.8 / 74.1 / 18.8 s.
- **FIXED (Velocity, the default desktop CPU backend): in `if (c) { loop } else { loop }` nothing the else arm stored landed when no lane took the then arm.** Both loops exit to the merge block. A loop that every lane has left (or that no lane entered) branched straight to its first exit block, which is generated after the else arm's loop, so those lanes never ran it (silent: the buffer kept its old values; CPU, CUDA, OpenCL, WebGPU, Wasm right). It now continues with the block generated right after the loop (or its first exit, if that is earlier); every block in between runs under its own mask. Found through SpawnDev.Codecs (Geordi) `VorbisResidueAccumulateGpu`, whose type-1 and type-2 lookups are loops in the two arms. Test: `BranchLoops_LoopInEachArm_EveryArmStoresOrIsRefusedOnWebGL` (each arm taken by all lanes and split between lanes, with and without an outer loop; red without the fix: `t[0] = 1000, expected 1001`).
- **FIXED (WebGL): an integer division or remainder by a CONSTANT zero anywhere in a kernel made the whole shader store nothing.** GLSL leaves integer division by zero undefined, and the D3D compiler behind ANGLE acted on it at compile time, even in a branch the kernel never takes at run time: the transform feedback came back empty, every element kept its old value, and no error was raised. SpawnDev.Codecs `VorbisResidueAccumulateGpu` calls its lookup with `quantvals` = 0 as a literal, which its type-1 branch divides by. A constant zero divisor now gives WGSL's defined result (`x / 0 = x`, `x % 0 = 0`) without dividing; a divisor that is zero only at run time is unaffected. Tests: `IntDivision_ByConstantZeroInUntakenBranch_StoresStillLand` (red: `output[0] = -5000`, the initial value), `StoreAddress_SerialAccumulateCalls_RunsOrIsRefusedOnWebGL` (Geordi's kernel verbatim; before, it ran on WebGL and returned the buffer untouched instead of being refused).
- **FIXED (WebGL): a context lost during a dispatch read back as a successful dispatch that stored nothing.** The transform feedback of a lost context reads back as zeros (no store-site bit set), so every element kept its old value; the `webglcontextlost` event arrives later. `glWorker.js` checks `gl.isContextLost()` after the readback and fails the dispatch.
- **FIXED (WebGL): "'v_N' : undeclared identifier" in a multi-block kernel.** A helper inlined into several places emits its values under the same names; the first declaration could sit inside a branch or loop body and a later copy in another scope read it undeclared (SpawnDev.Codecs `Vp9ForwardDct32x32`, Geordi on 5.4.7-local.5: `'v_5761'`, which was the redefinition before). A multi-block kernel body now declares everything it declares while emitting at function scope, as `[NoInlining]` helpers already did. MEASURED offline over the 419 Codecs kernels with a scope screen (red-checked: it flags `Vp9ForwardDct32x32` line 10496 and `WebPLossySetupKernel` on 5.4.7-local.5): 0 kernels with an undeclared or redefined variable; the GLSL of 24 kernels changes.
- **FIXED (Velocity, the default desktop CPU backend): a `bool` written through a byte pointer read back as `false`.** A bool in memory is a byte, but in a warp register it is the warp's bool form (all bits set per lane on the SIMD warps); a raw byte 1 - what IL stores for `true` through a byte pointer, as a `ref bool` written by an inlined helper does - was loaded unnormalized and every select read it as false (silent wrong values; CPU, CUDA, OpenCL, Wasm right). An Int1 load is now `byte != 0`. Found by `RefBool_ThroughHelper_SetsAndReadsTheLocal` while fixing the next two.
- **FIXED (WebGPU, WebGL): a `ref bool` local passed to a helper failed to compile.** The inlined helper writes the bool through a pointer cast to a byte pointer; WGSL assigned the bool VALUE to an undeclared variable and stored through it ("no definition in scope for identifier"), GLSL copied it into a new int variable that the stores then went to ("cannot convert from 'bool' to 'highp int'"). Both now reach the bool local, converting at the load and the store. Found by SpawnDev.Codecs (Geordi): `SnappyDecompressorGpu.ReadElement(.., ref bool isCopy, ..)`.
- **FIXED (WebGPU): `IntLength` of a byte or short view was rounded up to a multiple of 4 (bytes) or 2 (shorts).** `arrayLength()` counts the u32 words of the binding; a sub-word view whose length the kernel reads now gets its true element count in a scalar slot (packed 4-bit views already did). Found by SpawnDev.Codecs (Geordi): `SnappyCompressorGpu` framed every input whose length % 4 != 0 wrong on WebGPU only. Test: `SubWordView_IntLength_IsExactNotRoundedToWords` (whole buffers and odd sub-views at odd offsets).
- **FIXED (WebGPU, WebGL): 64-bit integer division and remainder (`long / long`, `long % long`, signed and unsigned).** Both backends emulate a 64-bit integer as two u32 words, and `/` and `%` on that vector divided the two words independently: right only while both values fit in 32 bits on WebGPU, and not even then on WebGL, where the high words' `0u % 0u` is undefined (ANGLE returned garbage). Silent wrong values for negative operands and values of 2^32 and more. New emulation functions `u64_divmod` / `i64_divmod` (restoring long division with a native 32-bit fast path, truncating toward zero like .NET, a divisor of 0 gives quotient = dividend, remainder 0) back `i64_div` / `i64_rem` / `u64_div` / `u64_rem`. Found by SpawnDev.Codecs (Geordi): the MDCT kernel's 64-bit argument reduction was wrong on WebGL. The algorithm was checked bit-exactly against exact division on 200,072 operand pairs before shipping; about 20 SpawnDev.Codecs kernels call it (FLAC pack and CRC, MDCT/IMDCT, SILK parameters). Tests: `Int64_DivRem_SignedAndUnsigned_MatchDotNet` (red on WebGPU: 1 / 4294967297 = 1; on WebGL: 0 / 1 = -4294967296), `MdctShape_FourBlocks_MatchesOracle`.
- **FIXED (WebGL): a thread that read back an element it had stored read the buffer's OLD contents.** Transform feedback only captures stores; every load reads the texture uploaded before the dispatch. So an in-place two-pass transform, `acc[i] += x` in a loop, or a conditional store read back later saw the values from before the kernel ran (SpawnDev.Codecs `Vp9ForwardWht4x4Gpu.Transform`, Geordi: output[0] = 0 where the CPU gave 1600; the SILK NLSF decode reads its scratch and output back the same way). Geordi's rerun on 5.4.7-local.5: `Vp9ForwardWht4x4Gpu` and the kernel form 6/6, MDCT/IMDCT 14/14, the SILK NLSF decode refused at dispatch. Forwarding does not lift the one-element-per-store-site limit: a store site that writes several elements is still refused ("wrote two different elements"), as the NLSF decode and this suite's loop form of the two-pass transform are. The GLSL generator now forwards a thread's own stores to its later loads. Each store site keeps local shadows of its last value (as the buffer holds it: a byte or short wraps, a Half / BFloat16 / FP8 rounds), its element and a store stamp. A load takes the newest matching shadow over the texture. A site is left out at compile time when no CFG path leads from it to the load, or when both addresses are thread-invariant and differ by a constant. MEASURED offline over the 419 Codecs kernels: 135 kernels get forwarding checks (the largest, `SilkFrameDecodeCoreKernel`, grows from 4,284 to 7,841 lines); the 4 that fail generation are the atomics WebGL refuses, as before. Tests: `StoreForward_InPlaceTwoPass_ReadsOwnWrites`, `StoreForward_LoopAccumulate_ReadsOwnWrites`, `StoreForward_ConditionalAndTypes_ReadsOwnWrites` (short, long, float; buffers start nonzero so a stale read cannot pass).
- **FIXED (WebGL): "'v_N' : redefinition" compile errors.** A value the GLSL generator declares at its first assignment (a 64-bit value, a phi target, a cast result) could be declared a second time when a later store to it went through another emit path (five sites checked only the hoisted set). Every declaration now goes through one check (`DeclarationPrefix`): hoisted or already declared in the function means a plain assignment. Found by SpawnDev.Codecs (Geordi): 22 WebGL tests (Av1ForwardDct16 `v_1224`, Av1ForwardDct32, Av1ForwardAdst16, Av1InverseAdst16Gpu, Vp9ForwardDct32x32). MEASURED offline over the 419 Codecs kernels: 0 functions declare a variable twice (Av1ForwardDct16 declares `v_1224` once), the 4 that fail generation are the atomics WebGL refuses, as before.
- **FIXED (WebGPU): `view.Length` of an input that the WGSL generator gathered into a coalesced binding (kernels with more than 10 storage bindings) was the sum of all coalesced inputs.** `arrayLength()` of the shared binding counts every member; a member whose length the kernel reads now gets its own element-count slot (appended after the reserved slots, since coalescing is decided after the slot reservation). Silent wrong values before; the generator's own v1 comment said so. No SpawnDev.Codecs kernel reads such a length. Test: `Coalesce_ReadLengthOfCoalescedInputs_IsEachInputsLength` (10 int and 10 byte inputs of different lengths).
- **FIXED (WebGPU): an atomic through a sub-view cut inside the kernel failed shader creation** ("atomic operation is done on a pointer to a non-atomic"): the atomic scan stopped at the sub-view, so the parameter's binding was declared non-atomic and float / unsigned / 64-bit atomics took the plain integer path. A sub-view's pointer now resolves to its parameter. Test: `Atomic_ThroughInKernelSubView_MatchesOracle` (int add, float add, uint max, long add).
- **FIXED (WebGL): one failed dispatch made every later `SynchronizeAsync` / readback on the accelerator throw the same error.** The pending-work list was cleared only after a successful await, so a faulted dispatch stayed in it forever. Dispatches are now taken out before awaiting (`DrainPendingWorkAsync`), and a dispatch the readback refuses still finishes the GL worker's state.

- **FIXED (WebGPU): a barrier inside a loop bounded by a struct parameter's field failed shader creation** with "'workgroupBarrier' must only be called from uniform control flow ... reading from 'v_N' may result in a non-uniform value". A by-value struct parameter was bound `var<storage, read_write>`, and Tint's uniformity analysis treats every load from read_write storage as non-uniform. Struct parameters are bound `read` now (like `_scalar_params`) and uploaded through the read-only scalar arena; the kernel never writes them and they have a buffer of their own. Found by SpawnDev.Codecs (Geordi): `Vp8EncodeWavefrontGroupKernel` / `Vp9EncodeWavefrontGroupKernel` (wave-front loop from `p.DiagAndRMin`, `Group.Barrier` between diagonals). MEASURED offline: both pass Tint's module step (fail on 5.4.7-local.1); all 409 Codecs kernels and all ILGPU test kernels validate (naga); the WGSL of every other kernel is unchanged except `read` on its struct binding (22 Codecs kernels, 10 test kernels). Test: `StructParam_BoundsBarrierLoop_ShaderIsUniform_MatchesOracle` (shared-memory exchange between barriers, 3 groups of 64).
- **NEW (WebGPU): a view chosen at run time** - a select of two sub-views (`var b = c ? x.SubView(0, n) : x.SubView(1, n - 1);`, which IfConversion makes of a ternary), a view assigned in both arms of a branch (a phi), and the `.Length` of such a view. Their WGSL used to fail shader creation (`select()` of pointers; a pointer assigned to an `i32` variable): a WGSL sub-view is an alias of its root binding whose offset is applied where it is indexed, and WGSL has no pointer variables. Such a view is now an element offset (and, when its length is read, a length) into its one root view, selected or assigned on each edge; indexing it adds the offset and continues with the root, which keeps all its own handling (offset slot, sub-word packing, coalescing, body-struct fields). A choice between two DIFFERENT buffers cannot be expressed in WGSL and is refused at compile time with `UnsupportedKernelFeatureException`.
- **FIXED (WebGL): a load through a sub-view cut inside the kernel ignored the sub-view's offset.** `input.SubView(4, 8)[i]` read `input[i]`: the GLSL element address took only the index (a sub-view passed as a kernel ARGUMENT was right - its offset rides in `u_paramN_offset`). The GLSL generator now adds every sub-view offset of the chain at the element address, like the WGSL generator. The GLSL of 26 of the 407 SpawnDev.Codecs kernels changes (VP8/VP9/AV1 batch, entropy and decode steps, WebP lossy encode stages): they read wrong elements on WebGL until now. Test: `SubViewLoad_InKernelOffset_ReadsTheOffsetElements` (int, nested and byte sub-views).
- **FIXED (WebGL): a store went to the thread's own element whatever its address, and a store not taken still overwrote it.** Transform feedback captures one varying per store site; `glWorker.js` copied vertex `v`'s varying to element `v` (positional records for several sites), and the GLSL computed the store's address and dropped it. `samples[blockSize + n] = x` wrote `samples[n]` (SpawnDev.Codecs `DecorrelateKernel`, Geordi: samples[0], never written, came back changed; SilkBwexpander, FLAC Fixed/LPC reconstruct, SilkDecodeCore the same), and `if (c) out[n] = x;` overwrote `out[n]` with an undefined value where `c` was false. Each output buffer now also captures, per store GROUP (sites whose element address differs only by a constant, compared structurally), the group's base element, plus a stored-site bit mask; the readback writes each site's value at base + its constant, only where its bit is set, and keeps every other element. A store site that writes two DIFFERENT elements in one thread (a scatter loop) fails the dispatch with a clear error instead of keeping one of them; an address outside the view fails it too. Plan: `Plans/webgl-store-addresses-2026-10-26.md`.
  - MEASURED: +2 varyings per output buffer for own-slot, positional and offset stores. 11 of the 370 Codecs kernels that fit the 120-component transform-feedback limit no longer fit and are refused at load - every one writes many elements per thread from computed positions (serial bit/byte writers, the VP8 loop filter, block transforms), which transform feedback never captured correctly.
  - Tests: `StoreAddress_OffSlotStore_WritesOnlyItsElement`, `StoreAddress_ConditionalStore_LeavesOtherElements`, `StoreAddress_OneSiteManyElements_RunsOrIsRefusedOnWebGL`.
- **FIXED (Wasm): the `.Length` of a view chosen by a select (`(c ? x.SubView(0, 4) : x.SubView(4, 9)).Length`) was 0.** `GetViewLength` handled a sub-view and a kernel parameter and fell back to `0L` for anything else; a select of views now selects between its arms' lengths. The length of a phi of views (a view assigned in both arms of a branch) cannot be read from the pointer the Wasm kernel holds and is refused with `UnsupportedKernelFeatureException` instead of reading 0. Found by `ChosenView_Length_IsTheChosenViewsLength` (CPU, Velocity, CUDA, OpenCL and WebGPU were right).
- **CHANGED (WebGL): a view chosen at run time is refused at compile time** with `UnsupportedKernelFeatureException`. The GLSL generator only knows a sub-view inside the element-address chain that indexes it; for a select or phi of views it emitted GLSL that read undeclared variables (`'v_N' : undeclared identifier`) or lost the store.
  - No SpawnDev.Codecs kernel uses either (all 407 generate the same WGSL and GLSL). Tests: `ChosenView_SelectOfSubViews_IndexesTheChosenOffset`, `ChosenView_PhiOfSubViews_IndexesTheChosenOffset`, `ChosenView_Length_IsTheChosenViewsLength`, `ChosenView_TwoBuffers_RunsOrIsRefusedOnWebGPUAndWebGL`.

- **FIXED (WebGPU): a kernel with more than 10 storage bindings lost every write to a view parameter that it wrote only through a sub-view (or a select / phi of sub-views).** Over the binding limit, the WGSL generator gathers the parameters a kernel never writes into one shared binding, and the dispatcher fills it with a COPY of each member. Its write scan resolved each store target with a walk that stopped at a `SubViewValue`, so `var f = recon.SubView(..); f[i] = x;` counted `recon` as read-only, it was gathered into the copy, and every write went to the copy. CUDA, OpenCL, CPU, Velocity, WebGL and Wasm do not coalesce and were right. The write scans (direct-param coalesce, and the Float16 atomic elision that has the same blind spot) now resolve store targets and pointer arguments through element and field addresses, sub-views, views, casts and every source of a phi or select (`ResolveWrittenParameters`).
  - Found by SpawnDev.Codecs (Geordi) on WebGPU: `Av1EncodeFrameBatchStepKernel` (per-frame sub-views of its view parameters) encoded a batch of ONE frame differently from the single-frame kernel (11,445 vs 11,382 bytes), and the VP8 keyframe decoder tests failed from Y row 4 because the encoder's `Vp8EntropyStepKernel` had lost its `partition0Out` (the mode partition) the same way. The WGSL of exactly four of the 407 Codecs kernels changes: those two and `Vp8EncodeWavefrontBatchKernel` / `Vp9EncodeWavefrontBatchKernel`.
  - Ruled out on the way: the generated WGSL of `Vp8KeyframeDecodeStepKernel` (66k lines, var->let pass included) run in an isolated Chrome with inputs captured from the CPU accelerator is bit-exact with the CPU on SwiftShader AND on the real GPU (DXC).
  - Tests: `Coalesce_ByteParamWrittenOnlyThroughSubView_KeepsWrites` and `Coalesce_IntParamWrittenOnlyThroughSubView_KeepsWrites` (11 views, the two outputs written only through a sub-view and through a select of two sub-views). Red-check: without the fix the WGSL of both kernels coalesces the two outputs into the copied binding.
## 5.4.6 (forks 2.4.6) - 2026-10-26 - A guarded integer division no longer runs unguarded (Wasm trapped "divide by zero"); Velocity no longer throws for `int.MinValue / -1` in an unused lane; WebGL sends a shader once and refuses one with more outputs than transform feedback captures

- Release sweep (RTX 4070, all lanes, `04cfde1`): 6,287 test cases, 5,793 passed, 494 skipped, 0 failed (32m06s; 5.4.5 was 5,729/0/494 in 32m39s); no outcome changed against the 5.4.5 sweep, the 64 new test cases all pass. Requires SpawnDev.SpawnJS 3.0.5 (its tape no longer allocates quadratically for big calls). Consumer checks on the local builds: SpawnDev.Codecs (Geordi) Wasm ShuffleFilter all 42 fixtures (5.4.6-local.1); WebGL Codecs 6.9 min, 0 OutOfMemory (was 18 min, 42 OOMs; local.2); SILK on WebGPU 139 passed / 0 failed and WebGL SILK 85 -> 16 failures (local.4). The `let` pass changes no optimized DXIL: the 490 suite kernels through naga + dxc -O3 give the same instructions as 5.4.5 (461 identical, 29 reordered).

- **FIXED (WebGL, WebGPU): a kernel parameter struct containing a NESTED struct threw `InvalidCastException` at dispatch on WebGL, and its later fields were read one off on WebGL and WebGPU.** The body-struct manifest numbers the IR's flattened leaves; the dispatcher read the struct's direct fields, so it gave the nested struct to the scalar encoder (`Convert.ToSingle` in `EncodeUniformScalarValue`) and every field after it was the next field's value. The generator and the dispatcher now flatten the struct by one shared rule (`KernelParameterKinds.FlattenUserStruct`: depth-first, a view is one leaf). Found by SpawnDev.Codecs (Geordi): 13 SILK tests whose kernels take `SilkPulsesInputs` / `SilkIndicesInputs` / `SilkParametersInputs`. WebGPU's dispatcher (`FlattenStructFields`) only flattened nested structs that hold pointers, so a plain nested struct was one entry where the IR has one per field: the new test read 3039 instead of -21941 on both WebGPU lanes. The shared rule keeps ILGPU's own scalar types (Half, BFloat16, FP8/FP4, index types) whole. Test: `NestedStructParam_ViewsAroundNestedStruct_ReadEveryField` (a view and an int after the nested struct, so a shift shows as wrong values); red with the fixes off (WebGL `InvalidCastException`), green on all lanes.
- **FIXED (WebGL): a local struct reached through field addresses failed to compile, or (with only int fields) read and wrote the wrong variables.** A struct passed `ref` into a helper too big to inline at first stays a struct variable that loads and stores reach through field addresses. The GLSL generator declared it `struct_N(0)` ("Number of constructor parameters does not match the number of structure fields") and treated the int-typed field ADDRESS variable as the field: a long field failed with "cannot convert from 'highp 2-component vector of uint' to 'highp int'", and an int field compiled and silently read and wrote the address variable instead of the struct. A field address of a local struct is now that field's lvalue (`v.field_N`), decided by the struct alloca or by the GLSL variable that holds it (170 of the test kernel's 411 field addresses had a source aliased to that variable), and the declaration lists every field. Found by SpawnDev.Codecs (Geordi): the FLAC encoder (`FlacBitWriterGpuState` through `FlacFrameWriterGpu.WriteUtf8Number`) failed to compile on WebGL, and the lost context hung the rest of the WebGL lane. Of the 395 Codecs kernels, the GLSL of 11 changes (VP8/VP9 entropy and coefficient encoders, VP8 keyframe decoding and mode selection, WebP decode and code emission, Deflate planning, the FLAC header); of the ILGPU test kernels, 1 (`Tests23_DecodeUintLongFormKernel`, not run on WebGL). Test: `LocalStructFields_RefStructThroughBigHelper_MatchesCpuOracle` (the FLAC bit writer and UTF-8 number shape over every length, 4096 values, against a CPU oracle on every backend).
- **FIXED (WebGPU): creating the shader module of a big kernel could take all the memory of the PC and kill the browser's GPU process.** The WGSL generator declared EVERY value as a function-scope `var` at the top of the kernel, and Tint's module step (WGSL resolve + uniformity analysis) costs about (vars in scope) x (branches + loops) in time and memory, and nothing for a `let`. MEASURED in Chrome 156 (RTX 4070): the GPU process of SpawnDev.Codecs' `Vp8KeyframeDecodeStepKernel` (66k lines, 23k vars, 2.4k branches) grew 600 MB/s to 16 GB, free RAM fell to 515 MB and the process was killed (`A valid external Instance reference no longer exists` / `Instance dropped error in getCompilationInfo`); the VP8 and VP9 entropy kernels died the same way. A value assigned once per scope is now a `let` at its assignment (also when one IR block is emitted as copies in sibling scopes: one `let` per copy); a var stays for values assigned in several merging places, written through a member, index or compound assignment, address-taken, or read before their assignment.
  - Chrome, module + pipeline: `Vp8KeyframeDecodeStepKernel` killed at 16 GB -> 1.2 s + 18.6 s; `Vp9EntropyStepKernel` killed -> 4.8 s + 92.2 s; `Av1EncodeFrameStepKernel` 17.8 s + 22.9 s -> 0.8 s + 15.4 s. vars: Vp8KeyframeDecodeStep 23,118 -> 981, Vp8EntropyStep 58,200 -> 3,113. `Vp8EntropyStepKernel` (181k lines) still exceeds 6 GB in Chrome's module step.
  - Synthetic (node Dawn, 4,000 values, 2,000 branches): hoisted vars 991 ms / 923 MB, lets 83 ms / 198 MB.
  - Found with Geordi while measuring "opaque loop bounds" for D3D compile time: Chrome's WebGPU compiles with DXC here (10-50x faster than the FXC that node Dawn uses, e.g. a 57.6 s FXC compile is 1.6 s in Chrome), and opaque bounds did not help either compiler, so that change was not made.
  - MEASURED without a GPU: the WGSL of all 395 SpawnDev.Codecs kernels and all ILGPU test kernels validates (naga); GLSL and Wasm are unchanged. Both WebGPU lanes: 1,510 passed, 0 failed, 24 skipped, the same outcomes as the 5.4.5 release sweep plus the new tests. Test: `WgslLetValues_BranchySteps_MatchOracle_AndWgslUsesLets` (64 unrolled branch steps against a CPU oracle on every backend; on WebGPU it also checks the WGSL shape: 5.4.5 emitted 168 vars and 11 lets, now 3 and 176; red with the pass off on both WebGPU lanes).
- **FIXED (WebGL): a dispatch could run the browser out of memory, and every dispatch marshalled its whole shader.** The dispatch message to the GL worker carried the GLSL source and the varying names on EVERY launch (SpawnDev.Codecs' serial Inflate step kernel: 6,816 lines, launched once per step), and SpawnJS 3.0.4 and earlier allocated memory quadratic in the size of a big message (fixed in SpawnJS 3.0.5, which this version requires): 42 Codecs WebGL tests died on their first dispatch with `OutOfMemoryException` in `JSTape.Segment..ctor` (found by Geordi). The source and varying names now go with a program's first dispatch only; the worker keeps them, and a compile or link error, by program id. On a restored context both sides drop their programs (the worker also drops its cached transform-feedback, scatter and dummy-vertex GL objects, which belonged to the lost context).
- **NEW (WebGL): a kernel with more output varyings than the device's transform feedback captures is refused at load** with `UnsupportedKernelFeatureException`, naming the kernel, its output count and the device limit (`MAX_TRANSFORM_FEEDBACK_INTERLEAVED_COMPONENTS`; 120 on the RTX 4070's Chrome, 64 guaranteed by WebGL2) and pointing at `AcceleratorRequirements.RequiresScatterStores`. Every store site of an output view is one output; Codecs' Inflate step kernel has 158. Before, such a program failed to link inside the worker on its first dispatch.
- Tests: `WebGLDispatch_MoreOutputsThanTransformFeedback_RunsOrIsRefusedAtLoad` (320 straight-line store sites per thread: refused on a device below 320, run and checked elsewhere and on every other backend) and `WebGLDispatch_ProgramsRedispatched_UseTheirCachedSource` (two programs alternating 64 rounds, 4096 elements). Red-checks: with the load check off, the 320-output kernel loads against a limit of 120; with the worker reading varying names from the message, only each program's first dispatch writes (-4999 instead of -3976). Full WebGL lane: 609 passed, 0 failed, 177 skipped; the same outcomes as the 5.4.5 release sweep plus the new tests.

- **FIXED (Wasm; the IR passes are shared by every backend): an integer division or remainder behind a guard was executed even when the guard was false, and Wasm trapped.** `if (o < elements * size) { j = o / elements; ... }` with `elements == 0` failed with `[Wasm] Worker error: divide by zero`. Two transformations moved such a division onto a path the source never took:
  - `IfConversion` turned the small guarded block into selects, so the division ran unconditionally.
  - `LoopInvariantCodeMotion` moved a loop-invariant `num / den` to the loop's entry, which also runs when the loop runs zero times or skips the division's block (`for (k < count) acc += num / den` with `count == 0, den == 0`; `if (den != 0) acc += num % den` inside a loop).
  - GPU backends return an undefined value for a division by zero and the program discarded it, so only Wasm failed: its `i32/i64.div` and `rem` trap on a zero divisor and on signed `MinValue / -1`. The new `BinaryArithmeticValue.CanTrap` is true for an integer division or remainder unless the divisor is a constant other than 0 (and other than -1 when signed). `IfConversion` no longer converts a region with such a value; `LoopInvariantCodeMotion` moves one only when its block dominates every block that leaves the loop (it runs anyway before the loop is left), so divisions in the loop header and in do-while bodies are still hoisted.
  - Found by SpawnDev.Codecs (Geordi): `ShuffleFilterGpu.ShuffleKernel` (c-blosc byte shuffle) for every input shorter than its element size.
  - MEASURED without a GPU: the WGSL, GLSL and Wasm of all 531 existing ILGPU test kernels are unchanged (only the IR node-ID numbers in struct and helper names differ).
- **FIXED (Velocity, the default desktop CPU backend, and its `Scalar2` device type): a guarded signed division threw `OverflowException` when an unused lane held `int.MinValue / -1`.** A SIMD warp executes every lane, also the ones divergent control flow switched off, and .NET throws for `MinValue / -1` in any lane of a vector division (measured: `Vector128<int>`, `Vector128<long>`, `Vector256<int>`). The divisor of a signed division now has those lanes and zero lanes replaced by 1 (`SafeSignedDivisor`); `MinValue / 1 = MinValue` and `MinValue % 1 = 0` are the two's complement results. `Scalar2` had no guard at all (not even for a zero divisor in an unused lane); it now has the same per lane (`SafeDivisor`).
- **Removed three checks that never ran** (no behavior change): `value is Load` in `IfConversion`, `value is BarrierOperation` in `SimplifyControlFlow` and `value.TrueValue is Load` in the WGSL `Predicate` generator tested a struct (`BasicBlock.ValueEntry`, `ValueReference`) against a class and were always false. Loads were refused by `IfConversion` all along (`BasicBlock.HasSideEffects`), and no memory value moves past a barrier (`Movement.CanSkip`). CS0184 ("the given expression is never of the provided type") is now a build error in ILGPU, ILGPU.Algorithms and SpawnDev.ILGPU.
- Tests: `GuardedIntDivision_ShuffleKernel_LengthBelowElementSize_MatchesOracle` (the Codecs kernel, every shape with length < element size, the boundaries and a 1 MiB buffer), `GuardedIntDivision_ZeroAndMinusOneDivisors_MatchesOracle` (4096 hostile pairs: zero, `int.MinValue / -1`, mixed signs), `GuardedIntDivision_LoopInvariantDivisor_NotHoistedPastGuard_MatchesOracle` (zero-trip loop and guarded loop body). `PMT_FILTER=GuardedIntDivision`, all lanes (with the Velocity Scalar2 / Vector256 / Vector512 lanes enabled): 35 passed, 0 failed. Red-checks: with `CanTrap` off, Wasm fails the shuffle and loop tests ("divide by zero", "remainder by zero"); with the Velocity `MinValue / -1` guard off, all four Velocity device types fail the pair test with `OverflowException`.
## 5.4.5 (forks 2.4.5) - 2026-10-25 - Loops that end in an inner loop (WebGPU hang, wrong results on every IR backend, Velocity, WebGL); browser shader generation in linear memory; struct parameters with one view; pinned `ref` copies; `SubView.Length`

- Release sweep (RTX 4070, all lanes, `b737b29`): 6,223 test cases, 5,729 passed, 494 skipped, 0 failed (32m39s; 5.4.4 was 5,687/0/488 in 37m01s). Consumer checks on 5.4.5-local.2: SpawnDev.ILGPU.ML WebGPU + Velocity lanes 2,072 passed / 0 failed / 59 skipped (Tuvok); SpawnDev.Codecs CUDA 515/0/600 and the lossless WebP encoder bit-exact on the real GPU's WebGPU, where it used to lose the device (Geordi).

- **FIXED (WebGPU, WebGL): generating the shader of a very large kernel used memory quadratic in its size and ran out of memory in the browser.** The return-aware if/else merge (`StructuredReturnMerge`) cached a `HashSet` of every block's reachable blocks: N sets of up to N blocks, held until the kernel was done. It now keeps them as bit sets over dense block indices, and the WGSL loop patches (break and exit sentinels) scan only the text from the loop's start and no longer copy each loop body into a string. MEASURED on SpawnDev.Codecs' `Vp8EntropyStepKernel` (181,042 lines of WGSL): peak managed heap 5,509 MB -> 489 MB, allocated 9.6 GB -> 2.2 GB, 23.8 s -> 7.8 s; the WGSL of all 373 Codecs kernels and the WGSL / GLSL / Wasm of all ILGPU test kernels are byte-identical before and after. Found by SpawnDev.Codecs (an `OutOfMemoryException` in `WGSLKernelFunctionGenerator.GenerateCode` for a VP9 kernel, after which the test page hung).

- **FIXED (WebGPU): a kernel parameter that is a struct with ONE view and some ints failed every dispatch: "layout expects 5 binding(s), but only 4 entries were built".** The WGSL generator classified struct parameters by their flattened field count, so `{ ArrayView<byte> Bytes; int A, B, C, D, E; }` (6 fields) looked like an `ArrayView3D` and got a stride binding, while the dispatcher binds any non-`IArrayView` struct with views field by field. With 2 or 3 ints the same struct looked like an `ArrayView1D` or `2D`. The generator now decides by the parameter's .NET type, as the dispatcher does. Found by SpawnDev.Codecs (`SilkShellCoderTestKernel`; of its 373 kernels only that one changes, 5 -> 4 bindings). Test: `StructParam_OneViewAndInts_BindsAndReadsFields`.
  - **WebGL and Wasm had the same misreading and gave wrong values with no error** for `{ view; int A, B }` (3 fields, read as an `ArrayView1D`) and `{ view; int A, B, C }`: the release sweep's new test returned 605 (WebGL) and 18 (Wasm) where 211 was right. All three generators now share one rule (`KernelParameterKinds.IsUserStruct`): a kernel parameter whose .NET type is a value type that is not an `IArrayView` and that holds a view is a body struct. `PMT_FILTER=Struct`, all lanes: 331 passed, 0 failed, 8 skipped.

- **FIXED (WebGPU, present in 5.4.4 and earlier): `.Length` of a `SubView` made shader creation fail, and named the wrong length.** The IR builder folded the length of a new view but not of a sub view, so `view.SubView(offset, n).Length` reached the WGSL generator, which aliases a sub view to its SOURCE view (`let v_N = v_src;`). It could not resolve that alias to a binding and emitted `arrayLength(&v_N)`: Tint rejects it (`cannot take the address of 'let v_N'`; naga accepts it), and had it compiled it would have been the whole source buffer's length, so a helper that bounds its writes by `view.Length` would have written past its sub view. `IRBuilder.CreateGetViewLength` now folds the length of a sub view to the sub view's own length operand, on every backend. Found by SpawnDev.Codecs (9 kernels: the VP8 bool and coefficient encoders, VP8/VP9 frame entropy, assemble and setup steps, the VP9 compressed header and the VP9 keyframe decoder).
  - MEASURED without a GPU (the WGSL of all 373 SpawnDev.Codecs kernels, checked for `arrayLength(&v_N)`): 5.4.4 = 9 kernels; this code = 0.
  - Tests: `SubViewLength_ReturnsSubViewLength` (byte, int and nested sub views, `Length` and `IntLength`) and `SubViewLength_BoundsPerStreamWrites` (the Codecs shape: 64 streams written through sub views at odd offsets, bounded by `view.Length`, with a guard after the last stream).

- **FIXED (WebGPU): a loop could stop advancing and spin forever (device lost) when one arm of an if/else in its body ended in an inner loop that leaves through a block with no code.** After an inner loop the WGSL generator skips such pass-through blocks, and when the block jumped to the OUTER loop's header, the moves of that edge (the outer loop's back edge: its loop-carried values) were emitted by nobody, because the inner loop's break path deliberately stops at an enclosing header. The outer loop then re-ran with the same values. An inner loop that branches to the outer header directly was handled, which is why only one arm was wrong. Found by SpawnDev.Codecs: the lossless WebP encoder never finished on WebGPU (`Vp8lEncodeGpu.WriteCodeDefinition`: after a zero code length, `i` and the token count stopped advancing). CPU, CUDA, OpenCL and Wasm were never affected.
  - MEASURED without a GPU: of all 373 SpawnDev.Codecs kernels, exactly 3 change: the WebP `EmitCodeKernel` and both SILK pulse decoders, which lost the same back-edge moves. Of ILGPU's 525 test kernels (WGSL, GLSL, Wasm) none change; GLSL and Wasm are not touched by the fix.
  - Test: `LoopBackEdge_ThroughPassThroughBlock_MatchesCpuOracle` (the WebP run-length shape over 256 segments of 280 code lengths, tokens and counts against a CPU oracle). It counts its outer iterations in device memory and gives up after n, so the broken code fails with a count of -1 instead of hanging the GPU.

- **FIXED (Velocity, the default desktop CPU backend): two common loop shapes gave wrong results, with no error.** Found by the test above, which Velocity alone failed (token count 0 where 61 was right).
  - An inner `while` that ends an outer loop's body: `while (i < n) { run = w[i++]; while (run > 0) { nt++; run--; } }` gave 0 for every lane. The inner loop's exit is then also the outer loop's back edge (it branches straight to the outer header), and the branch builder handles a branch to a loop header before loop exits: the lanes that left the inner loop were neither removed from its mask nor made to wait for the others. A new transformation (`VelocityLoopExitSplitting`) gives every loop exit that branches straight to a loop header a block of its own, so it is an ordinary exit and that block's branch is the back edge.
  - An if/else whose arms each end in an inner loop: the outer loop then has two back edges, and Velocity jumped back from the first while lanes still waited to run the other arm, so their work was lost (results too small). A second transformation (`VelocityLoopLatches`) routes all back edges of a loop through one latch block (the values they carry become phis of the latch), so every lane has finished the body before the jump.
  - A `for` loop with its own counter, or a body that continues after the inner loop, was right before, which is why the shared suite stayed green.
  - **WebGL had the first shape wrong too, for its own reason:** the GLSL generator emitted `continue` for the inner loop's exit to the outer loop's header, and GLSL's `continue` only reaches the innermost loop, so the inner loop never ended (0 instead of 223). A branch to an enclosing loop's header is now a `break` out of the inner loop (the outer body has nothing left, so its loop wraps). Of ILGPU's 525 existing test kernels, no GLSL changes.
  - Test: `NestedLoops_InnerLoopEndsOuterBody_MatchesCpuOracle` (both shapes, 4096 threads of 64 values, against a CPU oracle; one store per thread, so it runs on every backend including WebGL).

- **FIXED (all IR backends: CUDA, OpenCL, WebGPU, WebGL, Wasm, Velocity; the plain CPU accelerator runs the IL and was right): a loop with a constant trip count whose body ENDS in a data-dependent inner loop was computed without its inner loop.** `while (i < 64) { run = w[i++]; while (run > 0) { nt++; run--; } }` returned 0: the WGSL of that kernel had no load of `w` and no inner loop at all, and Velocity failed to compile it (`IndexOutOfRangeException` in `PhiBindings`). The inner loop exits straight to the outer header, so a back edge of the outer loop starts inside the inner loop; `LoopUnrolling` cloned the body with that back edge and the copies lost the inner loop (their phis named blocks that no longer existed). Such a loop is no longer unrolled. The `for` form (`for (i < 64) { for (k < run) ... }`), whose inner loop exits into the outer `i++`, is unrolled as before. Found by the Velocity test above. MEASURED without a GPU: none of ILGPU's 525 existing test kernels and none of the 373 SpawnDev.Codecs kernels change.

- **FIXED (CUDA, OpenCL; intermittent): `view.CopyFromCPU(ref data[0], n)` and `view.CopyToCPU(ref data[0], n)` could copy the wrong bytes.** These synchronous `ref T` overloads passed an unpinned pointer to the managed data to the driver; the copy runs inside a P/Invoke, where a compacting garbage collection may move the array, so the driver read or wrote where the array no longer was. Both now pin the data until the copy is consumed, like the `Span` overloads. Found by SpawnDev.Codecs (Geordi): 1 wrong upload in about 4,550 on CUDA while another process loaded every core. The `UnsafeAsync` overloads still expect a pinned buffer, as documented.
  - Test: `HostCopy_RefOverloads_UnderCompactingGc_CopyTheRightBytes` (3,000 uploads and downloads of 64 KB fresh arrays through the `ref` overloads while another thread forces blocking compacting collections; desktop backends).
## 5.4.4 (forks 2.4.4) - 2026-10-23 - CUDA runs on older drivers and on GPUs without native f16; WebGPU: three shader-creation failures; unaligned byte copies, uploads and fills

- **FIXED (CUDA): every kernel failed to load on a driver whose PTX JIT is older than the CUDA version it reports.** `cuDriverGetVersion` reported 10.2 on a GeForce 940MX with driver 430.x, ILGPU emitted PTX ISA 6.5, and the driver's JIT accepts only up to 6.4: 622 of 748 CUDA tests failed with "Unsupported .version". The accelerator now loads an empty module for each candidate ISA, newest first, and generates the newest one the JIT accepts (once per accelerator; a driver that accepts the derived ISA keeps it). Found and fixed by a laptop run of the suite (Warf).
- **NEW (CUDA): Float16 (`Half`) works on GPUs below sm_53** (no native f16 arithmetic, for example the 940MX at sm_50). The PTX of such a device has each f16 operation rewritten through f32 with a single rounding: add/sub/mul/min/max (and their `.ftz` forms, which flush subnormal inputs and results like the native instructions), comparisons including the unordered forms, neg/abs as sign-bit operations, integer conversions, `cvt.rn.f16.f64` (round-to-odd, one rounding) and `fma.rn.f16` EXACTLY (f64 product, directed-rounding add, round-to-odd, one rounding to f16). An f16 operation the rewrite does not cover (`tanh.approx.f16`, f16 atomics, `f16x2`) fails at compile time naming the instruction and the architecture. `CudaCapabilityContext.Float16` is now always true and the new `Float16Native` is sm_53+; `AcceleratorRequirements.RequiresFloat16Native` asks it (it said yes for every CUDA device). Native sm_53+ devices are unaffected: on an RTX 4070 the PTX of all 460 compilable suite kernels is byte-identical to 5.4.3, header included.
- Tests (CUDA): `Tests_PTX_AcceleratorInstructionSet_IsAcceptedByDriverJit` (red on the old code on the 940MX: ISA 6.5, `CUDA_ERROR_INVALID_PTX`), `Tests_PTX_Float16_ArithmeticAndCompare_MatchCpuOracle` (289 hostile pairs, bit-for-bit vs `System.Half`), `Tests_PTX_Float16_Fma_MatchesExactOracle` (all triples of 20 hostile patterns vs a BigInteger oracle: ties, cancellation into subnormals, double-rounding traps), `Tests_PTX_Float16_DoubleToHalf_RoundsOnce`, `Tests_PTX_Float16_InlineInstructions_MatchExactOracle` (includes a `[NoInlining]` helper), `Tests_PTX_Float16_Emulation_RejectsUnemulatedInstructions`. 940MX CUDA lane: 622 failed / 55 passed before, 0 failed / 711 passed / 55 skipped after.
- Release sweep (RTX 4070, all lanes): 6,175 test cases, 5,687 passed, 488 skipped, 0 failed (31m42s). Intel HD 620 WebGPU (both lanes): all of this release's WebGPU tests pass.

- **FIXED (WebGPU, present in 5.4.2 and earlier): three code generation holes that made shader creation fail, so every dispatch of the kernel errored.** In 5.4.2 most of the affected kernels failed earlier on an undeclared name (fixed in 5.4.3), which hid these. Found by SpawnDev.Codecs (about 30 tests).
  - A view used by an `Atomic.*` operation is declared `array<atomic<T>>`. A plain read or write of it through an element address used in another block went through the "cross-block" inline expression without `atomicLoad` / `atomicStore`: `cannot assign 'atomic<i32>' to 'i32'` (ExactPaletteBuilder.InsertKernel).
  - An element of a **sub-view** of a byte (or other sub-word) view was addressed as `&source[offset]`: the packed `array<atomic<u32>>` words were indexed with a byte index and read as plain values (`cannot assign 'atomic<u32>' to 'i32'`; VP8/VP9/AV1 encoders, VP8 decoder). The sub-view path returned early, bypassing the sub-word, body-struct and atomic handling, and it also ignored the view offset of a kernel argument that is itself a sub-view. A sub-view's element address now goes through the same path as the view it was cut from.
  - A hoisted structure variable was declared `var v : struct_N = 0;` (`expected struct_N, got AbstractInt`; WebPLossyEncodeRowKernel). It is now declared without an initializer (WGSL zero-initializes it).
  - MEASURED without a GPU (naga over the WGSL of all 300 SpawnDev.Codecs kernels): 5.4.2 = 20 kernels fail validation plus 1 with a plain atomic read; this code = 0 and 0. ILGPU's own 483 screenable test kernels: no new validation failures; only the sub-view kernels change.
  - Tests: `WgslCodegen_AtomicBufferReadPlainlyAcrossBlocks_MatchesCpuOracle`, `WgslCodegen_ByteSubViewElements_MatchesCpuOracle` (both red on both WebGPU lanes with the old code, with exactly the messages above), `WgslCodegen_StructLiveAcrossLoop` / `StructValueAcrossBlocks` (correctness coverage; they do not reproduce the struct hole, which only the Codecs WebP kernel shows so far).

- **FIXED (WebGPU): a byte range at an offset or with a length that is not a multiple of 4 was read, written, copied or filled wrongly, with no error.** WebGPU's `writeBuffer`, `copyBufferToBuffer` and `clearBuffer` accept only 4-byte-aligned offsets and sizes, and a rejected command does not throw: it invalidates the command buffer and the operation is dropped. Every transfer path passed the view's own byte offset, and padded the size up to 4 bytes. Measured with the old code (both WebGPU lanes): `byteView.SubView(1, 1).CopyToHostAsync()` returned a stale byte; a 1-byte `CopyFromCPU` into `SubView(0, 1)` zeroed bytes 1-3; a 1-byte device `CopyFrom` overwrote byte 1; `SubView(0, 1).MemSetToZero()` zeroed bytes 1-3. Found by SpawnDev.Codecs (a WebP ALPH byte and a VP8 frame tag at odd file offsets, poison-tail checks). Readback now copies the aligned window around the range and returns the requested bytes. Uploads, device copies, fills and `IBrowserMemoryBuffer.CopyFromJS` write the aligned body natively and the unaligned head and tail bytes with a byte kernel (WGSL byte stores are atomic word read-modify-writes, so neighbouring bytes are untouched; the launch is ordered with the stream). A device copy whose source and destination differ in offset mod 4 copies the whole range with the kernel. The low-level `WebGPUBuffer.CopyFromHost` / `CopyFromJS`, which have no stream, now throw for a range they cannot write instead of dropping or overwriting.
- Tests: `UnalignedByteTransfer_ReadbackOfSubView_ReturnsTheRequestedBytes`, `..._UploadIntoSubView_WritesOnlyTheRange`, `..._DeviceCopyBetweenSubViews_WritesOnlyTheRange`, `..._MemSetOfSubView_WritesOnlyTheRange` (every byte offset 0..7 and length 1..9, the whole buffer checked): red on both WebGPU lanes with the old code, green on all lanes (34 / 0).

## 5.4.3 (forks 2.4.3) - 2026-10-22 - All GPU backends: a nested threshold ternary returned the wrong value; WebGPU: a loop whose body starts with an if/else hung the device; WebGPU: `SubView` of a view parameter failed shader validation; Wasm: `SubView` wrote to address 0

- **FIXED (all IR backends: CUDA, OpenCL, WebGPU, WebGL, Wasm, Velocity's IR path; the plain CPU accelerator runs the IL and was right): `int h = level >= 40 ? 2 : (level >= 15 ? 1 : 0);` gave 1 for level 40..63.** Roslyn compiles the inner ternary to a comparison left on the IL stack (`clt; ldc.i4.0; ceq`), so the block after the outer branch merges the constant 2 with a comparison result. The SSA builder typed that phi by the first predecessor value it found; when that was the comparison the phi was a bool, the 2 was converted to `true` and stored as 1. Which value was found first depends on block order, so the same shape compiled correctly in many other kernels. A phi that would be a bool while another incoming value is an integer now takes the integer type (on the IL evaluation stack a comparison result is an int32). Found by SpawnDev.Codecs (VP8 loop filter: 24 of 182 fixtures wrong by a few levels on CUDA and OpenCL). MEASURED without a GPU over the 291 kernels of the Codecs library: 10 phis change type; one of them (`Vp8FullLoopFilterKernel`) merged a constant other than 0 or 1 and was wrong, the other nine merged 0/1 and only change type.
- **FIXED (WebGPU): a `while (true)` whose body starts with an if/else that rejoins inside the loop hung the GPU (`DXGI_ERROR_DEVICE_HUNG`).** The structurizer emitted the two arms of the loop header's branch as independent subtrees; the arm walked first took the shared tail of the body and the other arm ended the body without it, so that path looped forever with unchanged state. The header branch is now emitted like any other if/else (arms up to their merge, then the merge once). The shape is a bitstream reader's refill (`if (count < 0) Fill(...)` at the top of VP8's `DecodeBool`, the Opus range decoder's normalisation, VP9). MEASURED without a GPU over the 291 Codecs kernels: 5 kernels change (the VP8, Opus and VP9 decoders), each with the same multiset of statements, only reordered.

- **FIXED (WebGPU, present since at least 5.3.1): a kernel that passes `view.SubView(k, n)` of a view PARAMETER or of a LOCAL array to a helper with a loop or a branch failed shader creation with `unresolved value 'v_N'`.** The code generator emits `let v_N = view;` for the sub-view and registers `v_N` as declared; the post-pass that makes every `let` of a multi-block kernel an assignment then skipped the missing `var` (the name was registered) and left an assignment to a name nothing declared. The pass now learns every pointer alias (`let v_N = &param;`) and keeps a copy of one as a `let` (hoisted to function scope), and a sub-view of a local array becomes `let v_N = &array;`. Found by SpawnDev.Codecs (Av1CoefRoundTripKernel, Av1FrameSequentialEncodeKernel.EncodeFrameKernel, Vp8BoolEncoderGpuKernel.EncodeStreamsKernel and 15 more kernels). MEASURED without a GPU: WGSL for all 220 kernels of the Codecs library through `ShaderCompiler.Generate`, checking that every assigned `v_N` is declared: the 5.3.1 code leaves 18 kernels with undeclared assignments (including all of the above), this code 0.
- **FIXED (Wasm): `view.SubView(offset, length)` inside a kernel read and wrote linear-memory address 0.** The Wasm generator had no handler for the sub-view value (it logged `UNHANDLED IR VALUE` only with verbose logging and emitted nothing), so the sub-view's base address local stayed 0: stores through it landed in the first bytes of the heap and the real buffer kept its old contents (test result `7,0,0,0` instead of `7,7,14,14`). A sub-view's base is now `source + offset * elementSize` in the kernel and in helper functions, and `Length` of a sub-view is its own length (it was the length of the parameter it was cut from).
- **FIXED (WebGPU): a loop with a barrier whose exit depends on a buffer load, a warp shuffle or an atomic was rejected (`'workgroupBarrier' must only be called from uniform control flow`).** Every kernel view is bound `read_write`, so WGSL cannot prove a value loaded from one is the same in all threads. The loop exit is now decided by invocation 0 and broadcast through `workgroupUniformLoad`. The shared-memory emulation of `Warp.Shuffle` (a device without the `subgroups` feature, for example Intel HD 620 on Chrome 155) puts a barrier in a loop like this. Found by a run of the suite on a laptop (Intel HD 620 + GeForce 940MX).
- **CHANGED (CUDA): a failed PTX load now says why.** `CudaException` carries the driver's JIT log and the PTX `.version` / `.target` header (the log was only written to `Trace`, so the message was "a PTX JIT compilation failed" with nothing else: 621 tests failed that way on a 940MX with a 2019 driver and the reason was invisible).
- Tests: `SubViewOfViewParam_PassedToMultiBlockHelper_MatchesCpuOracle` (red on Wasm before the Wasm fix: `7,0,0,0`; its WebGPU form is the `unresolved value` kernel), `LoopBarrier_BoundReadFromBuffer_MatchesCpuOracle` (red on both WebGPU lanes with the fix disabled: `'storageBarrier' must only be called from uniform control flow`). Test-side changes from the laptop run: f32 `Sin`/`Cos` tolerance 4.9e-4 (the WGSL spec bound; Intel HD 620 gives 1.5e-5 for `Cos(0.5)`), the `TensorViewStructParam` tests round instead of truncating `t * 255f` (an exact integer on every element, so a 1-ULP-low division changed the answer), 240 s timeouts for the tests that take 30-40 s on an integrated GPU.
- Verified on the RTX 4070 build: WebGPU lanes (both) 1470 passed / 0 failed / 22 skipped; Wasm lane 770 / 0 / 42.
- Tests: `NestedTernary_ThresholdChain_MatchesCpuOracle` (red on CUDA, OpenCL, Velocity, both WebGPU lanes, WebGL and Wasm with the phi fix disabled: "expected 2, got 1" at level 40), `LoopHeaderDiamond_SharedTailRunsOnBothArms_MatchesCpuOracle` (red on WebGPU with the loop-header fix disabled: `DXGI_ERROR_DEVICE_HUNG`).
- Release sweep (RTX 4070, all lanes): 6,105 test cases, 5,621 passed, 484 skipped, 0 failed (28m19s). SpawnDev.ILGPU.ML's WebGPU lane on the same code: 1,054 / 0 / 10.

## 5.4.2 (forks 2.4.2) - 2026-10-22 - FIXED: weights streamed into an OpenCL buffer could arrive shifted on AMD GPUs

- **FIXED (OpenCL, found on an AMD RX 590): `CopyFromStreamAsync` could put later chunks' data into earlier places.** The upload read each chunk (16 MiB by default) into ONE pooled host array and enqueued the host-to-device copy, but the OpenCL write is non-blocking (`CLCopy` passes `blocking = false`), and the OpenCL specification requires the host memory to stay unchanged until the command completes. Nothing waited, so a driver that reads host memory late saw the next chunk in the array. MEASURED by a downstream user on an AMD RX 590 (Ellesmere, OpenCL 2.0) with 5.4.1: a 202 MB table (the size of SD-Turbo's CLIP token embedding) uploaded in 16 MiB chunks came back with 46,397,466 wrong elements (chunk 6's data in chunk 0) and with 1 MiB chunks 50,331,648. In SpawnDev.ILGPU.ML this made the token-embedding Gather return row `id + 8192` (a 32 MiB shift) and the whole SD-Turbo pipeline produce plain noise. NVIDIA's OpenCL copies the host bytes at enqueue time, so the same program gave 0 mismatches on an RTX 4070. Any weight load through `CopyFromStreamAsync` on OpenCL, such as `InferenceSession.CreateFromStreamAsync`, was exposed on a driver that reads late; AMD is the confirmed case, other vendors untested. The readback twin of this bug was fixed on 2026-09-03; the upload was missed.
- The upload now pins the chunk array for the whole transfer and waits for each chunk's host copy (`AcceleratorStream.EnsureHostCopyConsumed`, a wait on desktop and a no-op on the browser backends, which consume the host bytes immediately) before the array is reused. Re-run on the RX 590: 0 mismatches at both chunk sizes, and SD-Turbo with the library's `ImageGenerationPipeline` (seed 7, 1 step, 512) gives the requested picture.
- Test `CopyFromStreamLargeMultiChunk_EveryElementLandsInPlace` (16 MiB of unique values in 1 MiB chunks, every backend lane). It passes on NVIDIA without the fix, so only a driver that reads late turns it red; its red-check was the RX 590 run above.

## 5.4.1 (forks 2.4.1) - 2026-10-21 - WebGPU, WebGL and Wasm no longer compile the debug assertions' operands; WebGPU reads each scalar slot once

- **CHANGED (WebGPU, WebGL, Wasm): debug assertions are removed before code generation (`RemoveDebugOperations`, a new IR transformation in the fork).** Every `ArrayView` indexer and `IntLength` carries a `Trace.Assert` (index in range, length fits an int). These generators emit nothing for `DebugAssertOperation`, but an assertion is a root for dead code elimination, so the values that only fed it stayed alive and were emitted as unused assignments - on WebGPU a chain of emulated-i64 compares per view access. MEASURED on the SpawnDev.ILGPU.ML TRELLIS.2 shaders: the tiled attention WGSL had 32 % of its assignments dead and 408 of the 410 i64 calls in `main()`; the bf16 GEMM 47 % and 756 of 762. Result: the GEMM WGSL went from 592 KB to 331 KB, the cold first launch of that pipeline from 6.6-7.1 s to 1.25 s (Chrome 156, RTX 4070), the IL-to-WGSL step from 2.1 s to 1.35 s. No throughput change from this pass alone (GEMM 7.9 / 8.0 / 7.4 TFLOPS before and after, inside the +-0.4 noise).
- **FIXED (WebGPU): a shader could fail pipeline creation with `DXC compile failed with error: E_FAIL`** ("Resource handle should returned by createHandle"). Every view access re-read its element offset (and every scalar parameter its value) from the `_scalar_params` storage buffer in whatever block it sat, and DXC merged those equal loads across blocks into a phi of resource handles, which is invalid DXIL. Which shaders it hit depended on the surrounding code: removing the dead assertion chains exposed it in SpawnDev.ILGPU.ML's `CenterCropPadImpl` (a loop with a `break`, a select between a view read and 0, a later store). Every literal `_scalar_params[N]` read in a kernel body is now loaded once at kernel entry (`let _sp_N`), where there is nothing to merge. MEASURED in the same TRELLIS.2 workload (19,786 tokens): self attention 547 -> 484 ms (-11 %), one flow forward 22.5-23.1 -> 20.6 s (-9 %); the GEMM did not move. I cannot show that DXC never builds such a phi for some other shape; this removes the one that was observed.
- Tests: `DebugAssertRemoval_ViewKernel_CorrectOutput` (all backends), `DebugAssertRemoval_ViewKernel_WgslHasNoI64Chains` (WebGPU; red without the pass: 6 i64 compares in `main()`), `DebugAssertRemoval_LoopWithBreak_CenterCropPad_CorrectOutput` (red on both WebGPU lanes without the hoist, green with it).
- Verified: full PMT sweep 5584 passed, 1 failed, 488 skipped (29m21s, +1.6 % against the previous sweep); SpawnDev.ILGPU.ML's WebGPU lane 1048 / 0 / 10, WebGL + Wasm lanes 2041 / 0 / 66 on the same build. The one failure, `CPUTests.GlobalExclusiveScanAtScaleTest`, was a test process that exited with code -1 after 113 ms with no output; it passes alone (3 / 3), no CPU code changed, and I did not establish a cause. An earlier sweep had one `CudaTests.Tests_MemoryPressure_ReclaimsIdleMemoryBeforeAllocating` failure (it fills the whole device and asserts absolute free memory; passes alone).
- MEASURED, not changed: on WebGPU, Tint puts a `min(uint(idx), N-1)` clamp before every dynamic workgroup-array access (also after `& mask`, `%` and source-level clamps; only a constant index is left alone) and a 64-bit iteration guard in every loop; with Dawn's `disable_robustness` toggle (not available to page users) a tiled bf16 GEMM went from 7.8 to 9.0 TFLOPS (OpenCL 11.7, CUDA 10.0 on the same kernel). Fully unrolling its inner loop (raising `LoopUnrolling.MaxTotalUnrolledBodyCost`, reverted) gave 8.7 on WebGPU and 11.2 on CUDA but grows the shader 56 %; `MaxTotalUnrolledBodyCost` stays at 320.

## 5.4.0 (forks 2.4.0) - 2026-10-20 - Velocity (the SIMD CPU backend) becomes a complete backend and the default CPU backend

- **NEW: Velocity `Vector256` (8 lanes) and `Vector512` (16 lanes) device types** next to `Vector128`; the operation classes are generated for every width from shared T4 includes. All 733 shared tests pass on both. `builder.AllVelocity()` registers the widths the hardware accelerates. Measured (AVX-512 PC): arithmetic-bound kernel 38 / 22 / 18 ms, barrier kernel 4.9 / 2.8 / 2.1 ms, memory-bound unchanged, gather-heavy matmul 29.5 / 30.1 / 42.8 ms for 128 / 256 / 512 bits; `Vector128` stays the default (see Docs/velocity.md).
- **FIXED (Velocity): shared memory of groups of at most one warp was allocated again for every group of a chunk.** The 2 MB pool was only reset at the start of a chunk, so a kernel with shared arrays that ran about 16000 groups (a group is one warp on the 512-bit device) wrote outside the pool (access violation). Each group frees the shared memory of the previous one (`VelocityGroupExecutionContext.BeginIteration`); the local memory pool is reset every iteration. Test `SharedMemory_ManyGroupsOfOneWarp_DoNotExhaustThePool` (red before, on the 128 and 512 bit devices).
- **FIXED: `MathF.Truncate` / `Math.Truncate` work on every compiled backend without ILGPU.Algorithms.** They are internal calls (`ModF`) that no ILGPU operation covered: a kernel that used them compiled to a function without a body (Velocity returned the input unchanged, CUDA failed at PTX JIT). The core now remaps them (`RemappedIntrinsics.Truncation`: ceiling for negative values, floor otherwise). Tests `MathTruncate_Float/Double_MatchesTheFramework`. Found on the way: with ILGPU.Algorithms enabled CUDA's `Ceiling(-0.5f)` returns +0 instead of -0 (Algorithms' PTX Ceiling), not fixed.

- **BEHAVIOR CHANGE: `Context.Builder.AllAccelerators()` (and so `Default()`, `Context.CreateDefault()` and SpawnDev's `AllAcceleratorsAsync()`) registers Velocity instead of the plain CPU accelerator on desktop and server.** The plain CPU accelerator is ILGPU's debugging backend: register it explicitly (`builder.DefaultCPU()` / `builder.CPU()`) where you need it (`context.GetCPUDevice(0)` and `CreateCPUAccelerator(0)` on a default context now fail). 32-bit processes keep the plain CPU accelerator (Velocity needs a 64-bit process); in the browser `AllAccelerators()` / `AllAcceleratorsAsync()` no longer register any CPU accelerator (it was a last resort on the UI thread; the browser builds have no threads and the CPU backends are not tested there). A context with nothing registered still falls back to the default CPU device. `GetBestDevice()` ranks Velocity below the GPU backends and above the plain CPU; `GetPreferredDevice(false)` skips Velocity (unlimited memory size) and `GetPreferredDevice(true)` returns it. Copies between Velocity and OpenCL buffers work like the CPU ones.

Velocity runs the whole shared test suite (731 tests: all pass or skip, as `VelocityTests` in the desktop lane). Details and measurements in `Plans/velocity-as-production-cpu-backend-2026-10-20.md`.
- **NEW: Half, BFloat16, FP8 (E4M3, E5M2), FP4 and packed QInt4/QUInt4 on Velocity** (float lanes rounded to the narrow type, results equal the CPU backend; 4-bit views are packed two per byte with atomic nibble stores). The Velocity capability reports Float16.
- **NEW: grids and groups of up to three dimensions** (Index2D / Index3D kernels, 2D / 3D groups with barriers); groups of up to 256 threads; multi-warp groups with barriers.
- **FIXED: `XMath.RoundToEven`, `RoundAwayFromZero`, `IEEERemainder` returned 0 on Velocity** (a cycle through the Algorithms remapping); Velocity buffers are zeroed like on every other backend; a method without a body now fails to compile on Velocity instead of returning a wrong value (`MathF.Truncate` without ILGPU.Algorithms still has no implementation on any compiled backend).
- Earlier in this series: loops with several exits, float remainder, NaN comparisons in branches, bool kernel parameters, thread-group barriers (lock-free), `Group.Broadcast`, ILGPU.Algorithms mapping for Velocity.

### Velocity: integer divide in masked lanes

- **FIXED: Velocity threw `DivideByZeroException` for integer `/` and `%` whenever any lane of a warp had a zero divisor, also lanes whose result is never used.** A SIMD warp executes all four lanes of every instruction (the tail of the last warp, lanes switched
  off by `if (divisor != 0)`); `NonZeroDivisor` in `Vec128Operations` (template and generated file) replaces zero divisor lanes by one, the active lanes are untouched. Test `SimdLaneDivision_TailLanesAndGuardedLanesDoNotThrow` (red on Velocity without the fix, green with it, same
  answers on CPU and CUDA). Found running SpawnDev.ILGPU.ML on Velocity: 60 of 150 failures. `Scalar2` has the same shape and still needs the guard.
- `SpawnDev.ILGPU.DemoConsole/VelocityTests.cs`: Velocity as a test lane (not registered yet: 443 of 655 of the suite pass; plan and failure classes in `Plans/velocity-as-production-cpu-backend-2026-10-20.md`).

## 5.3.9 (forks 2.3.14) - 2026-10-19 - LoopUnrolling: a loop inside an `if` lost its result

- **FIXED (silent wrong results on CUDA, OpenCL, WebGPU, WebGL and Wasm; CPU was right):** a loop with a compile-time trip count inside an `if`, whose result is used after the
  `if`, returned the value from before the loop in every thread that took the branch. `LoopUnrolling` fully unrolled the loop and linked the last copy to the exit block, but the
  exit block's phi (the join of the `if`) kept the cleared loop header as the source of the loop's value, so the phi never saw it. The full-unroll path now remaps the exit block's phi
  sources to the last unrolled copy (`ILGPU/IR/Transformations/LoopUnrolling.cs`). The same kernel with the condition inside the loop, or the loop unrolled by hand, was unaffected,
  which is why it went unnoticed: `if (label[f] < 0) for (e < 3) { ... m = min(m, ...) }  out[f] = m;` returned `m` unchanged. Found writing the face-propagation kernel of the
  device UV atlas in SpawnDev.ILGPU.ML (a `for` loop of three face neighbours inside `if (face is unlabelled)`; every seed became a chart of its own).
  Bisected on CUDA by switching the O1 passes off one at a time: only `LoopUnrolling` mattered; `Debug` (O0) was right, `Release` (O1) and O2 were wrong.
- Test `LoopInsideIf_ResultReachesTheJoin` (a min and a sum; 4096 threads against a host reference). Red without the fix on CUDA, OpenCL, WebGPU, WebGL and Wasm (2678-3723 of 4096
  threads wrong), green with it on all six; the 216 tests with "Loop" in the name still pass.

## 5.3.8 (forks 2.3.13) - 2026-10-17 - background pipeline builds on WebGPU, CudaAsm.Emit with several outputs, QR fixes

The stable release of the 5.3.8 local builds below (details and measurements in each entry):
- **WebGPU:** `WebGPUAccelerator.PrecompileAsync` / `PrecompileAutoGroupedAsync` build kernel pipelines in the background, in parallel,
  before their first launch (local.7).
- **CUDA:** `CudaAsm.Emit` with several output operands, kept in registers (local.5; forks 2.3.13).
- **QR:** generated codes conform to ISO/IEC 18004 (format bits were transposed; local.6); the decoder reads large, rotated and angled
  codes (local.1, local.2).
- Release gate: full PMT 4816 passed / 0 failed / 415 skipped; one CPU-lane subprocess exited before reporting
  (GlobalExclusiveScanAtScaleTest) and passes on rerun.

## 5.3.8-local.7 (forks 2.3.13-local.3) - 2026-10-17 - WebGPU: build kernel pipelines in the background, in parallel, before their first launch

- **NEW: `WebGPUAccelerator.PrecompileAsync(kernelMethod, groupDim)` and `PrecompileAutoGroupedAsync(kernelMethod)`.** A WebGPU kernel's
  pipeline used to be built at its first launch: the browser compiles the shader when the first submit needs it, one shader at a time,
  with the GPU queue waiting (MEASURED, Chrome on Windows, RTX 4070: a 386 KB register-tiled GEMM shader takes 3.8 s; CUDA/OpenCL first
  launch ~3 ms). Precompiling compiles the IL now (through the same kernel cache the loaders use, so the later `LoadStreamKernel` is a
  cache hit) and builds the pipeline with `createComputePipelineAsync`, which the browser runs on background threads and in parallel;
  the first launch finds it in the shader cache by its exact WGSL (the @workgroup_size patch of a KernelConfig launch is applied by ONE
  helper shared by dispatch and precompile). MEASURED in Chrome, 4 distinct 50 KB shaders: first-launch compiles 1571 ms, async in
  parallel 511 ms. Start several, await them together, and await them before the kernels launch (a launch while its pipeline is still
  building compiles it a second time). Kernels with dynamic shared memory are skipped. A failed precompile caches nothing, so the first
  launch compiles and reports the error the usual way.
- Test `ShaderPrecompile_FirstLaunchUsesPrecompiledPipeline` (asserts the first launches compile NO new shader, checks output; red-checked
  by precompiling the unpatched source: it fails "2 -> 3"). Full WebGPU lane 1437 passed / 0 failed / 23 skipped.

## 5.3.8-local.6 (forks 2.3.13-local.3) - 2026-10-17 - QR codes now conform to ISO/IEC 18004 (the format bits were transposed)

- **FIXED: every generated QR code was unscannable by other readers, and our decoder could not read anyone else's.** `QREncoder.PlaceFormatInfo` wrote the 15 format bits
  transposed (MSB at row 0 / column 8 instead of row 8 / column 0; the second copy in the wrong order too), and `QRDecoder.ReadFormatInfo` read the same transposed
  positions, so every round-trip test passed while real scanners rejected the code (found by Tuvok in SpawnDarkly). Both now use ISO/IEC 18004 7.9 positions.
  MEASURED against independent implementations: zxing-cpp reads 300 of 300 codes the encoder makes (random text, 1-200 bytes, all four EC levels, versions 1-12+);
  before the fix 0 of 40. OpenCV's detector reads 21 of 24 (the rest are its own detector's misses; zxing-cpp reads those). python-qrcode's codes (byte, alphanumeric,
  numeric; all EC levels; versions 1-13) decode here 160 of 160 plus the fixed cases; before the fix nearly all failed. Tests `QR_Encoder_FormatInfoSitsAtTheIsoPositions`
  (geometry asserted directly, both copies, independent of our decoder) and `QR_Decoder_ReadsCodesFromAnIndependentEncoder` (three python-qrcode matrices embedded).

## 5.3.8-local.5 (forks 2.3.13-local.3) - 2026-10-17 - CudaAsm.Emit with several output operands, kept in registers

`CudaAsm.Emit` could only return ONE value (`out T0, ...`), so an instruction with several result registers had to use
`EmitRef` with `Ref<T>` / `Input<T>` structs. That form round-trips every operand through a local-memory slot: the PTX of a
register-tiled bf16 tensor-core GEMM (`mma.sync.m16n8k16`, 16 MMAs) contained 232 `ld.local` and 256 `st.local`, and the kernel
ran at 9% of the card's tensor throughput. The compiler already derives every argument's direction from the method
parameter (`IsOut`) and the PTX backend allocates one register per output, so only the C# overload set was missing:
`Emit(asm, out T0, out T1 [, out T2, out T3], T_k ...)` for 2 to 4 outputs and up to 16 operands in total
(generated from `CudaAsm.Generated.tt`). The overloads alone still left each `out` local in local memory (the frontend gives an
address-taken local an alloca, and the emit node takes its pointer), so the PTX backend now keeps an `out` local whose only uses are
one emit's output, loads of it, and the frontend's zero-initialising stores in the register the statement wrote (loads become register
moves, the dead stores are dropped): `PTXCodeGenerator.IsPromotableEmitOutput`. Measured on an RTX 4070 with a 128x128 bf16 tensor-core
GEMM: PTX `ld.local`/`st.local` 232/256 -> 0/0, 3.7 -> 35 TFLOPS; a flash-attention kernel 4.3 -> 9-14 TFLOPS.
Tests (CUDA lane, other backends skip): `CudaAsm_FourOutputs_ComputeInRegisters` (also asserts no `st.local`/`ld.local` in the PTX),
`CudaAsm_LoopCarriedOutputs_KeepTheirValues`. The four-package bundle is bumped together (forks 2.3.13-local.3, wrapper 5.3.8-local.5).

## 5.3.8-local.2 (forks 2.3.12) - 2026-10-15 - QR decoder: it read the wrong text, could not read large codes, rotated codes or codes seen at an angle

Found by reading a code off a robot camera (Lenticulous): the decoder returned a confident wrong answer
(`LNT1:c31d3c46` came back as `lnd12c21d3c66` plus junk). Measured before the fix with a harness that encodes a code,
inverts K random data modules and decodes: ONE inverted module decoded wrongly 31% of the time, ten inverted modules 87%
wrongly, and the decoder almost never reported failure; a clean version 5 code never decoded at all. Only the wrapper
(`SpawnDev.ILGPU`) changes; the forks are untouched.

- **Reed-Solomon correction was wrong beyond a single error, and failures were returned as data** (`QRDecoder`). The
  syndromes were evaluated on the reversed polynomial, the error values came from the first syndromes only ("for
  simplicity", not Forney), and `DeinterleaveAndCorrect` kept the damaged bytes of an uncorrectable block "best effort".
  Now Berlekamp-Massey, Chien search and Forney, the repaired block is checked by recomputing its syndromes, and a block
  that cannot be repaired fails the decode (null) instead of producing text.
- **Binarisation took a local mean from 9 sample points** (CPU `Binarize` and the GPU `BinarizeKernel`). Inside any dark
  region all nine samples were dark, the threshold went to -5, and the dark core of a finder pattern turned light, so a
  large code had no finder patterns. Now block-based adaptive thresholding: a black point per 8x8 block (mean for blocks
  with contrast, half the level or the neighbours' average for flat blocks), then the average of the 5x5 blocks around each
  pixel. The GPU path gathers block statistics on the device, runs the sequential black-point step on the host over those
  statistics only, and thresholds every pixel on the device; CPU and GPU agree exactly.
- **Finder detection merged look-alikes into the real finder and rounded the version down.** A few data modules that
  resemble a finder pattern were averaged into the real finder and moved its centre; the version came from a truncating
  division, which errs low on any small underestimate. Now only candidates of similar module size merge, candidates seen
  on a single row are dropped when three better-supported ones remain, the triple is scored on square legs and equal sizes
  as well as the right angle, and the nearest version is tried first, then its neighbours (safe: a wrong version fails the
  Reed-Solomon check).
- Clean decode, payload lengths 1-150 at all four levels, 3 px and 6 px modules, two alphabets: 2400 of 2400 exact. Before:
  36 to 59 of 150 per level. Damaged codes within the code's capacity decode exactly (single block and multi-block);
  beyond it the decoder returns null, never wrong text (0 of 600 in the harness).
- **Tests** (`BackendTestBase.QRTests.cs`, every backend): `QR_Decode_CorrectsModuleErrors`,
  `QR_Decode_BeyondCapacityNeverReturnsWrongText`, `QR_Decode_EveryPayloadLengthAtEveryECLevel`,
  `QR_Decode_SurvivesBlurAndLowResolution`, `QR_Decode_GPU_MatchesCpu`. Red-checked against the original decoder: all five
  fail on all 7 backends (35 of 51 in the scoped run); with the fix 51 of 51 pass (CPU, CUDA, OpenCL, WebGPU, WebGPU without
  subgroups, WebGL, Wasm). The two older round-trip tests pass on the broken decoder too, which is why none of this was caught.
- **Rotation and perspective** (local.2; new `QR/QRLocator.cs`). The decoder located the code with a single row scan and
  sampled it through an affine map of the three finder centres: it failed on ANY rotation (3 degrees missed the top-left
  finder, 10 degrees found none) and could not read a code seen at an angle. Now:
  - Finders are found by scanning rows for 1:1:3:1:1 and confirming each hit along the vertical, horizontal and diagonal
    through its centre (the ratio holds along any line through the centre, so this is rotation-invariant); the size
    cross-check allows a 3x foreshortening instead of 40%, which is what blocked tilted codes.
  - The module size is measured along each leg (top-left to top-right, top-left to bottom-left) at both end finders, by walking
    out through dark core, light ring and dark ring, so a rotated or squeezed code gives the right version.
  - Modules are sampled through a projective transform (homography). It is tried first on the plain parallelogram through the
    three finders (exact for a flat code seen face-on or rotated, no search), and, if Reed-Solomon fails, again anchored on the
    alignment pattern, which is searched near where the finders predict it and accepted only if the whole 5x5 pattern matches.
  - The flat-block cut-off in the binariser follows the image's own noise: the lower-quartile block range x1.5, capped at half of
    the 95th-percentile (code) contrast and never below 24. A noisy flat block used to span more than the fixed 24, was
    thresholded at its own mean, and speckled the background.
  - Measured (harness, level H, 40 payloads per row): rotation 3, 8, 15, 30, 45, 60, 90, 135, 180, 270 degrees: 40/40 each
    (was 0/40); yaw tilt 15 to 55 degrees: 40/40 for versions 2 and 5; pitch 40: 40/40; yaw 35 + pitch 20 + roll 12: 40/40;
    a camera-like view (6.5 px modules, yaw 30, roll 8, blur): 40/40, with sensor noise sigma 20: 38/40 (was 6/40); dark
    scene (levels 2-30) and low contrast (90-160): 40/40. Clean sweep still 2400/2400. In none of these did the decoder
    return wrong text.
  - **Tests**: `QR_Decode_ReadsRotatedCodes`, `QR_Decode_ReadsPerspectiveViews`, `QR_Decode_ReadsCameraLikeViews`. Red-checked: all
    three fail on all 7 backends against the previous decoder (21 failures); the full QR decode set passes 72 of 72.
- **Limits, measured and not fixed:** a version 1 code has no alignment pattern, so strong perspective on a version 1 code does
  not read (rotation does); a tilt of 65 degrees yaw or 60 degrees pitch does not read; blur plus heavy noise together can still
  fail. `Decode`/`DecodeAsync` take a managed RGBA `byte[]` and `DecodeAsync` copies the binary image and the grayscale image
  back to the host: there is no overload for a JS typed array or a GPU buffer, and the finder search is CPU. Plan: a
  GPU-resident finder search and the typed-array / buffer overload.

## 5.3.7 (forks 2.3.12) - 2026-10-13 - wide kernels under Blazor WASM AOT; discrete GPU on hybrid machines (PR #9)

- **Blazor WebAssembly AOT: loading a kernel with 6 or more parameters killed the .NET runtime** (fork change). Under
  AOT, `LoadStreamKernel`, `LoadAutoGroupedStreamKernel` and `LoadImplicitlyGroupedStreamKernel` on WebGPU, WebGL and
  Wasm hit a Mono assertion (`interp.c:3420`, "couldn't compile wrapper") and every later call did nothing. Found by
  `FusedFFN_TiledLinearGELU_Correct` on an AOT run of the suite.
  - Cause: the browser backends' launcher is a `DynamicMethod` taking `(Kernel, AcceleratorStream, index, params...)`,
    so it runs in Mono's interpreter. Creating a delegate to an interpreted method with more than 8 parameters needs an
    entry wrapper the AOT compiler builds only for signatures that compiled code invokes. Whether a shape crashed
    depended on what else the app happened to call, and the crash came at delegate CREATION: a load-only test died too.
  - Fix: new `Accelerator.SupportsBoxedLaunch` (true on the browser backends), `LoadBoxedLaunchKernel` /
    `LoadBoxedLaunchImplicitlyGroupedKernel` / `LoadBoxedLaunchAutoGroupedKernel` and `Kernel.LaunchBoxed`. The stream
    loaders (`KernelLoaders.tt`) use them to launch with boxed arguments and never create the launcher delegate. The
    launcher already boxed its arguments for `RunKernel`, so the work per launch is the same. CUDA, OpenCL and CPU are
    unchanged.
  - Still on the old path: the explicit-stream loaders (`LoadKernel`, `LoadAutoGroupedKernel`,
    `LoadImplicitlyGroupedKernel`) return the launcher delegate itself, so a 6+ parameter kernel loaded that way under
    AOT works only if compiled code invokes that delegate type (yours does, when you call it). Specialized kernels
    (`SpecializedValue<T>`) also keep the delegate path. For wide kernels under AOT, prefer the stream loaders.
  - Tests: `KernelArity_1` - `KernelArity_11` (5 to 12 parameters, every loader shape, one never-invoked signature).
    Red-checked under AOT: without the fix the 6, 9 and 12 parameter stream kernels and the unused signature crashed
    on WebGPU and Wasm. With it, the full AOT run of the browser lanes passed (2729 passed, 0 failed).
  - The buffer creation-site tests (`NamesCreationSite`, `NamesGenericCreationSite`) report Unsupported under AOT,
    where `StackTrace` does not expose AOT-compiled frames (sites read "(unknown)"); they still run interpreted.
- **PlaywrightMultiTest (test runner)**: a test passes only when its row reports success. Before, a page whose .NET
  runtime had died marked every later test passed (that is how the crash above first ran green). A dead runtime is
  now detected from the console, the test fails, and the page is recycled; each browser test has a hard cap
  (`PMT_BROWSER_TEST_TIMEOUT_SEC`, default 720) so a wedged page cannot stall the run.

- **Hybrid GPU laptops picked the wrong device.** On desktop, `CreatePreferredAccelerator(Async)` took the first
  non-CPU device and `Context.GetPreferredDevice` sorted by memory only. Integrated GPUs and OpenCL CPU runtimes report
  system RAM, so an Intel HD 620 + NVIDIA 940MX laptop got the integrated GPU or Intel's OpenCL CPU runtime instead of
  the 940MX. On an RTX 4070 PC, `GetPreferredDevice(false)` picked the OpenCL RTX 4070 over CUDA (a memory tie).
  - New `DevicePreference.OrderByPreference(devices)` / `context.GetBestDevice()` rank CUDA > discrete OpenCL GPU >
    integrated OpenCL GPU (`CL_DEVICE_HOST_UNIFIED_MEMORY`, Intel vendor as the fallback) > other OpenCL >
    WebGPU > WebGL > Wasm > other > CPU; memory size only breaks ties. `CreatePreferredAccelerator(requirements)`,
    the desktop path of `CreatePreferredAcceleratorAsync` and the WPF demos use it. The fork's
    `Context.GetPreferredDevice` is unchanged (stays close to upstream).
  - Browser: the first cut put WebGPU, WebGL and Wasm in one bucket sorted by memory, and Wasm (2 GB) outranked
    WebGPU in the sync `CreatePreferredAccelerator(requirements)`. They now have explicit ranks.
  - WebGPU: `WebGPUDevice.GetDevicesAsync` lists a distinct high-performance adapter FIRST, compares adapters on
    vendor + architecture + device + description (Chrome leaves `info.device` empty, so two GPUs compared equal), and
    keeps a high-performance adapter when the default request returns null. Chrome on Windows currently ignores
    `powerPreference` (crbug.com/369219127), so there is no change in Chrome today.
  - Tests: `DevicePreference_RanksCudaThenDiscreteThenIntegratedThenCpu` (desktop, real device list, integrated
    detection checked independently) and `DevicePreference_Browser_WebGPUThenWebGLThenWasmThenCPU` (red-checked
    against the bucket ranking).
- **`Group.BarrierPopCount` / `BarrierAnd` / `BarrierOr` were wrong on 4 of 7 backends** (nothing in the suite called
  them). Wasm emitted nothing (no barrier, unset result); WebGPU emitted only `workgroupBarrier()` and never computed
  the result; WebGL emitted a comment (silent unset result); the CPU accelerator's sequential processor returned
  `BitArray.Count` - the bit-array LENGTH (at least 1024), not the active-thread count - as the participant count,
  so `BarrierAnd` was false for every group smaller than 1024 threads (fork change).
  - WebGPU: a workgroup atomic counter (reset by invocation 0, `atomicAdd` from counted invocations) and a
    `workgroupUniformLoad` of the total, so the result is uniform and can control later barriers
    (`while (Group.BarrierOr(changed))`).
  - Wasm: one shared-memory counter per site, verified reset, `i32.atomic.rmw.add`, an RMW(+0) read, three barriers
    (counted in all four barrier scans of the phase state machine).
  - WebGL: throws `UnsupportedKernelFeatureException` (no shared memory or barriers).
  - CPU: the sequential processor keeps a live active-thread count.
  - Test `PredicateBarrier_PopCountAndOr_MatchesReferenceTest` (4 groups x 64: all true, all false, every third, last
    lane only; plus a second barrier to catch a counter carried over). Before: failed on WebGPU, WebGPU-no-subgroups,
    Wasm, CPU and WebGL (accepted the kernel); CUDA and OpenCL passed. After: 6 pass, WebGL a typed rejection.
- **`UnsupportedKernelFeatureException` can be caught by its own type** (fork change). `Backend.Compile` wrapped every
  non-`InternalCompilerException` in `InternalCompilerException`, so the documented
  `catch (UnsupportedKernelFeatureException)` never fired (callers had to search the inner-exception chain).
  `NotSupportedException` and its subclasses now pass through.
- **Capability selection follows what the device can really do.**
  - `RequiresFloat16Native` now accepts a WebGPU device whose adapter offers `shader-f16`. It used to reject WebGPU
    always, so in the browser a kernel asking for native f16 fell through to ILGPU's CPU accelerator on the UI thread.
  - `RequiresSubGroups` is a correctness gate: Wasm (emulated warps, `WarpSize` 8) and CPU (simulated warps) now
    pass - both run `Warp.*` / `Group.Broadcast` correctly. WebGPU now requires the adapter's `subgroups` feature
    (it used to pass unconditionally and fail at dispatch).
  - New `WebGPUILGPUDevice.AdapterSupportsShaderF16` / `AdapterSupportsSubgroups`: the adapter's features, known at
    enumeration (the accelerator requests both whenever the adapter has them). `ForceEmulatedF16` is honored.
- **A second WebGPU accelerator on the same device threw "adapter is consumed".** A `GPUAdapter` creates one device;
  the second `CreateAcceleratorAsync` on the same `WebGPUILGPUDevice` re-used it and every `requestDevice` fallback
  threw. Later accelerators now request a fresh adapter for the same GPU (same power preference; a different GPU
  throws a clear error asking for a new `Context`).
- Tests: `AcceleratorRequirements_Browser_SubgroupsAndNativeF16FollowTheDevice` (WebGPU lane: selection vs a fresh
  accelerator's real features, ForceEmulatedF16, Wasm/CPU/WebGL subgroup gates, two accelerators on one device, native
  f16 selects WebGPU) and `Satisfies_SubGroups_PassesOnCpuAndCuda` (desktop, plus a real CPU `Warp.Shuffle`).
  Red-checked each: old f16 gate -> "Satisfies(RequiresFloat16Native)=False but the accelerator got shader-f16=True";
  Wasm rejected -> "Wasm Satisfies(RequiresSubGroups)=False"; adapter re-use -> "adapter is consumed".
- **Memory reclaim no longer throws and swallows on the browser backends** (fork change). `ReclaimDeviceMemory` and
  `AllocateWithReclaim` "flushed" with `accelerator.Synchronize()` inside a catch-all; on WebGPU / WebGL / Wasm that
  throws `NotSupportedException`, so every reclaim threw, swallowed, and submitted nothing. They now `Flush()` on the
  browser backends and still `Synchronize()` on desktop. Test `MemoryPressure_ReclaimSubmitsWithoutSwallowedSyncThrowTest`
  (all lanes) counts first-chance throws; red-checked with the old call (2 swallowed throws on WebGPU, WebGL, Wasm).
- XML docs corrected: the browser accelerators' `RequiresAsyncDeviceCopy` (sync device copies are ordered, they do
  not throw), `MemoryBuffer.CopyFromBufferAfterDrain`, `RequiresFloat64Strict`, the desktop order in
  `CreatePreferredAcceleratorAsync(requirements)`. The WebGL in-kernel scan/reduce error now names
  `CreateReduction` / `Reduce` (there is no `CreateReduce`).
- PR #8 (WebGPU canvas present via a compute pass for an Intel HD 620 driver bug) was closed unmerged: the fix for
  that machine is a newer driver, not a slower path in the library.
## 5.3.6 (forks 2.3.11) - 2026-10-12 - reclaim idle GPU memory before the driver spills

- **A process running several models ran out of VRAM without ever failing an allocation** (Vertex: a chat model,
  Whisper, Kokoro and a sentence encoder on a 12 GB RTX 4070). On Windows the NVIDIA driver's default "CUDA sysmem
  fallback" places an allocation that does not fit in system RAM instead of failing it, so a reclaim that waits for an
  allocation to throw never runs. MEASURED: 14.7 GB of live buffers, 7.3 GB of it idle in buffer pools, 1.4 GB spilled,
  and a one-sentence reply took 5.5 minutes. Reclaim was also per pool: one model could not free another's idle memory.
  - `IDeviceMemoryReclaimer` (ReclaimableBytes, LastUsedTimestamp, Reclaim): a holder of memory it can give back.
    `accelerator.RegisterReclaimer` / `UnregisterReclaimer`; `accelerator.ReclaimDeviceMemory(bytes)` asks the holders,
    least recently used first.
  - Once anything is registered, `Accelerator.AllocateRaw` checks free device memory first (`TryGetFreeMemory`: CUDA
    `cuMemGetInfo`, cached for `FreeMemoryCacheDuration` against the allocations made since) and reclaims when the
    allocation would leave less than the headroom (`DeviceMemoryHeadroomBytes`, default 512 MiB capped at 5% of the
    card). An allocation that still throws gets the same reclaim and one retry. Nothing registered = one null check.
  - Reclaim stands down while any CUDA stream on the accelerator is capturing (`CudaStream` Begin/EndCapture and
    dispose maintain the count): a free during a Global-mode capture invalidates it and poisons the context.
  - SpawnDev.ILGPU.ML 5.3.7 registers every `BufferPool`.
  - Tests (CUDA): `Tests_MemoryPressure_ReclaimsIdleMemoryBeforeAllocating` - red-checked: with the pre-allocation check
    disabled the holder gave back 0 MiB (the driver accepted every allocation by spilling) -
    and `Tests_MemoryPressure_LeastRecentlyUsedHolderGivesBackFirst`.
- On SpawnDev.SpawnJS 3.0.3.

## 5.3.5 (forks 2.3.10) - 2026-10-07 - no static fields on generic view structs (Mono WASM AOT)

- **A Blazor WASM AOT app trapped with "RuntimeError: function signature mismatch"** (Tuvok, SpawnScene). After ILGPU
  built a launcher for a kernel whose parameter is a generic struct wrapping a view - every grid-stride body:
  `CreateInitializer`, `CreateScan`, reductions - shared generic AOT code calling a generic method over that view
  (`Allocate1D(int[])` -> `CopyFromCPU<int>` -> `HasNoData<ArrayView1D<int, Dense>>`) jumped to a target with the wrong
  signature, or asserted in `interp.c:2737` (`init_jit_call_info`, gsharedvt out-sig wrapper not in the image).
  `WasmDedup=true` traps too. In SpawnScene an int[] upload after a training (GpuDensify's `CreateScan`) killed the page.
  - Reduced to a repro with NO ILGPU code: a generic view struct whose `HasNoData<TView>` instance is not precompiled,
    STATIC FIELDS on that struct (a static constructor), a bound delegate to a runtime-instantiated generic method whose
    signature carries a generic body wrapping the view, and a cross-assembly shared generic call to `HasNoData` on it.
    As static properties the same repro passes. A Mono runtime fault; ILGPU now avoids its ingredient.
  - `ArrayView<T>`'s `ElementSize` / `BitsPerElement` / thread-static packed scratch moved to the generic static class
    `ArrayViewStatics<T>` (computed once, as before; the struct forwards through static properties; `Empty => default`).
    `ArrayView1D/2D/3D` (`ArrayViews.tt`) `ElementSize` / `Empty`, `DataBlock<...>` (`DataBlocks.tt`) `ElementSize` and
    `VariableView<T>.VariableSize` are static properties. Public names unchanged; no consumer reads them as fields.
  - Test: `GenericDeviceStructsDeclareNoStaticFieldsTest` (all lanes) - red-checked by re-adding a static field to
    `VariableView<T>` (fails, naming it). The suite runs browser lanes interpreted, so this guard keeps the cause out;
    the AOT effect was verified in SpawnScene's AOT build (every trapping probe passes, its trainer gate passes on AOT).
  - Full PMT against 5.3.5-local.1: 4638 passed / 0 failed / 387 skipped (5.3.2 full: 4617/0/387).

## 5.3.4 (forks 2.3.9) - 2026-10-07 - device-to-device CopyTo on WebGPU and Wasm

- **`src.CopyTo(dst)` between two device buffers threw on WebGPU and Wasm** (Tuvok). ILGPU dispatches a view copy to
  the SOURCE buffer's `CopyTo`, and both browser backends treated every target as host memory: WebGPU threw
  "Synchronous GPU to CPU copies are not supported in WebGPU backend" and Wasm threw `ArgumentNullException`
  ("destination", a Marshal.Copy to a device buffer's null host pointer). Only `dst.CopyFrom(src)` worked. Found by
  SpawnScene copying a `SuperResolutionPipeline` result (a `MemoryBuffer2D`'s flat view) into a 1D buffer.
  - WebGPU (`WebGPUMemoryBuffer.CopyTo`): a WebGPU target records `CopyBufferToBuffer`, as `CopyFrom`'s device branch does.
  - Wasm (`WasmMemoryBuffer.CopyTo`): a Wasm target takes the target's ORDERED device copy (`CopyFromBufferOrdered`),
    so it still runs after the kernel producing the source.
  - WebGL and the desktop backends were already right. Host targets are unchanged (still async-only on the browser).
  - Test: `DeviceCopyToFromSourceSideTest` (a 1D buffer with a pending producer, and a 2D buffer's flat view, both
    copied by `CopyTo` into 1D, all backends) - failed on WebGPU and Wasm before the fix. PMT `Copy`: 244/0/45.

## 5.3.3 (forks 2.3.9) - 2026-10-05 - exclusive scan on WebGPU and Wasm

- **Open (not fixed here): a Wasm codegen bug.** In `WasmGroupExtensions.ExclusiveScanWithBoundaries`, building the
  right boundary from a conditional (`DimX > 1 ? scanResults[DimX - 2] : Identity`, or `scanResults[Math.Max(0,
  DimX - 2)]`) made the Wasm backend emit a function WebAssembly rejects: "expected 1 elements on the stack for
  return, found 0". The scan fix avoids it (Wasm uses PTX's boundary pairing); the codegen fault itself is open.

- **`CreateScan(ScanKind.Exclusive)` was wrong on WebGPU and Wasm past one chunk** (Tuvok, 5.3.3-local.1). A global
  scan covers its input in workgroup-sized chunks (1,024 elements on a 1,024-thread WebGPU group), carrying each chunk's
  total into the next through the backend's `ExclusiveScanWithBoundaries` right boundary and
  `ExclusiveScanNextIteration`. Backends pair those two differently: PTX returns the INCLUSIVE total and adds nothing;
  CPU/OpenCL return the EXCLUSIVE value of the last lane and `NextIteration` adds the last lane's value. WebGPU and Wasm
  mixed them - an inclusive total plus the last lane - so every chunk whose last element was non-zero counted it twice.
  Every first error sat at a multiple of 1,024 and was exactly one too high. Found by SpawnScene, whose GPU densify
  compacts 600K-1.6M splats with an exclusive scan: kept rows collided (~250-300 lost per densify step) and some output
  rows were never written.
  - WebGPU (`WebGPUGroupExtensions`): the right boundary is now the last lane's exclusive value (CPU/OpenCL pairing).
  - Wasm (`WasmGroupExtensions`): `ExclusiveScanNextIteration` no longer adds the last lane (PTX pairing). Computing the
    exclusive boundary there instead made the Wasm backend emit a function that fails to compile ("expected 1 elements
    on the stack for return, found 0") - a separate Wasm codegen bug, not fixed here.
  - Inclusive scans were correct everywhere; CPU, CUDA, OpenCL and WebGL exclusive scans were correct.
  - Tests: `GlobalExclusiveScanAtScaleTest` / `GlobalInclusiveScanAtScaleTest` (n = 4,097 / 70,000 / 615,764 /
    1,600,003, sparse and dense, against a CPU prefix sum, all backends; the global-scan tests stopped at 8,000).
    Before the fix the exclusive one failed on WebGPU, WebGPU-no-subgroups and Wasm, with every first error +1 at a
    multiple of 1,024. `AlgorithmScanWithBoundariesTest` now checks the PAIR exactly - the backend's own
    `ExclusiveScanNextIteration` on its own boundaries must give the group's total - where it accepted any right
    boundary from 0 to the total. PMT `Scan` on all backends: 190/0/30.

## 5.3.2 (forks 2.3.9) - 2026-10-04 - persisted shaders with early (pre-IR) hits, faster WGSL generation, exact subnormal Half, Firefox video copy, WebGPU batched-dispatch arenas; SpawnDev.SpawnJS 3.0.1

- **DelegateSpecialization kernels have a stable identity, so their shaders persist too** (Geordi, 5.3.2-local.12,
  forks 2.3.9-local.3). `DelegateSpecializationRewriter` named each specialization's dynamic assembly with a GUID, so
  the kernel's identity changed every session and an exported shader could never hit again: they were the only
  kernels an app recompiled on every start (ILGPU.ML's broadcast Add/Mul/Div: 3 per Anaglyphohol page). The name is
  now a stable FNV-1a hash of the kernel's and its targets' signatures (still distinct per specialization).
  `ShaderArtifactSerializer.IsExportable(kernelId)` says which identities export (static kernels + these).
  - Test `PrecompiledShaders_DelegateSpecialization_ExportsAndHitsAcrossRewrites`: a specialization compiled on one
    accelerator, exported, imported and re-emitted on a FRESH accelerator loads as an early (pre-IR) hit and runs
    correctly. MUTATION (GUID naming back) fails it. PMT `DelegateSpec` on all backends 60/0/5; `PrecompiledShaders`
    WebGPU 9/0.
  - ILGPU core change: all four package versions bumped together (`_check-fork-version-sync.bat` OK).

- **Persist a session's compiled shaders; a stored kernel skips IR too** (Geordi, 5.3.2-local.11). For apps that
  compile the same kernels in every session (a browser extension's content script runs once per page).
  - `ShaderArtifactSerializer.ExportCache()` writes the WebGPU artifacts this session compiled (WGSL + dispatch
    metadata) as compact JSON; `ImportCache(json)` registers them in a later session. The export carries
    `LibraryVersion` (this build's informational version) and an import from any other build registers nothing.
    Kernels emitted at runtime (a dynamic assembly, new every session) are left out: they could never hit again.
    `ShaderArtifactCache.Snapshot()` / `Register(kernelId, profileKey, specKey, artifact)` are the raw form.
  - **Early hit.** `WebGPUBackend` now checks the cache BEFORE ILGPU builds the kernel's IR (an override of
    `Backend.Compile<THook>(entry, specialization, hook)`), so a hit skips IR construction, the IR transformations and
    the WGSL generation - the old hook ran after the IR and skipped only the WGSL. It needs the entry point's
    shared-memory specification, which the metadata now records (`SharedMemoryStaticSize` / `SharedMemoryHasDynamic`,
    also written by the offline `ShaderCompiler`); an artifact without it falls back to the old late hit.
    `ShaderArtifactCache.IrSkippedHits` counts early hits (they also count in `Hits`); `TryPeek` looks up without
    counting.
  - MEASURED (Anaglyphohol cold start, Blazor AOT, CPU profile): compiling 119 DAv3 kernels took ~770 ms, ~400 ms of
    it IR work that ran even on a hit. The store for DAv3 + VDA is 131 kernels, ~3 MB of WGSL.
  - Test `PrecompiledShaders_ExportImport_EarlyHitSkipsIrAndDispatches`: export, clear, import, reload - both a
    scalar-parameter kernel and a static-shared-memory kernel load as early hits with zero misses and dispatch
    correctly; a foreign-version export imports nothing. MUTATION (early hit drops the scalar packing) fails it.

- **Faster WGSL kernel compiles: two text passes in `WGSLKernelFunctionGenerator.GenerateCode`** (Geordi, 5.3.2-local.9).
  MEASURED in a cold Anaglyphohol start (DAv3 Small, Blazor AOT, CPU profile across the page load): 937 ms of the
  ~2 s to the first 3D image was ILGPU compiling kernels in C#, 541 ms of it in `GenerateCode`. Two parts were text
  processing of WGSL already generated:
  - Dead-variable elimination (PHASE 4) searched every line for every hoisted `var v_N` declaration
    (O(declarations x body); ~150-250 ms). It is now one tokenizing pass plus a per-identifier count of the lines that
    mention it; a removed line still stops counting as a reference for the lines after it, as before. EQUIVALENCE:
    with `DEAD_VAR_ELIM_CHECK` defined, every generated kernel also runs the old scan and throws on any difference -
    the full PMT WebGPU lane (693 pass / 0 fail / 8 skip) ran that way with no difference.
  - The post-processing regexes were `RegexOptions.Compiled`, which browser WebAssembly cannot honour (no
    Reflection.Emit), so they ran on the regex interpreter (~80 ms). They are `[GeneratedRegex]` now: plain C#,
    AOT-compiled with the app. One was also constructed on every kernel compile.

- **Half -> float is exact for SUBNORMALS on Wasm, WebGL and WebGPU's emulated f16** (Geordi, 5.3.2-local.8). All three
  emulated decoders (`WasmKernelFunctionGenerator.EmitF16ToF32`, GLSL `_f16_to_f32`, WGSL `_f16_to_f32`) flushed
  every fp16 subnormal to +-0, so 2046 of the 65536 patterns came back wrong. CUDA/OpenCL/CPU and native WebGPU f16
  were exact. A subnormal now decodes as `mant * 2^-24`, which is exact and a NORMAL f32 (so no flush-to-zero touches
  it), with the sign bit ORed in.
  - Found through SpawnDev.ILGPU.ML: a model storing its weights as FP16 came out 6.9e-5 off onnxruntime on Wasm only.
  - New tests: `Half_HalfToFloat_ExactAllPatterns` checks all 65536 patterns bit-exact against .NET's decode on all
    six backends. `..._WebGPUEmulatedF16` does the same on WebGPU with `ForceEmulatedF16` set BEFORE its own
    accelerator is created; RunTest's class-cached accelerator reused the natively compiled kernel, and a mutation of
    the emulated decoder went undetected until the test was rewritten that way. MUTATION: the old WGSL decoder fails
    it (2046 wrong). PMT `Half` filter 259/0 on all six backends.

- **Video frames copy on Firefox: `WebGPUExternalImageCopier` falls back to a canvas** (Geordi, 5.3.2-local.7). Firefox's
  `copyExternalImageToTexture` refuses `HTMLVideoElement` and `VideoFrame` sources ("'source' member ... could not be
  converted to any of: ImageBitmap, HTMLImageElement, HTMLCanvasElement, OffscreenCanvas"); Chrome accepts them.
  - The first refusal switches the copier to drawing such sources into a reused `OffscreenCanvas` (2D `drawImage`) and
    copying that: one throw, then no exception per frame. Other source types, and every source on Chrome, are unchanged.
    `WebGPUExternalImageCopier.FrameSourcesThroughCanvas` reports the switch; `ForceFrameSourcesThroughCanvas` forces it.
  - Test `ExternalImageCopy_VideoFrameSource_DirectAndCanvasFallback_ExactPixelsTest`: a `VideoFrame` copied directly and
    through the forced fallback (with a resize) is exact. MUTATION (fallback draws at half width) fails it. Scoped PMT
    14/0 on WebGPU/WebGL/Wasm.

- **Scalar arenas** (`WebGPUBackend.BatchScalarArena`, default on). Under record batching, the per-dispatch scalar
  buffers (packed scalars, view strides, struct scalars) are 256-byte slots of two per-stream arena buffers instead of
  pooled 256-byte buffers. The batch's scalars go up in ONE `writeBuffer` per arena (written before any command buffer
  of the batch is submitted) instead of one per binding, and a repeating dispatch sequence binds the same
  buffer/offset pairs every time. Two arenas because struct scalars are `read_write` and strides/packed scalars `read`,
  and WebGPU rejects one buffer bound both ways in a dispatch. An arena that overflows submits the batch and doubles
  for the next one. i64 spinlock buffers stay pooled.
- **Bind-group reuse** (`WebGPUBackend.BatchBindGroupReuse`, default on). `submitBatch` caches bind groups per device,
  keyed by layout + every entry's (binding, buffer id, offset, size); SpawnJS hold ids are never reused, so an equal key
  is an equal bind group. Bounded: two generations of up to 8,192 groups (a hit in the old generation promotes;
  the old generation is dropped at each rotation), so shapes in use stay cached and retired ones age out. Counters:
  `WebGPUBackend.BatchBindGroupCounters`. Anaglyphohol DAv3 video at one input size: ~2.8k groups, ~1 miss per frame warm.
- Dispatch helper `webgpuDispatchPlan.js` v4; batching requires it (an older helper on the page keeps the per-dispatch path).
- **Batch submit through a pinned heap header** (helper v5, `submitHeader`). The record and data arrays are pinned
  (pinned-object heap); one number crosses - the address of a pinned header - and the helper views the wasm heap at
  the arrays' addresses. Before: two `HeapView`s per submit (a JS round trip each, ~0.6 ms a frame in an Anaglyphohol
  DAv3 AOT profile) and a 10-argument generic `Call` whose instantiation ran in the interpreter.
- **`DelegateSpecialization` launches without reflection** (fork 2.3.9). Each launch used to read the wrapped
  delegate with `GetField("_delegate")` + `GetValue`, allocate a closure, and launch via `Kernel.Launch(params
  object[])` - boxing every argument and invoking the launcher with `DynamicMethod.Invoke`. Now a typed launcher is
  cached per (accelerator, kernel, target) and called directly; the constructor uses `HasSingleTarget`.
- RunKernel reuses its view offset/count dictionaries; `BitsPerElementOf` no longer allocates a closure per call.
- ⚠️ **Raw WebGPU users: flush before your own submit** (behavior since 5.3.1's batched uploads, documented now). A small
  `CopyFromCPU` (up to 64 KB) is RECORDED in the pending dispatch batch as an ordered upload, not written immediately.
  Code that mixes ILGPU with its own `device.queue.submit` must call `accelerator.FlushPendingCommands()` (or
  `stream.Flush()`) first, or the raw work runs before the upload lands. Found by SpawnScene's trainer: a raw dispatch
  read an un-uploaded buffer and zeroed every opacity. Work submitted only through ILGPU is unaffected.
## 5.3.1 (forks 2.3.8) - 2026-10-01 - trim safe (enforced), AOT supported with the IL kept; bool/ulong scalars; exact float `%`

- **Trim safe at LIBRARY level, enforced** (2026-10-01, wrapper 5.3.1-local.10, forks 2.3.8-local.2). ILGPU, ILGPU.Algorithms
  and SpawnDev.ILGPU are `IsTrimmable` and every trim (IL2xxx) warning is a build error. The August pass proved the
  TrimGate app (ILLink only analyzes what an app reaches); the library-level analyzer checks EVERY method and found
  ~150 more sites: SpawnDev.ILGPU 119 (the WebGPU/WebGL/Wasm accelerators' argument marshalling, never gated), core 19
  (CUDA/OpenCL/Velocity/argument mapper), Algorithms 12. Now 0. How:
  - **By-name lookups of ILGPU's own members** (`BaseView`, `IntLength`, `Extent`, `XStride`, index `X/Y/Z`,
    `SpecializedValue.Value`, ...) are ROOTED: `SpawnDev.ILGPU.BrowserTrimRoots.ViewMembers` carries a DynamicDependency
    on the properties+fields of every view/index/stride type, and every lookup method depends on it. Before this, an app
    that never touched e.g. `IntLength` statically could lose the getter and marshal a view wrong, silently.
  - Struct field walks -> `StructureLayout`; own-helper `MakeGenericMethod` -> `UnconstrainedGeneric`; intrinsic handler
    and remap types annotated (`HandlerMethods`/`PublicMethods`, incl. the `static readonly Type` fields feeding them).
  - Velocity: specializers are created by a factory (`() => new Scalar()`) instead of `Activator` over a `Type[]` (the
    trimmer keeps a typeof()'d type but not necessarily its constructor); `TILEmitter` carries `PublicConstructors`.
  - `ShaderArtifactSerializer` uses a source-generated `JsonSerializerContext`. Byte parity with the old reflection
    serializer was PROVEN (full + null-omitted meta, manifest, and old-JSON -> new reader -> identical bytes), so
    manifests written by older precompiler builds still load. `ShaderPrecompiler.Run` is `[RequiresUnreferencedCode]`
    (it scans an assembly; build-time only).
  - NOT `IsAotCompatible`: Reflection.Emit launchers etc. remain (IL3050 visible, 29 core / 43 wrapper). Browser Mono
    AOT with the IL kept runs them (interpreter fallback).
- **Found by the first TRIMMED PMT run (and fixed):**
  - WebGPU RadixSort (any specialized kernel): `NullReferenceException` in `ILEmitter.EmitCall` - the specialized
    launcher looked up `SpecializationCache.GetOrCreateKernel` and `SpecializedValue.Value` by name under a WRONG
    `EmittedType` suppression (neither type is emitted), so the trimmer removed them. Now rooted with DynamicDependency;
    an audit of every older suppression rooted three more of the same class (SpecializationCache ctor via Activator,
    SpecializedValue ctor by signature, index-type X/Y/Z getters).
  - WebGL: EVERY kernel test timed out at 30 s. The GL worker was sent C# ANONYMOUS objects, which SpawnJS marshals
    by reflecting their properties; trimmed, the getters were gone and the worker received `{}`. All payloads (messages,
    kernel params, outputs, uniform fields) are now typed DTOs (`WebGL/WebGLWorkerMessages.cs`, same shapes, lowercase
    names like the Wasm DTOs) rooted by DynamicDependency on `InitializeGLWorker` - a class-level
    `[DynamicallyAccessedMembers]` alone did NOT keep the getters of DTOs stored in a `List<object>`. Wasm DTOs rooted
    the same way. No anonymous objects remain in SpawnDev.ILGPU.
  - Trimmed lanes: WebGPU 685/0, WebGL 557/0, Wasm 724/0.
- **The Demo now publishes TRIMMED** (`PublishTrimmed=true`, test assemblies rooted), so every PMT run tests the
  libraries the way consumers ship them. Previously `PublishTrimmed=false` meant PMT never exercised trimming.
- Gate: TrimGate PASS trimmed (TrimMode=full) and untrimmed; full solution builds with 0 errors under enforcement.

- **`bool` kernel SCALAR parameters work on all 6 backends** (2026-10-01, new test `BoolScalarParam_TrueAndFalse_Arrive`;
  each backend red before its fix). WebGPU emitted `bitcast<bool>(u32)` (invalid WGSL: `BitcastFromU32`/`BitcastToU32`
  now use `!= 0u` / `select(0u, 1u, ..)`); **Wasm received false for true** (scalars are spliced into the worker call as
  text and `true.ToString()` is `True`, not a JS number - `WasmScalarToken`; `char` was likewise its character); WebGL
  put `highp` on a `bool` uniform (illegal in GLSL ES); OpenCL C has no `bool` kernel argument (now `uchar` storage +
  `!= 0`, and `clSetKernelArg` gets 1 byte, not the Int1 IR size); CPU and CUDA rejected `bool` as "not blittable"
  (`ArgumentMapper` now accepts a TOP-LEVEL bool - a struct with a bool field stays rejected - and PTX declares it
  `.param .b8`; the Int1 load already converts to a predicate).
- **WebGL: a `ulong` scalar parameter arrived with its low word 0** - only `long` took the emulated 64-bit uniform pair.
- **WebGPU dispatch host cost** (measured in a browser on Anaglyphohol's DAv3 video frame, 789 dispatches, by
  unprofiled ABLATION - per-dispatch stopwatches cost more than what they time in the interpreter):
  - The batch submit encodes a run of consecutive dispatches into ONE compute pass (was a pass per dispatch), ends it
    before copies / clears / uploads and at every submit, and skips a repeated `setPipeline`. Ordering is the spec's:
    each dispatch in a compute pass is its own usage scope. onnxruntime-web does the same (16 dispatches per pass).
    `WebGPUBackend.BatchSinglePass` (default on) is the A/B switch; webgpuDispatchPlan.js helper v3. MEASURED (same build,
    switch flipped, DAv3 168x98 video frame): ~1 ms of ~44 ms with the .NET interpreter, ~0 under AOT - small; kept
    because it matches the spec and ORT and costs nothing.
  - Scalar packing writes in place (`PackScalarsInto`, BinaryPrimitives into a reused arena array) instead of a
    `byte[]` per value + a type-name string test per scalar - MEASURED ~1 ms of a ~45 ms frame (the packing writes
    were a small part of their stage). The old packer is kept verbatim as `PackScalarsLegacy`;
    `WebGPUBackend.VerifyScalarPacking` packs every dispatch both ways and throws on a byte difference (the WebGPU lane
    ran 683/0 with it on; test `ScalarPacking_AllKinds_VerifiedAgainstLegacy` keeps it in the suite).
  - Diagnostic ablation switches (default off, garbage results while set): `WebGPUAccelerator.DiagSkipRunKernel`,
    `DiagRunKernelStopAfter` (stage exits through RunKernel) and `WebGPUBackend.DiagSubmitAblation` (JS submit parts:
    2 = no bind group / encode, 3 = no submit; a "skip only the scalar writes" mode ran kernels on stale loop bounds and
    HUNG the GPU, so it does not exist).

- **`float` / `double` `%` was inexact or wrong on 5 of 7 backends.** C# defines `x % y` as the exact truncated
  remainder (IEEE fmod: no rounding, the true remainder is always representable). WebGPU, WebGL and Wasm lowered it to
  `x - y * trunc(x / y)`, and CUDA without libdevice used `frac(|x * rcp(y)|) * |y|`: `-7f % 3f` = -1.0000005 (CUDA),
  `0.3f % 0.1f` = 0 and `1e30f % 3.3f` = 0 (WebGPU/Wasm), `1e30f % 3.3f` = 8.8e21 (WebGL), `-6f % 3f` lost its
  signed zero everywhere. New `ILGPU.FloatRemainder.Rem` (float + double) is the shift-subtract long division of the
  significands, integer operations only, bit-exact against .NET on 20M random float and 5M random double pairs. WebGPU,
  WebGL and Wasm route `Rem` on Float32 (Wasm: Float64 too) to it through a binary-arithmetic intrinsic redirect;
  `PTXMath.Rem` calls it. OpenCL (native `fmod`) and CPU were already exact. Emulated f64 on WebGPU/WebGL keeps its
  own `f64_rem` (double-float format, float exponent range) - not covered by this change.
  Test `Remainder_IsExact_FloatAndDouble_KernelAndNoInliningHelper` (kernel and `[NoInlining]` helper, bitwise; red
  on WebGPU, WebGPU no-subgroups, Wasm, WebGL and CUDA before). The old `FloatRemainder_Truncates...` test used
  divisors with exact reciprocals (2, 1.5), which hid it. Found through SpawnDev.ILGPU.ML's ONNX `Mod`.
- **PTX: a bitcast (`Interop.FloatAsInt` / `IntAsFloat`) of a CONSTANT crashed codegen** with a
  NullReferenceException (`LoadHardware` cast a `ConstantRegister` to `HardwareRegister`). Reached once the exact
  remainder was inlined into `PTXMath.Pow`'s `|x| % 2`; latent before. The operand is now moved into a register
  first. `AdvancedMathTest`, `MathIntrinsicsExtendedTest`, `Tests23_PowNegativeBase_IntExp2_NoNaN` (CUDA).
- Note for backend authors: an intrinsic must be registered BEFORE `InitIntrinsicProvider()` - the provider snapshots
  the registrations. The browser backends' `RegisterMathIntrinsics()` runs after it, so those redirects only reach a
  second backend created on the same `Context` (unchanged here; tracked).

## 5.3.0 (forks 2.3.7) - 2026-09-30 - SpawnDev.SpawnJS 3.0.0; WebGPU: disposing a buffer with a pending clear broke the next submit

- **Built on SpawnDev.SpawnJS 3.0.0**, which makes every .NET -> JS call one boundary crossing (arguments, descriptors,
  arrays and the result in one call tape). No ILGPU source change was needed. Measured on WebGPU, same ILGPU code on
  SpawnJS 2.1.20 vs 3.0.0: `createBindGroup` for a 3-entry descriptor 202 -> 38 us (144 -> 21 us without subgroups);
  host time per UNBATCHED dispatch 251 -> 80 us; the default record batch is unchanged (~34 us, already one crossing),
  so dispatch batching stays on. Browser lanes (WebGPU, WebGPU no-subgroups, WebGL, Wasm) on SpawnJS 3.0.0: 2616
  passed / 0 failed / 201 skipped. Minor version bump because the dependency is a new major: an app that pins
  SpawnDev.SpawnJS 2.x directly must move to 3.0.0 (NU1605 otherwise). After upgrading, build clean (see the SpawnJS
  3.0.0 notes).

- **WebGPU: `Dispose()` right after `MemSetToZero()` (before any flush) made the NEXT, unrelated submit fail** with
  "Buffer ... used in submit while destroyed". The clear is recorded and held until submit; 5.2.25 submitted a pending
  record BATCH before destroying, but not the per-dispatch command encoder (capture, bind-group caching). Dispose now
  submits any pending work first. Reported by Tuvok from SpawnScene. Test `Dispose_WithPendingClear_DoesNotBreakNextSubmit`
  (red before, batching on and off); WebGPU lanes 1349/0.

## 5.2.25 (forks 2.3.7) - 2026-09-30 - WebGPU dispatch batching (one JS crossing per submit), `IExternalImageCopier`, memset/copy fixes

### WebGPU: plain dispatches are batched - one .NET->JS crossing per submit
`WebGPUBackend.EnableDispatchBatching` (default **on**). A plain (uncaptured) dispatch no longer builds a
`GPUBindGroupDescriptor` and encodes its pass through interop; it appends numeric records (SpawnJS hold ids for the
pipeline, layout and buffers, offsets, sizes, workgroup counts) to a pinned `double[]`, and the scalar-param /
stride / lock uploads go into one byte arena. A flush hands both to `ilgpuWebGPUPlan.submitBatch` as zero-copy typed
arrays in ONE call, where the bind groups are created and every op encoded. Copies (`CopyFrom` GPU->GPU, the
coalesce gather) and clears are records in the same batch, so they no longer split it.
- Why: SpawnJS marshals a nested object one property `Set` per member - a bind-group descriptor was ~40 crossings.
  MEASURED (ILGPU.ML, DAv2 Small 518, uncaptured WebGPU forward, RTX 4070): 433 -> 41 us host time per dispatch.
- The per-dispatch path remains for dispatch-plan capture and bind-group caching, and until the helper loads.
- Small host uploads (`CopyFromCPU` up to 64 KiB) join the batch as ORDERED records: the bytes are copied into the
  batch arena on the spot, `submitBatch` writes the arena once into a persistent staging buffer and encodes each
  upload as a `copyBufferToBuffer` exactly where it sits. Same ordering as flush-then-write; MEASURED 212 -> 0
  upload flushes per DAv3 forward.
- 1D view arguments resolve their base view through a cached per-type delegate (no `PropertyInfo.GetValue`, no
  reflective dimension extraction for a view that can never need a stride buffer): RunKernel's argument phase
  36 -> 24 ms per DAv3 forward.
- Disposing a WebGPU buffer while a record batch is pending submits the batch first (an upload used to happen on
  the spot, so disposing right after one was always legal and stays legal).
- The helper import URL is versioned by a hash of its content (`?v=`): a fixed URL let a browser keep an old
  helper from its HTTP cache after an upgrade. `WebGPUDispatchPlan.LoadHelperAsync()` is the one supported loader,
  and the module never replaces a newer copy of itself: a test that imported the file by its bare URL got an old
  cached copy that replaced the library's, and every later WebGPU dispatch on the page failed (1,194 in one sweep).

### WebGPU: the `@workgroup_size` patch is built only on a shader-resolve miss
A `KernelConfig` dispatch whose `GroupDim` differs from the compiled size ran a regex over the whole WGSL and made
two full `string.Replace` copies on EVERY dispatch, even when the resolve cache then returned the shader. MEASURED:
49 of the 50 MiB a DAv2 forward allocated in `RunKernel` (~104 KB/dispatch, three gen-2 GCs per forward).

### Fixes
- **WebGPU coalesced kernels read stale inputs** when an input was produced by a still-pending dispatch: the
  coalesce gather was submitted on its own encoder, ahead of the stream. It is now ordered on the stream.
- **OpenCL (fork): a sub-view `MemSet` filled the wrong range** - `CLMemSet` multiplied the raw byte view's index by
  the buffer's element size (4x too far for an int buffer). (Fork change: needs the fork version bump to ship.)
- **WebGL: a host write to a buffer already in the GL worker wiped kernel results** - `MemSet`, `CopyFromCPU` and
  `CopyFromJS` marked the WHOLE host mirror for re-upload; the mirror does not have what kernels wrote since. They
  now post only the written range, in order with the dispatches (`glWorker.js` `uploadBuffer` `dstByteOffset`).
- **Wasm: a 2D/3D view's `IntExtent.X`/`.Y`/`.Z` all returned the view's TOTAL length** - the launcher passed one
  length per view and the codegen answered every extent field from it, so a kernel looping to `m.IntExtent.Y` ran
  X*Y iterations. A directly-passed 2D/3D view now gets one extra i32 parameter per axis (1D views and body-struct
  views keep their layout). `View2D_RowLoop_ExtentAndElements`: red on Wasm before, green after.

Tests: `BackendTestBase.DispatchBatching.cs` - `DispatchBatching_HostUploadsBetweenDispatches_AreOrdered` (upload,
read, upload, read... in one batch; all lanes green), `DispatchBatching_OrderedChain_MatchesReference` (overlapping
sub-view writes at unaligned offsets, scalars, 2D stride upload, clears mid-chain; batching ON and OFF, exact ints;
all 9 lane outcomes green), `Coalesce_InputsFromPendingDispatches_ReadFreshData` (all lanes green),
`View2D_RowLoop_ExtentAndElements` (was red on Wasm; fixed above).

### `IExternalImageCopier`: video / image -> GPU buffer, no readback

New `SpawnDev.ILGPU.Rendering.IExternalImageCopier` (`ExternalImageCopier.Create(accelerator)`), the input-side twin of
`ICanvasRenderer`: copies a `<video>`, `<img>`, canvas, `ImageBitmap`, `VideoFrame` or `ImageData` into an
`ArrayView1D<int>` as packed RGBA8 (R low byte - the layout `ICanvasRenderer` presents).
- **WebGPU** (`WebGPUExternalImageCopier`): `queue.copyExternalImageToTexture` -> `copyTextureToBuffer`, entirely on the
  GPU. When `width*4` is not a multiple of 256 (copyTextureToBuffer's bytesPerRow rule) the rows land in a padded
  staging buffer and one kernel compacts them. Pending ILGPU dispatches are flushed first (the copy runs on the queue
  timeline at call time); refuses to run while a dispatch plan is recording (a copy cannot be replayed).
- **WebGL / Wasm** (`Canvas2DExternalImageCopier`): 2D canvas + `IBrowserMemoryBuffer.CopyFromJS` (pixels stay JS-side).
- Built for Anaglyphohol's per-frame video ingest (the previous route was a canvas getImageData readback per frame).
- ⚠️ Requires SpawnDev.SpawnJS 2.1.20 on WebGPU: 2.1.19 sends `colorSpace: null` and every copyExternalImageToTexture throws.
- Tests: `BackendTestBase.ExternalImageCopy.cs` (aligned 64 px, padded 67 px, reuse across sizes; sub-view with sentinels;
  exact bytes). WebGPU / WebGPU-no-subgroups / WebGL / Wasm green (14/14). Red-checked: bypassing the compaction fails
  the padded + resize cases on both WebGPU lanes while the aligned case passes.

## 5.2.24 (forks 2.3.6) - WebGPU GPU hang / WebGL wrong values: an if/else merge inside a loop with a break

Found by SpawnDev.ILGPU.ML's PMT sweep: style-mosaic's first node (Pad, reflect) hung the GPU and took the whole WebGPU
lane down (every later test failed at requestDevice).

**WebGPU (hang) + WebGL (silent):** for a loop body like `if (s < 0 || s >= n) { if (m == 0) break; ... }`, the
structured emitters' in-loop merge (`StructuredLoopMerge`, 5.2.18) picked a block reachable from BOTH arms - but the
in-bounds path bypasses it to the latch. The latch was emitted inside one arm only; the `s < 0` arm never advanced the
loop (WebGPU: infinite loop, DXGI_ERROR_DEVICE_HUNG; WebGL: 161311 of 161472 values wrong). A merge must now lie on
every in-loop path from both arms back to the header.

**Tests:** `LoopBreakInElseChain_Pad_AllModes` (ML's PadKernel verbatim, [1,3,224,224] -> [1,3,232,232], reflect /
edge / constant vs CPU; red: WebGPU hang + WebGL wrong). Full PMT: 4502 passed, 0 failed, 348 skipped.

## 5.2.23 (forks 2.3.6) - WebGPU: a strided loop after another loop lost its start index (silent wrong results)

Found by the first real WebGPU execution of 5.2.22's own new test (5.2.22 shipped on naga validation only).

**WebGPU - a loop's entry PHI dropped (silent):** when a loop's exit fell through a pass-through block straight into a
following loop, that loop's entry values (e.g. a thread-strided `for (i = t; ...)`'s `i = local_id`) were never
assigned: the break path's exit-chain walk stopped at EVERY loop header, not only enclosing ones, and post-loop
processing skips pass-through exit blocks. Valid WGSL, wrong values - every thread started that loop at 0. Now the walk
stops only at the headers of the current loop and its ancestors. SpawnScene's GPU global positioner: 6 of 24 kernels
changed (only by the added assignments).

**Tests:** `SiblingLoop_StridedLoopAfterLoop_EntryPhi` (new, barrier-free; red: both WebGPU lanes fail with the fix
reverted) and `SyntheticCounter_SiblingStridedLoops_CholeskySolve` (failed on WebGPU in 5.2.22; now names the failing
phase). Full PMT: 4495 passed, 0 failed, 348 skipped (5.2.22: 4487 / 2 failed).

## 5.2.22 (forks 2.3.6) - WebGPU: synthetic loop counter declared out of scope (invalid pipeline)

Found porting SpawnScene's global positioning to the GPU (a dense Cholesky solve in one workgroup).

**WebGPU - "no definition in scope for identifier: `_uf_tile_iter`" (invalid pipeline):** the uniformity transform's
synthetic loop counters (`_uf_tile_iter`, `_uf_group_iter`) were declared at their FIRST use, inside the block of the
first thread-strided loop they rewrote; a later strided loop in a sibling scope only assigned the name. Every counter
is now declared once at function scope and each loop assigns it.

**Tests:** `BackendTestBase.SyntheticCounter_SiblingStridedLoops_CholeskySolve` (red: naga "no definition in scope for
identifier `_uf_tile_iter`" without the fix). Released on TJ's go WITHOUT a PMT sweep on this commit; desktop naga
validation of the repro kernel and of SpawnScene's 41 GPU-solver kernels (Release IL) only.

## 5.2.21 (forks 2.3.6) - WebGPU shader validation fix; two WebGL silent wrong-result fixes

Found porting SpawnScene's bundle adjuster to the GPU (f64 kernels, early returns).

**WebGPU - "redeclaration of 'v_N'" (invalid pipeline):** the structured emitter can emit one IR value's code in two
branches; the WGSL post-processor lifts each block's pointer alias (`let v_N = &paramX;`) to function scope, so the
alias was declared twice. Hoisted aliases are now declared once per name (a name bound to two different expressions
throws). Only Release IL has this shape - always validate WGSL from a Release build.

**WebGL - f64 constants lost their low half (silent):** a double constant was emitted as a runtime decode of its
IEEE bits; with constant arguments ANGLE/FXC folded the decode and reassociated its error term to exactly 0, so a
branch-assigned `1e-14` became `float(1e-14)` and `1.0 / x` returned 100000001754833. Constants are now decoded on
the host with the shader's own single-precision steps (Dekker pair, or the renormalised Ozaki vec4) and emitted as raw
f32 bits - identical to a loaded value, with no runtime decode cost.

**WebGL - a store emitted in two branches was dropped (silent):** multi-slot transform-feedback stores took the next
sequential slot at each emission, so a store the emitter duplicated (e.g. an early-return block reached from two
branches) asked for a slot past the last one and was omitted. Each store address now keeps its slot.

**Tests:** `BackendTestBase.PointerAlias_ViewStoredInTwoBranches_DeclaredOnce` (red: naga "redefinition of v_65"
without the fix; WebGL red on the dropped store), `F64_NonF32ExactValues_KeepLowHalf`,
`F64_BranchAssignedConstant_KeepsLowHalf` (WebGL red before the constant fix), all 9 lanes.

## 5.2.20 (forks 2.3.6) - WebGPU + WebGL: infinite loop when an if/else in a loop has a break in one arm

**Bug (GPU hang, live in 5.2.19 and earlier):** in `for (k..) { if (c) { run++; if (run >= 9) break; } else run = 0; }`
the arm that can break makes the function-wide post-dominator of the `if` lie OUTSIDE the loop, so the structured
emitters looked for an in-loop merge - and took "a branch target that reaches the header through unconditional
branches", which was the ELSE arm's own block. The then-arm walked through the loop latch (`k++` and the loop-variable
copies), the else arm stopped at its own block and never reached it: on the first iteration that took the else arm the
counter never advanced. On WebGPU that is `DXGI_ERROR_DEVICE_HUNG` (found by SpawnScene's GPU FAST-9 detector on the
first photo, 2026-09-28); WebGL had the identical heuristic. **Fix:** `CodeGen.StructuredLoopMerge.FindInLoopMerge` -
the first block BOTH arms reach inside the loop (header and exits excluded), used by the WGSL and GLSL emitters; the
old guess remains only as the fallback when the arms never meet in the loop.

**Test:** `BackendTestBase.LoopLatch_IfElseWithBreak_BothArmsReachLatch` (the minimal shape, and FAST's shape: a helper
that `return`s from inside the loop, called twice), CPU oracle, all 7 lanes. Red-checked on the GENERATED WGSL/GLSL
(`DemoConsole -- addr-helper-wgsl LoopLatchRunKernel`): before, the else arm never reached the counter increment;
after, the latch follows the if/else on every path. Not red-checked by running the broken shader - it hangs the GPU
and resets the display driver on the test machine. Full sweep 4462/0/346.

## 5.2.19 (forks 2.3.6) - Wasm: pipelined dispatch

**Pipelined dispatch (`WasmAccelerator.EnablePipelinedDispatch`, default on).** A flat (no barrier) dispatch of
at most `NonBarrierMinItemsPerWorker` items that is queued behind nothing but other pipelined work is prepared and
posted at launch time to ONE checked-out pipeline worker, without waiting for the dispatches ahead of it. The
worker runs its messages strictly in arrival order (a promise chain in the bootstrap) and does the per-dispatch
memory work itself - zero, copy each buffer range in, struct arguments, kernel, copy out - so results are the
same as the serialized path. Host writes (`CopyFromCPU` / `CopyFromHost` / `CopyFromJS`) and device copies queued
while a pipeline runs go on it too, in order (the training-loop upload pattern). Everything else (barrier kernels,
large grids, a memory grow, an accelerator's first dispatch) takes the serialized path, which first waits for the
pipeline to drain. A failed dispatch fails every later dispatch of the same pipeline ("skipped"), as the
serialized await chain does. Answers are cumulative: the worker answers when something waits (a ping from
`SynchronizeAsync` / a serialized dispatch / an ordered copy), on a failure, or on a 4 ms timer, so a missed ping
costs milliseconds, never a hang.

**The cost was SpawnJS marshalling, not the worker** (worker: 0.02 ms per dispatch). Posting a DTO cost ~0.29 ms
because the POCO marshaller sets every property and every array element with its own interop call; reading an
answer with `GetData<T>` cost as much. Pipelined messages are built by a main-thread JS helper from ONE call (a
packed `byte[]` header, the arguments as one string, buffers and scripts as ids), and an answer is one call.

**Measured (Chrome, 32-element kernel, `BackendTestBase.LaunchCost`):** 0.72-0.78 ms/launch serialized ->
0.134-0.148 ms pipelined (5.3x). ML `SystemOne_Snake_BehavioralClone_AgreesWithTeacher` on Wasm: 117 s -> 36.9 s
with identical results (loss 0.0320, agreement 100%, policy mean 49.1).

**Also:** per-dispatch host overhead cut (view metadata reflection cached per type; the view-layout diagnostic
string is built only when an error message needs it; struct field lists cached) - prepare 0.07-0.09 -> 0.04 ms.
`SynchronizeAsync` used to clear `_pendingWork` after awaiting it (dropping launches made during the await), and a
failure stayed in the list so EVERY later `SynchronizeAsync` rethrew it; it now removes only completed tasks.

**Tests:** `WasmTests.Wasm_Pipeline_DependentChain_MatchesHostReplay` (400 pipelined launches with struct args,
SubView sources, host writes and device copies mid-queue, a barrier kernel behind the pipeline, host replay),
`Wasm_Pipeline_FailedDispatch_SkipsLaterAndRecovers`, `Wasm_Pipeline_AnswersWithoutAWaiter`,
`Wasm_Pipeline_FirstUseCompiles_StayInOrder`; `LaunchCost_TrivialKernel_SyncedAndBatched` prints a pipelined vs
serialized A/B. Wasm lane 705/0/30; full ILGPU sweep 4455/0/346. Red-check note: removing the worker's ordering chain did NOT fail any test -
on V8 a small module's compile resolves before the next queued message runs - so the chain is kept on the
spec's terms, not a demonstrated failure.

## 5.2.18 (forks 2.3.6) - release of 5.2.18-local.1 .. local.8

Everything in the `5.2.18-local.*` sections below. Headlines: CPU lane-independent kernels run as a lane loop
(0.685 -> 0.004 ms per trivial launch, bit-identical); four silent wrong-result bugs fixed that 5.2.17 shipped
(Wasm SIMD non-unit-stride addresses, Wasm SIMD if-conversion joins, WebGL struct-buffer field reads, Wasm host
writes behind queued dispatches); Wasm small-dispatch cost 2.1-2.3 -> 0.57 ms; WebGPU loop-exit / view-helper
miscompiles fixed (local.1); one WebGPU pipeline per kernel (local.2); WebGPU buffer accounting (local.3-5).

## 5.2.18 release fix - WebGPU: 2D/3D auto-grouped kernels ran threads outside the launch extent

**Bug (silent wrong result, live in 5.2.17):** an auto-grouped `Index2D` / `Index3D` / `LongIndex2D` / `LongIndex3D`
kernel on WebGPU had NO range check - only 1D kernels did - and its user dimension was packed as the PRODUCT
X*Y(*Z). The dispatch rounds each axis up to 16x16 workgroups, so on a 33x17 launch the 48x32 threads included
(33, 0), which computed `y*33 + x = 33` and overwrote element (0, 1), and every thread with y >= 17 wrote past the
grid. Whether an in-grid element survived depended on which write landed last. Found by the ILGPU release sweep
(`CpuLaneLoop_LaneIndependentKernels_ExactAndOnTheLaneLoop`, a 33x17 Index2D launch); WebGL, Wasm and the desktop
backends were right. **Fix:** one user-dimension slot per axis (`_ilgpu_user_dim`, `_ilgpu_user_dim_y`,
`_ilgpu_user_dim_z`; `ScalarPackingEntry.UserDimAxis`) and a per-axis early return for 2D/3D kernels (same
exemptions as 1D: kernels using subgroups, broadcast, barriers or group reduce). The test now pads the 2D output
with sentinels past the grid, so the failure is deterministic: red-checked against the 5.2.17 WebGPU code on both
WebGPU variants (`(0,16) = 33015`; `element 561 past the 33x17 grid was written`).

## 5.2.18-local.8 (unreleased, forks 2.3.6-local.2) - Wasm: host writes ordered behind queued dispatches; shape-only worker scripts

**Bug (silent wrong result, live in 5.2.17):** a host write (`CopyFromCPU` / `CopyFromHost` / `CopyFromJS`) while
dispatches were queued snapshotted the buffer's SharedArrayBuffer AT WRITE TIME for the queued dispatches - but
that memory did not yet hold the results of dispatches still queued ahead of the write, so a queued dispatch read
data from before its predecessors ran. `QueuedDispatches_DependentChainWithHostWrites_ExactOrder`: 200 queued
in-place increments, a queued copy, then `CopyFromCPU` - the copy saw 0, expected 200. **Fix:** the bytes are staged
into a private array at call time and the write is enqueued in the work stream exactly like
`EnqueueOrderedDeviceCopy` (after earlier work, before later work - WebGPU's queue-timeline semantics). The apply
deliberately skips the snapshot so later-queued dispatches read the new bytes.

**Performance:** the worker script embedded every argument, grid size and memory offset as JS source and the worker
cached ONE compiled function by that exact text, so any change of arguments or kernel recompiled an AsyncFunction.
Scripts now depend only on the kernel shape (barrier/flat, SIMD, argument count); numbers travel as `d.p`, arguments
as `d.a` (converted with Number / BigInt exactly like the old literals); the worker keeps a Map of compiled
functions. The dispatch watchdog's `Task.Delay` is now cancelled when its wait ends (one live 120 s timer per worker
completion before), and the copy-OUT debug read is VerboseLogging-only. `NonBarrierMinItemsPerWorker` 16384 ->
65536 (waking idle workers costs more than splitting saves below that).

Wasm 32-element launch: 2.1-2.3 ms (5.2.17) -> **0.572 ms batched / 0.599 ms synced**. SpawnDev.ILGPU.ML's
`SystemOne_Snake_BehavioralClone_AgreesWithTeacher` (~358K launches) went from a 300 s timeout to **160 s** on the
Wasm lane. Gates: full Wasm lane 729 run / 0 failed with the final defaults; ordering + SIMD-shape tests on all 9
backend configurations.

## 5.2.18-local.7 (unreleased, forks 2.3.6-local.2) - Wasm/WebGL silent wrong results fixed; Wasm small-dispatch cost halved

**Wasm SIMD (`kernel_simd`) - two silent wrong-result bugs, live in 5.2.17 for any large enough dispatch:**
1. The v128 emitter ASSUMED every lane-variant address was unit-stride and never checked it. An f32 field of a
   struct array (8-byte stride) was loaded as Key0,Value0,Key1,Value1; out-parameter locals and other non-unit
   addresses wrote the wrong slots. Now a lane-variant load/store is vectorized only through a
   `LoadElementAddress` with a lane-invariant base, element size == lane width, and an offset that is the 1D thread
   index +/- lane-invariant terms (or a gather/scatter index, done lane by lane); anything else emits scalar
   (`IsVectorAccessAddress`). 2D/3D indices are never treated as unit-stride (y*width+x is contiguous only if width is
   the grid width, which the IR cannot prove).
2. If-conversion built each phi source's lane mask from the FIRST IfBranch into a block and ignored its other
   predecessors, so a block reached two ways (`if (a || (b && c)) v++`) lost the second route's lanes. The
   control-path walk now stops only at a block that post-dominates the entry and bails to scalar on any join off
   that spine (`TrySingleIncomingEdge`, `PostDominatesEntry`; the first-match `TryControllingBranch` is removed).

The by-4 path only runs when ONE worker gets 4+ consecutive items, so the small WasmStruct*DiagTest /
ShortCircuit_SharedBlockPhi / NoHelperOutLikeAlloca tests never reached it - until small dispatches moved to one
worker (below), which exposed 8 failures, all green with `WasmBackend.ForceScalar`. Red-check with the 5.2.17 emitter
AND 5.2.17 worker sizing at N=4099: struct-field reads 3,060/4,099 wrong, short-circuit join 680/4,099 wrong.

**WebGL - reading one field of a struct-buffer element returned 0:** a Load through a `LoadFieldAddress` into a
struct buffer (`keys[i] = pairs[i].Key`) emitted only a comment and read an uninitialized local (4,099/4,099 = 0);
whole-element loads were right. The field load now fetches exactly that field's texel(s) through the same per-leaf
code as the whole-element load (`StructLeafFetchExpr`); a nested sub-struct field is rebuilt leaf by leaf. A STORE to
one field of a struct-buffer element used to fall through to a local and be lost; it now throws
`NotSupportedException` (transform feedback writes whole elements - write `dst[i] = new T(...)`).

**Wasm small-dispatch cost:** a non-barrier dispatch used the whole worker pool (10 workers for a 32-element kernel:
0.65 ms posting + 0.92 ms waiting). It now uses one worker per `WasmAccelerator.NonBarrierMinItemsPerWorker`
(= 16384) items, capped at the pool: 32-element launch 2.03-2.32 -> 1.045 ms batched (4.58 -> 1.80 ms synced); large
dispatches unchanged (1M elements: 6.5-8.6 ms either way). `WasmDispatchProfile` (opt-in) splits a dispatch into
prepare / script / acquire / post / wait.

**Tests:** `SimdAddressShapes_NonUnitStrideAccesses_Exact` (N=4099: struct field, scatter, stride-2, short-circuit
join, elementwise control; scatter checked only where `RequiresScatterStores` is satisfied), `LaunchCost_TrivialKernel_
SyncedAndBatched` (per-backend gauge), `LaunchCost_WasmWorkerSizing_Sweep`. Gates: full Wasm lane 728 run / 0 failed,
full WebGL lane 545 / 0 failed, shapes test on all 9 backend configurations; offline `wasm-simd-emit-gate` still emits
`kernel_simd` for every canonical elementwise kernel. New probe: `struct-field-glsl`.

## 5.2.18-local.6 (unreleased, forks 2.3.6-local.2) - CPU: lane-independent kernels skip the lane threads

**Bug (performance):** the CPU accelerator's cooperative (Auto) mode runs every lane of a group on its own OS thread and
hands one baton between them, so EVERY launch woke (multiprocessors x group size) threads, passed the baton lane by
lane, and crossed two cross-thread barriers - even for a kernel whose lanes never interact. MEASURED on a 12-core CPU:
**0.685 ms to launch a 32-element kernel** (CUDA: 0.006 ms) and **1,392 ms for a 4M-element element-wise kernel**.
SpawnDev.ILGPU.ML's Snake behavioral-clone test (10,240 train steps x ~35 launches) projected to ~270 s on CPU and
timed out at 300 s, against 3 s on CUDA.

**Fix:** the IL backend now records whether a kernel needs its lanes to cooperate
(`ILCompiledKernel.RequiresLaneCooperation`): any `BarrierOperation` (group/warp barriers, predicate barriers),
`ThreadValue` (Broadcast, WarpShuffle, SubWarpShuffle) or shared-memory allocation in the kernel or any callee. A
kernel with none of them (`CPUKernel.LaneIndependent`) runs its groups' lanes in a plain loop
(`CPUMultiprocessor.ExecuteLaneLoop`) - exactly the lane order the cooperative scheduler already produced, since its
baton only moves at the start and end of each lane - inline for tiny grids (`CPUAccelerator.LaneLoopInlineMaxWorkItems`
= 256) and split one grid chunk per multiprocessor on the thread pool otherwise. Kernels that cooperate, explicit
Parallel mode and the browser CPU path are unchanged. A barrier reached on the lane-loop path throws
(`InvalidOperationException`) instead of mis-executing. `CPUAccelerator.DisableLaneLoop` forces the old path (A/B);
`LaneLoopLaunchCount` counts lane-loop launches.

**Measured after:** trivial launch 0.685 -> 0.004 ms; 4M elements 1,392 -> 7.2 ms (light) and 1,408 -> 32.7 ms
(16 sqrt/element); every size exact against a host reference on both paths (`cpu-launch-lat`, `CPU_LANELOOP=0/1`).
**Gates:** `CpuLaneLoop_LaneIndependentKernels_ExactAndOnTheLaneLoop` (partial last group, 2D, 1M-element parallel
split, path proven on CPU) and `CpuLaneLoop_BarrierKernel_StaysCooperativeAndCorrect`; red-checked one guard at a time
(lane loop off -> path assertion fails; past-end lanes allowed -> out-of-range abort; barrier kernel forced onto the
lane loop -> the fail-loud throw; grid index not set -> `Group2D_IndexDecomposition_Correct` fails). Full CPU lane:
605 passed / 0 failed / 57 skipped.

Known, unchanged: a kernel WITH barriers still pays the cooperative cost (`cpu-launch-lat` GROUPBAR: ~135 ms for
256 groups x 64 with a shared-memory tree reduction).

## 5.2.18-local.5 (unreleased) - creation sites name generic types cleanly

`WebGPUBufferAccounting` creation sites now build type names from the `Name` chain ("Outer+Type.Method") instead of
`FullName`, which for a generic type embeds assembly-qualified type arguments - SpawnScene's leak report printed
ML's `ContentParamBuffers<int>` as "0, Culture=neutral, PublicKeyToken=...]].Get". Gate:
`WebGPU_LiveBufferAccounting_NamesGenericCreationSite` (red with FullName restored).

The SpawnScene leak these sites found is fixed in SpawnDev.ILGPU.ML 5.2.34-local.1 (content-addressed params
buffers): TruckFull's depth cascade now ends at 2,394 live buffers instead of 19,938, and the run that lost the GPU
process to out-of-memory completes.

## 5.2.18-local.4 (unreleased) - WebGPU buffer creation sites

`WebGPUBufferAccounting.CaptureCreationSites`: when on, every newly allocated WebGPU buffer records WHO allocated it
(the first `CreationSiteDepth` = 3 caller frames outside SpawnDev.ILGPU.WebGPU / .Runtime / ILGPU / System, async and
lambda frames reported by their source method name), and `TopCreationSites(n)` groups the live buffers by site with
count and bytes. Diagnostics only (a stack walk per allocation). Added to find the SpawnScene depth-cascade leak:
~234 buffers / ~18 MB left live per DAv3 chunk (19,938 buffers after TruckFull), and chrome://gpu then reported
"The GPU process died due to out of memory". Gate: `WebGPU_LiveBufferAccounting_NamesCreationSite` (red with the site
replaced by a constant on both browser WebGPU lanes).

## 5.2.18-local.3 (unreleased) - WebGPU live-buffer accounting

`WebGPUBufferAccounting`: process-wide registry of every owned WebGPU storage buffer and every cached readback
staging buffer (`LiveStorageBytes`, `LiveStagingBytes`, `LiveBufferCount`, `LargestLiveBuffers(n)` by label). nvidia-smi
only shows the GPU process's pooled high-water mark; this is what the library actually holds. Added for SpawnScene,
whose GPU process sat ~4.7 GB above baseline after a depth cascade before training lost the device at a later
allocation. Note each buffer that is ever read back keeps a staging buffer of that size for its lifetime - the
registry makes that visible. Non-generic on purpose (statics on `WebGPUBuffer<T>` would be one registry per element
type). Gate: `WebGPU_LiveBufferAccounting_TracksAllocateReadbackDispose` (red with the Dispose untrack removed:
"storage +4194304, count +1 left over"). Full PMT 4417 / 0 / 324.

## 5.2.18-local.2 (unreleased) - WebGPU: one compute pipeline per kernel, not one per dispatch size

**Every distinct dispatch size of an auto-grouped kernel compiled a NEW compute pipeline.** The range check that
stops excess threads read `_ilgpu_user_dim`, a pipeline `override` constant, and override values are part of a
pipeline's identity, so each new size paid a full Tint/DXC compile. MEASURED 2026-09-27 in SpawnScene: its GPU pair
verification sizes every batch differently and each batch took ~770 ms regardless of size (14K..890K threads),
~400 ms of it the score kernel's compile - on real WebGPU the same kernel ran in ~4 ms at a repeated size.
- The user dimension is now a packed scalar: `_scalar_params[0]` for every auto-grouped kernel
  (`ScalarPackingEntry.IsUserDim`), read at the top of `main`; the other packed slots start at 1 (all three slot
  counters). The runtime fills it per dispatch like view offsets, so batched dispatches of different sizes in one
  submission each see their own. The shader-resolve cache no longer keys on it.
- Gates: `ShaderResolveCache_OneShaderServesEveryDispatchSize` (small then large must HIT one shader and write every
  element; small + large back to back in one batch each see their own dimension) - red on the old implementation
  ("misses 1 -> 2"). `ShaderCache_LruCapBoundsGrowth_AndEvictedKernelStillCorrect` now mints distinct shaders with
  four distinct kernels (distinct sizes no longer do).

## 5.2.18 (unreleased; local 5.2.18-local.1, forks 2.3.6-local.1) - WebGPU/WebGL: loop exits that skip code, and helpers taking views

Found by SpawnScene's GPU pair verification (a per-thread 8-point RANSAC solve with `LocalMemory` scratch and
`return false` inside its elimination loop). CPU, CUDA, OpenCL and Wasm were correct throughout; the ILGPU CPU
accelerator ran the same kernel correctly, so only the generated WGSL/GLSL shows any of this.

**Silently wrong results: a loop exit whose destination is not the loop's normal exit.** An early `return` (or
`break` to a label) from inside nested loops that skips later code - `for (...) for (...) if (bad) return false;
...more loops...; return true;` - was emitted as a plain `break`, which resumes at the loop's NORMAL exit. The
code the exit should have skipped then ran anyway (the later loop, and `true` overwriting `false`). Both
structured walkers had it: `WGSLKernelFunctionGenerator` and `GLSLCodeGenerator` (kernels and GLSL helpers).
- Each emitted loop now records its normal exit; a body break to any other destination sets a per-loop exit
  flag (`_lxN`) and breaks, and after the loop an if-chain on the flag runs each destination up to their common
  post-dominator. A destination outside the enclosing loop re-exits that loop the same way (multi-level exits).
  The flag is declared through a sentinel patched after the body, so loops without such exits emit exactly the
  same shader text as before.
- The "current loop's header exit" was a single field that a nested loop overwrote and then cleared, so after an
  inner loop the outer loop's break-scope code lost track of its exit. It is per loop now.
- GLSL: the walker that emits the code following a nested loop (inside the outer loop) did not know it was in a
  loop and emitted an exit path inline; an outside block is now a loop exit there, and an if-merge outside the
  open loop is not treated as a convergence point.
- WebGPU: calls the Inliner left behind once its cumulative budget ran out were inlined at EMISSION time by a
  separate structurizer (`InlineStructuredBlock`) with the same defect (on the red run the shader never
  finished and the GPU watchdog reset the device). They are now inlined at IR level instead - same code size,
  since they were being duplicated anyway - so they go through the fixed walker. Exception: helpers that
  allocate shared memory stay on the emission path, which maps every call site onto ONE workgroup array; IR
  copies each got their own (first full sweep: radix sort's scan went 16 KB -> 48 KB of workgroup storage, over
  WebGPU's 32 KB limit, 112 failures). WebGL has no emission inliner - every call left in the IR becomes a GLSL
  function - so there only address-taking calls are inlined.
- ⚠ KNOWN, OPEN: a budget-surviving helper that allocates shared memory AND exits early out of nested loops still
  goes through `InlineStructuredBlock` and is still mis-emitted. No known kernel has that shape (the shared-memory
  helpers are group scans/reductions). Plan: dedupe same-helper shared allocas across IR-inlined copies (so the
  exception above can go) and retire `InlineStructuredBlock`.

**Shader rejected: helpers taking views.** A helper with `ArrayView`/pointer parameters that stayed a call
(over the Inliner budget, or over its 1,024-IL cap) went to the WGSL/GLSL fn-def generator, which cannot
marshal addresses: every view became `ptr<storage, array<T>>` (a `LocalMemory` view is `ptr<function>`), with
wrong arguments. New IR pass `InlineAddressParameterCalls` (ILGPU fork) in the WebGPU and WebGL kernel
transformers always inlines such calls.

**Shader rejected: `LocalMemory` view through an address-space cast.** The WGSL generator declared the cast
result with the view's element type (`var v : f32`) and assigned the array pointer to it. It is now an alias of
the alloca array (`&arr[i]` indexing).

- Gates (`BackendTestBase.AddressParameterHelperTests.cs`, `PMT_FILTER=HelperCodegen_`), all six backends:
  `HelperCodegen_AddressParams_LocalMemoryViews_ManyCallSites` (8 dense 6x6 complete-pivot solves per thread
  through a LocalMemory helper), `HelperCodegen_EarlyReturnSkipsLaterLoop_CallerBranches`,
  `HelperCodegen_ScalarHelper_EarlyReturnSkipsLoop_ManyCallSites`, `HelperCodegen_ReturnFromNestedLoop_ThenMoreWork`.
  Red-checked: without the fixes the first three fail on WebGPU (shader validation / wrong values / watchdog) and
  WebGL (GLSL compile error / wrong values); green on all six with them.
- `HelperCodegen_EightPointRansac_SpawnSceneKernel`: SpawnScene's GPU pair-verification kernels copied verbatim
  (per-thread 8-point solve over LocalMemory with early returns, Sampson scoring, pick-best) on synthetic
  two-view geometry - recall >= 90% of true matches, chance-match pairs rejected. Green on all six.
- Desktop WGSL/GLSL inspection without a browser: `dotnet run --project SpawnDev.ILGPU.DemoConsole -c Release --
  addr-helper-wgsl <BackendTestBase kernel method>` (`ShaderCompiler.Generate` over the WebGPU and WebGL profiles).
## 5.2.17 (unreleased; local 5.2.17-local.2) - WebGPU: a short-circuit branch lost its phi value; CopyFromJS overtook pending kernels

**WebGPU `CopyFromJS` (and native `WebGPUBuffer.CopyFromHost`) could overwrite a buffer BEFORE a kernel launched
earlier had read it.** Launched kernels sit in an unsubmitted command encoder until the batch flushes, while
`queue.writeBuffer` lands on the queue timeline the moment it is called - so the write overtook the pending
dispatch and the kernel read the NEW bytes. `CopyFromCPU` (the ILGPU `CopyFrom` path) already flushed first;
the native `WebGPUBuffer` entry points did not, because the native layer's flush hook had only been wired for
readbacks. The same upload was therefore ordered differently depending on which API the caller used. WebGL
(snapshot upload at bind) and Wasm (`PrepareHostWrite` snapshot) were already correct.

- `WebGPUBuffer.CopyFromHost` and both `CopyFromJS` overloads now submit pending dispatches first
  (`FlushBeforeHostWrite`). A flush with nothing pending is a no-op, so chunked stream uploads cost nothing.
- Gate: `CopyFromJS_AfterPendingKernel_KernelReadsOldDataTest` - 2M floats, launch, overwrite the input,
  sync; the kernel must see the old data and the next launch the new, both overloads, all browser backends.
  Red-checked: with the flush removed both WebGPU lanes fail at element 0 (`expected 0, got -1`); WebGL and
  Wasm pass either way.

### WebGPU: a short-circuit branch lost its phi value

**WebGPU kernels could silently produce 0 on one arm of a nested short-circuit condition.** For
`if (r2 > den || (r2 == den && (q & 1) == 1)) q++;` the block doing `q++` is reached from both arms of the
outer if, the second time two branches down. The loop-aware structured WGSL walker emitted it under the
first arm, then found it "visited" on the second and emitted an EMPTY block: the phi copy for that edge was
lost and `q` read its default, 0. Only the tie-with-odd-quotient inputs hit it, so it showed up as sparse,
deterministic wrong values - found in SpawnDev.ILGPU.ML's DAv3 area resample, where exact .5 ties zeroed one
channel of a few hundred pixels on WebGPU only (CUDA, OpenCL, CPU, Wasm and WebGL were right).

- `WGSLKernelFunctionGenerator.UnvisitSharedTargets` walked only edges INTO blocks the true arm had visited,
  so it found a shared block one branch down (`if (a || b)`) but not two. It now follows every edge from the
  false target up to the merge (stopping at blocks emitted before the if) and re-emits whatever the true arm
  emitted there, forgetting those blocks' `NewView` `let` names so the sibling scope declares them again.
  A normal if/else has no block reachable from both arms before the merge, so nothing else is duplicated.
- The helper inliner and the loop-free walker already restored the whole visited set and were correct.
- Gate: `ShortCircuit_SharedBlockPhi_AllEmitters` - every branch combination in a kernel with a loop, one
  without, and a `[NoInlining]` helper, against the host. Red-checked: 8 failures on WebGPU before the fix
  (exactly the tie+odd cases, each 0); green on all six backends after. Full WebGPU lane 1291/0/15.

## 5.2.16 - Fork 2.3.5: the RoundToEven fix that 2.3.4 was meant to carry

**SpawnDev.ILGPU.Algorithms.Fork 2.3.4 (paired with SpawnDev.ILGPU 5.2.15) does not contain the CUDA/PTX
`XMath.RoundToEven` fix listed under 5.2.15** - its ties-to-even test still reads the mantissa field, so 1.5
rounds to 1 on the backends that use XMath's rounding implementation. The fix was made in
`ILGPU.Algorithms/XMath/RoundingModes.cs`, which is generated from `RoundingModes.tt`; the clean release
build re-ran the template and silently restored the old code. The PMT sweep for 5.2.15 ran before that
rebuild, so it tested the fixed code. Verified on the published DLL's IL (`ldloc mantissa` vs `ldloc bits`).

- The fix is now in `RoundingModes.tt`; regenerating reproduces the committed `.cs` exactly.
- `_check-tt-drift.bat` built only `ILGPU.csproj`, so it never re-ran the ILGPU.Algorithms templates and
  could not have caught this; it now builds ILGPU.Algorithms (which builds ILGPU). It also crashed on its
  own drift message (an unescaped parenthesis inside an `if` block). Red-checked: it reports this drift
  with the unfixed template and passes with the fixed one.
- PlaywrightMultiTest: a browser project that failed to initialize was only logged (every browser test
  vanished and the run passed); it now fails the project's Build test.
- Examples 01-04 on the current package.

Library code is otherwise identical to 5.2.15.

## 5.2.15 - Emulated double: exact conversions and rounding, shaders that compile in seconds (fork 2.3.4)

Emulated `double` (WebGPU and WebGL, Dekker vec2 and Ozaki vec4) is now exact where it was approximate,
and a kernel using many emulated-double operations no longer takes minutes to compile. New gates in
`BackendTestBase.F64EmulationExactness.cs` check every operation, in a kernel body AND in a
`[NoInlining]` helper, under BOTH emulation modes, against the CPU result.

### Fixed - a large emulated-double kernel hung the GPU and killed every later test (WebGPU, WebGL)

A kernel with 19 double operations inline plus 19 calls to a `[NoInlining]` helper took Chrome's shader
compiler past the GPU watchdog: the device was lost and every later WebGPU and WebGL test on the page
failed with it. DXC (Chrome's WebGPU compiler here) took 34 s, FXC (WebGL through ANGLE, and WebGPU
wherever Dawn cannot use DXC) over 10 minutes. Compile time grows superlinearly with branches, and
the emulation library was full of early returns inlined into every load, store and operation. Now:

- The emulation library is branch-free (every case computed, the result selected): the IEEE bit
  conversions, 64-bit shifts, rounding, integer conversions and the non-finite guards on add, mul, div.
- Dekker stores convert hi + lo to IEEE bits in straight-line code, and Floor / Ceiling / Truncate /
  Round work in f32 arithmetic instead of through the bit pattern and back.
- An acyclic `[NoInlining]` helper is emitted as a forward-only state machine - one pass of
  `if (current_block == k)` blocks - instead of `loop { switch (current_block) }`, which FXC cannot
  fold at a constant-argument call site (136 s -> 2 s under FXC).
- Sqrt: Dekker uses Karp's method (no double-float divide; worst error 7.8e-15 vs 1.1e-14 before),
  Ozaki one Karp step plus one Newton step (correctly rounded, half the code); Ozaki division's
  correction steps multiply by a single f32 digit (the QD library's `qd_real * double`).

The 19-op Dekker kernel now compiles in about 3 s on WebGPU and WebGL. Each Ozaki (quad-float) operation
compiles in 0.07-0.74 s on its own under FXC, but FXC is superlinear in the total: a kernel using Sqrt and
`%` twice each takes 14 s on WebGL (an Ozaki load + store is ~313 FXC instruction slots; Sqrt, `%` and Round
add 1000-1500 each).

### Fixed - WebGL: shaders with loops took minutes to compile; loops past 100000 iterations stopped early

Every WebGL loop was emitted as `for (int _loopN = 0; _loopN < 100000; _loopN++)`. D3D's FXC (ANGLE's
compiler on Windows) analyses any loop whose trip count it can see, superlinearly in the loop body:
Autolykos2's dataset kernel took 521 s to link in Chrome, after FXC's first attempt failed outright with
X3511 "unable to unroll loop". The bound is now the `u_loopLimit` uniform (int.MaxValue, set by
glWorker.js): FXC cannot see a trip count and compiles the same loop in 1.4 s. The literal was also a
correctness bug - a loop running more than 100000 iterations silently stopped there.

### Fixed - Autolykos2 on WebGL; Blake2b compresses in a round loop

`Autolykos2_DatasetGeneration_SmallN` and `_Mine_SmallN` timed out on WebGL (shader compile). Blake2b's
Compress runs its 12 rounds as a loop (each round's message schedule picked by a switch over the SIGMA
rows) instead of 96 straight-line G mixes, and a dataset element is one 65-block loop with a single
Compress call site (it had three, each inlined by FXC). The dataset kernel now links in 0.6 s on WebGL.
CUDA got slightly faster, not slower (published Release build, 2^26 elements): dataset generation
2.72M -> 2.78M elements/s, mining 54.4 -> 55.9 MH/s.
New: `Autolykos2.DatasetRequirements` / `Autolykos2.MineRequirements` for `device.Satisfies(...)` -
MineKernel needs atomics and scatter stores, which WebGL does not have (its test is now skipped there).
New test: dataset elements checked against independently computed BLAKE2b (Python hashlib) vectors,
including index bit 31, MaxN - 1 and uint.MaxValue.

### Fixed - struct buffers with 64-bit fields or alignment padding (WebGL, WebGPU)

- WebGL could not READ a struct buffer element with a long / ulong / double field: the load fetched one
  32-bit texel per field (a 64-bit field is two) and the shader failed to compile. Autolykos2's
  MineKernel reading `Element256` hit it.
- WebGL and WebGPU both laid out such structs by TIGHT PACKING (each field in the next 32-bit slot,
  element stride = sum of field widths), ignoring C# alignment padding: in `{ int A; long B; double C;
  float D; }` B is at byte 8, not 4, so every field after A was read and written 4 bytes off. Offsets and
  the element size now come from ILGPU's struct layout, which is the managed layout the host uploads.
- WebGL added a struct SubView's element offset to the texel index unscaled.
- WebGPU bound a struct with a byte / short field (and no 64-bit field) as a native WGSL struct array,
  where WGSL widens such a field to i32: `{ byte; sbyte; short; byte; }` is 6 bytes on the host and 16
  in WGSL, so every element was read and written at the wrong place. Such structs now use the same
  host-layout u32 packing; a struct whose size is not a multiple of 4 (neighbouring elements share
  words) binds as atomic<u32> and stores its fields with atomicAnd / atomicOr.
- byte / sbyte / short / ushort struct fields are read by shift and mask on WebGL and WebGPU (WebGPU
  stores them by replacing only their own bits).
- Known limitation: a Half / BFloat16 / FP8 / 4-bit field inside a struct buffer. WebGL and WebGPU (when
  the struct also has a 64-bit field) fail loudly at kernel compile (NotSupportedException). On WebGPU a
  struct with such a field and no 64-bit field keeps the native WGSL layout: correct for GPU-only buffers
  (radix-sort pairs), but not the host's byte layout, so uploading or reading one from the host is wrong.
- Wasm moved every byte / short struct field with 4-byte loads and stores: storing a struct whose last
  field is a byte wrote 3 bytes into the NEXT element (another thread's, zeroing it), a struct built in
  scratch ran into the next scratch slot, and reading a byte field brought the neighbouring fields in
  as its upper bits. Struct copies, field stores and field loads now use 8 / 16-bit ops.

### Fixed - byte / short / Half / FP8 / 4-bit SubViews at a non-word offset read the wrong elements (WebGL, WebGPU)

A sub-word view that does not start on a 4-byte boundary (`byteView.SubView(5, n)`) read from the wrong
place. WebGL added the view's element offset to the texel index AFTER dividing the element index by the
elements per texel (kernel and `[NoInlining]` helper paths); WebGPU passed every view's offset in u32
words, which the sub-word path added to an element index (a byte SubView(5) read from element 1). WebGPU
now passes an exact element offset for views whose elements are not whole u32 words, computed from the
view's element index (the byte index floors for 4-bit types), and binds a struct whose size does not
divide 256 at a multiple of its size.

### Fixed - exact 64-bit conversions and rounding for emulated double (WebGPU, WebGL)

- double -> bits stores honour a NEGATIVE low word (33554431.0 stored as 33554433.0) and round to
  nearest-even; Ozaki keeps all 53 significand bits (it dropped 5).
- long / ulong / int / uint <-> double convert exactly and saturate like .NET 9+ (NaN -> 0); they went
  through a 32-bit intermediate.
- Math.Round (to even and AwayFromZero), Floor, Ceiling, Truncate, Abs, Sign, Min/Max, `%` and
  IEEERemainder on emulated doubles were applied per f32 COMPONENT: 2.5000000001 (2.5 + 1e-10 as hi + lo)
  rounded to 2.

### Fixed - WebGL: D3D folded or fused the emulation's error terms

ANGLE compiles without IEEE strictness. The Ozaki add computed its component two-sums inline with no
`u_one` barrier and D3D reduced them to zero error (12345678.75 + 0.25 = 12345678.75); a product feeding
a two-sum could be fused into a `mad`, so the error term described a sum that was never computed (Ozaki
sqrt was 1 ULP low). Both now go through the barriered primitives.

### Fixed - Wasm

- `Math.Round` (via `XMath.RoundToEven`) returned 0: ILGPU seals an intrinsic method with a placeholder
  body that returns a null constant, and the Wasm backend compiled that placeholder as a helper instead
  of reaching the intrinsic. Intrinsic and external methods are no longer registered as helpers.
- `MathF.Round` rounded halves up (2.5 -> 3); now `f32.nearest` (to even). Float -> integer conversions use
  the saturating `trunc_sat` opcodes (the plain ones trapped on out-of-range values); ulong -> float uses
  the unsigned convert; integer Abs/Min/Max honour 64-bit and unsigned operands.

### Fixed - CUDA / PTX `XMath.RoundToEven` (fork)

The ties-to-even test read the even bit from the MANTISSA field, which for 1 <= |x| < 2 is the implicit
leading 1 - 1.5 rounded to 1 instead of 2.

### Fixed - WebGPU `Math.Max` was registered to the Clamp generator

### Tests and tooling

- WebGL test lanes now call `EnableAlgorithms()` like the production `AllAcceleratorsAsync` does; they
  compiled different IR from what users get (`Math.Round(x, AwayFromZero)` failed there alone).
- `ShaderCompiler` builds its offline context with the same intrinsic remappings as the runtime, and
  honours the profile's f64 emulation mode for GLSL.
- `SpawnDev.ILGPU.DemoConsole -- kernel-dump <method>` writes a test kernel's WGSL, GLSL and Wasm offline.
- PlaywrightMultiTest: `PMT_DAWN_FEATURES=<toggle,...>` enables Dawn toggles for a run.
- New tests: `StructBuffer_PaddedMixedFields_LoadAndStore` (padded struct, kernel + NoInlining helper +
  SubView), `StructBuffer_SubWordFields_LoadAndStore` (incl. a 6-byte struct through a SubView),
  `StructBuffer_UInt64Fields_Load`, `SubWordView_SubViewAtOddOffset_ReadAndWrite`, `Loop_RunsPast100000Iterations_KernelAndNoInliningHelper`
  (red-checked: fails on WebGL with the old literal bound), `Autolykos2_DatasetElement_KnownVectors`.
- The grouped emulated-double math test calls one `[NoInlining]` helper per op; the one helper switching
  over all 19 ops stays in the all-ops Dekker compile gate. That helper made each Ozaki group cost 6-24 s
  of FXC (D3D inlines the whole 19-op body at every call site).
- `DemoConsole -- f64-op-cost` dumps one emulated-double op per kernel for per-op compile timing;
  `autolykos2-dataset-glsl` also dumps MineKernel.

### Known limitation (unchanged) - WebGL stores must match the thread's positional layout

Transform Feedback places store `j` of thread `i` at `i * storeCount + j`. A kernel that writes a subset
of a wider per-thread layout (`out[i * 19 + 6]` without slots 0..5) has its values misplaced. See
`WebGL/CLAUDE.md`, "One-store-per-thread contract".

## 5.2.14 - Browser backends: [NoInlining] helper functions compile correctly; loop phi copies, switch, 64-bit converts (fork 2.3.3)

Every fix below is a silent wrong result (or a hang) on WebGPU, WebGL and/or Wasm; CUDA, OpenCL and CPU
were always correct. New gates in `BackendTestBase.NoInliningHelperControlFlow.cs` check OUTPUT against the
CPU oracle, in a kernel body AND in a `[MethodImpl(MethodImplOptions.NoInlining)]` helper, on all backends.

### Fixed - loops and branches inside a NoInlining helper function were dropped (WebGPU, WebGL)

A helper that is emitted as its own shader function (rather than inlined) and has more than one basic
block - any loop, any if/else - lost its control flow. The helper emitters read each block's terminator
from the block's value list, which never contains it. On WebGL every loop and branch was flattened into
straight-line code (a 63-iteration loop ran once); on WebGPU the `switch(current_block)` state machine
never advanced and spun until the GPU gave up (the helper returned 0). WGSL now emits the terminators;
GLSL helpers now use the same structured for/if/break/continue walker as kernel bodies (moved into the
shared `GLSLCodeGenerator`), declaring every variable at function scope. A non-void WGSL helper returning
from inside that state machine also emitted a bare `return;` - now `return value;`.

### Fixed - loops that rotate or swap loop-carried values (WebGPU, WebGL, Wasm - kernels and helpers)

The phi copies taken on one control-flow edge were emitted one after another, so `t = a; a = b; b = t;`
style loops read a variable the same edge had already overwritten. They are now a parallel copy
(`PhiParallelCopy`: WGSL/GLSL stage conflicting sources in temporaries; Wasm pushes every source before
setting any local, including the SIMD path's header phis).

### Fixed - Wasm updated BOTH successors' phis before a conditional branch

Leaving a do-while through its latch also overwrote the loop header's phis, so code after the loop that
read the value from the top of the last iteration saw the next iteration's value. Each arm of an
IfBranch/SwitchBranch now copies only its own edge's phis.

### Fixed - `switch` statements were dropped by the structured walkers (WebGPU and WebGL kernels, WebGL helpers)

Neither the GLSL nor the WGSL structured walker had a SwitchBranch case: the switch and the rest of the
enclosing loop body vanished, leaving a loop that never advanced. Both now lower it to an if / else-if
chain on the selector (not a WGSL `switch`, whose `break` exits the switch instead of the loop). An
unrecognized terminator now throws instead of silently ending the walk.

### Fixed - Wasm helper scratch: uninitialized base, and regions smaller than the helper

A kernel or helper without barriers never initialized the scratch-base local it passes to a multi-block
helper, so the helper kept its locals (e.g. ones passed `ref` to another helper) at address 0 - on top of
buffer data and every other thread's copy; wrong values that changed from run to run. Separately, every
caller reserved a helper's region from a pre-generation ESTIMATE, and a helper could need more
(`FusedActivate`: 1352 bytes against 648 reserved) - it wrote past its region into the next one or into
the next thread's scratch. Regions are now laid out after all helpers are generated, from their actual
sizes (nested helpers included): the region-base constants are emitted patchable and rewritten, and
`ScratchPerThread` follows.

### Fixed - Wasm negated a bool bitwise

Logical NOT of a bool (an i32 0/1) was emitted as `x ^ -1`, which is never zero, so a branch on
`!flag` - or `if (flag)`, which reaches the backend as a negation - always went the same way. Surfaced by
a bool parameter of a NoInlining helper (`Blake2b.Compress`'s `isLastBlock`); an inlined call with a
constant argument folds it away.

### Fixed - helper-function codegen that had drifted from the kernel codegen

- GLSL: `(ulong)someUint` in a helper emitted `uvec2(x)`, which replicates x into BOTH words; WGSL helpers
  zero-extended every 32-to-64-bit widening (`(long)negativeInt` came out positive), stored an f32 widened
  to emulated f64 as raw float bits, and narrowed emulated f64 by taking `.x`. Kernel bodies and helpers
  now share one conversion builder per backend (`BuildConvertExpression`).
- Kernel bodies too: a `uint` widened to `long`/`ulong` on WebGL was SIGN-extended (wrong for values
  >= 2^31); it now zero-extends.
- WGSL helpers: `uint >>`, `/` and `%` used the signed i32 operators; they now go through u32 like the
  kernel path.
- GLSL: a call to a user method whose NAME contained Sin, Exp, Log, Abs, Min, Max, Sign, Round, Pow, Tan,
  Mix, ... was replaced by the GLSL builtin of that name (`SinglePass`, `Absorb`, `LogEntry`, a mixer named
  `Mix`). A method with a body is now always a real call; the name table only sees methods without one.

### Changed - constant 64-bit shifts on the emulated backends are branch-free (WebGPU, WebGL)

A 64-bit shift by a compile-time constant - every rotate `(x >> n) | (x << (64 - n))` - now emits the
lo/hi word arithmetic for that exact amount instead of a call to the general emulated shift, whose three
runtime branches the driver compiler re-processes at every inlined call site. Same result for every
amount (0, 1-31, 32-63, >= 64). One Blake2b compression compiled in 1.5 s instead of 2.4 s on WebGPU.

### Changed - `Blake2b.Compress` is NoInlining

One compression body per shader instead of one per call site (Autolykos2's dataset element calls it 65
times). All Autolykos2 tests pass on CPU, CUDA, OpenCL, WebGPU and Wasm - including
`Autolykos2_Mine_SmallN_FindsKnownHits` on Wasm, which failed before this release. WebGL's
`DatasetGeneration_SmallN` / `Mine_SmallN` still exceed the 30 s test timeout in the driver's shader
compile (ANGLE -> D3D FXC: ~8.7 s for ONE compression body), not in execution.

## 5.2.13 - WebGL: emulated 64-bit arithmetic correctness fix in NoInlining helper functions (fork 2.3.3)

### Fixed - emulated 64-bit Add/Sub/Mul in standalone WebGL helper functions silently dropped the carry/borrow

Any `[MethodImpl(MethodImplOptions.NoInlining)]` method taking `ulong`/`long` values on the WebGL backend
could silently produce a WRONG result once a computed value's low 32 bits overflowed. The codegen path used
for standalone (non-inlined) helper functions routed `+`/`-`/`*` through GLSL's native, component-wise
`uvec2` operators instead of the carry/borrow-propagating emulation helpers (`i64_add`/`i64_sub`/`i64_mul`)
the kernel-body codegen already used correctly. Small values were unaffected; results were silently
corrupted by exactly the dropped carry bit once a word's magnitude grew past 2^32. Found via
`SpawnDev.ILGPU.Crypto.Blake2b`'s NoInlining `G` mixing function (used by the in-progress Autolykos2 mining
kernel), fixed in the shared codegen so it applies to any user NoInlining method with the same shape.
`i64_from_i32`/bit-and/or/xor were unaffected (those are genuinely per-word-independent).

### Fixed - a separate WebGL unsigned right-shift dispatch bug

`ulong >> n` emitted directly inside a kernel body (as opposed to inside a NoInlining helper function)
could route through the signed/arithmetic shift instead of the logical one, sign-extending instead of
zero-filling when the high word's top bit was set.

## 5.2.12 - Capture replay stops losing the device, and the scalar pool is per-device (fork 2.3.3)

### Fixed - a large captured plan LOST THE WEBGPU DEVICE on replay

`WebGPUDispatchPlan.ReplayAsync` encoded the entire recorded plan into ONE command encoder and issued a
single `queue.submit()`. Fine for a small plan; fatal for a large one.

MEASURED 2026-09-15, Kokoro TTS on WebGPU / RTX 4070 - replaying at `input_ids[1,360]`:

```
WebGPU device has been lost and cannot accept commands
  at WebGPUGraphCapture.ReplayAsync
```

reproducibly, on the third chunk of a streaming reply. A 35-token Kokoro plan is already **3,155
dispatches**; the 360-token plan is several times that, in one command buffer, with no point at which the
driver can preempt - the GPU watchdog kills it.

The uncaptured path never hit this because `WebGPUStream` flushes as it encodes; this library's own
documented rule is "if dispatching many kernels (>50), call `Flush()` every 16-32 dispatches". Capture
replay was the one path that ignored it.

`replay()` now closes the encoder and submits every `WebGPUBackend.MaxReplayPassesPerSubmit` compute
passes (default **512**), counting passes only BETWEEN operations so a pass is never split. Ordering is
unaffected - command buffers execute in submission order on the same queue, and WebGPU's implicit
inter-pass synchronization is per-queue, not per-buffer.

⚠️ `replayTimed()` (the diagnostic timestamp path) still submits once and has the same exposure on a
large plan.

### Fixed - the scalar-buffer pool was shared across DEVICES, which is why it shipped disabled

`WebGPUBackend.EnableBufferPooling` defaulted to false with the note "Pooled buffers may be reused before
the GPU finishes reading from them". That was never what happened. The pool was one flat `[ThreadStatic]`
list shared by every device - the field's own comment said so ("per-device pools would require instance
field") - so a second accelerator rented another device's buffer and Dawn refused the bind group:

```
[Buffer "PooledScalar"] is associated with [Device], and cannot be used with [Device].
```

The pool is keyed by `GPUDevice` now, `ReturnPooledScalarBuffer` takes the device, and an accelerator
drops its pool on `Dispose`. The reuse-too-early hazard was then tested for rather than assumed: buffers
return to the pool in `WebGPUStream.FlushPending`, i.e. AFTER `Queue.Submit`, so a reuse issues its
`queue.writeBuffer` behind the submit that consumed the previous contents.

**Enabled by default**, gated by two new tests that run the identical dispatch sequence with pooling off
and on and require BIT-IDENTICAL results - `ScalarBufferPool_RecycledAcrossSubmits_MatchesUnpooled`
(16 submits, one dispatch each - the tightest recycle) and `ScalarBufferPool_BatchedDispatches_MatchesUnpooled`
(96 dispatches over 4 submits - the graph-executor shape). Red-checked: perturbing one round's scalar by
1e-3 fails both WebGPU lanes.

⚠️ Honest accounting: this removes 15,450 GPU buffer create/destroy pairs from one Kokoro pass and bought
**~0.7%** (1,808 -> 1,796 ms). It is a correctness fix that makes pooling usable at all, not a speedup.

### Added - `WebGPUBackend.MaxPooledScalarBuffers` (default 8192)

Buffers are returned at flush, so a batch of D dispatches returns D at once. The old cap of 64 sent the
excess straight to `Destroy` - the exact per-dispatch churn pooling exists to remove, moved to the flush.
At 256 bytes each the default costs 2 MB of GPU memory.

### Added - `WebGPUBackend.ProfileCpuBindGroupCreateMs`, and a diagnostic that names the cost

The bind-group phase is the largest host cost of an uncaptured graph pass, and "bind group" names a PHASE,
not a cause. This splits the raw `device.CreateBindGroup` call out of it: in a Kokoro pass that call is
**2,117 ms of 2,128 ms** (99.5%) - descriptor construction is 11 ms, so there is nothing to pool .NET-side.

`BackendTestBase.BindGroupCost_WhereDoesCreateBindGroupGo` then separates the three possible owners over
the SAME real descriptor (real layout, real buffers - a probe full of nulls marshals nothing and
under-reports the very thing being measured):

```
crossing                19 us  /   4 us
crossing + marshal     265 us  / 188 us
real createBindGroup   210 us  / 167 us
```

A bare crossing is negligible; merely marshalling the descriptor costs the same order as the real call. The
cost is walking the descriptor's members - a layout reference, an entries array, a nested resource object
per entry - not the crossing and not Dawn.

⚠️ The test deliberately does NOT report `Dawn = real - marshal`: that came out NEGATIVE, so the probes are
not cleanly nested and the subtraction is unsound. Only the magnitude comparison is reported. It also
records that it UNDERSTATES production - it reuses three buffers per call (the marshaller's best case)
while Kokoro binds different buffers per dispatch and up to ten of them, at ~1,140 us.

### Changed - PlaywrightMultiTest gains `PMT_LANES`, `PMT_CONSOLE_LOG` and comma-separated `PMT_FILTER`

`PMT_CONSOLE_LOG` was missing entirely here: only console errors and warnings were kept, so a browser
test's own `Console.WriteLine` went nowhere - a diagnostic could pass and print nothing, which reads as
"the test printed nothing" rather than "the harness dropped it".

### Changed - PlaywrightMultiTest `PMT_LANES` detail

`PMT_LANES=WebGPU,Cuda` scopes a run to backend lanes (matched against the test CLASS name), applied at
BOTH enumeration sites - browser and desktop. Ported from SpawnDev.ILGPU.ML, where wiring only the browser
site left the desktop lane running unfiltered, which reads exactly like the filter not working.

## 5.2.10 - A null buffer never reaches JS, and a destroy site can now be named (fork 2.3.3)

### Fixed - binding a DISPOSED buffer produced an opaque DOM error

`WebGPUBuffer.NativeBuffer` returns null once disposed, and the dispatch path bound it behind a `!`.
The result was `Failed to execute 'createBindGroup' on 'GPUDevice': Failed to convert value to
'GPUBuffer'` - which names neither the argument, nor the buffer, nor the fact that the real problem is a
USE-AFTER-DISPOSE. The bind path now throws with the argument index, the buffer's label, its size and
its offset, and prints the DESTROY stack when one was recorded.

### Added - `WebGPUBuffer.DestroyStack`, `Label` and `IsDisposed`

`WebGPUBackend.TraceBufferDestroy` now RECORDS the disposing stack on the buffer rather than printing
it, so whoever DISCOVERS a use-after-dispose reports whoever CAUSED it, in one message.

⚠️ **This is the only useful stack for this bug class.** Dawn validates asynchronously: a buffer used
after destruction is reported at the next `queue.submit`, from whichever caller happened to synchronize
next - an innocent bystander. A printed trace has to be correlated by eye against every other destroy in
the run; carried on the object, both halves of the bug arrive together.

MEASURED 2026-09-04: a 250-character ZipVoice utterance bound a disposed 4-byte constant
(`Storage#24903:4B`) inside the relative-position else branch. One run with this armed named the owner -
a subgraph plan cached on the registry whose pool an executor eviction had disposed - and the fix landed
in SpawnDev.ILGPU.ML 5.2.10.

## 5.2.9 - Two readback correctness fixes, and every WebGPU buffer now has a NAME (fork 2.3.3)

### Fixed - `CopyToRawAsync` never waited for its own copy

The async raw readback issued its `CopyBufferToBuffer` and mapped without draining the copy it had just
queued, so a caller could read the destination before the GPU had written it.

### Fixed - a moving GC heap silently zeroed whole chunks of a readback

The readback destination was not pinned. A collection during the copy relocated the managed destination
and the bytes landed in the old location - whole chunks of the result came back as zeros, with no error
anywhere. The destination is now pinned for the duration.

### Added - every WebGPU buffer carries a LABEL

Dawn reports a use-after-destroy as `[Buffer (unlabeled)] used in submit while destroyed`. Pooled scalar
buffers (`PooledScalar`) and coalesced param buffers (`Coalesce-<binding>`) were already labelled; the
main storage allocation and the readback staging buffer were not - so the message named neither the
buffer nor even the KIND of buffer. Both are now labelled (`Storage#<serial>:<bytes>B`,
`Staging#<serial>:<bytes>B`).

MEASURED 2026-09-04: this turned an eight-hour "which buffer?" hunt in the SpawnDev.AI demo into a single
name, `Storage#5888:2676B`, which identified the tensor immediately.

### Added - `WebGPUBackend.TraceBufferDestroy`

Prints a .NET stack trace when a buffer whose label contains the given substring is destroyed (`"*"` for
all); also settable via `ILGPU_TRACE_BUFFER_DESTROY`. Default off.

⚠️ **The destroy site is the only useful stack.** Dawn validates asynchronously: a buffer used after
destruction is reported at the NEXT `queue.submit`, so the throwing stack belongs to whichever caller
happened to synchronise next - an innocent one. Labels say WHICH buffer; this says WHO freed it. It is
what identified the defect fixed in SpawnDev.ILGPU.ML 5.2.9, where a shared per-accelerator param arena
disposed a slot that another pipeline's recorded dispatch plan still bound.

### Added - capture-window diagnostics

`WebGPUDispatchPlan.ScalarParamWriteCount` and a usefully-named WebGPU adapter string. The per-dispatch
packed scalar-params `queue.writeBuffer` was invisible to the host-write census, so a capture window
containing one write per dispatch reported "0 host writes".

## 5.2.8 - Disposal releases the IR graph, the type universe and browser device handles (fork 2.3.2)

🔴 **A disposed Context kept everything it ever built.** `IRContext.Dispose` and
`IRTypeContext.Dispose` disposed only their LOCKS - every `Method`, the whole value graph hanging off it,
and the entire interned type universe stayed referenced by the disposed object. `Accelerator` disposal
released no kernel cache either.

On desktop this is invisible: the Context is collected moments later (MEASURED: 0/10 alive, heap flat at
0.1 MiB). In a browser the Context is **rooted** - `ctxAlive=N/N` on WebGPU, WebGL and Wasm, proven a real
reference against both a weight-matched 1 MiB control and a finalizable one, each of which collects - so
that graph is pinned for the life of the page. It is what exhausts the Wasm managed heap with
`Garbage collector could not allocate 16384u bytes of memory for major heap section`.

Disposal now routes through ILGPU's own `ClearCache(ClearCacheMode.Everything)`, which also reaches
`DebugInformationManager`, `DefautltILBackend` and `RuntimeSystem`.

MEASURED over the same eight tests, steady-state growth per Context: **0.73 MiB -> 0.20 MiB, a 3.6x
reduction**. At the ~800 tests where the Wasm lane used to die that is ~160 MiB rather than ~700 MiB.

⚠️ **This does NOT find the root, and is not a substitute for finding it.** The Context is still rooted;
it now costs bytes instead of a megabyte. Do not read a green sweep as "the retention is fixed". The
reproducer is three lines and needs no GPU: `Context.Create(_ => {})`, `Dispose()`, force a collect - the
Context survives on every browser lane and is collected on every desktop one. What has been ELIMINATED by
measurement: conservative GC, finalization, the accelerator/adapter/backend, every static registry across
16 assemblies (353 fields and delegates, including Mono's JS-interop assembly), ILFrontend worker threads
(WASM refuses `Thread.Start`), and a dangling `Accelerator.Current`.

🔴 **Every `Context.Create()` abandoned a `GPUAdapter`.** WebGPU device enumeration calls
`RequestAdapter`, and the resulting adapter is held by the registered ILGPU `Device` for the life of the
`Context`. Nothing ever released it, so each context left a live adapter behind, pinning real GPU driver
resources for the life of the page.

The reason it went unnoticed is that upstream `Device` is deliberately not `IDisposable`: a DESKTOP device
is a *description* - a CUDA ordinal, an OpenCL device id - that owns nothing at all, so there has never
been anything to release. A BROWSER device is not a description. It owns a live JS handle. `Context.Dispose`
now disposes any registered device that implements `IDisposable`; `WebGPUILGPUDevice` and
`WebGLILGPUDevice` do, and every desktop device is unaffected because it still does not.

MEASURED over CDP against the live SpawnDev.ILGPU.ML demo, reading SpawnJS's interop slot table
(`SpawnJSInterop.spawnJSObjects`): **+1 rooted `GPUAdapter` per test, surviving a forced GC**, before the
fix. After it, six WebGPU test runs return the table to its **startup baseline of 5 slots with zero
adapters**. The new ML gate `Context_Dispose_ReleasesBrowserDeviceHandles` reads WebGPU -0.17, Wasm -0.17,
WebGL 0.00 slots per Context.

This is a large part of what the Wasm lane's `Garbage collector could not allocate 16384u bytes of memory
for major heap section` was made of - a browser test run creates a context per test.

**New:** `Context.ContextDisposeTrace` (default off) traces each step of `Dispose` and reports how many
registered devices it released. Turn it on before theorising about Context lifetime.

⚠️ **THE TRAP THAT HID THIS, which will catch the next person editing `ILGPU/`.** The fix was written,
committed, packed, shipped and *version-verified* - the consumed DLL read
`ProductVersion=5.2.8-local.2+44ba3a5`, the exact commit - and it had never executed. `Context` compiles
into **`SpawnDev.ILGPU.Fork`**; the package being rebuilt was the **`SpawnDev.ILGPU`** wrapper, which does
not contain `Context` at all. Both assemblies are built from this repo and therefore carry the same commit
hash, so every version check agreed while the assembly holding the change sat three days stale in the
consumer's `_framework/`.

A repo commit hash says "this build came from that source tree", never "this assembly contains that
change". What finally settled it was the trace printing **nothing at all**, not even its entry line - a
no-op release would still have printed. When you touch anything under `ILGPU/` or `ILGPU.Algorithms/`, run
`_check-fork-version-sync.bat` and confirm the fingerprinted filename and timestamp of the consumer's
`ILGPU.*.wasm`, not the wrapper's version string.

## 5.2.7 - consume SpawnJS 2.1.9, so browser consumers get the app-root fix

Dependency-only release. `SpawnDev.SpawnJS` moves **2.1.8 -> 2.1.9**.

⚠️ **Why this needs a release rather than nothing.** The fix is in SpawnJS, but a consumer of
`SpawnDev.ILGPU` 5.2.5 transitively resolves SpawnJS **2.1.8** and never sees it. A published nuspec
dependency is not advice, it is the version that consumer gets - so a stale one silently withholds a fix
from everybody downstream of us. Nothing reports this: the build succeeds, the tests pass, and NuGet's job
is to resolve what you asked for rather than to ask whether you asked for the right thing.

What 2.1.9 fixes, and why it matters to an ILGPU consumer specifically: `SpawnJSInterop` normalised a
runtime artifact's load URL back to the app root by stripping a literal trailing `_framework/`. A published
app is allowed to rename that folder - `SpawnJSWebWorkersFrameworkFolderName` does exactly that, because a
browser extension may not have a root folder whose name starts with `_`. The match then failed silently and
`AppBaseUri` came back as **the framework folder itself**, so every URL built on it resolved one level too
deep. A worker script requested one level too deep 404s, and a 404 worker presents as a **crashed
renderer** rather than a clean error.

Found by a new cross-repo audit (`_tools/audit-spawndev-refs.cs`) that compares every `PackageReference`
to one of our own packages against what the local feed can actually serve and what that package's source
declares. It reports those two separately on purpose: bumping a consumer to a version that exists only as a
`<Version>` in somebody's working tree breaks a build that was fine.

⚠️ **This shipped as 5.2.7, not 5.2.6, and the reason is a trap worth knowing.** The `tools/` precompiler
payload is contributed through a PACK-time extension point and packaging is INCREMENTAL - it regenerates
only for a version the project has not packed before. I ran an ordinary `dotnet build` at 5.2.6 while
verifying the dependency bump; under `GeneratePackageOnBuild` that wrote a **1,529,648-byte, zero-`tools/`**
nupkg and marked 5.2.6's nuspec outputs up to date, so every subsequent `pack` at that version would have
silently shipped a package with no precompiler worker. Deleting the nupkg does not undo it, and deleting
`obj/Release` outright breaks pack (the StaticWebAssets manifest lives there). Bumping the version is the
reliable invalidation. **Do not `dotnet build` this project at the version you intend to release.**
Verified on the artifact rather than the exit code: 15 `tools/` entries, and the packed
`lib/net10.0/SpawnDev.ILGPU.dll` SHA256 equal to `bin/Release`'s.

No ILGPU code changed, so the four-package fork bundle (`SpawnDev.ILGPU.Fork` /
`SpawnDev.ILGPU.Algorithms.Fork`) is deliberately NOT bumped - see the note in
`SpawnDev.ILGPU/SpawnDev.ILGPU.csproj`.

`Examples/01-04` moved from `SpawnDev.ILGPU` **4.10.0** to 5.2.7 in the same change. An example is first
contact for a new user, and one pinned a full major version behind teaches the wrong API.

## 5.2.5 - WebGPU: an EMPTY view is legal, so stop binding zero bytes

WebGPU refuses a zero-sized storage binding - *"Binding size for [Buffer (unlabeled)] is
zero"*, validated against `minBindingSize: 4` - and the failure does not stop at that
binding. The BindGroup becomes invalid, then the CommandEncoder, then the CommandBuffer,
so **one legitimately empty tensor takes down every dispatch batched with it**.

Empty is legitimate and common. ONNX uses a zero-length tensor to say "no padding here",
and a `Slice` can correctly select nothing.

MEASURED 2026-09-01: ZipVoice's flow-matching decoder at 2054 frames died at node 896
(`ReduceSum`) with exactly that error on WebGPU, while the SAME graph produced values
matching onnxruntime on OpenCL (encoder 1.0E-7, decoder 3.4E-4). **OpenCL tolerates a
zero-length binding silently**, which is why this survived: every desktop lane was green
and only a browser lane could see it. A more permissive backend hides a portability bug
rather than proving correctness.

Two floors, both 4 bytes:

- `WebGPUBuffer` allocates at least 4 bytes, so a zero-length allocation still has
  something bindable.
- The storage-buffer binding size is clamped up from 0.

Neither changes semantics: the **view still reports `Length` 0**, so no kernel reads or
writes an element of it. `EmptyViewCanBeBoundToAKernelTest` asserts that explicitly, and
asserts the OTHER buffer's contents rather than merely that nothing threw - on WebGPU an
invalid bind group poisons the whole CommandBuffer, so the observable symptom is that the
buffer with nothing wrong with it comes back unwritten.

## 5.2.4 - Dependency update

## 5.2.3 - Dependency update

## 5.2.2 - Restore the ValueTuples trim suppression lost to T4 regeneration (forks 2.3.1)

`ILGPU/IR/Types/ValueTuples.cs` is generated from `ValueTuples.tt`, and the
`[UnconditionalSuppressMessage("Trimming", "IL2060", ...)]` added to
`ValueTuples.GetOffsets` in the 5.2.0 trim-safety pass had been written into the
**generated file** instead of the template. A clean build regenerated the `.cs` and
silently dropped it, so the shipped 5.2.0/5.2.1 packages emit one IL2060 trim-analysis
warning at `ValueTuples.GetOffsets` for consumers building with `EnableTrimAnalyzer`.

Runtime behaviour is unchanged - an `UnconditionalSuppressMessage` only affects trim
analysis, never codegen - so this is a warning-cleanliness fix, not a correctness fix.
It does restore the "0 trim-analysis warnings" property 5.2.0 advertised.

The suppression and its `using` now live in `ValueTuples.tt`. Verified by forcing T4
twice with `-p:TextTemplateTransformSkipUpToDate=false`: the regenerated file is
byte-identical across runs and contains the attribute, which is exactly what the CI
T4-drift check asserts. Caught by that CI check, not locally - a manual edit to a
generated file leaves local builds, tests, and `git diff` all green.

## 5.2.1 - Dependency updates


## 5.2.0 - ILGPU is now TRIM SAFE (`PublishTrimmed=true` supported)

`PublishTrimmed=true` now works. Previously a published build died at the first
`Context.Create()` with

```
TypeInitializationException: ILGPU.AlgorithmContext
 -> TypeInitializationException: ILGPU.Frontend.Intrinsic.RemappedIntrinsics
 -> MissingMethodException: System.Math, Clamp
```

**Root cause.** ILGPU resolves its intrinsic and remapping tables by NAME
(`Type.GetMethod`). The trimmer cannot see those lookups, so it removed any member the
app never called statically. In the reported case exactly one member was lost -
`System.Math.Clamp(double, double, double)` - while all twelve other `Clamp` overloads
survived, because nothing in the app referenced the `double` overload directly.
Confirmed by dumping the metadata of the app's linked `System.Private.CoreLib.dll`.

Reported from SpawnDev.AI, whose model-server worker calls `MLContext.Create()` on
startup; it reproduced in both Debug and Release *publish* and never under `dotnet run`,
because the WebAssembly SDK only runs ILLink on publish.

**Five distinct trimming defects were found and fixed**, each surfacing only after the
previous one was cleared:

1. `System.Math` / `MathF` / `BitConverter` / `BitOperations` / `Interlocked` remap
   tables (`RemappedIntrinsics`, `AlgorithmContext`) - the reported crash
2. Intrinsic **handler types** (`PTXIntrinsic`, `CLIntrinsic`, `ILIntrinsic`,
   `WasmIntrinsic`, `WebGPUIntrinsic`, `VelocityIntrinsic`) - surfaced as
   `NotSupportedException: Not supported intrinsic type '...'`
3. `CPUAcceleratorTask`'s constructor and property getters, reached only from emitted
   IL - surfaced as `ArgumentNullException (Parameter 'con')` during kernel compile
4. `RuntimeSystem.DefineRuntimeClass`'s base class, which Reflection.Emit subclasses
5. `ViewImplementation<>`, closed via `MakeGenericType` - argument mapping failed with
   a null view constructor at kernel load

**Approach.** `DynamicDependency` / `DynamicallyAccessedMembers` rather than an
`ILLink.Descriptors.xml`: every target is nameable with `typeof()`, so the compiler
type-checks it, it survives renames, it avoids hard-coding BCL assembly names, and -
unlike a descriptor - it also satisfies the trim analyzer. Shared member sets and the
justification text live in the new **`ILGPU/Util/TrimmingAnnotations.cs`**.

**Trim analyzer: 86 warnings -> 0.** Every remaining reflective site carries an
`UnconditionalSuppressMessage` with a specific written guarantee (IL-frontend token
resolution, Reflection.Emit types, lambda display classes, unconstrained generics),
not a blanket silence.

**New regression gate: `ILGPU.TrimGate/`.** Publishes under `TrimMode=full` with the
trim analyzer promoted to errors, then verifies against CPU references: `Math.Clamp`
remapping, `XMath`/`MathF`, a **struct kernel parameter containing a field the host
never reads** (the silent layout-corruption class), a **captured-scalar lambda kernel**
(Lambda Kernels' display-class fields), and an `ILGPU.Algorithms` Scan. Also verified in
a real trimmed Blazor WASM publish driven by headless Chrome over CDP.

### Changed - documentation

The long-standing rule "`PublishTrimmed` and `RunAOTCompilation` must remain false" was
**wrong about trimming** and is corrected in `CLAUDE.md` and `README.md`. ILLink keeps
the IL of methods it keeps, and a kernel's callees are reachable through ordinary call
instructions, so trimming never threatened the IL frontend - only by-name lookups.
**`RunAOTCompilation=false` still stands**: `WasmStripILAfterAOT` removes IL outright,
and ILGPU compiles kernels *from* IL. That one cannot be annotated away.

## 5.2.0 - WebGPU interop-handle leak fixes (depend SpawnJS 2.1.5-local.4)

Fixes an unbounded growth of the SpawnJS object table (`SpawnJSInterop.spawnJSObjects`) during long
WebGPU runs that ended in out-of-memory. Diagnosed by enabling `SpawnJSRuntime.EnableIDisposableWatcher`
and capturing the finalizer alerts over CDP during a demo `/tests` run, then attributing each alert to
its allocation stack.

Two of the three root causes were in **SpawnDev.SpawnJS** and are fixed there (see its CHANGELOG):
`PocoMarshaller`/`DictionaryMarshaller` leaking one slot per marshalled argument - which on this backend
meant **one leaked `GPUBindGroupDescriptor` per kernel dispatch** - and `HeapView.Dispose()` being a no-op.
The dependency is bumped to **2.1.5-local.4** to pick them up.

### Added - shader-cache eviction (`ClearShaderCache()` + `WebGPUBackend.MaxCachedShaders`)

The WebGPU compiled-shader cache holds a `GPUShaderModule` + `GPUComputePipeline` + `GPUBindGroupLayout`
triple per distinct (WGSL, override-constants) pair, and was bound to the accelerator's **lifetime** - only
emptied on `Dispose()`. Correct for a fixed-kernel app (compile once, flatline), but a long-lived accelerator
that keeps minting kernels retains every pipeline it ever built, with no cap and no pressure valve. The
`BackendTestBase` pattern of one cached accelerator per test class is exactly that shape: hundreds of
one-off kernels, each permanently retaining a compiled pipeline plus its full WGSL source held as the key.

- **`WebGPUAccelerator.ClearShaderCache()`** - releases the whole triple set plus the dispatch-path
  resolution cache and bind-group cache, WITHOUT disposing the accelerator. Later dispatches recompile on
  demand. **`CachedShaderCount`** exposes the current retention.
- **`WebGPUBackend.MaxCachedShaders`** - `0` (default) = unlimited, preserving existing behaviour exactly.
  A positive value caps the cache with **least-recently-used** eviction (a hit refreshes recency), so a
  working set that fits under the cap still hits ~100%.

**Correctness note:** the dispatch path's `_shaderResolveCache` stores RAW references to shaders owned by
the native accelerator's cache. Evicting and disposing a shader without purging those would return a
released pipeline on the next resolve hit - a use-after-dispose surfacing as an opaque WebGPU error far
from its cause. Eviction therefore raises `WebGPUNativeAccelerator.ShaderEvicting` *before* disposing, and
`WebGPUAccelerator` purges its matching resolve entries and clears the bind-group cache in lockstep (the
bind-group key is buffer-identity based and cannot be mapped back to a shader, so it is cleared wholesale).

Guards: `ShaderCache_ClearReleasesShaders_AndRedispatchStillCorrect` and
`ShaderCache_LruCapBoundsGrowth_AndEvictedKernelStillCorrect` - both re-dispatch and verify real numeric
output AFTER eviction, so a retained-disposed-shader regression fails loudly instead of only moving counters.

### Test-harness / tooling

- **`BackendTestBase.TestShaderCacheCap`** (default 64) sets `WebGPUBackend.MaxCachedShaders` for the suite,
  bounding retention across a long run. Measured on the browser suite, Release, real NVIDIA adapter:
  **611 live interop slots at test 668 (JS heap 17MB)** vs **1975 at test 585 uncapped (heap 140-180MB)**.
  A first attempt used `ReleaseAcceleratorResourcesPerTest` (clear the WHOLE cache after every test); it
  bounded growth harder (~32 slots) but discarded kernels the next test reused, so the suite recompiled
  constantly and the browser went visibly unresponsive. That switch is kept, defaulted **false** - prefer
  the LRU cap, which evicts only the cold tail.
- **`PlaywrightMultiTest` now exposes a CDP endpoint** (`--remote-debugging-port`, default **9223**,
  `PMT_CDP_PORT=off` to disable). Playwright drives the browser over `--remote-debugging-pipe`, which admits
  exactly ONE client and cannot be joined, and Chrome cannot open the port after launch - so an in-flight PMT
  run was previously opaque to external tooling. Diagnosing the leak above required a hand-launched browser,
  which is NOT what PMT actually tests. Port 9223 (not 9222) avoids colliding with a manual debug Chrome.

⚠ **Known, NOT fixed - invisible to PMT by construction:** `Debug.Assert(builderCompleted)` fires in
`ILGPU.IR.Method.Builder.Dispose` via `ILFrontend.GenerateCode` → `DelegateSpecializationRouter.GetOrCreateKernel`
for `DelegateSpecialization_FullBroadcast_Sub` **in Debug builds only** (verified: 0 occurrences in Release).
A builder disposed without `Complete()` means an exception unwound out of IL→IR code generation - the assert
is the symptom, the thrown exception is the cause, and it does not disappear in Release, only the assert does.
Because PMT publishes `-c Release`, **every `Debug.Assert` in the fork is structurally invisible to the suite**,
and Debug and Release emit different IL (hence different IR/WGSL) so this is a genuinely different code path.

ILGPU-side fixes in this repo:

- `WebGPU/WebGPUBuffer.cs` `CopyToHostAsync` - the `ArrayBuffer` returned by `GPUBuffer.GetMappedRange()`
  was never disposed, leaking one interop handle per GPU→CPU readback. Now `using`.
- `WebGPU/WebGPUBuffer.cs` `CopyToHostUint8ArrayAsync` - `mappedRange.Slice(...)` allocates a NEW
  `ArrayBuffer` whose handle was dropped once the `Uint8Array` was constructed from it. Now `using`.
- `WebGPU/WebGPUDevice.cs` `GetDevicesAsync` - `adapter.Info` returns a fresh `GPUAdapterInfo` wrapper on
  every access, and the high-performance-adapter comparison read it inline twice per call, leaking both.
  Now hoisted into `using` locals.
- `WebGPU/WebGPUDevice.cs` `GetDevicesAsync` - the **high-performance `GPUAdapter` itself** leaked on every
  enumeration. On a single-GPU machine the `powerPreference: "high-performance"` request resolves to the
  SAME physical device, so the "is it a different device?" check fails and the adapter is never adopted into
  a `WebGPUDevice` - but nothing else owned that second handle. Now disposed when not adopted.
- `WebGPU/WebGPUDevice.cs` `IsSupported` - `navigator` and `navigator.gpu` wrappers were read inline and
  dropped on every capability check. Now `using`.
- `SpawnDev.ILGPU.Demo/Program.cs` - `SpawnJSRuntime.EnableIDisposableWatcher` was unconditionally `true`.
  It captures a full `System.Diagnostics.StackTrace(true)` on EVERY interop object construction. MEASURED on
  `BFloat16_RadixSort_Descending_MinimalDump` (WebGPU, NVIDIA Lovelace, same session): **32,665 ms watcher-ON
  (harness records "Test exceeded timeout of 30000ms") vs 4,326 ms watcher-OFF (Success)** - a 7.5x slowdown
  turning passing tests into spurious timeouts. Now opt-in via `?watchdispose=1` on the URL.

## 4.17.6 - Depend BlazorJS 3.5.25: heap-view re-attach replaces priming

Bumps the SpawnDev.BlazorJS dependency to **3.5.25**, which replaces heap-view **priming** (pre-grow + forced compacting GC) with transparent **re-attach**: a JS view of the .NET heap that gets detached by a `memory.grow()` is re-created against the live `HEAPU8.buffer` on revive, and `HeapView.UsePrimer` now defaults **false**. The three browser backends' zero-copy host→GPU upload paths (`WasmMemoryBuffer` / `WebGLMemoryBuffer` / `WebGPUMemoryBuffer`, all `new HeapViewPtr(srcPtr, len).As<Uint8Array>()`) are unchanged in code - they simply no longer rely on priming for detach safety. No ILGPU logic/codegen change; the stale "HeapViewPtr PRIMES the heap" comments were corrected to describe re-attach.

Also picks up BlazorJS 3.5.25's cross-origin-window safety fix (`_in`-based property probing in the heap-view tagger avoids a `SecurityError` when a cross-origin `Window` crosses the interop boundary) - this was the actual root of a browser-only interop failure surfaced while gating this bump.

GATE: full 6-backend PMT sweep **4082 passed / 0 failed / 282 skipped** against BlazorJS 3.5.25's `lib.module.js` (all `ManyDispatches` / zero-copy `CopyFrom` upload paths green on Wasm/WebGL/WebGPU; the earlier "external Instance reference no longer exists" / "reading 'apply'" class no longer fires).

## 4.17.5 - Browser heap-view priming: fix detached-heap `CopyFrom` crash under managed-heap pressure

The three browser backends' zero-copy host→GPU upload paths viewed the WASM heap source through the **unprimed** `HeapView.GetHeapBuffer()`. A `Uint8Array` view over WASM linear memory is only valid until the next `memory.grow()`, which **detaches** the backing ArrayBuffer — and Mono grows the heap on managed-allocation pressure. With no primed headroom, a managed allocation in the wrap→consume window (even the JSObject wrapper allocations) can trigger a grow that detaches the view mid-upload, surfacing as **"A valid external Instance reference no longer exists"**. This fired in production under real managed-heap pressure (a co-resident model + allocation-heavy inference), not on a lightly-loaded test page.

- **WebGPU** `WebGPUMemoryBuffer.CopyFrom` (CPU→GPU), **Wasm** `WasmMemoryBuffer` host-write, **WebGL** `WebGLMemoryBuffer` host-write now wrap the source via **`HeapViewPtr`** instead of `HeapView.GetHeapBuffer()`. `HeapViewPtr`'s base ctor runs `HeapView.PrimeHeap()` (pre-allocate ~16 MB + forced compacting GC → headroom) when no view is outstanding, so a subsequent small managed allocation fits without a grow and the view stays attached for the synchronous `writeBuffer`/`.Set`.
- `HeapView` gained `UsePrimer` (default true; disables priming for testing) and `DefaultHeapPrimeSize` (16 MB).
- **Promotes 4.17.5-local.1** (WebGPU read-only Float16 weights skip atomicLoad — ~220x faster f16-weight kernels) **+ Cordic.Exp de-recursion** (upstream ILGPU #1334). Forks unchanged at 2.2.0. Depends SpawnDev.BlazorJS 3.5.20.

## 4.17.5-local.1 - WebGPU: read-only Float16 weights skip atomicLoad (~220x faster f16-weight kernels)

On WebGPU without native `shader-f16`, an `ArrayView<Half>` is emulated as packed u16-in-u32 storage. Until now EVERY such buffer was declared `array<atomic<u32>>` and read via `atomicLoad` - the atomic is only needed for concurrent sub-word *stores* (the `atomicAnd`/`atomicOr` RMW that packs a half without clobbering its neighbor), but a read-only weight/activation buffer never stores. `atomicLoad` on a small weight buffer read by tens of millions of threads *serializes*: measured **30,523 ms vs 138 ms (~220x)** at the SD-Turbo up_blocks.3 conv shape (67M threads x 2304 taps) on an RTX 4070. Forks unchanged at 2.2.0.

- **Read-only Float16 sub-word params are demoted to `array<u32>` + plain indexed load** (`WGSLKernelFunctionGenerator`). A whole-module pre-scan (`ScanForStoredSubWordParams`, mirroring the existing atomic/body-struct-output scans) walks the kernel and every helper it calls, mapping helper params back to kernel params through the call chain, and records which sub-word params are ever the target of a `Store`/`GenericAtomic`/`AtomicCAS`. A Float16 param that is **never written**, gets its **own direct binding** (not coalesced, not a body-struct field), and is **not passed by pointer to a helper** is emitted as a plain `array<u32>` binding read with a plain `param[word]` load instead of `atomicLoad(&param[word])`. The value is identical (atomicLoad of a never-atomically-written buffer == a plain load); only the serialization is removed.
- **Access mode is unchanged (`read_write`).** The demotion flips only the element type + load instruction, so the WebGPU buffer-aliasing validation surface (which is about `read` vs `read_write` overlap, not atomic-ness) is untouched - algorithm kernels that bind disjoint SubViews of one temp buffer are unaffected. Params that *are* written keep `array<atomic<u32>>` + the atomicAnd/atomicOr RMW; a kernel that reads one f16 weight and writes another f16 buffer gets both, correctly.
- **Scope:** Float16 only (the conv/GEMM/attention weight case) for this cut; bf16/fp8/fp4/int8 read-only sub-word buffers keep the atomic path and are a structurally-identical fast-follow.
- **Tests:** `BackendTestBase.Float16ReadOnlyWeight` (3 new): a read-only weight window reduction (the demoted path), two read-only f16 inputs in one kernel (multiple demotions), and the mixed read-only-weight + f16-output separation (weight plain, output atomic) - all vs the CPU float oracle on every backend. Device-free WGSL generation (`ShaderCompiler`) + real-Dawn compilation both verified.
- **Gate:** full PMT sweep green across all six backends (4082 passed / 0 failed / 282 capability-skips).

## 4.17.4 - WebGL codegen: fix exponential GLSL blow-up on branchy loops (stable)

Fixes a WebGL/GLSL backend bug where a **loop containing conditionals** could emit an exponentially-large shader, exhausting the Blazor WASM managed heap during compilation (`System.OutOfMemoryException` / `ILGPU.InternalCompilerException`). Any consumer transpiling branchy loop kernels to WebGL was affected - the same IR compiles to ~30 KB WGSL but was ballooning to tens of MB of GLSL. Forks unchanged.

- **Loop-body structurizer tail-duplication fixed** (`GLSLKernelFunctionGenerator.EmitLoopIfBranch`). After an in-loop `if`/`else`, the old code reset its visited-set to the pre-branch state and re-emitted the loop-body continuation (the post-dominator merge block). Because that continuation contains further conditionals that each did the SAME reset-and-regenerate, the loop body duplicated **2^N** for N conditionals. A 4×4 bicubic-resize loop (~15 bounds-clamp + cubic-weight conditionals) produced a **33 MB / 500K-line** GLSL shader - its cubic-weight polynomial inlined **5,561×** instead of the intended ~20. The structurizer now **pins the merge block as visited before emitting the branches** (so each branch stops at it) and emits it **exactly once** afterward, matching the acyclic path and the WGSL backend. Result on the SpawnDev.ILGPU.ML WebGL suite: **24 compile OOM/ICE failures → 0**; WebGL lane wall time **16:38 → 5:33**; no correctness change to any passing kernel.
- **Kernel final-assembly uses `StringBuilder.Replace` in place** (`WebGLBackend.CreateKernel`), replacing a 5-call `String.Replace` chain (each copied the ENTIRE shader source) with in-place mutation on the existing builder + a single `structDefs` materialization - ~5-6× less transient string allocation per compile on the constrained WASM heap.

## 4.17.3 - Browser zero-copy host→GPU + BrowserBufferPolicy (stable)

Promotes 4.17.2-local.7/8/9 to a stable nuget.org release. SpawnDev.ILGPU.ML's zero-copy weight-load path (and the SpawnDev.AI GitHub Pages build downstream) depend on `BrowserBufferPolicy`, which only existed on the local feed until now. No behavior change over local.9; forks unchanged at 2.2.0.

- **Zero-copy host→device `CopyFromCPU` on WebGPU + WebGL + Wasm** (local.8): the CPU source is viewed as `new Uint8Array(HEAPU8.buffer, srcPtr, len)` and handed JS-side directly (`queue.writeBuffer` / `.Set`) - no intermediate `byte[]`, no `Marshal.Copy`, never entering the managed heap in transit. Resolves the ~14ms/call `ArrayView.CopyFromCPU` cost.
- **`BrowserBufferPolicy.StrictHostCopyMaxBytes`** (local.8, `SpawnDev.ILGPU` namespace, default `-1` = off): shared fail-loud guard checked by all three browser backends - a host `CopyFromCPU` over the set size THROWS, so a weight regressing off the JS-stream path fails loud in PMT instead of silently costing seconds of main-thread copies.
- **`BrowserBufferPolicy.TraceStreamUploadTiming`** (local.9, default off): splits the stream-upload read (`ReadUint8ArrayAsync`) vs write (`CopyFromJS`/`writeBuffer`) time for load-perf attribution.
- **Dispatch-plan patch surface** (local.7): parameterized capture/replay.
- **Gate:** full PMT sweep green across all six backends (see release commit).

## 4.17.2-local.9 - Stream-upload timing diagnostics (split read vs writeBuffer)

Wrapper-only over 4.17.2-local.8 (forks unchanged at 2.2.0). Pure measurement - default OFF, byte-identical behavior in production. After the bulk model weights stream JS-side (parser fix, ML side) and the tiny GPU-consumed constants go through the zero-copy `CopyFromCPU` (local.8), the residual model-load cost is the **stream (zero-copy `writeBuffer`) bucket** - measured ~65s on SD-Turbo/WebGPU vs CUDA's ~7.6s. That bucket is a single loop of read-a-chunk then write-a-chunk, and the time could be in the READ (torrent/OPFS-bound `IJSReadStream`) or the WRITE (`queue.writeBuffer` transport / 16MiB chunk size mistuned) - measure before tuning.

- **`BrowserBufferPolicy.TraceStreamUploadTiming`** (new, default `false`). When true, `BrowserStreamUpload.CopyFromJSReadStreamAsync` (the `CopyFromStreamAsync` browser fast path) times `ReadUint8ArrayAsync` and `CopyFromJS` separately into `BrowserBufferPolicy.StreamReadMs` / `StreamWriteMs` (+ `StreamBytes` / `StreamChunks`), with `ResetStreamUploadTiming()` to zero them before a measured window. A consumer's weight-load trace reads these to attribute the stream bucket to read-side vs writeBuffer-side. Gated OFF via a single `bool` read per chunk, so production is unaffected.
- **Gate:** PMT `PMT_FILTER=CopyFromStream` 38/0 - the stream path (incl. the IJSReadStream zero-copy fast path) is unchanged with tracing off.

## 4.17.2-local.8 - Zero-copy host→GPU CopyFromCPU on ALL browser backends + shared fail-loud host-copy guard

Wrapper-only over 4.17.2-local.7 (forks unchanged at 2.2.0). Captain-directed: pulling bulk data from JS into the single-threaded .NET/WASM managed heap on its way to an accelerator is the same main-thread tax on **every** browser backend (WebGPU, WebGL, Wasm), not a WebGPU-only problem. All three had the identical `new byte[]` + `Marshal.Copy` waste in their host `CopyFrom` CPU branch (Wasm copied twice: WASM→.NET→SharedArrayBuffer).

- **Zero-copy host→device on WebGPU + WebGL + Wasm.** The CPU source already lives in WASM linear memory, so its native pointer is a byte offset into `Module.HEAPU8.buffer` (the mechanism `HeapView` uses). Each backend now views the source bytes with `new Uint8Array(HEAPU8.buffer, srcPtr, len)` and hands them JS-side directly - `queue.writeBuffer` (WebGPU, which consumes the source synchronously), JS→JS `.Set` into the backing `Uint8Array` (WebGL), JS→JS `.Set` into the `SharedArrayBuffer` view (Wasm). No intermediate `byte[]`, no `Marshal.Copy`, no whole-buffer marshal; the bytes never enter the managed heap in transit. WebGPU keeps a padded-copy fallback only for a non-4-aligned odd-count sub-word transfer (writeBuffer requires a 4-byte-multiple count). **Resolves the ~14ms/call `ArrayView.CopyFromCPU` cost tracked in local.7** (vs ~0.02ms raw `writeBuffer`).
- **`BrowserBufferPolicy.StrictHostCopyMaxBytes`** (new, `SpawnDev.ILGPU` namespace; default `-1` = off). A shared fail-loud guard checked by all three browser backends' host `CopyFrom`: when set to a non-negative byte count, a host `CopyFromCPU` exceeding it THROWS `InvalidOperationException` naming the size. A consumer wraps a model-load window in it so any weight that regresses onto the .NET copy path fails loud in the PMT run - on whichever browser backend the test lands - instead of silently costing seconds of main-thread copies. Model weights must stream JS-side via `CopyFromStreamAsync`/`CopyFromJS` over an `IJSReadStream`; this guards that contract in code.
- **Gate:** PMT `PMT_FILTER=RoundTrip` 198/0 - the `CopyFromCPU`→readback round-trip family (incl. sub-word odd-count fallback + GPT-2-scale chunked upload) is bit-exact vs the CPU oracle on Wasm (29), WebGL (25), and WebGPU (29). New `StrictHostCopyGuard_ThrowsOnBulkCopyTest` green on all three browser backends (throws on a bulk copy over the threshold, allows a sub-threshold copy, and does not throw with the guard off); it skips on desktop backends.

## 4.17.2-local.7 - Dispatch-plan PATCH SURFACE (parameterized replay)

Wrapper-only over 4.17.2-local.6 (forks unchanged at 2.2.0). Enables replaying one captured plan across a moving loop variable (the LLM decode case: one plan, patched per token) instead of re-capturing.

- **`WebGPUDispatchPlan.CaptureScalarSnapshots`**: when set before capture, every recorded dispatch also snapshots its packed `_scalar_params` upload (retained buffer + exact bytes) into `ScalarSnapshots`, and every recorded copy logs (entryIndex, srcOfs, dstOfs, size) into `CopyEntries`. A driver captures TWO plans at two values of the loop variable and diffs the snapshots to discover every dependent byte - no per-consumer knowledge of param layouts.
- **`PatchScalarInt(snapshotIndex, byteOffset, value)`**: queue-ordered 4-byte write into a snapshotted dispatch's retained scalar buffer (~0.02ms).
- **`PatchCopyDstOffsetsAsync(entryIndices, newDstOffsets)`** + js `patchCopyDst`: rewrite copy destinations in the plan in place, one interop crossing per batch (the KV-append case - the destination row advances per decode token; a wrong-tag index throws).
- Proven by SpawnDev.ILGPU.ML's `WebGPUDecodeCapture`: qwen2.5-0.5b decode 686ms/tok -> **44.8ms/tok token-identical** (patch 1.9ms + plan 0.3ms + GPU 23.3ms).
- KNOWN separate issue surfaced by this work: `ArrayView.CopyFromCPU` on WebGPU costs **~14ms per call** (vs ~0.02ms raw `queue.WriteBuffer`) - consumers on hot paths should batch or use raw writes until root-caused (tracked).

## 4.17.2-local.6 - Dispatch-plan replay: flush pending encoder first (stale-input fix)

Wrapper-only over 4.17.2-local.5 (forks unchanged at 2.2.0).

- **`WebGPUDispatchPlan.ReplayAsync`/`ReplayTimedAsync` now call `FlushPendingCommands()` before the plan submit.** A caller refreshing the captured input buffers via a KERNEL DISPATCH (a video pipeline's per-frame preprocess into the stable input) had that dispatch batched in the accelerator's pending encoder; the plan's submit is a separate JS-side command buffer, so the pending work landed AFTER the replay - the replay silently read the PREVIOUS frame's data. `writeBuffer` uploads (`CopyFromCPU`) were always safe (queue-ordered, not encoder-batched). Caught by SpawnDev.ILGPU.ML's DA3 video-path stale-replay guard (a flipped input image produced identical depth).
- **Gate:** `DispatchPlan_CaptureReplay_MultiKernel_MatchesCPU` extended with the dispatch-written-input pattern - kernel writes the captured input, NO sync, replay must see the new data.

## 4.17.2-local.5 - WebGPU per-kernel GPU-time attribution (timed dispatch-plan replay)

Wrapper-only over 4.17.2-local.4 (forks unchanged at 2.2.0). The instrument for the DAv3 102ms-GPU-floor hunt: decompose a captured plan's GPU time by kernel, on hardware, in one call.

- **`WebGPUDispatchPlan.ReplayTimedAsync()`** - replays the plan with a WebGPU `timestamp-query` timestamp at the start of every compute pass (+ end of the last), then returns a JSON aggregation of GPU time **by pipeline label = kernel name**: `{supported, passes, ops, totalMs, spanMs, kernels:[{label, ms, count, maxMs}...]}` sorted by total ms. Passes execute back-to-back on the queue, so start-to-start diffs are per-pass durations (encoder-level copies/clears attribute to the preceding pass). Chunked query sets (4096-stamp cap each); waits for completion internally; `{"supported":false}` when the device lacks the feature ('timestamp-query' was already in `KnownFeatures`, requested whenever the adapter offers it). Diagnostic path - timestampWrites add overhead, don't frame-time with it.
- **Kernel-name pipeline labels.** The dispatch path now passes `CompiledKernel.EntryPoint.Name` down to `CreateComputePipeline` as the pipeline `label` - names pipelines in Dawn error messages/console warnings too, not just in attribution.
- **PMT harness:** `--enable-webgpu-developer-features` added (repo-local; also ported to the ML repo's PMT) - Chrome otherwise quantizes GPU timestamps to 100us, which zeroes most per-pass durations.
- **Gate:** `DispatchPlan_CaptureReplay_MultiKernel_MatchesCPU` extended - the timed replay must still produce correct output (it re-runs the real dispatches), report all passes, and carry kernel labels.

## 4.17.2-local.4 - WebGPU dispatch-plan replay timing + PMT hardware-adapter fix

Wrapper-only over 4.17.2-local.3 (forks unchanged at 2.2.0).

- **`WebGPUDispatchPlan.GetLastReplayTimings()`** - JS-side split of the most recent `ReplayAsync`: `EncodeMs` (the JS re-encode loop over the plan) and `SubmitMs` (`enc.finish()` + `queue.submit()`). GPU execution is not included (it completes after the submit - await `SynchronizeAsync()`). `webgpuDispatchPlan.js` records the numbers unconditionally via `performance.now()` (free); the accessor costs two interop reads and is meant for instrumentation only. Feeds the DAv3 99.5ms-frame split measurement (what a pipelined video path can hide vs the true GPU floor).
- **PMT harness: hardware WebGPU adapter (repo-local, not packaged).** The PMT Playwright BUNDLED Chromium only ever exposes the SwiftShader SOFTWARE WebGPU adapter on the dev machine (isFallbackAdapter=true; confirmed by Captain 2026-07-03) - every WebGPU perf number measured through this repo's PMT before this fix was CPU-rasterizer time (correctness results stand). Fix (port of the ML repo's): `Channel` defaults to `"chrome"` (installed Chrome; `PMT_BROWSER_CHANNEL=bundled` deliberately selects the bundled build), the `Vulkan` feature flag is REMOVED from the Chromium args (it pushed Dawn off its native D3D12 path into the fallback), and `--disable-software-rasterizer` makes any future fallback fail loudly.
- **`WebGPU_AdapterIdentity_Probe`** (new `BackendTestBase` test) - reports vendor/architecture/device/isFallbackAdapter in every run and FAILS on a software adapter, so the harness regression class can never hide again.

## 4.17.2-local.3 - WebGPU dispatch-plan capture/replay (the browser twin of CUDA graph capture)

Wrapper-only over 4.17.2-local.1 (forks unchanged at 2.2.0; local.2 was an intermediate iteration of the same feature). Shipped in commit `b28b11a` 2026-07-03; this entry documents it retroactively (the entry was missed in the overnight push).

- **`WebGPUAccelerator.BeginDispatchCapture()` / `EndDispatchCapture()` -> `WebGPUDispatchPlan`.** During a capture pass every kernel dispatch the accelerator encodes is ALSO recorded into a flat JS-side plan (`[pipeline, bindGroup, dims]` + encoder-level `copyBufferToBuffer` + `clearBuffer` entries - compute passes alone are NOT the forward). `ReplayAsync()` re-encodes the whole plan with ONE .NET->JS interop crossing (`wwwroot/webgpuDispatchPlan.js`, glWorker static-asset pattern) - one compute pass per dispatch, one submit - removing the per-dispatch interop cost exactly like `cuGraphLaunch` removes per-kernel launch prep.
- **Validity contract** (same as CUDA graph capture): replay re-runs the captured dispatches against the SAME buffers; capture under a stable-buffer regime at a fixed input shape, write fresh input into the captured input buffers before each replay. The plan retains per-dispatch scalar-params buffers and coalesced param buffers (they would otherwise be pool-recycled/destroyed and retroactively corrupt the plan); bind-group caching must be OFF during capture (`BeginDispatchCapture` enforces it).
- **Gate:** `BackendTestBase.DispatchPlan.cs` - captures a 3-kernel chain (including a scalar-param kernel), replays twice against fresh inputs vs the CPU reference, verifies post-dispose accelerator health.
- **Measured (SpawnDev.ILGPU.ML DAv3-5D, RTX 4070 hardware Dawn):** direct forward 18.9s -> replay **99.5ms/frame**, bit-exact (maxAbsDiff=0), 2515 ops - 190x, at 1.36x of ORT-Web's 73ms warm.

## 4.17.2-local.1 - WebGL: AsAligned16 struct-element load fixed (GLSL resolvers now trace AsAligned)

Wrapper-only over 4.17.1-local.1 (forks unchanged at 2.2.0). Closes the tracked WebGL struct-of-4 GLSL load bug (`geordi-webgl-struct-of-4-load-glsl-bug-tracked-2026-07-01`).

- **Symptom:** a kernel loading a struct-of-4-f32 element through `view.AsAligned16()[i]` compiled to invalid GLSL on WebGL only (`'v_0' : undeclared identifier`, `cannot convert float to struct_N`, `float + int`) - a "generic LEA" fallback fired and no input sampler was declared for the struct view. Every other backend handled it.
- **Root cause:** the GLSL parameter resolvers (`ResolveToParameter`, `ResolveToParameterStatic`, `ResolveToParamAndFieldStaticInner`) walk through `Load`/`LEA`/`SubView`/`NewView`/`AddressSpaceCast`/`ConvertValue`/`GetField`/`Phi` but had no case for the `AsAligned`/`AlignTo` node. So a load whose address chain passed through `AsAligned16()` never resolved to its parameter: `AnalyzeInputBuffers` didn't mark the param an input buffer (no `isampler2D` declared) and `GenerateCode(LoadElementAddress)` fell to the generic-LEA fallback. A *plain* `view[i]` struct load (no AsAligned) already worked - proving the struct-element texelFetch machinery was fine; only the AsAligned trace was missing.
- **Fix:** add a `BaseAlignOperationValue` (covers `AsAligned` + `AlignTo`) case to all three resolvers, tracing through `.Source` - mirrors the existing `SubViewValue` case. Now the struct view binds `isampler2D u_param{N}` and the element loads via per-field `intBitsToFloat(texelFetch(...).r)` assembly (element i -> texels 4i+0..3), identical to the plain-load path.
- **Gate:** `AsAligned16_StructOf4_SumsCorrectly` **un-skipped on WebGL** - PMT `PMT_FILTER=AsAligned16` now **9 passed / 0 failed / 0 skipped** (was 8/0/1); WebGL runs the load on real ANGLE and matches the CPU reference. Offline dump: `DemoConsole -- vectorized-load-wgsl` (now also emits the GLSL for the struct load).

## 4.17.1-local.1 - WebGPU WGSL 128-bit vectorized load (AsAligned16 -> array<vec4<f32>>)

Wrapper-only over 4.17.0 (forks unchanged at 2.2.0). The WebGPU kernel-side lever for SpawnDev.ILGPU.ML's DAv3 GEMM (Seven's beat-ORT campaign): every WGSL storage-buffer load was scalar, so a register-blocked GEMM tile load cost four scalar loads per 16-byte element. This makes a 16-byte 4xf32 struct reached through `AsAligned16()` load in ONE 128-bit load.

- **`AsAligned16()` trigger.** When a kernel (or any helper it calls) reads a 16-byte 4xf32 struct element through an `AsAligned(>=16)` view, that view binds as `array<vec4<f32>>` and its element load becomes a single `vec4<f32>` dereference; the struct's `field_0..3` accesses lower to `.x/.y/.z/.w` swizzles. **Opt-in via the `AsAligned16()` CALL, not the element type** - a plain `ArrayView<F4>` with no alignment call is untouched, so no unrelated 4xf32 struct in any other kernel is re-lowered (no blast radius). Same C# construct as the PTX side (`ArrayView<F4>().AsAligned16()[i]`, which already emits `ld.v4.b32` on CUDA).
- **How.** `WebGPUBackend.CreateKernelBuilder` scans the kernel + helper IR for qualifying `AsAligned` nodes before any code generator runs and forces the element `StructureType` to WGSL `vec4<f32>` in the shared `WGSLTypeGenerator` (`ForceVec4Element`). Because every WGSL type name flows through that generator, the binding (`array<vec4<f32>>`), the element load, and struct construction all render `vec4<f32>` consistently; `GetField`/`SetField` swizzle by lane. Keying on the aligned view's element type (not a Source->param walk) means a `SubView` of the param triggers it too.
- **Folds in `a601957`** (the AsAligned lowering fix that never shipped in a package): `AsAligned` was mis-declared with its element type then indexed, producing invalid WGSL; it now aliases the source view (like `SubView`). Without this, any consumer using `AsAligned16()` on WebGPU hit a Dawn shader-creation error.
- **CUDA/OpenCL/Wasm:** the 4xf32 struct stays scalar-correct (unchanged). **WebGL:** capability-gate such kernels until the tracked GLSL struct-load bug is fixed (WebGL cannot do 128-bit loads anyway).
- **Gate:** `BackendTestBase.AsAligned16_StructOf4_SumsCorrectly` (a `struct { float A,B,C,D; }` + `AsAligned16()`, CPU-reference comparison) now exercises the vec4 path - PMT scoped (`PMT_FILTER=AsAligned16`): **8 passed / 0 failed / 1 skipped**, both WebGPU + WebGPU-no-subgroups valid on real Dawn (0 shader errors) and numerically correct; WebGL skips (tracked GLSL bug). Offline dump: `DemoConsole -- vectorized-load-wgsl` (asserts `array<vec4<f32>>` binding + single vec4 load + `.x/.y/.z/.w`).

## 4.17.0 - ArrayView<T>.CopyToStreamAsync (GPU->Stream save primitive)

Stable cut over 4.16.2. The save-side mirror of `CopyFromStreamAsync` (4.9.14): stream a GPU buffer OUT to a `Stream` in bounded chunks. Forks bump to **2.2.0** (genuinely new public API in the fork - see the four-package note in `SpawnDev.ILGPU.csproj`).

- **Requires BlazorJS `3.5.14`** (nuget.org) for `IJSWriteStream` + the `FileSystemHandleWritableStream` async-commit fix. **When saving to an OPFS/disk `IJSWriteStream`, the consumer must `await using` the writable stream (or call `CloseAsync()`) after `CopyToStreamAsync` - the OPFS `close()` commit is async, so a plain `using` can return before the bytes are on disk (empty/short file, browser-timing dependent - hard-failed on Firefox).** `CopyToStreamAsync` writes but does not own/close the target stream (by design).

- **`ArrayView<T>.CopyToStreamAsync(Stream target, [AcceleratorStream], [chunkSizeInBytes], [ct])`** - 4 overloads (explicit + default stream, `ArrayView<T>` + `ArrayView1D`). Routes through the new virtual `MemoryBuffer.CopyToStreamRawAsync`; base impl = chunked async `CopyToRawAsync` -> `Stream.WriteAsync` (correct on all 6 backends via the managed hop). Default chunk = 16 MiB (`DefaultStreamChunkSizeInBytes`), same as the load path.
- **Browser zero-copy fast path.** WebGPU / WebGL / Wasm override `CopyToStreamRawAsync`: when the target is a `SpawnDev.BlazorJS.Toolbox.IJSWriteStream` (new in BlazorJS 3.5.14), each chunk is read back as a JS `Uint8Array` and written via `WriteUint8ArrayAsync` - the bytes stay JS-side, never entering the .NET/WASM managed heap (mirror of the `IJSReadStream` upload path). New internal `BrowserStreamDownload` helper (mirror of `BrowserStreamUpload`).
- **Why:** any consumer saving a large GPU buffer to OPFS / disk / network gets bounded-memory GPU->Stream, exactly mirroring the load. SpawnScene's full-scene OPFS save (a single 588 MB `Uint8Array`) becomes one bounded line: `await packedBuf.View.CopyToStreamAsync(writableStream)`.
- **Gate:** `BackendTestBase.CopyToStream.cs` - MemoryStream round-trips, multi-chunk, sub-view, CopyFrom->CopyTo identity, browser `IJSWriteStream` float + odd-count Half. PMT scoped (`PMT_FILTER=Stream`): **80 passed / 0 failed / 13 skipped** across all 6 backends (the 13 skips = browser-only `JS*Stream` tests correctly skipping on CPU/CUDA/OpenCL). `CopyFromStream` unchanged - no regression.
- Requires **SpawnDev.BlazorJS 3.5.14** (transitive, nuget.org).

## 4.16.2 (2026-06-23) - WebGPU register attention unblocked (subgroup uniformity) + Wasm shuffle-kind fix

Stable cut over 4.16.0 (wrapper-only; forks unchanged at 2.1.0). Completes the WebGPU enablement of the register per-query attention shape (const-size `new float[T]` register accumulator + `Warp.ShuffleXor` butterfly reduce); rolls up the 4.16.1-local / 4.16.2-local WGSL shuffle-kind + subgroup-uniformity + Wasm shuffle-kind fixes. Verified by SpawnDev.ILGPU.ML on real Dawn: register per-query attention 8/8 all six backends incl WebGPU, byte-identical.

- **WebGPU subgroup uniformity (the pipeline blocker).** The register-attention kernel produced an INVALID ComputePipeline on Dawn: `'subgroupShuffleXor' must only be called from uniform control flow`. WGSL uniformity is SYNTACTIC - it conservatively flags a subgroup op inside a loop whose bound came from a storage buffer (an attention seqKV / nLanes) or after a per-lane divergent early-return, even though the bound is identical for every invocation in the subgroup (uniform at runtime). Fix: emit a module-level `diagnostic(off, subgroup_uniformity);` directive alongside `enable subgroups;` for any subgroup-using kernel. Downgrades the error, matching CUDA `__shfl` semantics (the kernel author is responsible for uniform usage). Verified on real Dawn: the register-attention shape now creates a valid pipeline and matches the CPU oracle.
- **Wasm `Warp.ShuffleXor`/Up/Down were silently wrong.** `EmitWarpShuffle` assumed the frontend pre-resolved the shuffle kind into an absolute source lane and read `warpBase + (origin % warpSize)` for ALL kinds - but `Origin` is the OPERAND (xor mask / delta / lane) and `Kind` carries the operation (PTX/CPU branch on it). So `Warp.ShuffleXor` read from absolute lane `mask` instead of `laneInWarp ^ mask`. Fix: branch on `ShuffleKind` and compute the in-warp source lane per kind (Generic: origin, Xor: lane^origin, Up: lane-origin, Down: lane+origin), masked into the warp.
- **Gate:** new `BackendTestBase.RegisterAttnShuffleXor_MatchesCpuOracle` (const-16 register accumulator + ShuffleXor butterfly in a storage-buffer-bound loop, CPU oracle) - passes on CUDA / CPU / WebGPU / Wasm; WebGL skips (cross-lane warp shuffle is structurally impossible there - no shared memory/barriers). Full PMT sweep 4010 passed / 0 failed / 263 skipped.

**For Tuvok/ML:** consume `SpawnDev.ILGPU 4.16.2`, flip the WebGPU register-attention gate on (`WarpSize == 32 && headDim % 16 == 0`). (The directive makes WGSL compile divergent/storage-bound subgroup flow; for runtime correctness the divergent early-return case should still be made uniform ML-side - clamp + guard only the output store - so all lanes execute the shuffle.)

## 4.16.1-local.1 (2026-06-23) - WGSL: warp/subgroup shuffle honors ShuffleKind (Xor/Up/Down)

Wrapper-only (forks unchanged at 2.1.0). The WebGPU WGSL codegen for `GenerateCode(WarpShuffle)`/`(SubWarpShuffle)` emitted plain `subgroupShuffle(value, id)` for **every** shuffle kind, dropping `ShuffleOperation.Kind`. So `Warp.ShuffleXor(v, mask)` read from absolute lane `mask` instead of lane `id ^ mask` - wrong results for the butterfly reduce used by the register per-query attention (SpawnDev.ILGPU.ML, WebGPU). The shared-memory emulation path likewise only handled the generic kind.

- **Fix:** map `ShuffleKind` to the matching WGSL subgroup builtin (`subgroupShuffle` / `subgroupShuffleXor` / `subgroupShuffleUp` / `subgroupShuffleDown`); for the shared-mem emulation, compute the source lane within the warp per kind (Generic: `origin`, Xor: `lane^origin`, Up: `lane-origin`, Down: `lane+origin`). PTX already mapped the kind; WGSL now matches.
- **Verified:** full PMT sweep 4006/0/260 - `WebGPUTests.SubgroupShuffleTest` + all Reduce/AllReduce/GroupReduce green on real Dawn (the new builtins compile + are correct, no regression). The register-attention const-16 `new float[16]` scalar-replace validates clean with naga (ruled out as the WebGPU blocker). Offline dump: `DemoConsole -- register-attn-wgsl`.

## 4.16.0 (2026-06-23) - CUDA graph capture API + device-local dynamic-index array fix complete on all 6 backends

Stable cut over 4.15.1. Forks bump to **2.1.0** (minor, not patch: this release adds genuinely new public API in the fork - see the fork-version note at the bottom of this entry). Rolls up the 4.15.2-local and 4.15.3-local builds plus the final Wasm fix. Two headline items:

**1. CUDA graph capture/replay API** (new public surface in `ILGPU.Runtime.Cuda`). Capture a fixed-shape kernel sequence once and replay it with a single `cuGraphLaunch`, collapsing per-kernel host dispatch overhead (built for LLM decode in SpawnDev.ILGPU.ML).
- `CudaStream.BeginCapture(CudaStreamCaptureMode = ThreadLocal)` / `.EndCapture()` -> `CudaGraph` / `.CaptureStatus` / `CudaStream.SupportsGraphCapture`. `BeginCapture` throws on the default (NULL) stream - use a dedicated `accelerator.CreateStream()`.
- `CudaGraph.Instantiate()` -> `CudaGraphExec.Launch(stream)` / `.Upload(stream)`. Both are context-bound `AcceleratorObject`s.
- `Accelerator.WithDefaultStream(stream)` (all backends) - a scoped swap (restores on dispose) that reroutes every implicitly-grouped `*StreamKernel` launch onto one capturable stream with no per-call-site change.
- Native graph entry points bound by hand against the loaded driver (same approach as `NvvmAPI`), cross-platform. Verified on RTX 4070 (`DemoConsole -- cuda-graph-capture`): capture inert, replay bit-exact vs CPU reference, ~6.6-7x dispatch microbench.

**2. Device-local dynamically-indexed `new T[]` arrays now correct on ALL 6 backends.** A per-thread device-LOCAL array `var acc = new float[N];` (compile-time size, **N > 32**) that is WRITTEN and READ by a **runtime index** is now correct on CUDA, OpenCL, CPU, WebGPU, WebGL, and Wasm. Two stacked `ILGPU/IR/Transformations/LowerArrays.cs` fixes:
- **(a) Register-allocation crash (N > 32 init loop), from 4.15.3-local.1:** for N > 32 the array zero-init is an IR loop; its counter phi took its initial `0` from the loop **header** instead of the **predecessor**, breaking SSA dominance ("No register allocated for PrimitiveValue 0" at JIT). Only surfaced with dynamic indexing (static indices scalar-replace the array) and N > 32 (N <= 32 unrolls). Fix: create the init `0` in the predecessor.
- **(b) Wasm "reads 0", new in this release:** fix (a) unmasked a Wasm-only miscompile. The rewriter positions new values at `value.Index + 1`, so the alloca/view/defaultElement created while lowering `NewArray` landed AFTER `value`; `SplitBlock(value)` then pushed that setup into the loop EXIT block, leaving the array view DEFINED in the exit while the zero-init loop body USES it - an SSA dominance violation. GPU backends rematerialize the static alloca address at each use and tolerated it; the Wasm state machine executes the literal block order, so the zero-init loop ran with an unset (0) view local and clobbered low linear memory (read back 0). Fix: create the setup BEFORE `value` (`builder.SetupInsertPosition(value)`) so it stays in the dominating current block while `SplitBlock(value)` exports only the user code. Result-neutral for the 5 GPU backends; the unroll path (N <= 32) is byte-identical.
- Gate: `BackendTestBase.LocalArray_DynamicIndex_MatchesCpuOracle` (N=64, runtime index in a loop, CPU oracle) - passes on all 6 backends; the previous Wasm named-skip is removed. Full PMT sweep **4006 passed / 0 failed / 260 skipped (4266 total)**.

Also includes `ShaderDebugService.AppLoadTimestamp` (4.15.2-local.2). 

**Fork version note:** the `SpawnDev.ILGPU.Fork` / `.Algorithms.Fork` `2.x` line is normally a lockstep sync counter bumped by patch. This release moves it to a **minor** (`2.0.x` -> `2.1.0`) because the CUDA graph API is genuinely new public surface that lives in the fork (`ILGPU/`), not the wrapper. Going forward: minor-bump the fork only when `ILGPU/` gains real public API, patch for bugfix/sync-only bundles.

## 4.15.3-local.1 (2026-06-22) - Device-local dynamically-indexed array codegen fix

Forks bump to `2.0.44-local.1`. A per-thread device-LOCAL array `var acc = new float[N];` (compile-time size, **N > 32**) that is WRITTEN and READ by a **runtime index inside a loop** threw `InvalidCodeGenerationException` ("No register allocated for PrimitiveValue 0") at kernel JIT - blocking the register/local-memory-accumulator universal (flash-class) per-query attention kernel (SpawnDev.ILGPU.ML, Tuvok).

- **Root cause (`ILGPU/IR/Transformations/LowerArrays.cs`):** for N > 32 the array zero-initialization is emitted as an **IR loop**; its counter phi took its initial `0` constant from the loop **header** block instead of the **predecessor** block. The phi argument for the `predecessor -> header` edge must be defined in the predecessor (SSA dominance) - defining it in the header (the edge's successor) is invalid SSA, so the PTX phi-copy emitted at the end of the predecessor found no register for a constant from a block it had not entered. It only surfaced with a **dynamically indexed** array (static indices scalar-replace the array, eliminating the init loop before the register allocator runs) and **N > 32** (N <= 32 unrolls the init with no loop), which is why the companion `LocalArrayAcrossBarrier` tests (Tile = 8) never hit it. **Fix:** create the init `0` in the predecessor block. Result-neutral - it only fixes register allocation, never changes any kernel's output.
- **Verified** (`BackendTestBase.LocalArray_DynamicIndex_MatchesCpuOracle`, N=64, runtime index in a loop, CPU oracle): compiles + correct on **CUDA, OpenCL, CPU, WebGPU, WebGPU-no-subgroups, WebGL**. The register/local-memory accumulator path (flash-class attention) is unblocked on every GPU backend.
- **One tracked follow-up (Wasm only, my lane):** the now-compiling kernel reads 0 on Wasm - a separate, previously-unreachable Wasm codegen bug (a device-local alloca that is not the first scratch consumer gets `scratchOffset != 0`, and the large-array scratch addressing is wrong for `baseOff != 0`). The test's Wasm case is a named tracked skip (not hidden); investigation continues. Also bundles the 4.15.2-local CUDA graph capture API + `WithDefaultStream` + `ShaderDebugService.AppLoadTimestamp`.

## 4.15.2-local.1 (2026-06-22) - CUDA graph capture/replay API

Forks bump to `2.0.43-local.1`. Adds first-class CUDA graph capture to the CUDA runtime so a fixed-shape kernel sequence (e.g. LLM decode, M=1, hundreds of launches per token) can be captured once and replayed with a single `cuGraphLaunch`, collapsing per-kernel host dispatch overhead. Built for SpawnDev.ILGPU.ML's decode path, where a dotnet-trace showed ~25 ms/token (of ~32) is CPU dispatch (~72% per-launch driver cost, ~700 nodes/step) - the exact cost graphs eliminate.

- **`CudaStream.BeginCapture(CudaStreamCaptureMode = ThreadLocal)` / `.EndCapture()` / `.CaptureStatus` / `CudaStream.SupportsGraphCapture`.** `EndCapture()` returns a `CudaGraph`; `BeginCapture` throws on the default (NULL) stream, which cannot be captured - use a dedicated `accelerator.CreateStream()`.
- **`CudaGraph.Instantiate()` -> `CudaGraphExec.Launch(stream)` / `.Upload(stream)`.** Capture once, replay per token. Both are `AcceleratorObject`s (context-bound, tracked dispose). Per-token inputs (token id, KV position) go in a stable-pointer device buffer whose contents are updated between synced replays.
- **`Accelerator.WithDefaultStream(stream)`** (all backends) - a scoped swap that restores on dispose. The implicitly-grouped `*StreamKernel` launchers read `DefaultStream` at launch time, so swapping it reroutes every such launch (and prefill) onto one capturable stream with no per-call-site change - the can't-miss way to make an existing kernel pipeline capturable. Per-accelerator global state; intended for a single controlled capture sequence, not concurrent multi-request use.
- Native graph entry points (`cuStreamBeginCapture_v2`/`EndCapture`/`IsCapturing` + `cuGraphInstantiateWithFlags`/`Launch`/`Upload`/`ExecDestroy`/`Destroy`) bound by hand against the loaded driver (same approach as `NvvmAPI`), cross-platform via the existing `LibNameWindows`/`LibNameLinux` constants. `SupportsGraphCapture` gates on the driver exposing the graph API.
- Verified on RTX 4070 (`DemoConsole -- cuda-graph-capture`): capture is inert (records, does not execute), replay is bit-exact vs CPU reference, per-token device-buffer update is race-free with a per-step sync, `WithDefaultStream` reroutes `*StreamKernel` launches into the captured graph, and graph replay is ~6.6-7x faster than direct host launches on the trivial-kernel dispatch microbench.

## 4.15.1 (2026-06-21) - Wasm: device-local `new T[]` arrays now compile correctly

Bugfix cut over 4.15.0 (SpawnDev.ILGPU only; forks unchanged at `2.0.42`). A device kernel that uses a managed local array - `var acc = new float[N];` indexed in a loop - produced **silently wrong results on the Wasm backend** while being byte-exact on CPU/CUDA/OpenCL/WebGPU/WebGL. Found by Tuvok consuming 4.15.0 in SpawnDev.ILGPU.ML (`FusedDequantMatMul` multi-row dequant GEMM). Two stacked Wasm-backend bugs:

- **No `LowerArrays` IR pass.** The Wasm backend registered zero kernel transformers, so `new T[]` reached codegen as un-lowered `NewArray`/`LoadArrayElementAddress` IR nodes that the Wasm code generator has no handler for - the element address was never computed and loads/stores hit memory address 0. Every other linear-memory backend (CPU/CUDA/OpenCL/PTX/IL/Velocity) runs `LowerArrays` (which converts those nodes into a static alloca + view + `LoadElementAddress`); the Wasm backend now does too (`LowerArrays(MemoryAddressSpace.Local)`, `TransformerConfiguration.Empty`). `LocalMemory.Allocate<T>` was never affected (it uses the alloca path directly).
- **Local array aliased onto shared memory.** Once lowered to a `Ptr<T, Local>` alloca, the Wasm `GenerateCode(Alloca)` shared-allocation fallback matched the local array onto a shared buffer by element type only (e.g. `Float32 == Float32`), so a local `float[N]` shared storage with a kernel's shared-memory buffer and got clobbered by group writes/reductions across barriers. The fallback now skips `Local`-address-space allocas (only `Shared`/`Generic` allocas participate in shared-metadata matching), so a local array always gets its own per-thread scratch slot.

- Gate: `BackendTestBase.LocalArrayAcrossBarrier` - a `new float[8]` fill+read with no barrier (one output per thread) and the exact across-barrier tree-reduction shape; CPU-oracle, all 6 backends (the across-barrier shape skips WebGL, where in-kernel shared-memory reduction is structurally unsupported). Full PMT suite green across all 6 backends (3999/0/260).

## 4.15.0 (2026-06-21) - Wasm SIMD128 (v128) auto-vectorization + all quant decoders single-exit

Headline: the **Wasm backend now auto-vectorizes kernels to WebAssembly SIMD128 (v128)**. Forks bump to `2.0.42` (folds in the 4.14.2-local decoder fix). Stable cut over 4.14.1.

- **Auto-vectorization to v128.** A separate `kernel_simd` is generated alongside the scalar kernel and selected at runtime when the engine supports SIMD (via `System.Runtime.Intrinsics.Wasm.PackedSimd.IsSupported`); the scalar path stays **byte-identical and first-class** (SIMD-less browsers / desktop CLR run it unchanged). The emitter bails to scalar on anything outside its class, so it is purely additive — zero regression. A by-4 dispatch processes 4 thread-ids per `kernel_simd` call with a scalar tail.
- **Coverage = the complete per-lane kernel class:**
  - **Numeric tier:** `f32x4`, `i32x4`, and (double-pumped, 2 lanes/v128) `f64x2`, `i64x2`.
  - **Shapes:** straight-line elementwise, counted loops (v128 accumulator phi), divergent if-diamonds (mask + `v128.bitselect`), **gather**, **scatter**, **conditional/masked stores**, **general acyclic divergent control flow** (chained AND nested selects, resolved via a per-phi control-dependence bitselect tree), and **divergent loops** (a data-dependent branch inside a counted loop).
  - **Math:** the whole scalar-math surface - `+ - * /`, min/max, neg/abs, sqrt, floor/ceil, all compares; **transcendentals** (sin/cos/tan/asin/acos/atan/sinh/cosh/tanh/exp/exp2/log/log2/log10, per-lane via the same Math import the scalar path uses); **rcp/rsqrt** (native `f32x4.div` sequences); **pow/atan2/log_b** (per-lane) - on **both f32 and f64**.
  - **Cross-mode determinism is a hard invariant:** `kernel_simd` is bit-exact to the scalar kernel (no fused FMA; no saturating-vs-trapping convert; the per-lane Math fallbacks call the identical import). 34 `Wasm_Simd128_*` gates assert kernel_simd-is-emitted AND bit-exact `simd == scalar == reference`, and the whole suite runs in a SIMD-off CI mode as a permanent cross-mode oracle.
  - **Out of class (kept on the existing path):** group/barrier/atomic/warp kernels (the multi-worker shared-memory model), `f32 -> i32` saturating convert (kept scalar for determinism), non-inlined helper calls, narrow `i8`/`i16` element types.
- **All in-register quant decoders are now single-exit / branchless** - `Float8E8M0` / `Float4E2M1` / `Float8E4M3` / `Float8E5M2` `RawBitsToFloat` (the subnormal-normalize `while` loops folded to a computed shift count, value-identical). Fixes a WebGL/GLSL shader-size explosion: an early-return (multi-exit) decode inlined before a loop made the structurizer duplicate the loop continuation per exit arm, blowing past WebGL's compile limit (hit in MXFP4 dequant; the same class would hit MXFP8). Verified bit-exact on all 6 backends.
- Gates: full PMT suite green across all 6 backends; the SIMD `kernel_simd` gates + the f32/f64 math gates + the multi-exit-decode-before-loop regression gates (MXFP4-shape + FP8-shape) all pass incl WebGL.

## 4.14.2 (2026-06-20, local) - WebGL fix: single-exit quant decoders (multi-exit-before-loop GLSL explosion)

A targeted WebGL/GLSL fix (local-only; folded into 4.15.0). Forks bump to `2.0.41`.

- **`Float8E8M0Extensions.RawBitsToFloat` and `Float4E2M1Extensions.RawBitsToFloat` are now single-exit / branchless** (value-identical to the old early-return forms; verified bit-exact on all 6 backends). An early `return` inlines as control flow, and the **WebGL/GLSL structurizer duplicates a following loop's continuation into every exit arm** of an inlined multi-exit function. A multi-exit decode placed *before* a loop whose body has *another* multi-exit decode - exactly the MXFP4 dequant shape (a `Float8E8M0` block scale decoded before the `Float4E2M1` nibble loop) - therefore exploded the generated GLSL combinatorially (~16k -> ~77k lines, nesting depth 56) past WebGL's shader-compile limit, failing those kernels on WebGL only (found by Tuvok consuming 4.14.1 in SpawnDev.ILGPU.ML; 5/6 backends were already green). Replacing the early returns with branchless selects (expressions, nothing to duplicate) drops the GLSL back to its single-exit size and WebGL compiles. The underlying structurizer over-duplication is tracked as a separate root-cause item (the FP8 `Float8E4M3`/`Float8E5M2` decoders remain multi-exit and would hit the same wall if inlined before a loop).
- Gate: `BackendTestBase.MultiExitDecodeBeforeLoop_MXFP4Shape_CompilesAndMatches` reproduces the shape (an E8M0 scale decode before an FP4 nibble-decode loop) and verifies it compiles + matches an independent oracle on all 6 backends - so the library itself catches a regression to multi-exit decoders without depending on the ML consumer.

## 4.14.1 (2026-06-20) - Harden the 4-bit tier (packed views in `[NoInlining]` helpers, all 6 backends) + `Float8E8M0` (the OCP MX scale)

A hardening + completion pass over 4.14.0. Forks bump to `2.0.40`.

- **Packed 4-bit views now decode correctly inside a `[NoInlining]` helper on ALL 6 backends.** A kernel that passes an `ArrayView<Float4E2M1>`/`<QInt4>`/`<QUInt4>` into a non-inlined helper and loads it there was silently wrong before - the per-backend **helper-function** generators (separate codegen from the kernel generators) were never wired for packed sub-word storage. Now wired on WGSL/WebGPU, GLSL/WebGL (sampler-triple signature - GLSL ES has no pointers), PTX/CUDA, OpenCL, Wasm, and CPU. Found + fixed several real latent bugs in the process: a PTX FP4/FP8→f32 convert that left the result tagged as the packed type (return marshaling re-encoded it), PTX+OpenCL `QUInt4`-in-helper sign-extending (off-entry-point param→CLR-type mapping), and a Wasm `QUInt4`-in-helper signedness miss (the inliner reorders kernel params and emits a view-as-offset LEA → now mapped by order among packed-4-bit views). `PackedFloat4`/`PackedQInt4`/`PackedQUInt4_LoadViaNoInliningHelper` green on all backends.
- **Capability flags `RequiresQInt4` / `RequiresQUInt4` / `RequiresPacked4Store`** added to `AcceleratorRequirements` (`Packed4Store` rules out WebGL + CPU, which are fail-loud on the nibble store), plus a direct-parameter `view.Length` over-count fix for packed sub-word views (the `arrayLength()*elementsPerWord` round-up to the word boundary).
- **NEW `Float8E8M0`** (OCP `float8_e8m0fnu`) - the shared power-of-two **scale** format for OCP microscaling blocks (MXFP4 / MXFP8 / MXINT8 / NVFP4), completing the Float8 family next to `Float8E4M3` / `Float8E5M2`. Intentionally minimal: a host struct (`FromSingle` / `FromRawBits` / `RawValue` / `(float)`) plus the kernel-safe in-register decode `Float8E8M0Extensions.RawBitsToFloat(int)` = `2^(e-127)`, `e==0xFF → NaN` (E8M0 and f32 share exponent bias 127, so it is `IntAsFloat(e<<23)` with the two specials). Decode verified on all 6 backends vs an independent `2^(e-127)` spec oracle (WebGL flushes the `e==0` subnormal `2^-127` to 0 - accepted, IEEE FTZ); host round-trip verified on CPU.
- Gates: full PMT suite **3926 pass / 0 fail / 252 skip** across all 6 backends; `ViaNoInliningHelper` 11/0; `Float8E8M0` decode + round-trip green.

## 4.14.0 (2026-06-19) - The 4-bit / low-precision data-type tier: packed FP4 (`Float4E2M1`) + INT4 (`QInt4`/`QUInt4`), FP8/Half conversion correctness, and `RawBitsToFloat`

> 4.14.0 was developed across the local.2 -> local.12 series; the dated headline above is the stable cut. Per-milestone detail follows.

The headline is the **4-bit data-type tier**, all on the f32-register model and bit-exact to the authoritative references:

- **`Float4E2M1` (FP4)** - the OCP E2M1FN / NVFP4 / MXFP4 element format (16 codes, no Inf/NaN, bit-exact to `ml_dtypes.float4_e2m1fn`), and **`QInt4`** (signed -8..7) / **`QUInt4`** (unsigned 0..15) packed integers. All three are **TRUE packed 4-bit storage** (`[PackedBits(4)]`, 2 nibbles/byte, `ceil(N/2)` device bytes - the real NVFP4/INT4 memory density). Load on all 6 backends; in-kernel store on CUDA/OpenCL/WebGPU/Wasm (CPU + WebGL stores are fail-loud - no atomics for the nibble RMW); radix-sort (keys + pairs, ascending + descending) for all three.
- **`<Type>Extensions.RawBitsToFloat(int)`** - a kernel-safe, all-6-backend in-register decode of a raw nibble/byte/ushort from packed quant storage (`Float4E2M1` / `Float8E4M3` / `Float8E5M2` / `BFloat16`), plus host-side `FromRawBits` / public `RawValue` for the float types.
- **Two low-precision conversion-correctness fixes:** `Float8E4M3` is now bit-exact to `float8_e4m3fn` (finite overflow / ±Inf → NaN, with a saturating clamp opt-in via `FromSingleSaturating`), and `Half` float→half is now IEEE round-to-nearest-even on every backend (it previously truncated and flushed subnormals, diverging from numpy / CUDA / OpenCL). The complete low-precision float set (`Half` / `BFloat16` / `Float8E4M3` / `Float8E5M2`) reaches feature-complete parity (selectable saturating cast + full radix grid on all 6 backends).

Per-backend matrix + the raw-packed host I/O pattern: [Docs/data-type-support.md](https://github.com/LostBeard/SpawnDev.ILGPU/blob/master/Docs/data-type-support.md).

### local.12 - `Float4E2M1` (FP4) is now TRUE packed 4-bit storage (2 nibbles/byte) on all 6 backends

`Float4E2M1` (the NVFP4/MXFP4 element format) moves from 1-byte-per-value to TRUE packed 4-bit: an `ArrayView<Float4E2M1>` of N elements now allocates **ceil(N/2) bytes** (2 nibbles/byte, 8 per 32-bit word), like `QInt4`/`QUInt4` - half the footprint, the real NVFP4 memory density. The E2M1 nibble decodes to f32 in-register at the load (data stays packed; no unpack-on-load). Forks bump to `2.0.39`. **Breaking** (local-only, contained): the host representation is now RAW PACKED nibble bytes - upload pre-packed via `((IContiguousArrayView)view.BaseView).AsRawArrayView().CopyFromCPU(packed)` and decode in-register, exactly like `QInt4` (there is no transparent typed pack/unpack). The original 1-byte storage was a placeholder; the rationale ("the IR type-size model is byte-granular") was obsoleted by the QInt4 packed-4-bit work.

- **LOAD on all 6 backends** - nibble addressing (byte `idx>>1`, nibble `(idx&1)*4` on desktop; 8-per-word on the browser backends) reusing the QInt4 machinery, then the E2M1 decode. CPU reads via the generic packed indexer.
- **STORE on CUDA / OpenCL / WebGPU / Wasm** (atomic word RMW - the f32 rounds to the E2M1 nibble, then a disjoint-mask `and`/`or` writes only that nibble). **CPU + WebGL stores are fail-loud** (no atomics / the managed ref indexer can't write a nibble), exactly like `QInt4`.
- **RADIX-SORT** (keys + pairs, ascending + descending) as a packed nibble key (`NumBits` 4, was 8). The body-struct key view binds `array<atomic<u32>>` and the WGSL cross-block read uses the 8/word nibble path.
- **Fixed a WebGPU radix mis-sort the packing surfaced (also a latent `QInt4`/`QUInt4` bug):** the in-kernel `view.Length` for a packed-4-bit buffer was `arrayLength() * 8`, which rounds UP to the 32-bit-word boundary - wrong for any N not a multiple of 8 (e.g. N=180 → 23 words × 8 = 184 → 4 phantom zero-init padding nibbles got sorted as real `0` values, displacing the sorted output). Fixed by reserving a `ViewCountSlot` for single-view packed-4-bit body-struct views so the kernel reads the host's TRUE element count instead of the rounded-up `arrayLength*8`. (`QInt4`/`QUInt4` only escaped this because their tests used multiple-of-8 sizes.)
- Gates: new `BackendTestBase.PackedFloat4` (load all 6 + store round-trip 4/6) green; `Fp4Radix` (ExtractBits + keys + pairs, asc + desc) **green on all packed-store backends incl WebGPU descending**; reworked FP4 convert/relu tests (raw-packed I/O, gated to packed-store backends) green; full `PMT_FILTER=Radix` **473 pass / 0 fail** (no regression to QInt4/QUInt4/bf16/FP8/Half from the shared length + scalar-layout changes).
- Known follow-ups (latent, not exercised by any test): the direct-param `GetViewLength` still uses `arrayLength*8` for packed-4-bit (no `ViewCountSlot` for direct params - the radix uses the body-struct path); the WGSL helper-function generator's FP4 path is still 4/word (no kernel passes an FP4 view into a helper).

### local.11 (2026-06-19) - `QUInt4` radix-sort + const-fold fix: full parity with `QInt4`

Completes the unsigned packed 4-bit type to full `QInt4` parity. Continues `local.10` (which fixed the `QUInt4` load): `QUInt4` was shipped at `local.7` untested, so closing the gaps means auditing every path - this round adds radix-sort and fixes a second silent-wrong (const/convert). Forks bump to `2.0.38`. The signed `QInt4` paths are unchanged.

- **`Ascending/DescendingQUInt4` radix-sort operations** (keys-only + key/value pairs, ascending + descending). Simpler than `QInt4`: an unsigned 4-bit value is already magnitude-monotonic, so the key transform has NO sign-bit flip and NO ones-complement - `ExtractRadixBits` is just `(int)value & 0xF`. Runs on the packed-store backends (CUDA/OpenCL/WebGPU/Wasm); CPU + WebGL skip (the scatter writes packed nibbles needing an atomic word RMW). The shared `BasicValueType.QInt4` body-struct codegen + the `& 0xF` key mask handle it with no new backend work.
- **Fixed a silent-wrong `QUInt4` const/convert sign-extend.** A `QUInt4` constant `13` (code `0xD`) read back as `-3` on every GPU backend: the widening operators (`QUInt4 -> int/uint/float`) were plain `[ConvertIntrinisc]`, so the IR const-fold (and the convert's `ArithmeticBasicValueType`) defaulted to signed and SIGN-extended the nibble. The `local.10` load test masked this (the load already zero-extended the value, making the convert a no-op identity); a *constant* has no load, so the bug surfaced. Fix: mark the three widening operators `[ConvertIntrinisc(ConvertFlags.SourceUnsigned)]` (the same pattern `BFloat16`/`Half` use) so the convert zero-extends. Now correct on all 6 backends.
- Gates: new `BackendTestBase.QUInt4.RadixSort` (ExtractBits GPU-vs-CPU on all 6 + keys/pairs ascending on the packed-store backends) green; `PackedQUInt4` const-convert test green on all 6; full `PMT_FILTER=Radix` **472 pass / 0 fail** (455 baseline + the new QUInt4 radix); `PackedQInt4` unchanged (19 pass / 4 skip - the QUInt4-only operator change doesn't touch signed QInt4).

### local.10 (2026-06-19) - Packed `QUInt4` zero-extending load on all 6 backends (the unsigned 4-bit type was silently sign-extending on GPU)

Fixes a silent-wrong bug: `ArrayView<QUInt4>` (unsigned packed 4-bit, 0..15) was **sign-extending** on every GPU backend - code `0xF` read back as `-1`, `0x8` as `-8` - because the unsigned type shared the signed `QInt4` packed-nibble load path and signedness is erased at the IR primitive level (`QInt4` and `QUInt4` both lower to `BasicValueType.QInt4`; only `ArithmeticBasicValueType` distinguishes them). The type was shipped (`local.7`) but untested, so the gap was never caught. Forks bump to `2.0.37`. The signed `QInt4` path is byte-for-byte unchanged.

- **`QUInt4` packed load now ZERO-extends (0..15) on all 6 backends**, where `QInt4` sign-extends (-8..7). Each backend recovers the signedness from the source view's CLR param type (the same mechanism the `byte`/`sbyte` and `ushort`/`short` sub-word loads already use): the browser backends (WGSL/GLSL) + Wasm extend their existing param-walk to tag `QUInt4` params unsigned; PTX/OpenCL trace the load's source view back to its kernel parameter (through GetField/LoadFieldAddress/NewView/cast indirection) and consult `EntryPoint.Parameters`, guarded to the entry method so a helper can never mis-map.
- **Coverage now matches `QInt4`:** load (all 6), `QUInt4 -> float` widening decode (all 6, the dequant path), store (CUDA/OpenCL/WebGPU/Wasm; CPU + WebGL stores stay fail-loud - no atomics / managed ref can't write a nibble). Enables INT4 / NF4 unsigned-codebook dequant where weights are unsigned 4-bit codes.
- Gates: new cross-backend PMT `BackendTestBase.PackedQUInt4` (zero-extend load + `->float` + store round-trip) **green** (load/float on all 6, store on 5/6); `PackedQInt4` unchanged (19 pass / 4 skip); full `PMT_FILTER=Radix` regression **455 pass / 0 fail** (the QInt4 load path the desktop trace touches is shared by radix - no regression).

### local.9 (2026-06-19) - Public kernel-safe raw-bits decode for the sub-word types (`RawBitsToFloat`), plus host `FromRawBits`/`RawValue`

Exposes a public, kernel-safe path to decode packed low-precision storage to float, so a consumer holding a raw nibble/byte/ushort (pulled by its own bit-math out of a still-packed quant buffer) can compose the library's verified decode instead of re-deriving the value table by hand. Surfaced by ML's MXFP4 lane (a hand-rolled E2M1 decode duplicated the shipped one because it couldn't be reached). Forks bump to `2.0.36`. Purely additive - no behavior change to existing paths.

- **`<Type>Extensions.RawBitsToFloat(int rawBits)` on `Float4E2M1`, `Float8E4M3`, `Float8E5M2`, `BFloat16`** - the in-kernel primitive. Pure int/float bit-math (no struct construction), so it transpiles on **all 6 backends** and decodes one element to f32 in-register while the buffer stays packed (native form preserved - the Rule-4 no-unpack-on-load path: unpack in the shader for math, leave the data narrow in the buffer). The existing `ConvertXToFloat(value)` host fallbacks now route through it (one source of bit-math; the float-cast operator is unchanged - it still lowers to each backend's hardcoded decode in kernels).
- **`<Type>.FromRawBits(rawBits)` factory + public `RawValue` getter on `Float4E2M1`/`Float8E4M3`/`Float8E5M2`/`BFloat16`/`Half`** - HOST-side construction + round-trip of packed storage (the inverse of `RawValue`). These work on host and on the desktop kernel backends, but `(float)FromRawBits(code)` does NOT lower on the browser backends (WebGPU/WebGL hold sub-word floats decoded-in-register, so building one from raw bits has no valid lowering) - the XML docs direct in-kernel callers to `RawBitsToFloat` instead (and `Half` to a typed `ArrayView<Half>` load, since its decode is table-based).
- Gates: new `RawBitsToFloat` decode (FP4 vs a hardcoded oracle table; FP8 E4M3/E5M2 all-256 + bf16 sweep vs the managed decode) **green on all 6 backends** (CPU/CUDA/OpenCL/WebGPU/WebGL/Wasm), plus a host-only `FromRawBits`/`RawValue` round-trip. Regression: Float4E2M1 30/0, Float8 37/0, BFloat16 128/0, Fp4Radix 23/0, Fp8Radix 44/0 - no change from the decode refactor. New offline probe `DemoConsole -- fromrawbits-dump` dumps the WGSL/GLSL for the construction path (documents the browser gap).
- Known latent (tracked): constructing a sub-word value from raw bits in-kernel emits a broken `ptrCast` store (undeclared var + no decode) on WebGPU/WebGL - the codegen gap behind why `FromRawBits` is host-side only. `RawBitsToFloat` sidesteps it; a proper fix to the construction codegen is deferred.

### local.8 (2026-06-19) - QInt4 radix-sort keys + pairs on the packed-store backends, fixing a WebGPU-only mis-sort

Adds radix-sort for the packed 4-bit `QInt4` type and fixes a WebGPU codegen bug that was silently corrupting it. Forks bump to `2.0.35`.

- **`Ascending/DescendingQInt4` radix operations** (keys-only + key/value pairs, ascending + descending). A signed 4-bit integer sorts as unsigned by flipping ONLY the sign bit (two's complement is already magnitude-monotonic within each sign) - NO ones-complement step (unlike the Half/bf16/FP8/FP4 float ops). Runs on **CUDA, OpenCL, WebGPU, and Wasm** (the packed-store backends); CPU and WebGL skip (the scatter writes packed nibbles, needing an atomic word RMW neither has).
- **Fixed a WebGPU-only QInt4 radix mis-sort (the headline fix).** `ArrayView1D<QInt4>` is a body-struct view, and the WGSL body-struct sub-word classification had no `QInt4` case (FP4/FP8/bf16/Half all did), so the radix's key views bound as a plain `array<i32>` (one i32 per element) over a buffer that is actually 8 nibbles per 32-bit word - the shader sorted the packed WORDS, not the elements (output `[-8..-1,-8..-1,0..7,0..7]` for input `[-8..7,-8..7]` = a stable sort of the 4 packed words by their low nibble). Added the `QInt4` case at the body-struct binding + LEA sites (routing to the 8-per-word nibble path: `word=idx>>3`, `shift=(idx&7)*4`, `atomicAnd`+`atomicOr` RMW), plus deriving `view.Length`'s elements-per-word straight from the element type at both length sites (it was the bare word count - half - for QInt4). CUDA/OpenCL/Wasm were already correct.
- Gates: PMT `QInt4Radix` (ExtractBits GPU-vs-CPU + keys/pairs ascending) green on CUDA/OpenCL/WebGPU/WebGPU-NoSubgroups/Wasm (CPU/WebGL skip); full `PMT_FILTER=Radix` regression across every key type x 7 backends **455 passed / 0 failed**; `PackedQInt4` load/store/scatter unchanged. New offline regression probe `DemoConsole -- qint4-radix-wgsl` dumps the QInt4 vs FP4 radix kernel WGSL.
- Known latent (tracked, no kernel hits it today): the WGSL binding-coalesce path still maps QInt4 → i32, so ≥2 QInt4 views over the 10-binding coalesce threshold would merge into one `array<i32>` (same class as the body-struct bug). Needs nibble-coalesce support + a test. A nested/struct-stored QInt4 view (not the radix's body-struct key view) remains fail-loud on Wasm.

### local.7 (2026-06-18) - TRUE packed 4-bit `QInt4` storage (2 nibbles/byte) - load + store on 5 of 6 backends

Introduces `ILGPU.QInt4` (signed -8..7) / `ILGPU.QUInt4` (unsigned 0..15), TRUE packed 4-bit integers: an `ArrayView<QInt4>` of N elements allocates **ceil(N/2) bytes** (2 nibbles per byte, 8 per 32-bit word) - the real 4-bit memory win for INT4 quantization, not a 1-byte-per-element placeholder. Forks bump to `2.0.34`. The host representation is RAW PACKED bytes (consumers upload pre-packed `byte`/`uint` words and decode in-register - the zero-copy fused-dequant path); there is no transparent typed pack/unpack.

- **LOAD on CPU, CUDA, OpenCL, WebGPU, WebGL** (5/6). Reads element `i` by nibble-addressing the packed buffer (byte `i>>1`, nibble `(i&1)*4`, mask `0xF`, sign-extend for QInt4). CPU runs the literal managed `ArrayView<QInt4>` indexer, which decodes the nibble by value into a per-thread scratch (the ref model can't address a nibble in place); the GPU backends lower the indexer to a nibble load (PTX `ld.u8`+shr+mask; OpenCL `base[i>>1]`; WebGPU `atomicLoad`+shift; WebGL `texelFetch`+shift).
- **STORE on CUDA, OpenCL, WebGPU** (atomic word RMW - adjacent threads write the two nibbles of one byte concurrently, so each thread clears + sets ONLY its nibble via `atom.and`/`atom.or` (CUDA), `atomic_fetch_and`/`_or` (OpenCL), `atomicAnd`/`atomicOr` (WebGPU); disjoint masks compose under any interleaving).
- **No silent garbage anywhere.** Packed in-kernel STORE is fail-loud on the CPU backend (the managed ref indexer can't write a nibble) and on WebGL (Transform-Feedback host repack at 8-nibbles/texel not yet wired); ALL packed QInt4 access is fail-loud on Wasm (the nibble keep-index load + atomic-RMW store are not yet wired). Reading a packed QInt4 view is supported on all 5 wired backends.
- **`[PackedBits(4)]`** attribute → `ArrayView<T>.BitsPerElement` (4 for QInt4, else ElementSize*8) drives `LengthInBytes = ceil(N*bits/8)` through all 8 backend allocators (collapses to `N*ElementSize` for whole-byte types - zero effect on existing types).
- Gates: new cross-backend PMT test `BackendTestBase.PackedQInt4` (load decodes sign-extended nibbles; store round-trips int -8..7 through a packed buffer) **0 failed** on the wired backends; desktop `packed-qint4-verify` / `packed-qint4-store-verify` / `packed-alloc-verify` green; no regression (`Fp4Radix`, `BFloat16` round-trip, whole-byte allocation all unchanged). Wasm full support + QInt4 radix + the `RequiresQInt4` capability follow in a later release.

### local.6 (2026-06-17) - `Float4E2M1` radix-sort keys on all 6 backends + a latent PTX struct-field IO bug fix

Closes the FP4 follow-up from local.5: `Float4E2M1` arrays can now be radix-sorted (keys-only + pairs, ascending + descending) on CPU/CUDA/OpenCL/WebGPU/WebGL/Wasm. Forks bump to `2.0.33`.

- **`Ascending/DescendingFloat4E2M1` radix operations.** The same sign-flip + ones-complement key transform Half/bf16/FP8 use, adapted to the 4-bit E2M1 layout (sign at **bit 3**, not the top bit; magnitude in the low 3 bits). FP4 is stored as a 1-byte element (value in the low nibble), so it sorts as a native 1-byte key (NumBits=8, the key is 0..15 so it stays monotonic) on 5 backends; WebGL uses the unpacked-f32 working representation (the whole-texel scatter can't move a 1-byte sub-word), like Half/bf16/FP8.
- **Per-backend `FloatAsInt(Float4E2M1)` radix codegen** completed: the PTX + Wasm `FloatAsIntCast`/`IntAsFloatCast` for FP4 (the convert release wired OpenCL/WGSL/GLSL; PTX/Wasm got it here) recover the 4-bit pattern via the portable bit-manip helpers.
- **Fixed a real latent PTX struct-field IO bug (Rule 2a).** The PTX `EmitIOLoad`/`EmitIOStore` (the path the `RadixSortPairs` kernel uses to bundle the 1-byte key with the value) handled bf16 + FP8 but not FP4, so an FP4 key field was stored as the f32 register's raw low byte (= 0 for most values) → CUDA FP4 pairs returned **all-zero keys**. Added FP4 to both (round f32 → the 4-bit pattern via `EmitF32ToFP4Bits` on store, widen via `EmitFP4BitsToF32` on load). Root-caused with a desktop repro printing the actual CUDA sorted output (keys-only worked; only the key-bundle pairs path was wrong).
- Gates: PMT `Fp4Radix` (ExtractBits GPU-vs-CPU + KeysDescending + PairsAscending) **23/0 all 6 backends**; no regression (`Fp8Radix` 44/0, `Float4E2M1` convert 23/0).

### local.5 (2026-06-17) - New 4-bit float type `Float4E2M1` (NVFP4/MXFP4 element format) on all 6 backends + a latent low-precision store-widening bug fix

Adds `ILGPU.Float4E2M1`, the OCP **E2M1FN** 4-bit float (the element format of NVFP4 / MXFP4): 1 sign / 2 exp / 1 mantissa, bias 1, **16 finite codes (no Inf, no NaN)**, magnitudes `{0,.5,1,1.5,2,3,4,6}`, max 6, finite overflow + ±Inf saturate to ±6, NaN→-0. 1-byte storage (value in the low nibble), f32-register compute. Forks bump to `2.0.32`. Bit-exact to `ml_dtypes.float4_e2m1fn` (PyTorch/JAX share it).

- **First-class IR primitive on all 6 backends** (CPU, CUDA, OpenCL, WebGPU, WebGL, Wasm), mirroring the FP8 wiring: `BasicValueType.Float4E2M1` + `ArithmeticBasicValueType.Float4E2M1` (appended at the end - all existing ordinals + positional type tables unchanged), `INumber<Float4E2M1>` (E2M1 has neither Inf nor NaN), const-fold, `Interop.FloatAsInt`, and `AcceleratorRequirements.RequiresFloat4E2M1` (always-true no-op filter like bf16/FP8). The float↔FP4 conversion is **portable bit-manipulation** on every backend (no native cvt → works on every CUDA arch incl. pre-Ampere 1080/2060), byte-identical across all 6.
- **Fixed a real latent low-precision store bug (Rule 2a).** On PTX the "low-precision value stored to a wider buffer" guard (`floatBuf[i] = (float)lowpBuf[i]`) covered only bf16, so an FP8 **or** FP4 decode-to-float emitted `st.b8` into the 4-byte slot → read back ~0. Found via the FP4 decode kernel + a PTX dump; generalized the guard to bf16 + Float8E4M3 + Float8E5M2 + Float4E2M1. FP8 decode-to-float was silently broken (untested) before this.
- **Fixed FP8/FP4 by-value sub-word SCALAR params on Wasm + WebGL.** A by-value 1-byte float scalar (e.g. `scale`/`bias` in a generic relu kernel) fell through the host scalar-marshaling switch (no FP8/FP4 case) → struct-serialized (Wasm: garbage) / uniform never sent (WebGL: arrived as 0). Added FP8 + FP4 to the host widen-to-f32 path next to Half/bf16 (the f32-register model). This was a latent FP8 gap too - FP8 only had buffer round-trip tests, never a scalar-param test.
- Gates: PMT `Float4E2M1` (round-trip + generic relu with FP4 scalar params + float→FP4 RNE/saturate/NaN) **23/0 all 6 backends**; `GenericPrecision` (Half/bf16/FP4 scalar relu) 30/0; `AcceleratorRequirements` 19/0/1; no regression (`PrecisionConvert_Float8` 16/0, desktop `fp8-verify` 257/257, `bf16-f16-oracle` 65536/65536). New harness `DemoConsole -- fp4-verify` (CPU/OpenCL/CUDA bit-exact: convert 24/24, decode 16/16, relu 256/256). Radix-sort keys for `Float4E2M1` follow in a later release.

### local.4 (2026-06-17) - Low-precision data-type parity to 100% (selectable saturating cast + complete radix grid; fixes a WebGL FP8-struct-field bug)

Closes the last parity gaps across the four low-precision float types (`Half`, `BFloat16`, `Float8E4M3`, `Float8E5M2`) so data-type support is feature-complete with no lingering items. Forks bump to `2.0.31`.

- **Selectable saturating cast on all types.** Added `FromSingle(float, bool saturate)` + `FromSingleSaturating(float)` to `Half`, `BFloat16`, `Float8E5M2` (E4M3 already had them). The saturating cast clamps finite overflow to the max finite magnitude (`Half` ±65504, `E5M2` ±57344, `BFloat16` ±max-finite) instead of the default (→±Inf for these IEEE types) - the NVIDIA Transformer Engine / OCP mode. Each is composed only of existing intrinsics (a bit-level finite check + the default cast + a max-finite-constant cast - never reads the result's storage bits, which don't exist as such in the GPU backends' f32-register model), so it transpiles with no per-backend codegen and is bit-exact on all 6 backends.
- **Radix-sort test grid completed for all four types on all 6 backends.** Filled the empty cells the audit found: keys-only ascending (all 4), key/value pairs descending (all 4), a keys-only sort for Half, and body-struct ExtractBits (Half/E4M3/E5M2 - bf16 already had it). Every `type × {keys, pairs} × {asc, desc}` combination is now tested.
- **Fixed a real WebGL FP8-as-struct-field bug** (surfaced by the new body-struct ExtractBits test). The GLSL body-struct sub-word classification tracked `IsBFloat16`/`IsFloat16` but had no FP8 case, so a 1-byte `Float8E4M3`/`E5M2` value read through a struct view field was loaded without the FP8 extraction + `_e4m3`/`_e5m2` conversion (direct-param FP8 reads already worked; bf16 struct fields already worked). Added the FP8 cases to `BodyStructFieldInfoGL` + registered the synthetic param in `_subWordFloat8Params`. (The real FP8 radix sort on WebGL routes through the f32-widen representation, so this didn't affect sorting - but it did affect FP8 used as an arbitrary struct field on WebGL.)
- Docs corrected: `Docs/data-type-support.md` (validated-against-references table, selectable saturating cast, radix 100%); the bf16 plan's stale "naga miscompiles WebGPU bf16 descending radix" claim (disproven in local.4 - the real cause was `arrayLength()` word-vs-element count, fixed, f32-widen workaround removed).
- Gates: PMT `RadixGrid_*` 86/0 all backends (incl. the WebGL FP8 fix); `LowPrecision_FromSingleSaturating_ClampsOverflow` + `LowPrecision_ConversionPinnedToExternalReference` 17/0; full PMT sweep green; no regression (`PMT_FILTER=Radix` 333/0/9 pre-change baseline held).

### local.3 (2026-06-17) - Half float→half is now IEEE round-to-nearest-even on every backend (was truncating)

Fixes a real conversion-correctness + cross-backend-consistency bug in the most-used low-precision type, found by validating against the authoritative references (numpy.float16 / ml_dtypes.bfloat16). Forks bump to `2.0.30`.

- **`ILGPU.Half` `float→half` now uses IEEE round-to-nearest-even (incl. proper subnormal rounding + overflow→Inf) on CPU + WebGPU + WebGL + Wasm** - bit-exact to `numpy.float16` / PyTorch / CUDA (`cvt.rn.f16.f32`) / OpenCL (`vstore_half`). **Before:** the managed conversion used the von der Zijp TABLE method which **truncates toward zero** (`HalfConversion.tt`: shift with no round bit), and the WebGPU/WebGL/Wasm emitters **truncated AND flushed every subnormal to signed zero**. That diverged from numpy/PyTorch in ~half of all values (every non-exact conversion lost up to ½ ULP) AND from ILGPU's own CUDA/OpenCL backends (which were already round-to-nearest) - so a Half model produced different results on WebGPU vs CUDA. Replaced the managed conversion with a direct RNE bit-manip (mirrors the bf16/FP8 conversions) and rewrote the WGSL/GLSL `_f32_to_f16` + the Wasm `EmitF32ToF16` inline bytecode to match. CUDA/OpenCL unchanged (already correct). The "f16 emulation is lossless / matches numpy byte-for-byte" doc claims (which were false for encode) are corrected.
- **Validated exhaustively:** new `DemoConsole -- bf16-f16-oracle` checks managed BFloat16 + Half vs `ml_dtypes.bfloat16` / `numpy.float16` over **all 65536 patterns** (decode + round-trip identity) + RNE/overflow/subnormal probes. `BFloat16`: bit-exact (decode 65536/65536, round-trip 65536/65536, probes 67503/67503) - was already correct. `Half`: now decode 65536/65536, round-trip 65536/65536, probes 64060/64060 (was ~32294/64060 - the subnormal region + RNE midpoints). Cross-backend gate: new PMT `Half_FloatToHalf_RoundToNearestEven` (kernel `(Half)x` over subnormals/midpoints/overflow/specials, bit-exact vs the managed=numpy reference) **9/0 all backend lanes**; existing Half suite `PMT_FILTER=Half` **204/0/8** (no regression).

### local.2 (2026-06-17) - Float8E4M3 is now bit-exact to float8_e4m3fn (overflow → NaN), saturating opt-in

`Float8E4M3` float→fp8 conversion changed from saturating to the `fn` (`float8_e4m3fn`) convention as the DEFAULT, matching the dtype it is named after. Forks bump to `2.0.29`.

- **Validated `Float8E4M3` / `Float8E5M2` conversions against the `ml_dtypes` reference** (the impl PyTorch / JAX `float8_e4m3fn` / `float8_e5m2` share) with a new evidence harness `DemoConsole -- fp8-oracle` (generators in `_research/fp8_oracle/`). Decode is bit-exact (0/256) and encode rounding/subnormal bit-exact (0 divergences across 1099 / 723 probes) for both. The one prior divergence was E4M3 finite overflow: ILGPU **saturated to ±448** while `e4m3fn` **overflows to NaN**. The two agree everywhere except `|x| > 464` (the region that rounds up past the 448 slot; `449..464` round **down** to 448 under both).
- **Default flipped to `fn` (overflow → NaN), made selectable.** The cast operator `(Float8E4M3)x`, `Float8E4M3.FromSingleFn(x)`, and `FromSingle(x, saturate: false)` now map finite overflow AND ±Inf → NaN - **bit-exact to PyTorch / JAX / ml_dtypes `float8_e4m3fn`**. The change is at the **IR-level convert**, so every float→fp8 path (the cast, `PrecisionConvert`, the generic `INumber<T>` path) is consistently `fn`. This required updating the E4M3 overflow branch in the managed conversion AND all 6 backend emitters (PTX / OpenCL / WGSL / GLSL / Wasm bit-manip): `e>8` → NaN, and the post-round carry that reaches the `0x7F` slot → NaN (checking the full result, not the masked low 7 bits, so the `0x80` carry is caught).
- **Saturating is now opt-in.** `Float8E4M3.FromSingleSaturating(x)` / `FromSingle(x, saturate: true)` clamp finite overflow to ±448 (±Inf → NaN) - the NVIDIA Transformer Engine saturating cast / OCP mode. It is composed of existing intrinsics (a **bit-level** finite check - exponent ≠ all-ones, NOT a float compare against `MaxValue`, which is unreliable for ±Inf on WebGL - plus the fn cast and a `>464` redirect), so it transpiles with no per-backend codegen and is bit-exact on all 6 backends.
- Gates: `DemoConsole -- fp8-oracle` (cast operator / `FromSingleFn` / `FromSingleSaturating` all 1099/1099 vs the reference; decode 0/256; E5M2 723/723) + `fp8-verify` desktop kernels (`FromSingleFn` 24/24 bit-exact CPU/OpenCL/CUDA) + **PMT `Float8E4M3_FromSingleFn_OverflowToNaN` 9/0 all backend lanes** (cast operator fn + `FromSingleSaturating`, incl WebGPU/WebGL/Wasm) + no regression: `PMT_FILTER=PrecisionConvert` 37/0, `PMT_FILTER=Fp8Radix` 44/0. `Float8E5M2` already matched its reference (overflow → ±Inf); its canonical NaN byte is `0x7F` (ml_dtypes uses `0x7E` - both valid NaN patterns).
- _Supersedes the unreleased local.1 (which had kept the cast operator saturating); local.1 was never promoted._

## 4.13.2 (2026-06-16) - Packaging fix (no code changes)

Wrapper-package-only fix over 4.13.1 (forks unchanged at `2.0.27`). No library/runtime behavior changed.

- **Removed stray content from the package.** The Razor SDK was auto-sweeping `*.json` files from the tracked `Wasm/repro/` debugging-repro tree (V8 barrier-bug repros) into the nupkg as `content/` + `contentFiles/` - 18 junk `manifest.json`/`stats.json`/`sitemap.json` files with no business in the shipped library. Excluded `Wasm\repro\**` from packing.
- **Bundled the precompiled-shaders precompiler tool (`tools/`).** Layer 2 of the precompiled-shaders feature - the precompiler worker + its dependency closure - is gated behind `-p:PackPrecompilerTool=true`, which the publish bat never passed, so 4.13.0 and 4.13.1 shipped without it (the opt-in feature errored for consumers, pointing at the absent tool). `_publish-nuget.bat` now re-packs with that flag before pushing, and the tool is present from 4.13.2 on.
- 4.13.0 / 4.13.1 remain on nuget.org (immutable); 4.13.2 supersedes them. Use 4.13.2.

## 4.13.1 (2026-06-16) - FP8 radix-sort keys on all 6 backends

### FP8 (Float8E4M3 / Float8E5M2) radix-sort keys

- **FP8 arrays can now be radix-sorted on all 6 backends** (keys-only + key/value pairs, ascending + descending) - closing the tracked 4.13.0 follow-up. Added: `Interop.FloatAsInt(Float8E4M3)` / `(Float8E5M2)` (the raw 8-bit pattern, like the `Half`/`BFloat16` twins); the IR `FloatAsIntCast` lowering for FP8 across all backends (constant-fold + `Int8` result sizing in `IR/Construction/Cast.cs`; per-backend codegen on PTX `EmitF32ToFP8Bits`, OpenCL `_f32_to_e4m3_bits`, WGSL/GLSL `_f32_to_e4m3`, Wasm `EmitF32ToFP8`); and `Ascending`/`DescendingFloat8E4M3`/`E5M2` radix operations (the sign-flip + ones-complement float key transform at 8-bit width - both E4M3 and E5M2 are magnitude-monotonic, exponent above mantissa). On WebGL FP8 keys sort via the unpacked-f32 working representation (same as Half/bf16, since the whole-texel scatter can't move a sub-word value); on the other 5 backends as native 1-byte keys.
- **WebGPU packed-sub-word fix (the hard part).** `Float8E4M3`/`Float8E5M2` are their OWN `BasicValueType` (NOT `Int8`), so they were silently skipped by every `case Int8/Int16/BFloat16` switch in the WGSL codegen and fell to a default that maps FP8 -> `f32`. For a packed FP8 key buffer this meant: the binding was declared `array<f32>` instead of `array<atomic<u32>>`, and the kernel read each key via a raw whole-word deref instead of a 4-per-word byte extract + `_e4m3_to_f32` - so the radix sort read garbage and corrupted the result (WebGPU only; the 5 other backends were correct). Fixed by adding FP8 to all four WGSL sub-word classification switches (body-struct binding-type, body-struct LEA, direct-param LEA, direct-param coalesce) so FP8 is declared packed `array<atomic<u32>>` and extracted+converted at load/store - exactly the path bf16 (2-per-word) already used. Localized with the Dawn `dump_shaders` Tint-output dump (`PMT_DAWN_DUMP=1`), not by staring at the WGSL.
- Gate: new `BackendTestBase.Fp8Radix_E{4M3,5M2}_{ExtractBits,KeysDescending,PairsAscending}` - GPU-vs-CPU radix-bucket compare + keys-only descending (tiled to a multi-group size) + key/value pairs ascending, over distinct exactly-representable FP8 values spanning negative..positive. **`PMT_FILTER=Fp8Radix` 36/0 across all 6 backends** (CPU + CUDA + OpenCL + WebGPU + WebGPU-NoSubgroups + WebGL + Wasm). No regression to bf16/Half radix.

## 4.13.0 (2026-06-16) - Low-precision floats on all 6 backends: BFloat16 + FP8 (Float8E4M3 / Float8E5M2), generic INumber<T> mixed-precision kernels, PrecisionConvert, and bf16/FP8 portability to pre-Ampere CUDA cards

> 4.13.0 was developed across the local.5 -> local.10 series; the dated headline above is the stable cut. Per-milestone detail follows.

### local.10 - FP8 complete on ALL 6 backends + bf16 pre-Ampere CUDA fix

- **FP8 (`ILGPU.Float8E4M3` + `ILGPU.Float8E5M2`) now works on all 6 backends** (CPU, OpenCL, WebGPU, WebGL, Wasm, CUDA). The two OCP FP8 8-bit float formats - E4M3FN (1/4/3, bias 7, no Inf, saturates to +-448, the forward/inference format) and E5M2 (1/5/2, bias 15, IEEE Inf/NaN, the backward/gradient format) - as full `INumber<T>` value types (FP32-based `[MathIntrinsic]`/`[CompareIntrinisc]`/`[ConvertIntrinisc]` operators) + `BasicValueType.Float8E4M3`/`Float8E5M2` IR primitives (append-only). FP8 computes as f32 in-register (the f32-register model) and is converted at the 1-byte load/store boundary. The FP8<->f32 conversion (exponent rebias 127->7/15, RNE rounding, subnormal normalize, variant specials) is emitted per backend: callable helper functions on OpenCL (`_e4m3/_e5m2_bits_to_f32` + inverse), WGSL, and GLSL; inline WebAssembly bytecode on Wasm (`EmitFP8ToF32`/`EmitF32ToFP8`, subnormal-normalize unrolled for bit-exactness); inline PTX bit-manipulation on CUDA (`EmitFP8BitsToF32`/`EmitF32ToFP8Bits`, branchless setp/selp - FP8 has no portable native PTX cvt). All byte-identical to the CPU-verified managed conversion. Gate: `BackendTestBase.PrecisionConvert_Float8E{4M3,5M2}_RoundTripBitExact` (pure `ConvertFromSingle(ConvertToSingle(x))` bit-exact vs the concrete `(T)(float)x` cast) on every backend; the `relu(x*scale+bias)` generic `INumber<T>` kernel 257/257 on CPU+OpenCL+CUDA. FP8 radix-sort keys (`Interop.FloatAsInt`) are a tracked follow-up.
- **bf16 fix for PRE-AMPERE CUDA cards.** The PTX bf16 path emitted `cvt.f32.bf16` / `cvt.rn.bf16.f32` **unconditionally** at all 7 sites (load, store, scalar param, FloatAsInt, IntAsFloat, struct-field IO load+store). Those instructions are **sm_80+ (Ampere/Ada/Hopper) ONLY**, so any bf16 kernel **failed to compile on older CUDA cards** - Pascal (GTX 1080 = sm_61), Volta (sm_70), Turing (RTX 2060 = sm_75). Since bf16 is consumed by the ML stack, that path was broken on pre-Ampere. Fixed with portable bit-manipulation (`EmitBF16BitsToF32` = zero-extend + shl 16 + reinterpret, exact since bf16 is the top 16 bits of an fp32; `EmitF32ToBF16Bits` = RNE + NaN-preservation guard, branchless via setp/selp) using only basic integer ops available on **every CUDA arch**, replacing the native cvt at all 7 sites. Byte-identical to the managed/WGSL/GLSL/Wasm/OpenCL bf16 conversion (which already used bit-manip - only PTX had taken the sm_80 native shortcut). Gate: `PMT_FILTER=BFloat16` **107/0 across all 6 backends incl. CUDA** (radix keys, struct fields, range/specials, arithmetic). **Lesson:** native-cvt shortcuts (bf16's sm_80, FP8's sm_89) silently gate out older hardware - prefer portable bit-manip unless explicitly capability-gated.

### local.9 - `PrecisionConvert` (generic in-kernel float<->T conversion) + FP8 foundation

- **`PrecisionConvert.ConvertToSingle<T>(T)` + `ConvertFromSingle<T>(float)`** - a transpilable GENERIC conversion between `float` and any `INumber<T>` (Half/BFloat16/Float8E4M3/Float8E5M2/...). Inside a generic `where T : INumber<T>` kernel there is no C# way to write `(float)t`/`(T)f` (no cast constraint exists), so callers reached for `float.CreateChecked(t)`/`T.CreateChecked(f)` - which lower to System.Numerics range/identity checks that touch `System.Type`, and the kernel transpiler rejects that ("Class type 'System.Type' is not supported") on every GPU backend. The two new methods are tagged `[ConvertIntrinisc]`, so the frontend lowers each call to the SAME `ConvertValue` IR node the concrete `(float)Half`/`(Half)float` cast emits (resolving `T` per instantiation via the method return type) - no `System.Type`, reusing the convert path that already handles Half/bf16/fp8. This collapses every precision-aware op (read low-precision input, accumulate in float, write low-precision output - Conv/GroupNorm/SiLU/MatMul, the Rule-4 zero-fp32-temp path) to ONE generic kernel for float/Half/bf16 instead of N per-type variants. Gate: new `BackendTestBase.PrecisionConvert` round-trip (float/Half/bf16) - a pure `ConvertFromSingle(ConvertToSingle(x))` with no accumulation is **bit-exact vs the concrete `(T)(float)x` cast, 23/0 across all 6 backends** (incl. WebGPU/WebGL/Wasm); `GenericPrecision` still 23/0 (no regression).
- **FP8 foundation (`ILGPU.Float8E4M3` + `ILGPU.Float8E5M2`).** The two OCP FP8 formats as kernel-native `INumber<T>` value types (E5M2 = 1/5/2 bias 15, IEEE-style with Inf/NaN, the FP8 backward/gradient format; E4M3 = 1/4/3 bias 7 "E4M3FN", NO Inf, single NaN, saturates to +-448, the FP8 forward/inference format), with FP32-based `[MathIntrinsic]`/`[CompareIntrinisc]`/`[ConvertIntrinisc]` operators + full `INumber<T>`/`ISignedNumber<T>`. New `BasicValueType.Float8E4M3`/`Float8E5M2` IR primitives appended (ordinal-safe, no positional-table shift) and wired through the IR core (`TypeExtensions`, size table = 1 byte, padding, `Float8E*Value` accessors, `CreatePrimitiveValue`, const-fold convert/arithmetic/compare) + the desktop type tables (IL/CPU constant emitter + constructors, Velocity, OpenCL `CLTypeGenerator`, PTX register/codegen). Conversion is the careful part (exponent rebias 127->15/7, RNE rounding, subnormals, variant specials - not bf16's trivial shift); **CPU-verified idempotence + decode 0/256 both types, and a CPU kernel `relu(x*scale+bias)` via the generic `INumber<T>` path is bit-exact 257/257 vs the managed FP8 ops.** GPU FP8 codegen is in progress (OpenCL load/store + helpers landed; numeric still being verified; PTX f32-register arithmetic remaps + constant emitter landed); all FP8 changes are additive and opt-in (zero effect on existing types). Forks bump to 2.0.25.


First phase of `ILGPU.BFloat16` ("brain float") support, mirroring the `ILGPU.Half` model. bfloat16 is 1 sign / 8 exponent / 7 mantissa bits - literally the top 16 bits of an fp32, so it carries fp32's full dynamic range (trading mantissa precision), the right trade for ML weights/activations where fp16's tiny range overflows/underflows. Plan + phasing: `Plans/bfloat16-support-plan-2026-06-15.md`.

- **`ILGPU.BFloat16` kernel-native struct** (`ILGPU/BFloat16.cs`, `BFloat16Conversion.cs`, `BFloat16.GenericMath.cs`): FP32-based arithmetic/comparison/conversion operators tagged `[MathIntrinsic]`/`[CompareIntrinisc]`/`[ConvertIntrinisc]` (transpilable on every backend), plus `INumber<BFloat16>`/`ISignedNumber<BFloat16>` so generic-math (incl. training) kernels bind to it. Conversion is pure bit-shifting (no van der Zijp tables): bf16->f32 is an exact zero-extend `<<16`; f32->bf16 is round-to-nearest-even truncate with a NaN-preservation guard (a naive truncate would collapse some NaNs to Inf).
- **`BasicValueType.BFloat16` IR primitive** appended at the end of `BasicValueType`/`ArithmeticBasicValueType` (ordinal-safe for the positional type tables). Wired through `TypeExtensions` (managed<->IR mapping, `IsFloat`, `ForceTo32/64Bit`), the size table (2 bytes) + type cache + padding type, `PrimitiveValue.BFloat16Value`, `CreatePrimitiveValue(BFloat16)`, and the IL-backend constant emitter.
- **CPU path works today.** The CPU accelerator (`DefaultILBackend`) invokes the managed kernel directly, so the `BFloat16` struct runs as production code on CPU. Verified by 4 CPU-reference tests - round-trip (storage), arithmetic (+ - * /, RNE cross-checked vs the true f64 result), min/max, and range+specials (~1e30/1e-30 that fp16 cannot hold, +-Inf/NaN/zero, RNE ties, NaN preservation). PMT (`PMT_FILTER=BFloat16`): **CPU 4/4 PASS**, clean-skip on the transpiling backends.
- **WebGPU works (Phase 1).** WGSL `_bf16_to_f32` / `_f32_to_bf16` helpers (pure shifts; match the managed struct byte-for-byte) emulate bf16 on every WebGPU device - there is no native WGSL `bf16`, so it is always emulated, reusing f16's packed-u16 sub-word storage path (2 bf16 per `atomic<u32>`, atomic RMW stores) via a parallel `_subWordBFloat16Params` set. Threaded through the WGSL type generator (bf16 -> `f32`), constant emitter, the direct / coalesced / body-struct / LEA sub-word classification sites, and the minimal-emulation-library inclusion (`includeBF16`). PMT (`PMT_FILTER=BFloat16`): **WebGPU 4/4 + WebGPU-NoSubgroups 4/4 + CPU 4/4 PASS**; the range test (1e30/1e-30 + NaN preservation) and the 6-param arithmetic test run through the GPU.
- **WebGL works (Phase 2).** GLSL `_bf16_to_f32` / `_f32_to_bf16` helpers (mirror the WGSL/managed conversion byte-for-byte), reusing f16's packed-u16 sub-word storage (2 bf16 per `int` texel in an R32I buffer texture; load via `texelFetch` + shift/mask, store via the Transform-Feedback varying) through the same parallel `_subWordBFloat16Params` / `IsBFloat16` set. Threaded through the GLSL type generator, constant emitter, sub-word + body-struct classification, and `GetEmulationLibrary(includeBF16)`. PMT (`PMT_FILTER=BFloat16`): **CPU 4/4 + WebGPU 4/4 + WebGPU-NoSubgroups 4/4 + WebGL 4/4 PASS** (16/0; the 6-param/4-output arithmetic test runs through Transform Feedback).
- **Wasm storage path works (Phase 2b).** `EmitBF16ToF32` / `EmitF32ToBF16` emit the conversion as inline WebAssembly bytecode (mirroring `EmitF16ToF32` / `EmitF32ToF16`; `bf16->f32` = `i32 << 16 ; f32.reinterpret`, `f32->bf16` = RNE shift + NaN guard - byte-for-byte the same result as the managed/WGSL/GLSL paths). Wired the `ArrayView<BFloat16>` load (2-byte `i32.load16_u` / atomic in barrier kernels -> `EmitBF16ToF32`) + store (`EmitF32ToBF16` -> 2-byte `i32.store16` / verified-atomic) + the type/size/constant maps. PMT (`PMT_FILTER=BFloat16`): **CPU 4/4 + WebGPU 4/4 + WebGPU-NoSubgroups 4/4 + WebGL 4/4 + Wasm 4/4 PASS** (20/0). No f16 regression (`PMT_FILTER=Half` 183/0/8). *Storage-first per the plan §7:* the `ArrayView<BFloat16>` load/store path is shipped; the bf16-struct-field copies and `FloatAsInt`/`IntAsFloat` (bf16 radix-sort key) Wasm sites are a tracked follow-up to reach full f16 parity (the common ML load/store path is complete).
- **OpenCL works (Phase 3a).** Emulated on every device (there is no common native OpenCL bf16 extension; `cl_khr_fp16` is fp16, not bf16): `ArrayView<BFloat16>` view params are `ushort*` (raw 2-byte storage), load/store convert via `_bf16_bits_to_f32` / `_f32_to_bf16_bits` OpenCL-C helpers (shift-based; byte-for-byte the same as the other paths; emitted into the kernel prologue). Parallel `_bf16EmulatedLEAs` LEA tracking + the direct-base-pointer (`out[0]`) fallback. **Key fix:** the bf16 pointer typedef must be `ushort*` (storage stride) even though bf16 *values* compute as `float` - a `float*` typedef silently read/wrote 4-byte stride into 2-byte slots (the f32 low-16 bits read back as 0). PMT (`PMT_FILTER=BFloat16`): **CPU + WebGPU + WebGPU-NoSubgroups + WebGL + Wasm + OpenCL all 4/4 PASS**. No f16 regression (`PMT_FILTER=Half` 183/0/8). (Half's emulated path would hit the same `float*` bug, but devices with `cl_khr_fp16` use Half's native path, so only the always-emulated bf16 exposed it.)
- **CUDA (PTX) works (Phase 3b) - all 6 backends now.** PTX has no native bf16 *arithmetic* (only `cvt.*.bf16`), so unlike the clean mirror the other backends use, CUDA holds bf16 in an **f32 register** and converts only at the load/store boundary: a `BasicValueType.BFloat16` value maps to a `.f32` register (`RegisterTypeMapping`/`ParameterTypeRemapping`/movement-remap), all bf16 arithmetic/compare routes through the f32 instruction tables (`PTXInstructions.GetArithmeticOperation`/`GetCompareOperation` remap bf16->f32), and `ConvertValue` bf16<->f32 is a register no-op. The load emits `ld.global.b16` into a temp `.b16` register then `cvt.f32.bf16` to widen; the store emits `cvt.rn.bf16.f32` (round-to-nearest-even) into a temp `.b16` then `st.global.b16` - so the round-trip is byte-identical to the emulated backends. `cvt.*.bf16` is native on sm_80+ (Ada/Hopper); verified on sm_89. PMT (`PMT_FILTER=BFloat16`): **all 6 lanes (CPU + CUDA + OpenCL + WebGPU + WebGPU-NoSubgroups + WebGL + Wasm) PASS, 28/0/0.** No f16 regression (`PMT_FILTER=Half`).
- **Radix-sort keys + struct fields + const-fold - FULL type parity (all 6 backends).** Completes bf16 to match Half's surface beyond load/store/arithmetic:
  - **`Interop.FloatAsInt(BFloat16)`** -> the 16-bit bf16 pattern, plus **`AscendingBFloat16`/`DescendingBFloat16`** radix operations (16-bit, IEEE-like sign-flip + ones-complement, identical to `AscendingHalf`). Core `CreateFloatAsIntCast` bf16 cases (was throwing). Per-backend `FloatAsIntCast(bf16)` emits the bf16 bits (not the promoted f32): PTX `cvt.rn.bf16.f32`, OpenCL `_f32_to_bf16_bits` (+ the missing bf16 `ConstantVariable` case), WGSL/GLSL `_f32_to_bf16`, Wasm `EmitF32ToBF16`.
  - **Struct fields.** CUDA `EmitIOLoad`/`EmitIOStore` intercept bf16 field IO (`ld.b16`+`cvt.f32.bf16` / `cvt.rn.bf16.f32`+`st.b16`); WGSL classifies a bf16 body-struct view field as sub-word (packed `atomic<u32>`). Validated end-to-end by `RadixSortPair<bf16,int>` on all 6 backends.
  - **WebGL** sorts the sub-word bf16 key via the unpacked-f32 scatter path (mirrors Half). **WebGPU** routes bf16 radix through a lossless f32-widen working representation - the WebGPU shader compiler (naga/Dawn) mis-compiles the *specialized descending* radix kernel's transform (sorts as int16); ILGPU's bf16 codegen is **proven correct** (the standalone `ExtractRadixBits` bucket-compare matches the CPU oracle on WebGPU for every key+pass, bf16 `<` orders by float, `BufferRoundTrip` passes), so this is a compiler bug the f32-widen cleanly sidesteps. naga repro to be filed.
  - **IR const-fold** of bf16 literal arithmetic/compare/convert (the `.tt`-generated `ArithmeticOperations`/`CompareOperations` + `Convert.cs` got bf16 cases; was throwing `NotSupportedException`). **`AcceleratorRequirements.RequiresBFloat16`** (no-op documentation filter; bf16 is always available, no native-vs-emulated split).
  - PMT (`PMT_FILTER=BFloat16`): radix (keys-only asc/desc + pairs), GPU-vs-CPU bucket-compare, less-than ordering, const-fold, range/specials - **all green on all 6 backends**. No Half regression.

### 4.13.0-local.8 - Generic `INumber<T>` mixed-precision kernels (float/Half/bf16) on all 6 backends

A single generic `where T : INumber<T>` compute kernel instantiated for `float` / `ILGPU.Half` /
`ILGPU.BFloat16` now transpiles AND runs correctly on every backend - one kernel instead of N
hand-written per-type variants, the foundation for adding further low-precision types. This closes the
codegen gaps the concrete-typed bf16/Half parity work didn't cover (the generic-specialization compile
path AND by-value SUB-WORD SCALAR params - distinct from sub-word BUFFER elements, which already worked).
Forks bump to 2.0.24 (PTX + OpenCL are in the `ILGPU/` fork). Gate: new
`BackendTestBase.GenericPrecision` (float/Half/bf16) **23/0 across all 6 backends**; no regression
(`PMT_FILTER=BFloat16` 100/0, `PMT_FILTER=Half` 190/0/8).

- **PTX bf16 select.** `GetSelectValueOperation` indexed the op table directly with no bf16->f32 remap
  (unlike `GetCompareOperation`/`GetArithmeticOperation`), so a generic kernel selecting a bf16 (the
  `v > T.Zero ? v : T.Zero` ternary -> `selp`) threw `KeyNotFoundException 'BFloat16'` at compile. bf16
  computes in an f32 register, so the select uses the f32 `selp` - now remapped like the others.
- **By-value sub-word SCALAR params.** A Half/bf16 passed BY VALUE (e.g. a kernel's `scale`/`bias`) is
  2-byte storage but computes as f32; every backend mishandled the boundary. The uniform fix: declare/pass
  the 2-byte STORAGE and convert to f32 at the kernel boundary using the SAME conversion a buffer-element
  load uses (the host packs storage bytes, unchanged), keyed on the type so non-sub-word params are
  byte-identical.
  - **PTX:** declared the bf16 param `.f32` (4B) while the host packs 2B -> garbage (bias=0). Now declares
    `.b16` + `cvt.f32.bf16` at `BindParameters` (mirrors the bf16 buffer-element load). Half is native f16
    (2B register) and was already fine.
  - **OpenCL:** emulated sub-word scalars (bf16 always; Half without `cl_khr_fp16`) were declared 4-byte
    `float` -> `CL_INVALID_ARG_SIZE`. Now declared `ushort` storage + converted via `_bf16_bits_to_f32` /
    `_half_bits_to_f32` at body entry.
  - **WebGPU (WGSL):** read the packed scalar as `bitcast<f32>(slot)` but the 2-byte bits sit in the
    slot's low 16 -> near-zero denormal. Now widens via `_bf16_to_f32` / `_f16_to_f32` (both the
    direct-param and struct-field read sites).
  - **WebGL:** the dispatch derived the scalar type from the C# arg with no Half/bf16 case -> the uniform
    was never sent (arrived as 0). Added Half/bf16 -> `float` (widen via the explicit operator; they don't
    implement `IConvertible`, so `Convert.ToSingle` had returned 0).
  - **Wasm:** a Half/bf16 scalar (a CLR struct) fell into the struct-serialize-to-scratch path and the
    kernel read its raw 16 bits (got 38656). They compute as f32 (`GetWasmTypeFromIR` -> F32), so the host
    now passes the widened f32 value, like a float scalar.

### 4.13.0-local.7 - Wasm device-copy ORDERING fix (sync `CopyFrom` works again on browser) + Wasm SIMD128 Stage-3a elementwise vectorization

Two Wasm-backend changes. Forks bump to 2.0.23 (the device-copy fix touches the `ILGPU/` fork: `MemoryBuffer.CopyFromBufferOrdered` + `Accelerator.RequiresAsyncDeviceCopy`). Full Wasm PMT lane **537/0/17**.

**1. Device-to-device copy ordering - the root-cause fix that REVISES local.6.** local.6 made sync GPU→GPU `CopyFrom`/`CopyTo` *throw* on every browser backend. That was a workaround for the wrong layer: the actual defect is that the **Wasm backend did not maintain operation order** for device copies - `WasmMemoryBuffer.CopyFromBufferCore` did an IMMEDIATE SharedArrayBuffer `set()` with zero ordering against in-flight kernels in the serialized work stream, so a copy of a buffer a kernel was still writing read stale data (Tuvok's gemma4 bf16 KV argmax flip). WebGPU/WebGL never had the bug (their `CopyBufferToBuffer` is queue-ordered after the producer), so throwing on all three over-reached. Fixed at the source:

- **`MemoryBuffer.CopyFromBufferOrdered`** (new virtual) is the order-preserving entry; sync `CopyFromBuffer` routes through it instead of throwing. Default = immediate `CopyFromBufferCore` (desktop is stream-ordered; WebGPU/WebGL record a queue-ordered `CopyBufferToBuffer`). **Wasm overrides it to ENQUEUE** the copy into its `_pendingWork` serialized stream - the copy awaits the prior-work snapshot (the producing kernel) then does the SAB copy, mirroring `RunKernelAsync`'s serialize step. Non-blocking (returns immediately); completion is observed at the next dependent dispatch or `SynchronizeAsync`, exactly like WebGPU's queue. Bounds are validated synchronously at the call site.
- The local.6 device→device **throw is removed**; `RequiresAsyncDeviceCopy` is now an informational capability flag ("device copies are deferred/queue-ordered, not immediate-on-return") rather than a guard. Host↔device and device→host-readback behavior is unchanged (sync readback still throws - that one is genuinely async-only).
- **Sync `CopyFrom` of a kernel output is correct again on Wasm/WebGPU/WebGL** - no consumer migration to `CopyFromAsync` needed (it stays a valid eager-drain convenience). The 11 device-copy tests that local.6 broke (`BufferCopy_GPUToGPU*`, `MemoryBuffer2D_*BaseView*`, `SubView_CopyFrom_*`, `TwoPassScanSimulation`, `TensorViewStructParam_*`, ...) pass unchanged.
- Gate: `BackendTestBase.SyncDeviceCopyContractTest` flipped from "throws on browser" to "**ordered after the producer on every backend**" (dispatch a kernel writing `src`, sync `CopyFrom src→dst`, drain, assert `dst` == kernel output - an unordered copy would capture stale `src`).

**2. Wasm SIMD128 Stage-3a - additive v128 `kernel_simd` for the f32 unit-stride elementwise class.** When the running Blazor WASM build has SIMD (`PackedSimd.IsSupported`; a no-SIMD build for older devices stays fully first-class on the byte-identical scalar path), `WasmBackend` emits an additional v128 `kernel_simd` (4 lanes/call) alongside the scalar `kernel` for lane-uniform f32 elementwise kernels (load / f32x4 add-sub-mul-div-min-max / neg-abs / store; lane-invariant scalars splatted). The non-barrier worker loop runs it by-4 with a scalar tail for `count % 4`. Anything outside the class (barriers, atomics, warp ops, lane-variant branches, non-f32, gather/strided) hard-bails to scalar before any state mutation, so nothing regresses. The lane-variance analysis seeds the per-lane index AND the thread-position intrinsics (`Grid.GlobalIndex`/`Group.Idx`/`Grid.Idx`/`LaneIdx`) — a kernel reading its id via those instead of the Index1D parameter must still be classified lane-variant, else it would be wrongly vectorized. A structural guard refuses to emit `kernel_simd` unless it contains at least one lane-variant v128 store (an all-scalar `kernel_simd` would make the by-4 dispatch skip 3 of every 4 threads). Phase-2 A/B measured 3.0-3.6x on ALU-dense elementwise kernels. Gate: structural `wasm-validate` on the emitted module + `WasmTests.Wasm_Simd128_ElementwiseDispatchMatchesScalarAndReference` (real dispatch, scalar == v128 == CPU reference bit-exact, both modes, N=1003 to exercise the tail) + the full Wasm PMT lane (GridGroupDimension and the int/intrinsic kernels stay scalar-correct).

### 4.13.0-local.6 - Complete the sync/async contract for device-to-device copies (sync `CopyFrom`/`CopyTo` throws on browser)

The 4.12.0 sync/async contract made `Synchronize()` and sync GPU→CPU readback throw on the browser backends (use the async forms), but left **sync GPU→GPU `CopyFrom`/`CopyTo`** working everywhere - classified as a fire-and-forget GPU command. It is natively ordered on WebGPU (`CopyBufferToBuffer`) and WebGL (TF), so it "looked safe", but on the **Wasm worker pool it is NOT ordered against the kernel that just wrote the source buffer** → silent stale read (a real argmax flip in the gemma4 bf16 KV cache: a convert kernel wrote a scratch buffer, then a sync `CopyFrom` moved scratch→store before the kernel finished). The contract's own rule (anything that WAITS/OBSERVES is async-only on browser) covers a copy-of-a-kernel-output - it was just never applied to `CopyFrom`.

This closes the hole, uniformly across all three browser backends (don't have it work on two and race on the third):

- **`Accelerator.RequiresAsyncDeviceCopy`** (virtual, `false`; `true` on Wasm/WebGPU/WebGL) - mirrors how each browser accelerator overrides `SynchronizeInternal` to throw.
- **`MemoryBuffer.CopyFromBuffer`** now throws `NotSupportedException` for a GENUINE device→device copy on a browser backend (both buffers on async-only accelerators), pointing at `CopyFromAsync`. Host↔device transfers (one side a CPU staging buffer) and all desktop copies pass through unchanged. The real copy is the unguarded `CopyFromBufferCore` (virtual; Wasm's SAB-to-SAB override renamed to it).
- **`CopyFromAsync`** routes its post-drain copy through the unguarded `CopyFromBufferAfterDrain` (so it doesn't trip its own guard); it already drains the producer on Wasm (WebGPU/WebGL `CopyBufferToBuffer` is queue-ordered, desktop is synchronous).
- **`CopyFromUnchecked`** (`ArrayViewExtensions`) + public **`MemoryBuffer.CopyFromBufferAfterDrain`** - the unguarded device copy for library code that orders by other means; the 2 internal scan inter-pass-fence sites (`ScanExtensions`) migrated to it (queue-ordered on WebGPU/WebGL, not reached on Wasm). RadixSort/SpawnDev had no other internal sites.

Gate: new `BackendTestBase.SyncDeviceCopyContractTest` (sync device `CopyFrom` throws on browser, works on desktop, `CopyFromAsync` correct on every backend) - `PMT_FILTER=Contract` **23/0 all lanes**; desktop suite **1594/0**; `PMT_FILTER=RadixSort` green (scan-fence migration). Forks bump to 2.0.22. **Consumer impact:** any browser sync GPU→GPU `CopyFrom`/`CopyTo` of a kernel output now throws - migrate to `await CopyFromAsync(...)` (each was a latent unordered read on Wasm).

### 4.13.0-local.5 - CPU backend: cooperative multi-multiprocessor execution (kills in-kernel `Group.Barrier` thrash)

The CPU accelerator (`CPUDevice.Default`) simulated a GPU thread-group of 64 (8 warps x 8) as **64 real OS threads inside a single multiprocessor**. On any machine with fewer logical cores than the group size (e.g. 12 cores), an in-kernel `Group.Barrier()` had to rendezvous all 64 oversubscribed OS threads: the first ~`coreCount` to arrive spun (the `.NET Barrier` spins before sleeping), starving the not-yet-arrived threads from being scheduled, then fell into `Barrier.DiscontinuousWait`'s 100ms->10s exponential-backoff sleep. Measured **~1.4s/launch with multi-second tails** on barrier/reduction kernels - and since the decode GEMV uses a shared-memory `Group.Barrier` reduction, the GGUF KV-cache decode equivalence test ran 20-145s on CPU (tripping its 30s timeout as an apparent "hang"). Two fixes (CPU-backend only; the other 5 backends are untouched):

- **`NumMultiprocessors` = logical-core count** (was hardcoded `1`). The simulator now runs one thread-group per core in parallel across the grid, instead of cramming a whole group's worth of OS threads into one oversubscribed multiprocessor.
- **`Auto` mode now selects cooperative (sequential-within-group) scheduling** (previously only under a debugger; non-debugger `Auto` used the oversubscribing `Parallel` model). One logical thread is active per multiprocessor at a time - **zero oversubscription**, shared-memory/barrier semantics preserved (a thread suspends on its own OS-thread stack at the barrier and resumes after all arrive). Explicit `Parallel` mode is still available for barrier-free kernels that fit the core count.
- **O(1) cooperative handoff.** `SequentialProcessor`'s baton pass was an O(N) activity-set scan + `Monitor.PulseAll` (woke all N threads, N-1 immediately re-slept) on **every** handoff = O(N^2) per barrier (the dominant cost: the 256-group x64 reduction took ~77s/launch under naive cooperative). Replaced with **per-thread monitor objects + a targeted `Monitor.Pulse`** that wakes exactly the next baton holder, keeping the robust `volatile activeThreadIndex` + while-recheck (no lost-wakeup race).

Measured on a 256-group x64 shared-memory tree reduction (CPU, 12 cores): **1381ms -> 146ms/launch (9.4x), multi-second variance eliminated** (p50 146 / p99 161 / max 161ms), results bit-identical (every group == the expected 2080). GGUF KV-cache decode equivalence on CPU: **20-145s -> ~11.5s, stable, correct** (F32 + BF16 argmax + logits match). Full ILGPU desktop suite (517 CPU tests + CUDA/OpenCL/CuRand/NvJpeg) green. Forks bump to 2.0.21.

## 4.12.1 (2026-06-13) - `AcceleratorRequirements.RequiresScatterStores` capability flag

Wrapper-only (forks stay **2.0.16**). Adds a new selection-gate capability flag:

- **`AcceleratorRequirements.RequiresScatterStores`** (rules out WebGL) - declare it when a kernel writes a computed/arbitrary output index (`out[someIndex] = ...`) or more than one element of one buffer per thread that isn't the consecutive `v*storeCount+slot` layout. WebGL Transform-Feedback captures one output record per vertex at the thread's own slot (gather-only), so in-kernel scatter can't run there; the flag filters WebGL at `EnumerateCompatibleDevices` / `CreatePreferredAccelerator` / `Satisfies` time. (WebGL still scatters at the host/algorithm layer - e.g. RadixSort via render-to-texture.)
- A compile-time fail-loud guard for this class (mirroring the atomics/barriers/Scan throws) was prototyped and backed out - the blunt criterion false-positived on legitimate positional multi-store + grid-stride-loop kernels. The correct codegen-level criterion is a tracked open item (`Plans/webgl-multistore-fail-loud-guard-plan-2026-06-13.md`). For now use the selection flag.
- **Wasm: process-persistent shared Web Worker pool.** The Web Worker pool is now process-static (`WasmAccelerator.s_sharedWorkerPool`) - created once per tab and reused across every default-WorkerCount accelerator - instead of being created and `terminate()`d per accelerator. `Worker.terminate()` is an asynchronous browser signal, so a fresh-accelerator-per-test pattern (PMT's ~531-test Wasm lane) spun up a new `hardwareConcurrency` pool while the previous pool's threads were still winding down -> transient worker oversubscription that compounded across the lane -> the pure-spin barrier couldn't schedule all workers in its window -> compute-heavy tests starved and timed out late while light tests stayed fast. The shared pool removes both the terminate churn and the per-test re-create cost. Safe across accelerators: the worker-side module-cache key is a process-static monotonic id (no cross-accelerator collision), a memory-buffer change invalidates a reused worker's cached instances, and each accelerator detaches its handlers on Dispose. Bounded at ~`hardwareConcurrency-2`: an explicit `WorkerCount` (oversubscription stress tests) keeps a private pool, and a worker still checked out at an abnormal Dispose is terminated+removed rather than stranded. Locked by `WasmTests.Wasm_SharedWorkerPool_PersistsAndStaysBoundedAcrossAccelerators`. Gate: `PMT_FILTER=WasmTests` 516/0/17.
- **Wasm: process-static shared linear memory** (the second half the persistent worker pool unmasked). A `new WebAssembly.Memory({ shared: true })` reserves its full `maximum` (default 16384 pages = 1 GiB) of virtual address space at construction and can never relocate, so each default accelerator that built its own memory burned a full 1 GiB reservation. Before the persistent pool, `Worker.terminate()` per accelerator Dispose dropped the workers' references so the old reservation was freed/GC'd per test; with the persistent pool the workers pin the last memory they instantiated against (until they next swap), so across a ~569-test lane the per-accelerator memories accumulated up to `workerCount` live 1 GiB reservations until V8's address-space cap was hit and the `new WebAssembly.Memory(...)` constructor threw `could not allocate memory`. Default-WorkerCount accelerators now share a process-static `WebAssembly.Memory` keyed by their `MaxLinearMemoryPages` (`WasmAccelerator.s_sharedByMaxPages`) - ONE shared memory per distinct max value, grown to the lane high-water and never re-created -> a single reservation per max-group. Safe because the linear memory is per-dispatch transient working/staging memory (zero region -> copy-in -> run -> copy-out; no cross-accelerator state); a per-group `SemaphoreSlim` serializes that group's dispatch window across concurrently-alive accelerators (zero-cost in the sequential case). Keyed by max because the kernel module declares its memory-import maximum = its own `MaxLinearMemoryPages` and the spec requires the supplied memory's maximum equal the module's declared maximum - so all 16384 accelerators share a 16384 memory, all 32768 (e.g. ML's DA3-Small at 2 GiB) share a 32768 memory, etc. An explicit-`WorkerCount` accelerator (oversubscription stress tests, which want worker isolation) keeps a private memory. Bonus: with persistent workers and a persistent memory the buffer only changes on `grow()`, so after high-water the workers stop re-instantiating kernels entirely (the per-test new-memory churn is gone). (Originally only the default 16384 was shared, which missed the ML test lane's ~569 accelerators at a custom 32768 max - they re-accumulated the leak at 2 GiB each; generalized to per-max.) Diagnostics `WasmAccelerator.SharedWasmMemoryCreateCount` / `SharedWasmMemoryPages` (summed across groups); locked by `WasmTests.Wasm_SharedLinearMemory_PersistsAndStaysBoundedAcrossAccelerators` (default max) + `Wasm_SharedLinearMemory_CustomMaxPages_AlsoBounded` (custom max).
- **Wasm SIMD128 emitter foundation (Phase 1 of the SIMD port).** Additive groundwork only - no production kernel emits v128 yet, so the scalar path is byte-identical. Adds the v128 value type and the 0xFD-prefixed SIMD opcode set to `WasmOpCodes` (spec-verified; sub-opcodes are u32-LEB128 after the prefix, so multi-byte ones like `f32x4.add`=228 encode correctly), v128 emit helpers in `WasmModuleBuilder` (`EmitSimd`/`EmitSimdMem`/`EmitSimdLane`/`EmitV128Const`/`EmitI8x16Shuffle`), and the runtime SIMD capability surface: `WasmBackend.RuntimeSupportsWasmSimd` (via `System.Runtime.Intrinsics.Wasm.PackedSimd.IsSupported` - if the running Blazor WASM build has SIMD enabled, the browser/workers accept v128), `ForceScalar`/`ForceSimd` test overrides, `EffectiveWasmSimd`, `WasmCapabilityContext.WasmSimd`, and `WasmAccelerator.SupportsSimd`. **Non-SIMD devices stay first-class forever** (the scalar path is a supported mode, not a deprecated fallback - real hardware/browsers without wasm SIMD are common; see the dual-build technique in `BlazorWASMSIMDDetectExample`). Verified by the offline `DemoConsole -- wasm-simd-probe`: a hand-built v128 module is `wasm-validate`-clean and `wasm2wat`-decodes to the intended instructions.
- **Wasm: bound the persistent-worker module cache (late-lane memory-pressure fix).** The process-persistent worker pool keeps every distinct kernel's compiled `WebAssembly.Module` in a per-worker cache (`_modulesById`) for the tab's life. Across a long test lane each per-test accelerator's kernels get fresh ids, so the cache accumulated unbounded (measured 2 -> 1057 across a ~570-test lane) until late, heavy tests hit process-memory pressure and timed out (the committed shared linear memory was flat/small - the module cache was the driver). Fix: when cumulative kernels compiled since the last flush cross `WasmBackend.ModuleCacheFlushThreshold` (default 256; 0 disables), the host instructs the workers to drop their module/instance caches at the next fresh accelerator's FIRST dispatch (safe - that accelerator re-sends its own kernels; the cleared modules are disposed accelerators' dead weight). Bounds peak modules to ~the threshold. Short workloads never reach it -> never flush -> kernels stay fully warm. Diagnostics `WasmAccelerator.TotalKernelsCompiled` / `SharedWasmMemoryPages`; guard `WasmTests.Wasm_ModuleCacheFlush_DoesNotBreakCorrectness` (flushes every accelerator, asserts CPU-oracle).
- **Wasm: fixed a host-write SNAPSHOT SharedArrayBuffer leak (the real ML-lane heavy-test memory leak).** `WasmMemoryBuffer.PrepareHostWrite` allocates a full-buffer-size SharedArrayBuffer when a host write lands while a dispatch is in flight on that buffer (the lazy copy-out race defense). `CompleteDispatchIntent` removed the snapshot from its tracking dict but **never `Dispose()`d the SharedArrayBuffer** (despite its own doc claiming "that tier's SAB is freed"), and the all-intents-complete path dropped the dict without disposing either - so every materialized snapshot leaked a full-buffer-size JS SharedArrayBuffer. Under a long heavy-workload lane (ML's CopyFromCPU+dispatch pattern) this accumulated to ~1.5 GiB of JS heap, slowing late tests into timeouts (root-caused via a resident-memory trace: heap 154->1644 MiB; worker pool flat, linear memory flat, module cache flat by magnitude). Fix: dispose the snapshot SAB on release + on buffer dispose (`DisposeAllSnapshots`). New diagnostic `WasmMemoryBuffer.LiveSnapshotBytes`; guard `WasmTests.Wasm_HostWriteSnapshot_DoesNotLeakSAB` (deterministically materializes snapshots, asserts the resident bytes return to baseline). Also adds resident-count diagnostics `WasmMemoryBuffer.LiveBufferCount`/`LiveBufferBytes` + `WasmAccelerator.LiveAcceleratorCount`.
- **Wasm: dispatch-response handlers now dispose the per-dispatch `MessageEvent`/`Event` JSObject.** `WasmAccelerator.EnsurePersistentHandlers` installs persistent per-worker `OnMessage`/`OnError` handlers; each worker response delivers a `MessageEvent` (and each error an `Event`) JSObject that the handler **owns** - SpawnDev.BlazorJS does not auto-dispose an `ActionEvent` handler's argument (`ActionCallback<T1>.Invoke` calls the delegate and never disposes the arg; confirmed by the library author). The handlers never disposed `msg`/`err`, so every (dispatch x worker) response created a `MessageEvent` that was reclaimed only by the finalizer (disposal-breakdown over a TurboQuant lane: `MessageEvent created=9971, proper=0, finalizer=9969`). These MessageEvents were reclaimed only by the finalizer (never explicitly disposed). Fix: `using` the `MessageEvent`/`Event` arg in both handlers so each disposes deterministically on every path (including the stray-message early return). Guard `WasmTests.Wasm_DispatchResponse_DoesNotLeakMessageEvent` (alive-`MessageEvent` count via BlazorJS `IDisposableTracker`, kept off the tracker's verbose/Console paths). This is correct disposal **hygiene** - it was initially suspected of driving the ML heavy-test timeouts, but a follow-up investigation (2026-06-15) DISPROVED a memory leak entirely: end-of-lane live managed retention is ~69 MiB (`GC.GetTotalMemory(true)`) while `usedJSHeapSize` reads ~650 MiB+ because the **Mono WASM heap never shrinks** - the large number is heap high-water (peak working set), not accumulating objects. The Wasm ML timeouts are not a memory leak.

## 4.12.0 (2026-06-13) - Sync/async contract: async-only where it waits/observes, sync for fire-and-forget

Bundles forks **SpawnDev.ILGPU.Fork 2.0.16** and **SpawnDev.ILGPU.Algorithms.Fork 2.0.16** (new core virtuals).

Establishes a coherent, loud sync/async surface across all backends (and forward-compatible with an async-submit P2P backend). **Governing principle:** an operation that WAITS for completion or OBSERVES a result is **async-only** on the browser backends - its synchronous form throws `NotSupportedException` (the single browser thread cannot block-wait); fire-and-forget operations (kernel dispatch, allocation, host->device upload, flush-submit) stay synchronous everywhere. This makes the silent-wrong-behavior class structurally impossible: a desktop-only-tested "portable" library now fails loud on browser instead of reading stale data.

- **`Synchronize()` (wait for completion) now THROWS on WebGPU/WebGL/Wasm** (previously a silent non-waiting flush, which returned before the work finished). Use `await SynchronizeAsync()` to wait. Sync GPU->CPU readbacks (`CopyToCPU`/`GetAsArray1D`) and sync scalar `Reduce()` continue to throw on browser.
- **New `Flush()` (submit without waiting)** on `Accelerator` and `AcceleratorStream`. `Flush()` is fire-and-forget and **valid synchronously on browser** (WebGPU submits the command encoder; WebGL/Wasm no-op) - use it where you'd periodically `Synchronize()` on desktop during a long dispatch loop. Submit is synchronous on every backend, so there is no async `Flush` twin - only WAIT (`SynchronizeAsync`) and host read-back are async at the GPU boundary.
- **`CopyFromCPU` / `Allocate1D(data)` work on every browser backend again.** Core `CopyFromCPU` now routes its post-upload completion through the new `EnsureHostCopyConsumed()` hook (desktop waits for the DMA, browser no-ops since the upload is synchronously consumed) instead of the now-throwing sync `Synchronize()`.
- **Sync `CreateScan` / `CreateRadixSort` / `CreateRadixSortPairs` builders run on the browser backends** (the multi-pass scan/sort is fire-and-forget multi-dispatch; its inter-pass barrier is a `Flush()` submit, not a wait). There are no separate async builders - the sync ones are portable across all 6 backends.
- **Gate:** full cross-backend PMT sweep **3384/0/218** (all 6 backends). Full contract + per-op table: **[Docs/async.md](Docs/async.md)**.

## 4.10.0 (2026-06-11) - Offline code generation (`ShaderCompiler.Generate` + `CapabilityProfile`) + Wasm backend correctness overhaul

Bundles forks **SpawnDev.ILGPU.Fork 2.0.15** and **SpawnDev.ILGPU.Algorithms.Fork 2.0.15**.

**Wasm backend: the multi-worker corruption family is DEAD (2026-06-10/11, Seven).** Three
root-caused fixes close every known correctness defect in the fiber-based barrier dispatch;
`PMT_FILTER=WasmTests` is 510/510 (first fully-green sweep), including all large sorts
(260K-4M), SpawnSceneSimulation, and the formerly failing GEMM tests.

- **Residual large-sort race KILLED - verified atomic data stores.** Ring-instrumented proof
  (21/21 events) that V8 atomic stores in barrier kernels can silently fail to land under CPU
  oversubscription (the boundaries out-param copy: left field landed, right vanished -> a
  fiber's tile carry one publication behind). Every atomic DATA store in barrier kernels is now
  `EmitVerifiedAtomicStore`: store -> RMW(+0) read-back -> retry until it sticks (the read-back
  must be an RMW - a plain-load read-back can be store-forwarded while the store never lands).
  Plus RMW-confirmed dispatcher sense barriers (a lagged generation load caused early phase
  crossing) and monotonic Broadcast tags. Stress gate: 7-15/120 corrupt rounds at 48-worker 4x
  oversubscription (and 1/30 even at 12 workers) -> 0/120 x3 consecutive. Cost ~1-4% at <=cores.
- **Single-call helper path: 3 chained codegen bugs FIXED** (the "Wasm reg-block GEMM-core"
  ticket). A phase-mode kernel calling a no-barrier helper (e.g. a fused activation) dropped
  the helper's non-void RETURN (`if (_phaseMode) Drop`), passed the kernel's LIVE phase as the
  helper's phase (prologue restored never-saved scratch -> garbage br_table dispatch), and
  passed the KERNEL's scratch base as the helper's scratch (the helper's completion-persist
  clobbered the kernel's fiber spill slots - the "scattered error" signature). Fixed: capture
  non-void returns, phase=0 (fresh run per call), dedicated per-helper scratch region.
  `FusedFFN_RegBlocked{Tanh,Erf}GELU` green for the first time.
- **Late-spill tail KILLED - liveness-reduced spills + checksum-gated restore.** The last
  ~1/1000-dispatch corruption (a fiber's restore reading the PREVIOUS phase's spills - a
  same-thread store still sitting in a delayed-store window across the yield/park boundary).
  (1) LIVENESS: locals touched in exactly one state-machine block (most SSA temporaries) can
  never be live across a yield and are no longer spilled at all - kernel body 16.1KB -> 7.6KB,
  ~20 spill words per yield instead of 165. (2) CHECKSUM GATE: spills stay plain (bisect-proven:
  mixing verified and plain stores on ordered data INVERTS write order - see the uniform-store-
  regimes law in `SpawnDev.ILGPU/Wasm/CLAUDE.md`), but each save XORs the spill set tagged with
  the PHASE NUMBER (a register parameter, immune to memory staleness) and the restore RE-READS
  until the checksum proves every spill landed. Chromium canary (3x3000 iterations): zero
  failures, was 3-of-3 batteries failing. Node 48w gate 0/120 at baseline speed.
- Diagnostics shipped along the way: `GlobalInclusiveScanHighTrialTest` now fingerprints every
  mismatch (tile/slot/value-provenance decode); `PMT_BROWSER_CHANNEL` env opt-in in
  PlaywrightMultiTest (note: real-Chrome runs poison the shared Playwright profile for
  subsequent bundled-Chromium runs - delete `%TEMP%\SpawnDev.ILGPU.PlaywrightProfile` if sweeps
  suddenly report "2/2 passed" in under a second); V8 upstream report draft at
  `SpawnDev.ILGPU/Wasm/Notes/v8-atomic-store-vanish-upstream-report-draft.md`.

**Precompiled-shaders Layer 1.** Generate a kernel's shader/binary for a target backend WITHOUT a real
device, on any host OS (build servers, CI, a dev box without WebGPU). This is the foundation for build-time
shader precompilation and a runtime shader cache (Layers 2/3, see `Plans/precompiled-shaders.md`), and it
makes "dump any kernel's generated code" a one-liner.

- **`CapabilityProfile`** - a serializable, device-independent description of the capabilities a code
  generator branches on (`Float16Native`, `Float64Native` + `Float64Mode`, `Int64Native`, `SubGroups`,
  `WarpSize`, `MaxNumThreadsPerGroup`, `MaxStorageBufferBindings`, raw `EnabledFeatures`). Reuses
  `AcceleratorType` and `F64EmulationMode` rather than introducing parallel enums; `Float64Native` gates
  whether `Float64Mode` is consulted. Includes a deterministic `ToCacheKeyString()`.
- **`CapabilityProfiles`** - named presets keyed by CAPABILITY, not browser (`WebGPUFull` =
  f16+subgroups, `WebGPUNoSubgroups` = a Firefox-class point, `WebGPUBaseline`, `WebGL2Baseline`,
  `WasmDefault`), a name registry for `[PrecompiledKernel]` resolution, and `FromAccelerator()` to snapshot
  a live device. WebGPU/WGSL is a W3C standard, so the emitted shader is browser-independent; profiles
  partition only by the feature/limit set a device exposes.
- **`ShaderCompiler.Generate(kernel, profile)`** - the static, device-free entry point. Returns a
  `GeneratedKernel` (`Source` for WGSL/GLSL, `Binary` for Wasm, plus metadata + diagnostics). Drives the
  SAME WGSL/GLSL/Wasm generators the runtime uses, fed by the profile instead of a live adapter.
- **Verified** across all three browser backends: WGSL, GLSL, and Wasm generate offline; output is
  deterministic (`(IL, profile) -> bytes` byte-identical across runs); the generate path is JS-runtime-free
  (runs on the desktop). An audit confirmed the generators contain ZERO live-device capability reads (they
  consume only the backend's profile-fed properties), locked by a cap-routing guard.
- Probe: `dotnet run --project SpawnDev.ILGPU.DemoConsole -- shader-gen`.

**Precompiled-shaders Layers 2 + 3 (build-time automation + runtime cache).** A `[PrecompiledKernel]`
attribute, an auto-imported MSBuild `.targets` + `SpawnDev.ILGPU.Precompiler` tool that emit per-kernel
shader artifacts at build time (opt-in, off by default), a lazy `ShaderArtifactManifestLoader`, and a
runtime `ShaderArtifactCache` that serves a precompiled (or warm-transpiled) artifact instead of
re-running the IL->shader transpiler. The cache key FULLY determines the generated shader -
`(kernel id, capability profile, specialization)` - where the kernel id carries generic method
arguments and a dynamic-assembly tag, and `SpecializedValue<>` kernels bypass the cache (their value is
baked into the IR upstream of the backend). A complete key is required for correctness: without it,
`DelegateSpecialization` variants and RadixSort direction/workgroup-size variants (which share one
`MethodInfo`) would collide on a cached shader and dispatch the wrong kernel. WebGPU/WGSL shader headers
emit a stable source-method name (not the per-context IR ordinal) so a precompiled artifact's bytes do
not depend on compile-order history.

**WebGPU/WebGL.** 2D-grid dispatches with `GridDim.X > 65535` auto-tile into Z (unblocks SD-Turbo
4096x4096 attention). WebGL gains scatter-based RadixSort for every key type including `Half`, plus host
`CreateScan`/`CreateReduce`; a cross-backend sub-word signed-reinterpret sign-extension bug
(`ExtractRadixBits<Half>` on negative values, WebGPU/WebGL/Wasm) is fixed. A WGSL inlined-helper f32
chain that was mistyped i32 (SD-Turbo `FusedRegBlockedLinearActivation`) is fixed. `Float16`/`Float64`/
`Int64` are reported as supported on EVERY backend (emulated where not native).

Backwards-compatible, additive only (no breaking changes) - hence the minor bump.

## 4.9.15 (2026-06-08) - `MemoryPressure.AllocateWithReclaim` pressure-aware allocation helper

Bundles forks **SpawnDev.ILGPU.Fork 2.0.13** and **SpawnDev.ILGPU.Algorithms.Fork 2.0.13**.

`accelerator.AllocateWithReclaim(allocate, reclaim, describeState)` performs a device allocation that
recovers from running out of device memory: it runs the `allocate` thunk, and if it throws (a device
out-of-memory surfaces as a backend-specific exception - a CUDA error, an OpenCL error, a WebGPU/JS
device error - NOT a single .NET `OutOfMemoryException`, so the catch is broad), it flushes pending GPU
work via `Synchronize` (so a buffer the reclaim is about to dispose is not still referenced by an
in-flight dispatch under WebGPU/WebGL command-encoder semantics), invokes `reclaim` to free reclaimable
device memory (returning the bytes freed), and retries once; if the retry still fails it throws with the
reclaimed amount and the caller's diagnostic context (the original failure as the inner exception).

It is the flush -> reclaim -> retry **mechanism** only; the eviction **policy** - which buffers are safe
to free (e.g. a pool's Returned-but-not-live buffers, never the live working set or weights) - stays in
the caller's `reclaim` callback, so a pool composes this in without surrendering its own size-bucketing,
naming, or per-dtype tracking. It pairs with `CopyFromStreamAsync` (4.9.14) for bounded streaming of large
assets to the accelerator.

## 4.9.14 (2026-06-08) - `CopyFromStreamAsync`: stream a `Stream` into a GPU buffer (zero-copy on the browser)

Bundles forks **SpawnDev.ILGPU.Fork 2.0.12** and **SpawnDev.ILGPU.Algorithms.Fork 2.0.12**. New dependency
on **SpawnDev.BlazorJS 3.5.12** (for `IJSReadStream`); the core default path is BlazorJS-independent.

`view.CopyFromStreamAsync(stream)` (typed `ArrayView<T>` / `ArrayView1D` extension, default-stream and
explicit-stream overloads) streams exactly `view.Length * sizeof(T)` bytes from a `Stream` into the buffer
in chunks (16 MiB default), throwing `EndOfStreamException` if the stream ends early (a truncated asset
surfaces instead of silently zero-padding). The core default (`MemoryBuffer.CopyFromStreamRawAsync`, the
write-side mirror of `CopyToRawAsync`) genuinely awaits `Stream.ReadExactlyAsync` into a pooled buffer and
copies each chunk - so on Cuda/OpenCL/CPU a model streaming off disk or the network no longer blocks a
thread on a synchronous read.

On the browser backends, when the source is a `SpawnDev.BlazorJS.Toolbox.IJSReadStream` (e.g. a
`BlobStream`, `ArrayBufferStream`, or `SpawnDev.WebTorrent.TorrentReadStream`) the data is read as a JS
`Uint8Array` and uploaded via `IBrowserMemoryBuffer.CopyFromJS` without ever entering the .NET/WASM managed
heap. WebGPU honors the `queue.writeBuffer` 4-byte rule (fp32 and even-count `Half` uploads, and the 16 MiB
chunk, are already 4-aligned; an odd-count `ArrayView<Half>` falls back to the managed padded path). A
plain `.NET Stream` always works via the managed path.

## 4.9.13 (2026-06-08) - WebGL `Half` RadixSort + cross-backend sub-word sign-extension fix + WebGL group-op guard

Bundles forks **SpawnDev.ILGPU.Fork 2.0.11** and **SpawnDev.ILGPU.Algorithms.Fork 2.0.11** (the `ILGPU.Algorithms/`
RadixSort change ships in the Algorithms.Fork package; consumers take all three together). The `ILGPU/` core
is unchanged in this release - the fork version is bumped only to keep the four-package bundle in sync.

### `RadixSort` with `Half` keys on WebGL - the last unsupported key type

`accelerator.CreateRadixSort<Half, ...>()` / `CreateRadixSortPairs<Half, int, ...>()` now run on WebGL, so all
of `int / uint / float / long / double / Half` sort on every browser backend (keys-only and pairs, ascending and
descending, power-of-two and arbitrary counts, up to 4M elements).

`Half` is sub-word: the WebGL backend packs two `Half` values per `R32I` texel, and the render-to-texture GPGPU
scatter (added in 4.9.x for the other WebGL key types) writes whole 32-bit texels, so it cannot move an individual
`Half`. The new path (`CreateWebGLScatterRadixSortHalf` / `...PairsHalfKey`) sorts via an **unpacked f32 working
representation** (one element per `R32F` texel - the proven float scatter path): copy-in widens each `Half` to f32
(lossless - f16 is a strict subset of f32), the f32 values are scattered, the radix bit is derived through the
canonical `ExtractRadixBits<Half>`, and copy-out narrows back to `Half`.

### Cross-backend sub-word signed-reinterpret sign-extension fix (WGSL / GLSL / Wasm)

Adding `Half` RadixSort surfaced a years-old, silently-wrong bug on **all three browser backends**. ILGPU's type
system collapses signed and unsigned sub-word integers into one `BasicValueType` (`short` and `ushort` are both
`Int16`; `sbyte`/`byte` are both `Int8`), so a signedness-reinterpret cast - `(short)someUshort`, `(ushort)someShort`,
and the `Int8` analogues - has `node.Type == targetType` and the IR **elides the `conv.i2`/`conv.u2` as an
identity conversion**. On desktop (CPU/Cuda/OpenCL) this is harmless because sub-word values live in native 16/8-bit
registers, but the three browser backends hold them zero/sign-extended in a 32-bit register, and the widening
promotion (`Int16 -> Int32`, done when a sub-word value is used in arithmetic) was emitted as identity - so the
sign extension was never applied. This silently corrupted the high bits whenever an unsigned sub-word value was
reinterpreted as signed; concretely it broke `AscendingHalf.ExtractRadixBits`'s `(short)bits >> 15` ones-complement
mask, making `Half` RadixSort wrong for **negative** values (the prior positive-only Half test masked it).

Fix: the WGSL (`WGSLKernelFunctionGenerator` + base `WGSLCodeGenerator`), GLSL (`GLSLKernelFunctionGenerator` +
base `GLSLCodeGenerator`), and Wasm (`WasmCodeGenerator`) `ConvertValue` codegen now re-extend a sub-word **source**
when widening to a wider integer (per the `SourceUnsigned` flag), not only when narrowing to a sub-word **target**.
The WebGL sign-extension uses `((x & 0xFFFF) ^ 0x8000) - 0x8000` (and the `0xFF`/`0x80` form for `Int8`) instead of
`(x << 16) >> 16`, because shifting a bit into the sign position is **undefined behavior in GLSL ES 3.0** (`0x8000 << 16`
overflows the signed int; ANGLE returned 0). Also fixed WebGL `FloatAsInt(Half)` to compress to the 16-bit f16 bit
pattern via `_f32_to_f16` (parallel to the existing f64 `f64_to_ieee754_bits` fix) instead of `floatBitsToInt` of
the f32-widened value. Desktop backends are unaffected.

### WebGL in-kernel group/warp scan & reduce now throw instead of returning silent zeros

`GroupExtensions.ExclusiveScan` / `InclusiveScan` / `AllReduce` / `Reduce` (and the `WarpExtensions` equivalents)
need the group's threads to share memory within one dispatch. WebGL's Transform-Feedback vertex shaders have no
shared workgroup memory and no barriers, so these are structurally impossible in-kernel - and the WebGL codegen had
been silently lowering them to `= 0` (the "Unmapped" method-call stub), so a consumer calling them on WebGL got 0
for every thread with no error. The codegen now **throws `UnsupportedKernelFeatureException`** for these ops (the
message points at the host `accelerator.CreateScan` / `CreateReduce`, which orchestrate multiple dispatches with the
draw-call boundary as the barrier and **do** work on WebGL, and at `RequiresSharedMemory` on `AcceleratorRequirements`),
mirroring the existing atomic/barrier "no silent garbage" guards.

## 4.9.12 (2026-06-05) - generic-math f16 kernels: `INumber<Half>` + transpilable `NumericConvert` + `Half.One` fix

Bundles forks **SpawnDev.ILGPU.Fork 2.0.10** and **SpawnDev.ILGPU.Algorithms.Fork 2.0.10** (these carry
the `ILGPU/` core changes below - consumers take all three packages together). Together these two
additions let one generic kernel (`MatMul<TW> where TW : INumber<TW>`, `TW = float | Half`) replace the
per-weight-type dedicated kernels: the operators bind via `INumber<Half>`, and the body widens the
generic weight to float for fp32 accumulation via `NumericConvert.ToFloat32`.

### `NumericConvert.ToFloat32<T>` / `ToFloat64<T>` - transpilable generic numeric converts

The C# 11 generic-math converts (`float.CreateTruncating<T>(x)`, `CreateChecked`, ...) inspect
`typeof(T)` internally to dispatch, which the ILGPU frontend cannot lower - they throw
`NotSupportedException("Class type 'System.Type' is not supported")` on **all 6 backends** (including the
`float` specialization and CPU/CUDA; it is a frontend/IR rejection, not a transpiler quirk). That blocked
generic kernels from widening a generic numeric weight to float for fp32/fp64 accumulation.

`NumericConvert.ToFloat32<T>(T)` / `ToFloat64<T>(T)` (in `ILGPU`) are frontend convert-intrinsics: the
frontend intercepts each call and emits the concrete per-type GPU convert for the instantiated `T` (the
same `(float)Half` / identity-for-`float` / `(float)int` cast ILGPU already lowers via `[ConvertIntrinisc]`),
with no `typeof`. So a generic `K<Half>` monomorphizes to the exact same shader/machine code as a
hand-written half kernel. Verified on all 6 backends via `NumericConvert_GenericWeightKernel_Transpiles`,
which runs the same generic kernel source with `TW = Half` (Half->float convert) and `TW = float`
(identity), FP32-reference exact.

### `ILGPU.Half` now implements `INumber<Half>` / `ISignedNumber<Half>` (C# 11 generic math)

A consumer building f16-native weights hit "generic-math kernels fail everywhere with `BitCast`".
Root cause: `ILGPU.Half` implemented only `IEquatable`/`IComparable`, **not** `INumber<Half>`. So a
generic-math kernel (`where T : INumber<T>`) over Half could not bind to the kernel-native type and
was forced onto `System.Half`, whose `INumber` members lower to a `BitCast` that fails codegen
across backends.

Fix: `ILGPU.Half` now implements `INumber<Half>` + `ISignedNumber<Half>`. The existing FP32-based
`[MathIntrinsic]`/`[CompareIntrinisc]` operators (`+ - * /`, comparisons, `Abs`, the `Is*`
predicates) satisfy most members; the rest (`%`, `++`, `--`, unary `+`, identities,
`Clamp`/`CopySign`/`Max`/`Min`/`Sign`, conversions, parse/format) delegate to the transpilable FP32
path. The frontend already resolves static-abstract generic-math dispatch to Half's concrete
intrinsic operators, so generic-math kernels transpile with **no `BitCast`** - verified 9/9 on every
backend (WebGPU/WebGL/Wasm/CUDA/OpenCL/CPU) with the standard `where T : INumber<T>` constraint via
`GenericMathHalf_Transpiles` (operators + `T.One` + `T.Zero` + `T.Abs` + `T.Clamp`, FP32 reference).

### `Half.One` was epsilon (`0x1`), not 1.0 (`0x3C00`)

Surfaced by the above: `HalfConversion.tt` generated `One = new Half(Assemble(false, 0, 1))` - the
same args as `Epsilon` (the doc comment was even copy-pasted from `Zero`: "positive zero"). The only
use is the bool->Half conversion in `IR/Construction/Convert.cs` (`true ? Half.One : Half.Zero`), so
**`(Half)true` produced epsilon instead of 1.0**. Fixed in the `.tt` source
(`Assemble(false, (1 << (ExponentBits - 1)) - 1, 0)` = `0x3C00`) and the regenerated `.cs`. Full PMT
sweep 3137 pass / 0 fail / 207 skip - zero regressions.

## 4.9.11 (2026-05-31) - Math.Clamp in kernels on all backends + async browser parity

Bundles forks **SpawnDev.ILGPU.Fork 2.0.8** and **SpawnDev.ILGPU.Algorithms.Fork 2.0.8** (both
carry the `ILGPU/` core changes below - consumers must take all three packages together).

### `Math.Clamp` now compiles and runs in kernels on all 6 backends

`System.Math.Clamp(value, min, max)` inlines `throw ThrowMinMaxException(...)`, which the IL
frontend cannot lower to IR. On WebGPU / WebGL / Wasm this failed at kernel PreCompile with
`InternalCompilerException -> NotSupportedException('Throw')`. The pre-existing backend-level
redirect fired too late (it runs in the IR Intrinsics pass, after the frontend already tried to
lower the throwing body).

Fix: `Math.Clamp(T,T,T)` is now remapped at the IL frontend (`RemappedIntrinsics`) to the
throw-free `IntrinsicMath.Clamp` (`= Max(Min(value, max), min)`, built on the `[MathIntrinsic]`
Min/Max) before inlining - the same robust path `Math.Min`/`Max`/`Abs` already use. Covers all 10
`IntrinsicMath`-supported types (sbyte/short/int/long, byte/ushort/uint/ulong, float, double).
`MathF` has no `Clamp` overload, so none is remapped. Verified GREEN on WebGPU, WebGL, Wasm, CPU,
CUDA, OpenCL via `MathClampIntTest` / `MathClampFloatTest`.

### Async browser parity - overridable core async primitives

`Synchronize()` cannot block on the single Blazor thread, so on Wasm/WebGL it only reaps completed
tasks and on WebGPU only flushes the encoder - none of them drain in-flight work. Any immediate
buffer op after an unawaited dispatch raced the workers (Wasm read stale, WebGPU sync GPU->CPU
`CopyTo` threw).

- `Accelerator.SynchronizeAsync()` / `AcceleratorStream.SynchronizeAsync()` are now `virtual` in
  core; Wasm/WebGPU/WebGL override to their real async waits (the core `AcceleratorStream` version
  was previously a non-virtual `Task.Run(synchronizeAction)` - fake on Wasm).
- `MemoryBuffer.CopyToRawAsync(stream, offset, length)` is now `virtual` in core, exposed to
  consumers as `ArrayView<T>.CopyToCPUAsync(stream)`. Per-backend overrides do a true drain +
  readback.
- `ReductionExtensions.ReduceAsync` (in `ILGPU.Algorithms`) was `Task.Run(sync Reduce)` - threw on
  WebGPU / returned stale on Wasm. It now uses the async primitives. The synchronous `Reduce`->scalar
  overloads throw a clear `NotSupportedException` on Wasm/WebGL/WebGPU instead of returning stale data.
- New `ArrayView<T>.MemSetToZeroAsync()` - async sibling of `CopyFromAsync`.

### Wasm: TensorView + Half struct-param dispatch

`TensorView<T>`-shaped body structs with trailing `Half` fields now serialize and dispatch
correctly on Wasm (struct-with-view IR-layout serialization + Float16 path). Plus residual large-sort
hardening + diagnostics (the rare heavy-duplicate multi-pass race remains under investigation).

### WebGL: nested-struct hoisted init via per-field constructors

Nested struct hoisted initialization (e.g. BVH ray traversal) now emits per-field constructors;
PointerType hoists as int.

### Opt-in Wasm host-buffer race detector

`WasmMemoryBuffer.DetectHostBufferRaces` (default false) makes the synchronous host ops throw if the
buffer has an in-flight dispatch - enable it in a sweep to enumerate any remaining sync-readback race
sites that the async APIs replace.

## 4.9.10-local.12 (2026-05-28) - Wasm/WebGL Float16 constant codegen fix

### Wasm + WebGL: `PrimitiveValue` for `Float16` must not use `Float32Value`

`Float16` IR constants store raw half bits in `PrimitiveValue.rawValue`. Wasm codegen promoted them to `f32` via `Float32Value`, which reinterprets those bits as IEEE-754 single precision (garbage near zero). Kernels that assigned `(Half)1.5f` to `ArrayView1D<Half>` or `TensorView<Half>` wrote zeros while float paths worked.

- `WasmCodeGenerator.GenerateCode(PrimitiveValue)`: emit `(float)value.Float16Value` when `BasicValueType == Float16`.
- `GLSLCodeGenerator.GenerateCode(PrimitiveValue)`: same fix for WebGL.

### Verification

- `WasmTests.ML_ArrayView1D_Half_OneBuffer_Write`, `ML_ArrayView1D_Half_TwoBuffer_Sanity`, `ML_TensorView_Half_RoundTrip_CrossAssembly` pass.
- `WebGLTests.ML_TensorView_Half_RoundTrip_CrossAssembly` pass.

## 4.9.10 (2026-05-28) - Wasm residual large-sort race fix (scan/broadcast hardening)

### Wasm: Group.Broadcast now validates per-group publish with an atomic tag handshake

Fixes the residual descending-sort corruption that persisted after earlier dispatcher/barrier work and amplified under heavy external CPU contention (Fallout76 repro). The core issue manifested as occasional stale shared-slot consumption around scan + broadcast phases in large multi-group RadixSort workloads.

`WasmKernelFunctionGenerator.GenerateCode(Broadcast)` now allocates two shared-memory slots per broadcast:

- **value slot** - the broadcast payload
- **tag slot** - an i32 group tag (`globalIdx / groupDimX`)

Emit pattern:

1. origin thread atomically stores value to the value slot
2. origin thread atomically stores group tag to the tag slot
3. barrier
4. all threads spin on atomic tag load until it equals expected group tag
5. all threads atomically load the value slot
6. barrier

This prevents consuming stale slot contents from a previous group when timing/scheduler pressure is high.

### Verification

- Targeted Wasm tests (all pass): `ScanBroadcastIsolationTest`, `GroupBroadcastDiagTest`, `RadixSortRepeatedResortTest`, `RadixSortDescending1_4MTest`, `RadixSortDescendingOddCountTest`, `RadixSortDescending4MTest`.
- Full Wasm sweeps on patched tree: **459 pass / 0 fail / 4 skip** (run twice).
- FO76 contention repro (two concurrent full sweeps): **1664 pass / 0 fail / 149 skip** on both runs, `RunState=Done`.

### Scope

- Pure SpawnDev.ILGPU wrapper/codegen change.
- Fork dependencies unchanged (`SpawnDev.ILGPU.Fork` / `SpawnDev.ILGPU.Algorithms.Fork` remain `2.0.7`).

## 4.9.9 (2026-05-24) — WebGPU scalar-slot drift fix, WebGL GPU→GPU copy fix, new `CopyFromAsync`, Wasm barrier verdict

Batches the three browser-backend fixes published locally as `4.9.9-local.1/2/3` plus the Wasm wait/notify barrier re-validation. Forks unchanged (`SpawnDev.ILGPU.Fork` / `SpawnDev.ILGPU.Algorithms.Fork` stay `2.0.7`) — these are pure SpawnDev.ILGPU codegen/runtime changes.

### WebGPU: scalar-slot drift for trailing scalars after body-struct params (ML TensorView unblock)

Kernels whose signature placed plain scalar params (`float`, `float`, `int`, …) **after** one or more body-struct params (e.g. two `TensorView<>`-shaped structs) emitted those trailing scalars at the wrong `_scalar_params` indices. Two sides disagreed:

- `WGSLKernelFunctionGenerator.SetupParameterBindings` `continue`d on body-struct params without advancing `scalarSlotOffset`, so the trailing scalars landed at `_scalar_params[0..2]`.
- `GenerateHeader` correctly assigned them slots 10/11/12.

Both sides now advance the scalar-slot counter identically per param, and `WebGPUAccelerator`'s runtime arg lookup accounts for body-struct params expanding into N `FlattenStructFields` slots. This was the root cause of the ML Phase 2 TensorView `/depth` flat-blue regression that had been papered over with a revert. WebGPU full sweep after the fix: **606 pass / 0 fail / 7 skip**. Repro tests in `BackendTestBase.Tests24.TensorViewStructParam.cs`. GitHub commits `d5154c6` + `4d8db3a`.

### WebGL: GPU→GPU `CopyTo`/`CopyFrom` read stale CPU-side data

WebGL→WebGL copies read from the main-thread `_backingArray`, which is **never refreshed** after a kernel Transform Feedback write — only the worker's `entry.data` (in the OffscreenCanvas worker) holds the canonical post-kernel bytes. So `dstBuf.View.CopyFrom(kernelOutputView)` returned all zeros. This surfaced as the "`MemoryBuffer2D<T>.BaseView` kernel-write silently zeros" symptom blocking the ML TensorView migration on WebGL — but the 2D angle was a red herring; the same bug fired on `Allocate1D<T>` outputs staged through `CopyFrom`. Fix: route WebGL→WebGL copies through a new worker-side `copyBuffer` message that copies between worker `entry.data` arrays and re-uploads the destination texture; the stale `_backingArray` is no longer touched. WebGL full sweep: **484 pass / 0 fail / 144 skip**. GitHub commit `bb26aa6`.

### New: backend-agnostic `CopyFromAsync` extension

New `CopyFromAsync` on `ArrayView<T>`, `ArrayView1D<T,TStride>`, and `MemoryBuffer1D<T,TStride>` — the async mirror of the sync `CopyFrom`, available on all 6 backends. On Wasm it awaits the source/destination accelerator's pending kernel dispatches (`SynchronizeAsync`) before issuing the copy; on WebGPU/WebGL/CUDA/OpenCL/CPU the drain is a no-op since their command encoder / GL worker queue / accelerator stream already serialize the copy after pending work.

This closes a Blazor-WASM-only race: the single-threaded main thread cannot block, so `WasmAccelerator.SynchronizeInternal()` is intentionally a no-op, leaving the sync void `CopyFrom` with no ordering guarantee against in-flight worker dispatches (it read `SharedArrayBuffer` mid-write → stale/partial bytes). Use `CopyFromAsync` for GPU→GPU copies that follow an unawaited kernel dispatch in async code, mirroring `CopyToHostAsync`'s implicit-sync contract. **14/14** across all 7 backend test classes (`CopyFromAsync_After_KernelWrite_NoExplicitSync` + sync sibling). GitHub commit `575237f`.

### Wasm: wait/notify dispatcher barriers re-confirmed to race on V8 (spin-wait stays)

Re-validated the rc.25/rc.27 fallback from `memory.atomic.wait32`/`notify` dispatcher barriers to pure spin. With the new default-off `WasmBackend.UseWaitNotifyBarriers` flag ON (dispatcher phase + group barriers converted to `notify(INT_MAX)` + `wait32(1ms, spurious-wakeup defense)`), large multi-group RadixSorts corrupt on current Chrome (1.4M: 1067 sort-order violations, 500K: 187, 1M: duplicate keys) while small single-group sorts pass. This is a memory-visibility failure, not timeout logic — our codegen is seq_cst-correct — so it's a V8 linear-memory wait/notify ordering bug (chromium#490434403 family). The April "275-local spill" theory is disproven: the barrier lives in the ~38-local dispatcher and still races. Pure spin avoids the buggy futex path and remains correct. The flag is retained, **default false**, purely as a one-flip re-test harness for when a future V8 ships a FutexEmulation fix. Guard test: `WasmTests.WasmWaitNotifyBarriersDefaultOffTest`. Full investigation: `Plans/wasm-waitnotify-still-races-2026-05-24.md`. GitHub commit `cd163d3`.

## 4.9.8 (2026-05-23) — WebGL device probe no longer leaks a context per registration

### WebGLDevice constructor was leaking one WebGL2 context per registration

`WebGLDevice` is constructed (via `WebGL()` builder extension / `AllAcceleratorsAsync()`) for every page that probes available accelerators, even when the app never selects the WebGL backend. The constructor created a 1×1 `OffscreenCanvas` plus a `WebGL2RenderingContext`, read capability values (max texture size, max UBO size, max TF components, renderer string, vendor string) into fields, then **stored the canvas+context in fields and never read them again**. Browsers throttle WebGL contexts (~16 per page on Chromium); apps with many demo pages or repeated context creation hit "too many active WebGL contexts" warnings.

The fix: the probe canvas and context are now `using`-scoped inside the constructor and disposed before it returns. All capabilities are still cached. Per-accelerator contexts are unchanged — `CreateContext()` still mints fresh canvas + context per `WebGLAccelerator` instance, owned by that accelerator and disposed when it disposes.

Surfaced by Captain on the SpawnDev.ILGPU.ML demo: navigating between WebGPU-backed demo pages produced a Chrome console warning about too many WebGL contexts despite WebGL never being selected.

## 4.9.7 (2026-05-22) — WebGPU pow negative-base fix

### WebGPU: pow(negative_base, runtime_exponent) now returns correct result (not NaN)

WGSL's `pow(x, y)` is undefined for `x < 0` and returns NaN. The rc.21 WebGL fix applied a runtime-safe guard (static constant exponents get expanded to multiplications; runtime exponents get a branch), but the WGSL paths in `WGSLKernelFunctionGenerator.cs` and `WGSLCodeGenerator.cs` were still emitting raw `pow(left, right)`.

The guard is now applied to all three WGSL pow emission sites:

```wgsl
pow(abs(base), exp) * select(1.0, -1.0, (base < 0.0) && ((abs(exp) % 2.0) >= 1.0))
```

Note: uses `abs(exp) % 2.0` instead of `exp % 2.0` because WGSL `%` is the IEEE remainder (can be negative for negative `exp`), while the even/odd test requires a non-negative result. Matches GLSL's `mod(exp, 2.0)` behavior for all real-world ONNX exponent values.

Surfaced by `Tests23_PowNegativeBase_ExponentFromBuffer_NoNaN` (`pow(-0.037, exp_from_buffer=2)` → NaN on WebGPU). Both WebGPU pow tests pass.

## 4.9.6 (2026-05-22) — PTX vector memory intrinsics + CUDA register fix

### PTX vector memory intrinsics (ILGPU.Algorithms.PTX)

New `PTXMemory` class in `ILGPU.Algorithms.PTX` namespace exposes explicit PTX vector memory operations for CUDA kernels. These generate the NVIDIA PTX instructions `ld.v2.f32`, `ld.v4.f32`, `st.v2.f32`, `st.v4.f32` directly, enabling peak-bandwidth coalesced memory access on all Ampere/Turing/Volta and newer GPUs.

- `PTXMemory.LoadF32x2(ref float)` / `LoadF32x4(ref float)` - vectorized load returning `Float2` / `Float4`
- `PTXMemory.StoreF32x2(ref float, Float2)` / `StoreF32x4(ref float, Float4)` - vectorized store from struct
- `PTXMemory.StoreF32x2(ref float, float, float)` / `StoreF32x4(ref float, float, float, float, float)` - scalar-argument forms
- `ArrayView<float>` convenience overloads for all of the above (index-based instead of ref)
- New `Float2` and `Float4` readonly structs (`StructLayout.Sequential`)

These are CUDA-only; calling them on non-PTX backends throws `NotImplementedException`. Contributed by `ilehtoranta` (PR #4).

### ArrayView vectorized load/store helpers

New extension methods in `ILGPU.Runtime.ArrayViewExtensions`:

- `ArrayView<T>.LoadVectorized<T, TVector>(long elementIndex, int alignmentInBytes)` - loads a struct `TVector` at the given element index with explicit alignment hint (uses `AsAligned` + `Cast`)
- `ArrayView<T>.StoreVectorized<T, TVector>(long elementIndex, TVector value, int alignmentInBytes)` - stores a struct at the given element index with alignment hint
- `ArrayView<T>.CastAligned<T, TOther>(int alignmentInBytes)` - aligned cast convenience wrapper
- `ArrayView1D<T,Dense>` overloads for all of the above delegating to `BaseView`

### CUDA: DefaultMaxRegistersPerThread reverted to 0 (Discussion #5)

`CudaAccelerator.DefaultMaxRegistersPerThread` changed from `255` back to `0` (pre-rc.24 behavior). With `255`, ptxas treated the limit as a permissive ceiling and chose higher-register code paths on normal kernels (e.g., 94 registers instead of 42), cutting occupancy in half and degrading throughput. Default `0` lets ptxas apply its occupancy heuristics as designed. Set to `255` explicitly only if a kernel overflows with `CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES`. Reported by `ilehtoranta` (Discussion #5).

### System.Numerics.BitOperations: hardware GPU intrinsics

`RemappedIntrinsics.RegisterBitOperationsRemappings()` now maps `System.Numerics.BitOperations.LeadingZeroCount`, `PopCount`, and `TrailingZeroCount` to the hardware-backed `IntrinsicMath` methods (annotated with `[MathIntrinsic(CLZ/PopC/CTZ)]`) instead of the software `IntrinsicMath.BitOperations` fallbacks. On all hardware-capable backends these now lower to native GPU instructions.

## 4.9.5 (2026-05-22) — Stable release

Stable promotion of rc.25 through rc.28 plus local.17 and PMT infrastructure fixes. All 6 backends (WebGPU, WebGL, Wasm, CUDA, OpenCL, CPU) pass the full test sweep with zero real failures.

### What's new since 4.9.4

- WebGPU direct-param coalesce: kernels with >9 `ArrayView` parameters no longer hit Chrome's 10-binding limit
- WGSL/WebGL codegen correctness for `[NoInlining]` helpers with 64-bit indices, sub-word ArrayViews, and cross-block pointer LEAs
- WebGL multi-view body-struct kernel parameter decomposition (rc.25-26)
- WebGPU body-struct output field exclusion from coalesce (rc.27)
- IR Inliner cumulative-IL budget: kernels with deep call graphs (VP9 entropy walker, etc.) no longer produce 50K+ local Wasm/WGSL functions that crash browser compilers
- PMT test discovery parser fix: prevents initialization console output from becoming phantom test names

See rc.25, rc.26, rc.27, rc.28 and local.5-17 entries below for per-fix details.

## 4.9.5-rc.28 (2026-05-05) — WebGPU/WebGL codegen correctness + IR Inliner cumulative budget

Nuget.org build bundling local.5 through local.16. Zero real test failures across all 6 backends (269 pass / 4 skip / 0 fail).

### WebGPU: direct-param coalesce (local.5-6)

Kernels with more than 9 `ArrayView` parameters previously hit Chrome's 10-binding limit at dispatch time. Direct-param coalesce groups same-typed input-only `ArrayView` kernel parameters into a single shared storage buffer binding when the raw count would exceed the limit. v1 covers `i32`/`u32`/`f32`; v2 adds sub-word types (`Int8`/`UInt8`/`Int16`/`UInt16`/`Float16`) packed via `array<atomic<u32>>` with element-count offsets. Closes Tuvok's "11 storage buffer bindings, device max 10" on the AV1 walker.

### WGSL: i64 offset and shift codegen in helper functions (local.7-9)

Three sequential fixes closing WGSL compilation errors in kernels that use `[NoInlining]` helpers with 64-bit array indices:

- **LEA i64 wrap** (`local.7`) - `WGSLFunctionGenerator.GenerateCode(LoadElementAddress)` now mirrors the kernel-side wrap at `WGSLKernelFunctionGenerator:4445`; detects `Int64` offset and wraps with `i64_to_i32(...)`. Closes `var v_X : i32 = vec2<u32>` Naga error from long `cdfBase` offsets.
- **i64 shift dispatch** (`local.8`) - `WGSLCodeGenerator.GenerateBinOp` shift branch routes emu_i64/emu_u64 LHS through `i64_shl`/`i64_shr`/`u64_shr` instead of raw `>>`. Closes `vec2<u32> >> u32` Naga error.
- **Sub-word LEA cross-block hoist** (`local.9`) - sub-word LEA `var v_X : i32` was block-scoped; cross-block uses failed Naga with "unresolved value". Fix: hoist to function scope via deferred-decl list when LEA is in `_crossBlockPointers`. Also adds defensive base `BinaryArithmetic` emu_i64 dispatch so helper-side `long a + long b` routes through library helpers instead of emitting component-wise `vec2<u32>`.

### WGSL: helper-side monomorphization + cross-case substitution (local.10-11)

- **Bug D phase 7 - helper signature monomorphization** (`local.10`) - `NoInlining` helpers that take `ArrayView` parameters from shared or local address spaces now get a separate WGSL binding per address space. Kernel scans `MethodCall` sites, records `(param, addressSpace)` pairs into a shared dict; helper signature emit reads from the dict. Closes `ptr<workgroup>` vs `ptr<storage>` Naga rejection at call sites.
- **Cross-case substitution** (`local.11`) - second-pass post-process in `WGSLCodeGenerator` text-substitutes `*v_X` with the full deref expression for complex pointer LEAs that span switch-case blocks in the helper state machine. Closes "unresolved value" errors on multi-block helpers with pointer arithmetic.

### WebGPU/WebGL: GroupDimX clamp + explicit-launch param offset (local.12)

- **Group.DimX clamp** - `GroupDimensionValue` X-dim emit overridden to `i32(min(workgroup_size.x, _ilgpu_user_dim))` so auto-grouped kernels with fewer elements than workgroup size don't read out-of-bounds. Closes `Tests23_GroupDimX_Clamps_To_Extent_OnUnitDispatch` on WebGPU/WebGPUNoSubgroups.
- **WebGL explicit-launch param offset** - `KernelParamOffset` dynamic detection mirrors WGSL; `WebGLAccelerator.MarshalArguments` glslParamOffset alignment fixed. Closes `Tests23_RegisterHeavyBody_ExplicitOneByOne` on WebGL.

### WGSL: helper-side emu-64 ArrayView raw u32 storage (local.13)

Helper function signatures for `ArrayView<long>`/`<ulong>`/`<double>` parameters now emit `array<u32>` matching the kernel's raw-bits binding. LEA/Load/Store in helpers mirror the kernel's stride=2 raw u32 access pattern. Closes Tuvok walker L44452 fn-def call-site type mismatch ("expected `array<u32>`, got `array<i64>`").

### WebGL: i64 shift dispatch + emulation library forward declarations (local.14)

- **i64 shift dispatch** - `GLSLCodeGenerator.GenerateBinOp` now routes `uvec2` LHS with `Int64` BasicValueType through `i64_shl`/`i64_shr`/`u64_shr` GLSL helpers instead of raw component-wise `uvec2 >> int`. Closes silent-wrong-output on kernels with 64-bit shift in helpers.
- **Helper emulation library forward declarations** - ~30 prototype forward declarations emitted at the top of the helper builder so `i64_shr` and friends resolve before the library definition appears later in the merged output. Closes "no matching overloaded function found" linker error.

### IR Inliner: cumulative IL budget (local.16-17)

ILGPU's `Inliner.SetupInliningAttributes` in Aggressive mode (the default) previously inlined every method regardless of size. For kernels with deep call graphs (e.g. Tuvok's VP9 `EncodeFrameKernel` - recursive partition tree + bool-coder helper graph), this produced a single Wasm function with 52,012 locals and 750 KB of instruction bytes. V8's TurboFan and Naga both reject beyond ~50K locals; the result was a compile-time crash inside the browser, not a runtime error.

- **local.16** - Per-function cap: `MaxNumILInstructionsAggressiveCap = 1024`. Methods over the cap get `MethodFlags.FunctionDefinition` (emitted as a WGSL `fn` / Wasm function call, not inlined). `[AggressiveInlining]` and ILGPU-internal helpers bypass the cap via `MethodFlags.ForceInline`.
- **local.17** - Cumulative budget: `cumulativeInlinedIL` seeds from the kernel's own IL count; non-`ForceInline` calls that would push the running total past 16384 are left as fn-defs. This handles the VP9 fan-out case (4-deep partition tree, 50K+ IL when fully inlined) where every individual helper was under the per-function cap but the total exploded. Regression test `Tests23_DeepInlineTree_BudgetDoesNotBreakCorrectness` locks down correctness under the budget.

## 4.9.5-local.17 (2026-05-05) — IR Inliner cumulative-IL budget (closes Tuvok codecs Wasm)

Local-feed-only build. See rc.28 entry above for full description of the inliner cumulative budget mechanism.

## 4.9.5-local.16 (2026-05-05) — IR Inliner aggressive-mode IL instruction count cap

Local-feed-only build. See rc.28 entry above for description.

## 4.9.5-local.15 (2026-05-05) — version bump + release notes

Local-feed-only bump. No code changes beyond version metadata.

## 4.9.5-local.14 (2026-05-05) — WebGL i64 shift dispatch + helper emulation-library forward decls

Local-feed-only build. See rc.28 entry above for full description.

## 4.9.5-local.13 (2026-05-05) — WGSL helper-side emu-64 ArrayView raw u32 storage

Local-feed-only build. See rc.28 entry above for full description. Closes Tuvok walker L44452.

## 4.9.5-local.12 (2026-05-05) — WebGPU GroupDim X-clamp + WebGL explicit-launch param offset

Local-feed-only build. See rc.28 entry above for full description.

## 4.9.5-local.11 (2026-05-05) — WGSL helper-side cross-case substitution for complex pointer LEAs

Local-feed-only build. See rc.28 entry above for full description.

## 4.9.5-local.10 (2026-05-05) — Bug D phase 7 helper-side cross-block hoist + monomorphization

Local-feed-only build. See rc.28 entry above for full description.

## 4.9.5-local.9 (2026-05-05) — WGSL sub-word LEA cross-block hoist + defensive emu_i64 BinaryArithmetic

Local-feed-only build. See rc.28 entry above for full description.

## 4.9.5-local.8 (2026-05-05) — WGSL i64 emulation library shift dispatch

Local-feed-only build. See rc.28 entry above for full description.

## 4.9.5-local.7 (2026-05-05) — WGSL helper-side LEA i64 offset wrap

Local-feed-only build. See rc.28 entry above for full description.

## 4.9.5-local.6 (2026-05-05) — WebGPU direct-param coalesce v2 (sub-word)

Local-feed-only build. See rc.28 entry above for full description.

## 4.9.5-local.5 (2026-05-05) — WebGPU direct-param coalesce v1 (i32/u32/f32)

Local-feed-only build. See rc.28 entry above for full description.

## 4.9.5-local.4 (2026-05-05) — Wasm: explicit-launch body-struct kernel implicit-index detection + safer struct serialization

Local-feed-only build. Closes `WasmTests.Tests23_RegisterHeavyBody_ExplicitOneByOne_NoLaunchFailure`
(`MarshalDirectiveException: Type ILGPU.Util.DisposeBase ... must have a StructLayout attribute`).

### Root cause

Two interacting failures, both in WasmKernelFunctionGenerator parameter setup +
WasmAccelerator dispatcher fallback:

1. **`hasImplicitIndex` mis-classification.** `WasmKernelFunctionGenerator.SetupParameters` checked `IndexType != IndexType.None && !IsViewType(parameters[0].Type)` to decide whether `Method.Parameters[0]` was an implicit Index. For an explicit-launch kernel `LoadStreamKernel<TBody>` whose first user parameter is a multi-view body struct (12 ArrayView<int> fields):
   - `entryPoint.IndexType == IndexType.KernelConfig` (not `None`).
   - `IsViewType(body)` returns false (multi-view).
   - So `hasImplicitIndex` was true and `startIdx = 1`. The body's parameter loop ran `for (int i = 1; i < 1; i++)` — never executed. `_paramInfos` stayed empty.

2. **Dispatcher fallback used `Marshal.StructureToPtr`.** With empty `paramInfos`, the dispatcher's IR-aware struct-serialization path at `WasmAccelerator.RunKernelAsync:1115` failed its `irLayout != null && irLayout.Count > 0 && irStructSize > 0` gate and fell through to `Marshal.StructureToPtr(value, ...)`. ArrayView<T>'s `Buffer` field is a `MemoryBuffer` reference, which derives from `AcceleratorObject` -> `DisposeBase` — none have `[StructLayout]`. The CLR marshaler walked up the inheritance, hit `DisposeBase`, and threw.

### Fix

1. **`LooksLikeIndexType` shape check.** New helper in WasmKernelFunctionGenerator that requires `parameters[0]` to actually look like an index type (PrimitiveType for Index1D/LongIndex1D/KernelConfig, or StructureType with exactly N Int32 leaf fields where N matches `entryPoint.IndexType`'s dimensionality for Index2D/Index3D). Multi-view body structs return false. The `hasImplicitIndex` check now AND's against this — multi-view body structs as `parameters[0]` correctly resolve to `startIdx = 0`, the loop runs once, and paramInfos contains the body's struct layout.

2. **Unsafe.Write everywhere.** Replaced the `Marshal.StructureToPtr` fallback branch with `Unsafe.Write` (which was previously gated on `IsGenericType`). Unsafe.Write is layout-agnostic — works for any value-type struct including those with class-reference fields. Defense in depth: if a future code path falls through to this fallback again, it won't crash with a marshaling exception (though the kernel-side bytes will be wrong without view-pointer patching, signaling a different bug to investigate). The IR-aware path remains the primary serialization route.

### Verified

- `WasmTests.Tests23_RegisterHeavyBody_ExplicitOneByOne_NoLaunchFailure`: PASS (was FAIL `MarshalDirectiveException`).
- `WasmTests.Tests23_RegisterHeavyBody_UnitExtent_NoLaunchFailure`: PASS.
- `WasmTests.Tests23_RegisterHeavyBody_LargeExtent_Parallel`: PASS.
- `WasmTests.Tests23_OnlyShortBodyStruct`: PASS.
- `WasmTests.Tests23_HostWriteVsQueuedDispatchRace`: PASS.
- `WasmTests.Tests23_DecodeUint_LongForm_CompileSmoke`: PASS.
- `WasmTests.AlgorithmRadixSortPairsIntTest`: PASS.
- `WasmTests.AlgorithmRadixSortNonPairsIntTest`: PASS.
- 8/8 across the targeted regression filter, 0 failures.

## 4.9.5-local.3 (2026-05-05) — Wasm: lazy per-HWC snapshot fixes RadixSort regression + perf

Local-feed-only build. Fixes the RadixSort multi-pass data-corruption regression
(TJ report 2026-05-05; tests `WasmTests.AlgorithmRadixSortNonPairs{Int,Float}Test`
"got 32 expected 1" — input order returned unchanged) AND the StyleMosaic ML-weight
5GB-allocation perf regression in ONE coherent mechanism.

### Root cause

The eager queue-time snapshot path introduced in `4222bef`/`fab13fd` (rc.11) and
extended in `2fa321f` (rc.13) had two interacting failures:

1. **Cached pre-write data pinned across GPU writes.** Multi-pass kernels that sort
   in-place (RadixSort) queue back-to-back dispatches with no host writes between.
   The cache check `_lastSnapshottedGpuWriteSeq` in `GetOrCreateSnapshotForDispatch`
   ran AT QUEUE TIME, before the previous dispatch's task had executed and bumped
   `_gpuWriteSeq`. So pass-2's snapshot capture happened with `_gpuWriteSeq` still
   at the pre-pass-1 value and returned the cached pre-pass-1 snapshot. Pass-2's
   copy-IN replayed the original input. Final read returned input order unchanged.

2. **Eager allocation for read-only buffers.** Every dispatch's queue-time scan
   allocated a fresh SharedArrayBuffer the first time a buffer was referenced
   (and re-allocated whenever `HostWriteCounter` advanced). For ML pipelines
   uploading weights once and reading 100+ times, the 50MB weight buffer was
   re-snapshotted 100 times × no perf benefit since weights never change. Data's
   StyleMosaic 11+ minute hang at rc.13 was 5GB of wasted SAB allocations.

### Fix: lazy per-HWC snapshot tier

`WasmMemoryBuffer` now tracks dispatch intents instead of taking eager snapshots:

- **At RunKernel queue time (sync):** each ArrayView arg's underlying buffer
  registers a dispatch intent. The intent records the current
  `HostWriteCounter` value (qhwc). NO bytes are copied at this point.
- **At any host-write path (CopyFromHost / CopyFromJS / CopyFrom):** `PrepareHostWrite`
  is called BEFORE the SharedBuffer is mutated. If at least one dispatch intent is
  pending and no snapshot exists at the current HWC tier, the CURRENT (pre-write)
  SharedBuffer is captured into a fresh SAB keyed by HWC. Refcount = number of
  pending intents at that moment (every pre-write intent shares this tier).
- **At dispatch start (copy-IN):** if the buffer has a snapshot tier matching the
  dispatch's qhwc AND `HostWriteCounter > qhwc`, copy-IN reads from the snapshot.
  Otherwise reads SharedBuffer directly (which carries every prior dispatch's
  copy-OUT data — exactly what multi-pass RadixSort needs).
- **At dispatch end (copy-OUT):** buffers whose copy-IN read from a snapshot have
  their copy-OUT skipped (writing the snapshot data back to SharedBuffer would
  clobber the host write that subsequent dispatches need). All other buffers
  copy-OUT normally.
- **At dispatch completion:** `CompleteDispatchIntent(qhwc)` decrements the tier's
  refcount; the SAB is released when the last referencer completes. All tiers are
  released when the buffer's pending-intent count returns to zero.

### Perf characterization

- **ML weight reuse (StyleMosaic 102-dispatch pipeline):** `CopyFromCPU(weights)`
  fires once with no pending intents → no snapshot. 102 subsequent dispatches
  register and complete intents at the same HWC → no host writes → no snapshot
  ever materialized → ZERO snapshot allocations. (Was 5GB pre-fix.)
- **Multi-pass RadixSort:** all passes register intents at qhwc=initial-HWC.
  No host writes during sort → no snapshot. Each pass's copy-IN reads SharedBuffer
  carrying the prior pass's copy-OUT data. Each pass's copy-OUT writes back.
- **Host-write race (Tests23_HostWriteVsQueuedDispatchRace):** D1 queued at HWC=1.
  CopyFromCPU triggers `PrepareHostWrite` → tier @ HWC=1 captured. HWC bumps to 2.
  D2 queued at HWC=2 — no tier @ HWC=2. D1 reads tier[1] (pre-write data). D1's
  copy-OUT skipped for the snapshot-sourced buffer (preserves SharedBuffer = 200).
  D2 reads SharedBuffer = 200. Both dispatches see the data they queued with intent for.

### Verified

- `WasmTests.AlgorithmRadixSortNonPairsIntTest`: PASS (was FAIL "got 32 expected 1").
- `WasmTests.AlgorithmRadixSortNonPairsFloatTest`: PASS (was FAIL "got 128 expected 2").
- `WasmTests.AlgorithmRadixSortPairsIntTest`: PASS.
- `WasmTests.Tests23_HostWriteVsQueuedDispatchRace`: PASS (snapshot defense + copy-OUT skip both wired).
- (Plus broader RadixSort + body-struct + sub-word sweep — see DevComms publish-log row.)

### Files

- `SpawnDev.ILGPU/Wasm/WasmMemoryBuffer.cs` — lazy snapshot mechanism replacing the
  eager `GetOrCreateSnapshotForDispatch` / `_gpuWriteSeq` / `NotifyGpuWrite` API.
- `SpawnDev.ILGPU/Wasm/WasmAccelerator.cs` — RunKernel registers intents (was: eager
  snapshots); copy-IN tracks per-buffer "read from snapshot" set; copy-OUT skips
  those at write-back; finally-block completes intents.

## 4.9.5-local.2 (2026-05-05) — Wasm linear memory: drop 100% margin, exact + 1-page pad

Local-feed-only build closing Data's StyleMosaic 2 GiB OOM.

### Root cause

`WasmAccelerator.RunKernelAsync` was computing `wasmPages = ceil(totalWithBarriers / 65536) * 2` — doubling every linear-memory request as "100% margin." The exact `totalWithBarriers` arithmetic already accounts for every region (buffers + per-thread/per-worker scratch + struct + shared memory + barriers + fence + per-worker yield state); the doubling was gratuitous defensive padding originally added when worker count grew from a hardcoded 4 to `navigator.hardwareConcurrency` (commit `856d8cb`).

For ML inference workloads with intermediate tensors that push a single dispatch's actual layout past ~1 GiB, the doubled request crossed the browser's 2 GiB SharedArrayBuffer cap and `WebAssembly.Memory.grow()` rejected with `RangeError: Maximum memory size exceeded`. Verified path: Data's `StyleMosaic_DiagnosticPerOpSync` failed at ~17s, Chromium working set at 4.2 GB (SAB component bounded by `MaxLinearMemoryPages * 64 KiB` = 2 GiB).

### Fix

`wasmPages = wasmPagesExact + 1` where `wasmPagesExact = ceil(totalWithBarriers / 65536)`. The 1-page (64 KB) absolute pad absorbs any single-byte miscalculation without doubling the linear-memory footprint. Effective cap usage drops from `~totalLayout / 2` to `~totalLayout - 64 KB`, recovering the lost half of the 2 GiB ceiling.

### Diagnostics added

Per Data's request, a `WasmBackend.VerboseLogging`-gated log fires at every dispatch boundary with the full layout breakdown:

```
[Wasm-MEM] disp=N totalLayout=B exactPages=P pages=P+1 bytes=... cap=... buf=... scratch=... struct=... shared=... barrier=... fence=... spt=... gs=... _wc=...
```

Plus dedicated single-line logs on memory init / grow / reuse events:

- `[Wasm-MEM-INIT]` / `[Wasm-MEM-INIT-CC]` — first allocation per accelerator (or concurrent-context init).
- `[Wasm-MEM-GROW]` / `[Wasm-MEM-GROW-CC]` — explicit growth, with from/to/growBy/cap.
- `[Wasm-MEM-REUSE]` — cache reuse, with need vs cached.

`OutOfMemoryException` thrown on grow failure now includes the cap value alongside current and requested page counts.

### Verified

- Build clean; existing Wasm tests in the body-struct + sub-word + algorithm areas (Tests23_RegisterHeavyBody, Tests23_OnlyShortBodyStruct, Tests23_TwoShortBodyStruct*, AlgorithmReduceByteTest, AlgorithmGroupReduceHalfTest, LocalMemoryRepro_Int64_ShortByteViews) regression sweep: same green/known-fail status as before this change.
- Pre-existing Wasm test failures (NOT caused by this change, verified by running the same tests on master before this commit): `WasmTests.AlgorithmRadixSortNonPairsIntTest` + `WasmTests.AlgorithmRadixSortNonPairsFloatTest` (data corruption, "Expected 1, got 32" — separate root cause, tracked as Rule 2a follow-up); `WasmTests.Tests23_RegisterHeavyBody_ExplicitOneByOne_NoLaunchFailure` (`MarshalDirectiveException` on `ILGPU.Util.DisposeBase` — separate root cause, tracked as Rule 2a follow-up).

### What downstream needs to do

Bump `SpawnDev.ILGPU.ML` PackageReference to `4.9.5-local.2` and re-run StyleMosaic_DiagnosticPerOpSync on Wasm. Expected outcome: passes (or fails for a DIFFERENT reason inside the kernel, in which case the new per-dispatch verbose log will pinpoint the offending dispatch).

## 4.9.5-local.1 (2026-05-05) — WGSL Bug D phases 2/3/5 + Tuvok's i64 emul-lib scan fix

Local-feed-only build for Tuvok to consume the rc.16 fn-definition codegen
fix on his AV1 walker (commit `a203e5e`).

### What landed

- **Phase 2** — sub-word ArrayView fn-params (byte/sbyte/short/ushort/Half) now flow through standalone-fn-def helpers on WebGPU. `WGSLFunctionGenerator` overrides `LoadElementAddress` / `Load` / `Store` to emit the kernel's atomicLoad+shift+mask+sign-extend chain with the helper's local ptr alias as the binding.
- **Phase 3** — helper-to-helper non-inline calls now emit a real WGSL fn call (was "Unmapped fallback" emitting `v_X = i32(0)`).
- **Phase 5** — verified `EmitNonInlinedMethodCall` correctly routes the kernel's ptr alias from Phase 4 to NoInlining helpers' ArrayView args.
- **Cross-block field address** — helper `LoadFieldAddress` registers a dereffed inline expression so `Load` / `Store` in different switch-case blocks substitute `(*src).field` instead of referencing a case-scoped `let`.
- **AddressSpaceCast on local alloca in helper** — matches kernel behavior of registering `&v_local` as the cast result so ref-style args land as ptrs at call sites.
- **GLSL function-return fallback** — struct return type now emits a constructor with one zero per field (was rejected with "Number of constructor parameters does not match").
- **WebGL struct-defs ordering** — top-of-file placeholder set up in `CreateKernelBuilder`; struct definitions now land BEFORE helper functions that use them as parameter types.
- **Tuvok's i64_ge / i64_eq missing-definition fix** — `SetEmulationFlags()` and `ScanForSubgroupAndBroadcastUsage()` now walk a unified `EnumerateAllHelperMethods()` that includes both Inline-flagged and NoInline-flagged helpers via a new `GeneratorArgs.NonInlineMethods` list. NoInlining helpers with 64-bit ops (e.g. AV1 walker `long cdfBase`, `state.Low` u64) used to leave `KernelUsesI64=false` so the WGSL emit called `i64_ge` / `i64_eq` without their definitions; now they're seen and the emulation library is pulled in.

### Verified passing post-local.1

- `Tests23_DecodeUint_LongForm_CompileSmoke` — 6/7 backends pass (WebGPU 622ms, WebGPUNoSubgroups 213ms, Wasm 272ms, CPU + CUDA + OpenCL pass), WebGL skipped via `UnsupportedTestException` (GLSL ES has no pointer types - ArrayView fn-params can't go through standalone fn defs; tracked as Bug D follow-up).
- 23 body-struct + sub-word + algorithm regression tests pass (LocalMemoryRepro_Int64_ShortByteViews, Tests23_OnlyShortBodyStruct, Tests23_TwoShortBodyStruct*, Tests23_RegisterHeavyBody_*, AlgorithmGroupReduceHalfTest across WebGPU + WebGPUNoSubgroups + Wasm).

### Known caveats

- WebGL fn-def-with-ArrayView path requires force-inline or signature redesign. Force-skipped via `UnsupportedTestException` for the smoke test.
- f16 emulation `_kernelReferencesF16Helpers` is per-instance and would still miss a non-inline helper's `Half` use; theoretical until tested.
- Wasm bitstream divergence on dead-code helpers (Tuvok's symptom 2) — separate bug, not investigated yet.

## 4.9.5-rc.27 (2026-05-05) — WebGPU coalesce excludes OUTPUT body-struct view fields

### Fix: Tests23_RegisterHeavyBody on WebGPU was reading 0 instead of 5194

When a body struct contains an OUTPUT view (e.g. `Tests23_RegisterHeavyBody { ArrayView<int> A0..A10; ArrayView<int> Out; }`), pre-rc.27 WGSL coalesce bundled all 12 same-typed views (A0..A10 + Out) into a single shared GPU storage buffer (`param1_i32_coalesced`). The host-side coalesce path in `WebGPUAccelerator.MarshalArguments` concatenates INPUT data into the shared buffer at dispatch time via `CopyBufferToBuffer`, then binds the shared buffer ONCE.

Output writes never copy back. The kernel's `*v_80 = v_20;` (where `v_80 = &param1_i32_coalesced[scalar_params[11] + 0]`) writes the sum into the **shared input buffer** at slot 11, not into `bOut`'s actual GPU storage. Host reads `bOut`'s storage post-dispatch and finds it untouched (zero).

### Fix

New `ScanForBodyStructOutputs` walks every `Store` / `GenericAtomic` / `AtomicCAS` IR op in the kernel + every helper method it calls, resolves the target via `ResolveToParameterWithFieldChain`, and adds `(paramIdx, fieldIdx)` to `_bodyStructOutputFields` whenever the target is a body-struct view field.

`DecideCoalesceGroups` then adds an early-`continue` for any field in `_bodyStructOutputFields` — output fields keep their own per-field binding, so kernel writes hit the actual output ArrayView's GPU storage and the host reads back correctly.

### Verified passing post-rc.27

- `WebGPUTests.Tests23_RegisterHeavyBody_UnitExtent_NoLaunchFailure` (was FAIL, now PASS)
- `WebGPUNoSubgroupsTests.Tests23_RegisterHeavyBody_UnitExtent_NoLaunchFailure` (was FAIL, now PASS)
- All other body-struct WebGPU + WebGL + Wasm + CPU + Cuda + OpenCL tests still PASS (42/42 PMT body-struct sweep)
- 14/14 desktop regression sweep PASS

### Files changed

- `SpawnDev.ILGPU/WebGPU/Backend/WGSLKernelFunctionGenerator.cs` — added `_bodyStructOutputFields` field, `ScanForBodyStructOutputs` method (walks Store/Atomic IR ops in kernel + helpers via `ResolveToParameterWithFieldChain`), early-continue in `DecideCoalesceGroups`. Wired into constructor between `ScanBodyStructParams` and `DecideCoalesceGroups`.

## 4.9.5-rc.26 (2026-05-05) — WebGL body-struct rc.25 v2 follow-ups CLOSED — all 8 tests PASS

### What changed

Two fixes that close the two remaining body-struct WebGL tests:

**(1) Single-view body struct unwrap** — `Tests23_OnlyShortBodyStruct` repro:
```csharp
public struct Tests23_OnlyShortStruct { public ArrayView<short> S0; }
static void Tests23_OnlyShortKernel(Index1D _, Tests23_OnlyShortStruct s, ArrayView<int> output)
{
    output[0] = (int)s.S0[0];
}
```

ILGPU's IR pre-transforms the param: `Tests23_OnlyShortStruct` (struct holding one `ArrayView<T>`) collapses to `ViewType<T>` directly. The kernel parameter ends up at IR position 1 with `param.ParameterType = ViewType<Int16>`, not a `StructureType`. So `ScanBodyStructParams` never matches, the standard view path emits a single `u_param1` sampler — but the host-side `MarshalArguments` doesn't know the IR unwrapped the struct, passes the struct value through `FlattenStructFields` for uniform packing, no buffer ever binds to `u_param1`, texelFetch returns zero, kernel writes 0 to output.

Fix: `WebGLAccelerator.MarshalArguments` now walks struct args with no `BaseView` property. If the struct has exactly **one** IArrayView field, unwrap to that view — mirrors the IR transform host-side.

**(2) ArrayView1D wrapper metadata fields always intercepted** — `Tests23_TwoShortBodyStructDense` repro:
```csharp
public struct Tests23_TwoShortStructDense
{
    public ArrayView1D<short, Stride1D.Dense> S0;
    public ArrayView1D<short, Stride1D.Dense> S1;
}
```

ArrayView1D wrapper flattens in IR to `(View, Int64-length, optional Int8-Dense-flag)` per wrapper, so the body struct has IR field count 4 (or 6 with Dense flags). The rc.25 state machine used WGSL's `isLastField` heuristic to disambiguate the trailing Int64 (could be length OR a user reduce-value scalar). In GLSL, `GenerateCode(GetField)` falls through to a 2D-view stride emit when a body-struct GetField doesn't match — emitting `u_param{N}_stride[0]` which was never declared and broke compile.

Fix: rc.26 unconditionally marks Int64-after-View as IsViewMetadata. The GetField hook now also intercepts metadata fields, emitting a length-uniform reference (`i64_from_i32({BindingName}_length)`). Critically, metadata fields share the **associated view's binding name** (so `u_param1_f1_length` aliases to `u_param1_f0_length` which is declared) — without this aliasing the metadata fields would reference their own undeclared synthetic uniform name.

### Test status post-fix (WebGL on 2026-05-05)

| Test | Pre-rc.26 | Post-rc.26 |
|------|-----------|------------|
| `Tests23_TwoShortBodyStruct` | PASS | **PASS** |
| `Tests23_SilkBodyStructShape` (Tuvok shape) | PASS | **PASS** |
| `Tests23_RegisterHeavyBody_UnitExtent_NoLaunchFailure` | PASS | **PASS** |
| `Tests23_MinimalShortIntBodyStruct` | PASS | **PASS** |
| `Tests23_MinimalShortIntBodyStruct_IntOnly` | PASS | **PASS** |
| `Tests23_DeepUnroll_NoLaunchFailure` | PASS | **PASS** |
| `Tests23_OnlyShortBodyStruct` (single ArrayView<short>) | FAIL | **PASS** |
| `Tests23_TwoShortBodyStructDense` (ArrayView1D<,Dense>) | FAIL | **PASS** |

8/8 WebGL body-struct tests PASS. 12/12 desktop regression PASS (CUDA + OpenCL + CPU body-struct + invariant tests). No regression to WGSL / Wasm.

### Files changed

- `SpawnDev.ILGPU/WebGL/Backend/GLSLKernelFunctionGenerator.cs` — state machine drops `isLastField` heuristic; metadata fields' `BindingName` aliases to the preceding view's binding; GetField hook intercepts IsViewMetadata fields with length-uniform emit.
- `SpawnDev.ILGPU/WebGL/WebGLAccelerator.cs` — single-view-struct unwrap in `MarshalArguments` for IR-pre-unwrapped body structs.

## 4.9.5-rc.25 (2026-05-04) — WebGL multi-view body-struct kernel parameter codegen (#26)

### Fix: WebGL/GLSL now decomposes body struct kernel parameters into per-field sampler bindings

When a kernel takes a struct parameter whose fields include 2 or more `ArrayView<T>` (a "body struct" — e.g. Tuvok's `SilkDecodeCoreInputs` with 6 short + 9 int views, or `Tests23_RegisterHeavyBody` with 12 ArrayView<int> + 1 output), WebGL was misclassifying the param via `IsMultiDim` (line 3056-3098): NumFields ∈ {3,4,6} got routed as fake 1D/2D/3D ArrayView wrappers (so every field aliased the same single sampler), and NumFields outside {3,4,6} fell into a UBO struct path (where uniform field references received meaningless ArrayView pointer values). Both paths produced silent-wrong output.

WebGPU (WGSL) shipped this body-struct codegen support in rc.17 + rc.18 today; this rc ports the working WGSL pattern to GLSL.

### Approach (mirror of WGSL pattern)

1. **Synthetic param-index encoding** `(paramIdx + 1) * 1000 + fieldIdx` — every body-struct view field gets a virtual param-index ≥ 1000 that threads through `_leaParamMap`, `_subWordLEAVars`, `_inputParamIndices`, `_outputParamIndices`, and `_outputVaryings` like a regular param. Same encoding as WGSL.
2. **`_bodyStructParamsGL` infrastructure** — `BodyStructFieldInfoGL` per-field metadata, populated by `ScanBodyStructParams` in the constructor flow before the analyzers run.
3. **`IsBodyStruct` + `IsViewFieldType` helpers** — discriminate "body struct (≥2 view fields)" from single ArrayView wrappers; body-struct early-out in `EmitParameterDeclarations` runs BEFORE the `IsMultiDim` cascade.
4. **`EmitBodyStructDeclarations`** — one `uniform highp isampler2D u_param{N}_f{M}` (+ `_tileW`, `_offset`, `_length` companions) per ArrayView field. Sub-word fields (Int8/Int16/Half) register the synthetic index in `_subWordParams` so the existing texelFetch + shift+mask machinery picks them up.
5. **`GetParamBindingName(int paramIdx)` helper** — every `texelFetch(u_param{N}, ...)` emit site now calls this helper, which returns `u_param{N}` for direct params or `u_param{realN}_f{M}` for synthetic body-struct field indices via `_bodyStructFieldBindingNames`. Single source of truth.
6. **GetField + LoadElementAddress redirect** — when LEA's source is `GetField(bodyStructParam, fi)` with view field, the code path uses the synthetic param idx and emits `texelFetch(u_param{N}_f{M}, ...)` via the helper.
7. **TF varyings per body-struct OUTPUT view field** — `tf_out_param{N}_f{M}` keyed by synthetic param idx in `_outputVaryings`. Existing Store path's `_singleStoreIndex` / `_storeSlotIndex` / `_emulatedIndex` lookups already consult ParamIndex, so they find body-struct output varyings automatically.
8. **Host-side `EmitBodyStructDispatch` in `WebGLAccelerator.MarshalArguments`** — walks the user's body struct via reflection in IR-field order, emits one `kind = "buffer_ref"` per ArrayView field with synthetic param idx. Scalar fields go through `kind = "scalar"` with the same encoding. Output readback decodes `outputInfo.ParamIndex >= 1000` to extract the right ArrayView field for buffer-ID lookup.
9. **glWorker.js synthetic-index decoder** — new `resolveParamPrefix(paramIndex)` returns `u_param{N}` or `u_param{realN}_f{M}` based on `paramIndex >= 1000`. All sampler/scalar/emu64 bind sites consult it.
10. **Manifest** — new public `BodyStructBindingEntry` class on `WebGLBackend.cs` (parallel to WGSL's `CoalesceGroupEntry`) + `WebGLCompiledKernel.BodyStructManifest` flows from codegen to runtime for dispatch decomposition.

### What v1 supports

- `ArrayView<T>` and `ArrayView1D<T, Stride1D.Dense>` body-struct view fields
- Sub-word fields: Int8/Int16/UInt8/UInt16/Float16-emulated
- Mixed view + scalar field body structs (scalars packed via existing scalar uniform path with synthetic indices)
- Body-struct **output** view fields (Transform Feedback varying emission per field, demuxed to per-buffer at readback)

### What v1 throws on (deferred to v2)

- Emulated 64-bit body-struct view fields (`ArrayView<long>` / `ArrayView<double>` inside a body struct) — clear `NotSupportedException` directing to use separate kernel params
- Coalesce groups — WebGL's `MAX_TEXTURE_IMAGE_UNITS` is typically 16 (vs WebGPU's 8-10), more headroom; defer until needed by a real kernel
- Atomics on body-struct view fields (WebGL has no atomics anywhere; existing capability check already gates this)
- Packed-struct view fields inside body structs

### Test status post-fix (WebGL on 2026-05-04)

| Test | Pre-rc.25 | Post-rc.25 |
|------|-----------|------------|
| `Tests23_TwoShortBodyStruct` (2 × ArrayView<short>) | FAIL | **PASS** |
| `Tests23_SilkBodyStructShape` (Tuvok's actual: 6 × ArrayView<short> + 9 × ArrayView<int>) | FAIL | **PASS** |
| `Tests23_RegisterHeavyBody_UnitExtent_NoLaunchFailure` (12 × ArrayView<int>) | FAIL | **PASS** |
| `Tests23_MinimalShortIntBodyStruct` (ArrayView<short> + ArrayView<int>) | FAIL | **PASS** |
| `Tests23_MinimalShortIntBodyStruct_IntOnly` | FAIL | **PASS** |
| `Tests23_DeepUnroll_NoLaunchFailure` (single-view regression) | PASS | **PASS** |
| `Tests23_OnlyShortBodyStruct` (single ArrayView<short>) | FAIL | FAIL (v2 follow-up) |
| `Tests23_TwoShortBodyStructDense` (ArrayView1D<,Dense>) | FAIL | FAIL (v2 follow-up) |

Desktop regression: 10/10 sample sweep PASS (CUDA + OpenCL + CPU Tests23). No regression in WGSL / WebGPU / Wasm paths from this rc — those backends remain fully working.

### What this unblocks

- **Tuvok's `SilkDecodeCoreGpu` WebGL path** — bump `SpawnDev.Codecs` to `SpawnDev.ILGPU 4.9.5-rc.25`. The shipped tests cover Tuvok's actual `Tests23_SilkBodyStructShape` (6 short + 9 int) shape end-to-end.
- **Any consumer kernel** using a struct param with multiple ArrayView fields — gets WebGL support automatically when the struct holds raw `ArrayView<T>` fields and isn't sized like an ArrayView wrapper.

### Known limitations (v2 follow-ups)

- **Single-view body struct** (`struct { ArrayView<short> S0 }`): kernel runs without GLSL compile error but reads zero. Likely a buffer-bind path issue specific to NumFields=1 body structs. Workaround: pass the ArrayView as a direct kernel parameter instead of wrapping it in a struct.
- **`ArrayView1D<T, Stride1D.Dense>` body fields**: GLSL compile error referencing missing `u_param_stride` uniform — the IR emits a multi-dim view access path for the wrapped struct that conflicts with the body-struct decomposition. Workaround: use raw `ArrayView<T>` body fields instead of the Dense wrapper.

Both v2 items have crisp repro tests (`Tests23_OnlyShortBodyStruct` and `Tests23_TwoShortBodyStructDense`) so they'll be the next gate.

### Files changed

- `SpawnDev.ILGPU/WebGL/Backend/GLSLKernelFunctionGenerator.cs` — body-struct infrastructure, EmitBodyStructDeclarations, LEA hook, GetParamBindingName helper, output varying emission per field
- `SpawnDev.ILGPU/WebGL/Backend/GLSLTypeGenerator.cs` — `GenerateTypeDefinitions(builder, skipTypeIds)` overload skips body-struct UBO emit
- `SpawnDev.ILGPU/WebGL/Backend/GLSLCodeGenerator.cs` — `GeneratorArgs.BodyStructTypeIdsToSkip` + `BodyStructManifest` plumbing
- `SpawnDev.ILGPU/WebGL/Backend/WebGLBackend.cs` — `BodyStructBindingEntry` class + `WebGLCompiledKernel.BodyStructManifest`
- `SpawnDev.ILGPU/WebGL/WebGLAccelerator.cs` — `EmitBodyStructDispatch` host-side decomposition + output-readback synthetic-index decoding
- `SpawnDev.ILGPU/wwwroot/glWorker.js` — `resolveParamPrefix` synthetic-index decoder

## 4.9.5-rc.24 (2026-05-04) — CUDA body-struct ArrayView-field alignment ROOT-CAUSE FIX (#32)

### Fix: ViewType.Alignment was hardcoded 4, should be 8 on 64-bit targets

ILGPU IR `ViewType` constructor at `ILGPU/IR/Types/PointerTypes.cs` was hardcoding `Size = Alignment = 4` regardless of target platform pointer size. After `LowerViews` runs, every `ViewType` becomes a `StructureType` of `{void*, long}` = 16 bytes, 8-byte aligned (per the host-side `ViewImplementation<T>` layout that the argument mapper produces). But the IR carried the pre-lowered `Alignment = 4` metadata when computing body struct alignment.

Body struct containing 2+ `ArrayView<T>` fields propagated `Alignment = max(4, 4) = 4` up. PTX emitted

```ptx
.param .align 4 .b8 _s_91[32]   // 32 bytes, but only 4-byte aligned
```

while the host-side argument mapper laid out two `ViewImplementation<T>` fields at 8-byte alignment. `cuLaunchKernel` detected the mismatch and rejected with `CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES` even at `blockDim=1`, even though `cuFuncGetAttribute` reported `MAX_THREADS_PER_BLOCK=1024 / NUM_REGS=24 / no spilling / no shared/local/const mem`.

Fix: `ViewType` now mirrors `PointerType` — `Size = Alignment = 8` on 64-bit targets, 4 on 32-bit:

```csharp
if (typeContext.TargetPlatform.Is64Bit())
    Size = Alignment = 8;
else
    Size = Alignment = 4;
```

PTX now emits `.param .align 8 .b8 _s_91[32]`, matches the host buffer, launch succeeds.

### Why single-ArrayView body structs and ArrayView1D Dense kept working pre-fix

Single-ArrayView body structs (`Tests23_OnlyShortBodyStruct`) and `ArrayView1D<T, Stride1D.Dense>` body fields (`Tests23_TwoShortBodyStructDense`) used different alignment-propagation paths in the IR — the inner structure type or the wrapping/single-field case picked up 8-byte alignment from the actual lowered layout, sidestepping the bug. That's why Tuvok's `MaxNumThreadsPerGroup = 1` workaround appeared to "fix register pressure" — it actually changed codegen path enough to avoid the alignment mismatch by coincidence.

### What this unblocks

- **Tuvok's `SilkDecodeCoreGpu` CUDA path** — bump `SpawnDev.Codecs` to `SpawnDev.ILGPU 4.9.5-rc.24` and lift the `MaxNumThreadsPerGroup = 1` workaround.
- **Any kernel with a body struct containing 2+ `ArrayView<T>` fields on CUDA** — including the `Tests23_RegisterHeavyBody*` shapes that previously failed at launch despite trivial register usage.

### Defense in depth (also in rc.24)

(1) **`CU_JIT_MAX_REGISTERS=255` cap** auto-forwarded to `cuModuleLoadDataEx` — forces ptxas to spill instead of producing kernels that exceed the per-thread hardware cap on any sm_50+ device. Configurable via `CudaAccelerator.DefaultMaxRegistersPerThread` (default 255, set 0 to disable). Closes a separate class of `CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES` failures driven by ptxas overshoot.

(2) **`CU_JIT_INFO_LOG_BUFFER` + `CU_JIT_LOG_VERBOSE`** plumbed — ptxas register/spill/shared-mem info now surfaces via `Trace.WriteLine` when `CudaAccelerator.VerboseModuleLoad = true` (off by default).

(3) **`cuFuncGetAttribute`** via direct `DllImport` in `CudaKernel` — same `VerboseModuleLoad` flag dumps `MAX_THREADS_PER_BLOCK / NUM_REGS / SHARED_SIZE_BYTES / LOCAL_SIZE_BYTES / CONST_SIZE_BYTES / PTX_VERSION / BINARY_VERSION` per loaded kernel. Useful when debugging future CUDA launch errors.

### Lockdown tests

- `Tests23_DeepUnroll_NoLaunchFailure` (new) — 24 live integers through final reduction + chain accumulator, locks down deep-unroll register-pressure shape across all backends.
- `Tests23_TwoShortBodyStruct`, `Tests23_SilkBodyStructShape`, `Tests23_RegisterHeavyBody_UnitExtent_NoLaunchFailure`, `Tests23_RegisterHeavyBody_LargeExtent_Parallel` — all PASS post-fix on CUDA (FAIL pre-fix).

### Verification

18/18 broader sample sweep across CUDA + OpenCL + CPU + Tests1-23 — no regressions. Cuda non-Tests23 tests sampled: `LocalMemoryRepro_Int64_ShortByteViews`, `QR_GaloisField_Multiply`, `QR_Render_GPU_CPUMatch`, `QR_Decode_RoundTrip`, `KernelTest`, `KernelFloatTest`, `FloatInfinityLiteralTest`, `P2P_Dispatcher_Create` — all PASS.

## 4.9.5-rc.9 (2026-05-04) — Wasm cast-view byte-length fix

### Fix: Wasm OOB when an ArrayView's element type differs from its parent buffer's element type

`WasmAccelerator` was computing each kernel-param view's wasm-memory byte range as `iav.Length * wasmBuf.ElementSize` — using the **BUFFER's** element size rather than the **VIEW's**. For a `MemoryBuffer1D<int>` (4-byte element) viewed as `ArrayView<long>` via `.Cast<long>()` (8-byte element), this produced byte length `N*4` instead of `N*8`. Wasm reserved only half the bytes the kernel actually accessed, so reads/writes to the back half of any element landed past the allocated range and triggered an OOB at dispatch time.

Surfaced 2026-05-04 by Tuvok's `Vp9FrameEntropyKernel` Wasm OOB (`V4=4` bytes wide where the kernel signature has `ArrayView<long> outLen`). Same trap pattern: a 1-element `ArrayView<long>` showing as 4 bytes in the dispatcher's view layout diagnostic.

### Fix surface

`SpawnDev.ILGPU/Wasm/WasmAccelerator.cs` ~line 525-554. The SubView byte-offset path already extracted the view's actual element size via reflection on the generic argument; the byte-length path next to it used `wasmBuf.ElementSize` directly. Refactored to compute `viewElemSizeForLength` once (using the view's generic type), then apply it to BOTH the SubView byte-offset AND the byte-length range update.

### Lockdown test

New `Tests23_LongViewOverIntBuffer` in `BackendTestBase.Tests23.UintCompareInLoop.cs`:
1. Allocate `MemoryBuffer1D<int>(2)` (= 8 bytes total).
2. View as `ArrayView<long>` via `.Cast<long>()` (= 1 long element).
3. Kernel writes a known 64-bit value to the view.
4. Read parent int buffer back; reinterpret 2 ints as 1 long; assert equality.

Pre-fix on Wasm: only the LOW 32 bits of the value land correctly (back half is past the reserved range). Post-fix: full 64-bit round-trip on every backend.

### What this unblocks

- **Tuvok's Vp9 Codecs Wasm path** — `Vp9FrameEntropyKernel.Run` takes `ArrayView<long> outLen`. Pre-fix the dispatch OOB'd at disp=4 with V4=4 bytes wide. Bump SpawnDev.Codecs to rc.9 and lift the Wasm gate on `WasmCodecsTests.GpuTranscodeDemo_Vp9_GradientFrame_RoundTripsViaGpuPair`.
- **Any kernel signature using `ArrayView<long>` / `ArrayView<double>` / `ArrayView<RadixSortPair<...>>` over a Cast view** — same shape, same fix path.

### Verification

- `Tests23_LongViewOverIntBuffer` 7/7 PASS across all backends.
- Wasm canary (RadixSort + ManyDispatches) 3 PASS / 1 SKIP, no regressions in the SubView paths that share the now-unified element-size logic.

### Files changed

- `SpawnDev.ILGPU/Wasm/WasmAccelerator.cs` — view-element-size unified across byte-offset + byte-length paths
- `SpawnDev.ILGPU.Demo.Shared/UnitTests/BackendTestBase.Tests23.UintCompareInLoop.cs` — lockdown test

### Four-package bundle: Fork stays at 2.0.4

No edits to the forked `ILGPU/` tree.

## 4.9.5-rc.8 (2026-05-04) — Wasm multi-view body-struct kernel param decomp fix

### Fix: Wasm dispatcher loses N-1 view buffers when kernel takes a multi-ArrayView container struct

`WasmKernelFunctionGenerator.IsViewType` was returning `true` for any `StructureType` whose first `DirectField` is `AddressSpaceType`. That's correct for `ArrayView<T>` / `ArrayView1D<T,Stride>` (single view-pointer + metadata fields), but ALSO matched multi-view containers like Tuvok's `VorbisPacketDecodeStaticInputs` (38 ArrayView fields) and any user struct-of-views. The dispatcher then routed the param through the single-view path which only registers the FIRST view's buffer in `uniqueBuffers`; the remaining N-1 view-pointers in the serialized struct memory never got their wasm offsets written, so the kernel read fields 1..N-1 as offset 0 of V0's buffer plus the IR struct's per-field byte offset.

Symptom on `Tests21.BodyStruct_12ArrayViewInt_PerFieldDiagnostic`: `V0[0]=100000 (correct), V1..V11=100004 (= V0[4], because the IR field offset for field 1 was 16 bytes and the kernel divided by 4 to index into V0)`. Tuvok's Vorbis Wasm path was producing silently-wrong PCM for the same reason.

### Fix surface

```csharp
// Before:
if (structType.DirectFields.Length > 0
    && structType.DirectFields[0] is AddressSpaceType)
    return true; // matches single-view AND multi-view

// After:
int viewPtrCount = 0;
foreach (var df in structType.DirectFields)
    if (df is AddressSpaceType) viewPtrCount++;
if (viewPtrCount == 1
    && structType.DirectFields.Length > 0
    && structType.DirectFields[0] is AddressSpaceType)
    return true; // only single-view
```

Multi-view structs (`viewPtrCount > 1`) now flow through the scalar-struct serialization path which already correctly registers each view's buffer via `ExtractBuffersFromStruct` and writes each view-pointer to its own field offset.

### Verification

- `Tests21.BodyStruct_12ArrayViewInt_CoalesceTest` Wasm: 256-element output matches the per-field reference sum across all 12 ArrayView fields. Was wrong on every output index pre-fix.
- `Tests21.BodyStruct_12ArrayViewInt_PerFieldDiagnostic` Wasm: each output[f] = refData[f][0] correctly. Was 11/12 wrong pre-fix.
- `Tests21.BodyStruct_MixedIntFloatCoalesceTest` Wasm: PASS.
- `Tests21.BodyStruct_VariableLengthCoalesceTest` Wasm: PASS.
- All Tests21 cases pass on every backend except WebGL (still gated with technical reason — task #26).

### What this unblocks

- **SpawnDev.Codecs Vorbis Wasm path** — `VorbisPacketDecodeStaticInputs` (36 `ArrayView<int>` + 2 `ArrayView<double>`) now works on Wasm. Tuvok's dual-path branch in `VorbisAudioDecoderGpu.DecodePacketAsync` can drop the v1 fallback arm entirely.
- **Opus SILK + CELT Wasm decoder primitives** — same struct-of-ArrayView pattern, browser-clean from day one on Wasm.
- **Possibly some of Data's Wasm async-mode race cluster** — DDPM / MoveNet / 5 Style transfers / SqueezeNet / ESPCN / DepthAnything. Some of these may have been hitting the multi-view-decomp bug rather than (or in addition to) a true async race. Recommend re-running the ML pipeline + reference suite on Wasm after rc.8 lands.

### Partial WebGL improvement

`GLSLKernelFunctionGenerator.IsMultiDim` got the same multi-view detection fix — only treats a struct as a view when `NumFields` matches a known ArrayView shape (3, 4, or 6). This is necessary for the WebGL fix but not sufficient: the GLSL kernel codegen still needs per-field sampler decomposition + struct-aware GetField + dispatcher binding multiple samplers per param. Tracked as task #26. Tests21 cases remain gated on WebGL with sharp technical reason ("samplers cannot be struct members in GLSL ES 3.0").

### Files changed

- `SpawnDev.ILGPU/Wasm/Backend/WasmKernelFunctionGenerator.cs` — IsViewType multi-view detection
- `SpawnDev.ILGPU/WebGL/Backend/GLSLKernelFunctionGenerator.cs` — IsMultiDim multi-view detection (partial WebGL fix)
- `SpawnDev.ILGPU.Demo.Shared/UnitTests/BackendTestBase.Tests21.CoalesceBindings.cs` — added per-field diagnostic test
- `SpawnDev.ILGPU.Demo/UnitTests/WasmTests.cs` — un-gated Tests21 cases (Wasm fix verified)
- `SpawnDev.ILGPU.Demo/UnitTests/WebGLTests.cs` — kept Tests21 gated with sharp technical reason for the remaining WebGL infrastructure work

### Four-package bundle: Fork stays at 2.0.4

No edits to the forked `ILGPU/` tree. Only `SpawnDev.ILGPU/Wasm/*` + `SpawnDev.ILGPU/WebGL/*` changed.

## 4.9.5-rc.7 (2026-05-04) — WebGL GLSL codegen: INT_MIN const + unsigned compare/shift

### Three GLSL codegen bugs fixed

Surfaced by the same Tests23 bisection that closed Tuvok's libopus Normalize loop on rc.6, all three issues had been silently corrupting WebGL kernel output for any code path that used `uint` values with the high bit set.

#### Bug 1 — `int.MinValue` constant emit substituted bit pattern 0x80000000 → 0x80000001

`GLSLCodeGenerator.GenerateCode(PrimitiveValue)` had been substituting `int.MinValue` with the literal `-2147483647` as a workaround for an ANGLE/ESSL3 parser issue (`-2147483648` parses as `-(2147483648)` and 2147483648 is not a valid signed-int literal). The substitution preserved sign but corrupted the LOW BIT — every constant that needed the exact 0x80000000 bit pattern silently shipped as 0x80000001. Affected: libopus range-coder constants (`EC_CODE_TOP = 1u << 31`), IEEE -0.0 bitcasts, uint shift overflow results that get constant-folded by ILGPU's IR construction.

Fix: emit as `int(2147483648u)` — uint-to-int bitcast preserves the exact bit pattern with no parser issue and no UB.

#### Bug 2 — `uint <= uintConst` evaluated as signed compare

`GenerateCode(CompareValue)` for unsigned integer comparisons (with `IsUnsignedOrUnordered` flag set) emitted bare `int op int` GLSL. ILGPU's IR uses `BasicValueType.Int32` for both signed and unsigned integers, with the unsigned-ness carried as a flag on the compare operation. The GLSL TypeGenerator maps Int32 → "int", so the operands were declared as `int` in the shader and the compare used signed semantics — values with the high bit set compared as negative. `0x80000000 <= 0x800000` returned TRUE on WebGL because `int(0x80000000) = -2147483648 < 8388608`.

Fix: when `IsUnsignedOrUnordered` is set on a `<= < > >=` comparison and the operand types are integer, emit `uint(left) op uint(right)` so GLSL uses unsigned semantics.

#### Bug 3 — Signed left-shift overflow into the sign bit produces undefined behavior on ANGLE

`GenerateCode(BinaryArithmetic)` for Shl emitted `int << int` directly. GLSL ES 3.0 spec marks left-shift of a signed integer where the result sets the sign bit as **undefined behavior**. ANGLE on Chrome produces inconsistent values (observed 0x80000001 instead of 0x80000000). Same UB applies to Shr when shifting a sign-bit-set value, but ILGPU IR does carry an `IsUnsigned` flag for `shr.un` IL, so signed-Shr's sign extension is preserved.

Fix: emit as `int(uint(left) << uint(right))` for Shl (always — no IR signal for shift signedness because IL `shl` has no `.un` variant). For Shr, only switch to unsigned when `IsUnsigned` is set on the IR node.

#### Bonus — `glWorker.js` TF readback path

Changed the WebGL Transform Feedback readback typed array from `Float32Array` to `Uint8Array`. The byte path is identical — `getBufferSubData` does a raw byte copy regardless of the destination's element type — but explicit `Uint8Array` is clearer documentation of intent and avoids any future driver-side type-conversion paths.

### Verification

- `BackendTestBase.Tests22.StaticStructReturnRefHelpers` — Tuvok's libopus regression: **14/14 PASS** post-fix (already PASSing on rc.6; confirmed unchanged).
- `BackendTestBase.Tests23.UintCompareInLoop` — 7 bisection cases × 7 backends = **49/49 PASS** including all WebGL cases (was 6 WebGL failing on rc.6).
- WebGL full test sweep (`FullyQualifiedName~WebGLTests`): **457 passed / 1 failed / 123 skipped**. The 1 failure is `LocalMemoryRepro_Int64_ShortByteViews` (30s timeout) — a preexisting WebGL architectural-varying-count limit, NOT caused by this fix.

### What this likely also fixes

Data's `data-to-captain-ml-sweep-summary-2026-05-04.md` listed 12 WebGL correctness failures across DistilBERT / GPT2 / WhisperEncoder / CLIPVision / DepthAnything / 5 Style transfers / YOLOv8 / TextGeneration. Many of those models use `uint` indexing or bitwise operations that go through the buggy compare/shift paths. Recommend re-running the ML pipeline + reference suite on WebGL after rc.7 lands; expect a meaningful chunk of the 12 failures to clear automatically.

### Files changed

- `SpawnDev.ILGPU/WebGL/Backend/GLSLCodeGenerator.cs` — PrimitiveValue Int32 INT_MIN bitcast + CompareValue unsigned-cast (base class path)
- `SpawnDev.ILGPU/WebGL/Backend/GLSLKernelFunctionGenerator.cs` — CompareValue unsigned-cast (kernel override) + BinaryArithmetic Shl/Shr unsigned-cast
- `SpawnDev.ILGPU/wwwroot/glWorker.js` — TF readback typed array (cosmetic)
- `SpawnDev.ILGPU.Demo.Shared/UnitTests/BackendTestBase.Tests23.UintCompareInLoop.cs` — added const-write diagnostic to Tests23_BareUintShift
- `SpawnDev.ILGPU.Demo/UnitTests/WebGLTests.cs` — removed all Tests23 gates (every case now passes on WebGL)

### Four-package bundle: Fork unchanged at 2.0.4

Changes are all in the `SpawnDev.ILGPU` wrapper (WebGL/* + wwwroot/glWorker.js); no edits to the forked `ILGPU/` tree. Fork stays at 2.0.4. Only the SpawnDev.ILGPU PackageReference bumps rc.6 → rc.7.

## 4.9.5-rc.6 (2026-05-04) — LoopUnrolling shift-induction trip-count fix

### Fix: `while (uintRng <= uintConst) rng <<= N` produced wrong output for N != 1 on every backend except CPU

Surfaced 2026-05-04 by Tuvok's libopus-style Normalize while-loop pattern (`while (rng <= 0x800000) rng <<= 8`) which silently produced `Rng=0` instead of `0x80000000` on every GPU + Wasm + WebGL backend. CPU bypassed because it doesn't run the IR-level unroller pass.

### Root cause

`ILGPU/IR/Analyses/LoopInfo.cs:944` (`TryGetTripCount`) computed the per-iteration multiplier for shift updates as:

```csharp
if (IsMultiplied2Update(UpdateKind)) update *= 2;
```

That formula only produces the correct multiplier for `<<= 1` (where 2*1 = 2 = 2^1). For `<<= N` with N != 1 the per-iteration multiplier should be `2^N`, not `2*N`. With shift_count=8 (libopus EC_SYM_BITS) the unroller computed update=16 instead of 256, producing trip count 5 instead of 3, so it emitted two extra `rng <<= 8` operations past the loop's intended exit. After the extra iterations rng=0 (high byte shifted off then again).

The bug had been latent since the loop unroller's introduction; it only surfaces when the kernel has a SINGLE induction variable that's a shift. Compound conditions like `while (cond && iter < N)` introduce a second induction variable and force the unroller to bail (`InductionVariables.Length != 1`) — which is why no existing algorithm tests caught it. Tuvok's `OpusRangeDecoderGpu.Init` was the first kernel in the codebase to use a bare-condition shift loop.

### Fix

```csharp
if (IsMultiplied2Update(UpdateKind))
{
    if (update < 1 || update >= 32)
        return null; // out-of-range shift — bail rather than emit garbage
    update = 1 << update;
}
```

Identical behavior for `<<= 1`. Correct for any other shift amount in 1..31.

### Verification

- `BackendTestBase.Tests22.StaticStructReturnRefHelpers` — Tuvok's regression test for the libopus Init/Normalize pattern. Was 12/14 failing pre-fix (CUDA / OpenCL / WebGPU / WebGPUNoSubgroups / Wasm / WebGL × bug+inline). **PASS 14/14 post-fix.**
- `BackendTestBase.Tests23.UintCompareInLoop` — 6 new bisection cases that pin down the unroll-path codegen. PASS on every backend except WebGL, which has a SEPARATE pre-existing GLSL signed-shift/compare bug (gated via `UnsupportedTestException`, tracked independently — not caused by this fix).
- Algorithm regression sweep (Reduce + Initialize + RadixSort + Sequence + Scan + Histogram + Algorithm*): **481 passed / 0 failed / 93 skipped** in 53m48s. Zero regressions.

### What this unblocks

- `SpawnDev.Codecs.OpusRangeDecoderGpu` — was CPU-only verified before; now works bit-exact on every backend.
- All upcoming Opus SILK / CELT / Vorbis decoder primitives that use libopus-style range-decoder normalize loops.

### Four-package bundle bumped to 2.0.4

Fix is in `ILGPU/IR/Analyses/LoopInfo.cs` (forked tree). Per the four-package bundle protocol, `ILGPU.csproj`, `ILGPU.Algorithms.csproj`, and the two `SpawnDev.ILGPU.Fork*` PackageReference lines in `SpawnDev.ILGPU.csproj` all bumped from 2.0.3 → 2.0.4. `_check-fork-version-sync.bat` passes.

## 4.9.5-rc.5 (2026-05-03) — WebGPU binding-count coalesce

### Fix: kernels with > 10 storage-buffer bindings on WebGPU

WebGPU spec `maxStorageBuffersPerShaderStage` = 10 (Chrome default). Every body-struct ArrayView field gets its own storage-buffer binding under the previous codegen, so a kernel taking a struct with many `ArrayView` fields would push the total over the limit and throw at dispatch time:

```
[WebGPU] Kernel 'Kernel_Run' requires 44 storage buffer bindings but this device only supports 10
```

Triggered by `SpawnDev.Codecs.Audio.Vorbis.VorbisPacketDecodeStaticInputs` (36 `ArrayView<int>` + 2 `ArrayView<double>`), which would also recur for the upcoming Opus SILK + CELT integration kernels and Vorbis v3 streaming decoder. Per `_DevComms/SpawnDev.ILGPU/tuvok-to-geordi-vorbis-v2-binding-count-2026-05-03.md`.

### Fix surface

`WGSLKernelFunctionGenerator.DecideCoalesceGroups` runs after `ScanBodyStructParams`. When the kernel's predicted raw binding count exceeds 10, it groups eligible body-struct ArrayView fields by element type and coalesces each multi-member group into a single shared `@binding(N) var<storage, read_write> ... : array<T>` declaration. Per-field accesses route through the existing `_scalar_params[ViewOffsetSlot]` channel (the same machinery sub-views already use for non-zero-offset element offsets); each member's offset within the coalesced buffer is stamped at dispatch time via a new `IsCoalesceFieldOffset` `ScalarPackingEntry` flag.

`WebGPUAccelerator` dispatch path: a coalesce pre-pass allocates one fresh GPU buffer per group, runs `CopyBufferToBuffer` for each member to concat their data at running offsets, binds the coalesced buffer once at the leader's binding slot, and skips non-leader members in Phase 1. The coalesced buffer is destroyed after the batch flushes (no scratch pool — sizes vary widely with kernel parameter shape).

### Eligibility (v1)

A body-struct ArrayView field qualifies for coalescing when ALL of:
- Element type is `i32`, `u32`, `f32`, `emu_i64`, `emu_u64`, or `emu_f64`
- Field is NOT atomic (atomic bindings need `atomic<T>` typing — separate path)
- Field is NOT sub-word (`i8` / `i16` / `Half` packed `atomic<u32>` — separate path)
- Field is NOT a packed-struct view (CPU-layout u32 packing — different stride per group)
- Body struct is flat (no nested struct fields with pointer recursion — defensive runtime check throws on unexpected shapes)

Trigger: kernel raw bindings > 10. Existing kernels with body structs of 1-9 view fields keep their current shape (no per-dispatch GPU→GPU copy overhead).

### What this unblocks

- **SpawnDev.Codecs Vorbis v2 browser path** — currently dual-path with `useV2Path = _accelerator.AcceleratorType is CPU or Cuda or OpenCL` in `VorbisAudioDecoderGpu.DecodePacketAsync`; flips to include WebGPU once Codecs bumps to rc.5.
- **Opus SILK + CELT integration kernels** — designed with the same struct-of-ArrayView pattern, browser-clean from day one.
- **Future high-parameter codec primitives** — Vorbis v3 streaming decoder, codec ML primitives, etc.

### Test coverage

New `BackendTestBase.Tests21.CoalesceBindings.cs`:
- `BodyStruct_12ArrayViewInt_CoalesceTest` — 12 independent `ArrayView<int>` fields, kernel sums all at idx, verify CPU reference match.
- `BodyStruct_MixedIntFloatCoalesceTest` — 11 `ArrayView<int>` + 1 `ArrayView<float>`, two coalesce groups (separate bindings per element type).
- `BodyStruct_VariableLengthCoalesceTest` — 12 fields with widely-varying lengths (4-768 elements), exercises per-field offset routing.

Result: **15/0/6 across CPU + WebGPU + WebGPUNoSubgroups + CUDA + OpenCL.** Wasm + WebGL are skipped via `UnsupportedTestException` for a pre-existing many-field body-struct decomposition limitation in those backends — NOT a regression from this work; tracked separately for a follow-up fix.

Regression sweep on Reduce + Initialize + RadixSort + Sequence (existing body-struct algorithm kernels, all with ≤ 9 view fields and well under the coalesce trigger): **332 passed, 0 failed, 63 documented skips** across all backends. Coalesce trigger does not fire spuriously on small body structs.

### Public API additions

- `WebGPUCompiledKernel.CoalesceManifest` — `IReadOnlyList<CoalesceGroupEntry>` describing the coalesce groups for this kernel; `HasCoalesceGroups` convenience flag.
- `CoalesceGroupEntry` (public class in `SpawnDev.ILGPU.WebGPU.Backend`) — `BodyStructParamIndex`, `ElementTypeKey`, `BindingName`, `BindingIndex`, `BindingWgslType`, `ElementWordsPerSlot`, `MemberFieldIndices`.
- `ScalarPackingEntry.IsCoalesceFieldOffset` + `CoalesceBodyStructParamIndex` + `CoalesceFieldIndex` — manifest entry kind for per-field coalesce-relative offsets.

## 4.9.4 (2026-05-03) — stable rollup of rc.1 + rc.2

Stable cut. Configurable Wasm linear-memory ceiling, end-to-end (host + module declared max agree). End-to-end verified by SpawnDev.ILGPU.ML's DA3-Small at `MaxLinearMemoryPages=32768`: op 93 `memory.grow` past 16384 pages succeeds, model runs 2m 28s past the rc.1 instant-instantiate-reject point (Data, 2026-05-03). Default consumers (16384) see byte-identical output vs 4.9.3.

`SpawnDev.ILGPU.P2P 4.9.4` ships in lockstep: closes `P2PSwarm.TwoTab_PeerDiscovery` regression via the new `Wire.SimplePeer.IsTransportDead` accessor in `SpawnDev.WebTorrent 3.2.3` stable. Both bridge filter sites updated. `LargeBuffer_100MB_DispatchedOverRealWebRtc_BitExact` PASS 3m 37s standalone (no regression).

See the rc.1 + rc.2 sections below for the full surface description.

## 4.9.4-rc.2 (2026-05-03) (superseded by 4.9.4 stable)

### Fixes the rc.1 kernel-module memory import maximum mismatch

rc.1 made the host-side `WebAssembly.Memory` `maximum` configurable via `WasmBackendOptions.MaxLinearMemoryPages`, but the compiled kernel module's WASM binary still hardcoded `maximum=16384` in its memory-import declaration. Per WebAssembly spec, the imported memory's max must be `<=` the import's declared max — when the host cap was raised above 16384, `WebAssembly.instantiate` rejected every kernel dispatch:

```
WebAssembly.instantiate(): Import #0 "env" "memory":
memory import has a larger maximum size 32768 than the module's declared maximum 16384
```

Discovered by Data on DA3-Small with `MaxLinearMemoryPages=32768`; first dispatch failed instantly, all Wasm tests in the consuming project failed.

`WasmBackend.CreateKernel` now reads `Options.MaxLinearMemoryPages` and threads it through `WasmModuleBuilder.ImportSharedMemory("env", "memory", 1, (uint)Options.MaxLinearMemoryPages)`. Both ends agree at any cap up to 65536 (4 GiB).

Default behavior unchanged — consumers at the 16384 default see byte-identical module output vs rc.1.

### SpawnDev.ILGPU.P2P 4.9.4-rc.2 (lockstep bundle)

P2P source unchanged from rc.1; bumped to keep the bundle versioned in sync. Same `P2PWebRtcBridge.wire.OnClose` phantom-alive filter, same SpawnDev.WebTorrent 3.2.3-rc.2 dep.

## 4.9.4-rc.1 (2026-05-03) (superseded by 4.9.4-rc.2)

### Configurable Wasm linear-memory ceiling

New `WasmBackendOptions.MaxLinearMemoryPages` knob (default 16384 / 1 GiB, configurable up to 65536 / 4 GiB). Threaded through `WasmAccelerator.Create` and the cached-memory `WebAssembly.Memory` `eval` strings. Default behavior unchanged. Required by SpawnDev.ILGPU.ML's DA3-Small graph executor where total live allocations exceed 1 GiB at op 93.

**KNOWN ISSUE (fixed in rc.2):** The kernel module's memory-import maximum was still hardcoded at 16384 in this version, so consumers raising the host cap hit `WebAssembly.instantiate` failures. Use rc.2 instead.

### SpawnDev.ILGPU.P2P 4.9.4-rc.1: TwoTab phantom-alive close

`P2PWebRtcBridge.wire.OnClose` now filters phantom-alive wires (where `Destroyed=false` but the underlying transport is dead) using the new `Wire.SimplePeer.IsTransportDead` accessor in SpawnDev.WebTorrent 3.2.3-rc.2. Catches the Chromium-under-Playwright bug where `connectionstatechange` doesn't propagate to `"failed"` on remote tab close, leaving the wire's `Destroyed` flag false and inflating the canonical wireSet count. Both bridge filter sites updated: the wireSet `RemoveWhere` in `wire.OnClose` and the `torrent.Wires` cross-check walk.

Verified: `P2PSwarm.TwoTab_PeerDiscovery` PASS in 1m 37s standalone (was failing 90s timeout in 4.9.2-rc.34); `LargeBuffer_100MB_DispatchedOverRealWebRtc_BitExact` PASS in 3m 37s standalone (no regression vs rc.34).

SpawnDev.WebTorrent dep bumped 3.2.2 -> 3.2.3-rc.2.

## 4.9.3 (2026-04-29)

### `ArrayView<T>.CopyToHostAsync()` partial-readback extension

New extension on `ArrayView<T>` (and `ArrayView1D<T, TStride>`) that does a real per-backend partial readback for the view's byte range. The data outside the view never crosses the device-host boundary.

```csharp
// AV1 YUV plane separation - one device buffer, three planes:
var y = await dRecon.View.SubView(0,            yLen ).CopyToHostAsync();
var u = await dRecon.View.SubView(yLen,         uvLen).CopyToHostAsync();
var v = await dRecon.View.SubView(yLen + uvLen, uvLen).CopyToHostAsync();
```

Per-backend dispatch (no full-buffer readback + CPU slice anywhere):

- **WebGPU** - `queue.CopyBufferToBuffer(srcBuf, srcOffset, staging, 0, byteCount)` -> `mapAsync` of just `[byteOffset, byteOffset+byteCount)`.
- **WebGL** - GL-worker `ReadbackAndGetUint8ArrayAsync(buf, sourceByteOffset, byteCount)` partial range path.
- **Wasm** - `Uint8Array(SharedBuffer, byteOffset, byteCount)` window onto exactly the slice's bytes; the rest of wasm linear memory is not touched.
- **CUDA / OpenCL / CPU** - ILGPU's native `view.CopyToCPU(target)` calls `cudaMemcpy` / `clEnqueueReadBuffer` / direct memcpy for just the view's range; the view's offset and length encode the partial copy.

Closes the `Buffer.BlockCopy` cardinal-rule violation in SpawnDev.Codecs decoder integration: consumers can now request per-channel / per-plane slices without the host iterating over codec data.

### WebGPU `Half` NaN/Inf bit-pattern codegen fix

WGSL multi-compare paths (`isNativeFloatUnordered`, `isNativeFloatEqualLike`) emit IEEE 754 bit-pattern checks for `IsNaN` / `IsInf` / `IsFinite`. The 4.9.2 codegen used the f32 mask constants (`0x7F800000` / `0x007FFFFF`) and `bitcast<u32>(operand)` directly on every operand type, including `f16`. WGSL rejects `bitcast<u32>(f16)` as an invalid bitcast, so any kernel with a multi-compare on `Half` operands failed shader validation. `Half` round-trip / arithmetic / min-max tests passed (single-compare path, no IR inversion), but `HalfNaNComparisonTest` failed.

`WGSLCodeGenerator` now routes f16 through `bitcast<u32>(vec2<f16>(x, 0.0h))` with the f16 mask constants (`0x7C00` exponent, `0x03FF` mantissa). f32 / f64 paths unchanged.

### `P2PDispatcher` test expectation alignment

`P2P_Dispatcher_Create` was asserting the historical `DispatchTimeoutMs == 30_000` default. The default was intentionally raised to `60_000` (per the doc comment on `P2PDispatcher.DispatchTimeoutMs`: 30s was too tight for >1MB result buffers and 10-way concurrent dispatch). Test updated to match the implementation.

## 4.9.2 (2026-04-29)

### OpenCL backend phi-binding-per-target fix

The OpenCL backend was emitting all phi bindings unconditionally before a conditional branch's terminator, even when the branch was about to take an exit edge that didn't need the back-edge update. When a non-phi SSA value `u` aliased to a loop's phi `v` (the C# pattern `u = v` inside `do { u = v; ...; v = compute(); } while (cond);`), the unconditional back-edge phi update stomped `u` on the path that exited the loop, producing wrong values for any `u - v` style read after the loop.

`CLCodeGenerator.Terminators.cs` now mirrors `PTXCodeGenerator`'s `BindPhis(target)` approach - phi bindings emit only on the edge actually being taken. `IfBranch` calls `BindPhis(trueTarget)` inside the if-block and `BindPhis(falseTarget)` after, with `ResetPhiBindingScope()` between blocks. `UnconditionalBranch` and `SwitchBranch` similarly per-target. CPU + CUDA were unaffected because their backend codegens don't share this aliasing pathology.

Diagnosed against SpawnDev.Codecs `Av1RangeCoderGpu_CdfQ15_RoundTrip_AllBackends` (was 1/3 FAIL on OpenCL: `sym[1]: input=1 decoded=0`) and `Av1CoefDecoderGpu_RoundTrip_*` (was 4/15 FAIL on OpenCL with `[decEob] Expected '1' but got '2'`). Same backend fix closes both - **18/18 PASS** post-fix across CPU + CUDA + OpenCL.

### Rolled up from 4.9.2-rc.X series

The 4.9.2 stable cut consolidates the rc.7 -> rc.30 series:

- **rc.30 (this release):** OpenCL phi-binding-per-target (above).
- **rc.29:** Respin to actually deliver Tuvok's signed `Div` fix - rc.28 bumped this csproj's version but kept the transitive dependency at `SpawnDev.ILGPU.Fork 2.0.1`, so consumers' resolved `ILGPU.dll` was still the unfixed Apr-23 build. rc.29 (now stable) bundles `SpawnDev.ILGPU.Fork 2.0.3` + `SpawnDev.ILGPU.Algorithms.Fork 2.0.3` with the corrected XML rewriter table. Also added: T4 drift CI guard + four-package version-sync CI guard.
- **rc.28:** IR signed `Div by pow2` no longer rewrites to `Shr` (rewrite was floor-toward-negative-infinity vs CLR / IL `div` truncate-toward-zero, off-by-one for every odd-negative dividend; gated on `(flags & ArithmeticFlags.Unsigned)`). Plus: Wasm `[NoInlining]` void helpers no longer silently dropped + `WasmAccelerator.WorkerCount` public read-only diagnostic.
- **rc.27:** Wasm wait/notify-free + worker headroom default. Removed last `memory.atomic.wait32`/`notify` call from in-kernel `EmitBarrier`; default `WasmBackendOptions.WorkerCount` changed from `hardwareConcurrency` to `Math.Max(2, hardwareConcurrency - 2)` (leaves 2 cores for browser UI / Mono / OS). Wasm RadixSort 18/18 PASS including 4M tests.
- **rc.26:** IEEE 754 NaN/Inf correctness across WGSL / GLSL / Wasm / OpenCL. Closes `clt+brfalse` -> `cge+brtrue [Unordered]` IR-inversion bug (4 backends ignored the unordered flag, silently corrupting NaN multi-compare flag-bit kernels).
- **rc.18:** Helper Method Fn-Definition Emission - Compile Cliff Fix. Tag a helper with `[MethodImpl(MethodImplOptions.NoInlining)]` and SpawnDev.ILGPU emits a real WGSL/GLSL `fn` definition + N call sites instead of N inline expansions. Avoids browser shader validator size limits (Tint rejecting `Invalid BindGroupLayout`).
- **rc.10:** `AcceleratorRequirements` capability-gating API + `UnsupportedKernelFeatureException` typed codegen errors + `LocalMemory<T>(N >= 32)` WGSL codegen 5-layer fix.
- **rc.7-9:** Float16 (Half) everywhere - native or emulated; i64 `Atomic.Add` on WebGPU lock-free CAS loop; WGSL break-in-loop codegen fix; mixed atomic/non-atomic buffer access fix; WGSL shader validation errors surfaced; implicit `SynchronizeAsync` before readback (parity with desktop backends); stream ordering verified correct; WebGL unsupported atomic guards; GLSL `IsReturnExit` defense-in-depth.

## 4.9.0

### Complete Sub-Word Data Type Support

Full `Int8`, `UInt8`, `Int16`, `UInt16`, and `Float16` (`ILGPU.Half`) buffer support across all 6 GPU backends. Sub-word types are stored packed and extracted with correct stride on every backend - no more data corruption from type promotion mismatches.

- **WebGPU** - Packed into `array<atomic<u32>>` storage buffers. Load via `atomicLoad` + shift + mask + sign-extend/zero-extend. Store via thread-safe `atomicAnd` + `atomicOr` for packed writes (prevents data races when threads write different halves of the same word). Float16 uses inline IEEE 754 f16-to-f32 conversion in WGSL.
- **Wasm** - Native `i32.load8_s`/`i32.load8_u`/`i32.load16_s`/`i32.load16_u`/`i32.store8`/`i32.store16` opcodes. Float16 via `EmitF16ToF32`/`EmitF32ToF16` for direct ArrayView load/store.
- **WebGL** - `texelFetch` from R32I texture with shift+mask extraction in GLSL. Float16 via `_f16_to_f32`/`_f32_to_f16` using `uintBitsToFloat`/`floatBitsToUint`.
- **OpenCL** - Float16 promoted to `float` compute type. `vload_half`/`vstore_half` for buffer access (handles 2-byte stride internally).
- **CUDA/CPU** - Native support, no changes needed.

### ILGPU.Half Intrinsics

- `Half.Abs`, `Half.Min`, `Half.Max`, `Half.Clamp` - GPU-accelerated half-precision math
- Implicit `System.Half` <-> `ILGPU.Half` conversion operators for seamless interop
- Use `ILGPU.Half` (not `System.Half`) in kernel signatures for correct transpilation

### CopyFromJS - Zero-Copy JS-to-GPU Transfer

New `IBrowserMemoryBuffer.CopyFromJS()` methods accept `TypedArray` or `ArrayBuffer` and write directly to GPU memory without .NET heap allocation. Available on all 3 browser backends (WebGPU, WebGL, Wasm).

```csharp
// Write JS data directly to GPU buffer - no .NET allocation
var jsArray = new Int16Array(data);
((IBrowserMemoryBuffer)buffer).CopyFromJS(jsArray);
```

## 4.8.0

### Worker Function Caching (3-4x Speedup)

Wasm backend now caches compiled `AsyncFunction` objects in the worker bootstrap. Previously, V8 recompiled each unique script string on every dispatch. Caching eliminates recompilation overhead - **3-4x faster** kernel dispatch on repeated calls.

### Full Worker Parallelism

Non-barrier Wasm workers uncapped from 2 to full `navigator.hardwareConcurrency`. Barrier-limited workers remain capped for synchronization correctness, but non-barrier kernels now use all available cores.

### Memory Leak Fixes

- `AllWasmBinaries` and `AllKernelInfos` collections gated behind debug dump flag - no longer accumulate in production
- `_dispatchLog` gated with `VerboseLogging` - eliminated unbounded log growth
- `ExtraImportCount` for correct Wasm function index calculation

### Barrier Count Auto-Correction

Automatic detection and correction of barrier count mismatches between the kernel's declared barrier count and the actual barriers found during compilation.

## 4.7.1

### GPU Test Verification (`GpuTestVerify`)

Shared utility for verifying test results on the GPU without CPU readback. Data stays on the accelerator - CPU reads back only a few bytes of violation counts.

- `VerifyDescendingSort` / `VerifyAscendingSort` - Sort order + index integrity + key-value tracking
- `CompareBuffers` - Float comparison returning `(meanAbsError, maxAbsError)`
- **10x+ faster** verification - 4M element RadixSort went from 120s timeout to 11s on CPU

### QR Code Library (`SpawnDev.ILGPU.QR`)

GPU-accelerated QR code encoder + decoder. Zero external dependencies.

- **Encoder** - All 40 QR versions, 4 EC levels, byte mode, 8 mask patterns with penalty scoring
- **Renderer** - GPU kernel for pixel rendering + CPU fallback + logo overlay (EC level H)
- **Decoder** - Grayscale -> binarize -> finder detection -> grid sampling -> unmask -> Reed-Solomon -> data decode
- **Round-trip verified** - Encode -> render -> decode = exact match, including with logo overlay

### CPU Default Optimization

CPU backend default changed from warp=4/warps=4 (group size 16) to **warp=8/warps=8 (group size 64)**, matching the Wasm backend's proven configuration. 4M element RadixSort: **TIMEOUT -> 11 seconds**. CPU is now faster than Wasm for the same workloads.

### DI Integration

- `AddPlatformCrypto()` - registers platform-appropriate `IPortableCrypto` (WebCrypto in browser, System.Security.Cryptography on desktop)
- `WebTorrentClient` registered as DI singleton with tracker discovery
- All test classes receive `IPortableCrypto` via constructor injection

## 4.6.0

### Wasm Fiber-Based Barrier Dispatch

Complete rewrite of the Wasm backend's barrier synchronization model. Kernels with barriers now use a **fiber-based phase dispatch** - each barrier becomes a yield point where the kernel saves state and re-enters at the next phase. A **Wasm-native phase dispatcher** handles the entire thread/phase loop inside WebAssembly, eliminating JS-Wasm boundary crossings between phases. Barriers use **pure spin synchronization** via `i32.atomic.load` loops for correct multi-worker execution at full `hardwareConcurrency`.

- **Full ILGPU Algorithms on Wasm** - All RadixSort variants (int, uint, float, pairs, descending, 100K-4M+ elements), Scan, Reduce, Histogram. Previously limited to <=64 elements.
- **Pure spin barriers** - Replaced `memory.atomic.wait32`/`memory.atomic.notify` with atomic load spin loops after discovering a [V8 Atomics.wait visibility bug](https://issues.chromium.org/issues/495679735) where `wait32` returning "not-equal" does not provide happens-before guarantees for third-party stores with 3+ workers. [Live interactive demo](https://lostbeard.github.io/v8-atomics-wait-bug/).
- **20+ bugs fixed** - fiber yield-per-phase, br depth miscalculation, scratch overflow, shared memory stomping, stale dispatch state, completion state persistence, shared memory alloca overlap (same-size dedup), IR address space aliasing (LowerStructures -> LowerArrays -> InferAddressSpaces chain), struct/scratch overlap, per-worker scratch isolation, atomic RMW opcode table, unsigned comparison, Float16, ViewSourceSequencer, subViewByteOffset, CopyFromBuffer, and more.
- **ShaderDebugService** - auto-dumps all generated WGSL, GLSL, and Wasm binaries to a local folder on every kernel compilation. Backend-organized subfolders. IDB persistence. Full metadata headers.
- **Test results writer** - `UnitTestsView` writes `latest.json` (live progress) and timestamped `test-run-*.json` (history) to the debug folder

## 4.4.0

### Capturing Lambda Kernels

Write GPU kernels as C# lambdas that capture local variables. Captured scalar values are automatically passed to the GPU at dispatch time - no boilerplate, no separate static methods.

```csharp
int multiplier = 5;
float offset = 0.5f;
var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>>(
    (index, buf) => { buf[index] = index * multiplier + offset; });
kernel((Index1D)length, buffer.View);
```

### DelegateSpecialization - Higher-Order GPU Kernels

Write one kernel that accepts different operations as parameters. The delegate is resolved at dispatch time and its body is inlined directly into the kernel via compile-time specialization - no function pointers, no overhead.

```csharp
static void MapKernel(Index1D index, ArrayView<int> buf,
    DelegateSpecialization<Func<int, int>> transform)
{
    buf[index] = transform.Value(buf[index]);
}

static int Negate(int x) => -x;
static int DoubleIt(int x) => x * 2;

var kernel = accelerator.LoadAutoGroupedStreamKernel<
    Index1D, ArrayView<int>, DelegateSpecialization<Func<int, int>>>(MapKernel);

kernel(size, buffer, new DelegateSpecialization<Func<int, int>>(Negate));
kernel(size, buffer, new DelegateSpecialization<Func<int, int>>(DoubleIt));
```

## 4.0.0

- **WebGPU backend refactor** - `SharedMemoryResolver`, `UniformityAnalyzer`, per-function emulation trimming, dead variable elimination, i64 constant hoisting, WGSL pre-validation
- **WebGPU RadixSort** - All variants passing (4M+ elements, pairs, descending)
- **Device loss detection** - WebGPU `device.lost` promise, WebGL `webglcontextlost` event
- **Unified test infrastructure** - `PlaywrightMultiTest` runs all tests (desktop + browser) in a single `dotnet test` invocation
