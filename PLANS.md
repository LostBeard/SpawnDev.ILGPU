# SpawnDev.ILGPU: plans

What TJ asked for, with date and state. Read it at the start of a session, add a new wish the same day, go through it before each release.
Collected on 2026-12-28 from TJ's messages to Data since 2026-10-13. Older wishes may be missing: add them when they turn up.

## Priority (TJ, 2026-12-28)

**BrainSpawn and the stack it runs on come first, then SpawnGen, then everything else.** These two can show how powerful and useful the SpawnDev stack is, if we do it right.

- Full support for the popular models, with the best performance we can give them. Only quality comes before performance.
- User interface, ML and P2P: professional and jaw-droppingly powerful. Nothing sloppy.
- What makes the stack unique: no Python, and no native dependencies like llama.cpp.
- Some of the older wishes may still apply, but they wait behind this.

## Open

| Date | Wish | State |
|---|---|---|
| 12-26, 12-27 | Vulkan as a backend at some point: Quest 3, perhaps better than OpenCL in places, AV1 on the RX 590 | "Not to get into deeply now." Nothing begins without TJ's word |
| 12-28 | Processor speed for ML from Velocity, not from code written by hand | Runs; released in part (5.4.101), more in 5.4.102. What is left: end of `velocity-uniform-values-2026-12-27.md` |

- **`view.SubView(0, n)` with 32-bit indices on a view of more than 2^31 elements (Data, 2027-01-01):** refused with "Index/Extent X out of bounds" although the piece fits, because `ArrayViews.tt` compares with `(int)Extent.X`, and `ComputeLinearIndex` takes `IntExtent`. `SubView(0L, (long)n)` works. An error, no wrong result, but met twice in one day with growing buffers, whose views are long by design. The check runs on the host and in every kernel's IR: measure compile time and kernel code before and after.

## From older sessions: may no longer apply

Found on 2026-12-28 while going through old sessions. Plans change: ask TJ before starting on one, then move it up or delete it.

| Date | Wish | State |
|---|---|---|
| before 04-04 | The same buffer for two parameters of a WebGPU kernel, one of them only read | To check: from the old list beside this repository (April), where it was blocked. Everything else on that list is done, lambdas as kernels too |
| 10-20 | Velocity in 32-bit processes | "Not something we are working on any time soon (as in maybe never)". Notes: `Plans/velocity-as-production-cpu-backend-2026-10-20.md` |
| 10-20 | The core libraries (ILGPU, ILGPU.Algorithms) merged into ours: "not far from just merging those libs by end of year anyways" | Not done: they are still two packages. A remark, not an order |
| 09-16 | `SpawnDev.ILGPU.P2P` also arranges work over several accelerators | Not checked |
| 09-21 | A full plan for mining a coin with SpawnDev.ILGPU, as a test and a proof | No such plan in `Plans/` |

## Holds for all work

| Date | Wish |
|---|---|
| 10-20 | README and Docs are brought up to date with each release; release texts short and without em dashes |
| 11-12 | A way around a fault of others is tracked in public and goes when the fault is fixed |
| 11-17 | Not much time for the speed of the CPU backend: it is for debugging |
| 11-28 | A fix that makes us slower than others who get the same answer is a bad fix |
| 12-01 | When someone upstream suggests a fix, test it and show the result, do not only offer to |
| 12-14, 12-17 | A public repo that shows the fault before each report; fill in all fields that help |
| 12-16 | Report only what is certainly a bug: not our code, and not allowed by the specification |
| 12-22 | Fewer releases on nuget.org, with a full gate each. 12-24: one a day is soft, a needed release does not wait |
| 12-22 | WebGPU is the star; Wasm and WebGL sing in the background |
| 12-22 | Only proper fixes, no ways around |

## Done

| Date | Wish | State |
|---|---|---|
| before 04-04 | Lambdas as kernels | in, `Docs/kernels.md` |
| 10-13 | `WasmDedup=false` for faster test builds, in the documentation | README, `Docs/getting-started.md` |
| 10-20 | Velocity in `AllAccelerators` in place of CPU, no CPU in the browser | in |
| 11-26 | Node tests on the Dawn project's own package | in, `Examples/08-NodeWebGPU` |
| 12-01 | QR codes from and to JavaScript's image types | 5.4.63 |
| 12-14 | BrowserStack named in the README | there |
| 12-14 | Tests on real Macs through BrowserStack | in use |
| 12-22 | SIMD required for the Wasm backend | 5.4.96 |
| 12-25 | The current icon on the forks | in the packages |

Details of single pieces of work stand in `Plans/`.
