# SpawnDev.ILGPU: plans

What TJ asked for, with date and state. Read it at the start of a session, add a new wish the same day, go through it before each release.
Collected on 2026-12-28 from TJ's messages to Data since 2026-11-27. Older wishes may be missing: add them when they turn up.

## Open

| Date | Wish | State |
|---|---|---|
| 12-26, 12-27 | Vulkan as a backend at some point: Quest 3, perhaps better than OpenCL in places, AV1 on the RX 590 | "Not to get into deeply now." Nothing begins without TJ's word |
| 12-28 | Processor speed for ML from Velocity, not from code written by hand | Runs; released in part (5.4.101), more in 5.4.102. What is left: end of `velocity-uniform-values-2026-12-27.md` |
| before 04-04 | The same buffer for two parameters of a WebGPU kernel, one of them only read | To check: from the old list beside this repository (April), where it was blocked. Everything else on that list is done, lambdas as kernels too |

## Holds for all work

| Date | Wish |
|---|---|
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
| 12-01 | QR codes from and to JavaScript's image types | 5.4.63 |
| 12-14 | BrowserStack named in the README | there |
| 12-14 | Tests on real Macs through BrowserStack | in use |
| 12-22 | SIMD required for the Wasm backend | 5.4.96 |
| 12-25 | The current icon on the forks | in the packages |

Details of single pieces of work stand in `Plans/`.
