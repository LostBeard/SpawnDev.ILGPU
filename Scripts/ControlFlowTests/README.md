# ControlFlowTests

Random control flow for the WebGPU and WebGL generators and for Velocity. WGSL and GLSL have no `goto`, so the generators write a kernel's control flow
as nested ifs and loops (`CodeGen/StructuredFlowWriter.cs`; for WebGPU kernels with barriers the older walker in
`WGSLKernelFunctionGenerator.cs`). Velocity runs the lanes of a warp through all blocks together, each block under a mask. Mistakes there
give wrong results without an error, or loops that never end.

| File | What |
|---|---|
| `gen_flow_kernels.py` | Writes kernels with random jumps (also backwards, into loops), loops, `do ... while`, `break`, `continue`, `return` and switches. `1 32` gives the committed tests `RandomControlFlow_*` (every backend against the CPU accelerator). |
| `offline.py <first seed> <kernels> [--structs]` | The same kernels with other seeds, without a GPU: generates the shaders, runs them in Node, compares with .NET, validates with naga, and runs the kernels on every Velocity device of the CPU (2 to 16 lanes), at every optimization level. With `--structs` they also change a local struct (fields of 1, 4 and 8 bytes, a struct in it, helpers with `ref`); `run_shaders.js` does not know structs, so those shaders are only validated. The IR is verified after every pass. |
| `run_shaders.js` | Turns the WGSL and GLSL of these kernels into JavaScript and runs it. |
| `Offline/` | The program `offline.py` builds: shaders and expected results, and the kernels on Velocity (`velocity <first> <step>`). |

Run `offline.py` with seeds that were not used before after every change to the writers, to Velocity's passes or to a pass that moves
values between blocks. It checks what the generators
wrote, not what a browser's shader compiler makes of it: `../WgslScreen/tint_chrome.js` shows whether Chrome accepts every kernel, and the
PMT tests run them.

Found with it on 2026-12-23: the shapes listed in CHANGELOG 5.4.96, all wrong in released versions, and the mistakes in the first drafts
of their fix. A kernel type the generator does not write stays untested: before it had `do ... while` loops, it missed three of them, and before it had structs, an address out of scope in WGSL and two mistakes on Velocity. Velocity gave wrong
results, never ended or read a null address in 67 of 480 kernels, all with a `goto` into a loop: it lacked a pass that gives each loop one entry
(`SingleEntryLoops`), and the null addresses came from `InferAddressSpaces`, a pass every backend uses.
