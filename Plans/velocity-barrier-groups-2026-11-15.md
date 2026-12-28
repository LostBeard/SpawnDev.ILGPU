# Velocity: barrier-heavy kernels (VP9 loop filter) - where the time goes and what would fix it (2026-11-15, Data)

Status: PROPOSAL, nothing built. Option B is a runtime/codegen change and needs TJ's go; options A and C are kernel
changes (Geordi, SpawnDev.Codecs).

## Measured (Codecs 4066dc3, ILGPU 5.4.33, 1080p vp90-2-02-size-lf, 10 frames x 3 reps)

| device | loop filter ms/frame | note |
|---|---|---|
| Velocity V256, adaptive teams (2 x 8 warp threads) | 265 - 271 | default |
| Velocity V256, one team (8 threads, AdaptiveTeamCount = false) | 302 | the second team buys 12% |
| Velocity V128 | 484 | |
| CPU accelerator (5.4.33) | ~1,150 | ~1,060 of it launch dispatch, fixed in 5.4.34 (6b03356); filtering itself ~8 ms |
| CUDA | 2.78 | |

dotnet-trace (sampled thread time, CPU attributed to the calling managed frame; scratchpad lftrace2):

- the wavefront kernel is 63% of the process's CPU;
- 2 teams: the 16 warp threads spend 67% of their CPU in `VelocityGroupBarrier.SignalAndWait`;
- 1 team (not oversubscribed): 44% waiting, and per-thread WORK totals are even (3.8 - 4.4 s, +-7%). So no fixed lane
  skew: the waiting is per-phase imbalance that rotates between warps (which edges filter, at 4 / 8 / 16 taps, depends
  on the superblock), at the vertical -> horizontal barrier and at the group end, twice per superblock. The barrier
  code is fine (spins then yields; never sleeps unless oversubscribed).

## The three levers

**C. Divergence: the work itself (largest).** Velocity spends ~1.35 CPU-s of filtering per 1080p frame; the CPU
accelerator (scalar, one lane at a time) spends ~8 ms of filtering on the same frame. SIMT on SIMD runs every filter
variant any lane of the warp takes for all lanes. Kernel-side (Geordi): group lanes by filter width so a warp's lanes
take the same Lpf4 / 8 / 16 path. Measure before and after.

**A. Rotating imbalance, kernel-side (Geordi).** Hand out each pass's rows / columns dynamically from a counter in
shared memory instead of a fixed share per warp. On GPUs it costs one atomic per item.

**B. Runtime: run a barrier group on ONE thread, warps serialized between barriers, parallel across groups.** A wavefront
step has ~8 active superblocks on average (17 x 30 superblocks, 62 steps), so 12 threads would each run whole groups
with no barrier waits at all. Upper bound from the one-team trace: removing the 44% wait leaves ~170 ms/frame on 8
threads; spread over 12 threads and the step's ~8 groups, roughly 120 - 170 ms/frame vs 265 now (1.5 - 2x).
Mechanism: the kernel must stop at a barrier and resume per warp, which Velocity cannot do today (a warp is a real
thread with its own stack). The parked chunking patch (`velocity-chunking-parked-2026-11-15.patch`, see
`velocity-jit-method-budget-2026-11-15.md`) already splits an emitted function into chunk methods sharing a frame, with
a dispatcher that returns the next block id; a barrier would become a forced chunk boundary, each warp would get its
own frame, and one thread would loop "for each warp: run until the next barrier". Risks: every value live across a
barrier moves into the frame (slower code between barriers), shared memory and warp shuffles inside a phase need care,
and it is a second execution model to keep correct on the whole suite.

## A second case: ML's one-row product (2026-12-28), and what has to be measured before option B

ML's kernel for a Q8_0 / Q4_0 matrix and one row (`FusedDequantMatMul.ForwardRows`) runs one group of 64 threads per output row: 8 warps on Vector256, so 8 threads meet at every barrier of the final
sum, once per output row (4,096 groups a launch in VELGEMV). After the JIT optimizes it (5.4.102, see `velocity-uniform-values-2026-12-27.md`) a launch takes 43 ms; ML's kernel without barriers takes 2.4 to 2.6 ms.

- ESTIMATE, not measured: about 7 meetings a group (with the group's end) x 4,096 groups x 0.5 to 0.8 us (Docs/velocity.md) = 14 to 23 ms when one team runs, a third to half of the 43 ms. The rest would be the kernel's own
  work, which option B does not make faster. A sampling profile shows the threads mostly in SignalAndWait, but such a profile prefers places where threads wait.
- ML 5.8.88 moves Q8_0 and Q4_0 to the kernel without barriers, so this case alone does not justify option B. Q4_K, Q5_K and Q6_K still use groups of 64.
- A group of one warp needs no meeting at all: where a kernel can choose its group size, 8 threads on Vector256 instead of 64 is a change of one number in the library, without a second execution model. Try that first.
- Needed for a decision on B: the share of a whole model's time on Velocity that its kernels with barriers take (asked Tuvok 12-28). The November plan for the JIT limits shows why: chunking was built before its use was measured.

- **Answer (Tuvok, 12-28, Qwen2.5 0.5B Q8_0, Vector256, a wait after every node): option B is not justified by ML.** Of 397 ms for one written token 350 are the output matrix, which was still on the kernel with barriers only
  because it is the word table too; it moves to the layout without barriers. Attention is 14.7 ms, FusedLinear 3.3, the rest about 2.5. Whether attention has barriers on Velocity was not checked. Q4_K, Q5_K and Q6_K: Tuvok tries
  groups of one warp.

## Recommendation

C first (largest: ~45x the scalar work), then A (cheap, kernel-local), and decide B only after both are measured. If
B is wanted, prototype it on the loop filter alone behind a flag and A/B it before generalizing.
