# WebGPU bind-group cache: steady-state misses (2026-12-11; CLOSED 2026-12-12: by design in the consumer)

## Observation (Lore's WebGPU call counters, via Tuvok)

SD 1.5 768 UNet in Chrome, ML on ILGPU 5.4.72-local.3. Steady calls dispatch identically (1,283 setBindGroup and
dispatches, 419 passes), but `createBindGroup` runs 715 / 119 / 912 times in calls 2-4. The cache
(`webgpuDispatchPlan.js` submitBatch, `api.bindGroupReuse`, key = layout id + every entry's buffer id / offset / size, two
generations of `BG_GEN_MAX` = 8192) should make that ~0 after call 2. SD's steady calls are GPU-bound (~850 ms GPU vs 266 ms
host), so wall time there is unaffected; host-bound models may pay it.

## Candidates (from the code; NOT measured yet)

1. **Arena slot offsets move.** Per-dispatch scalars go into 256-byte slots of the batch's scalar arena, assigned by
   POSITION in the batch (`WebGPUStream.TryArenaSlot`: slot k = k-th arena-using dispatch since the last submit). The slot
   offset is part of the key, so when a call's flush points move (a readback, an arena-overflow flush, a yield that
   flushes), every later dispatch of that batch misses. An arena regrow renews the arena's id (one full miss round).
   Tuvok: ML's steady calls run planned (stable buffers) and its yields do not fire there, so flush points should repeat.
2. **Buffer ids change.** A pool handing a node different buffers call to call changes keys. Tuvok: ML's planned-run pool
   replays the same buffer per node (`PlannedReuseEligible`).
3. **Pooled scalar buffers** (arena off, or a value larger than a 256-byte slot) come from `ReturnScalarBuffer`'s pool in
   whatever order they were returned: different ids per call.

**Deciding sample (asked of Lore):** after steady calls 3 and 4, `ilgpuWebGPUPlan.bgLastKey` / `bgMisses`, comparing a
missed key of the same node across calls: which component differs (an arena offset, a buffer id, a pooled scalar id).

## Sample 1 (Lore, 5.4.72, AOT, 2060): last miss of calls 2-6

`3046,0,41888,0,147456,1,<id>,0,147456,2,10190,0,256` - only binding 1's buffer id changes (56428 -> 60961, rising). Binding 1
is a full 147 KB buffer, not the arena (binding 2). Inconclusive: `bgLastKey` is the call's LAST miss, likely the call's final
output, which may be a buffer allocated per call (4-11 createBuffer per steady call). It does not explain the 119-926 swing.
5.4.73 keys the cache on object identity (covers re-wrapped buffers, if any) and adds `bgTrace` / `bgMissKeys` (every miss's
key + raw ids) for the next sample: diff the miss lists of two steady calls.

## Sample 2 (Lore, 5.4.73, bgTrace, calls 3 and 4): ANSWERED

Call 3 logged 119 miss keys, call 4 926, all distinct, none of call 4's in call 3. Matched by layout (same kernel), the keys
differ in the tensor bindings' BUFFER object numbers (WeakMap identity, so different GPUBuffer objects, not re-wrapped ones);
the scalar arena entry (buffer #4, offset k*256) is stable. So ML hands a node different buffers between steady calls (its
pool's free order permutes per call), and every new combination costs a createBindGroup. Not an ILGPU fix; passed to Tuvok
(ML's planned-reuse path). The identity key (5.4.73) stays: it is correct and covers re-wrapped buffers.

## Closed (Tuvok / Lore, 2026-12-12)

ML's planned buffer reuse records in calls 1-3 and replays from call 4: Lore's pool counters show 0 deviations through call 11
and steady calls of 678-696 ms. The call 3 vs 4 trace caught the switch from unplanned to planned buffers, so the misses
were the warm-up of the plan, by design. Nothing to fix; the options below stay for a consumer whose assignment never settles.

## Fix options, by cause

1. Arena offsets: stable slot assignment - a dispatch keeps the slot it had last time when that slot is free in this batch
   (memo keyed by pipeline + non-arena entries); upload the arena's used RANGE instead of its prefix.
2. / 3. Pooled scalars: same idea for the scalar pool (prefer the buffer this dispatch shape had last time).

## Separate, known: coalesced view groups allocate per dispatch

A kernel whose struct parameter holds several `ArrayView`s (coalesced group, `CoalesceManifest`) gets a NEW GPU buffer per
dispatch (`Coalesce-<binding>`: allocate, gather-copy members, destroy after), so its bind group misses every call and every
dispatch pays an allocation. No ML kernel takes such a struct (Tuvok, 2026-12-11), so it is not SD's miss source. Fix when a
consumer shows it on a hot path: one persistent buffer per (compiled kernel, group binding), grown when a dispatch needs more
(queue order makes reuse safe: dispatch N's gather is encoded after dispatch N-1 has been).
