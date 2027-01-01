'use strict';
// SpawnDev.ILGPU WebGPU dispatch-plan replay helper (loaded on demand via dynamic import of
// _content/SpawnDev.ILGPU/webgpuDispatchPlan.js - the glWorker.js static-asset pattern).
//
// A dispatch plan is a flat JS array of 7-element tagged records:
//   [0, pipeline, bindGroup, x, y, z, submitAfter]            - compute dispatch (submitAfter 1 = end the
//                                                               command buffer right after it: the NVIDIA
//                                                               large-function-array WORKAROUND,
//                                                               https://github.com/LostBeard/SpawnDev.ILGPU/issues/10)
//                                                               z = 0: x groups in portions of y (see launch below)
//   [1, srcBuffer, srcOffset, dstBuffer, dstOffset, size, 0]  - copyBufferToBuffer
//   [2, buffer, offset, size, 0, 0, 0]                        - clearBuffer (zero-fill)
// It is recorded ONCE by WebGPUDispatchPlan during a capture forward (the plan array holding the
// GPU objects is what keeps them alive - .NET-side wrapper disposal is irrelevant), then replayed
// here with a SINGLE .NET->JS interop crossing per forward: this loop re-encodes every operation
// into one command encoder in pure JS (microseconds per entry) and submits one command buffer.
// This is the browser twin of CUDA graph replay - WebGPU has no graph API, but the command encoder
// IS the graph recorder, and WebGPU guarantees ordering with implicit synchronization between
// passes/copies on the same queue.
(() => {
    // Bind-group cache generation size (per device). Two generations: a lookup that misses the current one but hits the
    // previous one promotes the group; when the current generation passes this size it becomes the previous one and the
    // old previous one is dropped. So a group used at least once per generation is never dropped, while groups of a
    // shape no longer in use age out. MEASURED 2026-10-02 (Anaglyphohol DAv3 video): one input shape is ~2.8k distinct
    // groups, but the adaptive depth level cycles through many shapes (55k groups in all) - a single map cleared at a
    // cap kept dropping the hot shape (20% hits); with generations the hot shapes stay.
    const BG_GEN_MAX = 8192;
    // One launch. z = 0: a kernel with locks (64-bit atomics), x groups in portions of y, each over before the next one starts
    // (WebGPU orders the dispatches of a pass that write the same buffer): WGSLKernelFunctionGenerator.PortionsPrologue.
    const launch = (pass, x, y, z) => {
        if (z !== 0) pass.dispatchWorkgroups(x, y, z);
        else for (; x > 0; x -= y) pass.dispatchWorkgroups(Math.min(x, y));
    };
    const TS_CAP = 4096;      // timestamps per query set (2 per timed dispatch); the spec maximum is 4096
    const api = {
        // JS-side timing of the most recent replay() call on this page: encodeMs = the re-encode
        // loop (createCommandEncoder .. last op), submitMs = enc.finish() + queue.submit(). GPU
        // EXECUTION is not included - it completes asynchronously after submit (await
        // onSubmittedWorkDone / SynchronizeAsync for that). Reading performance.now() is ~free,
        // so this records unconditionally; .NET fetches it on demand only.
        last: { ops: 0, encodeMs: 0, submitMs: 0 },
        // Per-device staging buffer for submitBatch's ordered host uploads (tag 4). Grows, never shrinks.
        _staging: new WeakMap(),
        // Per-device bind-group cache for submitBatch (api.bindGroupReuse): key = layout id + every entry's
        // (binding, buffer id, offset, size) -> GPUBindGroup, in two generations of up to BG_GEN_MAX (see there), so a
        // workload whose buffers churn costs a bounded amount of memory. bgHits/bgMisses are cumulative counters.
        _bindGroups: new WeakMap(),
        bgGenMax: BG_GEN_MAX,   // (tests make it small)
        // buffer -> Set of the cached entries { group, key, cache, buffers } that name it. WebKit keeps the memory of a destroyed
        // buffer for as long as a bind group refers to it (Lore, Safari 26.4, 2026-12-30: SD-Turbo's page ended at 3.8 GB), so
        // a buffer that is destroyed takes its groups out of the cache. They could never be used again anyway.
        _groupsOf: new WeakMap(),
        bgReleased: 0,          // groups dropped because one of their buffers was destroyed (diagnostic counter)
        _keepGroup(cache, key, group, buffers) {
            const entry = { group, key, cache, buffers };
            cache.cur.set(key, entry);
            for (const b of buffers) {
                const s = api._groupsOf.get(b);
                if (s === undefined) api._groupsOf.set(b, new Set([entry])); else s.add(entry);
            }
        },
        _forgetGroup(entry) {
            for (const b of entry.buffers) { const s = api._groupsOf.get(b); if (s !== undefined) { s.delete(entry); if (s.size === 0) api._groupsOf.delete(b); } }
        },
        _releaseGroupsOf(buffer) {
            const entries = api._groupsOf.get(buffer);
            if (entries === undefined) return;
            for (const e of Array.from(entries)) { e.cache.cur.delete(e.key); e.cache.prev.delete(e.key); api._forgetGroup(e); api.bgReleased++; }
        },
        // A new generation. What was not used during the last one goes, and must not stay in the sets of buffers that live on.
        _turnGroups(cache) {
            for (const [key, e] of cache.prev) if (cache.cur.get(key) !== e) api._forgetGroup(e);
            cache.prev = cache.cur; cache.cur = new Map(); api.bgDrops++;
        },
        // How many groups the device's cache holds, and how many of them name the buffer (tests).
        cachedGroups(device) { const c = api._bindGroups.get(device); return c === undefined ? 0 : new Set([...c.cur.values(), ...c.prev.values()]).size; },
        cachedGroupsOf(buffer) { return api._groupsOf.get(buffer)?.size ?? 0; },
        // Wraps GPUBuffer.destroy, once. Before hookQueue wraps it: a destroy that waits behind queued work then drops the
        // groups when it runs, and not before that work has put them into the cache again.
        _hookDestroy() {
            if (api._destroyHooked || typeof GPUBuffer === 'undefined') return;
            api._destroyHooked = true;
            const proto = GPUBuffer.prototype, destroy = proto.destroy;
            proto.destroy = function () { api._releaseGroupsOf(this); return destroy.call(this); };
            api._aged = api._watched();
        },
        // ── GARBAGE THAT HOLDS DEVICE MEMORY (WebGPUBackend.CollectAfterDestroyedBytes) ────────────────────────────────
        // WebKit keeps the memory of a destroyed buffer until every bind group that named it is COLLECTED: to drop the group is not enough.
        // MEASURED 2027-01-01 (iPhone 17 Pro and 14, Safari 26; SpawnDev.AI tools/browser-probes/worker_memory.js): 1,088 MB destroyed and made
        // again at once, five times, is no problem without bind groups; with one for each buffer the page freezes for good in the second or
        // third round. Waiting does not help (nothing collected in 8 s). Empty ArrayBuffers of 16 MB do, whose pages are never touched: 4 to 10
        // of them, one each turn, and all groups are gone within 1 to 100 ms, those too that had lived through earlier collections.
        // A collection is seen by objects that nobody else holds. They have to be old ones (from the last time), since a quick
        // collection takes young objects only and the groups of a model are old.
        _aged: null,
        collected: { times: 0, turns: 0, ms: 0, left: 0 },      // how often, and the last time: turns, time, watched objects that were still there
        _watched() {
            if (typeof FinalizationRegistry === 'undefined') return null;
            const w = { things: [], left: 8, seen: null };
            w.seen = new FinalizationRegistry(() => { w.left--; });
            for (let i = 0; i < 8; i++) { const o = { i }; w.things.push(o); w.seen.register(o, 0); }
            return w;
        },
        // Litters until most of the watched objects are gone (one may still lie on the stack).
        async _litterUntilGone(w, mostMs) {
            const t = performance.now(); let turns = 0;
            for (w.things.length = 0; w.left > 2 && performance.now() - t < mostMs; turns++) {
                try { api._litter = new ArrayBuffer(16 << 20); } catch { }
                await new Promise(r => setTimeout(r, 0));
            }
            api._litter = null;
            return turns;
        },
        // Whether it was seen that the browser collected.
        async collectGroups(mostMs) {
            const t = performance.now(), old = api._aged ?? api._watched(); if (old === null) return false;
            const turns = await api._litterUntilGone(old, mostMs), ms = performance.now() - t;
            // the ones for the next time become old: they live through one collection
            api._aged = api._watched(); await api._litterUntilGone(api._watched(), mostMs / 4);
            api.collected = { times: api.collected.times + 1, turns, ms, left: old.left };
            return old.left <= 2;
        },
        _ts: new WeakMap(),   // device -> GPU timestamp state of timed eager dispatches (tsFinish / drainTimestamps)
        bgHits: 0,
        bgMisses: 0,
        bgDrops: 0,      // generations started (first use per device, then one per rotation)
        bgLastKey: '',   // the most recent miss's key (diagnostic)
        // Diagnostics: set bgTrace = true and every bind-group miss appends its key (object numbers: layout, then binding,
        // buffer, offset, size per entry) plus the record's raw SpawnJS ids to bgMissKeys (up to 20,000). Compare two steady
        // calls' lists to see which binding differs; clear with bgMissKeys.length = 0.
        bgTrace: false,
        bgMissKeys: [],
        // A stable small number per GPU object (bind-group cache keys): a WeakMap, so a collected object takes its entry along.
        _objKeys: new WeakMap(),
        _objKeyNext: 1,
        _objKey(o) {
            let k = api._objKeys.get(o);
            if (k === undefined) { k = api._objKeyNext++; api._objKeys.set(o, k); }
            return k;
        },
        // ── DEFERRED PIPELINE BUILDS (WebGPUBackend.DeferPipelineBuilds) ───────────────────────────────────────────────
        // A first-use pipeline built with createComputePipeline compiles inside the GPU process when its first command
        // runs, one at a time with the queue waiting (SD 1.5's first UNet call: nine 0.4-1 s stalls, Lore's Chrome trace,
        // 2026-12-11). createComputePipelineAsync compiles on worker threads, in parallel - but returns no pipeline yet. So a
        // new pipeline is a stand-in the batch records name by id; a batch that uses one still building is QUEUED (a per-
        // device chain) and encoded when its pipelines are ready, and the host keeps recording. ORDER: while a device has
        // queued work, every queue operation anyone issues on it (submit, writeBuffer, writeTexture,
        // copyExternalImageToTexture, onSubmittedWorkDone) and every buffer mapAsync / destroy waits behind that work, so
        // what the app observes is the order it issued. The chain's own steps run with _inChain set and go straight through.
        _gates: new WeakMap(),     // device -> { tail: Promise, jobs: number }
        _gateSet: new Set(),       // the open gates (a buffer does not know its device: mapAsync / destroy wait on all)
        _hooked: new WeakSet(),    // queues whose methods are wrapped
        _inChain: 0,
        deferredBatches: 0,        // batches queued behind a pipeline build (diagnostic counter)
        deferredPipelines: 0,      // pipelines created deferred by a launch (diagnostic counter)
        aheadPipelines: 0,         // ... and by PrecompileAsync, before any launch (diagnostic counter)
        _building: new WeakMap(),  // device -> how many of both are not ready yet
        deferredLabels: [],        // their labels (the kernel entry points), up to 500
        destroysDeferred: 0,       // buffer destroy() calls that waited behind queued work (diagnostic counter)
        destroysDeferredDone: 0,   // ... and that have run since: equal when none is still waiting

        // Starts building a pipeline asynchronously and returns [pipelineStandIn, layoutStandIn]: plain objects C# holds and
        // names in batch records. The stand-in resolves to the real pipeline (and its getBindGroupLayout(0)) when the async
        // build completes, or on demand (resolveDeferred), which builds it synchronously exactly as the non-deferred path does.
        // ahead: PrecompileAsync asks for it, no launch yet.
        createPipelineDeferred(device, code, entryPoint, label, ahead, constants) {
            api.hookQueue(device);
            const module = device.createShaderModule({ code });
            const compute = { module, entryPoint };
            if (constants) compute.constants = constants;
            const p = { __ilgpuDeferred: true, device, desc: { layout: 'auto', compute, label: label || entryPoint }, pipeline: null, layout: null, error: null, promise: null };
            p.promise = device.createComputePipelineAsync(p.desc).then(
                pl => { if (p.pipeline === null) { p.pipeline = pl; p.layout = pl.getBindGroupLayout(0); } },
                e => { p.error = e; })    // resolveDeferred then builds it synchronously, so the error surfaces where it does today
                .finally(() => api._building.set(device, api._building.get(device) - 1));
            api._building.set(device, (api._building.get(device) ?? 0) + 1);
            if (ahead) { api.aheadPipelines++; return [p, { __ilgpuDeferredLayoutOf: p }]; }
            api.deferredPipelines++;
            // diagnostics: which kernels were built deferred (on a warm visit, the ones nothing prebuilt)
            if (api.deferredLabels.length < 500) api.deferredLabels.push(p.desc.label);
            return [p, { __ilgpuDeferredLayoutOf: p }];
        },
        resolveDeferred(p) {
            if (p.pipeline === null) { p.pipeline = p.device.createComputePipeline(p.desc); p.layout = p.pipeline.getBindGroupLayout(0); }
            return p.pipeline;
        },
        resolveDeferredLayout(p) { api.resolveDeferred(p); return p.layout; },
        // Ends when the build does: '' or why it failed.
        async whenBuilt(p) { await p.promise; return p.error === null ? '' : String(p.error.message || p.error); },
        pipelinesBuilding(device) { return api._building.get(device) ?? 0; },
        _deferredError: null,
        takeDeferredError() { const e = api._deferredError; api._deferredError = null; return e ?? ''; },
        // Every object a batch's records name, by id (a plain object, indexed like spawnJSObjects).
        _snapshotObjects(rec, n, arenaRId, arenaWId) {
            const objs = globalThis.SpawnJSInterop.spawnJSObjects;
            const held = Object.create(null);
            const take = (id) => { if (id > 0 && !(id in held)) held[id] = objs[id]; };
            take(arenaRId); take(arenaWId);
            for (let i = 0; i < n;) {
                const tag = rec[i];
                if (tag === 0) {
                    take(rec[i + 1]); take(rec[i + 2]);
                    const ne = rec[i + 3];
                    for (let e = 0, j = i + 7; e < ne; e++, j += 4) take(rec[j + 1]);
                    i += 7 + 4 * ne;
                } else if (tag === 1) { take(rec[i + 1]); take(rec[i + 3]); i += 6; }
                else if (tag === 2) { take(rec[i + 1]); i += 4; }
                else { take(rec[i + 1]); i += 5; }   // tags 3, 4
            }
            return held;
        },
        // The pipelines of a batch's dispatch records that are still building (null: none).
        _pendingPipelines(rec, n) {
            const objs = globalThis.SpawnJSInterop.spawnJSObjects;
            let pending = null;
            for (let i = 0; i < n;) {
                const tag = rec[i];
                if (tag === 0) {
                    const o = objs[rec[i + 1]];
                    if (o && o.__ilgpuDeferred === true && o.pipeline === null && o.error === null) (pending ??= []).push(o.promise);
                    i += 7 + 4 * rec[i + 3];
                } else if (tag === 1) i += 6;
                else if (tag === 2) i += 4;
                else i += 5;   // tags 3, 4
            }
            return pending;
        },
        // Queues `body` on the device's chain, after everything queued before it and after `waitFor` (may be null).
        enqueue(device, waitFor, body) {
            let g = api._gates.get(device);
            if (!g) { g = { tail: Promise.resolve(), jobs: 0 }; api._gates.set(device, g); api._gateSet.add(g); }
            g.jobs++;
            g.tail = g.tail
                .then(() => waitFor)
                .then(() => { api._inChain++; try { body(); } finally { api._inChain--; } })
                .catch(e => {
                    // thrown back into .NET at the next SynchronizeAsync (WebGPUNativeAccelerator.ThrowIfGpuErrors), as the
                    // same failure would have been thrown from Flush without deferral
                    console.error('[SpawnDev.ILGPU] deferred WebGPU work failed:', e);
                    const m = String((e && e.message) || e);
                    api._deferredError = api._deferredError ? api._deferredError + ' | ' + m : m;
                })
                .finally(() => { if (--g.jobs === 0 && api._gates.get(device) === g) { api._gates.delete(device); api._gateSet.delete(g); } });
            return g.tail;
        },
        _copyData(d) {
            if (d instanceof ArrayBuffer) return d.slice(0);
            if (typeof SharedArrayBuffer !== 'undefined' && d instanceof SharedArrayBuffer) return d.slice(0);
            if (d instanceof DataView) return new DataView(d.buffer.slice(d.byteOffset, d.byteOffset + d.byteLength));
            return d.slice();   // a typed array: same type, same length, so element offsets stay valid
        },
        // Wraps the device's queue (and, once, GPUBuffer.prototype) so operations issued while the device has queued work
        // wait behind it. Unwrapped behaviour when nothing is queued: one Map lookup per call.
        hookQueue(device) {
            const q = device.queue;
            if (api._hooked.has(q)) return;
            api._hooked.add(q);
            const gated = () => api._inChain === 0 && api._gates.has(device);
            const submit = q.submit.bind(q), writeBuffer = q.writeBuffer.bind(q), writeTexture = q.writeTexture.bind(q);
            const done = q.onSubmittedWorkDone.bind(q);
            q.submit = (cbs) => { if (!gated()) return submit(cbs); api.enqueue(device, null, () => submit(cbs)); };
            q.writeBuffer = (buffer, offset, data, dataOffset, size) => {
                if (!gated()) return writeBuffer(buffer, offset, data, dataOffset, size);
                const copy = api._copyData(data);
                api.enqueue(device, null, () => writeBuffer(buffer, offset, copy, dataOffset, size));
            };
            q.writeTexture = (dest, data, layout, size) => {
                if (!gated()) return writeTexture(dest, data, layout, size);
                const copy = api._copyData(data);
                api.enqueue(device, null, () => writeTexture(dest, copy, layout, size));
            };
            q.onSubmittedWorkDone = () => gated() ? api._gates.get(device).tail.then(() => done()) : done();
            if (typeof q.copyExternalImageToTexture === 'function') {
                const copyExt = q.copyExternalImageToTexture.bind(q);
                // The source (a VideoFrame, an ImageBitmap) may be closed as soon as this returns, so it is copied NOW into a
                // new texture (no ordering hazard: nothing else uses it) and that texture is copied into the destination in order.
                q.copyExternalImageToTexture = (source, dest, size) => {
                    if (!gated()) return copyExt(source, dest, size);
                    const sz = Array.isArray(size) ? { width: size[0], height: size[1] ?? 1, depthOrArrayLayers: size[2] ?? 1 } : { width: size.width, height: size.height ?? 1, depthOrArrayLayers: size.depthOrArrayLayers ?? 1 };
                    const tmp = device.createTexture({ size: sz, format: dest.texture.format, usage: GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT });
                    copyExt(source, { texture: tmp, colorSpace: dest.colorSpace, premultipliedAlpha: dest.premultipliedAlpha }, sz);
                    api.enqueue(device, null, () => {
                        const enc = device.createCommandEncoder();
                        enc.copyTextureToTexture({ texture: tmp }, { texture: dest.texture, mipLevel: dest.mipLevel ?? 0, origin: dest.origin ?? { x: 0, y: 0, z: 0 }, aspect: dest.aspect ?? 'all' }, sz);
                        submit([enc.finish()]);
                        tmp.destroy();
                    });
                };
            }
            api._hookDestroy();
            if (!api._bufferHooked && typeof GPUBuffer !== 'undefined') {
                api._bufferHooked = true;
                const proto = GPUBuffer.prototype, mapAsync = proto.mapAsync, destroy = proto.destroy;
                const tails = () => api._inChain === 0 && api._gateSet.size > 0 ? Array.from(api._gateSet, g => g.tail) : null;
                proto.mapAsync = function (...a) {
                    const t = tails();
                    return t === null ? mapAsync.apply(this, a) : Promise.all(t).then(() => mapAsync.apply(this, a));
                };
                proto.destroy = function () {
                    const t = tails();
                    if (t === null) return destroy.call(this);
                    api.destroysDeferred++;
                    Promise.all(t).then(() => { api.destroysDeferredDone++; destroy.call(this); });
                };
            }
        },
        // ── WAITS IN FIREFOX BEFORE 164 ──
        // WORKAROUND: https://bugzilla.mozilla.org/show_bug.cgi?id=1870699 (fixed in Firefox 164). Older versions look for finished
        // GPU work every 100 ms, and at every submit: a read-back of 80 bytes takes 100 ms, and 1 ms if something is submitted
        // while it waits (measured by Lore on an RTX 2060, 2026-12-24). So while somebody waits, nothing is submitted again and
        // again: every millisecond at first, and at most every 1/20 of the time waited so far, up to 10 ms.
        _hurryQueues: new Set(),   // the queues that get the empty submits
        _hurryInstalled: false,
        _hurryWaits: 0,            // waits that have not ended yet
        hurrySubmits: 0,           // empty submits so far (diagnostic counter)
        // mode 0: on if this browser needs it; 1: on; 2: off. Returns 1 if it is on for the device.
        hurryWaits(device, mode) {
            const queue = device.queue, queues = api._hurryQueues;
            const version = /\bFirefox\/(\d+)/.exec(globalThis.navigator?.userAgent ?? '');
            if (mode === 2 || (mode !== 1 && !(version && +version[1] < 164))) { queues.delete(queue); return 0; }
            if (!queues.has(queue)) { queues.add(queue); device.lost.then(() => queues.delete(queue)); }
            if (api._hurryInstalled) return 1;
            api._hurryInstalled = true;
            // The queue's own submit, not one that hookQueue wrapped: an empty submit has no place in an order to keep.
            const submit = GPUQueue.prototype.submit, nothing = [];
            // A timer started by a timer waits 4 ms or more; one started by a message does not.
            const channel = new MessageChannel();
            let running = false, since = 0, last = 0;
            const tick = () => {
                if (api._hurryWaits === 0 || queues.size === 0) { running = false; return; }
                last = performance.now();
                for (const q of queues) {
                    try { submit.call(q, nothing); api.hurrySubmits++; } catch { queues.delete(q); }
                }
                channel.port2.postMessage(0);
            };
            // No timer in the first 10 ms: on Windows it may come 16 ms later.
            channel.port1.onmessage = () => {
                const now = performance.now(), waited = now - since;
                if (waited >= 10) setTimeout(tick, Math.min(10, Math.max(1, waited / 20)));
                else if (now - last >= 1) tick();
                else channel.port2.postMessage(0);
            };
            channel.port1.unref?.();   // Node: an open port must not keep the process alive
            const end = () => { api._hurryWaits--; };
            const hurried = wait => function (...a) {
                const p = wait.apply(this, a);
                if (queues.size > 0) {
                    api._hurryWaits++;
                    p.then(end, end);
                    since = performance.now();
                    if (!running) { running = true; channel.port2.postMessage(0); }
                }
                return p;
            };
            GPUBuffer.prototype.mapAsync = hurried(GPUBuffer.prototype.mapAsync);
            GPUQueue.prototype.onSubmittedWorkDone = hurried(GPUQueue.prototype.onSubmittedWorkDone);
            return 1;
        },
        // ── Interop cost probes ─────────────────────────────────────────────────────────────────
        // These do NOTHING on purpose. device.createBindGroup measured 1.14 ms per call in a Kokoro
        // pass (2,117 ms of 2,128 ms of the whole bind-group phase), and "1.14 ms" has three possible
        // owners with three different fixes: the .NET->JS crossing itself, MARSHALLING the descriptor
        // (its members are walked and rebuilt as a JS object per call - a layout reference, an entries
        // array, and a nested resource object per entry - so the cost scales with members), or Dawn's
        // own validation. A no-op crossing brackets the first; a no-op crossing that still marshals the
        // descriptor brackets the first two; whatever the real call costs beyond that is Dawn's.
        // noopDescriptor touches .entries.length so the marshalled object cannot be optimised away.
        noop(x) { return x | 0; },
        // WebGPUBackend.BatchSinglePass -> submitBatch (see there). Set from C# when the switch changes.
        setSinglePass(v) { api.singlePass = !!v; return 0; },
        // WebGPUBackend.BatchBindGroupReuse -> submitBatch's bind-group cache. Turning it off drops every cached group.
        setBindGroupReuse(v) { api.bindGroupReuse = !!v; if (!api.bindGroupReuse) { api._bindGroups = new WeakMap(); api._groupsOf = new WeakMap(); } return 0; },
        // DIAGNOSTIC ABLATION (WebGPUBackend.DiagSubmitAblation; results are garbage while set): 2 = skip createBindGroup
        // + the dispatch encode, 3 = return without doing anything. (A "skip only the scalar writes" mode ran every
        // kernel on stale loop bounds and HUNG the GPU - DXGI_ERROR_DEVICE_HUNG; 2 vs 3 measures the writes safely.)
        setAblation(v) { api.ablation = v | 0; return 0; },
        noopDescriptor(desc) { return desc && desc.entries ? desc.entries.length : 0; },

        // The SpawnJS instance whose wasm heap submitHeader reads (C# passes SpawnJSRuntime.DotnetInstance.Id once).
        // getHeap() returns the CURRENT heap buffer - it re-fetches it after memory growth detached the old one.
        setHeapSource(dotnetId) { api._heapInst = globalThis.SpawnJSInterop.getInstace(dotnetId); return 0; },
        // The batch submit's entry from WebGPUStream.SubmitBatch: ONE number crosses - the heap address of a pinned
        // Float64 header - and everything else is read from the wasm heap here:
        //   [0] device id  [1] records addr  [2] record count  [3] data addr  [4] data byte length
        //   [5] maxPassesPerSubmit  [6] upload bytes  [7..10] arenaR id, bytes, arenaW id, bytes
        //   [11] single pass (0/1)  [12] ablation  [13] bind-group reuse (0/1)  [14] GPU timestamps (0/1)
        // The records and data arrays are pinned C# arrays (never moved), so views over the heap at their
        // addresses ARE the arrays - nothing is copied and no HeapView object is created per submit.
        submitHeader(hdrAddr) {
            const heap = api._heapInst.getHeap();
            const h = new Float64Array(heap, hdrAddr, 15);
            api.singlePass = h[11] !== 0;
            api.timestamps = h[14] !== 0;
            api.ablation = h[12] | 0;
            const reuse = h[13] !== 0;
            if (reuse !== (api.bindGroupReuse !== false)) api.setBindGroupReuse(reuse);
            const device = globalThis.SpawnJSInterop.spawnJSObjects[h[0]];
            if (!device) throw new Error(`ilgpuWebGPUPlan.submitHeader: device (SpawnJS id ${h[0]}) is not held`);
            const n = h[2];
            const rec = new Float64Array(heap, h[1], n);
            const data = new Uint8Array(heap, h[3], h[4]);
            return api.submitBatch(device, rec, n, data, h[5], h[6], h[7], h[8], h[9], h[10]);
        },

        // Rewrite the dstOffset (slot [i*7+4]) of copy entries in place - the patch surface for
        // parameterized replay (e.g. a KV-cache append whose destination row advances per decode
        // token). Entries must be tag-1 copies; throws otherwise (a wrong index would silently
        // corrupt a dispatch record).
        patchCopyDst(plan, entryIndices, newDstOffsets) {
            for (let k = 0; k < entryIndices.length; k++) {
                const i = entryIndices[k] * 7;
                if (plan[i] !== 1) throw new Error(`patchCopyDst: entry ${entryIndices[k]} is tag ${plan[i]}, not a copy`);
                plan[i + 4] = newDstOffsets[k];
            }
            const stoppables = api._stoppables.get(plan);
            if (stoppables !== undefined) for (const s of stoppables) api._patchStoppable(s, entryIndices, newDstOffsets);
        },
        // Rewrite the number of groups in X of dispatch entries in place (WebGPUDispatchPlan.PatchGroupsAsync has checked them).
        patchGroups(plan, entryIndices, groups) {
            const stoppables = api._stoppables.get(plan);
            for (let k = 0; k < entryIndices.length; k++) {
                const e = entryIndices[k];
                plan[e * 7 + 3] = groups[k];
                if (stoppables !== undefined) for (const s of stoppables) if (s.work[e] !== null) s.work[e].x = groups[k];
            }
        },
        // ── STOPPABLE PLANS (WebGPUStoppablePlan; Lore's design, 2026-12-23) ─────────────────────────────────────────
        // A replay that can stop on the device, and go on where it stopped. Some dispatches of the plan are ROUTERS: they may
        // write another number than 0xFFFFFFFF into one word, and then nothing behind them may change anything, until the host
        // has put the word back and replays from that router on.
        //
        // Every program behind the first router is replaced by its twin, which has `if (stop) return` as its first statement.
        // The word comes in a bind group of its own (group 1, a uniform buffer), so no kernel gets nearer to the limit of
        // storage buffers. Copies and clears cannot stop, so they become small programs with the same check.
        // MEASURED (1,200 dispatches, RTX 2060): the checks cost about 1 ms. Indirect dispatches with a count of 0 cost 38 ms:
        // Chrome validates each one with work of its own.
        _sources: new WeakMap(),       // device -> { codes, pipelines, groups }: what the objects were made of (keepSources)
        _twins: new WeakMap(),         // pipeline -> promise of its twin, so a second plan of the same kernels builds nothing
        _stopCopies: new WeakMap(),    // device -> { copy, clear }: promises of the two programs
        _stoppables: new WeakMap(),    // plan -> Set of the stoppable plans made of it (patchCopyDst patches them too)
        // Remembers from now on what each pipeline and bind group of the device is made of. Has to be called before the kernels
        // are built. Off by default: it keeps every kernel's WGSL in memory.
        keepSources(device) {
            if (api._sources.has(device)) return;
            const kept = { codes: new WeakMap(), pipelines: new WeakMap(), groups: new WeakMap() };
            api._sources.set(device, kept);
            const wrap = (name, note) => {
                const create = device[name].bind(device);
                device[name] = d => {
                    const made = create(d);
                    if (made && typeof made.then === 'function') return made.then(x => { note(x, d); return x; });
                    note(made, d);
                    return made;
                };
            };
            const notePipeline = (pipeline, d) => kept.pipelines.set(pipeline, {
                code: kept.codes.get(d.compute.module), entryPoint: d.compute.entryPoint, constants: d.compute.constants, label: d.label });
            wrap('createShaderModule', (module, d) => kept.codes.set(module, d.code));
            wrap('createComputePipeline', notePipeline);
            wrap('createComputePipelineAsync', notePipeline);
            wrap('createBindGroup', (group, d) => kept.groups.set(group, Array.from(d.entries, e => ({ binding: e.binding, resource: e.resource }))));
        },
        // The WGSL with the check as the first statement of the entry function.
        _withStop(code, entryPoint) {
            const at = new RegExp('\\bfn\\s+' + (entryPoint || 'main').replace(/\$/g, '\\$') + '\\s*\\(').exec(code);
            if (!at) throw new Error(`no entry function '${entryPoint}'`);
            let i = at.index + at[0].length;
            for (let depth = 1; depth > 0; i++) {
                if (i >= code.length) throw new Error('the parameters of the entry function do not end');
                if (code[i] === '(') depth++; else if (code[i] === ')') depth--;
            }
            const body = code.indexOf('{', i) + 1;
            if (body === 0) throw new Error('the entry function has no body');
            // Declarations may stand in any order, but directives (enable, requires, diagnostic) come before all of them, so the
            // new one goes to the end.
            return code.slice(0, body) + ' if (ilgpu_stop.x != 0xFFFFFFFFu) { return; } ' + code.slice(body)
                + '\n@group(1) @binding(0) var<uniform> ilgpu_stop : vec4<u32>;\n';
        },
        _stopCopyPrograms(device) {
            let made = api._stopCopies.get(device);
            if (made !== undefined) return made;
            const program = (label, source, assignment) => {
                const code = '@group(0) @binding(0) var<uniform> p : vec4<u32>;\n' + source      // p: first word of the source, of the target, number of words
                    + '@group(0) @binding(2) var<storage, read_write> b : array<u32>;\n'
                    + '@group(1) @binding(0) var<uniform> ilgpu_stop : vec4<u32>;\n'
                    + '@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) g : vec3<u32>) {\n'
                    + '    if (ilgpu_stop.x != 0xFFFFFFFFu) { return; }\n'
                    + `    let i = g.x + g.y * ${65535 * 256}u;\n`
                    + `    if (i < p.z) { b[p.y + i] = ${assignment}; }\n}\n`;
                return device.createComputePipelineAsync({ label, layout: 'auto', compute: { module: device.createShaderModule({ label, code }), entryPoint: 'main' } });
            };
            made = {
                copy: program('ilgpu-stoppable-copy', '@group(0) @binding(1) var<storage, read> a : array<u32>;\n', 'a[p.x + i]'),
                clear: program('ilgpu-stoppable-clear', '', '0u'),
            };
            api._stopCopies.set(device, made);
            return made;
        },
        // Makes the stoppable form of a plan. routers: the entry numbers of the router dispatches, ascending. The plan itself stays
        // as it is and can still be replayed. The twins are built on the browser's compile threads; ordinary work goes on meanwhile.
        async makeStoppable(device, plan, stepBuffer, stepOffset, routers) {
            const n = plan.length / 7, U = GPUBufferUsage, SLOT = 256, GROUP = 256, limit = device.limits.maxStorageBufferBindingSize;
            const kept = api._sources.get(device), first = routers[0], isRouter = new Set(routers);
            if (kept === undefined) throw new Error('the sources of the kernels were not kept: call WebGPUAccelerator.EnableStoppablePlansAsync() before the kernels are loaded');
            for (const r of isRouter) if (plan[r * 7] !== 0) throw new Error(`router entry ${r} is not a dispatch`);

            const twin = (entry, pipeline) => {
                let made = api._twins.get(pipeline);
                if (made === undefined) {
                    const source = kept.pipelines.get(pipeline);
                    if (source === undefined || source.code === undefined) throw new Error(`entry ${entry} (${pipeline.label || 'no label'}): this kernel was built before EnableStoppablePlansAsync()`);
                    const compute = { module: device.createShaderModule({ label: source.label, code: api._withStop(source.code, source.entryPoint) }), entryPoint: source.entryPoint };
                    if (source.constants) compute.constants = source.constants;
                    made = device.createComputePipelineAsync({ label: source.label, layout: 'auto', compute });
                    made.catch(() => api._twins.delete(pipeline));
                    api._twins.set(pipeline, made);
                }
                return made;
            };
            // A copy or clear binds the whole buffer, so that a patched offset stays inside. Of a buffer that is too large for one
            // binding it takes the part it needs, and its offset cannot be patched.
            const windowOf = (buffer, offset, size) => {
                if (buffer.size <= limit) return { offset: 0, size: buffer.size, whole: true };
                const start = Math.floor(offset / 256) * 256;
                return { offset: start, size: Math.min(buffer.size - start, Math.ceil((offset + size - start) / 4) * 4), whole: false };
            };

            // Everything that can be refused is refused here, before a buffer is made.
            const work = new Array(n);
            let slots = 0;
            for (let e = 0; e < n; e++) {
                const i = e * 7, tag = plan[i];
                if (e < first) {
                    work[e] = tag !== 0 ? null
                        : { made: null, pipeline: plan[i + 1], group: plan[i + 2], stop: null, x: plan[i + 3], y: plan[i + 4], z: plan[i + 5], submit: plan[i + 6] === 1 };
                } else if (tag === 0) {
                    const entries = kept.groups.get(plan[i + 2]);
                    if (entries === undefined) throw new Error(`entry ${e} (${plan[i + 1].label || 'no label'}): its bind group was made before EnableStoppablePlansAsync()`);
                    work[e] = { made: twin(e, plan[i + 1]), entries: () => entries, x: plan[i + 3], y: plan[i + 4], z: plan[i + 5], submit: plan[i + 6] === 1 };
                } else {
                    const copy = tag === 1, src = copy ? plan[i + 1] : null, dst = copy ? plan[i + 3] : plan[i + 1];
                    const from = copy ? plan[i + 2] : 0, to = copy ? plan[i + 4] : plan[i + 2], size = copy ? plan[i + 5] : (plan[i + 3] ?? dst.size - to);
                    if (!(dst.usage & U.STORAGE) || (copy && !(src.usage & U.STORAGE))) throw new Error(`entry ${e}: a ${copy ? 'copy' : 'clear'} of a buffer that no program can bind`);
                    const programs = api._stopCopyPrograms(device), a = copy ? windowOf(src, from, size) : null, b = windowOf(dst, to, size);
                    const words = size / 4, groups = Math.ceil(words / GROUP), at = slots++ * SLOT;
                    work[e] = {
                        made: copy ? programs.copy : programs.clear,
                        entries: params => {
                            const list = [{ binding: 0, resource: { buffer: params, offset: at, size: 16 } }, { binding: 2, resource: { buffer: dst, offset: b.offset, size: b.size } }];
                            if (copy) list.push({ binding: 1, resource: { buffer: src, offset: a.offset, size: a.size } });
                            return list;
                        },
                        x: Math.min(groups, 65535), y: Math.ceil(groups / 65535), z: 1, submit: false,
                        at, whole: b.whole, size, room: dst.size, values: [copy ? (from - a.offset) / 4 : 0, (to - b.offset) / 4, words],
                    };
                }
            }
            for (const w of work) if (w && w.made !== null) w.pipeline = await w.made;

            const word = device.createBuffer({ label: 'ilgpu-stop', size: 16, usage: U.UNIFORM | U.COPY_DST });
            const params = device.createBuffer({ label: 'ilgpu-stoppable-copies', size: Math.max(1, slots) * SLOT, usage: U.UNIFORM | U.COPY_DST });
            const values = new Uint32Array(Math.max(1, slots) * SLOT / 4), stops = new Map();
            for (const w of work) {
                if (!w || w.made === null) continue;
                if (w.values !== undefined) values.set(w.values, w.at / 4);
                w.group = device.createBindGroup({ layout: w.pipeline.getBindGroupLayout(0), entries: w.entries(params) });
                w.stop = stops.get(w.pipeline);
                if (w.stop === undefined) {
                    w.stop = device.createBindGroup({ layout: w.pipeline.getBindGroupLayout(1), entries: [{ binding: 0, resource: { buffer: word } }] });
                    stops.set(w.pipeline, w.stop);
                }
                w.entries = null;
            }
            device.queue.writeBuffer(params, 0, values);
            const s = { device, plan, work, isRouter, stepBuffer, stepOffset, word, params, programs: stops.size };
            let all = api._stoppables.get(plan);
            if (all === undefined) { all = new Set(); api._stoppables.set(plan, all); }
            all.add(s);
            return s;
        },
        // Encodes and submits a stoppable plan from an entry on: 0, or the router it stopped at. Whether it ran to the end is in the
        // step word, which the host reads, and puts back to 0xFFFFFFFF before it goes on.
        replayStoppable(s, from, maxPassesPerSubmit) {
            const t0 = performance.now();
            const cap = (maxPassesPerSubmit > 0) ? (maxPassesPerSubmit | 0) : 0x7fffffff, n = s.work.length, single = api.singlePass !== false;
            let enc = s.device.createCommandEncoder(), pass = null, pipeline = null, stop = null, inBatch = 0, submitMs = 0;
            const endPass = () => { if (pass !== null) { pass.end(); pass = pipeline = stop = null; } };
            const flush = () => {
                endPass();
                const s0 = performance.now();
                s.device.queue.submit([enc.finish()]);
                submitMs += performance.now() - s0;
                inBatch = 0;
            };
            // The checks read a copy of the word: a buffer cannot be a uniform and written by a program in one dispatch.
            const takeWord = () => { endPass(); enc.copyBufferToBuffer(s.stepBuffer, s.stepOffset, s.word, 0, 4); };
            takeWord();
            for (let e = from; e < n; e++) {
                const w = s.work[e];
                if (w === null) {
                    endPass();
                    const i = e * 7, p = s.plan;
                    if (p[i] === 1) enc.copyBufferToBuffer(p[i + 1], p[i + 2], p[i + 3], p[i + 4], p[i + 5]);
                    else enc.clearBuffer(p[i + 1], p[i + 2], p[i + 3]);
                    continue;
                }
                if (pass === null) pass = enc.beginComputePass();
                if (w.pipeline !== pipeline) { pipeline = w.pipeline; pass.setPipeline(pipeline); }
                if (w.stop !== null && w.stop !== stop) { stop = w.stop; pass.setBindGroup(1, stop); }
                pass.setBindGroup(0, w.group);
                launch(pass, w.x, w.y, w.z);
                if (!single) endPass();
                if (s.isRouter.has(e)) takeWord();
                if (++inBatch >= cap || w.submit) { flush(); enc = s.device.createCommandEncoder(); }
            }
            const t1 = performance.now();
            flush();
            api.last.ops = n - from;
            api.last.encodeMs = (t1 - t0) - submitMs;
            api.last.submitMs = submitMs;
            return n - from;
        },
        _patchStoppable(s, entryIndices, newDstOffsets) {
            for (let k = 0; k < entryIndices.length; k++) {
                const e = entryIndices[k], w = s.work[e], to = newDstOffsets[k];
                if (w === null) continue;      // before the first router: the plan's own record is replayed
                if (!w.whole) throw new Error(`patchCopyDst: entry ${e} writes into a buffer that is too large for one binding`);
                if (to < 0 || to % 4 !== 0 || to + w.size > w.room) throw new Error(`patchCopyDst: entry ${e} cannot write at ${to}`);
                s.device.queue.writeBuffer(s.params, w.at + 4, new Uint32Array([to / 4]));
            }
        },
        releaseStoppable(s) {
            const all = api._stoppables.get(s.plan);
            if (all !== undefined) all.delete(s);
            s.word.destroy();
            s.params.destroy();
        },
        // Submits the accelerator's PLAIN (uncaptured) dispatch batch: WebGPUStream appends numeric
        // records while kernels are dispatched and hands the whole batch over in ONE crossing here, where
        // the bind groups are created and every op is encoded. Every GPU object is named by its SpawnJS
        // hold id and resolved from SpawnJSInterop.spawnJSObjects, so no descriptor is ever marshalled -
        // SpawnJS builds a nested .NET object one property Set per member, ~40 crossings for a bind-group
        // descriptor, which is what made createBindGroup the largest host cost of a graph forward.
        // Records (Float64Array `rec`, first `n` values):
        //   [0, pipelineId, layoutId, nEntries, x, y, z, (binding, bufferId, offset, size) * nEntries]
        //   [1, srcId, srcOffset, dstId, dstOffset, size]     copyBufferToBuffer
        //   [2, bufferId, offset, size]                       clearBuffer
        //   [3, bufferId, bufferOffset, dataOffset, size]     queue.writeBuffer from `data` (Uint8Array)
        //   [4, bufferId, bufferOffset, dataOffset, size]     ORDERED host upload: copyBufferToBuffer from the
        //                                                     staging copy of `data`, encoded in record order
        // A tag-3 write is issued when it is reached, so it precedes the submit of the command buffer holding
        // the dispatch that reads it - the same order as the per-dispatch path (write now, submit later). It
        // is only for buffers the batch alone uses (per-dispatch scalar/stride/lock buffers).
        // A tag-4 upload targets an ordinary buffer that earlier records in the batch may still read, so it
        // must land exactly where it sits in the batch: `data` is written ONCE into a persistent staging
        // buffer and each upload is a copyBufferToBuffer in record order. Reusing the staging buffer across
        // batches is safe because queue.writeBuffer executes after all previously submitted work.
        // Command buffers are split every maxPassesPerSubmit dispatches (see replay() for why).
        // SCALAR ARENAS (WebGPUBackend.BatchScalarArena): the batch's per-dispatch scalars are 256-byte slots of two
        // arena buffers (arenaRId: read-only bindings, arenaWId: read_write struct scalars; 0 = unused). Their used
        // prefixes are the LAST arenaRBytes + arenaWBytes bytes of `data` and are written FIRST, before any command
        // buffer of this batch is submitted - every slot is used once per batch, so one write per arena is exact.
        // BIND-GROUP REUSE (api.bindGroupReuse): a bind group is immutable and SpawnJS hold ids are never reused, so
        // two dispatch records with equal layout + entries can share one; with the arenas the keys repeat every frame.
        // ONE COMPUTE PASS FOR A RUN OF DISPATCHES (api.singlePass, set from WebGPUBackend.BatchSinglePass - default
        // true): consecutive dispatch records share an open pass; it is ended before an encoder-level command (copy,
        // clear, upload) and at every submit, and setPipeline is skipped when the pipeline repeats. Ordering is the
        // spec's, not ours: every dispatch in a compute pass is its OWN usage scope, so a storage write by one dispatch
        // is visible to the next exactly as across passes - the implementation inserts the barrier. What a pass per
        // dispatch added was a beginComputePass/end pair (and a fresh pass state) for each of ~800 dispatches a frame.
        // Returns the number of records processed.
        submitBatch(device, rec, n, data, maxPassesPerSubmit, uploadBytes, arenaRId, arenaRBytes, arenaWId, arenaWBytes) {
            // DEFERRED PIPELINE BUILDS (createPipelineDeferred): a batch that dispatches a pipeline still building, or that
            // comes after deferred work on this device, is queued behind it instead of encoded now. Its records and data are
            // views of the wasm heap that C# reuses, so they are copied, and the GPU objects they name are taken now
            // (_snapshotObjects): C# may release its holds once the batch is handed over.
            if (api._inChain === 0) {
                const pending = api._pendingPipelines(rec, n);
                if (pending !== null || api._gates.has(device)) {
                    const recCopy = rec.slice(0, n), dataCopy = data.slice();
                    // C# may release its holds on these objects once the batch is handed over (deferred bind-group and
                    // buffer disposals run at submit), so the batch keeps its own references, taken now
                    const held = api._snapshotObjects(recCopy, n, arenaRId, arenaWId);
                    const flags = { singlePass: api.singlePass, timestamps: api.timestamps, ablation: api.ablation };
                    api.enqueue(device, pending === null ? null : Promise.all(pending), () => {
                        const keep = { singlePass: api.singlePass, timestamps: api.timestamps, ablation: api.ablation };
                        Object.assign(api, flags);
                        try { api._submitBatchNow(device, recCopy, n, dataCopy, maxPassesPerSubmit, uploadBytes, arenaRId, arenaRBytes, arenaWId, arenaWBytes, held); }
                        finally { Object.assign(api, keep); }
                    });
                    api.deferredBatches++;
                    return 0;
                }
            }
            return api._submitBatchNow(device, rec, n, data, maxPassesPerSubmit, uploadBytes, arenaRId, arenaRBytes, arenaWId, arenaWBytes);
        },

        _submitBatchNow(device, rec, n, data, maxPassesPerSubmit, uploadBytes, arenaRId, arenaRBytes, arenaWId, arenaWBytes, held) {
            const ablation = api.ablation | 0;
            if (ablation === 3) return 0;
            const objs = held ?? globalThis.SpawnJSInterop.spawnJSObjects;   // a deferred batch resolves ids from its snapshot
            const obj = (id, what, at) => {
                const o = objs[id];
                if (o === undefined || o === null)
                    throw new Error(`ilgpuWebGPUPlan.submitBatch: ${what} (SpawnJS id ${id}) at record ${at} is not held - it was disposed while a dispatch still referenced it`);
                if (o.__ilgpuDeferred === true) return api.resolveDeferred(o);
                if (o.__ilgpuDeferredLayoutOf !== undefined) return api.resolveDeferredLayout(o.__ilgpuDeferredLayoutOf);
                return o;
            };
            const cap = (maxPassesPerSubmit > 0) ? (maxPassesPerSubmit | 0) : 0x7fffffff;
            const queue = device.queue;
            let staging = null;
            if (uploadBytes > 0) {
                staging = api._staging.get(device);
                if (!staging || staging.size < uploadBytes) {
                    if (staging) staging.destroy();   // its last readers were submitted; destroy waits for them
                    let size = 65536;
                    while (size < uploadBytes) size *= 2;
                    staging = device.createBuffer({ label: 'ilgpu-batch-upload-staging', size, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
                    api._staging.set(device, staging);
                }
                queue.writeBuffer(staging, 0, data, 0, uploadBytes);
            }
            const arenaOff = data.length - (arenaRBytes | 0) - (arenaWBytes | 0);
            if (arenaRBytes > 0) queue.writeBuffer(obj(arenaRId, 'scalar arena', -1), 0, data, arenaOff, arenaRBytes);
            if (arenaWBytes > 0) queue.writeBuffer(obj(arenaWId, 'scalar arena (read_write)', -1), 0, data, arenaOff + arenaRBytes, arenaWBytes);
            let bgCache = null;
            if (api.bindGroupReuse !== false) {
                bgCache = api._bindGroups.get(device);
                if (!bgCache) { api._hookDestroy(); bgCache = { cur: new Map(), prev: new Map() }; api._bindGroups.set(device, bgCache); api.bgDrops++; }
                else if (bgCache.cur.size > api.bgGenMax) api._turnGroups(bgCache);
            }
            const single = api.singlePass !== false;
            // GPU TIMESTAMPS (WebGPUBackend.EnableDispatchTimestamps, header [14]): every dispatch gets its OWN pass with
            // begin/end timestampWrites into query sets of TS_CAP entries; resolved after the batch's last submit and read
            // back in the background (tsFinish). C# notes the same dispatches in the same order and zips them at drain.
            const timed = api.timestamps === true && device.features.has('timestamp-query');
            const tsSets = [];
            const tsNext = (label) => {
                let set = tsSets.length ? tsSets[tsSets.length - 1] : null;
                if (set === null || set.used + 2 > TS_CAP) {
                    set = { qs: device.createQuerySet({ type: 'timestamp', count: TS_CAP }), used: 0, labels: [] };
                    tsSets.push(set);
                }
                const tw = { querySet: set.qs, beginningOfPassWriteIndex: set.used, endOfPassWriteIndex: set.used + 1 };
                set.used += 2;
                set.labels.push(label);
                return tw;
            };
            let enc = null, passes = 0, ops = 0;
            let pass = null, passPipeline = null;
            const endPass = () => { if (pass !== null) { pass.end(); pass = null; passPipeline = null; } };
            for (let i = 0; i < n; ops++) {
                const tag = rec[i];
                if (tag === 0 && ablation === 2) {
                    i += 7 + 4 * rec[i + 3];
                } else if (tag === 0) {
                    const ne = rec[i + 3];
                    const j0 = i + 7, jEnd = j0 + 4 * ne;
                    let bindGroup, key;
                    if (bgCache !== null) {
                        // keyed by the OBJECTS, not their SpawnJS hold ids: one GPU buffer can reach a batch under a new hold id
                        // per call (a new .NET wrapper of the same buffer), and an id-keyed cache missed on every one (SD 1.5's
                        // steady UNet calls: 119-926 createBindGroup per call, Lore 2026-12-11)
                        key = '' + api._objKey(obj(rec[i + 2], 'bind group layout', i));
                        for (let j = j0; j < jEnd; j += 4) key += ',' + rec[j] + ',' + api._objKey(obj(rec[j + 1], 'buffer', i)) + ',' + rec[j + 2] + ',' + rec[j + 3];
                        let kept = bgCache.cur.get(key);
                        if (kept === undefined) {
                            kept = bgCache.prev.get(key);
                            if (kept !== undefined) bgCache.cur.set(key, kept);
                        }
                        if (kept !== undefined) bindGroup = kept.group;
                    }
                    if (bindGroup === undefined) {
                        const entries = new Array(ne);
                        for (let e = 0, j = j0; e < ne; e++, j += 4)
                            entries[e] = { binding: rec[j], resource: { buffer: obj(rec[j + 1], 'buffer', i), offset: rec[j + 2], size: rec[j + 3] } };
                        bindGroup = device.createBindGroup({ layout: obj(rec[i + 2], 'bind group layout', i), entries });
                        if (bgCache !== null) {
                            api._keepGroup(bgCache, key, bindGroup, entries.map(e => e.resource.buffer)); api.bgMisses++; api.bgLastKey = key;
                            if (api.bgTrace === true && api.bgMissKeys.length < 20000)   // diagnostics: every miss, with its record's raw ids
                                api.bgMissKeys.push(key + '  ids:' + Array.prototype.slice.call(rec, i + 1, jEnd).join(','));
                        }
                    } else api.bgHits++;
                    const j = jEnd;
                    if (enc === null) enc = device.createCommandEncoder();
                    const pipeline = obj(rec[i + 1], 'pipeline', i);
                    if (timed) {
                        endPass();
                        const pt = enc.beginComputePass({ timestampWrites: tsNext(pipeline.label || '(unlabeled)') });
                        pt.setPipeline(pipeline);
                        pt.setBindGroup(0, bindGroup);
                        launch(pt, rec[i + 4], rec[i + 5], rec[i + 6]);
                        pt.end();
                    } else if (single) {
                        if (pass === null) pass = enc.beginComputePass();
                        if (pipeline !== passPipeline) { pass.setPipeline(pipeline); passPipeline = pipeline; }
                        pass.setBindGroup(0, bindGroup);
                        launch(pass, rec[i + 4], rec[i + 5], rec[i + 6]);
                    } else {
                        const p1 = enc.beginComputePass();
                        p1.setPipeline(pipeline);
                        p1.setBindGroup(0, bindGroup);
                        launch(p1, rec[i + 4], rec[i + 5], rec[i + 6]);
                        p1.end();
                    }
                    i = j;
                    if (++passes >= cap) { endPass(); queue.submit([enc.finish()]); enc = null; passes = 0; }
                } else if (tag === 1) {
                    endPass();
                    if (enc === null) enc = device.createCommandEncoder();
                    enc.copyBufferToBuffer(obj(rec[i + 1], 'copy source', i), rec[i + 2], obj(rec[i + 3], 'copy destination', i), rec[i + 4], rec[i + 5]);
                    i += 6;
                } else if (tag === 2) {
                    endPass();
                    if (enc === null) enc = device.createCommandEncoder();
                    enc.clearBuffer(obj(rec[i + 1], 'clear target', i), rec[i + 2], rec[i + 3]);
                    i += 4;
                } else if (tag === 3) {
                    queue.writeBuffer(obj(rec[i + 1], 'write target', i), rec[i + 2], data, rec[i + 3], rec[i + 4]);
                    i += 5;
                } else if (tag === 4) {
                    endPass();
                    if (enc === null) enc = device.createCommandEncoder();
                    enc.copyBufferToBuffer(staging, rec[i + 3], obj(rec[i + 1], 'upload target', i), rec[i + 2], rec[i + 4]);
                    i += 5;
                } else {
                    throw new Error(`ilgpuWebGPUPlan.submitBatch: bad record tag ${tag} at ${i}`);
                }
            }
            endPass();
            if (enc !== null) queue.submit([enc.finish()]);
            if (tsSets.length) api.tsFinish(device, tsSets);
            return ops;
        },

        // Resolves a batch's timestamp query sets and reads them back in the background. Each dispatch's slot is reserved
        // NOW, in submission order, so the order matches C#'s _timedDispatches whatever order the readbacks complete in.
        // Slots are ABSOLUTE (st.base = dispatches already drained); a readback writes st.ns[slot - st.base].
        tsFinish(device, sets) {
            const st = api.tsState(device);
            const enc = device.createCommandEncoder();
            const reads = [];
            for (const set of sets) {
                const bytes = set.used * 8;
                const resolve = device.createBuffer({ label: 'ilgpu-ts-resolve', size: bytes, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
                const read = device.createBuffer({ label: 'ilgpu-ts-read', size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
                enc.resolveQuerySet(set.qs, 0, set.used, resolve, 0);
                enc.copyBufferToBuffer(resolve, 0, read, 0, bytes);
                const slot = st.base + st.ns.length;
                for (const label of set.labels) { st.ns.push(null); st.labels.push(label); }
                reads.push({ set, resolve, read, slot });
            }
            device.queue.submit([enc.finish()]);
            for (const r of reads) {
                const n = r.set.labels.length;
                const p = r.read.mapAsync(GPUMapMode.READ).then(() => {
                    const t = new BigUint64Array(r.read.getMappedRange());
                    const at = r.slot - st.base;   // never drained before it is filled (a drain takes the FILLED prefix only)
                    for (let k = 0; k < n; k++) {
                        const d = t[2 * k + 1] - t[2 * k];
                        st.ns[at + k] = d >= 0n ? Number(d) : -1;   // an invalid pair (end before begin) reads -1
                    }
                    r.read.unmap();
                }).catch(e => {
                    st.error = st.error || ('timestamp readback failed: ' + e);
                    const at = r.slot - st.base;
                    for (let k = 0; k < n; k++) st.ns[at + k] = -1;   // filled, so later drains move past them
                }).finally(() => {
                    r.read.destroy(); r.resolve.destroy(); r.set.qs.destroy();
                    st.outstanding = st.outstanding.filter(o => o !== p);
                });
                st.outstanding.push(p);
            }
        },
        tsState(device) {
            let st = api._ts.get(device);
            if (!st) { st = { base: 0, ns: [], labels: [], outstanding: [], error: null }; api._ts.set(device, st); }
            return st;
        },
        // WebGPUAccelerator.DrainDispatchTimestampsAsync: returns {"ns":[...],"labels":[...],"error":...} for the dispatches
        // whose timestamps are READ, in dispatch order (the filled prefix), and keeps the rest for the next drain.
        // wait = true: first waits for the readbacks outstanding NOW (never for batches submitted while it waits: a
        // producer that keeps dispatching would otherwise keep the drain waiting until it stops - Tuvok, 2026-12-10, a
        // 257-frame LTX decode whose timed drains never returned). wait = false: returns at once.
        async drainTimestamps(device, wait) {
            const st = api.tsState(device);
            const limit = st.ns.length;   // what was reserved when the drain was called
            if (wait && st.outstanding.length) await Promise.all(st.outstanding.slice());
            let end = 0;
            while (end < limit && st.ns[end] !== null) end++;
            const out = JSON.stringify({ ns: st.ns.slice(0, end), labels: st.labels.slice(0, end), error: st.error });
            st.ns.splice(0, end);
            st.labels.splice(0, end);
            st.base += end;
            st.error = null;
            return out;
        },

        // Replays a recorded plan on the given device: one pass per dispatch (pass-per-dispatch keeps
        // storage-buffer write->read ordering guarantees airtight), copies/clears encoded inline in
        // captured order, submitted in BATCHES of maxPassesPerSubmit compute passes.
        // Returns the number of operations encoded.
        //
        // 🔴 WHY THIS BATCHES INSTEAD OF SUBMITTING ONCE. It used to encode the whole plan into a
        // single command encoder and issue one queue.submit(). That is fine for a small plan and it
        // LOSES THE DEVICE for a large one: MEASURED 2026-09-15, Kokoro at input_ids[1,360] replayed
        // and Chrome came back "WebGPU device has been lost and cannot accept commands" - the GPU
        // watchdog killing a single command buffer that ran too long. A 35-token Kokoro plan is
        // already 3,155 dispatches; the 360-token one is several times that, in ONE buffer, with no
        // point at which the driver can preempt.
        //
        // The uncaptured path never had this problem because WebGPUStream flushes as it goes - the
        // library's own documented rule is "if dispatching many kernels (>50), call Flush() every
        // 16-32 dispatches". Capture replay was the one path that ignored it. Splitting into several
        // command buffers changes nothing about ordering: buffers submitted to the same queue execute
        // in submission order, and the implicit inter-pass synchronization is per-queue, not
        // per-buffer.
        replay(device, plan, maxPassesPerSubmit, singlePass) {
            const t0 = performance.now();
            const cap = (maxPassesPerSubmit > 0) ? (maxPassesPerSubmit | 0) : 0x7fffffff;
            const n = plan.length;
            let enc = device.createCommandEncoder();
            let passesInBatch = 0;
            let submitMs = 0;
            // One compute pass for a run of dispatches, as submitBatch does (see there): each dispatch in a pass is its
            // own usage scope, so the order is the same as with a pass each.
            const single = singlePass !== false;
            let pass = null, passPipeline = null;
            const endPass = () => { if (pass !== null) { pass.end(); pass = null; passPipeline = null; } };
            const flush = () => {
                endPass();
                const s0 = performance.now();
                device.queue.submit([enc.finish()]);
                submitMs += performance.now() - s0;
                passesInBatch = 0;
            };
            for (let i = 0; i < n; i += 7) {
                const tag = plan[i];
                if (tag === 0) {
                    if (pass === null) pass = enc.beginComputePass();
                    if (plan[i + 1] !== passPipeline) { passPipeline = plan[i + 1]; pass.setPipeline(passPipeline); }
                    pass.setBindGroup(0, plan[i + 2]);
                    launch(pass, plan[i + 3], plan[i + 4], plan[i + 5]);
                    if (!single) endPass();
                    // Close the batch only BETWEEN operations, never inside a pass. A dispatch marked submitAfter
                    // (WORKAROUND, issue #10) must not share its command buffer with anything after it.
                    ++passesInBatch;
                    if (plan[i + 6] === 1 || passesInBatch >= cap) {
                        flush();
                        enc = device.createCommandEncoder();
                    }
                } else if (tag === 1) {
                    endPass();
                    enc.copyBufferToBuffer(plan[i + 1], plan[i + 2], plan[i + 3], plan[i + 4], plan[i + 5]);
                } else if (tag === 2) {
                    endPass();
                    enc.clearBuffer(plan[i + 1], plan[i + 2], plan[i + 3]);
                }
            }
            const t1 = performance.now();
            flush();                     // the tail (a no-op encoder submits an empty buffer, which is legal)
            api.last.ops = n / 7;
            api.last.encodeMs = (t1 - t0) - submitMs;
            api.last.submitMs = submitMs;
            return n / 7;
        },
        // Replays the plan with per-pass GPU timestamps and returns a JSON string aggregating GPU
        // time by pipeline label (the kernel name). Requires the device to have 'timestamp-query'
        // (requested by ILGPU device init when the adapter supports it) - returns
        // {"supported":false} otherwise. One timestamp at the START of each compute pass plus the
        // END of the last pass: passes execute back-to-back on the queue, so t[k+1]-t[k] is pass
        // k's duration (encoder-level copies/clears between passes are attributed to the preceding
        // pass - negligible). Chunked across query sets (4096 timestamps max each). NOTE: Chrome
        // quantizes timestamps to 100us unless --enable-webgpu-developer-features - the total
        // (last-first) telescopes exactly either way, but fine per-kernel attribution wants the
        // flag. Waits for GPU completion internally (the resolve readback maps after the work).
        async replayTimed(device, plan) {
            if (!device.features.has('timestamp-query'))
                return JSON.stringify({ supported: false, reason: "device lacks timestamp-query" });
            const n = plan.length;
            const passIdx = [];                       // plan record offset of each compute pass
            for (let i = 0; i < n; i += 7) if (plan[i] === 0) passIdx.push(i);
            const passes = passIdx.length;
            if (passes === 0)
                return JSON.stringify({ supported: false, reason: "plan has no compute passes" });
            const QS_CAP = 4096;
            const stamps = passes + 1;
            const querySets = [];
            for (let remaining = stamps; remaining > 0; remaining -= QS_CAP)
                querySets.push(device.createQuerySet({ type: 'timestamp', count: Math.min(remaining, QS_CAP) }));
            const qsOf = k => querySets[Math.floor(k / QS_CAP)];
            const qiOf = k => k % QS_CAP;

            let enc = device.createCommandEncoder();
            // The last pass also writes the closing timestamp (its end). timestampWrites targets ONE
            // query set, so if that end index would land in the next chunk (passes ≡ 0 mod 4096),
            // skip it - the last pass then simply has no duration row (correct, just one row short).
            const hasClosingStamp = Math.floor(passes / QS_CAP) === Math.floor((passes - 1) / QS_CAP);
            const measuredPasses = hasClosingStamp ? passes : passes - 1;
            let k = 0;
            for (let i = 0; i < n; i += 7) {
                const tag = plan[i];
                if (tag === 0) {
                    const tw = { querySet: qsOf(k), beginningOfPassWriteIndex: qiOf(k) };
                    if (k === passes - 1 && hasClosingStamp)
                        tw.endOfPassWriteIndex = qiOf(k + 1);
                    const pass = enc.beginComputePass({ timestampWrites: tw });
                    pass.setPipeline(plan[i + 1]);
                    pass.setBindGroup(0, plan[i + 2]);
                    launch(pass, plan[i + 3], plan[i + 4], plan[i + 5]);
                    pass.end();
                    k++;
                    // WORKAROUND (issue #10): keep the live path's submit boundary. Query sets are device objects, so
                    // the resolve in the final command buffer still reads every timestamp written before it.
                    if (plan[i + 6] === 1) {
                        device.queue.submit([enc.finish()]);
                        enc = device.createCommandEncoder();
                    }
                } else if (tag === 1) {
                    enc.copyBufferToBuffer(plan[i + 1], plan[i + 2], plan[i + 3], plan[i + 4], plan[i + 5]);
                } else if (tag === 2) {
                    enc.clearBuffer(plan[i + 1], plan[i + 2], plan[i + 3]);
                }
            }
            // Resolve every query set into one buffer, then copy to a mappable readback buffer.
            const resolveBuf = device.createBuffer({ size: stamps * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
            const readBuf = device.createBuffer({ size: stamps * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
            for (let s = 0, ofs = 0; s < querySets.length; s++) {
                enc.resolveQuerySet(querySets[s], 0, querySets[s].count, resolveBuf, ofs);
                ofs += querySets[s].count * 8;
            }
            enc.copyBufferToBuffer(resolveBuf, 0, readBuf, 0, stamps * 8);
            device.queue.submit([enc.finish()]);
            await readBuf.mapAsync(GPUMapMode.READ);
            const t = new BigUint64Array(readBuf.getMappedRange().slice(0));
            readBuf.unmap();
            readBuf.destroy(); resolveBuf.destroy();
            for (const qs of querySets) qs.destroy();

            // Aggregate pass durations by pipeline label, and keep each pass as a row in plan order with its workgroup
            // counts (which SHAPE of a kernel is slow: e.g. a GEMM's late small layers launching too few workgroups).
            const byLabel = new Map();
            const dispatches = [];
            let totalNs = 0;
            for (let p = 0; p < measuredPasses; p++) {
                const durNs = Number(t[p + 1] - t[p]);
                const at = passIdx[p];
                const label = plan[at + 1].label || '(unlabeled)';
                const valid = durNs >= 0;              // guard against wrap/invalid
                dispatches.push({ label, ms: valid ? +(durNs / 1e6).toFixed(4) : null, wg: [plan[at + 3], plan[at + 4], plan[at + 5]] });
                if (!valid) continue;
                totalNs += durNs;
                const e = byLabel.get(label) || { ms: 0, count: 0, maxMs: 0 };
                e.ms += durNs / 1e6; e.count++; e.maxMs = Math.max(e.maxMs, durNs / 1e6);
                byLabel.set(label, e);
            }
            const kernels = [...byLabel.entries()]
                .map(([label, e]) => ({ label, ms: +e.ms.toFixed(3), count: e.count, maxMs: +e.maxMs.toFixed(3) }))
                .sort((a, b) => b.ms - a.ms);
            return JSON.stringify({
                supported: true, passes, ops: n / 7,
                totalMs: +(totalNs / 1e6).toFixed(3),
                spanMs: +(Number(t[measuredPasses] - t[0]) / 1e6).toFixed(3),
                kernels,
                dispatches
            });
        }
    };
    // Register - but never downgrade. A second copy of this module (another URL, an old cached file) must not
    // replace a newer one already in use: the library looks up ilgpuWebGPUPlan.submitBatch on every flush.
    // Bump HELPER_VERSION whenever the api's surface changes.
    const HELPER_VERSION = 12;  // 12: patchGroups; 11: whenBuilt, pipelinesBuilding, replay's singlePass; 10: hurryWaits; 2: submitBatch (plain-dispatch record batches, ordered uploads); 3: single-pass runs, setSinglePass; 4: scalar arenas, bind-group reuse; 5: submitHeader (pinned heap header); 6: replayTimed per-pass rows (dispatches); 7: deferred pipeline builds; 8: replay in single-pass runs; 9: stoppable plans
    api.version = HELPER_VERSION;
    const existing = globalThis.ilgpuWebGPUPlan;
    if (!existing || !(existing.version >= HELPER_VERSION)) globalThis.ilgpuWebGPUPlan = api;
})();
